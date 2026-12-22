#include "core/BlockOps.h"
#include "core/Codec.h"
#include "core/ComputeBackend.h"
#include "core/CpuDomainSearch.h"
#include "core/Parallel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* msg) {
    if (!condition) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        std::random_device rd;
        std::mt19937_64 rng(rd());
        for (int attempt = 0; attempt < 100; ++attempt) {
            const auto candidate = base / ("fic_core_tests_" + std::to_string(rng()));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                path = candidate;
                return;
            }
        }
        std::cerr << "[FAIL] Failed to create unique temp directory\n";
        std::exit(1);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }

    std::string filePath(const std::string& name) const {
        return (path / name).string();
    }
};

fic::Image makeSampleImage(int w, int h, int channels) {
    fic::Image img;
    img.channels.resize(channels);
    for (int c = 0; c < channels; ++c) {
        auto& plane = img.channels[c];
        plane.width = w;
        plane.height = h;
        plane.pixels.resize(static_cast<std::size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                plane.at(x, y) = static_cast<float>((x * (3 + c * 2) + y * (5 - c)) % 256);
            }
        }
    }
    return img;
}

std::uint32_t readVersionByte(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    std::uint32_t version = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    return version;
}

void testRoundTrip(const TempDir& tempDir, int channels, const std::string& name) {
    const std::string path = tempDir.filePath(name);
    const fic::Image src = makeSampleImage(32, 32, channels);
    fic::CompressionParams params;
    params.rangeSize = 4;
    params.domainStep = 4;

    const fic::CompressedImage enc = fic::encode(src, params);
    check(enc.hasValidShape(), "encoded image has valid shape");
    check(enc.channelCount() == channels, "encoded channel count matches");

    std::string err;
    check(fic::saveCompressed(enc, path, &err), "saveCompressed succeeded");
    check(readVersionByte(path) == 4u, "saved .fic version is v4 bit-packed");
    check(fic::serializedSizeBytes(enc) == std::filesystem::file_size(path), "serializedSizeBytes matches file size");

    fic::CompressedImage loaded;
    check(fic::loadCompressed(path, loaded, &err), "loadCompressed succeeded");
    check(loaded.channelCount() == channels, "loaded channel count matches");
    check(loaded.width == enc.width && loaded.height == enc.height, "loaded dimensions match");
    check(loaded.totalBlocks() == enc.totalBlocks(), "loaded block count matches");

    const fic::Image decA = fic::decode(enc, 6);
    const fic::Image decB = fic::decode(loaded, 6);
    const double psnrA = fic::computePsnr(src, decA);
    const double psnrB = fic::computePsnr(src, decB);
    check(psnrB > 25.0 && std::fabs(psnrA - psnrB) < 3.0, "v4 quantized round-trip decode PSNR stays close");
}

void testInvalidShapesAndV2ChannelLimit(const TempDir& tempDir) {
    // Mismatched plane dimensions
    fic::Image mismatched = makeSampleImage(16, 16, 3);
    mismatched.channels[1].width = 8;
    mismatched.channels[1].pixels.resize(8 * 16);
    check(!mismatched.hasValidShape(), "Image detects mismatched plane dimensions");
    check(fic::encode(mismatched, {}).empty(), "encode rejects mismatched planes");
    check(fic::computePsnr(mismatched, makeSampleImage(16, 16, 3)) == 0.0, "computePsnr rejects mismatched planes");

    // Save/load rejection for invalid channel count in v2 header
    const std::string badPath = tempDir.filePath("test_bad_v2.fic");
    {
        std::ofstream out(badPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {2u, 16u, 16u, 4u, 8u, 4u, 2u}; // version=2, channelCount=2 (invalid)
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    fic::CompressedImage loaded;
    std::string err;
    check(!fic::loadCompressed(badPath, loaded, &err), "loadCompressed rejects v2 with 2 channels");

    // Oversized block count in v1 header must be rejected before allocating.
    const std::string badCountPath = tempDir.filePath("test_bad_count.fic");
    {
        std::ofstream out(badCountPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {1u, 16u, 16u, 4u, 8u, 4u, 0x7FFFFFFFu};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badCountPath, loaded, &err), "loadCompressed rejects oversized block count");

    // Invalid header geometry (domainSize != 2 * rangeSize).
    const std::string badGeomPath = tempDir.filePath("test_bad_geom.fic");
    {
        std::ofstream out(badGeomPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {1u, 16u, 16u, 4u, 12u, 4u, 16u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badGeomPath, loaded, &err), "loadCompressed rejects mismatched domainSize");

    // Out-of-bounds domain coordinates in a valid-sized v1 payload (force v1 fallback with non-multiple domainX).
    const std::string badCoordPath = tempDir.filePath("test_bad_coord.fic");
    {
        const fic::Image src = makeSampleImage(16, 16, 1);
        fic::CompressedImage enc = fic::encode(src, {});
        enc.channels[0][0].domainX = 1; // Not a multiple of domainStep (4) -> forces v1 fallback
        check(fic::saveCompressed(enc, badCoordPath, &err), "seed .fic written");
        check(readVersionByte(badCoordPath) == 1u, "non-aligned domainX falls back to v1");
        check(fic::serializedSizeBytes(enc) == std::filesystem::file_size(badCoordPath), "v1 fallback size matches");
        enc.channels[0][0].domainX = 9; // maxDomainX = 16 - 8 = 8
        check(!enc.hasValidShape(), "hasValidShape rejects out-of-bounds domainX");
        std::fstream patch(badCoordPath, std::ios::binary | std::ios::in | std::ios::out);
        patch.seekp(4 + 7 * sizeof(std::uint32_t));
        const std::uint16_t badDomainX = 9;
        patch.write(reinterpret_cast<const char*>(&badDomainX), sizeof(badDomainX));
    }
    check(!fic::loadCompressed(badCoordPath, loaded, &err), "loadCompressed rejects out-of-bounds domainX");

    // Overflowing rangeSize in header must be rejected before rangeSize * 2.
    const std::string badOverflowPath = tempDir.filePath("test_bad_overflow.fic");
    {
        std::ofstream out(badOverflowPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t badRange = static_cast<std::uint32_t>(std::numeric_limits<int>::max() / 2) + 1u;
        const std::uint32_t vals[] = {1u, 16u, 16u, badRange, 0u, 4u, 16u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badOverflowPath, loaded, &err), "loadCompressed rejects overflowing rangeSize");

    // Valid header claiming huge block count with truncated payload must be rejected before resize.
    const std::string badTruncPath = tempDir.filePath("test_bad_trunc.fic");
    {
        std::ofstream out(badTruncPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {1u, 100000u, 100000u, 2u, 4u, 4u, 2500000000u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badTruncPath, loaded, &err), "loadCompressed rejects truncated huge payload");

    // encode() rejects overflowing rangeSize and NaN maxScale.
    {
        const fic::Image src = makeSampleImage(16, 16, 1);
        fic::CompressionParams badParams;
        badParams.rangeSize = std::numeric_limits<int>::max() / 2 + 1;
        check(fic::encode(src, badParams).empty(), "encode rejects overflowing rangeSize");
        badParams.rangeSize = 4;
        badParams.maxScale = std::numeric_limits<float>::quiet_NaN();
        check(fic::encode(src, badParams).empty(), "encode rejects NaN maxScale");
    }

    // Invalid symmetry (>= 8) and non-finite scale/offset must be rejected.
    const std::string badTransformPath = tempDir.filePath("test_bad_transform.fic");
    {
        const fic::Image src = makeSampleImage(16, 16, 1);
        fic::CompressedImage enc = fic::encode(src, {});
        enc.channels[0][0].symmetry = 8;
        check(!enc.hasValidShape(), "hasValidShape rejects symmetry >= 8");
        enc.channels[0][0].symmetry = 0;
        enc.channels[0][0].scale = std::numeric_limits<float>::quiet_NaN();
        check(!enc.hasValidShape(), "hasValidShape rejects NaN scale");
        enc.channels[0][0].scale = 0.5f;
        enc.channels[0][0].offset = std::numeric_limits<float>::infinity();
        check(!enc.hasValidShape(), "hasValidShape rejects Inf offset");

        enc.channels[0][0].offset = 0.0f;
        enc.channels[0][0].domainX = 1; // Force v1 fallback so raw transform bytes can be patched.
        check(fic::saveCompressed(enc, badTransformPath, &err), "seed transform .fic written");
        check(readVersionByte(badTransformPath) == 1u, "seed transform file is v1");
        {
            std::fstream patch(badTransformPath, std::ios::binary | std::ios::in | std::ios::out);
            patch.seekp(4 + 7 * sizeof(std::uint32_t) + 2 * sizeof(std::uint16_t));
            const std::uint8_t badSym = 8;
            patch.write(reinterpret_cast<const char*>(&badSym), sizeof(badSym));
        }
        check(!fic::loadCompressed(badTransformPath, loaded, &err), "loadCompressed rejects symmetry >= 8");

        {
            std::fstream patch(badTransformPath, std::ios::binary | std::ios::in | std::ios::out);
            patch.seekp(4 + 7 * sizeof(std::uint32_t) + 2 * sizeof(std::uint16_t));
            const std::uint8_t okSym = 0;
            const float nanVal = std::numeric_limits<float>::quiet_NaN();
            patch.write(reinterpret_cast<const char*>(&okSym), sizeof(okSym));
            patch.write(reinterpret_cast<const char*>(&nanVal), sizeof(nanVal));
        }
        check(!fic::loadCompressed(badTransformPath, loaded, &err), "loadCompressed rejects NaN scale");
    }
}

void testYCbCr420RoundTripAndValidation(const TempDir& tempDir) {
    const std::string path = tempDir.filePath("test_v4_ycbcr420.fic");
    const fic::Image src = makeSampleImage(32, 32, 3);
    fic::CompressionParams params;
    params.rangeSize = 4;
    params.domainStep = 4;
    params.colorSpace = fic::ColorSpace::YCbCr420;

    const fic::CompressedImage enc = fic::encode(src, params);
    check(enc.hasValidShape(), "YCbCr420 encoded image has valid shape");
    check(enc.colorSpace == fic::ColorSpace::YCbCr420, "YCbCr420 colorSpace preserved");
    check(enc.channelCount() == 3, "YCbCr420 has 3 channels");
    // 32x32 with r=4: Y=64 blocks, Cb=16 blocks, Cr=16 blocks => 96 total (vs 192 for RGB)
    check(enc.channels[0].size() == 64, "Y plane block count matches");
    check(enc.channels[1].size() == 16, "Cb plane block count is 1/4 of Y");
    check(enc.channels[2].size() == 16, "Cr plane block count is 1/4 of Y");
    check(enc.totalBlocks() == 96, "YCbCr420 total blocks is 1.5x single-channel");

    std::string err;
    check(fic::saveCompressed(enc, path, &err), "saveCompressed v4 YCbCr420 succeeded");
    check(readVersionByte(path) == 4u, "saved YCbCr420 .fic version is 4");
    check(fic::serializedSizeBytes(enc) == std::filesystem::file_size(path), "v4 YCbCr420 serializedSizeBytes matches file size");

    fic::CompressedImage loaded;
    check(fic::loadCompressed(path, loaded, &err), "loadCompressed v4 YCbCr420 succeeded");
    check(loaded.colorSpace == fic::ColorSpace::YCbCr420, "loaded colorSpace is YCbCr420");
    check(loaded.totalBlocks() == enc.totalBlocks(), "loaded YCbCr420 block count matches");

    const fic::Image decA = fic::decode(enc, 6);
    const fic::Image decB = fic::decode(loaded, 6);
    check(decA.channelCount() == 3 && decA.width() == 32 && decA.height() == 32, "decoded YCbCr420 dimensions match");
    const double psnrA = fic::computePsnr(src, decA);
    const double psnrB = fic::computePsnr(src, decB);
    check(std::fabs(psnrA - psnrB) < 2.0, "YCbCr420 v4 round-trip decode PSNR stays close");

    // Image smaller than 2 * domainSize (16) must be rejected for YCbCr420.
    check(fic::encode(makeSampleImage(12, 12, 3), params).empty(), "YCbCr420 rejects image smaller than 2*domainSize");

    // Non-multiple of 2 * rangeSize (8) crops cleanly (26x26 -> 24x24).
    const fic::CompressedImage cropped = fic::encode(makeSampleImage(26, 26, 3), params);
    check(cropped.hasValidShape() && cropped.width == 24 && cropped.height == 24, "YCbCr420 crops to 2*rangeSize multiple");

    // Regression: uncropped RGB/Grayscale (26x26, r=4, step=1) must not pick domainX/Y outside 24x24.
    {
        fic::CompressionParams cropParams;
        cropParams.rangeSize = 4;
        cropParams.domainStep = 1;
        cropParams.colorSpace = fic::ColorSpace::Rgb;
        const fic::CompressedImage rgbCropped = fic::encode(makeSampleImage(26, 26, 3), cropParams);
        check(rgbCropped.hasValidShape() && rgbCropped.width == 24 && rgbCropped.height == 24, "RGB cropped 26x26 stays in bounds");
        check(!fic::decode(rgbCropped, 4).empty(), "RGB cropped 26x26 decodes cleanly");

        const fic::CompressedImage grayCropped = fic::encode(makeSampleImage(26, 26, 1), cropParams);
        check(grayCropped.hasValidShape() && grayCropped.width == 24 && grayCropped.height == 24, "Gray cropped 26x26 stays in bounds");
        check(!fic::decode(grayCropped, 4).empty(), "Gray cropped 26x26 decodes cleanly");
    }

    // Non-square YCbCr420 round-trip (40x24).
    {
        const fic::Image rect = makeSampleImage(40, 24, 3);
        const fic::CompressedImage rectEnc = fic::encode(rect, params);
        check(rectEnc.hasValidShape() && rectEnc.width == 40 && rectEnc.height == 24, "YCbCr420 non-square 40x24 valid");
        check(rectEnc.channels[0].size() == 60 && rectEnc.channels[1].size() == 15 && rectEnc.channels[2].size() == 15,
              "YCbCr420 non-square plane block counts match");
        const fic::Image rectDec = fic::decode(rectEnc, 4);
        check(rectDec.width() == 40 && rectDec.height() == 24, "YCbCr420 non-square decode dimensions match");
    }

    // ProgressCallback total matches 96 blocks (64 + 16 + 16) for 32x32 YCbCr420.
    {
        int seenTotal = 0;
        int seenMaxDone = 0;
        const fic::CompressedImage pEnc = fic::encode(
            src, params, [&](int done, int total) {
                if (total > seenTotal) seenTotal = total;
                if (done > seenMaxDone) seenMaxDone = done;
            });
        check(pEnc.hasValidShape(), "YCbCr420 encode with progress succeeded");
        check(seenTotal == 96 && seenMaxDone == 96, "YCbCr420 progress total/done reach 96");
    }

    // Out-of-bounds domainX on chroma plane (16x16 chroma -> maxDomainX = 8, not 24 like Y).
    fic::CompressedImage badChroma = enc;
    badChroma.channels[1][0].domainX = 9;
    check(!badChroma.hasValidShape(), "hasValidShape rejects out-of-bounds chroma domainX");

    // v3 file with YCbCr420 width divisible by rangeSize (4) but not 2*rangeSize (8).
    const std::string badAlignPath = tempDir.filePath("test_bad_v3_align.fic");
    {
        std::ofstream out(badAlignPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t header[] = {3u, 28u, 28u, 4u, 8u, 4u};
        const std::uint8_t cs = static_cast<std::uint8_t>(fic::ColorSpace::YCbCr420);
        const std::uint32_t chCount = 3u;
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&cs), sizeof(cs));
        out.write(reinterpret_cast<const char*>(&chCount), sizeof(chCount));
    }
    check(!fic::loadCompressed(badAlignPath, loaded, &err), "loadCompressed rejects misaligned v3 YCbCr420");

    // v3 file with invalid colorSpace byte (99) must be rejected.
    const std::string badCsPath = tempDir.filePath("test_bad_v3_cs.fic");
    {
        std::ofstream out(badCsPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t header[] = {3u, 32u, 32u, 4u, 8u, 4u};
        const std::uint8_t badCs = 99;
        const std::uint32_t chCount = 3u;
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&badCs), sizeof(badCs));
        out.write(reinterpret_cast<const char*>(&chCount), sizeof(chCount));
    }
    check(!fic::loadCompressed(badCsPath, loaded, &err), "loadCompressed rejects invalid v3 colorSpace");

    // Malicious v4 header with huge dimensions causing uint64 bit-count overflow must be rejected.
    const std::string badV4OverflowPath = tempDir.filePath("test_bad_v4_overflow.fic");
    {
        std::ofstream out(badV4OverflowPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t header[] = {4u, 2147483646u, 2147483646u, 2u, 4u, 1u};
        const std::uint8_t cs = static_cast<std::uint8_t>(fic::ColorSpace::Grayscale);
        const std::uint32_t chCount = 1u;
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&cs), sizeof(cs));
        out.write(reinterpret_cast<const char*>(&chCount), sizeof(chCount));
    }
    check(!fic::loadCompressed(badV4OverflowPath, loaded, &err), "loadCompressed rejects overflowing v4 header");

    // v4 round-trip with maxDx == maxDy == 0 (bitsX == bitsY == 0).
    {
        const std::string zeroBitsPath = tempDir.filePath("test_v4_8x8.fic");
        const fic::Image tiny = makeSampleImage(8, 8, 1);
        fic::CompressionParams tinyParams;
        tinyParams.rangeSize = 4;
        tinyParams.domainStep = 4;
        const fic::CompressedImage tinyEnc = fic::encode(tiny, tinyParams);
        check(fic::saveCompressed(tinyEnc, zeroBitsPath, &err), "saveCompressed v4 8x8 (0-bit coords) succeeded");
        check(readVersionByte(zeroBitsPath) == 4u, "v4 8x8 version is 4");
        check(fic::serializedSizeBytes(tinyEnc) == std::filesystem::file_size(zeroBitsPath), "v4 8x8 size matches");
        fic::CompressedImage tinyLoaded;
        check(fic::loadCompressed(zeroBitsPath, tinyLoaded, &err), "loadCompressed v4 8x8 succeeded");
        check(tinyLoaded.hasValidShape() && tinyLoaded.totalBlocks() == 4, "v4 8x8 loaded valid");
    }

    // v4 non-square round-trip with bitsX != bitsY (64x24, r=4, step=4).
    {
        const std::string rectPath = tempDir.filePath("test_v4_64x24.fic");
        const fic::Image rect = makeSampleImage(64, 24, 1);
        fic::CompressionParams rectParams;
        rectParams.rangeSize = 4;
        rectParams.domainStep = 4;
        const fic::CompressedImage rectEnc = fic::encode(rect, rectParams);
        check(fic::saveCompressed(rectEnc, rectPath, &err), "saveCompressed v4 64x24 succeeded");
        check(fic::serializedSizeBytes(rectEnc) == std::filesystem::file_size(rectPath), "v4 64x24 size matches");
        fic::CompressedImage rectLoaded;
        check(fic::loadCompressed(rectPath, rectLoaded, &err), "loadCompressed v4 64x24 succeeded");
        check(rectLoaded.hasValidShape() && rectLoaded.width == 64 && rectLoaded.height == 24, "v4 64x24 loaded valid");
    }
}

void testStatefulDecoder() {
    // Invalid CompressedImage yields invalid Decoder.
    fic::Decoder invalidDec(fic::CompressedImage{});
    check(!invalidDec.isValid(), "invalid Decoder reports !isValid()");
    invalidDec.reset();
    check(!invalidDec.isValid() && invalidDec.iteration() == 0, "invalid Decoder reset stays invalid");
    check(!invalidDec.stepOne(), "invalid Decoder stepOne() returns false");
    check(invalidDec.currentImage().empty(), "invalid Decoder currentImage() is empty");

    // Step-by-step decoding matches fic::decode() exactly for Grayscale, RGB, and YCbCr420.
    for (auto cs : {fic::ColorSpace::Grayscale, fic::ColorSpace::Rgb, fic::ColorSpace::YCbCr420}) {
        const int chCount = (cs == fic::ColorSpace::Grayscale) ? 1 : 3;
        const fic::Image src = makeSampleImage(32, 32, chCount);
        fic::CompressionParams params;
        params.rangeSize = 4;
        params.domainStep = 4;
        params.colorSpace = cs;

        const fic::CompressedImage enc = fic::encode(src, params);
        check(enc.hasValidShape(), "Decoder test encode valid");

        fic::Decoder dec(enc);
        check(dec.isValid() && dec.iteration() == 0, "Decoder starts at iteration 0");
        const fic::Image initImg = dec.currentImage();
        check(!initImg.empty() && std::fabs(initImg.channels[0].at(0, 0) - 128.0f) < 1e-3f,
              "Decoder initial image is mid-gray 128");

        for (int i = 1; i <= 6; ++i) {
            check(dec.stepOne(), "Decoder stepOne() succeeds");
            check(dec.iteration() == i, "Decoder iteration increments");
            check(!dec.currentImage().empty(), "Decoder intermediate image non-empty");
        }

        const fic::Image stepped = dec.currentImage();
        const fic::Image batched = fic::decode(enc, 6);
        bool exactPixels = (stepped.channelCount() == batched.channelCount()
                            && stepped.width() == batched.width()
                            && stepped.height() == batched.height());
        for (int c = 0; c < stepped.channelCount() && exactPixels; ++c) {
            const auto& a = stepped.channels[c].pixels;
            const auto& b = batched.channels[c].pixels;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (std::fabs(a[i] - b[i]) > 1e-6f) {
                    exactPixels = false;
                    break;
                }
            }
        }
        check(exactPixels, "Decoder 6 steps matches decode(6) pixel-for-pixel");

        // decode(enc, 0) clamps iterations to 1.
        const fic::Image oneStep = fic::decode(enc, 0);
        check(!oneStep.empty(), "decode(enc, 0) clamps to 1 iteration");

        dec.reset();
        check(dec.iteration() == 0, "Decoder reset() zeroes iteration");
        for (int i = 0; i < 6; ++i) {
            dec.stepOne();
        }
        const double replayPsnr = fic::computePsnr(src, dec.currentImage());
        const double batchPsnr = fic::computePsnr(src, batched);
        check(std::fabs(replayPsnr - batchPsnr) < 1e-6, "Decoder replay after reset() matches");
    }
}

void testLegacyV1V2V3AndScaleFallback(const TempDir& tempDir) {
    // Explicit round-trips verifying v1 (gray), v2 (RGB), and v3 (YCbCr420) load/save
    // with exact float parity when transforms fall back from v4.
    const struct Case {
        fic::ColorSpace cs;
        int channels;
        std::uint32_t expectedVersion;
        const char* filename;
    } cases[] = {
        {fic::ColorSpace::Grayscale, 1, 1u, "test_legacy_v1.fic"},
        {fic::ColorSpace::Rgb,       3, 2u, "test_legacy_v2.fic"},
        {fic::ColorSpace::YCbCr420,  3, 3u, "test_legacy_v3.fic"},
    };

    for (const auto& tc : cases) {
        const std::string path = tempDir.filePath(tc.filename);
        const fic::Image src = makeSampleImage(32, 32, tc.channels);
        fic::CompressionParams params;
        params.rangeSize = 4;
        params.domainStep = 4;
        params.colorSpace = tc.cs;
        fic::CompressedImage enc = fic::encode(src, params);
        // Non-multiple domainX forces fallback to v1/v2/v3 float serialization.
        enc.channels[0][0].domainX = 1;

        std::string err;
        check(fic::saveCompressed(enc, path, &err), "legacy saveCompressed succeeded");
        check(readVersionByte(path) == tc.expectedVersion, "legacy .fic version matches");
        check(fic::serializedSizeBytes(enc) == std::filesystem::file_size(path), "legacy size matches");

        fic::CompressedImage loaded;
        check(fic::loadCompressed(path, loaded, &err), "legacy loadCompressed succeeded");
        check(loaded.colorSpace == tc.cs, "legacy colorSpace preserved");
        const double psnrA = fic::computePsnr(src, fic::decode(enc, 4));
        const double psnrB = fic::computePsnr(src, fic::decode(loaded, 4));
        check(std::fabs(psnrA - psnrB) < 1e-6, "legacy float round-trip PSNR exact");
    }

    // Out-of-range scale (|scale| > 0.99) must fall back to lossless float v1 instead of clamping in v4.
    {
        const std::string path = tempDir.filePath("test_scale_fallback_v1.fic");
        const fic::Image src = makeSampleImage(32, 32, 1);
        fic::CompressionParams params;
        params.rangeSize = 4;
        params.domainStep = 4;
        fic::CompressedImage enc = fic::encode(src, params);
        enc.channels[0][0].scale = 1.25f;

        std::string err;
        check(fic::saveCompressed(enc, path, &err), "out-of-range scale save succeeded");
        check(readVersionByte(path) == 1u, "out-of-range scale falls back to v1");
        fic::CompressedImage loaded;
        check(fic::loadCompressed(path, loaded, &err), "out-of-range scale load succeeded");
        check(std::fabs(loaded.channels[0][0].scale - 1.25f) < 1e-6f, "out-of-range scale preserved exactly");
    }
}

void testComputeBackend() {
    const fic::HardwareInfo& hw = fic::detectHardware();
    check(!hw.vendorName.empty(), "detectHardware returns non-empty vendor name");
    check(!hw.deviceName.empty(), "detectHardware returns non-empty device name");
    check(!hw.summary.empty(), "detectHardware returns non-empty summary");
    check(hw.cpuThreads >= 1, "detectHardware reports >= 1 CPU thread");
    check(fic::isBackendAvailable(fic::ComputeBackend::Cpu), "CPU backend is always available");
    check(fic::isBackendAvailable(hw.preferredBackend), "preferred backend is available");
    check(fic::resolveBackend(fic::ComputeBackend::Auto) == hw.preferredBackend, "resolveBackend(Auto) returns preferred backend");
    check(fic::resolveBackend(fic::ComputeBackend::Cpu) == fic::ComputeBackend::Cpu, "resolveBackend(Cpu) returns Cpu");

    // Unavailable backends must fall back to Cpu.
    const fic::ComputeBackend allBackends[] = {
        fic::ComputeBackend::AppleAccelerate,
        fic::ComputeBackend::NvidiaCuda,
        fic::ComputeBackend::IntelOneMkl,
    };
    for (fic::ComputeBackend b : allBackends) {
        if (!fic::isBackendAvailable(b)) {
            check(fic::resolveBackend(b) == fic::ComputeBackend::Cpu, "unavailable backend falls back to Cpu");
        }
    }

    // Key parsing round-trip
    fic::ComputeBackend parsed = fic::ComputeBackend::Cpu;
    check(fic::parseBackendKey("auto", parsed) && parsed == fic::ComputeBackend::Auto, "parseBackendKey auto");
    check(fic::parseBackendKey("CPU", parsed) && parsed == fic::ComputeBackend::Cpu, "parseBackendKey CPU");
    check(fic::parseBackendKey("apple", parsed) && parsed == fic::ComputeBackend::AppleAccelerate, "parseBackendKey apple");
    check(fic::parseBackendKey("cuda", parsed) && parsed == fic::ComputeBackend::NvidiaCuda, "parseBackendKey cuda");
    check(fic::parseBackendKey("mkl", parsed) && parsed == fic::ComputeBackend::IntelOneMkl, "parseBackendKey mkl");
    check(!fic::parseBackendKey("unknown_backend", parsed), "parseBackendKey rejects invalid key");

    // Verify matrix multiplication returns false for Cpu and invalid inputs.
    {
        const float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float out[4] = {};
        check(!fic::matMulNT(fic::ComputeBackend::Cpu, 2, 2, 2, dummy, dummy, out), "matMulNT returns false for Cpu");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 0, 2, 2, dummy, dummy, out), "matMulNT rejects M=0");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 2, -1, 2, dummy, dummy, out), "matMulNT rejects N<0");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 2, 2, 0, dummy, dummy, out), "matMulNT rejects K=0");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 2, 2, 2, nullptr, dummy, out), "matMulNT rejects null A");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 2, 2, 2, dummy, nullptr, out), "matMulNT rejects null B");
        check(!fic::matMulNT(fic::ComputeBackend::Auto, 2, 2, 2, dummy, dummy, nullptr), "matMulNT rejects null C");
    }

    // Verify matrix multiplication matches reference and encode() parity for each accelerated backend.
    const fic::Image src = makeSampleImage(48, 48, 1); // 12x12 = 144 blocks (> 64, multi-tile)
    fic::CompressionParams cpuParams;
    cpuParams.rangeSize = 4;
    cpuParams.domainStep = 4;
    cpuParams.backend = fic::ComputeBackend::Cpu;
    const fic::CompressedImage cpuEnc = fic::encode(src, cpuParams);
    check(cpuEnc.hasValidShape(), "CPU encode valid");
    const double cpuPsnr = fic::computePsnr(src, fic::decode(cpuEnc, 6));

    // All-constant image (activeCount == 0 in every tile)
    fic::Image flatImg = makeSampleImage(32, 32, 1);
    std::fill(flatImg.channels[0].pixels.begin(), flatImg.channels[0].pixels.end(), 123.0f);

    // Mixed constant + textured multi-tile image
    fic::Image mixedImg = makeSampleImage(48, 48, 1);
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 48; ++x) {
            mixedImg.channels[0].at(x, y) = 42.0f;
        }
    }

    // Multi-channel YCbCr 4:2:0 image
    const fic::Image colorSrc = makeSampleImage(48, 48, 3);
    fic::CompressionParams ycbcrCpuParams = cpuParams;
    ycbcrCpuParams.colorSpace = fic::ColorSpace::YCbCr420;
    const fic::CompressedImage ycbcrCpuEnc = fic::encode(colorSrc, ycbcrCpuParams);
    const double ycbcrCpuPsnr = fic::computePsnr(colorSrc, fic::decode(ycbcrCpuEnc, 6));

    for (fic::ComputeBackend b : hw.availableBackends) {
        if (b == fic::ComputeBackend::Cpu) {
            continue;
        }
        if (b != fic::ComputeBackend::AppleMetal) {
            // Small square output check: C = A * B^T
            const float A[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; // 2x3
            const float B[6] = {7.0f, 8.0f, 9.0f, -1.0f, 0.5f, 2.0f}; // 2x3
            float C[4] = {};
            std::string err;
            check(fic::matMulNT(b, 2, 2, 3, A, B, C, &err), "accelerated matMulNT succeeded");
            check(std::fabs(C[0] - 50.0f) < 1e-4f, "matMulNT C[0,0]");
            check(std::fabs(C[1] - 6.0f) < 1e-4f, "matMulNT C[0,1]");
            check(std::fabs(C[2] - 122.0f) < 1e-4f, "matMulNT C[1,0]");
            check(std::fabs(C[3] - 10.5f) < 1e-4f, "matMulNT C[1,1]");

            // Non-square M != N with larger K
            constexpr int M = 3;
            constexpr int N = 5;
            constexpr int K = 16;
            std::vector<float> nA(M * K);
            std::vector<float> nB(N * K);
            std::vector<float> nC(M * N, 0.0f);
            for (int i = 0; i < M * K; ++i) nA[i] = static_cast<float>((i % 7) - 3) * 0.5f;
            for (int i = 0; i < N * K; ++i) nB[i] = static_cast<float>((i % 5) - 2) * 0.25f;
            check(fic::matMulNT(b, M, N, K, nA.data(), nB.data(), nC.data(), &err), "non-square matMulNT succeeded");
            bool nonSqOk = true;
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < N; ++c) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        ref += nA[r * K + k] * nB[c * K + k];
                    }
                    if (std::fabs(nC[r * N + c] - ref) > 1e-4f) {
                        nonSqOk = false;
                    }
                }
            }
            check(nonSqOk, "non-square matMulNT matches reference");
        } else {
            // Confirm matMulNT returns false for Metal (uses fused encodePlaneMetal instead).
            const float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float out[4] = {};
            check(!fic::matMulNT(b, 2, 2, 2, dummy, dummy, out), "matMulNT returns false for AppleMetal");

            // Also verify Metal generic kernel (rangeSize = 8) matches CPU encode
            fic::CompressionParams r8Cpu = cpuParams;
            r8Cpu.rangeSize = 8;
            r8Cpu.domainStep = 4;
            const fic::CompressedImage r8CpuEnc = fic::encode(src, r8Cpu);
            const double r8CpuPsnr = fic::computePsnr(src, fic::decode(r8CpuEnc, 6));

            fic::CompressionParams r8Metal = r8Cpu;
            r8Metal.backend = b;
            const fic::CompressedImage r8MetalEnc = fic::encode(src, r8Metal);
            check(r8MetalEnc.hasValidShape(), "Metal r=8 generic encode valid");
            check(r8MetalEnc.backendUsed == b, "Metal r=8 records AppleMetal backend");
            const double r8MetalPsnr = fic::computePsnr(src, fic::decode(r8MetalEnc, 6));
            check(std::fabs(r8MetalPsnr - r8CpuPsnr) < 0.1, "Metal r=8 PSNR matches CPU");
        }

        // Multi-tile encode + monotonic progress callback
        fic::CompressionParams accParams = cpuParams;
        accParams.backend = b;
        int prevDone = 0;
        int lastTotal = 0;
        bool monotonic = true;
        const fic::CompressedImage accEnc = fic::encode(
            src,
            accParams,
            [&](int done, int total) {
                if (done < prevDone) {
                    monotonic = false;
                }
                prevDone = done;
                lastTotal = total;
            });
        check(accEnc.hasValidShape(), "accelerated encode valid");
        check(accEnc.backendUsed == b, "encoded image records actual backend used");
        check(monotonic && lastTotal > 0 && prevDone == lastTotal, "accelerated progress is monotonic and completes");
        const double accPsnr = fic::computePsnr(src, fic::decode(accEnc, 6));
        check(std::fabs(accPsnr - cpuPsnr) < 0.05, "accelerated encode PSNR matches CPU encode");

        // All-constant image (activeCount == 0)
        const fic::CompressedImage flatEnc = fic::encode(flatImg, accParams);
        check(flatEnc.hasValidShape(), "accelerated flat image encode valid");
        check(flatEnc.channels[0][0].scale == 0.0f && std::fabs(flatEnc.channels[0][0].offset - 123.0f) < 1e-4f,
              "accelerated flat image sets scale=0 and offset=mean");

        // Mixed constant/textured multi-tile image
        const fic::CompressedImage mixedEnc = fic::encode(mixedImg, accParams);
        check(mixedEnc.hasValidShape(), "accelerated mixed image encode valid");

        // Multi-channel YCbCr 4:2:0 parity
        fic::CompressionParams ycbcrAccParams = ycbcrCpuParams;
        ycbcrAccParams.backend = b;
        const fic::CompressedImage ycbcrAccEnc = fic::encode(colorSrc, ycbcrAccParams);
        check(ycbcrAccEnc.hasValidShape(), "accelerated YCbCr420 encode valid");
        const double ycbcrAccPsnr = fic::computePsnr(colorSrc, fic::decode(ycbcrAccEnc, 6));
        check(std::fabs(ycbcrAccPsnr - ycbcrCpuPsnr) < 0.05, "accelerated YCbCr420 PSNR matches CPU");

        // Cancellation flag returns empty result
        std::atomic<bool> cancelFlag{true};
        const fic::CompressedImage cancelledEnc = fic::encode(src, accParams, nullptr, &cancelFlag);
        check(cancelledEnc.empty(), "accelerated encode respects cancelFlag");
    }

#if defined(FIC_HAVE_ACCELERATE)
    check(fic::isBackendAvailable(fic::ComputeBackend::AppleAccelerate), "Apple Accelerate is available when FIC_HAVE_ACCELERATE is defined");
#endif
#if defined(FIC_HAVE_METAL)
    if (!fic::isBackendAvailable(fic::ComputeBackend::AppleMetal)) {
        std::cout << "[SKIP] Apple Metal runtime device unavailable in this environment.\n";
    }
#endif
}

void testCpuBatchAndSimdEdgeCases() {
    // 1. Odd rangeSize (3 and 5) exercises block lengths that are not a multiple of 8.
    for (int r : {3, 5, 8}) {
        const int w = r * 5; // 5 blocks wide -> totalBlocks = 25 (not multiple of 4)
        const int h = r * 5;
        const fic::Image src = makeSampleImage(w, h, 1);
        fic::CompressionParams params;
        params.rangeSize = r;
        params.domainStep = 2;
        params.backend = fic::ComputeBackend::Cpu;
        params.threads = 4;

        const fic::CompressedImage enc = fic::encode(src, params);
        check(enc.hasValidShape() && enc.totalBlocks() == 25, "odd/partial batch encode valid");
        check(!fic::decode(enc, 4).empty(), "odd/partial batch decode valid");
    }

    // 2. Mixed flat + active blocks inside the same 4-block batch (activeCount in {1, 2, 3}).
    {
        fic::Image mixed = makeSampleImage(16, 16, 1); // 4x4 = 16 blocks (4 batches of 4)
        auto flattenBlock = [&](int gx, int gy, float val) {
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    mixed.channels[0].at(gx * 4 + x, gy * 4 + y) = val;
                }
            }
        };
        flattenBlock(0, 0, 100.0f); flattenBlock(1, 0, 100.0f); flattenBlock(2, 0, 100.0f);
        flattenBlock(0, 1, 120.0f); flattenBlock(1, 1, 120.0f);
        flattenBlock(0, 2, 140.0f);

        fic::CompressionParams params;
        params.rangeSize = 4;
        params.domainStep = 4;
        params.backend = fic::ComputeBackend::Cpu;
        const fic::CompressedImage enc = fic::encode(mixed, params);
        check(enc.hasValidShape(), "mixed flat/active batch encode valid");
        check(!fic::decode(enc, 4).empty(), "mixed flat/active batch decode valid");
    }

    // 3. All-constant image (bestIdx == -1, PSNR == Inf).
    {
        fic::Image flat = makeSampleImage(16, 16, 1);
        std::fill(flat.channels[0].pixels.begin(), flat.channels[0].pixels.end(), 123.0f);
        fic::CompressionParams params;
        params.backend = fic::ComputeBackend::Cpu;
        const fic::CompressedImage enc = fic::encode(flat, params);
        check(enc.hasValidShape(), "all-constant image encode valid");
        const fic::Image dec = fic::decode(enc, 4);
        check(std::isinf(fic::computePsnr(flat, dec)), "all-constant image PSNR is Inf");
    }

    // 4. Multi-threaded CPU progress callback is strictly monotonic and ends at totalBlocks.
    {
        const fic::Image src = makeSampleImage(64, 64, 1); // 256 blocks
        fic::CompressionParams params;
        params.rangeSize = 4;
        params.domainStep = 4;
        params.backend = fic::ComputeBackend::Cpu;
        params.threads = 4;

        int lastDone = 0;
        int seenTotal = 0;
        bool strictMonotonic = true;
        const fic::CompressedImage enc = fic::encode(src, params, [&](int done, int total) {
            seenTotal = total;
            if (done <= lastDone) {
                strictMonotonic = false;
            }
            lastDone = done;
        });
        check(enc.hasValidShape(), "progress test encode valid");
        check(strictMonotonic && lastDone == 256 && seenTotal == 256,
              "CPU monotonicProgress is strictly increasing and ends at totalBlocks");
    }

    // 5. CPU cancellation flag returns empty CompressedImage.
    {
        const fic::Image src = makeSampleImage(32, 32, 1);
        fic::CompressionParams params;
        params.backend = fic::ComputeBackend::Cpu;
        std::atomic<bool> cancel{true};
        const fic::CompressedImage enc = fic::encode(src, params, nullptr, &cancel);
        check(enc.empty(), "CPU encode respects pre-set cancelFlag");
    }
}

// Compares both CPU kernels and the full encoder with a straightforward search
// that applies symmetries on the domain side, as the decoder does.
void testCpuSearchMatchesBruteForce() {
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> noise(0, 255);
    constexpr float kMaxScale = 0.99f;

    for (const int r : {2, 3, 4, 5, 8}) {
        for (const int step : {1, 3, 4}) {
            fic::Image src = makeSampleImage(r * 7, r * 6, 1);
            fic::GrayImage& img = src.channels[0];
            for (float& v : img.pixels) {
                v = static_cast<float>(noise(rng));
            }
            // Flat corner so the pool drops some domains and lanes shift.
            for (int y = 0; y < r * 3; ++y) {
                for (int x = 0; x < r * 3; ++x) {
                    img.at(x, y) = 50.0f;
                }
            }

            const int len = r * r;
            const int blocks = 7 * 6;
            std::vector<float> ranges(static_cast<std::size_t>(blocks) * len);
            std::vector<double> normSq(blocks, 0.0);
            std::vector<double> expected(blocks);
            for (int b = 0; b < blocks; ++b) {
                float* rc = ranges.data() + static_cast<std::size_t>(b) * len;
                double sum = 0.0;
                for (int i = 0; i < len; ++i) {
                    rc[i] = img.at(b % 7 * r + i % r, b / 7 * r + i / r);
                    sum += rc[i];
                }
                for (int i = 0; i < len; ++i) {
                    rc[i] -= static_cast<float>(sum / len);
                    normSq[b] += static_cast<double>(rc[i]) * rc[i];
                }
                expected[b] = normSq[b];
            }

            std::vector<float> dom(len);
            for (int dy = 0; dy + 2 * r <= img.height; dy += step) {
                for (int dx = 0; dx + 2 * r <= img.width; dx += step) {
                    fic::detail::downsampleDomain(img, dx, dy, r, dom.data());
                    double mean = 0.0;
                    for (float v : dom) mean += v / len;
                    double dn = 0.0;
                    for (float v : dom) dn += (v - mean) * (v - mean);
                    if (dn <= 1e-6) continue;
                    for (int sym = 0; sym < 8; ++sym) {
                        for (int b = 0; b < blocks; ++b) {
                            double dot = 0.0;
                            for (int i = 0; i < len; ++i) {
                                int ox = 0;
                                int oy = 0;
                                fic::detail::applySymmetry(sym, i % r, i / r, r, ox, oy);
                                dot += (dom[i] - mean) * ranges[static_cast<std::size_t>(b) * len + oy * r + ox];
                            }
                            const double s = std::clamp(dot / dn, -double(kMaxScale), double(kMaxScale));
                            expected[b] = std::min(expected[b], normSq[b] - 2.0 * s * dot + s * s * dn);
                        }
                    }
                }
            }

            const auto near = [&](double err, int b) {
                return std::fabs(err - expected[b]) <= 1e-4 * normSq[b] + 1e-2;
            };

            // Error of the block rebuilt from a transform, as the decoder applies it.
            const auto rebuildError = [&](const fic::BlockTransform& t, int b) {
                fic::detail::downsampleDomain(img, t.domainX, t.domainY, r, dom.data());
                double err = 0.0;
                for (int i = 0; i < len; ++i) {
                    int ox = 0;
                    int oy = 0;
                    fic::detail::applySymmetry(t.symmetry, i % r, i / r, r, ox, oy);
                    const double diff = t.scale * dom[i] + t.offset - img.at(b % 7 * r + ox, b / 7 * r + oy);
                    err += diff * diff;
                }
                return err;
            };

            const auto pool = fic::detail::buildCompactDomainPool(img, r, step);
            check(pool.valid && pool.domainCount > 0, "compact pool builds");
            for (const auto level : {fic::detail::SimdLevel::Portable, fic::detail::detectSimdLevel()}) {
                std::vector<float> scratch;
                std::vector<fic::detail::RangeMatch> out(blocks);
                check(fic::detail::searchCompactPool(
                          pool, ranges.data(), blocks, kMaxScale, level, nullptr, scratch, out.data()),
                      "compact pool search completes");
                bool ok = true;
                for (int b = 0; b < blocks; ++b) {
                    const fic::detail::RangeMatch& m = out[b];
                    ok = ok && near(normSq[b] + m.score, b);
                    // The score alone would miss a wrong domain, symmetry, or scale.
                    fic::BlockTransform t;
                    const int rx = b % 7 * r;
                    const int ry = b / 7 * r;
                    t.offset = img.at(rx, ry) - ranges[static_cast<std::size_t>(b) * len]; // Block mean
                    if (m.domainIndex >= 0) {
                        t.domainX = pool.domainX[m.domainIndex];
                        t.domainY = pool.domainY[m.domainIndex];
                        t.symmetry = m.symmetry;
                        t.scale = m.scale;
                        t.offset -= m.scale * pool.means[m.domainIndex];
                    }
                    ok = ok && near(rebuildError(t, b), b);
                }
                check(ok, "CPU kernel match reproduces brute-force error");
            }

            // Canonical orientation must not change exhaustive results. The fast search
            // must also be exhaustive when its 4 rows cannot reach 1024 candidates;
            // with larger pools it may be worse than optimal but must stay consistent.
            const auto classifiedPool = fic::detail::buildCompactDomainPool(img, r, step, nullptr, true);
            check(classifiedPool.valid && classifiedPool.domainCount == pool.domainCount,
                  "classified pool keeps every non-flat domain");
            for (const bool fast : {false, true}) {
                std::vector<float> scratch;
                std::vector<fic::detail::RangeMatch> out(blocks);
                const auto level = fic::detail::detectSimdLevel();
                const bool done = fast
                    ? fic::detail::searchClassifiedPool(
                        classifiedPool, ranges.data(), blocks, kMaxScale, 2, level, nullptr, scratch, out.data())
                    : fic::detail::searchCompactPool(
                        classifiedPool, ranges.data(), blocks, kMaxScale, level, nullptr, scratch, out.data());
                const bool exhaustive = !fast || pool.domainCount * 4 < 1024;
                bool ok = done;
                for (int b = 0; b < blocks && ok; ++b) {
                    const fic::detail::RangeMatch& m = out[b];
                    fic::BlockTransform t;
                    t.offset = img.at(b % 7 * r, b / 7 * r) - ranges[static_cast<std::size_t>(b) * len];
                    if (m.domainIndex >= 0) {
                        t.domainX = classifiedPool.domainX[m.domainIndex];
                        t.domainY = classifiedPool.domainY[m.domainIndex];
                        t.symmetry = m.symmetry;
                        t.scale = m.scale;
                        t.offset -= m.scale * classifiedPool.means[m.domainIndex];
                    }
                    const double tol = 1e-4 * normSq[b] + 1e-2;
                    const double err = normSq[b] + m.score;
                    ok = std::fabs(rebuildError(t, b) - err) <= tol
                        && err >= expected[b] - tol && (!exhaustive || near(err, b));
                }
                check(ok, "classified pool search matches brute force");
            }

            // End to end: the stored transform must reproduce the optimal error.
            for (const int threads : {1, 4}) {
                fic::CompressionParams params;
                params.rangeSize = r;
                params.domainStep = step;
                params.maxScale = kMaxScale;
                params.threads = threads;
                params.backend = fic::ComputeBackend::Cpu;
                const fic::CompressedImage enc = fic::encode(src, params);
                check(enc.hasValidShape(), "brute-force comparison encode valid");
                if (!enc.hasValidShape()) continue;
                bool ok = true;
                for (int b = 0; b < blocks; ++b) {
                    ok = ok && near(rebuildError(enc.channels[0][b], b), b);
                }
                check(ok, "encoded transform error matches brute force");
            }
        }
    }

    // maxScale = 0 leaves only constant blocks, which must keep the block mean.
    fic::Image src = makeSampleImage(16, 16, 1);
    fic::CompressionParams params;
    params.maxScale = 0.0f;
    params.backend = fic::ComputeBackend::Cpu;
    const fic::CompressedImage enc = fic::encode(src, params);
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        sum += src.channels[0].at(i % 4, i / 4);
    }
    check(enc.hasValidShape() && enc.channels[0][0].scale == 0.0f
              && std::fabs(enc.channels[0][0].offset - sum / 16.0f) < 1e-3f,
          "maxScale=0 encodes the block mean");

    // A 1px checkerboard downsamples to flat domains while its range blocks are not flat.
    fic::Image checker = makeSampleImage(32, 32, 1);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            checker.channels[0].at(x, y) = ((x + y) % 2 == 0) ? 0.0f : 200.0f;
        }
    }
    for (const auto backend : {fic::ComputeBackend::Cpu, fic::ComputeBackend::Auto}) {
        fic::CompressionParams checkerParams;
        checkerParams.backend = backend;
        const fic::CompressedImage checkerEnc = fic::encode(checker, checkerParams);
        check(checkerEnc.hasValidShape() && checkerEnc.channels[0][0].scale == 0.0f
                  && std::fabs(checkerEnc.channels[0][0].offset - 100.0f) < 1e-3f,
              "all-flat domain pool encodes the block mean");
    }

    // Non-finite pixels must not leak into transforms and invalidate the encoding.
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        for (const auto backend : {fic::ComputeBackend::Cpu, fic::ComputeBackend::Auto}) {
            fic::Image badImg = makeSampleImage(32, 32, 1);
            badImg.channels[0].at(1, 1) = bad;
            fic::CompressionParams badParams;
            badParams.backend = backend;
            check(fic::encode(badImg, badParams).hasValidShape(), "non-finite pixel keeps encoding valid");
        }
    }

    const std::atomic<bool> cancelled{true};
    check(!fic::detail::buildCompactDomainPool(src.channels[0], 4, 1, &cancelled).valid,
          "compact pool build respects cancelFlag");
}

// Checks that the fast search finds the best candidate among exactly those domains
// whose transformed quadrant order equals the range's order or its reverse.
void testClassifiedSearch() {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> noise(0.0f, 255.0f); // Continuous, so no quadrant ties
    constexpr float kMaxScale = 0.99f;
    constexpr int kRanges = 24;

    for (const int r : {4, 5}) {
        fic::GrayImage img;
        img.width = 150;
        img.height = 150;
        img.pixels.resize(150u * 150u);
        for (float& v : img.pixels) {
            v = noise(rng);
        }
        const int len = r * r;

        // Brightness rank of each quadrant, ignoring the middle row/column of odd sizes.
        const auto quadrantRanks = [r](const std::vector<float>& block) {
            float sum[4] = {};
            for (int y = 0; y < r; ++y) {
                for (int x = 0; x < r; ++x) {
                    if (2 * x + 1 != r && 2 * y + 1 != r) {
                        sum[(2 * y > r ? 2 : 0) + (2 * x > r ? 1 : 0)
                            + (2 * y == r ? 2 : 0) + (2 * x == r ? 1 : 0)] += block[y * r + x];
                    }
                }
            }
            std::vector<int> ranks(4, 0);
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    ranks[a] += sum[b] < sum[a] ? 1 : 0;
                }
            }
            return ranks;
        };

        std::vector<float> ranges(static_cast<std::size_t>(kRanges) * len);
        std::vector<std::vector<int>> rangeRanks;
        for (int b = 0; b < kRanges; ++b) {
            std::vector<float> block(len);
            float mean = 0.0f;
            for (int i = 0; i < len; ++i) {
                block[i] = img.at(b * r + i % r, b * r + i / r);
                mean += block[i] / static_cast<float>(len);
            }
            for (int i = 0; i < len; ++i) {
                block[i] -= mean;
                ranges[static_cast<std::size_t>(b) * len + i] = block[i];
            }
            rangeRanks.push_back(quadrantRanks(block));
        }

        std::vector<double> expected(kRanges, 0.0);
        std::vector<float> dom(len);
        std::vector<float> placed(len);
        for (int dy = 0; dy + 2 * r <= img.height; dy += 2) {
            for (int dx = 0; dx + 2 * r <= img.width; dx += 2) {
                fic::detail::downsampleDomain(img, dx, dy, r, dom.data());
                double mean = 0.0;
                for (float v : dom) mean += v / len;
                for (int sym = 0; sym < 8; ++sym) {
                    double dn = 0.0;
                    for (int i = 0; i < len; ++i) {
                        int ox = 0;
                        int oy = 0;
                        fic::detail::applySymmetry(sym, i % r, i / r, r, ox, oy);
                        placed[oy * r + ox] = static_cast<float>(dom[i] - mean);
                        dn += (dom[i] - mean) * (dom[i] - mean);
                    }
                    const std::vector<int> ranks = quadrantRanks(placed);
                    std::vector<int> reversed(4);
                    for (int q = 0; q < 4; ++q) reversed[q] = 3 - ranks[q];
                    for (int b = 0; b < kRanges; ++b) {
                        if (ranks != rangeRanks[b] && reversed != rangeRanks[b]) continue;
                        double dot = 0.0;
                        for (int i = 0; i < len; ++i) {
                            dot += static_cast<double>(placed[i]) * ranges[static_cast<std::size_t>(b) * len + i];
                        }
                        const double s = std::clamp(dot / dn, -double(kMaxScale), double(kMaxScale));
                        expected[b] = std::min(expected[b], s * s * dn - 2.0 * s * dot);
                    }
                }
            }
        }

        const auto pool = fic::detail::buildCompactDomainPool(img, r, 2, nullptr, true);
        std::vector<float> scratch;
        for (const auto level : {fic::detail::SimdLevel::Portable, fic::detail::detectSimdLevel()}) {
            std::vector<std::vector<fic::detail::RangeMatch>> results;
            for (int orderings = 1; orderings <= 4; ++orderings) {
                results.emplace_back(kRanges);
                check(fic::detail::searchClassifiedPool(
                          pool, ranges.data(), kRanges, kMaxScale, orderings, level, nullptr,
                          scratch, results.back().data()),
                      "classified search completes");
            }
            std::vector<fic::detail::RangeMatch> full(kRanges);
            fic::detail::searchCompactPool(
                pool, ranges.data(), kRanges, kMaxScale, level, nullptr, scratch, full.data());

            bool matches = true;
            bool improves = true;
            int worseThanFull = 0;
            for (int b = 0; b < kRanges; ++b) {
                const double tol = 1e-4 * std::fabs(expected[b]) + 1e-2;
                matches = matches && std::fabs(results[0][b].score - expected[b]) <= tol;
                for (int k = 1; k < 4; ++k) {
                    improves = improves && results[k][b].score <= results[k - 1][b].score + tol;
                }
                improves = improves && full[b].score <= results[3][b].score + tol;
                worseThanFull += results[0][b].score > full[b].score + tol ? 1 : 0;
            }
            check(matches, "fast search finds the best candidate of the same quadrant order");
            check(improves, "extra orderings only add candidates");
            check(worseThanFull > 0, "test exercises the pruned path, not the exhaustive fallback");
        }

        const std::atomic<bool> cancelled{true};
        std::vector<fic::detail::RangeMatch> out(kRanges);
        check(!fic::detail::searchClassifiedPool(
                  pool, ranges.data(), kRanges, kMaxScale, 2, fic::detail::detectSimdLevel(), &cancelled,
                  scratch, out.data()),
              "classified search respects cancelFlag");
    }

    // End to end: valid, CPU-only, independent of thread count, and close to full quality.
    fic::Image src = makeSampleImage(200, 200, 1);
    for (int y = 0; y < 200; ++y) {
        for (int x = 0; x < 200; ++x) {
            src.channels[0].at(x, y) = 128.0f
                + 60.0f * std::sin(0.11f * static_cast<float>(x) + 0.0007f * static_cast<float>(x * y))
                + 50.0f * std::cos(0.17f * static_cast<float>(y));
        }
    }
    fic::CompressionParams params;
    params.backend = fic::ComputeBackend::Cpu;
    const double fullPsnr = fic::computePsnr(src, fic::decode(fic::encode(src, params)));
    params.backend = fic::ComputeBackend::Auto;
    params.searchMode = fic::SearchMode::Fast;
    params.threads = 1;
    const fic::CompressedImage one = fic::encode(src, params);
    params.threads = 4;
    const fic::CompressedImage four = fic::encode(src, params);
    check(one.hasValidShape() && four.hasValidShape(), "fast encode valid");
    check(one.backendUsed == fic::ComputeBackend::Cpu, "fast encode reports the CPU backend");
    check(fic::computePsnr(src, fic::decode(one)) > fullPsnr - 1.0, "fast encode stays close to full PSNR");
    bool same = one.totalBlocks() == four.totalBlocks();
    for (std::size_t i = 0; same && i < one.channels[0].size(); ++i) {
        const auto& a = one.channels[0][i];
        const auto& b = four.channels[0][i];
        same = a.domainX == b.domainX && a.domainY == b.domainY && a.symmetry == b.symmetry
            && a.scale == b.scale && a.offset == b.offset;
    }
    check(same, "fast encode does not depend on thread count");

    fic::Image badImg = src;
    badImg.channels[0].at(9, 9) = std::numeric_limits<float>::quiet_NaN();
    check(fic::encode(badImg, params).hasValidShape(), "fast encode handles non-finite pixels");
}

void testParallelRows() {
    constexpr std::size_t kBig = fic::detail::kMinPixelsPerThread;
    for (const int rows : {0, 1, 2, 7, 100}) {
        for (const int threads : {0, 1, 3, 16, 200}) {
            for (const std::size_t pixelsPerRow : {std::size_t{1}, kBig}) {
                std::vector<std::atomic<int>> visits(rows);
                std::atomic<int> calls{0};
                fic::detail::parallelRows(rows, pixelsPerRow, threads, [&](int begin, int end) {
                    ++calls;
                    for (int i = begin; i < end; ++i) ++visits[i];
                });
                bool once = true;
                for (const auto& v : visits) once = once && v == 1;
                check(once, "parallelRows visits every row exactly once");
                if (threads > 0) {
                    const int expected = pixelsPerRow == kBig ? std::min(threads, rows) : std::min(1, rows);
                    check(calls == expected, "parallelRows splits by thread limit and work size");
                }
            }
        }
    }
}

// Compares the decoder with a direct implementation of the decoding formula.
void testDecodeMatchesReference() {
    std::mt19937 rng(7);
    for (const auto colorSpace : {fic::ColorSpace::Grayscale, fic::ColorSpace::Rgb, fic::ColorSpace::YCbCr420}) {
        for (const int r : {2, 3, 4, 8}) {
            fic::CompressedImage enc;
            enc.rangeSize = r;
            enc.domainSize = r * 2;
            enc.domainStep = 1;
            enc.colorSpace = colorSpace;
            enc.width = 400 / (r * 2) * (r * 2); // Large enough to use several threads
            enc.height = 360 / (r * 2) * (r * 2);
            enc.channels.resize(colorSpace == fic::ColorSpace::Grayscale ? 1 : 3);
            for (int c = 0; c < enc.channelCount(); ++c) {
                enc.channels[c].resize(enc.expectedBlocksForChannel(c));
                for (auto& t : enc.channels[c]) {
                    t.domainX = static_cast<std::uint16_t>(rng() % (enc.planeWidth(c) - 2 * r + 1));
                    t.domainY = static_cast<std::uint16_t>(rng() % (enc.planeHeight(c) - 2 * r + 1));
                    t.symmetry = static_cast<std::uint8_t>(rng() % 8);
                    t.scale = static_cast<float>(static_cast<int>(rng() % 199) - 99) / 100.0f;
                    t.offset = static_cast<float>(rng() % 256);
                }
            }

            std::vector<fic::GrayImage> planes(enc.channelCount());
            for (int c = 0; c < enc.channelCount(); ++c) {
                fic::GrayImage& cur = planes[c];
                cur.width = enc.planeWidth(c);
                cur.height = enc.planeHeight(c);
                cur.pixels.assign(static_cast<std::size_t>(cur.width) * cur.height, 128.0f);
                std::vector<float> dom(static_cast<std::size_t>(r) * r);
                for (int iter = 0; iter < 3; ++iter) {
                    fic::GrayImage next = cur;
                    for (std::size_t b = 0; b < enc.channels[c].size(); ++b) {
                        const auto& t = enc.channels[c][b];
                        fic::detail::downsampleDomain(cur, t.domainX, t.domainY, r, dom.data());
                        const int rx = static_cast<int>(b) % enc.gridWidth(c) * r;
                        const int ry = static_cast<int>(b) / enc.gridWidth(c) * r;
                        for (int i = 0; i < r * r; ++i) {
                            int ox = 0;
                            int oy = 0;
                            fic::detail::applySymmetry(t.symmetry, i % r, i / r, r, ox, oy);
                            next.at(rx + ox, ry + oy) = std::clamp(t.scale * dom[i] + t.offset, 0.0f, 255.0f);
                        }
                    }
                    cur = std::move(next);
                }
            }

            fic::Decoder single(enc, 1);
            fic::Decoder multi(enc, 5);
            fic::Image reused = makeSampleImage(8, 8, 1); // Wrong shape on purpose
            for (int iter = 0; iter < 3; ++iter) {
                single.stepOne();
                multi.stepOne();
                multi.currentImage(reused);
            }
            const fic::Image one = single.currentImage();
            check(one.hasValidShape() && reused.hasValidShape(), "reference decode shapes valid");
            bool sameThreads = one.channelCount() == reused.channelCount();
            for (int c = 0; sameThreads && c < one.channelCount(); ++c) {
                sameThreads = one.channels[c].pixels == reused.channels[c].pixels;
            }
            check(sameThreads, "decode output does not depend on thread count or buffer reuse");

            const auto chroma = [](const fic::GrayImage& p, int x, int y) {
                const float fx = std::clamp((x + 0.5f) / 2.0f - 0.5f, 0.0f, p.width - 1.0f);
                const float fy = std::clamp((y + 0.5f) / 2.0f - 0.5f, 0.0f, p.height - 1.0f);
                const int x0 = static_cast<int>(fx);
                const int y0 = static_cast<int>(fy);
                const int x1 = std::min(x0 + 1, p.width - 1);
                const int y1 = std::min(y0 + 1, p.height - 1);
                const float top = p.at(x0, y0) + (p.at(x1, y0) - p.at(x0, y0)) * (fx - x0);
                const float bot = p.at(x0, y1) + (p.at(x1, y1) - p.at(x0, y1)) * (fx - x0);
                return top + (bot - top) * (fy - y0) - 128.0f;
            };
            float maxDiff = 0.0f;
            for (int y = 0; y < enc.height; ++y) {
                for (int x = 0; x < enc.width; ++x) {
                    float expected[3] = {};
                    if (colorSpace == fic::ColorSpace::YCbCr420) {
                        const float luma = planes[0].at(x, y);
                        const float cb = chroma(planes[1], x, y);
                        const float cr = chroma(planes[2], x, y);
                        expected[0] = luma + 1.402f * cr;
                        expected[1] = luma - 0.344136f * cb - 0.714136f * cr;
                        expected[2] = luma + 1.772f * cb;
                    } else {
                        for (int c = 0; c < enc.channelCount(); ++c) expected[c] = planes[c].at(x, y);
                    }
                    for (int c = 0; c < one.channelCount(); ++c) {
                        maxDiff = std::max(maxDiff, std::fabs(
                            std::clamp(expected[c], 0.0f, 255.0f) - one.channels[c].at(x, y)));
                    }
                }
            }
            check(maxDiff < 1e-2f, "decode matches the reference formula");
        }
    }
}

} // namespace

int main() {
    TempDir tempDir;
    testRoundTrip(tempDir, 1, "test_v4_gray.fic");
    testRoundTrip(tempDir, 3, "test_v4_rgb.fic");
    testInvalidShapesAndV2ChannelLimit(tempDir);
    testYCbCr420RoundTripAndValidation(tempDir);
    testStatefulDecoder();
    testLegacyV1V2V3AndScaleFallback(tempDir);
    testComputeBackend();
    testCpuBatchAndSimdEdgeCases();
    testCpuSearchMatchesBruteForce();
    testClassifiedSearch();
    testParallelRows();
    testDecodeMatchesReference();

    if (g_failures > 0) {
        std::cerr << g_failures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "All core codec tests passed.\n";
    return 0;
}
