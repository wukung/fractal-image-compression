#include "core/Codec.h"
#include "qt/ImageConv.h"
#include "qt/ImageIO.h"

#include <QImage>
#include <QTemporaryDir>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace {

int g_failures = 0;

void check(bool condition, const char* msg) {
    if (!condition) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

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
                const float v = (x * (3 + c * 2) + y * (5 - c)) % 256;
                plane.at(x, y) = v;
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

void testRoundTrip(int channels, std::uint32_t expectedVersion, const std::string& path) {
    const fic::Image src = makeSampleImage(32, 32, channels);
    fic::CompressionParams params;
    params.rangeSize = 4;
    params.domainStep = 4;

    const fic::CompressedImage enc = fic::encode(src, params);
    check(enc.hasValidShape(), "encoded image has valid shape");
    check(enc.channelCount() == channels, "encoded channel count matches");

    std::string err;
    check(fic::saveCompressed(enc, path, &err), "saveCompressed succeeded");
    check(readVersionByte(path) == expectedVersion, "saved .fic version matches");

    fic::CompressedImage loaded;
    check(fic::loadCompressed(path, loaded, &err), "loadCompressed succeeded");
    check(loaded.channelCount() == channels, "loaded channel count matches");
    check(loaded.width == enc.width && loaded.height == enc.height, "loaded dimensions match");
    check(loaded.totalBlocks() == enc.totalBlocks(), "loaded block count matches");

    const fic::Image decA = fic::decode(enc, 6);
    const fic::Image decB = fic::decode(loaded, 6);
    const double psnrA = fic::computePsnr(src, decA);
    const double psnrB = fic::computePsnr(src, decB);
    check(std::fabs(psnrA - psnrB) < 1e-6, "round-trip decode PSNR matches");

    std::remove(path.c_str());
}

void testToQImageChannelCounts() {
    check(!fic::qt::toQImage(makeSampleImage(16, 16, 1)).isNull(), "toQImage accepts 1 channel");
    check(!fic::qt::toQImage(makeSampleImage(16, 16, 3)).isNull(), "toQImage accepts 3 channels");
    check(fic::qt::toQImage(fic::Image{}).isNull(), "toQImage rejects 0 channels");
    check(fic::qt::toQImage(makeSampleImage(16, 16, 2)).isNull(), "toQImage rejects 2 channels");
    check(fic::qt::toQImage(makeSampleImage(16, 16, 4)).isNull(), "toQImage rejects 4 channels");
}

void testInvalidShapesAndV2ChannelLimit() {
    // Mismatched plane dimensions
    fic::Image mismatched = makeSampleImage(16, 16, 3);
    mismatched.channels[1].width = 8;
    mismatched.channels[1].pixels.resize(8 * 16);
    check(!mismatched.hasValidShape(), "Image detects mismatched plane dimensions");
    check(fic::encode(mismatched, {}).empty(), "encode rejects mismatched planes");
    check(fic::computePsnr(mismatched, makeSampleImage(16, 16, 3)) == 0.0, "computePsnr rejects mismatched planes");

    // Save/load rejection for invalid channel count in v2 header
    const std::string badPath = "test_bad_v2.fic";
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
    std::remove(badPath.c_str());

    // Oversized block count in v1 header must be rejected before allocating.
    const std::string badCountPath = "test_bad_count.fic";
    {
        std::ofstream out(badCountPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {1u, 16u, 16u, 4u, 8u, 4u, 0x7FFFFFFFu};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badCountPath, loaded, &err), "loadCompressed rejects oversized block count");
    std::remove(badCountPath.c_str());

    // Invalid header geometry (domainSize != 2 * rangeSize).
    const std::string badGeomPath = "test_bad_geom.fic";
    {
        std::ofstream out(badGeomPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t vals[] = {1u, 16u, 16u, 4u, 12u, 4u, 16u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badGeomPath, loaded, &err), "loadCompressed rejects mismatched domainSize");
    std::remove(badGeomPath.c_str());

    // Out-of-bounds domain coordinates in a valid-sized v1 payload.
    const std::string badCoordPath = "test_bad_coord.fic";
    {
        const fic::Image src = makeSampleImage(16, 16, 1);
        fic::CompressedImage enc = fic::encode(src, {});
        check(fic::saveCompressed(enc, badCoordPath, &err), "seed .fic written");
        enc.channels[0][0].domainX = 9; // maxDomainX = 16 - 8 = 8
        check(!enc.hasValidShape(), "hasValidShape rejects out-of-bounds domainX");
        // Overwrite first transform's domainX in the saved file.
        std::fstream patch(badCoordPath, std::ios::binary | std::ios::in | std::ios::out);
        patch.seekp(4 + 7 * sizeof(std::uint32_t));
        const std::uint16_t badDomainX = 9;
        patch.write(reinterpret_cast<const char*>(&badDomainX), sizeof(badDomainX));
    }
    check(!fic::loadCompressed(badCoordPath, loaded, &err), "loadCompressed rejects out-of-bounds domainX");
    std::remove(badCoordPath.c_str());

    // Overflowing rangeSize in header must be rejected before rangeSize * 2.
    const std::string badOverflowPath = "test_bad_overflow.fic";
    {
        std::ofstream out(badOverflowPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        const std::uint32_t badRange = static_cast<std::uint32_t>(std::numeric_limits<int>::max() / 2) + 1u;
        const std::uint32_t vals[] = {1u, 16u, 16u, badRange, 0u, 4u, 16u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badOverflowPath, loaded, &err), "loadCompressed rejects overflowing rangeSize");
    std::remove(badOverflowPath.c_str());

    // Valid header claiming huge block count with truncated payload must be rejected before resize.
    const std::string badTruncPath = "test_bad_trunc.fic";
    {
        std::ofstream out(badTruncPath, std::ios::binary);
        const char magic[4] = {'F', 'I', 'C', '1'};
        // 100000x100000, rangeSize=2 -> 2,500,000,000 blocks (~32.5 GB), no payload follows.
        const std::uint32_t vals[] = {1u, 100000u, 100000u, 2u, 4u, 4u, 2500000000u};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    check(!fic::loadCompressed(badTruncPath, loaded, &err), "loadCompressed rejects truncated huge payload");
    std::remove(badTruncPath.c_str());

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

    // toByte handles NaN/Inf cleanly without UB.
    check(fic::qt::toByte(std::numeric_limits<float>::quiet_NaN()) == 0, "toByte maps NaN to 0");
    check(fic::qt::toByte(std::numeric_limits<float>::infinity()) == 0, "toByte maps Inf to 0");
    check(fic::qt::toByte(-5.0f) == 0, "toByte clamps negative to 0");
    check(fic::qt::toByte(300.0f) == 255, "toByte clamps >255 to 255");

    // Invalid symmetry (>= 8) and non-finite scale/offset must be rejected.
    const std::string badTransformPath = "test_bad_transform.fic";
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

        // Save valid seed file and patch symmetry to 8.
        enc.channels[0][0].offset = 0.0f;
        check(fic::saveCompressed(enc, badTransformPath, &err), "seed transform .fic written");
        {
            std::fstream patch(badTransformPath, std::ios::binary | std::ios::in | std::ios::out);
            patch.seekp(4 + 7 * sizeof(std::uint32_t) + 2 * sizeof(std::uint16_t));
            const std::uint8_t badSym = 8;
            patch.write(reinterpret_cast<const char*>(&badSym), sizeof(badSym));
        }
        check(!fic::loadCompressed(badTransformPath, loaded, &err), "loadCompressed rejects symmetry >= 8");

        // Restore symmetry and patch scale to NaN.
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
    std::remove(badTransformPath.c_str());
}

void testImageIoFormatsAndRaw() {
    QTemporaryDir tempDir;
    check(tempDir.isValid(), "QTemporaryDir created");

    QImage sample(16, 16, QImage::Format_RGB888);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            sample.setPixelColor(x, y, QColor((x * 16) % 256, (y * 16) % 256, ((x + y) * 8) % 256));
        }
    }

    QString err;
    for (const char* ext : {"png", "jpg", "tif", "bmp"}) {
        const QString path = tempDir.filePath(QString("test_io_roundtrip.%1").arg(ext));
        check(fic::qt::saveImageFile(sample, path, &err), "saveImageFile succeeded");
        QImage loaded;
        check(fic::qt::loadImageFile(path, loaded, &err), "loadImageFile succeeded");
        check(loaded.width() == 16 && loaded.height() == 16, "loaded dimensions match");
        if (std::string(ext) == "png" || std::string(ext) == "bmp") {
            const QImage loadedRgb = loaded.convertToFormat(QImage::Format_RGB888);
            bool exact = true;
            for (int y = 0; y < 16 && exact; ++y) {
                if (std::memcmp(loadedRgb.constScanLine(y), sample.constScanLine(y), 16 * 3) != 0) {
                    exact = false;
                }
            }
            check(exact, "lossless PNG/BMP round-trip pixels match");
        }
    }

    check(fic::qt::defaultExtensionForFilter("JPEG (*.jpg *.jpeg)") == "jpg", "defaultExtensionForFilter JPEG");
    check(fic::qt::defaultExtensionForFilter("All Files (*)") == "", "defaultExtensionForFilter All Files empty");

    // Headerless raw grayscale and RGB round-trip.
    const QString rawGrayPath = tempDir.filePath("test_gray_16x16.raw");
    {
        std::ofstream out(rawGrayPath.toStdString(), std::ios::binary);
        for (int i = 0; i < 16 * 16; ++i) {
            const char v = static_cast<char>(i & 0xFF);
            out.write(&v, 1);
        }
    }
    QImage rawGray;
    check(fic::qt::loadRawImageFile(rawGrayPath, 16, 16, 1, rawGray, &err), "loadRawImageFile gray succeeded");
    check(rawGray.format() == QImage::Format_Grayscale8 && rawGray.width() == 16 && rawGray.height() == 16, "raw gray format/size match");
    bool grayPixelsOk = true;
    for (int y = 0; y < 16 && grayPixelsOk; ++y) {
        const uchar* line = rawGray.constScanLine(y);
        for (int x = 0; x < 16; ++x) {
            if (line[x] != static_cast<uchar>((y * 16 + x) & 0xFF)) {
                grayPixelsOk = false;
                break;
            }
        }
    }
    check(grayPixelsOk, "raw gray pixels match");
    check(!fic::qt::loadRawImageFile(rawGrayPath, 16, 16, 3, rawGray, &err), "loadRawImageFile rejects size mismatch");
    check(!fic::qt::loadRawImageFile(rawGrayPath, 8, 8, 1, rawGray, &err), "loadRawImageFile rejects larger-than-expected file");
    check(!fic::qt::loadRawImageFile(rawGrayPath, 16, 16, 2, rawGray, &err), "loadRawImageFile rejects invalid channels");
    check(!fic::qt::loadRawImageFile(rawGrayPath, 0, 16, 1, rawGray, &err), "loadRawImageFile rejects zero width");
    check(!fic::qt::loadRawImageFile(rawGrayPath, -4, 16, 1, rawGray, &err), "loadRawImageFile rejects negative width");
    check(!fic::qt::loadRawImageFile(tempDir.filePath("nonexistent_file.raw"), 16, 16, 1, rawGray, &err), "loadRawImageFile rejects missing file");

    const QString rawRgbPath = tempDir.filePath("test_rgb_8x8.raw");
    {
        std::ofstream out(rawRgbPath.toStdString(), std::ios::binary);
        for (int i = 0; i < 8 * 8 * 3; ++i) {
            const char v = static_cast<char>(i & 0xFF);
            out.write(&v, 1);
        }
    }
    QImage rawRgb;
    check(fic::qt::loadRawImageFile(rawRgbPath, 8, 8, 3, rawRgb, &err), "loadRawImageFile RGB succeeded");
    check(rawRgb.format() == QImage::Format_RGB888 && rawRgb.width() == 8 && rawRgb.height() == 8, "raw RGB format/size match");
    bool rgbPixelsOk = true;
    for (int y = 0; y < 8 && rgbPixelsOk; ++y) {
        const uchar* line = rawRgb.constScanLine(y);
        for (int x = 0; x < 8 * 3; ++x) {
            if (line[x] != static_cast<uchar>((y * 8 * 3 + x) & 0xFF)) {
                rgbPixelsOk = false;
                break;
            }
        }
    }
    check(rgbPixelsOk, "raw RGB pixels match");

    // Unaligned widths (row stride padding) for grayscale (5x4x1) and RGB (5x4x3).
    auto verifyRawPadded = [&](int w, int h, int ch, const char* filename, const char* label) {
        const QString p = tempDir.filePath(QString::fromLatin1(filename));
        {
            std::ofstream out(p.toStdString(), std::ios::binary);
            for (int i = 0; i < w * h * ch; ++i) {
                const char v = static_cast<char>((i * 7 + 13) & 0xFF);
                out.write(&v, 1);
            }
        }
        QImage img;
        check(fic::qt::loadRawImageFile(p, w, h, ch, img, &err), label);
        bool ok = (img.width() == w && img.height() == h);
        for (int y = 0; y < h && ok; ++y) {
            const uchar* line = img.constScanLine(y);
            for (int x = 0; x < w * ch; ++x) {
                const uchar expected = static_cast<uchar>(((y * w * ch + x) * 7 + 13) & 0xFF);
                if (line[x] != expected) {
                    ok = false;
                    break;
                }
            }
        }
        check(ok, label);
    };
    verifyRawPadded(5, 4, 1, "test_pad_gray_5x4.raw", "raw padded gray 5x4 pixels match");
    verifyRawPadded(5, 4, 3, "test_pad_rgb_5x4.raw", "raw padded RGB 5x4 pixels match");

    check(!fic::qt::saveImageFile(QImage(), tempDir.filePath("should_not_exist.png"), &err), "saveImageFile rejects null QImage");
    check(fic::qt::isHeaderlessRawExtension("frame.RAW"), "isHeaderlessRawExtension handles uppercase .RAW");
    check(fic::qt::isHeaderlessRawExtension("frame.bin"), "isHeaderlessRawExtension handles .bin");
    check(!fic::qt::isHeaderlessRawExtension("photo.png"), "isHeaderlessRawExtension rejects .png");
}

} // namespace

int main() {
    testRoundTrip(1, 1u, "test_v1_gray.fic");
    testRoundTrip(3, 2u, "test_v2_rgb.fic");
    testToQImageChannelCounts();
    testInvalidShapesAndV2ChannelLimit();
    testImageIoFormatsAndRaw();

    if (g_failures > 0) {
        std::cerr << g_failures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "All codec tests passed.\n";
    return 0;
}
