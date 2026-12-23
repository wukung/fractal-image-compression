#include "core/Codec.h"
#include "core/ComputeBackend.h"
#include "core/DomainPool.h"
#include "core/DomainSearch.h"
#include "core/backends/BlasBackend.h"
#include "core/backends/CpuBackend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <vector>

namespace fic {
namespace {

using detail::applySymmetry;
using detail::downsampleDomain;

constexpr char kMagic[4] = {'F', 'I', 'C', '1'};

std::filesystem::path pathFromUtf8(const std::string& utf8Path) {
    const auto* ptr = reinterpret_cast<const char8_t*>(utf8Path.data());
    return std::filesystem::path(std::u8string(ptr, ptr + utf8Path.size()));
}
constexpr std::uint32_t kFormatVersionV1 = 1;
constexpr std::uint32_t kFormatVersionV2 = 2;
constexpr std::uint32_t kFormatVersionV3 = 3;
constexpr std::uint32_t kFormatVersionV4 = 4; // Quantized bit-packed transforms
constexpr std::size_t kTransformSerializedBytes =
    sizeof(std::uint16_t) * 2 + sizeof(std::uint8_t) + sizeof(float) * 2;
constexpr int kSymBits = 3;
constexpr int kScaleBits = 6;       // 63 symmetric levels in [-0.99, +0.99], index 31 == 0.0
constexpr int kScaleMaxIndex = 62;
constexpr float kScaleQuantRange = 0.99f;
constexpr int kOffsetBits = 8;      // 256 levels in [-255.0, +510.0]
constexpr int kOffsetMaxIndex = 255;
constexpr float kOffsetQuantMin = -255.0f;
constexpr float kOffsetQuantMax = 510.0f;

int bitWidthForMax(std::uint32_t maxVal) noexcept {
    int bits = 0;
    while (maxVal > 0) {
        ++bits;
        maxVal >>= 1;
    }
    return bits;
}

class BitWriter {
public:
    void writeBits(int valueBits, int bits) {
        if (bits <= 0 || bits > 32) {
            return;
        }
        const std::uint32_t value = static_cast<std::uint32_t>(valueBits);
        for (int i = 0; i < bits; ++i) {
            const std::uint8_t bit = static_cast<std::uint8_t>((value >> i) & 1u);
            m_current |= static_cast<std::uint8_t>(bit << m_bitPos);
            ++m_bitPos;
            if (m_bitPos == 8) {
                m_bytes.push_back(m_current);
                m_current = 0;
                m_bitPos = 0;
            }
        }
    }

    std::vector<std::uint8_t> finish() {
        if (m_bitPos > 0) {
            m_bytes.push_back(m_current);
            m_current = 0;
            m_bitPos = 0;
        }
        return std::move(m_bytes);
    }

private:
    std::vector<std::uint8_t> m_bytes;
    std::uint8_t m_current = 0;
    int m_bitPos = 0;
};

class BitReader {
public:
    explicit BitReader(const std::vector<std::uint8_t>& bytes)
        : m_bytes(bytes) {}

    bool readBits(int bits, std::uint32_t& out) noexcept {
        if (bits < 0 || bits > 32) {
            return false;
        }
        std::uint32_t value = 0;
        for (int i = 0; i < bits; ++i) {
            if (m_bytePos >= m_bytes.size()) {
                return false;
            }
            const std::uint32_t bit = (m_bytes[m_bytePos] >> m_bitPos) & 1u;
            value |= (bit << i);
            ++m_bitPos;
            if (m_bitPos == 8) {
                ++m_bytePos;
                m_bitPos = 0;
            }
        }
        out = value;
        return true;
    }

private:
    const std::vector<std::uint8_t>& m_bytes;
    std::size_t m_bytePos = 0;
    int m_bitPos = 0;
};

std::uint32_t quantizeScale(float scale) noexcept {
    if (!std::isfinite(scale)) {
        return static_cast<std::uint32_t>(kScaleMaxIndex / 2); // 0.0
    }
    const float clamped = std::clamp(scale, -kScaleQuantRange, kScaleQuantRange);
    const float norm = (clamped + kScaleQuantRange) / (2.0f * kScaleQuantRange);
    return static_cast<std::uint32_t>(std::clamp(std::lround(norm * kScaleMaxIndex), 0L, static_cast<long>(kScaleMaxIndex)));
}

float dequantizeScale(std::uint32_t q) noexcept {
    if (q > static_cast<std::uint32_t>(kScaleMaxIndex)) {
        q = static_cast<std::uint32_t>(kScaleMaxIndex);
    }
    return -kScaleQuantRange + static_cast<float>(q) * (2.0f * kScaleQuantRange / static_cast<float>(kScaleMaxIndex));
}

std::uint32_t quantizeOffset(float offset) noexcept {
    if (!std::isfinite(offset)) {
        return 0;
    }
    const float clamped = std::clamp(offset, kOffsetQuantMin, kOffsetQuantMax);
    const float norm = (clamped - kOffsetQuantMin) / (kOffsetQuantMax - kOffsetQuantMin);
    return static_cast<std::uint32_t>(std::clamp(std::lround(norm * kOffsetMaxIndex), 0L, static_cast<long>(kOffsetMaxIndex)));
}

float dequantizeOffset(std::uint32_t q) noexcept {
    return kOffsetQuantMin + static_cast<float>(q) * ((kOffsetQuantMax - kOffsetQuantMin) / static_cast<float>(kOffsetMaxIndex));
}

std::optional<std::size_t> computeV4PayloadBytes(const CompressedImage& data) noexcept {
    constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t totalBits = 0;
    for (int c = 0; c < data.channelCount(); ++c) {
        const int maxDx = data.planeWidth(c) - data.domainSize;
        const int maxDy = data.planeHeight(c) - data.domainSize;
        if (maxDx < 0 || maxDy < 0
            || maxDx > static_cast<int>(std::numeric_limits<std::uint16_t>::max())
            || maxDy > static_cast<int>(std::numeric_limits<std::uint16_t>::max())) {
            return std::nullopt;
        }
        const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / data.domainStep));
        const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / data.domainStep));
        const std::uint64_t bitsPerBlock = static_cast<std::uint64_t>(bitsX + bitsY + kSymBits + kScaleBits + kOffsetBits);
        const std::uint64_t gw = static_cast<std::uint64_t>(data.gridWidth(c));
        const std::uint64_t gh = static_cast<std::uint64_t>(data.gridHeight(c));
        if (gw == 0 || gh == 0 || gw > kMaxU64 / gh) {
            return std::nullopt;
        }
        const std::uint64_t blocks = gw * gh;
        if (blocks > kMaxU64 / bitsPerBlock) {
            return std::nullopt;
        }
        const std::uint64_t chBits = blocks * bitsPerBlock;
        if (totalBits > kMaxU64 - chBits) {
            return std::nullopt;
        }
        totalBits += chBits;
    }

    const std::uint64_t payloadBytes = (totalBits / 8u) + ((totalBits % 8u) != 0u ? 1u : 0u);
    if (payloadBytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(payloadBytes);
}

bool canEncodeAsV4(const CompressedImage& data) noexcept {
    if (!data.hasValidHeader()) {
        return false;
    }
    for (int c = 0; c < data.channelCount(); ++c) {
        for (const auto& t : data.channels[c]) {
            if ((t.domainX % data.domainStep) != 0
                || (t.domainY % data.domainStep) != 0
                || !std::isfinite(t.scale)
                || std::fabs(t.scale) > kScaleQuantRange
                || !std::isfinite(t.offset)
                || t.offset < kOffsetQuantMin
                || t.offset > kOffsetQuantMax) {
                return false;
            }
        }
    }
    return true;
}

std::vector<BlockTransform> encodePlane(
    const GrayImage& input,
    const CompressionParams& params,
    int r,
    int step,
    float maxScale,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    ComputeBackend* backendUsedOut,
    std::string* errorOut) {

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;

    const bool usePluggableSearcher = !searchStrategySupportsAcceleratedBackend(params.searchStrategy);
    const ComputeBackend activeBackend = usePluggableSearcher
        ? ComputeBackend::Cpu
        : resolveBackend(params.backend);

    // Wrap onProgress so any fallback from an accelerated backend never emits
    // non-monotonic or out-of-order progress counts.
    const ProgressCallback monotonicProgress = detail::makeMonotonicProgress(onProgress);

    // 1. Fused Apple Metal GPU path (skips host DomainPool and dotMatrix completely).
    if (activeBackend == ComputeBackend::AppleMetal && input.width >= r * 2 && input.height >= r * 2) {
        std::vector<BlockTransform> metalTransforms;
        std::string metalErr;
        if (encodePlaneMetal(
                input.pixels.data(),
                input.width,
                input.height,
                r,
                step,
                maxScale,
                metalTransforms,
                monotonicProgress,
                cancelFlag,
                &metalErr)) {
            if (backendUsedOut) {
                *backendUsedOut = ComputeBackend::AppleMetal;
            }
            return metalTransforms;
        }
        std::cerr << "Warning: backend '" << backendName(activeBackend)
                  << "' failed; falling back to CPU";
        if (!metalErr.empty()) {
            std::cerr << " (" << metalErr << ")";
        }
        std::cerr << ".\n";
    }

    // 2. Shared 1D DomainPool for BLAS/GEMM and portable CPU backends.
    // Pluggable searchers may keep their own reordered copy of the pool, so
    // reserve half of the budget for it.
    const std::size_t memoryBudget = detail::domainMemoryBudgetBytes();
    const detail::DomainPool pool = detail::buildDomainPool(
        input, r, step, usePluggableSearcher ? memoryBudget / 2 : memoryBudget, errorOut);
    if (pool.entryCount <= 0) {
        return {};
    }

    std::unique_ptr<IDomainSearcher> searcher;
    if (usePluggableSearcher) {
        searcher = createDomainSearcher(params.searchStrategy);
        if (searcher) {
            searcher->prepare(pool);
        }
    }

    std::vector<BlockTransform> transforms(static_cast<std::size_t>(totalBlocks));
    int fallbackStartBlock = 0;

    // 3. Tiled BLAS/GEMM path (Apple Accelerate, Intel oneMKL, NVIDIA CUDA).
    if (activeBackend != ComputeBackend::Cpu && activeBackend != ComputeBackend::AppleMetal) {
        if (detail::encodePlaneBlas(
                activeBackend,
                input,
                pool,
                r,
                maxScale,
                params.threads,
                transforms,
                monotonicProgress,
                cancelFlag,
                fallbackStartBlock)) {
            if (backendUsedOut) {
                *backendUsedOut = activeBackend;
            }
            return transforms;
        }
        if (detail::isCancelled(cancelFlag)) {
            return {};
        }
    }

    // 4. Portable multi-threaded CPU fallback (resumes from fallbackStartBlock).
    if (backendUsedOut) {
        *backendUsedOut = ComputeBackend::Cpu;
    }
    if (!detail::encodePlaneCpuRange(
            input,
            pool,
            r,
            maxScale,
            params.threads,
            fallbackStartBlock,
            transforms,
            monotonicProgress,
            cancelFlag,
            searcher.get())) {
        return {};
    }

    return transforms;
}

void decodePlaneStep(
    const GrayImage& current,
    GrayImage& next,
    const std::vector<BlockTransform>& transforms,
    int r,
    int gridW,
    int gridH,
    std::vector<float>& downsampled) {

    for (int gy = 0; gy < gridH; ++gy) {
        for (int gx = 0; gx < gridW; ++gx) {
            const auto& t = transforms[static_cast<std::size_t>(gy) * gridW + gx];
            downsampleDomain(current, t.domainX, t.domainY, r, downsampled.data());

            const int rx = gx * r;
            const int ry = gy * r;
            for (int y = 0; y < r; ++y) {
                for (int x = 0; x < r; ++x) {
                    int ox = 0;
                    int oy = 0;
                    applySymmetry(t.symmetry, x, y, r, ox, oy);
                    const float val = t.scale * downsampled[y * r + x] + t.offset;
                    next.at(rx + ox, ry + oy) = std::clamp(val, 0.0f, 255.0f);
                }
            }
        }
    }
}

double computePlaneMse(const GrayImage& original, const GrayImage& reconstructed, int w, int h) noexcept {
    double sse = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double diff = static_cast<double>(original.at(x, y)) - static_cast<double>(reconstructed.at(x, y));
            sse += diff * diff;
        }
    }
    return sse / (static_cast<double>(w) * h);
}

template <typename T>
bool writePod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return static_cast<bool>(out);
}

template <typename T>
bool readPod(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

bool writeTransforms(std::ostream& out, const std::vector<BlockTransform>& transforms) {
    for (const auto& t : transforms) {
        if (!writePod(out, t.domainX)
            || !writePod(out, t.domainY)
            || !writePod(out, t.symmetry)
            || !writePod(out, t.scale)
            || !writePod(out, t.offset)) {
            return false;
        }
    }
    return true;
}

// Converts full-resolution planar RGB [0, 255] into BT.601 Y (w x h) and
// 4:2:0 subsampled Cb, Cr (w/2 x h/2) planes.
void rgbToYCbCr420(const Image& rgb, int w, int h, GrayImage& outY, GrayImage& outCb, GrayImage& outCr) {
    const int cw = w / 2;
    const int ch = h / 2;

    outY.width = w;
    outY.height = h;
    outY.pixels.resize(static_cast<std::size_t>(w) * h);

    outCb.width = cw;
    outCb.height = ch;
    outCb.pixels.resize(static_cast<std::size_t>(cw) * ch);

    outCr.width = cw;
    outCr.height = ch;
    outCr.pixels.resize(static_cast<std::size_t>(cw) * ch);

    const GrayImage& rPlane = rgb.channels[0];
    const GrayImage& gPlane = rgb.channels[1];
    const GrayImage& bPlane = rgb.channels[2];

    for (int cy = 0; cy < ch; ++cy) {
        const int y0 = cy * 2;
        const int y1 = y0 + 1;
        for (int cx = 0; cx < cw; ++cx) {
            const int x0 = cx * 2;
            const int x1 = x0 + 1;

            float cbSum = 0.0f;
            float crSum = 0.0f;
            const int xs[2] = {x0, x1};
            const int ys[2] = {y0, y1};
            for (int sy : ys) {
                for (int sx : xs) {
                    const float r = rPlane.at(sx, sy);
                    const float g = gPlane.at(sx, sy);
                    const float b = bPlane.at(sx, sy);
                    outY.at(sx, sy) = std::clamp(0.299f * r + 0.587f * g + 0.114f * b, 0.0f, 255.0f);
                    cbSum += -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
                    crSum += 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
                }
            }
            outCb.at(cx, cy) = std::clamp(0.25f * cbSum, 0.0f, 255.0f);
            outCr.at(cx, cy) = std::clamp(0.25f * crSum, 0.0f, 255.0f);
        }
    }
}

// Bilinearly samples a half-resolution chroma plane at full-resolution (x, y).
float sampleChromaBilinear(const GrayImage& chroma, int x, int y) noexcept {
    const float fx = std::clamp(0.5f * (static_cast<float>(x) + 0.5f) - 0.5f, 0.0f, static_cast<float>(chroma.width - 1));
    const float fy = std::clamp(0.5f * (static_cast<float>(y) + 0.5f) - 0.5f, 0.0f, static_cast<float>(chroma.height - 1));

    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = std::min(x0 + 1, chroma.width - 1);
    const int y1 = std::min(y0 + 1, chroma.height - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float top = chroma.at(x0, y0) * (1.0f - tx) + chroma.at(x1, y0) * tx;
    const float bot = chroma.at(x0, y1) * (1.0f - tx) + chroma.at(x1, y1) * tx;
    return top * (1.0f - ty) + bot * ty;
}

Image yCbCr420ToRgb(const GrayImage& yPlane, const GrayImage& cbPlane, const GrayImage& crPlane) {
    const int w = yPlane.width;
    const int h = yPlane.height;

    Image rgb;
    rgb.channels.resize(3);
    for (int c = 0; c < 3; ++c) {
        rgb.channels[c].width = w;
        rgb.channels[c].height = h;
        rgb.channels[c].pixels.resize(static_cast<std::size_t>(w) * h);
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float Y = yPlane.at(x, y);
            const float cb = sampleChromaBilinear(cbPlane, x, y) - 128.0f;
            const float cr = sampleChromaBilinear(crPlane, x, y) - 128.0f;

            rgb.channels[0].at(x, y) = std::clamp(Y + 1.402f * cr, 0.0f, 255.0f);
            rgb.channels[1].at(x, y) = std::clamp(Y - 0.344136f * cb - 0.714136f * cr, 0.0f, 255.0f);
            rgb.channels[2].at(x, y) = std::clamp(Y + 1.772f * cb, 0.0f, 255.0f);
        }
    }
    return rgb;
}

bool readTransforms(
    std::istream& in,
    std::size_t expectedCount,
    int maxDomainX,
    int maxDomainY,
    std::vector<BlockTransform>& out) {

    std::uint32_t count = 0;
    if (!readPod(in, count) || static_cast<std::size_t>(count) != expectedCount) {
        return false;
    }

    // Verify enough payload bytes remain in the file before resizing.
    const std::streampos curPos = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streampos endPos = in.tellg();
    if (curPos < 0 || endPos < curPos) {
        return false;
    }
    in.seekg(curPos);

    const std::uint64_t remaining = static_cast<std::uint64_t>(endPos - curPos);
    const std::uint64_t maxCount = std::numeric_limits<std::uint64_t>::max() / kTransformSerializedBytes;
    if (expectedCount > maxCount
        || remaining < static_cast<std::uint64_t>(expectedCount) * kTransformSerializedBytes) {
        return false;
    }

    out.resize(count);
    for (auto& t : out) {
        if (!readPod(in, t.domainX)
            || !readPod(in, t.domainY)
            || !readPod(in, t.symmetry)
            || !readPod(in, t.scale)
            || !readPod(in, t.offset)) {
            return false;
        }
        if (static_cast<int>(t.domainX) > maxDomainX
            || static_cast<int>(t.domainY) > maxDomainY
            || t.symmetry >= 8
            || !std::isfinite(t.scale)
            || !std::isfinite(t.offset)) {
            return false;
        }
    }
    return true;
}

CompressedImage encodeImpl(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    if (errorOut) errorOut->clear();
    const auto fail = [errorOut](const char* message) {
        if (errorOut) *errorOut = message;
        return CompressedImage{};
    };

    if (!input.hasValidShape()) {
        return fail("Invalid input image.");
    }

    if (params.rangeSize < 2 || params.rangeSize > kMaxRangeSize || !std::isfinite(params.maxScale)) {
        return fail("Invalid compression parameters.");
    }

    const int r = params.rangeSize;
    const int d = r * 2;
    const int step = std::max(1, params.domainStep);
    const float maxScale = std::clamp(params.maxScale, 0.0f, 1.5f);

    const int numChannels = input.channelCount();
    const bool useYCbCr420 = (numChannels == 3 && params.colorSpace == ColorSpace::YCbCr420);
    const ColorSpace targetSpace = (numChannels == 1)
        ? ColorSpace::Grayscale
        : (useYCbCr420 ? ColorSpace::YCbCr420 : ColorSpace::Rgb);

    const int alignLuma = useYCbCr420 ? (r * 2) : r;
    const int minLuma = useYCbCr420 ? (d * 2) : d;
    if (input.width() < minLuma || input.height() < minLuma) {
        return fail(useYCbCr420
            ? "Image is too small for YCbCr 4:2:0 at this range size; try RGB."
            : "Image is too small for the selected range size.");
    }

    const int outW = (input.width() / alignLuma) * alignLuma;
    const int outH = (input.height() / alignLuma) * alignLuma;
    if (!isWithinCodecLimits(outW, outH, r)) {
        return fail("Image exceeds the maximum supported dimensions.");
    }

    CompressedImage result;
    result.width = outW;
    result.height = outH;
    result.rangeSize = r;
    result.domainSize = d;
    result.domainStep = step;
    result.colorSpace = targetSpace;

    std::vector<GrayImage> ownedPlanes;
    std::vector<const GrayImage*> planes;
    planes.reserve(numChannels);
    if (useYCbCr420) {
        ownedPlanes.resize(3);
        rgbToYCbCr420(input, outW, outH, ownedPlanes[0], ownedPlanes[1], ownedPlanes[2]);
        for (const auto& p : ownedPlanes) {
            planes.push_back(&p);
        }
    } else if (input.width() != outW || input.height() != outH) {
        // Crop each plane to outW x outH so DomainPool never selects out-of-bounds coordinates.
        ownedPlanes.resize(numChannels);
        for (int ch = 0; ch < numChannels; ++ch) {
            GrayImage& dst = ownedPlanes[ch];
            const GrayImage& src = input.channels[ch];
            dst.width = outW;
            dst.height = outH;
            dst.pixels.resize(static_cast<std::size_t>(outW) * outH);
            for (int y = 0; y < outH; ++y) {
                std::copy_n(
                    src.pixels.data() + static_cast<std::size_t>(y) * src.width,
                    outW,
                    dst.pixels.data() + static_cast<std::size_t>(y) * outW);
            }
            planes.push_back(&dst);
        }
    } else {
        for (int ch = 0; ch < numChannels; ++ch) {
            planes.push_back(&input.channels[ch]);
        }
    }

    std::size_t totalBlocksSize = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        const std::size_t chBlocks = result.expectedBlocksForChannel(ch);
        if (chBlocks == 0
            || totalBlocksSize > static_cast<std::size_t>(std::numeric_limits<int>::max()) - chBlocks) {
            return fail("Image has an unsupported number of range blocks.");
        }
        totalBlocksSize += chBlocks;
    }
    const int totalBlocksAll = static_cast<int>(totalBlocksSize);

    result.channels.reserve(numChannels);
    const ComputeBackend requestedResolved = !searchStrategySupportsAcceleratedBackend(params.searchStrategy)
        ? ComputeBackend::Cpu
        : resolveBackend(params.backend);
    result.backendUsed = requestedResolved;
    result.searchStrategyUsed = params.searchStrategy;
    int completedOffset = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }

        const int chOffset = completedOffset;
        ProgressCallback channelProgress;
        if (onProgress) {
            channelProgress = [onProgress, chOffset, totalBlocksAll](int done, int /*total*/) {
                onProgress(chOffset + done, totalBlocksAll);
            };
        }

        ComputeBackend channelBackend = requestedResolved;
        auto transforms = encodePlane(
            *planes[ch], params, r, step, maxScale, channelProgress, cancelFlag, &channelBackend, errorOut);
        if (transforms.empty()) {
            if (errorOut && errorOut->empty() && !detail::isCancelled(cancelFlag)) {
                *errorOut = "The compute backend failed to encode the image.";
            }
            return {};
        }
        if (channelBackend == ComputeBackend::Cpu && result.backendUsed != ComputeBackend::Cpu) {
            result.backendUsed = ComputeBackend::Cpu;
        }
        completedOffset += static_cast<int>(transforms.size());
        result.channels.push_back(std::move(transforms));
    }

    return result;
}

} // namespace

CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    // The domain pool budget is based on total physical memory, so allocations
    // can still fail when less is actually available.
    try {
        return encodeImpl(input, params, onProgress, cancelFlag, errorOut);
    } catch (const std::bad_alloc&) {
        if (errorOut) {
            *errorOut = "Not enough memory to encode the image; use a larger domain step or a smaller image.";
        }
        return {};
    }
}

Decoder::Decoder(const CompressedImage& compressed)
    : m_valid(compressed.hasValidShape()) {
    if (m_valid) {
        try {
            m_compressed = compressed;
            m_scratch.resize(static_cast<std::size_t>(m_compressed.rangeSize) * m_compressed.rangeSize);
            reset();
        } catch (const std::bad_alloc&) {
            m_valid = false;
            m_currentPlanes.clear();
            m_nextPlanes.clear();
            m_scratch.clear();
        }
    }
}

void Decoder::reset() {
    m_iteration = 0;
    if (!m_valid) {
        m_currentPlanes.clear();
        m_nextPlanes.clear();
        return;
    }

    const int numChannels = m_compressed.channelCount();
    m_currentPlanes.resize(numChannels);
    m_nextPlanes.resize(numChannels);
    for (int c = 0; c < numChannels; ++c) {
        const int pw = m_compressed.planeWidth(c);
        const int ph = m_compressed.planeHeight(c);
        const std::size_t count = static_cast<std::size_t>(pw) * ph;
        m_currentPlanes[c].width = pw;
        m_currentPlanes[c].height = ph;
        m_currentPlanes[c].pixels.assign(count, 128.0f);
        m_nextPlanes[c].width = pw;
        m_nextPlanes[c].height = ph;
        m_nextPlanes[c].pixels.assign(count, 0.0f);
    }
}

bool Decoder::stepOne() {
    if (!m_valid) {
        return false;
    }

    const int numChannels = m_compressed.channelCount();
    for (int c = 0; c < numChannels; ++c) {
        decodePlaneStep(
            m_currentPlanes[c],
            m_nextPlanes[c],
            m_compressed.channels[c],
            m_compressed.rangeSize,
            m_compressed.gridWidth(c),
            m_compressed.gridHeight(c),
            m_scratch);
        m_currentPlanes[c].pixels.swap(m_nextPlanes[c].pixels);
    }
    ++m_iteration;
    return true;
}

Image Decoder::currentImage() const {
    if (!m_valid) {
        return {};
    }
    try {
        if (m_compressed.colorSpace == ColorSpace::YCbCr420) {
            return yCbCr420ToRgb(m_currentPlanes[0], m_currentPlanes[1], m_currentPlanes[2]);
        }
        Image result;
        result.channels = m_currentPlanes;
        return result;
    } catch (const std::bad_alloc&) {
        return {};
    }
}

Image decode(const CompressedImage& compressed, int iterations) {
    Decoder decoder(compressed);
    if (!decoder.isValid()) {
        return {};
    }
    const int iters = std::max(1, iterations);
    for (int iter = 0; iter < iters; ++iter) {
        decoder.stepOne();
    }
    return decoder.currentImage();
}

double computePsnr(const Image& original, const Image& reconstructed) {
    if (!original.hasValidShape() || !reconstructed.hasValidShape()) {
        return 0.0;
    }
    if (original.channelCount() != reconstructed.channelCount()) {
        return 0.0;
    }

    const int w = std::min(original.width(), reconstructed.width());
    const int h = std::min(original.height(), reconstructed.height());
    if (w <= 0 || h <= 0) {
        return 0.0;
    }

    const int numChannels = original.channelCount();
    double mseSum = 0.0;
    for (int ch = 0; ch < numChannels; ++ch) {
        mseSum += computePlaneMse(original.channels[ch], reconstructed.channels[ch], w, h);
    }

    const double mse = mseSum / static_cast<double>(numChannels);
    if (mse <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

std::size_t serializedSizeBytes(const CompressedImage& data) noexcept {
    if (!data.hasValidHeader()) {
        return 0;
    }

    // Common header: magic (4) + version/width/height/range/domain/step (6 * 4 = 24)
    std::size_t bytes = sizeof(kMagic) + 6 * sizeof(std::uint32_t);
    if (canEncodeAsV4(data)) {
        const auto payloadBytes = computeV4PayloadBytes(data);
        if (!payloadBytes.has_value()) {
            return 0;
        }
        // v4 adds colorSpace (1) + channelCount (4) + packed bitstream bytes
        bytes += sizeof(std::uint8_t) + sizeof(std::uint32_t) + *payloadBytes;
        return bytes;
    }

    const bool isSingleChannel = (data.channelCount() == 1);
    const bool isRgb = (data.channelCount() == 3 && data.colorSpace == ColorSpace::Rgb);
    if (isSingleChannel) {
        bytes += sizeof(std::uint32_t); // count
    } else if (isRgb) {
        bytes += sizeof(std::uint32_t) + static_cast<std::size_t>(data.channelCount()) * sizeof(std::uint32_t);
    } else {
        bytes += sizeof(std::uint8_t) + sizeof(std::uint32_t)
            + static_cast<std::size_t>(data.channelCount()) * sizeof(std::uint32_t);
    }
    bytes += data.totalBlocks() * kTransformSerializedBytes;
    return bytes;
}

bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut) {
    if (!data.hasValidShape()) {
        if (errorOut) *errorOut = "Invalid compressed image data.";
        return false;
    }

    std::ofstream out(pathFromUtf8(path), std::ios::binary);
    if (!out) {
        if (errorOut) *errorOut = "Failed to open file for writing: " + path;
        return false;
    }

    const auto width = static_cast<std::uint32_t>(data.width);
    const auto height = static_cast<std::uint32_t>(data.height);
    const auto rangeSize = static_cast<std::uint32_t>(data.rangeSize);
    const auto domainSize = static_cast<std::uint32_t>(data.domainSize);
    const auto domainStep = static_cast<std::uint32_t>(data.domainStep);
    const bool useV4 = canEncodeAsV4(data) && computeV4PayloadBytes(data).has_value();
    const bool isSingleChannel = (data.channelCount() == 1);
    const bool isRgb = (data.channelCount() == 3 && data.colorSpace == ColorSpace::Rgb);
    const std::uint32_t version = useV4
        ? kFormatVersionV4
        : (isSingleChannel ? kFormatVersionV1 : (isRgb ? kFormatVersionV2 : kFormatVersionV3));

    out.write(kMagic, sizeof(kMagic));
    bool ok = writePod(out, version)
        && writePod(out, width)
        && writePod(out, height)
        && writePod(out, rangeSize)
        && writePod(out, domainSize)
        && writePod(out, domainStep);

    if (ok && useV4) {
        const auto csByte = static_cast<std::uint8_t>(data.colorSpace);
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, csByte) && writePod(out, channelCount);
        if (ok) {
            BitWriter bw;
            for (int c = 0; c < data.channelCount(); ++c) {
                const int maxDx = data.planeWidth(c) - data.domainSize;
                const int maxDy = data.planeHeight(c) - data.domainSize;
                const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / data.domainStep));
                const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / data.domainStep));
                for (const auto& t : data.channels[c]) {
                    const auto qx = static_cast<std::uint32_t>(t.domainX / data.domainStep);
                    const auto qy = static_cast<std::uint32_t>(t.domainY / data.domainStep);
                    const auto qSym = static_cast<std::uint32_t>(t.symmetry & 7u);
                    const std::uint32_t qScale = quantizeScale(t.scale);
                    const std::uint32_t qOffset = quantizeOffset(t.offset);
                    bw.writeBits(qx, bitsX);
                    bw.writeBits(qy, bitsY);
                    bw.writeBits(qSym, kSymBits);
                    bw.writeBits(qScale, kScaleBits);
                    bw.writeBits(qOffset, kOffsetBits);
                }
            }
            const std::vector<std::uint8_t> payload = bw.finish();
            out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            ok = static_cast<bool>(out);
        }
    } else if (ok && isSingleChannel) {
        const auto count = static_cast<std::uint32_t>(data.channels[0].size());
        ok = writePod(out, count) && writeTransforms(out, data.channels[0]);
    } else if (ok && isRgb) {
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, channelCount);
        for (const auto& transforms : data.channels) {
            const auto count = static_cast<std::uint32_t>(transforms.size());
            ok = ok && writePod(out, count) && writeTransforms(out, transforms);
        }
    } else if (ok) {
        const auto csByte = static_cast<std::uint8_t>(data.colorSpace);
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, csByte) && writePod(out, channelCount);
        for (const auto& transforms : data.channels) {
            const auto count = static_cast<std::uint32_t>(transforms.size());
            ok = ok && writePod(out, count) && writeTransforms(out, transforms);
        }
    }

    out.flush();
    ok = ok && !out.fail();
    out.close();
    ok = ok && !out.fail();

    if (!ok && errorOut) {
        *errorOut = "Write error while saving compressed file: " + path;
    }
    return ok;
}

bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut) {
    std::ifstream in(pathFromUtf8(path), std::ios::binary);
    if (!in) {
        if (errorOut) *errorOut = "Failed to open file for reading: " + path;
        return false;
    }

    char magic[4] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        if (errorOut) *errorOut = "Invalid .fic file header.";
        return false;
    }

    std::uint32_t version = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t rangeSize = 0;
    std::uint32_t domainSize = 0;
    std::uint32_t domainStep = 0;

    if (!readPod(in, version)
        || !readPod(in, width)
        || !readPod(in, height)
        || !readPod(in, rangeSize)
        || !readPod(in, domainSize)
        || !readPod(in, domainStep)) {
        if (errorOut) *errorOut = "Corrupted .fic file header.";
        return false;
    }

    // Validate uint32 header fields before casting to int or allocating decoder planes.
    constexpr std::uint32_t kMaxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (rangeSize < 2
        || !isWithinCodecLimits(width, height, rangeSize)
        || domainStep == 0
        || domainStep > kMaxInt
        || domainSize != rangeSize * 2
        || width < domainSize
        || height < domainSize
        || (width % rangeSize) != 0
        || (height % rangeSize) != 0) {
        if (errorOut) *errorOut = "Invalid .fic header geometry.";
        return false;
    }

    CompressedImage loaded;
    loaded.width = static_cast<int>(width);
    loaded.height = static_cast<int>(height);
    loaded.rangeSize = static_cast<int>(rangeSize);
    loaded.domainSize = static_cast<int>(domainSize);
    loaded.domainStep = static_cast<int>(domainStep);

    bool ok = false;
    if (version == kFormatVersionV1) {
        loaded.colorSpace = ColorSpace::Grayscale;
        const std::size_t expectedCount = loaded.expectedBlocksForChannel(0);
        const int maxDomainX = loaded.planeWidth(0) - loaded.domainSize;
        const int maxDomainY = loaded.planeHeight(0) - loaded.domainSize;
        std::vector<BlockTransform> transforms;
        ok = readTransforms(in, expectedCount, maxDomainX, maxDomainY, transforms);
        if (ok) {
            loaded.channels.push_back(std::move(transforms));
        }
    } else if (version == kFormatVersionV2 || version == kFormatVersionV3 || version == kFormatVersionV4) {
        std::uint32_t channelCount = 0;
        if (version == kFormatVersionV2) {
            ok = readPod(in, channelCount) && (channelCount == 1 || channelCount == 3);
            loaded.colorSpace = (channelCount == 1) ? ColorSpace::Grayscale : ColorSpace::Rgb;
        } else {
            std::uint8_t csByte = 0;
            ok = readPod(in, csByte) && csByte <= static_cast<std::uint8_t>(ColorSpace::YCbCr420);
            if (ok) {
                loaded.colorSpace = static_cast<ColorSpace>(csByte);
                ok = readPod(in, channelCount)
                    && ((loaded.colorSpace == ColorSpace::Grayscale && channelCount == 1)
                        || ((loaded.colorSpace == ColorSpace::Rgb || loaded.colorSpace == ColorSpace::YCbCr420)
                            && channelCount == 3));
            }
        }

        if (ok && loaded.colorSpace == ColorSpace::YCbCr420) {
            if (loaded.width < loaded.domainSize * 2
                || loaded.height < loaded.domainSize * 2
                || (loaded.width % (loaded.rangeSize * 2)) != 0
                || (loaded.height % (loaded.rangeSize * 2)) != 0) {
                if (errorOut) *errorOut = "Invalid YCbCr 4:2:0 .fic header geometry.";
                return false;
            }
        }

        if (ok && version == kFormatVersionV4) {
            loaded.channels.resize(channelCount);
            const auto expectedPayloadOpt = computeV4PayloadBytes(loaded);
            const std::streampos curPos = in.tellg();
            in.seekg(0, std::ios::end);
            const std::streampos endPos = in.tellg();
            if (!expectedPayloadOpt.has_value() || curPos < 0 || endPos < curPos) {
                ok = false;
            } else {
                const std::size_t expectedPayloadBytes = *expectedPayloadOpt;
                const std::uint64_t remaining = static_cast<std::uint64_t>(endPos - curPos);
                if (remaining < expectedPayloadBytes) {
                    ok = false;
                } else {
                    in.seekg(curPos);
                    std::vector<std::uint8_t> payload(expectedPayloadBytes);
                    in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                    ok = static_cast<bool>(in);
                    if (ok) {
                        BitReader br(payload);
                        constexpr std::uint64_t kMaxU16 = std::numeric_limits<std::uint16_t>::max();
                        for (std::uint32_t c = 0; c < channelCount && ok; ++c) {
                            const int ci = static_cast<int>(c);
                            const int maxDx = loaded.planeWidth(ci) - loaded.domainSize;
                            const int maxDy = loaded.planeHeight(ci) - loaded.domainSize;
                            const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / loaded.domainStep));
                            const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / loaded.domainStep));
                            const std::size_t count = loaded.expectedBlocksForChannel(ci);
                            auto& transforms = loaded.channels[ci];
                            transforms.resize(count);
                            for (std::size_t i = 0; i < count; ++i) {
                                std::uint32_t qx = 0, qy = 0, qSym = 0, qScale = 0, qOffset = 0;
                                if (!br.readBits(bitsX, qx)
                                    || !br.readBits(bitsY, qy)
                                    || !br.readBits(kSymBits, qSym)
                                    || !br.readBits(kScaleBits, qScale)
                                    || !br.readBits(kOffsetBits, qOffset)) {
                                    ok = false;
                                    break;
                                }
                                const std::uint64_t dx = static_cast<std::uint64_t>(qx) * static_cast<std::uint64_t>(loaded.domainStep);
                                const std::uint64_t dy = static_cast<std::uint64_t>(qy) * static_cast<std::uint64_t>(loaded.domainStep);
                                if (dx > static_cast<std::uint64_t>(maxDx)
                                    || dy > static_cast<std::uint64_t>(maxDy)
                                    || dx > kMaxU16
                                    || dy > kMaxU16
                                    || qSym >= 8
                                    || qScale > static_cast<std::uint32_t>(kScaleMaxIndex)) {
                                    ok = false;
                                    break;
                                }
                                transforms[i].domainX = static_cast<std::uint16_t>(dx);
                                transforms[i].domainY = static_cast<std::uint16_t>(dy);
                                transforms[i].symmetry = static_cast<std::uint8_t>(qSym);
                                transforms[i].scale = dequantizeScale(qScale);
                                transforms[i].offset = dequantizeOffset(qOffset);
                            }
                        }
                    }
                }
            }
        } else if (ok) {
            loaded.channels.reserve(channelCount);
            for (std::uint32_t c = 0; c < channelCount; ++c) {
                const std::size_t expectedCount = loaded.expectedBlocksForChannel(static_cast<int>(c));
                const int maxDomainX = loaded.planeWidth(static_cast<int>(c)) - loaded.domainSize;
                const int maxDomainY = loaded.planeHeight(static_cast<int>(c)) - loaded.domainSize;
                std::vector<BlockTransform> transforms;
                ok = readTransforms(in, expectedCount, maxDomainX, maxDomainY, transforms);
                if (!ok) {
                    break;
                }
                loaded.channels.push_back(std::move(transforms));
            }
        }
    } else {
        if (errorOut) *errorOut = "Unsupported .fic file version.";
        return false;
    }

    if (!ok || !loaded.hasValidHeader()) {
        if (errorOut) *errorOut = "Invalid or truncated .fic file data.";
        return false;
    }

    out = std::move(loaded);
    return true;
}

} // namespace fic
