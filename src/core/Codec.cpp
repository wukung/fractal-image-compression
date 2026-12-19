#include "core/Codec.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

namespace fic {
namespace {

constexpr char kMagic[4] = {'F', 'I', 'C', '1'};
constexpr std::uint32_t kFormatVersionV1 = 1;
constexpr std::uint32_t kFormatVersionV2 = 2;
constexpr std::size_t kTransformSerializedBytes =
    sizeof(std::uint16_t) * 2 + sizeof(std::uint8_t) + sizeof(float) * 2;
constexpr float kVarianceEpsilon = 1e-6f;

// Maps source pixel (x, y) in an n x n block under D4 symmetry index [0..7].
void applySymmetry(int sym, int x, int y, int n, int& ox, int& oy) noexcept {
    const int last = n - 1;
    switch (sym & 7) {
    case 0: ox = x;        oy = y;        break; // Identity
    case 1: ox = last - y; oy = x;        break; // Rotate 90 CW
    case 2: ox = last - x; oy = last - y; break; // Rotate 180
    case 3: ox = y;        oy = last - x; break; // Rotate 270 CW
    case 4: ox = last - x; oy = y;        break; // Flip horizontal
    case 5: ox = x;        oy = last - y; break; // Flip vertical
    case 6: ox = y;        oy = x;        break; // Transpose
    case 7: ox = last - y; oy = last - x; break; // Anti-transpose
    }
}

// Downsamples a (2r) x (2r) domain window into an r x r block via 2x2 averaging.
void downsampleDomain(const GrayImage& img, int dx, int dy, int r, float* dst) noexcept {
    for (int y = 0; y < r; ++y) {
        const int sy = dy + y * 2;
        for (int x = 0; x < r; ++x) {
            const int sx = dx + x * 2;
            const float avg = 0.25f * (
                img.at(sx, sy) +
                img.at(sx + 1, sy) +
                img.at(sx, sy + 1) +
                img.at(sx + 1, sy + 1));
            dst[y * r + x] = avg;
        }
    }
}

// Precomputed 1D domain pool to avoid repeating DC/offset math during search.
// Layout is ready for future SIMD or OpenCL buffer upload.
struct DomainPool {
    int blockSize = 0;
    int blockLen = 0;
    int entryCount = 0;
    std::vector<std::uint16_t> domainX;
    std::vector<std::uint16_t> domainY;
    std::vector<std::uint8_t> symmetry;
    std::vector<float> means;          // Size: entryCount
    std::vector<float> normSq;         // Size: entryCount
    std::vector<float> centeredPixels; // Contiguous 1D array: entryCount * blockLen
};

DomainPool buildDomainPool(const GrayImage& img, int r, int step) {
    const int d = r * 2;
    const int maxX = img.width - d;
    const int maxY = img.height - d;

    DomainPool pool;
    pool.blockSize = r;
    pool.blockLen = r * r;

    if (maxX < 0 || maxY < 0 || step <= 0) {
        return pool;
    }

    const int uint16Max = static_cast<int>(std::numeric_limits<std::uint16_t>::max());
    if (maxX > uint16Max || maxY > uint16Max) {
        return pool;
    }

    const std::size_t countX = static_cast<std::size_t>(maxX / step) + 1;
    const std::size_t countY = static_cast<std::size_t>(maxY / step) + 1;
    const std::size_t maxEntries = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (countX > maxEntries / 8 || countY > (maxEntries / 8) / countX) {
        return pool;
    }
    const std::size_t totalEntries = countX * countY * 8;

    pool.entryCount = static_cast<int>(totalEntries);
    pool.domainX.resize(totalEntries);
    pool.domainY.resize(totalEntries);
    pool.symmetry.resize(totalEntries);
    pool.means.resize(totalEntries);
    pool.normSq.resize(totalEntries);
    pool.centeredPixels.resize(totalEntries * static_cast<std::size_t>(pool.blockLen));

    std::vector<float> raw(pool.blockLen);
    std::vector<float> centered(pool.blockLen);

    int idx = 0;
    for (int dy = 0; dy <= maxY; dy += step) {
        for (int dx = 0; dx <= maxX; dx += step) {
            downsampleDomain(img, dx, dy, r, raw.data());

            float sum = 0.0f;
            for (int i = 0; i < pool.blockLen; ++i) {
                sum += raw[i];
            }
            const float mean = sum / static_cast<float>(pool.blockLen);

            float nSq = 0.0f;
            for (int i = 0; i < pool.blockLen; ++i) {
                const float v = raw[i] - mean;
                centered[i] = v;
                nSq += v * v;
            }

            for (int sym = 0; sym < 8; ++sym) {
                pool.domainX[idx] = static_cast<std::uint16_t>(dx);
                pool.domainY[idx] = static_cast<std::uint16_t>(dy);
                pool.symmetry[idx] = static_cast<std::uint8_t>(sym);
                pool.means[idx] = mean;
                pool.normSq[idx] = nSq;

                float* dst = pool.centeredPixels.data() + static_cast<std::size_t>(idx) * pool.blockLen;
                for (int y = 0; y < r; ++y) {
                    for (int x = 0; x < r; ++x) {
                        int ox = 0;
                        int oy = 0;
                        applySymmetry(sym, x, y, r, ox, oy);
                        dst[oy * r + ox] = centered[y * r + x];
                    }
                }
                ++idx;
            }
        }
    }

    return pool;
}

std::vector<BlockTransform> encodePlane(
    const GrayImage& input,
    const CompressionParams& params,
    int r,
    int step,
    float maxScale,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag) {

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;

    const DomainPool pool = buildDomainPool(input, r, step);
    if (pool.entryCount <= 0) {
        return {};
    }
    const int blockLen = pool.blockLen;

    std::vector<BlockTransform> transforms(totalBlocks);

    const unsigned int hw = std::thread::hardware_concurrency();
    const int workerCount = params.threads > 0
        ? params.threads
        : static_cast<int>(std::max(1u, hw));
    const int actualThreads = std::min(workerCount, totalBlocks);

    std::atomic<int> nextBlock{0};
    std::atomic<int> completedBlocks{0};

    auto worker = [&]() {
        std::vector<float> rCentered(blockLen);
        while (true) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return;
            }

            const int bIdx = nextBlock.fetch_add(1, std::memory_order_relaxed);
            if (bIdx >= totalBlocks) {
                return;
            }

            const int gx = bIdx % gridW;
            const int gy = bIdx / gridW;
            const int rx = gx * r;
            const int ry = gy * r;

            float rSum = 0.0f;
            for (int y = 0; y < r; ++y) {
                for (int x = 0; x < r; ++x) {
                    const float v = input.at(rx + x, ry + y);
                    rCentered[y * r + x] = v;
                    rSum += v;
                }
            }
            const float rMean = rSum / static_cast<float>(blockLen);

            float rNormSq = 0.0f;
            for (int i = 0; i < blockLen; ++i) {
                const float v = rCentered[i] - rMean;
                rCentered[i] = v;
                rNormSq += v * v;
            }

            float bestError = std::numeric_limits<float>::infinity();
            BlockTransform best;

            if (rNormSq <= kVarianceEpsilon) {
                // Constant range block needs zero contrast scaling
                best.domainX = 0;
                best.domainY = 0;
                best.symmetry = 0;
                best.scale = 0.0f;
                best.offset = rMean;
            } else {
                for (int e = 0; e < pool.entryCount; ++e) {
                    const float dNormSq = pool.normSq[e];
                    if (dNormSq <= kVarianceEpsilon) {
                        continue;
                    }

                    const float* dPtr = pool.centeredPixels.data() + static_cast<std::size_t>(e) * blockLen;
                    float dot = 0.0f;
                    for (int i = 0; i < blockLen; ++i) {
                        dot += rCentered[i] * dPtr[i];
                    }

                    const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
                    const float err = rNormSq - 2.0f * scale * dot + scale * scale * dNormSq;

                    if (err < bestError) {
                        bestError = err;
                        best.domainX = pool.domainX[e];
                        best.domainY = pool.domainY[e];
                        best.symmetry = pool.symmetry[e];
                        best.scale = scale;
                        best.offset = rMean - scale * pool.means[e];
                    }
                }
            }

            transforms[bIdx] = best;

            const int done = completedBlocks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (onProgress && (done == totalBlocks || (done % 16) == 0)) {
                onProgress(done, totalBlocks);
            }
        }
    };

    if (actualThreads <= 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(actualThreads);
        for (int t = 0; t < actualThreads; ++t) {
            threads.emplace_back(worker);
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
        return {};
    }

    return transforms;
}

GrayImage decodePlane(
    const std::vector<BlockTransform>& transforms,
    int w,
    int h,
    int r,
    int gridW,
    int gridH,
    int iterations) {

    GrayImage current;
    current.width = w;
    current.height = h;
    current.pixels.assign(static_cast<std::size_t>(w) * h, 128.0f);

    GrayImage next;
    next.width = w;
    next.height = h;
    next.pixels.resize(static_cast<std::size_t>(w) * h, 0.0f);

    std::vector<float> downsampled(static_cast<std::size_t>(r) * r);

    for (int iter = 0; iter < iterations; ++iter) {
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
        current.pixels.swap(next.pixels);
    }

    return current;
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

} // namespace

CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag) {

    if (!input.hasValidShape()) {
        return {};
    }

    if (params.rangeSize < 2
        || params.rangeSize > std::numeric_limits<int>::max() / 2
        || !std::isfinite(params.maxScale)) {
        return {};
    }

    const int r = params.rangeSize;
    if (r > std::numeric_limits<int>::max() / r) {
        return {};
    }
    const int d = r * 2;
    const int step = std::max(1, params.domainStep);
    const float maxScale = std::clamp(params.maxScale, 0.0f, 1.5f);

    if (input.width() < d || input.height() < d) {
        return {};
    }

    const int gridW = input.width() / r;
    const int gridH = input.height() / r;
    const int numChannels = input.channelCount();
    const std::size_t blocksPerChannel =
        static_cast<std::size_t>(gridW) * static_cast<std::size_t>(gridH);
    if (blocksPerChannel == 0
        || blocksPerChannel > static_cast<std::size_t>(std::numeric_limits<int>::max()) / static_cast<std::size_t>(numChannels)) {
        return {};
    }
    const int totalBlocksAll = static_cast<int>(blocksPerChannel) * numChannels;

    CompressedImage result;
    result.width = gridW * r;
    result.height = gridH * r;
    result.rangeSize = r;
    result.domainSize = d;
    result.domainStep = step;
    result.channels.reserve(numChannels);

    for (int ch = 0; ch < numChannels; ++ch) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }

        const int completedOffset = ch * blocksPerChannel;
        ProgressCallback channelProgress;
        if (onProgress) {
            channelProgress = [onProgress, completedOffset, totalBlocksAll](int done, int /*total*/) {
                onProgress(completedOffset + done, totalBlocksAll);
            };
        }

        auto transforms = encodePlane(
            input.channels[ch], params, r, step, maxScale, channelProgress, cancelFlag);
        if (transforms.empty()) {
            return {};
        }
        result.channels.push_back(std::move(transforms));
    }

    return result;
}

Image decode(const CompressedImage& compressed, int iterations) {
    if (!compressed.hasValidShape()) {
        return {};
    }

    const int iters = std::max(1, iterations);
    const int gridW = compressed.gridWidth();
    const int gridH = compressed.gridHeight();

    Image result;
    result.channels.reserve(compressed.channels.size());
    for (const auto& transforms : compressed.channels) {
        result.channels.push_back(decodePlane(
            transforms, compressed.width, compressed.height, compressed.rangeSize, gridW, gridH, iters));
    }
    return result;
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

bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut) {
    if (!data.hasValidShape()) {
        if (errorOut) *errorOut = "Invalid compressed image data.";
        return false;
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (errorOut) *errorOut = "Failed to open file for writing: " + path;
        return false;
    }

    const auto width = static_cast<std::uint32_t>(data.width);
    const auto height = static_cast<std::uint32_t>(data.height);
    const auto rangeSize = static_cast<std::uint32_t>(data.rangeSize);
    const auto domainSize = static_cast<std::uint32_t>(data.domainSize);
    const auto domainStep = static_cast<std::uint32_t>(data.domainStep);
    const bool isSingleChannel = (data.channelCount() == 1);
    const std::uint32_t version = isSingleChannel ? kFormatVersionV1 : kFormatVersionV2;

    out.write(kMagic, sizeof(kMagic));
    bool ok = writePod(out, version)
        && writePod(out, width)
        && writePod(out, height)
        && writePod(out, rangeSize)
        && writePod(out, domainSize)
        && writePod(out, domainStep);

    if (ok && isSingleChannel) {
        const auto count = static_cast<std::uint32_t>(data.channels[0].size());
        ok = writePod(out, count) && writeTransforms(out, data.channels[0]);
    } else if (ok) {
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, channelCount);
        for (const auto& transforms : data.channels) {
            const auto count = static_cast<std::uint32_t>(transforms.size());
            ok = ok && writePod(out, count) && writeTransforms(out, transforms);
        }
    }

    if (!ok && errorOut) {
        *errorOut = "Write error while saving compressed file: " + path;
    }
    return ok;
}

bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut) {
    std::ifstream in(path, std::ios::binary);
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

    // Validate uint32 header fields before casting to int or computing rangeSize * 2.
    constexpr std::uint32_t kMaxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (rangeSize < 2
        || rangeSize > kMaxInt / 2
        || domainStep == 0
        || domainStep > kMaxInt
        || width > kMaxInt
        || height > kMaxInt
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

    const std::size_t expectedCount = loaded.expectedBlocksPerChannel();
    const int maxDomainX = loaded.width - loaded.domainSize;
    const int maxDomainY = loaded.height - loaded.domainSize;

    bool ok = false;
    if (version == kFormatVersionV1) {
        std::vector<BlockTransform> transforms;
        ok = readTransforms(in, expectedCount, maxDomainX, maxDomainY, transforms);
        if (ok) {
            loaded.channels.push_back(std::move(transforms));
        }
    } else if (version == kFormatVersionV2) {
        std::uint32_t channelCount = 0;
        ok = readPod(in, channelCount) && (channelCount == 1 || channelCount == 3);
        if (ok) {
            loaded.channels.reserve(channelCount);
            for (std::uint32_t c = 0; c < channelCount; ++c) {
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
