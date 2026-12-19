#include "core/Codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

namespace fic {
namespace {

constexpr char kMagic[4] = {'F', 'I', 'C', '1'};
constexpr std::uint32_t kFormatVersion = 1;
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

    const int countX = (maxX / step) + 1;
    const int countY = (maxY / step) + 1;
    const int totalEntries = countX * countY * 8;

    pool.entryCount = totalEntries;
    pool.domainX.resize(totalEntries);
    pool.domainY.resize(totalEntries);
    pool.symmetry.resize(totalEntries);
    pool.means.resize(totalEntries);
    pool.normSq.resize(totalEntries);
    pool.centeredPixels.resize(static_cast<std::size_t>(totalEntries) * pool.blockLen);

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

} // namespace

CompressedImage encode(
    const GrayImage& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag) {

    CompressedImage result;
    if (input.empty()) {
        return result;
    }

    const int r = std::max(2, params.rangeSize);
    const int d = r * 2;
    const int step = std::max(1, params.domainStep);
    const float maxScale = std::clamp(params.maxScale, 0.0f, 1.5f);

    if (input.width < d || input.height < d) {
        return result;
    }

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;

    result.width = gridW * r;
    result.height = gridH * r;
    result.rangeSize = r;
    result.domainSize = d;
    result.domainStep = step;
    result.transforms.resize(totalBlocks);

    const DomainPool pool = buildDomainPool(input, r, step);
    const int blockLen = pool.blockLen;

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

            result.transforms[bIdx] = best;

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

    return result;
}

GrayImage decode(const CompressedImage& compressed, int iterations) {
    GrayImage current;
    if (compressed.width <= 0 || compressed.height <= 0 || compressed.rangeSize <= 0) {
        return current;
    }

    const int w = compressed.width;
    const int h = compressed.height;
    const int r = compressed.rangeSize;
    const int gridW = compressed.gridWidth();
    const int gridH = compressed.gridHeight();
    const int iters = std::max(1, iterations);

    current.width = w;
    current.height = h;
    current.pixels.assign(static_cast<std::size_t>(w) * h, 128.0f);

    GrayImage next;
    next.width = w;
    next.height = h;
    next.pixels.resize(static_cast<std::size_t>(w) * h, 0.0f);

    std::vector<float> downsampled(static_cast<std::size_t>(r) * r);

    for (int iter = 0; iter < iters; ++iter) {
        for (int gy = 0; gy < gridH; ++gy) {
            for (int gx = 0; gx < gridW; ++gx) {
                const auto& t = compressed.transforms[static_cast<std::size_t>(gy) * gridW + gx];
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

double computePsnr(const GrayImage& original, const GrayImage& reconstructed) {
    const int w = std::min(original.width, reconstructed.width);
    const int h = std::min(original.height, reconstructed.height);
    if (w <= 0 || h <= 0) {
        return 0.0;
    }

    double mse = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double diff = static_cast<double>(original.at(x, y)) - static_cast<double>(reconstructed.at(x, y));
            mse += diff * diff;
        }
    }
    mse /= static_cast<double>(w) * h;

    if (mse <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (errorOut) *errorOut = "Failed to open file for writing: " + path;
        return false;
    }

    out.write(kMagic, sizeof(kMagic));
    const auto width = static_cast<std::uint32_t>(data.width);
    const auto height = static_cast<std::uint32_t>(data.height);
    const auto rangeSize = static_cast<std::uint32_t>(data.rangeSize);
    const auto domainSize = static_cast<std::uint32_t>(data.domainSize);
    const auto domainStep = static_cast<std::uint32_t>(data.domainStep);
    const auto count = static_cast<std::uint32_t>(data.transforms.size());

    bool ok = writePod(out, kFormatVersion)
        && writePod(out, width)
        && writePod(out, height)
        && writePod(out, rangeSize)
        && writePod(out, domainSize)
        && writePod(out, domainStep)
        && writePod(out, count);

    for (const auto& t : data.transforms) {
        ok = ok
            && writePod(out, t.domainX)
            && writePod(out, t.domainY)
            && writePod(out, t.symmetry)
            && writePod(out, t.scale)
            && writePod(out, t.offset);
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
    std::uint32_t count = 0;

    bool ok = readPod(in, version)
        && readPod(in, width)
        && readPod(in, height)
        && readPod(in, rangeSize)
        && readPod(in, domainSize)
        && readPod(in, domainStep)
        && readPod(in, count);

    if (!ok || version != kFormatVersion) {
        if (errorOut) *errorOut = "Unsupported or corrupted .fic file metadata.";
        return false;
    }

    CompressedImage loaded;
    loaded.width = static_cast<int>(width);
    loaded.height = static_cast<int>(height);
    loaded.rangeSize = static_cast<int>(rangeSize);
    loaded.domainSize = static_cast<int>(domainSize);
    loaded.domainStep = static_cast<int>(domainStep);
    loaded.transforms.resize(count);

    for (auto& t : loaded.transforms) {
        ok = ok
            && readPod(in, t.domainX)
            && readPod(in, t.domainY)
            && readPod(in, t.symmetry)
            && readPod(in, t.scale)
            && readPod(in, t.offset);
    }

    if (!ok) {
        if (errorOut) *errorOut = "Unexpected end of file while reading transforms.";
        return false;
    }

    out = std::move(loaded);
    return true;
}

} // namespace fic
