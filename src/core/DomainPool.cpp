#include "core/DomainPool.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace fic::detail {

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

void extractCenteredRangeBlock(
    const GrayImage& img,
    int rx,
    int ry,
    int r,
    float* dst,
    float& outMean,
    float& outNormSq) noexcept {

    const int blockLen = r * r;
    float sum = 0.0f;
    for (int y = 0; y < r; ++y) {
        for (int x = 0; x < r; ++x) {
            const float v = img.at(rx + x, ry + y);
            dst[y * r + x] = v;
            sum += v;
        }
    }

    const float mean = sum / static_cast<float>(blockLen);
    float normSq = 0.0f;
    for (int i = 0; i < blockLen; ++i) {
        const float v = dst[i] - mean;
        dst[i] = v;
        normSq += v * v;
    }

    outMean = mean;
    outNormSq = normSq;
}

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

int resolveWorkerCount(int requestedThreads, int totalBlocks) noexcept {
    if (totalBlocks <= 0) {
        return 0;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    const int workerCount = requestedThreads > 0
        ? requestedThreads
        : static_cast<int>(std::max(1u, hw));
    return std::min(workerCount, totalBlocks);
}

ProgressCallback makeMonotonicProgress(const ProgressCallback& onProgress) {
    if (!onProgress) {
        return {};
    }
    struct ProgressState {
        std::mutex mu;
        int maxReportedDone = 0;
    };
    auto state = std::make_shared<ProgressState>();
    return [onProgress, state](int done, int total) {
        std::lock_guard<std::mutex> lock(state->mu);
        if (done > state->maxReportedDone) {
            state->maxReportedDone = done;
            onProgress(done, total);
        }
    };
}

} // namespace fic::detail
