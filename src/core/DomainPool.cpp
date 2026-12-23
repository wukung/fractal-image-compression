#include "core/DomainPool.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

namespace fic::detail {
namespace {

// Returns 0 if the amount of physical memory cannot be determined.
std::uint64_t physicalMemoryBytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? static_cast<std::uint64_t>(status.ullTotalPhys) : 0;
#elif defined(__APPLE__)
    std::uint64_t bytes = 0;
    std::size_t size = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 ? bytes : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long pageSize = sysconf(_SC_PAGESIZE);
    return (pages > 0 && pageSize > 0)
        ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(pageSize)
        : 0;
#endif
}

} // namespace

std::size_t domainMemoryBudgetBytes() noexcept {
    static const std::size_t budget = [] {
        const std::uint64_t physical = physicalMemoryBytes();
        const std::uint64_t bytes = physical > 0 ? physical / 2 : std::uint64_t{2} << 30;
        return static_cast<std::size_t>(
            std::min<std::uint64_t>(bytes, std::numeric_limits<std::size_t>::max()));
    }();
    return budget;
}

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
    double sum = 0.0;
    for (int y = 0; y < r; ++y) {
        for (int x = 0; x < r; ++x) {
            const float v = img.at(rx + x, ry + y);
            dst[y * r + x] = v;
            sum += static_cast<double>(v);
        }
    }

    const double meanD = sum / static_cast<double>(blockLen);
    const float mean = static_cast<float>(meanD);
    double normSq = 0.0;
    for (int i = 0; i < blockLen; ++i) {
        const double v = static_cast<double>(dst[i]) - meanD;
        dst[i] = static_cast<float>(v);
        normSq += v * v;
    }

    outMean = mean;
    outNormSq = static_cast<float>(normSq);
}

DomainPool buildDomainPool(const GrayImage& img, int r, int step, std::size_t maxBytes, std::string* errorOut) {
    const int d = r * 2;
    const int maxX = img.width - d;
    const int maxY = img.height - d;

    DomainPool pool;
    pool.blockSize = r;
    pool.blockLen = r * r;

    if (maxX < 0 || maxY < 0 || step <= 0) {
        if (errorOut) *errorOut = "Image is too small for the selected range size.";
        return pool;
    }

    const int uint16Max = static_cast<int>(std::numeric_limits<std::uint16_t>::max());
    if (maxX > uint16Max || maxY > uint16Max) {
        if (errorOut) *errorOut = "Image dimensions exceed the domain coordinate range.";
        return pool;
    }

    const std::size_t countX = static_cast<std::size_t>(maxX / step) + 1;
    const std::size_t countY = static_cast<std::size_t>(maxY / step) + 1;
    const std::size_t maxEntries = static_cast<std::size_t>(std::numeric_limits<int>::max());
    constexpr const char* kTooLarge =
        "Not enough memory for the domain pool; use a larger domain step or a smaller image.";
    if (countX > maxEntries / 8 || countY > (maxEntries / 8) / countX) {
        if (errorOut) *errorOut = kTooLarge;
        return pool;
    }
    const std::size_t totalEntries = countX * countY * 8;

    // Guard against extreme memory usage (e.g. 4096x4096, step=1, r=8 ~34 GiB).
    const std::size_t blockLenSz = static_cast<std::size_t>(pool.blockLen);
    const std::size_t perEntryBytes = sizeof(std::uint16_t) * 2
        + sizeof(std::uint8_t)
        + sizeof(float) * (2 + blockLenSz);
    if (totalEntries > maxBytes / perEntryBytes) {
        if (errorOut) *errorOut = kTooLarge;
        return pool;
    }

    pool.entryCount = static_cast<int>(totalEntries);
    pool.domainX.resize(totalEntries);
    pool.domainY.resize(totalEntries);
    pool.symmetry.resize(totalEntries);
    pool.means.resize(totalEntries);
    pool.normSq.resize(totalEntries);
    pool.centeredPixels.resize(totalEntries * blockLenSz);

    std::vector<float> raw(pool.blockLen);
    std::vector<float> centered(pool.blockLen);

    int idx = 0;
    for (int dy = 0; dy <= maxY; dy += step) {
        for (int dx = 0; dx <= maxX; dx += step) {
            downsampleDomain(img, dx, dy, r, raw.data());

            double sum = 0.0;
            for (int i = 0; i < pool.blockLen; ++i) {
                sum += static_cast<double>(raw[i]);
            }
            const double meanD = sum / static_cast<double>(pool.blockLen);
            const float mean = static_cast<float>(meanD);

            double nSqD = 0.0;
            for (int i = 0; i < pool.blockLen; ++i) {
                const double v = static_cast<double>(raw[i]) - meanD;
                centered[i] = static_cast<float>(v);
                nSqD += v * v;
            }
            const float nSq = static_cast<float>(nSqD);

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
