#pragma once

#include "core/Codec.h"
#include "core/DomainSearch.h"
#include "core/Types.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace fic::detail {

using fic::DomainPool;
using fic::kVarianceEpsilon;

// Maps source pixel (x, y) in an n x n block under D4 symmetry index [0..7].
inline void applySymmetry(int sym, int x, int y, int n, int& ox, int& oy) noexcept {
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
void downsampleDomain(const GrayImage& img, int dx, int dy, int r, float* dst) noexcept;

// Extracts an r x r range block at (rx, ry), subtracts its mean into dst, and
// outputs the block mean and squared L2 norm of the centered pixels.
void extractCenteredRangeBlock(
    const GrayImage& img,
    int rx,
    int ry,
    int r,
    float* dst,
    float& outMean,
    float& outNormSq) noexcept;

// Builds the zero-contrast transform for a constant range block.
[[nodiscard]] inline BlockTransform makeConstantTransform(float mean) noexcept {
    BlockTransform best;
    best.domainX = 0;
    best.domainY = 0;
    best.symmetry = 0;
    best.scale = 0.0f;
    best.offset = mean;
    return best;
}

// Evaluates a single domain entry dot-product against a centered range block
// and updates (bestError, best) if it improves the fit.
inline void evaluateDomainCandidate(
    const DomainPool& pool,
    int entryIdx,
    float dot,
    float rMean,
    float rNormSq,
    float maxScale,
    float& bestError,
    BlockTransform& best) noexcept {

    const float dNormSq = pool.normSq[entryIdx];
    if (!(dNormSq > kVarianceEpsilon)) {
        return;
    }

    const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
    const float err = rNormSq - 2.0f * scale * dot + scale * scale * dNormSq;

    if (err < bestError) {
        bestError = err;
        best.domainX = pool.domainX[entryIdx];
        best.domainY = pool.domainY[entryIdx];
        best.symmetry = pool.symmetry[entryIdx];
        best.scale = scale;
        best.offset = rMean - scale * pool.means[entryIdx];
    }
}

// Host memory budget for domain search data: half of physical memory, or 2 GiB
// if the amount of physical memory cannot be determined.
std::size_t domainMemoryBudgetBytes() noexcept;

// Builds the expanded (8x D4 symmetries) contiguous 1D domain pool, using at
// most maxBytes. Returns a pool with entryCount == 0 and sets errorOut (if
// provided) on failure.
DomainPool buildDomainPool(
    const GrayImage& img, int r, int step, std::size_t maxBytes, std::string* errorOut = nullptr);

// Resolves the actual worker thread count for encoding `totalBlocks`.
int resolveWorkerCount(int requestedThreads, int totalBlocks) noexcept;

// Runs task(0) ... task(count - 1) on worker threads and waits for all of them.
// The first exception thrown by any task is rethrown on the calling thread. If
// the system cannot start enough threads, the calling thread runs the rest.
template <typename Task>
void runWorkers(int count, const Task& task) {
    std::exception_ptr firstError;
    std::mutex errorMutex;
    const auto guarded = [&](int index) noexcept {
        try {
            task(index);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(errorMutex);
            if (!firstError) {
                firstError = std::current_exception();
            }
        }
    };

    std::vector<std::thread> threads;
    int started = 0;
    if (count > 1) {
        try {
            threads.reserve(static_cast<std::size_t>(count));
            for (; started < count; ++started) {
                threads.emplace_back(guarded, started);
            }
        } catch (const std::bad_alloc&) {
        } catch (const std::system_error&) {
        }
    }
    for (int index = started; index < count; ++index) {
        guarded(index);
    }
    for (auto& thread : threads) {
        thread.join();
    }
    if (firstError) {
        std::rethrow_exception(firstError);
    }
}

// Checks the optional cancellation flag with relaxed memory ordering.
[[nodiscard]] inline bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag && cancelFlag->load(std::memory_order_relaxed);
}

// Wraps `onProgress` with internally owned state so counts are strictly
// monotonic and serialized across worker threads and backend fallbacks.
ProgressCallback makeMonotonicProgress(const ProgressCallback& onProgress);

} // namespace fic::detail
