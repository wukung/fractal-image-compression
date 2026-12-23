#pragma once

#include "core/BlockOps.h"
#include "core/Codec.h"
#include "core/DomainSearch.h"
#include "core/Parallel.h"
#include "core/Types.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fic::detail {

using fic::DomainPool;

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
// most maxBytes. Returns a pool with entryCount == 0 on failure, setting errorOut
// (if provided), or when cancelled.
DomainPool buildDomainPool(
    const GrayImage& img, int r, int step, std::size_t maxBytes, std::string* errorOut = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr);

// Resolves the actual worker thread count for encoding `totalBlocks`.
int resolveWorkerCount(int requestedThreads, int totalBlocks) noexcept;

// Checks the optional cancellation flag with relaxed memory ordering.
[[nodiscard]] inline bool isCancelled(const std::atomic<bool>* cancelFlag) noexcept {
    return cancelFlag && cancelFlag->load(std::memory_order_relaxed);
}

// Wraps `onProgress` with internally owned state so counts are strictly
// monotonic and serialized across worker threads and backend fallbacks.
ProgressCallback makeMonotonicProgress(const ProgressCallback& onProgress);

} // namespace fic::detail
