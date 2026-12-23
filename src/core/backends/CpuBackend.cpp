#include "core/backends/CpuBackend.h"

#include "core/CpuDomainSearch.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace fic::detail {
namespace {

// Splits [startBlock, totalBlocks) into tiles of centered, non-flat range blocks
// and processes them on worker threads.
//   search(centered, normSq, count, scratch, matches) -> false if cancelled
//   describe(domainIndex) -> {x, y, mean} of a domain
template <typename Search, typename Describe>
bool encodeTiles(
    const GrayImage& input,
    int r,
    int tileSize,
    int workerThreads,
    int startBlock,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    const Search& search,
    const Describe& describe) {

    const int gridW = input.width / r;
    const int totalBlocks = gridW * (input.height / r);
    const std::size_t blockLen = static_cast<std::size_t>(r) * r;

    std::atomic<int> nextBlock{startBlock};
    std::atomic<int> completedBlocks{startBlock};

    const auto worker = [&] {
        std::vector<float> centered(static_cast<std::size_t>(tileSize) * blockLen);
        std::vector<float> means(tileSize);
        std::vector<float> normSq(tileSize);
        std::vector<int> blockIndices(tileSize);
        std::vector<RangeMatch> matches(tileSize);
        std::vector<float> scratch;

        while (!isCancelled(cancelFlag)) {
            const int baseIdx = nextBlock.fetch_add(tileSize, std::memory_order_relaxed);
            if (baseIdx >= totalBlocks) {
                return;
            }
            const int tileCount = std::min(tileSize, totalBlocks - baseIdx);

            int activeCount = 0;
            for (int bIdx = baseIdx; bIdx < baseIdx + tileCount; ++bIdx) {
                const BlockStats stats = extractCenteredRangeBlock(
                    input, (bIdx % gridW) * r, (bIdx / gridW) * r, r,
                    centered.data() + static_cast<std::size_t>(activeCount) * blockLen);
                if (stats.normSq <= kVarianceEpsilon) {
                    transforms[static_cast<std::size_t>(bIdx)] = makeConstantTransform(stats.mean);
                } else {
                    means[activeCount] = stats.mean;
                    normSq[activeCount] = stats.normSq;
                    blockIndices[activeCount] = bIdx;
                    ++activeCount;
                }
            }

            if (!search(centered.data(), normSq.data(), activeCount, scratch, matches.data())) {
                return;
            }

            for (int k = 0; k < activeCount; ++k) {
                const RangeMatch& m = matches[k];
                BlockTransform best = makeConstantTransform(means[k]);
                if (m.domainIndex >= 0) {
                    const auto domain = describe(m.domainIndex);
                    best.domainX = domain.x;
                    best.domainY = domain.y;
                    best.symmetry = m.symmetry;
                    best.scale = m.scale;
                    best.offset = means[k] - m.scale * domain.mean;
                }
                transforms[static_cast<std::size_t>(blockIndices[k])] = best;
            }

            const int prevDone = completedBlocks.fetch_add(tileCount, std::memory_order_relaxed);
            const int done = prevDone + tileCount;
            // Report at most once per 16 blocks; the GUI queues an event for each call.
            if (onProgress && (done == totalBlocks || prevDone / 16 != done / 16)) {
                onProgress(done, totalBlocks);
            }
        }
    };

    runWorkers(resolveWorkerCount(workerThreads, totalBlocks - startBlock), [&](int) {
        try {
            worker();
        } catch (...) {
            // Stop the other workers early; the result is discarded anyway.
            nextBlock.store(totalBlocks, std::memory_order_relaxed);
            throw;
        }
    });
    return !isCancelled(cancelFlag);
}

struct DomainInfo {
    std::uint16_t x;
    std::uint16_t y;
    float mean;
};

} // namespace

bool encodePlaneCpu(
    const GrayImage& input,
    SearchStrategy strategy,
    int r,
    int step,
    float maxScale,
    int workerThreads,
    int startBlock,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    const int totalBlocks = (input.width / r) * (input.height / r);
    if (totalBlocks <= 0) {
        return false;
    }
    startBlock = std::clamp(startBlock, 0, totalBlocks);
    maxScale = std::max(0.0f, maxScale);
    const std::size_t memoryBudget = domainMemoryBudgetBytes();

    if (strategy != SearchStrategy::Exhaustive && strategy != SearchStrategy::QuadrantClass) {
        // Searchers may keep their own reordered copy of the pool, so reserve half
        // of the budget for it.
        const DomainPool pool = buildDomainPool(input, r, step, memoryBudget / 2, errorOut, cancelFlag);
        if (pool.entryCount <= 0) {
            return false;
        }
        const std::unique_ptr<IDomainSearcher> searcher = createDomainSearcher(strategy);
        searcher->prepare(pool);
        return encodeTiles(
            input, r, 4, workerThreads, startBlock, transforms, onProgress, cancelFlag,
            [&](const float* centered, const float* normSq, int count, std::vector<float>&, RangeMatch* out) {
                for (int i = 0; i < count; ++i) {
                    const SearchQuery query{
                        centered + static_cast<std::size_t>(i) * pool.blockLen, normSq[i], maxScale, cancelFlag};
                    const SearchMatch match = searcher->search(pool, query);
                    if (isCancelled(cancelFlag)) {
                        return false;
                    }
                    out[i] = RangeMatch{};
                    if (match.domainIndex >= 0) {
                        out[i].domainIndex = match.domainIndex;
                        out[i].symmetry = pool.symmetry[match.domainIndex];
                        out[i].scale = match.scale;
                    }
                }
                return true;
            },
            [&](int e) { return DomainInfo{pool.domainX[e], pool.domainY[e], pool.means[e]}; });
    }

    const bool fast = strategy == SearchStrategy::QuadrantClass;
    const CompactDomainPool pool =
        buildCompactDomainPool(input, r, step, cancelFlag, fast, memoryBudget, errorOut);
    if (!pool.valid) {
        return false;
    }
    const SimdLevel simdLevel = detectSimdLevel();

    // Larger tiles reuse each cached domain panel for more range blocks. Cap the
    // tile so its range rows stay near L1/L2 size, and so small images still
    // split into enough tiles to keep every worker busy.
    constexpr std::size_t kMaxTileRowBytes = 64u * 1024u;
    // Two orderings recover most of the quality lost to near-tie quadrants; more
    // cost time for little gain (see T4 in Tech.html).
    constexpr int kFastOrderings = 2;
    const std::size_t rowsPerBlock = fast ? 2u * static_cast<std::size_t>(kFastOrderings) : 8u;
    const std::size_t rowBytesPerBlock = rowsPerBlock * static_cast<std::size_t>(pool.blockLen) * sizeof(float);
    const int cacheTile = static_cast<int>(
        std::clamp<std::size_t>(kMaxTileRowBytes / rowBytesPerBlock, 4u, 256u / rowsPerBlock));
    const int remaining = totalBlocks - startBlock;
    const int workers = std::max(1, resolveWorkerCount(workerThreads, remaining));
    const int tileSize = std::min(cacheTile, std::max(1, remaining / workers / 4));

    return encodeTiles(
        input, r, tileSize, workerThreads, startBlock, transforms, onProgress, cancelFlag,
        [&](const float* centered, const float*, int count, std::vector<float>& scratch, RangeMatch* out) {
            return fast
                ? searchClassifiedPool(
                    pool, centered, count, maxScale, kFastOrderings, simdLevel, cancelFlag, scratch, out)
                : searchCompactPool(
                    pool, centered, count, maxScale, simdLevel, cancelFlag, scratch, out);
        },
        [&](int e) { return DomainInfo{pool.domainX[e], pool.domainY[e], pool.means[e]}; });
}

} // namespace fic::detail
