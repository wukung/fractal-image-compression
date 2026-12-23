#include "core/backends/CpuBackend.h"

#include "core/BlockOps.h"
#include "core/DomainPool.h"
#include "core/Parallel.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace fic::detail {
namespace {

// Larger tiles reuse each cached domain panel for more range blocks. Cap the tile
// so its rows stay near L1/L2 size, and so small images still split into enough
// tiles to keep every worker busy.
int chooseTileSize(int rowsPerRange, int blockLen, int blocks, int workers) noexcept {
    constexpr std::size_t kMaxTileRowBytes = 64u * 1024u;
    constexpr std::size_t kMaxTileRows = 256u;
    const std::size_t rows = static_cast<std::size_t>(std::max(1, rowsPerRange));
    const std::size_t bytesPerRange = rows * static_cast<std::size_t>(blockLen) * sizeof(float);
    const std::size_t cacheTile = std::clamp<std::size_t>(
        kMaxTileRowBytes / bytesPerRange, 4u, std::max<std::size_t>(4u, kMaxTileRows / rows));
    return std::min(static_cast<int>(cacheTile), std::max(1, blocks / std::max(1, workers) / 4));
}

} // namespace

bool encodeRangesCpu(
    const RangeJob& job,
    BlockTransform* transforms,
    float* squaredErrors,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag) {

    const CompactDomainPool& pool = job.searcher.pool();
    const int r = job.blockSize;
    const std::size_t blockLen = static_cast<std::size_t>(r) * r;
    const int workers = resolveWorkerCount(job.threads, job.count - job.first);
    const int tileSize =
        chooseTileSize(job.searcher.rowsPerRange(), r * r, job.count - job.first, workers);

    std::atomic<int> nextBlock{job.first};
    std::atomic<int> completedBlocks{job.first};

    const auto worker = [&] {
        std::vector<float> centered(static_cast<std::size_t>(tileSize) * blockLen);
        std::vector<float> means(tileSize);
        std::vector<float> normSq(tileSize);
        std::vector<int> blockIndices(tileSize);
        std::vector<RangeMatch> matches(tileSize);
        std::vector<float> scratch;

        while (!isCancelled(cancelFlag)) {
            const int baseIdx = nextBlock.fetch_add(tileSize, std::memory_order_relaxed);
            if (baseIdx >= job.count) {
                return;
            }
            const int tileCount = std::min(tileSize, job.count - baseIdx);

            int activeCount = 0;
            for (int bIdx = baseIdx; bIdx < baseIdx + tileCount; ++bIdx) {
                const RangeOrigin origin = job.origin(bIdx);
                const BlockStats stats = extractCenteredRangeBlock(
                    job.plane, origin.x, origin.y, r,
                    centered.data() + static_cast<std::size_t>(activeCount) * blockLen);
                if (stats.normSq <= kVarianceEpsilon) {
                    transforms[bIdx] = makeConstantTransform(stats.mean);
                    if (squaredErrors) {
                        squaredErrors[bIdx] = 0.0f;
                    }
                } else {
                    means[activeCount] = stats.mean;
                    normSq[activeCount] = stats.normSq;
                    blockIndices[activeCount] = bIdx;
                    ++activeCount;
                }
            }

            const RangeBatch batch{centered.data(), normSq.data(), activeCount, job.maxScale, cancelFlag};
            if (activeCount > 0 && !job.searcher.search(batch, scratch, matches.data())) {
                return;
            }

            for (int k = 0; k < activeCount; ++k) {
                const RangeMatch& m = matches[k];
                BlockTransform best = makeConstantTransform(means[k]);
                if (m.domainIndex >= 0) {
                    best.domainX = pool.domainX[m.domainIndex];
                    best.domainY = pool.domainY[m.domainIndex];
                    best.symmetry = m.symmetry;
                    best.scale = m.scale;
                    best.offset = means[k] - m.scale * pool.means[m.domainIndex];
                }
                transforms[blockIndices[k]] = best;
                if (squaredErrors) {
                    squaredErrors[blockIndices[k]] = std::max(0.0f, normSq[k] + m.score);
                }
            }

            const int prevDone = completedBlocks.fetch_add(tileCount, std::memory_order_relaxed);
            const int done = prevDone + tileCount;
            // Report at most once per 16 blocks; the GUI queues an event for each call.
            if (onProgress && (done == job.count || prevDone / 16 != done / 16)) {
                onProgress(done, job.count);
            }
        }
    };

    runWorkers(workers, [&](int) {
        try {
            worker();
        } catch (...) {
            // Stop the other workers early; the result is discarded anyway.
            nextBlock.store(job.count, std::memory_order_relaxed);
            throw;
        }
    });
    return !isCancelled(cancelFlag);
}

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

    const std::unique_ptr<IDomainSearcher> searcher = createDomainSearcher(strategy);
    if (!searcher->prepare({input, r, step, domainMemoryBudgetBytes(), cancelFlag}, errorOut)) {
        return false;
    }
    const int gridW = input.width / r;
    const RangeJob job{
        input,
        *searcher,
        r,
        static_cast<int>(transforms.size()),
        std::clamp(startBlock, 0, static_cast<int>(transforms.size())),
        [gridW, r](int index) { return RangeOrigin{index % gridW * r, index / gridW * r}; },
        std::max(0.0f, maxScale),
        workerThreads};
    return encodeRangesCpu(job, transforms.data(), nullptr, onProgress, cancelFlag);
}

} // namespace fic::detail
