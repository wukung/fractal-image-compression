#include "core/backends/BlasBackend.h"
#include "core/ComputeBackend.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace fic::detail {

bool encodePlaneBlas(
    ComputeBackend backend,
    const GrayImage& input,
    const DomainPool& pool,
    int r,
    float maxScale,
    int workerThreads,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    int& fallbackStartBlockOut) {

    fallbackStartBlockOut = 0;

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;
    const int blockLen = pool.blockLen;

    if (totalBlocks <= 0 || pool.entryCount <= 0) {
        return false;
    }

    MatMulBContext bCtx;
    std::string initErr;
    if (!bCtx.init(backend, pool.entryCount, blockLen, pool.centeredPixels.data(), &initErr)) {
        std::cerr << "Warning: failed to initialize backend '" << backendName(backend)
                  << "'; falling back to CPU";
        if (!initErr.empty()) {
            std::cerr << " (" << initErr << ")";
        }
        std::cerr << ".\n";
        return false;
    }

    const int actualThreads = resolveWorkerCount(workerThreads, totalBlocks);

    const bool isCuda = (backend == ComputeBackend::NvidiaCuda);
    const bool useResidentB = (isCuda && bCtx.valid());
    const std::size_t kMaxTileBytes = isCuda
        ? (64u * 1024u * 1024u)  // 64 MiB cap for GPU batching
        : (16u * 1024u * 1024u); // 16 MiB scratch cap for CPU BLAS
    const std::size_t kPreferredTileRows = 256u;

    // Use 2D (M, N) tiling whenever B is not pinned as a single resident GPU
    // matrix so large domain pools never collapse tileSize to 1 or allocate huge rows.
    int tileSize = 1;
    int nTileSize = pool.entryCount;
    if (useResidentB) {
        const std::size_t rowBytes = static_cast<std::size_t>(pool.entryCount) * sizeof(float);
        const std::size_t maxRowsByMem = rowBytes > 0
            ? std::max<std::size_t>(1u, kMaxTileBytes / rowBytes)
            : 1u;
        tileSize = static_cast<int>(std::min<std::size_t>(
            std::min<std::size_t>(kPreferredTileRows, maxRowsByMem),
            static_cast<std::size_t>(totalBlocks)));
    } else {
        tileSize = static_cast<int>(std::min<std::size_t>(
            kPreferredTileRows,
            static_cast<std::size_t>(totalBlocks)));
        const std::size_t colBytes = static_cast<std::size_t>(tileSize) * sizeof(float);
        const std::size_t maxColsByMem = colBytes > 0
            ? std::max<std::size_t>(1u, kMaxTileBytes / colBytes)
            : 1u;
        nTileSize = static_cast<int>(std::min<std::size_t>(
            maxColsByMem,
            static_cast<std::size_t>(pool.entryCount)));
    }

    std::vector<float> rTile(static_cast<std::size_t>(tileSize) * blockLen);
    std::vector<float> rMeans(tileSize);
    std::vector<float> rNormSq(tileSize);
    std::vector<float> bestErrors(tileSize);
    std::vector<BlockTransform> bestTransforms(tileSize);
    std::vector<int> activeBlockIndices;
    activeBlockIndices.reserve(tileSize);
    std::vector<float> dotMatrix;
    dotMatrix.reserve(static_cast<std::size_t>(tileSize) * static_cast<std::size_t>(nTileSize));

    for (int tileStart = 0; tileStart < totalBlocks; tileStart += tileSize) {
        if (isCancelled(cancelFlag)) {
            return false;
        }

        const int tileEnd = std::min(tileStart + tileSize, totalBlocks);
        activeBlockIndices.clear();
        int activeCount = 0;

        for (int bIdx = tileStart; bIdx < tileEnd; ++bIdx) {
            const int gx = bIdx % gridW;
            const int gy = bIdx / gridW;
            const int rx = gx * r;
            const int ry = gy * r;

            float* dstRow = rTile.data() + static_cast<std::size_t>(activeCount) * blockLen;
            float mean = 0.0f;
            float normSq = 0.0f;
            extractCenteredRangeBlock(input, rx, ry, r, dstRow, mean, normSq);

            if (normSq <= kVarianceEpsilon) {
                transforms[static_cast<std::size_t>(bIdx)] = makeConstantTransform(mean);
            } else {
                rMeans[activeCount] = mean;
                rNormSq[activeCount] = normSq;
                bestErrors[activeCount] = std::numeric_limits<float>::infinity();
                bestTransforms[activeCount] = BlockTransform{};
                activeBlockIndices.push_back(bIdx);
                ++activeCount;
            }
        }

        if (activeCount > 0) {
            for (int domStart = 0; domStart < pool.entryCount; domStart += nTileSize) {
                if (isCancelled(cancelFlag)) {
                    return false;
                }

                const int domCount = std::min(nTileSize, pool.entryCount - domStart);
                dotMatrix.resize(static_cast<std::size_t>(activeCount) * static_cast<std::size_t>(domCount));
                const float* bTilePtr = pool.centeredPixels.data()
                    + static_cast<std::size_t>(domStart) * static_cast<std::size_t>(blockLen);
                MatMulBContext* domCtx = useResidentB ? &bCtx : nullptr;

                std::string backendErr;
                if (!matMulNT(
                        backend,
                        activeCount,
                        domCount,
                        blockLen,
                        rTile.data(),
                        bTilePtr,
                        dotMatrix.data(),
                        &backendErr,
                        domCtx)) {
                    std::cerr << "Warning: backend '" << backendName(backend)
                              << "' failed at runtime; falling back to CPU";
                    if (!backendErr.empty()) {
                        std::cerr << " (" << backendErr << ")";
                    }
                    std::cerr << ".\n";
                    fallbackStartBlockOut = tileStart;
                    return false;
                }

                if (isCancelled(cancelFlag)) {
                    return false;
                }

                auto selectBest = [&](int rowStart, int rowEnd) {
                    for (int row = rowStart; row < rowEnd; ++row) {
                        if (isCancelled(cancelFlag)) {
                            return;
                        }
                        const float mean = rMeans[row];
                        const float normSq = rNormSq[row];
                        const float* dots = dotMatrix.data()
                            + static_cast<std::size_t>(row) * static_cast<std::size_t>(domCount);

                        float bestError = bestErrors[row];
                        BlockTransform best = bestTransforms[row];

                        for (int j = 0; j < domCount; ++j) {
                            if ((j & 255) == 0 && isCancelled(cancelFlag)) {
                                return;
                            }
                            evaluateDomainCandidate(pool, domStart + j, dots[j], mean, normSq, maxScale, bestError, best);
                        }

                        bestErrors[row] = bestError;
                        bestTransforms[row] = best;
                    }
                };

                const int scanThreads = std::min(actualThreads, activeCount);
                if (scanThreads <= 1 || domCount < 512) {
                    selectBest(0, activeCount);
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve(scanThreads);
                    const int chunk = (activeCount + scanThreads - 1) / scanThreads;
                    for (int t = 0; t < scanThreads; ++t) {
                        const int rs = t * chunk;
                        const int re = std::min(rs + chunk, activeCount);
                        if (rs < re) {
                            threads.emplace_back(selectBest, rs, re);
                        }
                    }
                    for (auto& th : threads) {
                        th.join();
                    }
                }
            }

            if (isCancelled(cancelFlag)) {
                return false;
            }
            for (int row = 0; row < activeCount; ++row) {
                transforms[static_cast<std::size_t>(activeBlockIndices[row])] = bestTransforms[row];
            }
        }

        if (isCancelled(cancelFlag)) {
            return false;
        }

        if (onProgress) {
            onProgress(tileEnd, totalBlocks);
        }
    }

    return !isCancelled(cancelFlag);
}

} // namespace fic::detail
