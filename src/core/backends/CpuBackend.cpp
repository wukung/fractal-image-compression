#include "core/backends/CpuBackend.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define FIC_X86_RUNTIME_AVX2 1
#include <immintrin.h>
#else
#define FIC_X86_RUNTIME_AVX2 0
#endif

namespace fic::detail {
namespace {

inline void updateBestCandidate(
    int e,
    float dot,
    float dNormSq,
    float scale,
    float rNormSq,
    int& bestIdx,
    float& bestError,
    float& bestScale) noexcept {
    const float err = rNormSq - 2.0f * scale * dot + scale * scale * dNormSq;
    if (err < bestError) {
        bestError = err;
        bestScale = scale;
        bestIdx = e;
    }
}

#if FIC_X86_RUNTIME_AVX2
bool cpuSupportsAvx2Fma() noexcept {
    static const bool kSupported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return kSupported;
}

__attribute__((target("avx2,fma")))
inline float hsum256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

// Runtime-dispatched AVX2+FMA domain search keeping range pixels in YMM registers.
__attribute__((target("avx2,fma")))
int searchBestDomainAvx2(
    const DomainPool& pool,
    const float* rCentered,
    int blockLen,
    float rNormSq,
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    float& bestErrorOut,
    float& bestScaleOut) noexcept {

    const int entryCount = pool.entryCount;
    const float* normSqPtr = pool.normSq.data();
    const float* dBase = pool.centeredPixels.data();

    int bestIdx = -1;
    float bestError = bestErrorOut;
    float bestScale = 0.0f;

    if (blockLen == 16) {
        const __m256 r0 = _mm256_loadu_ps(rCentered);
        const __m256 r1 = _mm256_loadu_ps(rCentered + 8);
        for (int e = 0; e < entryCount; ++e) {
            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 16;
            const __m256 d0 = _mm256_loadu_ps(dPtr);
            const __m256 d1 = _mm256_loadu_ps(dPtr + 8);
            const __m256 acc = _mm256_fmadd_ps(r1, d1, _mm256_mul_ps(r0, d0));
            const float dot = hsum256(acc);
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    } else if (blockLen == 64) {
        const __m256 r0 = _mm256_loadu_ps(rCentered + 0);
        const __m256 r1 = _mm256_loadu_ps(rCentered + 8);
        const __m256 r2 = _mm256_loadu_ps(rCentered + 16);
        const __m256 r3 = _mm256_loadu_ps(rCentered + 24);
        const __m256 r4 = _mm256_loadu_ps(rCentered + 32);
        const __m256 r5 = _mm256_loadu_ps(rCentered + 40);
        const __m256 r6 = _mm256_loadu_ps(rCentered + 48);
        const __m256 r7 = _mm256_loadu_ps(rCentered + 56);
        for (int e = 0; e < entryCount; ++e) {
            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 64;
            __m256 acc0 = _mm256_mul_ps(r0, _mm256_loadu_ps(dPtr + 0));
            __m256 acc1 = _mm256_mul_ps(r1, _mm256_loadu_ps(dPtr + 8));
            acc0 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(dPtr + 16), acc0);
            acc1 = _mm256_fmadd_ps(r3, _mm256_loadu_ps(dPtr + 24), acc1);
            acc0 = _mm256_fmadd_ps(r4, _mm256_loadu_ps(dPtr + 32), acc0);
            acc1 = _mm256_fmadd_ps(r5, _mm256_loadu_ps(dPtr + 40), acc1);
            acc0 = _mm256_fmadd_ps(r6, _mm256_loadu_ps(dPtr + 48), acc0);
            acc1 = _mm256_fmadd_ps(r7, _mm256_loadu_ps(dPtr + 56), acc1);
            const float dot = hsum256(_mm256_add_ps(acc0, acc1));
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    } else {
        for (int e = 0; e < entryCount; ++e) {
            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * blockLen;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= blockLen; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(rCentered + i), _mm256_loadu_ps(dPtr + i), acc);
            }
            float dot = hsum256(acc);
            for (; i < blockLen; ++i) {
                dot += rCentered[i] * dPtr[i];
            }
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    }

    bestErrorOut = bestError;
    bestScaleOut = bestScale;
    return bestIdx;
}

// Processes 4 range blocks per domain-pool scan, reusing each domain load 4x.
__attribute__((target("avx2,fma")))
void searchBestDomainBatch4Avx2(
    const DomainPool& pool,
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    int blockLen,
    const float rNormSq[4],
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    int bestIdxOut[4],
    float bestErrorOut[4],
    float bestScaleOut[4]) noexcept {

    const int entryCount = pool.entryCount;
    const float* normSqPtr = pool.normSq.data();
    const float* dBase = pool.centeredPixels.data();

    float bErr0 = bestErrorOut[0], bErr1 = bestErrorOut[1], bErr2 = bestErrorOut[2], bErr3 = bestErrorOut[3];
    float bScale0 = 0.0f, bScale1 = 0.0f, bScale2 = 0.0f, bScale3 = 0.0f;
    int bIdx0 = -1, bIdx1 = -1, bIdx2 = -1, bIdx3 = -1;
    const float rns0 = rNormSq[0], rns1 = rNormSq[1], rns2 = rNormSq[2], rns3 = rNormSq[3];

    if (blockLen == 16) {
        const __m256 r0a = _mm256_loadu_ps(r0);
        const __m256 r0b = _mm256_loadu_ps(r0 + 8);
        const __m256 r1a = _mm256_loadu_ps(r1);
        const __m256 r1b = _mm256_loadu_ps(r1 + 8);
        const __m256 r2a = _mm256_loadu_ps(r2);
        const __m256 r2b = _mm256_loadu_ps(r2 + 8);
        const __m256 r3a = _mm256_loadu_ps(r3);
        const __m256 r3b = _mm256_loadu_ps(r3 + 8);

        for (int e = 0; e < entryCount; ++e) {
            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                return;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float invDNormSq = 1.0f / dNormSq;
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 16;
            const __m256 da = _mm256_loadu_ps(dPtr);
            const __m256 db = _mm256_loadu_ps(dPtr + 8);

            const float dot0 = hsum256(_mm256_fmadd_ps(r0b, db, _mm256_mul_ps(r0a, da)));
            const float dot1 = hsum256(_mm256_fmadd_ps(r1b, db, _mm256_mul_ps(r1a, da)));
            const float dot2 = hsum256(_mm256_fmadd_ps(r2b, db, _mm256_mul_ps(r2a, da)));
            const float dot3 = hsum256(_mm256_fmadd_ps(r3b, db, _mm256_mul_ps(r3a, da)));

            updateBestCandidate(e, dot0, dNormSq, std::clamp(dot0 * invDNormSq, -maxScale, maxScale), rns0, bIdx0, bErr0, bScale0);
            updateBestCandidate(e, dot1, dNormSq, std::clamp(dot1 * invDNormSq, -maxScale, maxScale), rns1, bIdx1, bErr1, bScale1);
            updateBestCandidate(e, dot2, dNormSq, std::clamp(dot2 * invDNormSq, -maxScale, maxScale), rns2, bIdx2, bErr2, bScale2);
            updateBestCandidate(e, dot3, dNormSq, std::clamp(dot3 * invDNormSq, -maxScale, maxScale), rns3, bIdx3, bErr3, bScale3);
        }
    } else {
        for (int e = 0; e < entryCount; ++e) {
            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                return;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float invDNormSq = 1.0f / dNormSq;
            const float* dPtr = dBase + static_cast<std::size_t>(e) * blockLen;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= blockLen; i += 8) {
                const __m256 dv = _mm256_loadu_ps(dPtr + i);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), dv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), dv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), dv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), dv, a3);
            }
            float dot0 = hsum256(a0);
            float dot1 = hsum256(a1);
            float dot2 = hsum256(a2);
            float dot3 = hsum256(a3);
            for (; i < blockLen; ++i) {
                const float dv = dPtr[i];
                dot0 += r0[i] * dv;
                dot1 += r1[i] * dv;
                dot2 += r2[i] * dv;
                dot3 += r3[i] * dv;
            }

            updateBestCandidate(e, dot0, dNormSq, std::clamp(dot0 * invDNormSq, -maxScale, maxScale), rns0, bIdx0, bErr0, bScale0);
            updateBestCandidate(e, dot1, dNormSq, std::clamp(dot1 * invDNormSq, -maxScale, maxScale), rns1, bIdx1, bErr1, bScale1);
            updateBestCandidate(e, dot2, dNormSq, std::clamp(dot2 * invDNormSq, -maxScale, maxScale), rns2, bIdx2, bErr2, bScale2);
            updateBestCandidate(e, dot3, dNormSq, std::clamp(dot3 * invDNormSq, -maxScale, maxScale), rns3, bIdx3, bErr3, bScale3);
        }
    }

    bestIdxOut[0] = bIdx0; bestIdxOut[1] = bIdx1; bestIdxOut[2] = bIdx2; bestIdxOut[3] = bIdx3;
    bestErrorOut[0] = bErr0; bestErrorOut[1] = bErr1; bestErrorOut[2] = bErr2; bestErrorOut[3] = bErr3;
    bestScaleOut[0] = bScale0; bestScaleOut[1] = bScale1; bestScaleOut[2] = bScale2; bestScaleOut[3] = bScale3;
}
#endif

} // namespace

bool encodePlaneCpuRange(
    const GrayImage& input,
    const DomainPool& pool,
    int r,
    float maxScale,
    int workerThreads,
    int startBlock,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    const IDomainSearcher* searcher) {

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;
    const int blockLen = pool.blockLen;

    if (totalBlocks <= 0 || pool.entryCount <= 0) {
        return false;
    }

    startBlock = std::clamp(startBlock, 0, totalBlocks);
    if (startBlock >= totalBlocks) {
        return !isCancelled(cancelFlag);
    }
    const int actualThreads = resolveWorkerCount(workerThreads, totalBlocks - startBlock);
    maxScale = std::max(0.0f, maxScale);
    std::atomic<int> nextBlock{startBlock};
    std::atomic<int> completedBlocks{startBlock};

    auto worker = [&]() {
#if FIC_X86_RUNTIME_AVX2
        const bool useAvx2 = cpuSupportsAvx2Fma();
#endif
        constexpr int kBatch = 4;
        std::vector<float> batchBuf(static_cast<std::size_t>(kBatch) * blockLen);
        float batchMean[kBatch] = {};
        float batchNormSq[kBatch] = {};
        int batchBlockIdx[kBatch] = {};
        int activePos[kBatch] = {};

        auto finishBlock = [&](int slot, int bestIdx, float bestScale) {
            BlockTransform best = makeConstantTransform(batchMean[slot]);
            if (bestIdx >= 0) {
                best.domainX = pool.domainX[bestIdx];
                best.domainY = pool.domainY[bestIdx];
                best.symmetry = pool.symmetry[bestIdx];
                best.scale = bestScale;
                best.offset = batchMean[slot] - bestScale * pool.means[bestIdx];
            }
            transforms[static_cast<std::size_t>(batchBlockIdx[slot])] = best;
        };

        while (true) {
            if (isCancelled(cancelFlag)) {
                return;
            }

            const int baseIdx = nextBlock.fetch_add(kBatch, std::memory_order_relaxed);
            if (baseIdx >= totalBlocks) {
                return;
            }
            const int batchCount = std::min(kBatch, totalBlocks - baseIdx);

            int activeCount = 0;
            for (int s = 0; s < batchCount; ++s) {
                const int bIdx = baseIdx + s;
                batchBlockIdx[s] = bIdx;
                const int gx = bIdx % gridW;
                const int gy = bIdx / gridW;
                const int rx = gx * r;
                const int ry = gy * r;

                float* rCentered = batchBuf.data() + static_cast<std::size_t>(s) * blockLen;
                float rMean = 0.0f;
                float rNormSq = 0.0f;
                extractCenteredRangeBlock(input, rx, ry, r, rCentered, rMean, rNormSq);
                batchMean[s] = rMean;
                batchNormSq[s] = rNormSq;

                if (rNormSq <= kVarianceEpsilon) {
                    transforms[static_cast<std::size_t>(bIdx)] = makeConstantTransform(rMean);
                } else {
                    activePos[activeCount++] = s;
                }
            }

#if FIC_X86_RUNTIME_AVX2
            if (!searcher && useAvx2 && activeCount == kBatch) {
                const float* p0 = batchBuf.data() + static_cast<std::size_t>(activePos[0]) * blockLen;
                const float* p1 = batchBuf.data() + static_cast<std::size_t>(activePos[1]) * blockLen;
                const float* p2 = batchBuf.data() + static_cast<std::size_t>(activePos[2]) * blockLen;
                const float* p3 = batchBuf.data() + static_cast<std::size_t>(activePos[3]) * blockLen;
                const float ns[4] = {
                    batchNormSq[activePos[0]],
                    batchNormSq[activePos[1]],
                    batchNormSq[activePos[2]],
                    batchNormSq[activePos[3]]
                };
                int bestIdx[4] = {-1, -1, -1, -1};
                float bestErr[4] = {
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity()
                };
                float bestScale[4] = {};
                searchBestDomainBatch4Avx2(
                    pool, p0, p1, p2, p3, blockLen, ns, maxScale, cancelFlag, bestIdx, bestErr, bestScale);
                if (isCancelled(cancelFlag)) {
                    return;
                }
                for (int k = 0; k < 4; ++k) {
                    finishBlock(activePos[k], bestIdx[k], bestScale[k]);
                }
            } else
#endif
            {
                for (int k = 0; k < activeCount; ++k) {
                    if (isCancelled(cancelFlag)) {
                        return;
                    }
                    const int s = activePos[k];
                    const float* rCentered = batchBuf.data() + static_cast<std::size_t>(s) * blockLen;
                    const float rNormSq = batchNormSq[s];
                    float bestError = std::numeric_limits<float>::infinity();
                    int bestIdx = -1;
                    float bestScale = 0.0f;

                    if (searcher) {
                        SearchQuery query;
                        query.rCentered = rCentered;
                        query.rNormSq = rNormSq;
                        query.maxScale = maxScale;
                        query.cancelFlag = cancelFlag;
                        const SearchMatch match = searcher->search(pool, query);
                        if (isCancelled(cancelFlag)) {
                            return;
                        }
                        bestIdx = match.domainIndex;
                        bestScale = match.scale;
                    } else
#if FIC_X86_RUNTIME_AVX2
                    if (useAvx2) {
                        bestIdx = searchBestDomainAvx2(
                            pool, rCentered, blockLen, rNormSq, maxScale, cancelFlag, bestError, bestScale);
                        if (isCancelled(cancelFlag)) {
                            return;
                        }
                    } else
#endif
                    {
                        for (int e = 0; e < pool.entryCount; ++e) {
                            if ((e & 1023) == 0 && isCancelled(cancelFlag)) {
                                return;
                            }
                            const float dNormSq = pool.normSq[e];
                            if (!(dNormSq > kVarianceEpsilon)) {
                                continue;
                            }
                            const float* dPtr = pool.centeredPixels.data() + static_cast<std::size_t>(e) * blockLen;
                            float dot = 0.0f;
                            for (int i = 0; i < blockLen; ++i) {
                                dot += rCentered[i] * dPtr[i];
                            }
                            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
                            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
                        }
                    }

                    finishBlock(s, bestIdx, bestScale);
                }
            }

            const int prevDone = completedBlocks.fetch_add(batchCount, std::memory_order_relaxed);
            const int done = prevDone + batchCount;
            if (onProgress && (done == totalBlocks || (prevDone / 16) != (done / 16))) {
                onProgress(done, totalBlocks);
            }
        }
    };

    runWorkers(actualThreads, [&](int) {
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

} // namespace fic::detail
