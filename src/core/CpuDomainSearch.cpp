#include "core/CpuDomainSearch.h"

#include "core/BlockOps.h"

#include <algorithm>
#include <limits>

// The AVX2 kernel needs 16 YMM registers, so 32-bit x86 uses the portable kernel.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define FIC_X86_RUNTIME_AVX2 1
#include <immintrin.h>
#else
#define FIC_X86_RUNTIME_AVX2 0
#endif

namespace fic::detail {
namespace {

constexpr int kSymmetries = 8;
constexpr int kSymGroup = 4; // Symmetry rows evaluated together per kernel call

struct PanelView {
    const float* pixels;
    const float* normSq;
    const float* invNormSq;
    int firstDomain;
};

// Records the best lane of one symmetry row. Kept scalar because improvements are
// rare once the search has warmed up.
inline void takeBestLane(
    const float* scores, const float* scales, int lanes, int firstDomain, int sym, RangeMatch& best) noexcept {
    for (int l = 0; l < lanes; ++l) {
        if (scores[l] < best.score) {
            best.score = scores[l];
            best.scale = scales[l];
            best.domainIndex = firstDomain + l;
            best.symmetry = static_cast<std::uint8_t>(sym);
        }
    }
}

// Lane-wise loops have no float reduction, so compilers can vectorize them
// (SSE2, NEON, ...) without -ffast-math.
void searchPanelPortable(
    const PanelView& p, const float* rows, int symBase, int blockLen, float maxScale, RangeMatch& best) noexcept {
    for (int s = 0; s < kSymGroup; ++s) {
        const float* row = rows + static_cast<std::size_t>(s) * blockLen;
        float dot[kPanelLanes] = {};
        for (int k = 0; k < blockLen; ++k) {
            const float rv = row[k];
            const float* d = p.pixels + static_cast<std::size_t>(k) * kPanelLanes;
            for (int l = 0; l < kPanelLanes; ++l) {
                dot[l] += rv * d[l];
            }
        }
        float scales[kPanelLanes];
        float scores[kPanelLanes];
        for (int l = 0; l < kPanelLanes; ++l) {
            float sc = dot[l] * p.invNormSq[l];
            sc = sc < -maxScale ? -maxScale : sc;
            sc = sc > maxScale ? maxScale : sc;
            scales[l] = sc;
            scores[l] = sc * (sc * p.normSq[l] - 2.0f * dot[l]);
        }
        takeBestLane(scores, scales, kPanelLanes, p.firstDomain, symBase + s, best);
    }
}

#if FIC_X86_RUNTIME_AVX2
// GEMM-style microkernel: 4 symmetry rows x 16 domains uses 8 accumulators,
// 2 domain registers and 1 broadcast, which fits the 16 YMM registers.
__attribute__((target("avx2,fma")))
void searchPanelAvx2(
    const PanelView& p, const float* rows, int symBase, int blockLen, float maxScale, RangeMatch& best) noexcept {
    const float* r0 = rows;
    const float* r1 = r0 + blockLen;
    const float* r2 = r1 + blockLen;
    const float* r3 = r2 + blockLen;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
    __m256 c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    for (int k = 0; k < blockLen; ++k) {
        const float* d = p.pixels + static_cast<std::size_t>(k) * kPanelLanes;
        const __m256 lo = _mm256_load_ps(d);
        const __m256 hi = _mm256_load_ps(d + 8);
        __m256 rv = _mm256_broadcast_ss(r0 + k);
        a0 = _mm256_fmadd_ps(rv, lo, a0);
        a1 = _mm256_fmadd_ps(rv, hi, a1);
        rv = _mm256_broadcast_ss(r1 + k);
        b0 = _mm256_fmadd_ps(rv, lo, b0);
        b1 = _mm256_fmadd_ps(rv, hi, b1);
        rv = _mm256_broadcast_ss(r2 + k);
        c0 = _mm256_fmadd_ps(rv, lo, c0);
        c1 = _mm256_fmadd_ps(rv, hi, c1);
        rv = _mm256_broadcast_ss(r3 + k);
        d0 = _mm256_fmadd_ps(rv, lo, d0);
        d1 = _mm256_fmadd_ps(rv, hi, d1);
    }

    const __m256 dots[kSymGroup * 2] = {a0, a1, b0, b1, c0, c1, d0, d1};
    const __m256 maxS = _mm256_set1_ps(maxScale);
    const __m256 minS = _mm256_set1_ps(-maxScale);
    for (int i = 0; i < kSymGroup * 2; ++i) {
        const int laneBase = (i & 1) * 8;
        const __m256 dot = dots[i];
        const __m256 normSq = _mm256_load_ps(p.normSq + laneBase);
        const __m256 inv = _mm256_load_ps(p.invNormSq + laneBase);
        const __m256 scale = _mm256_min_ps(maxS, _mm256_max_ps(minS, _mm256_mul_ps(dot, inv)));
        const __m256 score = _mm256_mul_ps(
            scale, _mm256_sub_ps(_mm256_mul_ps(scale, normSq), _mm256_add_ps(dot, dot)));
        // Ordered compare: NaN scores never win.
        if (_mm256_movemask_ps(_mm256_cmp_ps(score, _mm256_set1_ps(best.score), _CMP_LT_OQ)) != 0) {
            alignas(32) float scores[8];
            alignas(32) float scales[8];
            _mm256_store_ps(scores, score);
            _mm256_store_ps(scales, scale);
            takeBestLane(scores, scales, 8, p.firstDomain + laneBase, symBase + i / 2, best);
        }
    }
}
#endif

} // namespace

SimdLevel detectSimdLevel() noexcept {
#if FIC_X86_RUNTIME_AVX2
    static const bool kAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (kAvx2) {
        return SimdLevel::Avx2Fma;
    }
#endif
    return SimdLevel::Portable;
}

CompactDomainPool buildCompactDomainPool(
    const GrayImage& img, int r, int step, const std::atomic<bool>* cancelFlag) {
    CompactDomainPool pool;
    if (r <= 0 || step <= 0) {
        return pool;
    }
    const int maxX = img.width - r * 2;
    const int maxY = img.height - r * 2;
    constexpr int kMaxCoord = std::numeric_limits<std::uint16_t>::max();
    if (maxX < 0 || maxY < 0 || maxX > kMaxCoord || maxY > kMaxCoord) {
        return pool;
    }
    const std::size_t gridCount =
        (static_cast<std::size_t>(maxX / step) + 1) * (static_cast<std::size_t>(maxY / step) + 1);
    if (gridCount > static_cast<std::size_t>(std::numeric_limits<int>::max() - kPanelLanes)) {
        return pool;
    }

    pool.valid = true;
    pool.blockSize = r;
    pool.blockLen = r * r;
    const std::size_t blockLen = static_cast<std::size_t>(pool.blockLen);
    const std::size_t panelFloats = blockLen * kPanelLanes;
    const std::size_t maxPanels = (gridCount + kPanelLanes - 1) / kPanelLanes;
    // Reserve for the worst case; panels dropped as flat are never touched.
    pool.pixels.reserve(maxPanels * panelFloats);
    pool.normSq.reserve(maxPanels * kPanelLanes);
    pool.invNormSq.reserve(maxPanels * kPanelLanes);
    pool.means.reserve(gridCount);
    pool.domainX.reserve(gridCount);
    pool.domainY.reserve(gridCount);

    std::vector<float> block(blockLen);
    for (int dy = 0; dy <= maxY; dy += step) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }
        for (int dx = 0; dx <= maxX; dx += step) {
            downsampleDomain(img, dx, dy, r, block.data());
            float sum = 0.0f;
            for (float v : block) {
                sum += v;
            }
            const float mean = sum / static_cast<float>(pool.blockLen);
            float normSq = 0.0f;
            for (float& v : block) {
                v -= mean;
                normSq += v * v;
            }
            if (!(normSq > kVarianceEpsilon)) {
                continue; // Flat (or NaN) domains cannot improve on a constant block
            }

            const int lane = pool.domainCount % kPanelLanes;
            if (lane == 0) {
                ++pool.panelCount;
                pool.pixels.resize(static_cast<std::size_t>(pool.panelCount) * panelFloats);
                pool.normSq.resize(static_cast<std::size_t>(pool.panelCount) * kPanelLanes);
                pool.invNormSq.resize(static_cast<std::size_t>(pool.panelCount) * kPanelLanes);
            }
            float* dst = pool.pixels.data() + static_cast<std::size_t>(pool.panelCount - 1) * panelFloats + lane;
            for (std::size_t k = 0; k < blockLen; ++k) {
                dst[k * kPanelLanes] = block[k];
            }
            pool.normSq[pool.domainCount] = normSq;
            pool.invNormSq[pool.domainCount] = 1.0f / normSq;
            pool.means.push_back(mean);
            pool.domainX.push_back(static_cast<std::uint16_t>(dx));
            pool.domainY.push_back(static_cast<std::uint16_t>(dy));
            ++pool.domainCount;
        }
    }
    return pool;
}

bool searchCompactPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    int count,
    float maxScale,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out) {

    const int r = pool.blockSize;
    const int blockLen = pool.blockLen;
    const std::size_t rangeFloats = static_cast<std::size_t>(kSymmetries) * blockLen;
    scratch.resize(static_cast<std::size_t>(count) * rangeFloats);

    // Decoding places domain pixel (x, y) at applySymmetry(x, y), so gathering the
    // range block through the same map lets one stored domain serve all symmetries.
    for (int i = 0; i < count; ++i) {
        out[i] = RangeMatch{};
        const float* src = centeredRanges + static_cast<std::size_t>(i) * blockLen;
        for (int sym = 0; sym < kSymmetries; ++sym) {
            float* row = scratch.data() + static_cast<std::size_t>(i) * rangeFloats
                + static_cast<std::size_t>(sym) * blockLen;
            for (int y = 0; y < r; ++y) {
                for (int x = 0; x < r; ++x) {
                    int ox = 0;
                    int oy = 0;
                    applySymmetry(sym, x, y, r, ox, oy);
                    row[y * r + x] = src[oy * r + ox];
                }
            }
        }
    }

    auto kernel = searchPanelPortable;
#if FIC_X86_RUNTIME_AVX2
    if (level == SimdLevel::Avx2Fma) {
        kernel = searchPanelAvx2;
    }
#else
    (void)level;
#endif

    // Panels are the outer loop so each one is read from memory once per range tile.
    for (int panel = 0; panel < pool.panelCount; ++panel) {
        if (cancelFlag && (panel & 63) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
            return false;
        }
        const std::size_t lane0 = static_cast<std::size_t>(panel) * kPanelLanes;
        const PanelView view{
            pool.pixels.data() + lane0 * blockLen,
            pool.normSq.data() + lane0,
            pool.invNormSq.data() + lane0,
            panel * kPanelLanes};
        for (int i = 0; i < count; ++i) {
            const float* rows = scratch.data() + static_cast<std::size_t>(i) * rangeFloats;
            kernel(view, rows, 0, blockLen, maxScale, out[i]);
            kernel(view, rows + static_cast<std::size_t>(kSymGroup) * blockLen, kSymGroup, blockLen, maxScale, out[i]);
        }
    }
    return true;
}

} // namespace fic::detail
