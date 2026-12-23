#include "core/CpuDomainSearch.h"

#include "core/BlockOps.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

// The AVX2 kernel needs 16 YMM registers, so 32-bit x86 uses the portable kernel.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define FIC_X86_RUNTIME_AVX2 1
#include <immintrin.h>
#else
#define FIC_X86_RUNTIME_AVX2 0
#endif

namespace fic::detail {
namespace {

constexpr const char* kTooLarge =
    "Not enough memory for the domain pool; use a larger domain step or a smaller image.";
constexpr int kSymmetries = 8;
constexpr int kRowGroup = 4; // Rows evaluated together per kernel call

// Ranges with fewer candidates than this are searched exhaustively, which keeps
// small images and rare classes from losing quality. Such searches are cheap.
constexpr int kMinClassCandidates = 1024;

// One range block in one orientation. Zero pixels never improve `best`.
struct SearchRow {
    const float* pixels;
    RangeMatch* best;
    std::uint8_t symmetry;
};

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
void searchRowPortable(const PanelView& p, const SearchRow& searchRow, int blockLen, float maxScale) noexcept {
    const float* row = searchRow.pixels;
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
    takeBestLane(scores, scales, kPanelLanes, p.firstDomain, searchRow.symmetry, *searchRow.best);
}

void searchPanelPortable(
    const PanelView& p, const SearchRow* rows, int blockLen, float maxScale) noexcept {
    for (int s = 0; s < kRowGroup; ++s) {
        searchRowPortable(p, rows[s], blockLen, maxScale);
    }
}

PanelView viewPanel(const CompactDomainPool& pool, int panel) noexcept {
    const std::size_t lane0 = static_cast<std::size_t>(panel) * kPanelLanes;
    return {
        pool.pixels.data() + lane0 * pool.blockLen,
        pool.normSq.data() + lane0,
        pool.invNormSq.data() + lane0,
        panel * kPanelLanes};
}

#if FIC_X86_RUNTIME_AVX2
// GEMM-style microkernel: 4 rows x 16 domains uses 8 accumulators,
// 2 domain registers and 1 broadcast, which fits the 16 YMM registers.
__attribute__((target("avx2,fma")))
void searchPanelAvx2(
    const PanelView& p, const SearchRow* rows, int blockLen, float maxScale) noexcept {
    const float* r0 = rows[0].pixels;
    const float* r1 = rows[1].pixels;
    const float* r2 = rows[2].pixels;
    const float* r3 = rows[3].pixels;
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

    const __m256 dots[kRowGroup * 2] = {a0, a1, b0, b1, c0, c1, d0, d1};
    const __m256 maxS = _mm256_set1_ps(maxScale);
    const __m256 minS = _mm256_set1_ps(-maxScale);
    for (int i = 0; i < kRowGroup * 2; ++i) {
        const int laneBase = (i & 1) * 8;
        RangeMatch& best = *rows[i / 2].best;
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
            takeBestLane(scores, scales, 8, p.firstDomain + laneBase, rows[i / 2].symmetry, best);
        }
    }
}
#endif

using PanelKernel = void (*)(const PanelView&, const SearchRow*, int, float) noexcept;

PanelKernel selectKernel(SimdLevel level) noexcept {
#if FIC_X86_RUNTIME_AVX2
    if (level == SimdLevel::Avx2Fma) {
        return searchPanelAvx2;
    }
#endif
    (void)level;
    return searchPanelPortable;
}

// Panels are the outer loop so each one is read from memory once per range tile.
// `rows.size()` must be a multiple of kRowGroup. Returns false if cancelled.
bool searchPanels(
    const CompactDomainPool& pool, int panelBegin, int panelEnd, const std::vector<SearchRow>& rows,
    float maxScale, PanelKernel kernel, const std::atomic<bool>* cancelFlag) noexcept {
    if (rows.empty()) {
        return true;
    }
    for (int panel = panelBegin; panel < panelEnd; ++panel) {
        if (cancelFlag && (panel & 63) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
            return false;
        }
        const PanelView view = viewPanel(pool, panel);
        for (std::size_t i = 0; i < rows.size(); i += kRowGroup) {
            kernel(view, rows.data() + i, pool.blockLen, maxScale);
        }
    }
    return true;
}

// Quadrant indices (y * 2 + x) from darkest to brightest.
using QuadrantOrder = std::array<int, 4>;

struct OrderClass {
    std::uint8_t blockClass = 0;
    std::uint8_t toCanonical = 0; // Symmetry that moves the block to canonical orientation
};

struct ClassTables {
    std::array<OrderClass, 256> byOrder{};
    std::array<std::uint8_t, kSymmetries> inverse{};
    std::array<std::array<std::uint8_t, kSymmetries>, kSymmetries> compose{}; // [outer][inner]
};

int orderCode(const QuadrantOrder& o) noexcept {
    return (o[0] << 6) | (o[1] << 4) | (o[2] << 2) | o[3];
}

int mapQuadrant(int sym, int q) noexcept {
    int ox = 0;
    int oy = 0;
    applySymmetry(sym, q % 2, q / 2, 2, ox, oy);
    return oy * 2 + ox;
}

ClassTables buildClassTables() {
    ClassTables t;
    for (int outer = 0; outer < kSymmetries; ++outer) {
        for (int inner = 0; inner < kSymmetries; ++inner) {
            for (int sym = 0; sym < kSymmetries; ++sym) {
                bool same = true;
                for (int q = 0; q < 4; ++q) {
                    same = same && mapQuadrant(sym, q) == mapQuadrant(outer, mapQuadrant(inner, q));
                }
                if (same) {
                    t.compose[outer][inner] = static_cast<std::uint8_t>(sym);
                }
            }
            if (t.compose[outer][inner] == 0) {
                t.inverse[outer] = static_cast<std::uint8_t>(inner);
            }
        }
    }

    // The canonical member of each orbit is the one with the smallest code.
    std::array<int, kBlockClasses> canonicalCodes{};
    int classCount = 0;
    QuadrantOrder order{0, 1, 2, 3};
    do {
        int bestCode = 256;
        int bestSym = 0;
        for (int sym = 0; sym < kSymmetries; ++sym) {
            QuadrantOrder moved{};
            for (int i = 0; i < 4; ++i) {
                moved[i] = mapQuadrant(sym, order[i]);
            }
            if (orderCode(moved) < bestCode) {
                bestCode = orderCode(moved);
                bestSym = sym;
            }
        }
        int cls = 0;
        while (cls < classCount && canonicalCodes[cls] != bestCode) {
            ++cls;
        }
        if (cls == classCount) {
            canonicalCodes[classCount++] = bestCode;
        }
        t.byOrder[orderCode(order)] = {static_cast<std::uint8_t>(cls), static_cast<std::uint8_t>(bestSym)};
    } while (std::next_permutation(order.begin(), order.end()));
    return t;
}

const ClassTables& classTables() {
    static const ClassTables tables = buildClassTables();
    return tables;
}

// Sorts quadrant sums; the middle row and column of odd-sized blocks are ignored
// so that symmetries map quadrants exactly.
QuadrantOrder rankQuadrants(const float* block, int r, std::array<float, 4>& sums) noexcept {
    sums = {};
    const int half = r / 2;
    const int upper = r - half;
    for (int y = 0; y < half; ++y) {
        for (int x = 0; x < half; ++x) {
            sums[0] += block[y * r + x];
            sums[1] += block[y * r + upper + x];
            sums[2] += block[(upper + y) * r + x];
            sums[3] += block[(upper + y) * r + upper + x];
        }
    }
    // Swap-based sort always yields a permutation, even with NaN sums.
    QuadrantOrder order{0, 1, 2, 3};
    for (int i = 1; i < 4; ++i) {
        for (int j = i; j > 0 && sums[order[j]] < sums[order[j - 1]]; --j) {
            std::swap(order[j], order[j - 1]);
        }
    }
    return order;
}

// Resets `out` and writes all 8 orientations of each range block to `scratch`,
// giving 8 consecutive rows per range.
std::vector<SearchRow> orientRanges(
    const CompactDomainPool& pool, const float* centeredRanges, int count,
    std::vector<float>& scratch, RangeMatch* out) {
    const std::size_t blockLen = static_cast<std::size_t>(pool.blockLen);
    scratch.resize(static_cast<std::size_t>(count) * kSymmetries * blockLen);
    std::vector<SearchRow> rows;
    rows.reserve(static_cast<std::size_t>(count) * kSymmetries);
    for (int i = 0; i < count; ++i) {
        out[i] = RangeMatch{};
        for (int sym = 0; sym < kSymmetries; ++sym) {
            float* row = scratch.data() + rows.size() * blockLen;
            orientRange(centeredRanges + static_cast<std::size_t>(i) * blockLen, sym, pool.blockSize, row);
            rows.push_back({row, &out[i], static_cast<std::uint8_t>(sym)});
        }
    }
    return rows;
}

void padRows(std::vector<SearchRow>& rows, const float* zeroRow, RangeMatch* unused) {
    while (rows.size() % kRowGroup != 0) {
        rows.push_back({zeroRow, unused, 0});
    }
}

// Converts matches against canonical domains back to symmetries of the original ones.
void resolveSymmetries(const CompactDomainPool& pool, RangeMatch* out, int count) {
    if (!pool.classified) {
        return;
    }
    const ClassTables& tables = classTables();
    for (int i = 0; i < count; ++i) {
        if (out[i].domainIndex >= 0) {
            out[i].symmetry = tables.compose[out[i].symmetry][pool.canonicalSymmetry[out[i].domainIndex]];
        }
    }
}

} // namespace

void orientRange(const float* src, int sym, int r, float* dst) noexcept {
    for (int y = 0; y < r; ++y) {
        for (int x = 0; x < r; ++x) {
            int ox = 0;
            int oy = 0;
            applySymmetry(sym, x, y, r, ox, oy);
            dst[y * r + x] = src[oy * r + ox];
        }
    }
}

void searchPanelRow(
    const CompactDomainPool& pool, int panel, const float* row, std::uint8_t symmetry, float maxScale,
    RangeMatch& best) noexcept {
    searchRowPortable(viewPanel(pool, panel), {row, &best, symmetry}, pool.blockLen, maxScale);
}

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
    const GrayImage& img, int r, int step, const std::atomic<bool>* cancelFlag, bool classified,
    std::size_t maxBytes, std::string* errorOut) {
    CompactDomainPool pool;
    const auto fail = [errorOut](const char* message) {
        if (errorOut) *errorOut = message;
        return CompactDomainPool{};
    };
    if (r <= 0 || step <= 0 || (classified && r < 2)) {
        return fail("Invalid compression parameters.");
    }
    const int maxX = img.width - r * 2;
    const int maxY = img.height - r * 2;
    constexpr int kMaxCoord = std::numeric_limits<std::uint16_t>::max();
    if (maxX < 0 || maxY < 0 || maxX > kMaxCoord || maxY > kMaxCoord) {
        return fail("Image is too small or too large for the selected range size.");
    }
    const std::size_t gridCount =
        (static_cast<std::size_t>(maxX / step) + 1) * (static_cast<std::size_t>(maxY / step) + 1);
    if (gridCount > static_cast<std::size_t>(std::numeric_limits<int>::max() - kPanelLanes * kBlockClasses)) {
        return fail(kTooLarge);
    }
    // Classified pools need up to one partly filled panel per class.
    const std::size_t maxLanes = gridCount + static_cast<std::size_t>(kPanelLanes) * kBlockClasses;
    const std::size_t laneBytes = sizeof(float) * (static_cast<std::size_t>(r) * r + 3)
        + sizeof(std::uint16_t) * 2 + sizeof(std::uint8_t) + sizeof(OrderClass);
    if (maxLanes > maxBytes / laneBytes) {
        return fail(kTooLarge);
    }

    pool.blockSize = r;
    pool.blockLen = r * r;
    pool.classified = classified;
    const std::size_t blockLen = static_cast<std::size_t>(pool.blockLen);
    const std::size_t panelFloats = blockLen * kPanelLanes;

    // Calls visit(gridIndex, dx, dy, mean, normSq) with `block` holding the centered
    // pixels of every non-flat domain. Returns false if cancelled.
    std::vector<float> block(blockLen);
    const auto forEachDomain = [&](auto&& visit) {
        std::size_t gridIndex = 0;
        for (int dy = 0; dy <= maxY; dy += step) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return false;
            }
            for (int dx = 0; dx <= maxX; dx += step, ++gridIndex) {
                downsampleDomain(img, dx, dy, r, block.data());
                const auto [mean, normSq] = centerBlock(block.data(), pool.blockLen);
                if (normSq > kVarianceEpsilon) { // Flat (or NaN) domains cannot beat a constant block
                    visit(gridIndex, dx, dy, mean, normSq);
                }
            }
        }
        return true;
    };

    // Classified pools need class sizes up front to place each class contiguously.
    std::vector<OrderClass> domainClasses;
    std::array<int, kBlockClasses> nextSlot{};
    if (classified) {
        const ClassTables& tables = classTables();
        domainClasses.resize(gridCount);
        const bool done = forEachDomain([&](std::size_t gridIndex, int, int, float, float) {
            std::array<float, 4> sums{};
            const OrderClass oc = tables.byOrder[orderCode(rankQuadrants(block.data(), r, sums))];
            domainClasses[gridIndex] = oc;
            ++pool.classDomainCount[oc.blockClass];
        });
        if (!done) {
            return {};
        }
        for (int c = 0; c < kBlockClasses; ++c) {
            nextSlot[c] = pool.classPanelBegin[c] * kPanelLanes;
            pool.classPanelBegin[c + 1] =
                pool.classPanelBegin[c] + (pool.classDomainCount[c] + kPanelLanes - 1) / kPanelLanes;
        }
    }

    const auto resizePanels = [&](int panels) {
        const std::size_t lanes = static_cast<std::size_t>(panels) * kPanelLanes;
        pool.panelCount = panels;
        pool.pixels.resize(static_cast<std::size_t>(panels) * panelFloats);
        pool.normSq.resize(lanes);
        pool.invNormSq.resize(lanes);
        pool.means.resize(lanes);
        pool.domainX.resize(lanes);
        pool.domainY.resize(lanes);
    };
    if (classified) {
        resizePanels(pool.classPanelBegin[kBlockClasses]);
        pool.canonicalSymmetry.resize(static_cast<std::size_t>(pool.panelCount) * kPanelLanes);
    } else {
        // Reserve for the worst case; panels dropped as flat are never touched.
        const std::size_t maxPanels = (gridCount + kPanelLanes - 1) / kPanelLanes;
        const std::size_t maxLanes = maxPanels * kPanelLanes;
        pool.pixels.reserve(maxPanels * panelFloats);
        pool.normSq.reserve(maxLanes);
        pool.invNormSq.reserve(maxLanes);
        pool.means.reserve(maxLanes);
        pool.domainX.reserve(maxLanes);
        pool.domainY.reserve(maxLanes);
    }

    std::vector<float> canonical(classified ? blockLen : 0);
    const bool done = forEachDomain([&](std::size_t gridIndex, int dx, int dy, float mean, float normSq) {
        const float* src = block.data();
        int slot = pool.domainCount;
        if (classified) {
            const OrderClass oc = domainClasses[gridIndex];
            slot = nextSlot[oc.blockClass]++;
            orientRange(block.data(), classTables().inverse[oc.toCanonical], r, canonical.data());
            src = canonical.data();
            pool.canonicalSymmetry[slot] = oc.toCanonical;
        } else if (slot % kPanelLanes == 0) {
            resizePanels(pool.panelCount + 1);
        }
        const int lane = slot % kPanelLanes;
        float* dst = pool.pixels.data() + static_cast<std::size_t>(slot / kPanelLanes) * panelFloats + lane;
        for (std::size_t k = 0; k < blockLen; ++k) {
            dst[k * kPanelLanes] = src[k];
        }
        pool.normSq[slot] = normSq;
        pool.invNormSq[slot] = 1.0f / normSq;
        pool.means[slot] = mean;
        pool.domainX[slot] = static_cast<std::uint16_t>(dx);
        pool.domainY[slot] = static_cast<std::uint16_t>(dy);
        ++pool.domainCount;
    });
    if (!done) {
        return {};
    }
    pool.valid = true;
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

    const std::vector<SearchRow> rows = orientRanges(pool, centeredRanges, count, scratch, out);
    if (!searchPanels(pool, 0, pool.panelCount, rows, maxScale, selectKernel(level), cancelFlag)) {
        return false;
    }
    resolveSymmetries(pool, out, count);
    return true;
}

CompactDomainPool reorderCompactPool(const CompactDomainPool& pool, const std::vector<int>& order) {
    CompactDomainPool sorted = pool;
    const std::size_t blockLen = static_cast<std::size_t>(pool.blockLen);
    const auto firstPixel = [&](std::size_t slot) {
        return slot / kPanelLanes * kPanelLanes * blockLen + slot % kPanelLanes;
    };
    for (std::size_t to = 0; to < order.size(); ++to) {
        const std::size_t from = static_cast<std::size_t>(order[to]);
        const float* src = pool.pixels.data() + firstPixel(from);
        float* dst = sorted.pixels.data() + firstPixel(to);
        for (std::size_t k = 0; k < blockLen; ++k) {
            dst[k * kPanelLanes] = src[k * kPanelLanes];
        }
        sorted.normSq[to] = pool.normSq[from];
        sorted.invNormSq[to] = pool.invNormSq[from];
        sorted.means[to] = pool.means[from];
        sorted.domainX[to] = pool.domainX[from];
        sorted.domainY[to] = pool.domainY[from];
    }
    return sorted;
}

bool searchNormSortedPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    const float* normSq,
    int count,
    float maxScale,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out) {

    std::vector<SearchRow> rows = orientRanges(pool, centeredRanges, count, scratch, out);
    const PanelKernel kernel = selectKernel(level);
    constexpr int kPanelsPerCheck = 8;
    for (int panel = 0; panel < pool.panelCount; panel += kPanelsPerCheck) {
        // The first lane has the highest norm of all remaining domains. A domain of
        // norm d leaves at least (|r| - maxScale * d)^2 when maxScale * d < |r|.
        const float reach = maxScale * std::sqrt(pool.normSq[static_cast<std::size_t>(panel) * kPanelLanes]);
        const auto finished = [&](const SearchRow& row) {
            const float rangeNormSq = normSq[row.best - out];
            const float gap = std::sqrt(rangeNormSq) - reach;
            const float tolerance = 1e-5f * (rangeNormSq + 1.0f);
            return gap > 0.0f && gap * gap - rangeNormSq > row.best->score + tolerance;
        };
        // All 8 rows of a range share `best`, so whole row groups are removed.
        rows.erase(std::remove_if(rows.begin(), rows.end(), finished), rows.end());
        if (rows.empty()) {
            return true;
        }
        const int panelEnd = std::min(panel + kPanelsPerCheck, pool.panelCount);
        if (!searchPanels(pool, panel, panelEnd, rows, maxScale, kernel, cancelFlag)) {
            return false;
        }
    }
    return true;
}

bool searchClassifiedPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    int count,
    float maxScale,
    int orderings,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out) {

    if (!pool.classified) {
        return false;
    }
    const ClassTables& tables = classTables();
    const std::size_t blockLen = static_cast<std::size_t>(pool.blockLen);
    orderings = std::clamp(orderings, 1, 4);

    // At most 8 rows per range, plus one shared zero row used as padding.
    scratch.assign((static_cast<std::size_t>(count) * kSymmetries + 1) * blockLen, 0.0f);
    const float* zeroRow = scratch.data();
    float* nextRow = scratch.data() + blockLen;
    RangeMatch unused;
    std::array<std::vector<SearchRow>, kBlockClasses> classRows;

    for (int i = 0; i < count; ++i) {
        out[i] = RangeMatch{};
        const float* range = centeredRanges + static_cast<std::size_t>(i) * blockLen;
        std::array<float, 4> sums{};
        const QuadrantOrder order = rankQuadrants(range, pool.blockSize, sums);

        // Near-tie quadrants can rank either way, so extra orderings swap the
        // adjacent pairs with the smallest brightness gaps.
        std::array<int, 3> pairs{0, 1, 2};
        std::array<float, 3> gaps{};
        for (int g = 0; g < 3; ++g) {
            gaps[g] = sums[order[g + 1]] - sums[order[g]];
        }
        for (int a = 1; a < 3; ++a) {
            for (int b = a; b > 0 && gaps[pairs[b]] < gaps[pairs[b - 1]]; --b) {
                std::swap(pairs[b], pairs[b - 1]);
            }
        }

        std::array<OrderClass, kSymmetries> targets{};
        int targetCount = 0;
        int candidates = 0;
        for (int k = 0; k < orderings; ++k) {
            QuadrantOrder variant = order;
            if (k > 0) {
                std::swap(variant[pairs[k - 1]], variant[pairs[k - 1] + 1]);
            }
            const QuadrantOrder reversed{variant[3], variant[2], variant[1], variant[0]};
            for (const QuadrantOrder& o : {variant, reversed}) {
                targets[targetCount] = tables.byOrder[orderCode(o)];
                candidates += pool.classDomainCount[targets[targetCount].blockClass];
                ++targetCount;
            }
        }

        const auto addRow = [&](int sym) {
            orientRange(range, sym, pool.blockSize, nextRow);
            const SearchRow row{nextRow, &out[i], static_cast<std::uint8_t>(sym)};
            nextRow += blockLen;
            return row;
        };
        if (candidates < kMinClassCandidates) {
            for (int sym = 0; sym < kSymmetries; ++sym) {
                const SearchRow row = addRow(sym);
                for (auto& rows : classRows) {
                    rows.push_back(row);
                }
            }
        } else {
            for (int t = 0; t < targetCount; ++t) {
                classRows[targets[t].blockClass].push_back(addRow(tables.inverse[targets[t].toCanonical]));
            }
        }
    }

    const PanelKernel kernel = selectKernel(level);
    for (int c = 0; c < kBlockClasses; ++c) {
        padRows(classRows[c], zeroRow, &unused);
        if (!searchPanels(
                pool, pool.classPanelBegin[c], pool.classPanelBegin[c + 1], classRows[c],
                maxScale, kernel, cancelFlag)) {
            return false;
        }
    }
    resolveSymmetries(pool, out, count);
    return true;
}

} // namespace fic::detail
