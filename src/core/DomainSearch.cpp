#include "core/DomainSearch.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define FIC_SEARCH_X86_AVX2 1
#include <immintrin.h>
#else
#define FIC_SEARCH_X86_AVX2 0
#endif

namespace fic {
namespace {

constexpr int kFisherClassCount = 24; // 4! permutations of quadrant means

bool equalsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

inline float dotProductScalar(const float* a, const float* b, int len) noexcept {
    float dot = 0.0f;
    for (int i = 0; i < len; ++i) {
        dot += a[i] * b[i];
    }
    return dot;
}

#if FIC_SEARCH_X86_AVX2
bool searcherHasAvx2Fma() noexcept {
    static const bool kSupported = []() {
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return kSupported;
}

// Always inlined into target("avx2,fma") scan loops to avoid per-entry call overhead.
__attribute__((target("avx2,fma"), always_inline))
inline float dotProductAvx2Inline(const float* a, const float* b, int len) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        const __m256 va0 = _mm256_loadu_ps(a + i);
        const __m256 vb0 = _mm256_loadu_ps(b + i);
        const __m256 va1 = _mm256_loadu_ps(a + i + 8);
        const __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    for (; i + 8 <= len; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    const __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc0), hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float total = _mm_cvtss_f32(sum);
    for (; i < len; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

__attribute__((target("avx2,fma")))
SearchMatch scanExhaustiveAvx2(const DomainPool& pool, const SearchQuery& query) noexcept {
    SearchMatch best;
    const int blockLen = pool.blockLen;
    const float* rCentered = query.rCentered;
    const float* pixels = pool.centeredPixels.data();
    const float maxScale = std::max(0.0f, query.maxScale);
    for (int e = 0; e < pool.entryCount; ++e) {
        if (query.cancelFlag && (e & 1023) == 0 && query.cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }
        const float dNormSq = pool.normSq[e];
        if (!(dNormSq > kVarianceEpsilon)) {
            continue;
        }
        const float* dPtr = pixels + static_cast<std::size_t>(e) * blockLen;
        const float dot = dotProductAvx2Inline(rCentered, dPtr, blockLen);
        evaluateDomainCandidate(e, dot, dNormSq, maxScale, query.rNormSq, best);
    }
    return best;
}

__attribute__((target("avx2,fma")))
SearchMatch scanNormPrunedAvx2(
    const float* pixels,
    const float* norms,
    const float* normSqs,
    const int* origIndices,
    std::size_t count,
    int blockLen,
    const SearchQuery& query) noexcept {
    SearchMatch best;
    const float rNorm = std::sqrt(query.rNormSq);
    const float maxScale = std::max(0.0f, query.maxScale);
    const float pruneTol = 1e-5f * (query.rNormSq + 1.0f);
    const float* rCentered = query.rCentered;

    for (std::size_t i = 0; i < count; ++i) {
        if (query.cancelFlag && (i & 1023u) == 0u && query.cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }
        const float scaledD = maxScale * norms[i];
        if (scaledD < rNorm) {
            const float diff = rNorm - scaledD;
            if (diff * diff > best.error + pruneTol) {
                break;
            }
        }
        const float* dPtr = pixels + i * static_cast<std::size_t>(blockLen);
        const float dot = dotProductAvx2Inline(rCentered, dPtr, blockLen);
        evaluateDomainCandidate(origIndices[i], dot, normSqs[i], maxScale, query.rNormSq, best);
    }
    return best;
}

__attribute__((target("avx2,fma")))
bool scanBucketAvx2(
    const float* pixels,
    const float* normSqs,
    const int* origIndices,
    std::size_t start,
    std::size_t end,
    int blockLen,
    const SearchQuery& query,
    SearchMatch& best) noexcept {
    const float maxScale = std::max(0.0f, query.maxScale);
    const float* rCentered = query.rCentered;
    for (std::size_t i = start; i < end; ++i) {
        if (query.cancelFlag && ((i - start) & 1023u) == 0u
            && query.cancelFlag->load(std::memory_order_relaxed)) {
            return false;
        }
        const float* dPtr = pixels + i * static_cast<std::size_t>(blockLen);
        const float dot = dotProductAvx2Inline(rCentered, dPtr, blockLen);
        evaluateDomainCandidate(origIndices[i], dot, normSqs[i], maxScale, query.rNormSq, best);
    }
    return true;
}
#endif

SearchMatch searchExhaustiveRange(
    const DomainPool& pool,
    const SearchQuery& query) noexcept {
#if FIC_SEARCH_X86_AVX2
    if (searcherHasAvx2Fma()) {
        return scanExhaustiveAvx2(pool, query);
    }
#endif
    SearchMatch best;
    const int blockLen = pool.blockLen;
    const float maxScale = std::max(0.0f, query.maxScale);
    for (int e = 0; e < pool.entryCount; ++e) {
        if (query.cancelFlag && (e & 1023) == 0 && query.cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }
        const float dNormSq = pool.normSq[e];
        if (!(dNormSq > kVarianceEpsilon)) {
            continue;
        }
        const float* dPtr = pool.centeredPixels.data() + static_cast<std::size_t>(e) * blockLen;
        const float dot = dotProductScalar(query.rCentered, dPtr, blockLen);
        evaluateDomainCandidate(e, dot, dNormSq, maxScale, query.rNormSq, best);
    }
    return best;
}

// Converts a permutation of {0, 1, 2, 3} into its Lehmer rank in [0, 23].
int permutationRank4(const std::array<int, 4>& order) noexcept {
    constexpr std::array<int, 4> kFact = {6, 2, 1, 1};
    int rank = 0;
    for (int i = 0; i < 4; ++i) {
        int smaller = 0;
        for (int j = i + 1; j < 4; ++j) {
            if (order[j] < order[i]) {
                ++smaller;
            }
        }
        rank += smaller * kFact[i];
    }
    return rank;
}

// Computes the Fisher quadrant mean-ordering class index in [0, 23].
// When `reversedOut` is non-null, also computes the class corresponding to the
// negated block (-pixels), which matches negative contrast scales (s < 0).
int fisherQuadrantClass(const float* pixels, int r, int* reversedOut = nullptr) noexcept {
    if (r < 2) {
        if (reversedOut) {
            *reversedOut = 0;
        }
        return 0;
    }
    const int mid = r / 2;
    std::array<float, 4> qSum = {0.0f, 0.0f, 0.0f, 0.0f};
    std::array<int, 4> qCount = {0, 0, 0, 0};

    for (int y = 0; y < r; ++y) {
        const int qy = (y >= mid) ? 2 : 0;
        const float* row = pixels + static_cast<std::size_t>(y) * r;
        for (int x = 0; x < r; ++x) {
            const int q = qy | ((x >= mid) ? 1 : 0);
            qSum[q] += row[x];
            qCount[q] += 1;
        }
    }

    std::array<float, 4> qMean = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = 0; q < 4; ++q) {
        qMean[q] = (qCount[q] > 0) ? (qSum[q] / static_cast<float>(qCount[q])) : 0.0f;
    }

    std::array<int, 4> asc = {0, 1, 2, 3};
    std::sort(asc.begin(), asc.end(), [&qMean](int a, int b) {
        if (qMean[a] != qMean[b]) {
            return qMean[a] < qMean[b];
        }
        return a < b;
    });

    if (reversedOut) {
        std::array<int, 4> desc = {0, 1, 2, 3};
        std::sort(desc.begin(), desc.end(), [&qMean](int a, int b) {
            if (qMean[a] != qMean[b]) {
                return qMean[a] > qMean[b];
            }
            return a < b;
        });
        *reversedOut = permutationRank4(desc);
    }

    return permutationRank4(asc);
}

class ExhaustiveSearcher final : public IDomainSearcher {
public:
    SearchStrategy strategy() const noexcept override { return SearchStrategy::Exhaustive; }

    void prepare(const DomainPool& /*pool*/) override {}

    SearchMatch search(const DomainPool& pool, const SearchQuery& query) const noexcept override {
        return searchExhaustiveRange(pool, query);
    }
};

// Exact Cauchy-Schwarz / maxScale lower-bound pruning.
// Packs non-flat domains into contiguous SoA arrays sorted by (dNorm desc, origIndex asc)
// for cache-friendly inlined AVX2 scanning, deterministic tie-breaking, and early exit.
class NormPrunedSearcher final : public IDomainSearcher {
public:
    SearchStrategy strategy() const noexcept override { return SearchStrategy::NormPruned; }

    void prepare(const DomainPool& pool) override {
        m_blockLen = pool.blockLen;
        m_sortedNorm.clear();
        m_sortedNormSq.clear();
        m_sortedOrigIdx.clear();
        m_sortedPixels.clear();

        struct Entry {
            float dNorm = 0.0f;
            float dNormSq = 0.0f;
            int index = 0;
        };

        std::vector<Entry> entries;
        entries.reserve(static_cast<std::size_t>(pool.entryCount));
        for (int e = 0; e < pool.entryCount; ++e) {
            const float dNormSq = pool.normSq[e];
            if (dNormSq > kVarianceEpsilon) {
                entries.push_back(Entry{std::sqrt(dNormSq), dNormSq, e});
            }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            if (a.dNorm != b.dNorm) {
                return a.dNorm > b.dNorm;
            }
            return a.index < b.index;
        });

        const std::size_t n = entries.size();
        m_sortedNorm.resize(n);
        m_sortedNormSq.resize(n);
        m_sortedOrigIdx.resize(n);
        m_sortedPixels.resize(n * static_cast<std::size_t>(m_blockLen));

        const float* srcPixels = pool.centeredPixels.data();
        for (std::size_t i = 0; i < n; ++i) {
            m_sortedNorm[i] = entries[i].dNorm;
            m_sortedNormSq[i] = entries[i].dNormSq;
            m_sortedOrigIdx[i] = entries[i].index;
            const float* src = srcPixels + static_cast<std::size_t>(entries[i].index) * m_blockLen;
            float* dst = m_sortedPixels.data() + i * static_cast<std::size_t>(m_blockLen);
            std::copy(src, src + m_blockLen, dst);
        }
    }

    SearchMatch search(const DomainPool& /*pool*/, const SearchQuery& query) const noexcept override {
#if FIC_SEARCH_X86_AVX2
        if (searcherHasAvx2Fma()) {
            return scanNormPrunedAvx2(
                m_sortedPixels.data(),
                m_sortedNorm.data(),
                m_sortedNormSq.data(),
                m_sortedOrigIdx.data(),
                m_sortedOrigIdx.size(),
                m_blockLen,
                query);
        }
#endif
        SearchMatch best;
        const int blockLen = m_blockLen;
        const float rNorm = std::sqrt(query.rNormSq);
        const float maxScale = std::max(0.0f, query.maxScale);
        const float pruneTol = 1e-5f * (query.rNormSq + 1.0f);
        const float* rCentered = query.rCentered;
        const float* pixels = m_sortedPixels.data();
        const std::size_t count = m_sortedOrigIdx.size();

        for (std::size_t i = 0; i < count; ++i) {
            if (query.cancelFlag && (i & 1023u) == 0u && query.cancelFlag->load(std::memory_order_relaxed)) {
                return {};
            }
            const float scaledD = maxScale * m_sortedNorm[i];
            if (scaledD < rNorm) {
                const float diff = rNorm - scaledD;
                if (diff * diff > best.error + pruneTol) {
                    break;
                }
            }
            const float* dPtr = pixels + i * static_cast<std::size_t>(blockLen);
            const float dot = dotProductScalar(rCentered, dPtr, blockLen);
            evaluateDomainCandidate(m_sortedOrigIdx[i], dot, m_sortedNormSq[i], maxScale, query.rNormSq, best);
        }
        return best;
    }

private:
    int m_blockLen = 0;
    std::vector<float> m_sortedNorm;
    std::vector<float> m_sortedNormSq;
    std::vector<int> m_sortedOrigIdx;
    std::vector<float> m_sortedPixels;
};

// Classic Fisher quadrant mean-ordering classification (24 buckets).
// Searches both the ascending-mean bucket (positive contrast) and the reversed
// descending-mean bucket (negative contrast). Packs buckets contiguously for
// cache-friendly inlined AVX2 scanning. Falls back to exhaustive scan only if
// both candidate buckets are empty.
class FisherClassSearcher final : public IDomainSearcher {
public:
    SearchStrategy strategy() const noexcept override { return SearchStrategy::FisherClass; }

    void prepare(const DomainPool& pool) override {
        m_blockSize = pool.blockSize;
        m_blockLen = pool.blockLen;
        m_bucketOffset.fill(0);
        m_bucketNormSq.clear();
        m_bucketOrigIdx.clear();
        m_bucketPixels.clear();

        std::array<std::vector<int>, kFisherClassCount> tempBuckets;
        const float* pixels = pool.centeredPixels.data();
        for (int e = 0; e < pool.entryCount; ++e) {
            if (!(pool.normSq[e] > kVarianceEpsilon)) {
                continue;
            }
            const int cls = fisherQuadrantClass(pixels + static_cast<std::size_t>(e) * m_blockLen, m_blockSize);
            tempBuckets[cls].push_back(e);
        }

        std::size_t total = 0;
        for (int c = 0; c < kFisherClassCount; ++c) {
            m_bucketOffset[c] = total;
            total += tempBuckets[c].size();
        }
        m_bucketOffset[kFisherClassCount] = total;

        m_bucketNormSq.resize(total);
        m_bucketOrigIdx.resize(total);
        m_bucketPixels.resize(total * static_cast<std::size_t>(m_blockLen));

        std::size_t cursor = 0;
        for (int c = 0; c < kFisherClassCount; ++c) {
            for (int e : tempBuckets[c]) {
                m_bucketNormSq[cursor] = pool.normSq[e];
                m_bucketOrigIdx[cursor] = e;
                const float* src = pixels + static_cast<std::size_t>(e) * m_blockLen;
                float* dst = m_bucketPixels.data() + cursor * static_cast<std::size_t>(m_blockLen);
                std::copy(src, src + m_blockLen, dst);
                ++cursor;
            }
        }
    }

    SearchMatch search(const DomainPool& pool, const SearchQuery& query) const noexcept override {
        int revCls = 0;
        const int cls = fisherQuadrantClass(query.rCentered, m_blockSize, &revCls);

        const std::size_t b0Start = m_bucketOffset[cls];
        const std::size_t b0End = m_bucketOffset[cls + 1];
        const std::size_t b1Start = m_bucketOffset[revCls];
        const std::size_t b1End = m_bucketOffset[revCls + 1];
        const bool hasB0 = (b0Start < b0End);
        const bool hasB1 = (revCls != cls) && (b1Start < b1End);

        if (!hasB0 && !hasB1) {
            return searchExhaustiveRange(pool, query);
        }

        SearchMatch best;
#if FIC_SEARCH_X86_AVX2
        if (searcherHasAvx2Fma()) {
            if (hasB0 && !scanBucketAvx2(
                    m_bucketPixels.data(), m_bucketNormSq.data(), m_bucketOrigIdx.data(),
                    b0Start, b0End, m_blockLen, query, best)) {
                return {};
            }
            if (hasB1 && !scanBucketAvx2(
                    m_bucketPixels.data(), m_bucketNormSq.data(), m_bucketOrigIdx.data(),
                    b1Start, b1End, m_blockLen, query, best)) {
                return {};
            }
            return best;
        }
#endif
        auto scanBucketScalar = [&](std::size_t start, std::size_t end) {
            const int blockLen = m_blockLen;
            const float maxScale = std::max(0.0f, query.maxScale);
            const float* rCentered = query.rCentered;
            const float* pixels = m_bucketPixels.data();
            for (std::size_t i = start; i < end; ++i) {
                if (query.cancelFlag && ((i - start) & 1023u) == 0u
                    && query.cancelFlag->load(std::memory_order_relaxed)) {
                    return false;
                }
                const float* dPtr = pixels + i * static_cast<std::size_t>(blockLen);
                const float dot = dotProductScalar(rCentered, dPtr, blockLen);
                evaluateDomainCandidate(m_bucketOrigIdx[i], dot, m_bucketNormSq[i], maxScale, query.rNormSq, best);
            }
            return true;
        };

        if (hasB0 && !scanBucketScalar(b0Start, b0End)) {
            return {};
        }
        if (hasB1 && !scanBucketScalar(b1Start, b1End)) {
            return {};
        }
        return best;
    }

private:
    int m_blockSize = 0;
    int m_blockLen = 0;
    std::array<std::size_t, kFisherClassCount + 1> m_bucketOffset = {};
    std::vector<float> m_bucketNormSq;
    std::vector<int> m_bucketOrigIdx;
    std::vector<float> m_bucketPixels;
};

} // namespace

const char* IDomainSearcher::name() const noexcept {
    return searchStrategyName(strategy());
}

std::unique_ptr<IDomainSearcher> createDomainSearcher(SearchStrategy strategy) {
    switch (strategy) {
    case SearchStrategy::NormPruned:
        return std::make_unique<NormPrunedSearcher>();
    case SearchStrategy::FisherClass:
        return std::make_unique<FisherClassSearcher>();
    case SearchStrategy::QuadrantClass:
        return nullptr; // Searches a classified CompactDomainPool instead
    case SearchStrategy::Exhaustive:
    default:
        return std::make_unique<ExhaustiveSearcher>();
    }
}

const std::vector<SearchStrategy>& availableSearchStrategies() {
    static const std::vector<SearchStrategy> kStrategies = {
        SearchStrategy::Exhaustive,
        SearchStrategy::NormPruned,
        SearchStrategy::FisherClass,
        SearchStrategy::QuadrantClass,
    };
    return kStrategies;
}

const char* searchStrategyName(SearchStrategy strategy) noexcept {
    switch (strategy) {
    case SearchStrategy::Exhaustive:  return "Exhaustive";
    case SearchStrategy::NormPruned:  return "Norm-Pruned (Exact)";
    case SearchStrategy::FisherClass: return "Fisher 24-Class";
    case SearchStrategy::QuadrantClass: return "Fast (Quadrant Class)";
    }
    return "Exhaustive";
}

const char* searchStrategyShortKey(SearchStrategy strategy) noexcept {
    switch (strategy) {
    case SearchStrategy::Exhaustive:  return "exhaustive";
    case SearchStrategy::NormPruned:  return "norm-pruned";
    case SearchStrategy::FisherClass: return "fisher";
    case SearchStrategy::QuadrantClass: return "fast";
    }
    return "exhaustive";
}

bool searchStrategySupportsAcceleratedBackend(SearchStrategy strategy) noexcept {
    return strategy == SearchStrategy::Exhaustive;
}

bool parseSearchStrategyKey(std::string_view key, SearchStrategy& out) noexcept {
    if (equalsIgnoreCaseAscii(key, "exhaustive")
        || equalsIgnoreCaseAscii(key, "full")
        || equalsIgnoreCaseAscii(key, "brute")) {
        out = SearchStrategy::Exhaustive;
        return true;
    }
    if (equalsIgnoreCaseAscii(key, "norm-pruned")
        || equalsIgnoreCaseAscii(key, "norm")
        || equalsIgnoreCaseAscii(key, "normpruned")
        || equalsIgnoreCaseAscii(key, "pruned")) {
        out = SearchStrategy::NormPruned;
        return true;
    }
    if (equalsIgnoreCaseAscii(key, "fisher")
        || equalsIgnoreCaseAscii(key, "fisher24")
        || equalsIgnoreCaseAscii(key, "quadrant")) {
        out = SearchStrategy::FisherClass;
        return true;
    }
    if (equalsIgnoreCaseAscii(key, "fast")
        || equalsIgnoreCaseAscii(key, "classified")) {
        out = SearchStrategy::QuadrantClass;
        return true;
    }
    return false;
}

} // namespace fic
