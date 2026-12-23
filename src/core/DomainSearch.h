#pragma once

#include "core/Types.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace fic {

// Minimum centered L2 squared norm below which a block is treated as flat.
inline constexpr float kVarianceEpsilon = 1e-6f;

// Precomputed 1D domain pool to avoid repeating DC/offset math during search.
// Shared across all IDomainSearcher implementations and SIMD/GPU backends.
struct DomainPool {
    int blockSize = 0;
    int blockLen = 0;
    int entryCount = 0;
    std::vector<std::uint16_t> domainX;
    std::vector<std::uint16_t> domainY;
    std::vector<std::uint8_t> symmetry;
    std::vector<float> means;          // Size: entryCount
    std::vector<float> normSq;         // Size: entryCount
    std::vector<float> centeredPixels; // Contiguous 1D array: entryCount * blockLen
};

struct SearchQuery {
    const float* rCentered = nullptr;
    float rNormSq = 0.0f;
    float maxScale = 0.99f;
    const std::atomic<bool>* cancelFlag = nullptr;
};

struct SearchMatch {
    int domainIndex = -1;
    float error = std::numeric_limits<float>::infinity();
    float scale = 0.0f;
};

// Shared helper for computing the clamped optimal scale and L2 error against a
// single domain pool entry.
inline void evaluateDomainCandidate(
    int entryIndex,
    float dot,
    float dNormSq,
    float maxScale,
    float rNormSq,
    SearchMatch& best) noexcept {
    const float clampedMax = std::max(0.0f, maxScale);
    const float scale = std::clamp(dot / dNormSq, -clampedMax, clampedMax);
    const float err = rNormSq - 2.0f * scale * dot + scale * scale * dNormSq;
    if (err < best.error || (err == best.error && entryIndex < best.domainIndex)) {
        best.error = err;
        best.scale = scale;
        best.domainIndex = entryIndex;
    }
}

// Pluggable domain pool classification and search interface.
//
// To add a new research strategy:
//   1. Add an enumerator to SearchStrategy in core/Types.h.
//   2. Implement a subclass of IDomainSearcher (build indices/keys in prepare(),
//      keep search() thread-safe and const).
//   3. Register it in DomainSearch.cpp (availableSearchStrategies, metadata,
//      and createDomainSearcher).
class IDomainSearcher {
public:
    virtual ~IDomainSearcher() = default;

    [[nodiscard]] virtual SearchStrategy strategy() const noexcept = 0;
    [[nodiscard]] virtual const char* name() const noexcept;

    // Builds any auxiliary index, sorting order, or classification buckets once
    // per image plane. Called from a single thread before parallel search().
    virtual void prepare(const DomainPool& pool) = 0;

    // Finds the best matching domain entry for the centered range block query.
    // Must be safe to call concurrently from multiple worker threads.
    // Callers must pass the same DomainPool instance given to prepare().
    [[nodiscard]] virtual SearchMatch search(
        const DomainPool& pool,
        const SearchQuery& query) const noexcept = 0;
};

// Factory returning a fresh searcher instance for the requested strategy.
std::unique_ptr<IDomainSearcher> createDomainSearcher(SearchStrategy strategy);

// Lists all compiled search strategies.
const std::vector<SearchStrategy>& availableSearchStrategies();

// Human-readable name for logs and UI.
const char* searchStrategyName(SearchStrategy strategy) noexcept;

// Short CLI key ("exhaustive", "norm-pruned", "fisher").
const char* searchStrategyShortKey(SearchStrategy strategy) noexcept;

// Returns true if the given search strategy can run on GPU/BLAS backends.
bool searchStrategySupportsAcceleratedBackend(SearchStrategy strategy) noexcept;

// Parses a case-insensitive CLI key into a SearchStrategy value without allocating.
bool parseSearchStrategyKey(std::string_view key, SearchStrategy& out) noexcept;

} // namespace fic
