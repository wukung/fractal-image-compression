#pragma once

#include "core/CpuDomainSearch.h"
#include "core/Types.h"

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fic {

// Image plane and parameters that a searcher indexes.
struct DomainSource {
    const GrayImage& plane;
    int blockSize = 0;  // Range block side length; domains are twice as large
    int domainStep = 0; // Pixels between neighboring domains
    std::size_t memoryBudget = 0;
    const std::atomic<bool>* cancelFlag = nullptr;
};

// Centered, non-flat range blocks to search for in one call.
struct RangeBatch {
    const float* centered = nullptr; // count * blockSize^2 floats
    const float* normSq = nullptr;   // count floats
    int count = 0;
    float maxScale = 0.99f;          // Must not be negative
    const std::atomic<bool>* cancelFlag = nullptr;
};

// Pluggable CPU domain search.
//
// To add a strategy:
//   1. Add an enumerator to SearchStrategy in core/Types.h.
//   2. Subclass IDomainSearcher. Build the pool and any index in prepare(), and
//      keep search() const and thread-safe.
//   3. Add one row to the table in DomainSearch.cpp. The CLI, GUI, and tests pick
//      it up from there.
class IDomainSearcher {
public:
    virtual ~IDomainSearcher() = default;

    // Builds the domain pool and index. Called once, before any search(). Returns
    // false if cancelled or if the pool cannot be built, setting errorOut (if
    // provided) in the latter case.
    virtual bool prepare(const DomainSource& source, std::string* errorOut = nullptr) = 0;

    // Writes the best match of each range block to out[0 .. count - 1]. `scratch` is
    // reusable storage owned by the calling thread. Returns false if cancelled.
    virtual bool search(
        const RangeBatch& batch, std::vector<float>& scratch, detail::RangeMatch* out) const = 0;

    // Rows of blockSize^2 floats searched per range block; used to size batches so
    // that they fit in cache.
    [[nodiscard]] virtual int rowsPerRange() const noexcept { return 8; }

    // Domains that RangeMatch::domainIndex refers to.
    [[nodiscard]] const detail::CompactDomainPool& pool() const noexcept { return m_pool; }

protected:
    detail::CompactDomainPool m_pool;
};

std::unique_ptr<IDomainSearcher> createDomainSearcher(SearchStrategy strategy);

// Lists all search strategies.
const std::vector<SearchStrategy>& availableSearchStrategies();

// Human-readable name for logs and UI.
const char* searchStrategyName(SearchStrategy strategy) noexcept;

// Short CLI key, such as "exhaustive".
const char* searchStrategyShortKey(SearchStrategy strategy) noexcept;

// All short keys joined with `separator`, for usage and error messages.
std::string searchStrategyKeyList(std::string_view separator);

// Returns true if the given search strategy can run on GPU/BLAS backends.
bool searchStrategySupportsAcceleratedBackend(SearchStrategy strategy) noexcept;

// True if encoding with these settings can use a backend other than the CPU.
[[nodiscard]] inline bool supportsAcceleratedBackend(PartitionMode partition, SearchStrategy strategy) noexcept {
    return partition == PartitionMode::Uniform && searchStrategySupportsAcceleratedBackend(strategy);
}

// Parses a case-insensitive CLI key or alias.
bool parseSearchStrategyKey(std::string_view key, SearchStrategy& out) noexcept;

} // namespace fic
