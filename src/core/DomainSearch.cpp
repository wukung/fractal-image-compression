#include "core/DomainSearch.h"

#include "core/KdTreeSearcher.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <numeric>

namespace fic {
namespace {

using detail::RangeMatch;

bool equalsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](char x, char y) {
        return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
    });
}

// Compares every range block with every domain in all 8 symmetries.
class ExhaustiveSearcher final : public IDomainSearcher {
public:
    bool prepare(const DomainSource& s, std::string* errorOut) override {
        m_pool = detail::buildCompactDomainPool(
            s.plane, s.blockSize, s.domainStep, s.cancelFlag, false, s.memoryBudget, errorOut);
        return m_pool.valid;
    }

    bool search(const RangeBatch& b, std::vector<float>& scratch, RangeMatch* out) const override {
        return detail::searchCompactPool(
            m_pool, b.centered, b.count, b.maxScale, detail::detectSimdLevel(), b.cancelFlag, scratch, out);
    }
};

// Exact search that visits domains from high to low contrast and stops once even a
// perfectly correlated domain would be too flat to beat the best match.
class NormPrunedSearcher final : public IDomainSearcher {
public:
    bool prepare(const DomainSource& s, std::string* errorOut) override {
        // Sorting needs a second copy of the pool for a moment.
        m_pool = detail::buildCompactDomainPool(
            s.plane, s.blockSize, s.domainStep, s.cancelFlag, false, s.memoryBudget / 2, errorOut);
        if (!m_pool.valid) {
            return false;
        }
        std::vector<int> order(static_cast<std::size_t>(m_pool.domainCount));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [this](int a, int b) {
            return m_pool.normSq[a] > m_pool.normSq[b];
        });
        m_pool = detail::reorderCompactPool(m_pool, order);
        return true;
    }

    bool search(const RangeBatch& b, std::vector<float>& scratch, RangeMatch* out) const override {
        return detail::searchNormSortedPool(
            m_pool, b.centered, b.normSq, b.count, b.maxScale, detail::detectSimdLevel(), b.cancelFlag,
            scratch, out);
    }
};

// Compares only blocks whose quadrants have the same brightness order (positive
// scale) or the reversed order (negative scale). Each extra ordering also accepts
// one near-tie between quadrants.
class QuadrantSearcher final : public IDomainSearcher {
public:
    explicit QuadrantSearcher(int orderings) : m_orderings(orderings) {}

    bool prepare(const DomainSource& s, std::string* errorOut) override {
        m_pool = detail::buildCompactDomainPool(
            s.plane, s.blockSize, s.domainStep, s.cancelFlag, true, s.memoryBudget, errorOut);
        return m_pool.valid;
    }

    bool search(const RangeBatch& b, std::vector<float>& scratch, RangeMatch* out) const override {
        return detail::searchClassifiedPool(
            m_pool, b.centered, b.count, b.maxScale, m_orderings, detail::detectSimdLevel(), b.cancelFlag,
            scratch, out);
    }

    int rowsPerRange() const noexcept override { return 2 * m_orderings; }

private:
    int m_orderings;
};

using SearcherPtr = std::unique_ptr<IDomainSearcher>;

struct StrategyInfo {
    SearchStrategy strategy;
    const char* key;
    const char* name;
    std::array<std::string_view, 3> aliases;
    bool accelerated; // Also implemented by the GPU/BLAS backends
    SearcherPtr (*create)();
};

const StrategyInfo kStrategies[] = {
    {SearchStrategy::Exhaustive, "exhaustive", "Exhaustive", {"full", "brute"}, true,
        []() -> SearcherPtr { return std::make_unique<ExhaustiveSearcher>(); }},
    {SearchStrategy::NormPruned, "norm-pruned", "Norm-Pruned (Exact)", {"norm", "normpruned", "pruned"}, false,
        []() -> SearcherPtr { return std::make_unique<NormPrunedSearcher>(); }},
    {SearchStrategy::FisherClass, "fisher", "Fisher 24-Class", {"fisher24", "quadrant"}, false,
        []() -> SearcherPtr { return std::make_unique<QuadrantSearcher>(1); }},
    // Two orderings recover most of the quality lost to near-tie quadrants; more
    // cost time for little gain (see T4 in doc/Tech.html).
    {SearchStrategy::QuadrantClass, "fast", "Fast (Quadrant Class)", {"classified"}, false,
        []() -> SearcherPtr { return std::make_unique<QuadrantSearcher>(2); }},
    {SearchStrategy::KdTree, "kd-tree", "KD-Tree (Nearest Neighbor)", {"kdtree", "saupe", "nn"}, false,
        []() -> SearcherPtr { return createKdTreeSearcher(); }},
};

const StrategyInfo& strategyInfo(SearchStrategy strategy) noexcept {
    for (const StrategyInfo& info : kStrategies) {
        if (info.strategy == strategy) {
            return info;
        }
    }
    return kStrategies[0];
}

} // namespace

std::unique_ptr<IDomainSearcher> createDomainSearcher(SearchStrategy strategy) {
    return strategyInfo(strategy).create();
}

const std::vector<SearchStrategy>& availableSearchStrategies() {
    static const std::vector<SearchStrategy> kAvailable = [] {
        std::vector<SearchStrategy> all;
        for (const StrategyInfo& info : kStrategies) {
            all.push_back(info.strategy);
        }
        return all;
    }();
    return kAvailable;
}

const char* searchStrategyName(SearchStrategy strategy) noexcept {
    return strategyInfo(strategy).name;
}

const char* searchStrategyShortKey(SearchStrategy strategy) noexcept {
    return strategyInfo(strategy).key;
}

std::string searchStrategyKeyList(std::string_view separator) {
    std::string list;
    for (const StrategyInfo& info : kStrategies) {
        if (!list.empty()) {
            list += separator;
        }
        list += info.key;
    }
    return list;
}

bool searchStrategySupportsAcceleratedBackend(SearchStrategy strategy) noexcept {
    return strategyInfo(strategy).accelerated;
}

bool parseSearchStrategyKey(std::string_view key, SearchStrategy& out) noexcept {
    if (key.empty()) {
        return false; // Unused alias slots are empty
    }
    for (const StrategyInfo& info : kStrategies) {
        bool match = equalsIgnoreCaseAscii(key, info.key);
        for (std::string_view alias : info.aliases) {
            match = match || equalsIgnoreCaseAscii(key, alias);
        }
        if (match) {
            out = info.strategy;
            return true;
        }
    }
    return false;
}

} // namespace fic
