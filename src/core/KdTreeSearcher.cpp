#include "core/KdTreeSearcher.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace fic {
namespace {

using detail::kPanelLanes;
using detail::RangeMatch;

constexpr int kFeatureSide = 4;
constexpr int kMaxDims = kFeatureSide * kFeatureSide;
constexpr int kSymmetries = 8;

using Feature = std::array<float, kMaxDims>;

// Projects a centered block onto the average of each cell of a side x side grid and
// divides by the block norm. The projection is orthonormal, so distances between
// features never exceed distances between the full unit vectors.
class FeatureMap {
public:
    explicit FeatureMap(int blockSize = 1)
        : m_blockSize(blockSize), m_side(std::min(blockSize, kFeatureSide)) {
        std::array<int, kFeatureSide> counts{};
        for (int i = 0; i < blockSize; ++i) {
            ++counts[i * m_side / blockSize];
        }
        for (int y = 0; y < m_side; ++y) {
            for (int x = 0; x < m_side; ++x) {
                m_weights[y * m_side + x] = 1.0f / std::sqrt(static_cast<float>(counts[y] * counts[x]));
            }
        }
    }

    // `at(i)` returns pixel i of the block. Unused dimensions stay 0.
    template <typename PixelAt>
    Feature map(const PixelAt& at, float norm) const {
        std::array<double, kMaxDims> sums{}; // Large blocks add thousands of pixels per cell
        for (int y = 0; y < m_blockSize; ++y) {
            const int row = y * m_side / m_blockSize * m_side;
            for (int x = 0; x < m_blockSize; ++x) {
                sums[row + x * m_side / m_blockSize] += at(y * m_blockSize + x);
            }
        }
        Feature f{};
        for (int d = 0; d < m_side * m_side; ++d) {
            f[d] = static_cast<float>(sums[d]) * (m_weights[d] / norm);
        }
        return f;
    }

private:
    int m_blockSize;
    int m_side;
    Feature m_weights{};
};

struct Node {
    Feature low;
    Feature high;
    float maxNorm = 0.0f; // Highest domain norm below this node
    int panel = -1;       // Leaf: its panel. Inner node: -1
    int left = -1;
    int right = -1;
};

// A node still to be visited for one oriented, signed query.
struct Candidate {
    float bound; // No domain below the node scores less than this
    int node;
    int query;
};

struct LaterCandidate {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept { return a.bound > b.bound; }
};

class KdTreeSearcher final : public IDomainSearcher {
public:
    explicit KdTreeSearcher(int maxLeaves) : m_maxLeaves(std::max(1, maxLeaves)) {}

    bool prepare(const DomainSource& s, std::string* errorOut) override {
        // The tree is built next to the pool and its features, which take up to
        // 3 times as much memory for tiny blocks. Reordering then needs a second pool.
        m_pool = detail::buildCompactDomainPool(
            s.plane, s.blockSize, s.domainStep, s.cancelFlag, false, s.memoryBudget / 4, errorOut);
        if (!m_pool.valid) {
            return false;
        }
        m_features = FeatureMap(s.blockSize);
        m_nodes.clear();
        const int count = m_pool.domainCount;
        if (count == 0) {
            return true;
        }

        std::vector<Feature> features(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float* first = m_pool.pixels.data()
                + static_cast<std::size_t>(i / kPanelLanes) * kPanelLanes * m_pool.blockLen + i % kPanelLanes;
            features[i] = m_features.map(
                [&](int k) { return first[static_cast<std::size_t>(k) * kPanelLanes]; },
                std::sqrt(m_pool.normSq[i]));
        }

        std::vector<int> order(static_cast<std::size_t>(count));
        std::iota(order.begin(), order.end(), 0);
        m_nodes.reserve(static_cast<std::size_t>(m_pool.panelCount) * 2);
        if (build(features, order, 0, m_pool.panelCount, s.cancelFlag) < 0) {
            return false;
        }
        std::vector<Feature>().swap(features);
        m_pool = detail::reorderCompactPool(m_pool, order);
        return true;
    }

    bool search(const RangeBatch& b, std::vector<float>& scratch, RangeMatch* out) const override {
        const std::size_t blockLen = static_cast<std::size_t>(m_pool.blockLen);
        scratch.resize(kSymmetries * blockLen);
        std::vector<Candidate> queue;
        std::array<Feature, kSymmetries * 2> queries;

        for (int i = 0; i < b.count; ++i) {
            if (b.cancelFlag && b.cancelFlag->load(std::memory_order_relaxed)) {
                return false;
            }
            RangeMatch best;
            const float norm = std::sqrt(b.normSq[i]);
            queue.clear();
            for (int sym = 0; sym < kSymmetries && !m_nodes.empty(); ++sym) {
                float* row = scratch.data() + static_cast<std::size_t>(sym) * blockLen;
                detail::orientRange(b.centered + static_cast<std::size_t>(i) * blockLen, sym, m_pool.blockSize, row);
                // A negative scale matches the negated range.
                queries[sym * 2] = m_features.map([row](int k) { return row[k]; }, norm);
                for (int d = 0; d < kMaxDims; ++d) {
                    queries[sym * 2 + 1][d] = -queries[sym * 2][d];
                }
                push(queue, queries, sym * 2, 0, norm, b.maxScale, best.score);
                push(queue, queries, sym * 2 + 1, 0, norm, b.maxScale, best.score);
            }

            int leaves = 0;
            while (!queue.empty() && leaves < m_maxLeaves) {
                std::pop_heap(queue.begin(), queue.end(), LaterCandidate{});
                const Candidate c = queue.back();
                queue.pop_back();
                if (!(c.bound < best.score)) {
                    break; // Everything left is at least as bad
                }
                const Node& node = m_nodes[c.node];
                if (node.panel >= 0) {
                    const int sym = c.query / 2;
                    detail::searchPanelRow(
                        m_pool, node.panel, scratch.data() + static_cast<std::size_t>(sym) * blockLen,
                        static_cast<std::uint8_t>(sym), b.maxScale, best);
                    ++leaves;
                } else {
                    push(queue, queries, c.query, node.left, norm, b.maxScale, best.score);
                    push(queue, queries, c.query, node.right, norm, b.maxScale, best.score);
                }
            }
            out[i] = best;
        }
        return true;
    }

private:
    // Builds the subtree of panels [begin, end), partitioning `order` so that every
    // leaf becomes one panel. Returns its node index, or -1 if cancelled.
    int build(
        const std::vector<Feature>& features, std::vector<int>& order, int begin, int end,
        const std::atomic<bool>* cancelFlag) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return -1;
        }
        const auto first = order.begin() + static_cast<std::ptrdiff_t>(begin) * kPanelLanes;
        const auto last = order.begin()
            + std::min(static_cast<std::ptrdiff_t>(end) * kPanelLanes, static_cast<std::ptrdiff_t>(order.size()));

        Node node;
        node.low = features[*first];
        node.high = node.low;
        for (auto it = first; it != last; ++it) {
            const Feature& f = features[*it];
            for (int d = 0; d < kMaxDims; ++d) {
                node.low[d] = std::min(node.low[d], f[d]);
                node.high[d] = std::max(node.high[d], f[d]);
            }
            node.maxNorm = std::max(node.maxNorm, std::sqrt(m_pool.normSq[*it]));
        }
        const int index = static_cast<int>(m_nodes.size());
        if (end - begin == 1) {
            node.panel = begin;
            m_nodes.push_back(node);
            return index;
        }

        int splitDim = 0;
        for (int d = 1; d < kMaxDims; ++d) {
            if (node.high[d] - node.low[d] > node.high[splitDim] - node.low[splitDim]) {
                splitDim = d;
            }
        }
        const int middle = begin + (end - begin) / 2;
        std::nth_element(
            first, order.begin() + static_cast<std::ptrdiff_t>(middle) * kPanelLanes, last,
            [&](int a, int b) {
                const float fa = features[a][splitDim];
                const float fb = features[b][splitDim];
                return fa != fb ? fa < fb : a < b;
            });
        m_nodes.push_back(node);
        const int left = build(features, order, begin, middle, cancelFlag);
        const int right = left < 0 ? -1 : build(features, order, middle, end, cancelFlag);
        if (right < 0) {
            return -1;
        }
        m_nodes[index].left = left;
        m_nodes[index].right = right;
        return index;
    }

    // Queues a node unless its lower bound shows that it cannot beat `bestScore`.
    void push(
        std::vector<Candidate>& queue, const std::array<Feature, kSymmetries * 2>& queries, int query,
        int nodeIndex, float rangeNorm, float maxScale, float bestScore) const {
        const Node& node = m_nodes[nodeIndex];
        const Feature& q = queries[query];
        float distSq = 0.0f;
        for (int d = 0; d < kMaxDims; ++d) {
            const float gap = std::max(std::max(node.low[d] - q[d], q[d] - node.high[d]), 0.0f);
            distSq += gap * gap;
        }
        // Unit vectors at squared distance x have correlation 1 - x / 2. The slack
        // covers rounding in the features.
        const float maxCorrelation = std::min(1.0f, 1.0f - 0.5f * distSq + 1e-5f);
        if (maxCorrelation <= 0.0f) {
            return; // Such domains are covered by the query with the other sign
        }
        // Score (error minus rangeNorm^2) for the best contrast these domains allow.
        const float contrast = std::min(maxCorrelation * rangeNorm, maxScale * node.maxNorm);
        const float bound = contrast * (contrast - 2.0f * maxCorrelation * rangeNorm);
        if (bound < bestScore) {
            queue.push_back({bound, nodeIndex, query});
            std::push_heap(queue.begin(), queue.end(), LaterCandidate{});
        }
    }

    int m_maxLeaves;
    FeatureMap m_features;
    std::vector<Node> m_nodes; // m_nodes[0] is the root
};

} // namespace

std::unique_ptr<IDomainSearcher> createKdTreeSearcher(int maxLeaves) {
    return std::make_unique<KdTreeSearcher>(maxLeaves);
}

} // namespace fic
