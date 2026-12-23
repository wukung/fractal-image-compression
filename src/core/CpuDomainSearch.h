#pragma once

#include "core/Types.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <vector>

// Internal CPU domain search. Exposed as a header so tests can compare kernels.
namespace fic::detail {

template <typename T, std::size_t Alignment>
struct AlignedAllocator {
    using value_type = T;
    template <typename U>
    struct rebind { using other = AlignedAllocator<U, Alignment>; };

    AlignedAllocator() = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Alignment}));
    }
    void deallocate(T* p, std::size_t) noexcept {
        ::operator delete(p, std::align_val_t{Alignment});
    }
    template <typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
};

using AlignedFloats = std::vector<float, AlignedAllocator<float, 64>>;

inline constexpr int kPanelLanes = 16;

// Ranking the brightness of a block's 4 quadrants gives 24 orderings. Rotating or
// flipping each block to a canonical orientation folds them into 3 classes.
inline constexpr int kBlockClasses = 3;

// Stores each non-flat domain once; the 8 symmetries are applied to range blocks.
// Domains are grouped into panels of kPanelLanes, with pixels interleaved so that
// pixels[panel * blockLen * 16 + k * 16 + lane] is pixel k of one domain. Unused
// lanes are zero and can never win the search.
//
// A classified pool stores each domain in canonical orientation and groups domains
// by class, starting every class on a new panel.
struct CompactDomainPool {
    bool valid = false; // False if unsupported or cancelled; true even if all domains are flat
    int blockSize = 0;
    int blockLen = 0;
    int domainCount = 0; // Stored domains, excluding unused lanes
    int panelCount = 0;
    AlignedFloats pixels;
    AlignedFloats normSq;
    AlignedFloats invNormSq;
    // Indexed by RangeMatch::domainIndex, including unused lanes.
    std::vector<float> means;
    std::vector<std::uint16_t> domainX;
    std::vector<std::uint16_t> domainY;

    // Only set for classified pools.
    bool classified = false;
    std::vector<std::uint8_t> canonicalSymmetry; // Symmetry that was applied to each stored domain
    std::array<int, kBlockClasses> classDomainCount{};
    std::array<int, kBlockClasses + 1> classPanelBegin{};
};

// Uses at most maxBytes for the pool. Returns an invalid pool if unsupported, over
// budget (both set errorOut, if provided), or cancelled.
CompactDomainPool buildCompactDomainPool(
    const GrayImage& img, int r, int step, const std::atomic<bool>* cancelFlag = nullptr,
    bool classified = false,
    std::size_t maxBytes = std::numeric_limits<std::size_t>::max(),
    std::string* errorOut = nullptr);

// Copies the pool with domain order[i] moved to position i. `order` must be a
// permutation of the stored domains of an unclassified pool.
CompactDomainPool reorderCompactPool(const CompactDomainPool& pool, const std::vector<int>& order);

enum class SimdLevel : std::uint8_t { Portable, Avx2Fma };

// Best SIMD level supported by both this build and the running CPU.
SimdLevel detectSimdLevel() noexcept;

struct RangeMatch {
    float score = 0.0f; // Squared error minus range normSq; 0 means "constant block"
    int domainIndex = -1;
    std::uint8_t symmetry = 0;
    float scale = 0.0f;
};

// Gathers a range block so that comparing it with an unrotated domain is the same as
// comparing the block with the domain in symmetry `sym`. Decoding places domain pixel
// (x, y) at applySymmetry(x, y), so one stored domain can serve all symmetries.
void orientRange(const float* src, int sym, int r, float* dst) noexcept;

// Compares one oriented range block with the 16 domains of one panel, updating `best`.
void searchPanelRow(
    const CompactDomainPool& pool, int panel, const float* row, std::uint8_t symmetry, float maxScale,
    RangeMatch& best) noexcept;

// Exhaustively searches the pool for `count` centered range blocks (contiguous,
// blockLen floats each). Works for plain and classified pools. `scratch` is
// reusable storage. Returns false if cancelled.
bool searchCompactPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    int count,
    float maxScale,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out);

// Same result quality as searchCompactPool for a pool sorted by descending normSq,
// but stops each range block at the first domain whose contrast, even at maxScale,
// is too low to beat the best match. Ties may pick another domain. `normSq` holds the range norms.
bool searchNormSortedPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    const float* normSq,
    int count,
    float maxScale,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out);

// Approximate search of a classified pool: compares each range block only with
// domains whose quadrant ordering is the same (positive scale) or reversed
// (negative scale), also trying `orderings - 1` near-tie orderings (1..4 total).
// Falls back to an exhaustive search for ranges with too few candidates.
bool searchClassifiedPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    int count,
    float maxScale,
    int orderings,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out);

} // namespace fic::detail
