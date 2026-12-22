#pragma once

#include "core/Types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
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

// Stores each non-flat domain once; the 8 symmetries are applied to range blocks.
// Domains are grouped into panels of kPanelLanes, with pixels interleaved so that
// pixels[panel * blockLen * 16 + k * 16 + lane] is pixel k of one domain. Unused
// lanes in the last panel are zero and can never win the search.
struct CompactDomainPool {
    bool valid = false; // False if unsupported or cancelled; true even if all domains are flat
    int blockSize = 0;
    int blockLen = 0;
    int domainCount = 0;
    int panelCount = 0;
    AlignedFloats pixels;
    AlignedFloats normSq;
    AlignedFloats invNormSq;
    std::vector<float> means;
    std::vector<std::uint16_t> domainX;
    std::vector<std::uint16_t> domainY;
};

CompactDomainPool buildCompactDomainPool(
    const GrayImage& img, int r, int step, const std::atomic<bool>* cancelFlag = nullptr);

enum class SimdLevel : std::uint8_t { Portable, Avx2Fma };

// Best SIMD level supported by both this build and the running CPU.
SimdLevel detectSimdLevel() noexcept;

struct RangeMatch {
    float score = 0.0f; // Squared error minus range normSq; 0 means "constant block"
    int domainIndex = -1;
    std::uint8_t symmetry = 0;
    float scale = 0.0f;
};

// Exhaustively searches the pool for `count` centered range blocks (contiguous,
// blockLen floats each). `scratch` is reusable storage. Returns false if cancelled.
bool searchCompactPool(
    const CompactDomainPool& pool,
    const float* centeredRanges,
    int count,
    float maxScale,
    SimdLevel level,
    const std::atomic<bool>* cancelFlag,
    std::vector<float>& scratch,
    RangeMatch* out);

} // namespace fic::detail
