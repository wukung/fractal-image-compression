#pragma once

#include "core/Types.h"

#include <cmath>
#include <cstddef>

namespace fic {

// Blocks whose centered squared norm is at or below this are treated as flat.
inline constexpr float kVarianceEpsilon = 1e-6f;

} // namespace fic

namespace fic::detail {

// Maps source pixel (x, y) in an n x n block under D4 symmetry index [0..7].
inline void applySymmetry(int sym, int x, int y, int n, int& ox, int& oy) noexcept {
    const int last = n - 1;
    switch (sym & 7) {
    case 0: ox = x;        oy = y;        break; // Identity
    case 1: ox = last - y; oy = x;        break; // Rotate 90 CW
    case 2: ox = last - x; oy = last - y; break; // Rotate 180
    case 3: ox = y;        oy = last - x; break; // Rotate 270 CW
    case 4: ox = last - x; oy = y;        break; // Flip horizontal
    case 5: ox = x;        oy = last - y; break; // Flip vertical
    case 6: ox = y;        oy = x;        break; // Transpose
    case 7: ox = last - y; oy = last - x; break; // Anti-transpose
    }
}

// Downsamples a (2r) x (2r) domain window into an r x r block via 2x2 averaging.
inline void downsampleDomain(const GrayImage& img, int dx, int dy, int r, float* dst) noexcept {
    for (int y = 0; y < r; ++y) {
        const int sy = dy + y * 2;
        for (int x = 0; x < r; ++x) {
            const int sx = dx + x * 2;
            const float avg = 0.25f * (
                img.at(sx, sy) +
                img.at(sx + 1, sy) +
                img.at(sx, sy + 1) +
                img.at(sx + 1, sy + 1));
            dst[y * r + x] = avg;
        }
    }
}

struct BlockStats {
    float mean = 0.0f;
    float normSq = 0.0f; // Squared L2 norm after subtracting the mean
};

// Subtracts the mean from a block in place. Accumulates in double so that large
// flat blocks do not pick up rounding noise and get mistaken for texture.
inline BlockStats centerBlock(float* block, int blockLen) noexcept {
    double sum = 0.0;
    for (int i = 0; i < blockLen; ++i) {
        sum += static_cast<double>(block[i]);
    }
    const double mean = sum / static_cast<double>(blockLen);
    double normSq = 0.0;
    for (int i = 0; i < blockLen; ++i) {
        const double v = static_cast<double>(block[i]) - mean;
        block[i] = static_cast<float>(v);
        normSq += v * v;
    }
    return {static_cast<float>(mean), static_cast<float>(normSq)};
}

// Copies the r x r range block at (rx, ry) into dst and centers it.
inline BlockStats extractCenteredRangeBlock(const GrayImage& img, int rx, int ry, int r, float* dst) noexcept {
    for (int y = 0; y < r; ++y) {
        for (int x = 0; x < r; ++x) {
            dst[y * r + x] = img.at(rx + x, ry + y);
        }
    }
    return centerBlock(dst, r * r);
}

// Builds the zero-contrast transform for a range block that no domain improves on.
// NaN/Inf pixels give a non-finite mean, which would invalidate the whole encoding.
[[nodiscard]] inline BlockTransform makeConstantTransform(float mean) noexcept {
    BlockTransform t;
    t.offset = std::isfinite(mean) ? mean : 0.0f;
    return t;
}

} // namespace fic::detail
