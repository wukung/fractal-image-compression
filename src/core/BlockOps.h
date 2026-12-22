#pragma once

#include "core/Types.h"

namespace fic::detail {

// Blocks whose centered squared norm is at or below this are treated as flat.
inline constexpr float kVarianceEpsilon = 1e-6f;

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

} // namespace fic::detail
