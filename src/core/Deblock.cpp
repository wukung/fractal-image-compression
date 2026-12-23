#include "core/Deblock.h"

#include "core/Parallel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fic::detail {
namespace {

// Tuned on 7 photographs of 512 x 512 pixels. Steps and gradients at or above the
// limits are taken for image content.
constexpr float kMaxStep = 40.0f;
constexpr float kMaxGradient = 8.0f;
constexpr float kMaxCorrection = 6.0f;
// Seams are only filtered next to a block of at least this size: smaller blocks follow
// the image closely, and smoothing between them costs more detail than it repairs.
constexpr int kMinFilteredSize = 8;
// Between two blocks of at least this size, flat areas get a wider filter.
constexpr int kStrongSize = 8;

// Filters one pixel line across a seam. `q` points at the first pixel after the seam
// and `stride` leads away from it. Writes 1 pixel on each side, or 2 if `strong`.
inline void filterLine(float* q, std::ptrdiff_t stride, bool strong) noexcept {
    const float p1 = q[-2 * stride];
    const float p0 = q[-stride];
    const float q0 = q[0];
    const float q1 = q[stride];
    const float step = q0 - p0;
    if (std::fabs(step) >= kMaxStep || std::fabs(p1 - p0) >= kMaxGradient || std::fabs(q1 - q0) >= kMaxGradient) {
        return;
    }
    if (strong) {
        const float p2 = q[-3 * stride];
        const float q2 = q[2 * stride];
        if (std::fabs(p2 - p0) < kMaxGradient && std::fabs(q2 - q0) < kMaxGradient) {
            q[-stride] = 0.125f * (p2 + 2.0f * (p1 + p0 + q0) + q1);
            q[-2 * stride] = 0.25f * (p2 + p1 + p0 + q0);
            q[0] = 0.125f * (q2 + 2.0f * (q1 + q0 + p0) + p1);
            q[stride] = 0.25f * (q2 + q1 + q0 + p0);
            return;
        }
    }
    const float correction = std::clamp(0.125f * (4.0f * step + p1 - q1), -kMaxCorrection, kMaxCorrection);
    q[-stride] = std::clamp(p0 + correction, 0.0f, 255.0f);
    q[0] = std::clamp(q0 - correction, 0.0f, 255.0f);
}

} // namespace

void deblockPlane(
    GrayImage& plane,
    int blockCount,
    const std::function<RangeBlock(int index)>& blockAt,
    int minSize,
    int threads) {
    if (minSize < 4 || blockCount <= 0) {
        return;
    }

    // Block size at every minSize x minSize cell, to look up the block across a seam.
    const int gridWidth = plane.width / minSize;
    std::vector<std::uint16_t> sizeAt(static_cast<std::size_t>(gridWidth) * (plane.height / minSize));
    for (int i = 0; i < blockCount; ++i) {
        const RangeBlock b = blockAt(i);
        for (int y = b.y / minSize; y < (b.y + b.size) / minSize; ++y) {
            std::fill_n(
                sizeAt.begin() + static_cast<std::ptrdiff_t>(y) * gridWidth + b.x / minSize, b.size / minSize,
                static_cast<std::uint16_t>(b.size));
        }
    }

    // Each seam is the left or top side of exactly one block. A seam changes at most 2
    // and reads at most 3 pixels per side, only reading 3 between blocks of 8 or more,
    // so seams of the same direction never touch each other's pixels.
    const std::size_t pixelsPerBlock =
        static_cast<std::size_t>(plane.width) * plane.height / static_cast<std::size_t>(blockCount);
    const std::ptrdiff_t width = plane.width;
    for (const bool vertical : {true, false}) {
        parallelRows(blockCount, pixelsPerBlock, threads, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                const RangeBlock b = blockAt(i);
                if ((vertical ? b.x : b.y) == 0) {
                    continue;
                }
                for (int along = 0; along < b.size; along += minSize) {
                    const int x = vertical ? b.x : b.x + along;
                    const int y = vertical ? b.y + along : b.y;
                    const int neighbor = vertical
                        ? sizeAt[static_cast<std::size_t>(y / minSize) * gridWidth + x / minSize - 1]
                        : sizeAt[static_cast<std::size_t>(y / minSize - 1) * gridWidth + x / minSize];
                    if (std::max(b.size, neighbor) < kMinFilteredSize) {
                        continue;
                    }
                    const bool strong = std::min(b.size, neighbor) >= kStrongSize;
                    float* first = plane.pixels.data() + y * width + x;
                    for (int k = 0; k < minSize; ++k) {
                        filterLine(first + k * (vertical ? width : 1), vertical ? 1 : width, strong);
                    }
                }
            }
        });
    }
}

} // namespace fic::detail
