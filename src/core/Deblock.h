#pragma once

#include "core/Quadtree.h"
#include "core/Types.h"

#include <functional>

namespace fic::detail {

// Smooths the seams between range blocks of a decoded plane, after N. K. Giang and
// D. Saupe, "Adaptive post-processing for fractal image compression" (ICIP 2000):
// filtering follows the partition, and steps too large to be coding artifacts are
// kept as edges. The per-pixel filter is modeled on the H.264 deblocking filter.
//
// `blockAt(i)` returns block i of `blockCount`; together they must tile the plane.
// `minSize` is the smallest block size, which must divide all others. Seams between two
// blocks under 8 pixels are left alone, and so are planes with blocks under 4 pixels,
// whose seams are too close together. The result does not depend on
// `threads` (<= 0 means one per hardware thread).
void deblockPlane(
    GrayImage& plane,
    int blockCount,
    const std::function<RangeBlock(int index)>& blockAt,
    int minSize,
    int threads);

} // namespace fic::detail
