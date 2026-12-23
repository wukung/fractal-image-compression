#pragma once

#include "core/Codec.h"
#include "core/Types.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

// Quadtree partitioning, after Y. Fisher, "Fractal Image Compression: Theory and
// Application" (1995): large range blocks where they fit well, small ones elsewhere.
//
// A block at level L has side rangeSize << L. The plane is covered by a grid of cells
// of the highest level in raster order; a cell is either one range block or splits
// into 4 cells of the next level, in the order top-left, top-right, bottom-left,
// bottom-right. Cells outside the plane are skipped.
namespace fic::detail {

struct PlaneGeometry {
    int width = 0;
    int height = 0;
    int rangeSize = 0;
    int maxLevel = 0;
};

// Returns L such that rangeSize << L == maxRangeSize, or -1 if there is none.
int quadtreeMaxLevel(int rangeSize, int maxRangeSize) noexcept;

// Spacing of domains for blocks of a level. It grows with the block size, which keeps
// the relative overlap of domains constant and saves index bits on large blocks.
int quadtreeDomainStep(int domainStep, int level) noexcept;

// True if a cell must split because it sticks out of the plane or its domain, which is
// twice as large, does not fit. Never true at level 0 for a valid geometry.
[[nodiscard]] inline bool mustSplit(const PlaneGeometry& g, int x, int y, int level) noexcept {
    const int size = g.rangeSize << level;
    return level > 0 && (size > g.width - x || size > g.height - y || size > g.width / 2 || size > g.height / 2);
}

// Visits one cell and everything below it. `split(x, y, level, ok)` decides whether a
// cell that may stay whole splits, and can clear `ok` to abort. `leaf(x, y, level)`
// receives the range blocks in order and returns false to abort. Returns false if aborted.
template <typename Split, typename Leaf>
bool walkQuadtreeCell(const PlaneGeometry& g, int x, int y, int level, const Split& split, const Leaf& leaf) {
    bool ok = true;
    const bool splits = mustSplit(g, x, y, level) || (level > 0 && split(x, y, level, ok));
    if (!ok) {
        return false;
    }
    if (!splits) {
        return leaf(x, y, level);
    }
    const int half = g.rangeSize << (level - 1);
    for (int i = 0; i < 4; ++i) {
        const int cx = x + (i & 1) * half;
        const int cy = y + (i >> 1) * half;
        if (cx < g.width && cy < g.height && !walkQuadtreeCell(g, cx, cy, level - 1, split, leaf)) {
            return false;
        }
    }
    return true;
}

template <typename Split, typename Leaf>
bool walkQuadtree(const PlaneGeometry& g, const Split& split, const Leaf& leaf) {
    const int size = g.rangeSize << g.maxLevel;
    for (int y = 0; y < g.height; y += size) {
        for (int x = 0; x < g.width; x += size) {
            if (!walkQuadtreeCell(g, x, y, g.maxLevel, split, leaf)) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] PlaneGeometry planeGeometry(const CompressedImage& image, int channel) noexcept;

// Rebuilds the positions of a channel's blocks from their levels, calling
// leaf(index, x, y, level) in order. Returns false if the levels do not describe a
// complete partition or if `leaf` does.
template <typename Leaf>
bool walkBlockLevels(const PlaneGeometry& g, const std::vector<std::uint8_t>& levels, const Leaf& leaf) {
    std::size_t next = 0;
    const bool complete = walkQuadtree(
        g,
        [&](int, int, int level, bool& ok) {
            ok = next < levels.size();
            return ok && levels[next] < level;
        },
        [&](int x, int y, int level) {
            return next < levels.size() && levels[next] == level && leaf(next++, x, y, level);
        });
    return complete && next == levels.size();
}

// Encodes a plane with a quadtree partition on the CPU: tries each block from the
// largest size down and splits it while its RMS error exceeds params.quadtreeTolerance.
// Transforms are rounded to what .fic v5 can store. Returns false if cancelled or on
// failure, in which case errorOut (if provided) is set.
bool encodePlaneQuadtree(
    const GrayImage& input,
    const CompressionParams& params,
    const PlaneGeometry& geometry,
    std::vector<BlockTransform>& transforms,
    std::vector<std::uint8_t>& levels,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut);

} // namespace fic::detail
