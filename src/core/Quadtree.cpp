#include "core/Quadtree.h"

#include "core/BlockOps.h"
#include "core/DomainPool.h"
#include "core/DomainSearch.h"
#include "core/Quantizer.h"
#include "core/backends/CpuBackend.h"

#include <array>
#include <cmath>
#include <memory>

namespace fic {

bool CompressedImage::hasValidPartition() const noexcept {
    for (int c = 0; c < channelCount(); ++c) {
        const detail::PlaneGeometry g = detail::planeGeometry(*this, c);
        const auto& transforms = channels[c];
        const bool valid = detail::walkBlockLevels(
            g, blockLevels[c], [&](std::size_t index, int, int, int level) {
                const int domainSize = (rangeSize << level) * 2;
                return static_cast<int>(transforms[index].domainX) <= g.width - domainSize
                    && static_cast<int>(transforms[index].domainY) <= g.height - domainSize;
            });
        if (!valid) {
            return false;
        }
    }
    return true;
}

} // namespace fic

namespace fic::detail {

int quadtreeMaxLevel(int rangeSize, int maxRangeSize) noexcept {
    if (rangeSize <= 0 || maxRangeSize > kMaxRangeSize) {
        return -1;
    }
    int level = 0;
    while ((rangeSize << level) < maxRangeSize) {
        ++level;
    }
    return (rangeSize << level) == maxRangeSize ? level : -1;
}

int quadtreeDomainStep(int domainStep, int level) noexcept {
    // Steps beyond the largest image all mean "one domain per axis".
    return static_cast<int>(std::min<std::int64_t>(std::int64_t{domainStep} << level, 2 * kMaxImageDimension));
}

PlaneGeometry planeGeometry(const CompressedImage& image, int channel) noexcept {
    return {
        image.planeWidth(channel), image.planeHeight(channel), image.rangeSize,
        std::max(0, quadtreeMaxLevel(image.rangeSize, image.maxRangeSize))};
}

bool encodePlaneQuadtree(
    const GrayImage& input,
    const CompressionParams& params,
    const PlaneGeometry& geometry,
    std::vector<BlockTransform>& transforms,
    std::vector<std::uint8_t>& levels,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    // Accepted transforms of one level, and where to find them by cell.
    struct LevelResult {
        int gridWidth = 0;
        std::vector<int> blockAt; // Index into `accepted`, or -1 if the cell splits
        std::vector<BlockTransform> accepted;
    };
    const int levelCount = geometry.maxLevel + 1;
    const int totalUnits = (geometry.width / geometry.rangeSize) * (geometry.height / geometry.rangeSize);
    const float maxScale = std::clamp(params.maxScale, 0.0f, kScaleQuantRange);
    std::vector<LevelResult> results(static_cast<std::size_t>(levelCount));

    std::vector<RangeOrigin> pending;
    const int topSize = geometry.rangeSize << geometry.maxLevel;
    for (int y = 0; y < geometry.height; y += topSize) {
        for (int x = 0; x < geometry.width; x += topSize) {
            pending.push_back({x, y});
        }
    }

    for (int level = geometry.maxLevel; level >= 0; --level) {
        const int size = geometry.rangeSize << level;
        LevelResult& result = results[level];
        result.gridWidth = (geometry.width + size - 1) / size;
        result.blockAt.assign(
            static_cast<std::size_t>(result.gridWidth) * ((geometry.height + size - 1) / size), -1);

        std::vector<RangeOrigin> next;
        const auto splitCell = [&](const RangeOrigin& cell) {
            for (int i = 0; i < 4; ++i) {
                const RangeOrigin child{cell.x + (i & 1) * size / 2, cell.y + (i >> 1) * size / 2};
                if (child.x < geometry.width && child.y < geometry.height) {
                    next.push_back(child);
                }
            }
        };

        std::vector<RangeOrigin> candidates;
        for (const RangeOrigin& cell : pending) {
            if (mustSplit(geometry, cell.x, cell.y, level)) {
                splitCell(cell);
            } else {
                candidates.push_back(cell);
            }
        }

        if (!candidates.empty()) {
            const std::unique_ptr<IDomainSearcher> searcher = createDomainSearcher(params.searchStrategy);
            const int step = quadtreeDomainStep(std::max(1, params.domainStep), level);
            if (!searcher->prepare({input, size, step, domainMemoryBudgetBytes(), cancelFlag}, errorOut)) {
                return false;
            }
            std::vector<BlockTransform> found(candidates.size());
            std::vector<float> squaredErrors(candidates.size());
            // Levels take similar time, so each gets an equal share of the progress.
            const auto levelProgress = [&](int done, int total) {
                if (onProgress) {
                    const double finished = geometry.maxLevel - level + static_cast<double>(done) / total;
                    onProgress(static_cast<int>(totalUnits * (finished / levelCount)), totalUnits);
                }
            };
            const RangeJob job{
                input, *searcher, size, static_cast<int>(candidates.size()), 0,
                [&candidates](int index) { return candidates[static_cast<std::size_t>(index)]; },
                maxScale, params.threads};
            if (!encodeRangesCpu(job, found.data(), squaredErrors.data(), levelProgress, cancelFlag)) {
                return false;
            }

            const double maxSquaredError =
                static_cast<double>(params.quadtreeTolerance) * params.quadtreeTolerance * size * size;
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                if (level > 0 && !(squaredErrors[i] <= maxSquaredError)) {
                    splitCell(candidates[i]);
                    continue;
                }
                result.blockAt[static_cast<std::size_t>(candidates[i].y / size) * result.gridWidth
                    + candidates[i].x / size] = static_cast<int>(result.accepted.size());
                result.accepted.push_back(found[i]);
            }
        }
        pending = std::move(next);
    }

    transforms.clear();
    levels.clear();
    const auto blockAt = [&](int x, int y, int level) {
        const LevelResult& result = results[level];
        const int size = geometry.rangeSize << level;
        return result.blockAt[static_cast<std::size_t>(y / size) * result.gridWidth + x / size];
    };
    std::vector<float> domain;
    std::vector<float> range;
    walkQuadtree(
        geometry,
        [&](int x, int y, int level, bool&) { return blockAt(x, y, level) < 0; },
        [&](int x, int y, int level) {
            BlockTransform t = results[level].accepted[static_cast<std::size_t>(blockAt(x, y, level))];
            const int size = geometry.rangeSize << level;
            // Rounding the scale shifts the block's mean by the domain mean, so refit
            // the offset to the rounded scale before rounding it too.
            const float scale = dequantizeScale(quantizeScale(t.scale));
            if (t.scale != 0.0f) {
                domain.resize(static_cast<std::size_t>(size) * size);
                downsampleDomain(input, t.domainX, t.domainY, size, domain.data());
                const float domainMean = centerBlock(domain.data(), size * size).mean;
                t.offset += (t.scale - scale) * domainMean;
            }
            t.scale = scale;
            t.offset = dequantizeAdaptiveOffset(quantizeAdaptiveOffset(t.offset, scale), scale);
            if (scale == 0.0f) { // The format stores no domain for constant blocks
                t.domainX = 0;
                t.domainY = 0;
                t.symmetry = 0;
            }
            transforms.push_back(t);
            levels.push_back(static_cast<std::uint8_t>(level));
            return true;
        });
    if (onProgress) {
        onProgress(totalUnits, totalUnits);
    }
    return !isCancelled(cancelFlag);
}

} // namespace fic::detail
