#include "core/BlockOps.h"
#include "core/Codec.h"
#include "core/ColorConvert.h"
#include "core/ComputeBackend.h"
#include "core/DomainPool.h"
#include "core/DomainSearch.h"
#include "core/Quadtree.h"
#include "core/backends/BlasBackend.h"
#include "core/backends/CpuBackend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace fic {
namespace {

// Strategies and partitions without an accelerated implementation override the requested backend.
ComputeBackend selectBackend(const CompressionParams& params) {
    return supportsAcceleratedBackend(params.partition, params.searchStrategy)
        ? resolveBackend(params.backend)
        : ComputeBackend::Cpu;
}

std::vector<BlockTransform> encodePlane(
    const GrayImage& input,
    const CompressionParams& params,
    int r,
    int step,
    float maxScale,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    ComputeBackend* backendUsedOut,
    std::string* errorOut) {

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;

    const ComputeBackend activeBackend = selectBackend(params);

    // Wrap onProgress so any fallback from an accelerated backend never emits
    // non-monotonic or out-of-order progress counts.
    const ProgressCallback monotonicProgress = detail::makeMonotonicProgress(onProgress);

    // 1. Fused Apple Metal GPU path (skips host DomainPool and dotMatrix completely).
    if (activeBackend == ComputeBackend::AppleMetal && input.width >= r * 2 && input.height >= r * 2) {
        std::vector<BlockTransform> metalTransforms;
        std::string metalErr;
        if (encodePlaneMetal(
                input.pixels.data(),
                input.width,
                input.height,
                r,
                step,
                maxScale,
                metalTransforms,
                monotonicProgress,
                cancelFlag,
                &metalErr)) {
            if (backendUsedOut) {
                *backendUsedOut = ComputeBackend::AppleMetal;
            }
            // Range blocks with NaN/Inf pixels come back non-finite from the GPU.
            for (BlockTransform& t : metalTransforms) {
                if (!std::isfinite(t.scale) || !std::isfinite(t.offset)) {
                    t = detail::makeConstantTransform(t.offset);
                }
            }
            return metalTransforms;
        }
        std::cerr << "Warning: backend '" << backendName(activeBackend)
                  << "' failed; falling back to CPU";
        if (!metalErr.empty()) {
            std::cerr << " (" << metalErr << ")";
        }
        std::cerr << ".\n";
    }

    std::vector<BlockTransform> transforms(static_cast<std::size_t>(totalBlocks));
    int fallbackStartBlock = 0;

    // 2. Tiled BLAS/GEMM path (Apple Accelerate, Intel oneMKL, NVIDIA CUDA).
    if (activeBackend != ComputeBackend::Cpu && activeBackend != ComputeBackend::AppleMetal) {
        // Scoped here so the expanded pool is released before any CPU fallback.
        std::string poolErr;
        const detail::DomainPool pool = detail::buildDomainPool(
            input, r, step, detail::domainMemoryBudgetBytes(), &poolErr, cancelFlag);
        if (pool.entryCount > 0
            && detail::encodePlaneBlas(
                activeBackend,
                input,
                pool,
                r,
                maxScale,
                params.threads,
                transforms,
                monotonicProgress,
                cancelFlag,
                fallbackStartBlock)) {
            if (backendUsedOut) {
                *backendUsedOut = activeBackend;
            }
            return transforms;
        }
        if (detail::isCancelled(cancelFlag)) {
            return {};
        }
        if (pool.entryCount <= 0) {
            // The CPU search stores each domain once, so it needs about 1/8 of the memory.
            std::cerr << "Warning: backend '" << backendName(activeBackend)
                      << "' cannot hold the domain pool; falling back to CPU (" << poolErr << ").\n";
        }
    }

    // 3. Portable multi-threaded CPU search (resumes from fallbackStartBlock).
    if (backendUsedOut) {
        *backendUsedOut = ComputeBackend::Cpu;
    }
    if (!detail::encodePlaneCpu(
            input,
            params.searchStrategy,
            r,
            step,
            maxScale,
            params.threads,
            fallbackStartBlock,
            transforms,
            monotonicProgress,
            cancelFlag,
            errorOut)) {
        return {};
    }
    return transforms;
}

CompressedImage encodeImpl(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    if (errorOut) errorOut->clear();
    const auto fail = [errorOut](const char* message) {
        if (errorOut) *errorOut = message;
        return CompressedImage{};
    };

    if (!input.hasValidShape()) {
        return fail("Invalid input image.");
    }

    if (params.rangeSize < 2 || params.rangeSize > kMaxRangeSize || !std::isfinite(params.maxScale)) {
        return fail("Invalid compression parameters.");
    }

    const bool quadtree = params.partition == PartitionMode::Quadtree;
    if (quadtree && detail::quadtreeMaxLevel(params.rangeSize, params.maxRangeSize) < 0) {
        return fail("The largest quadtree block must be the range size times a power of 2, at most 256.");
    }
    if (quadtree && !(params.quadtreeTolerance >= 0.0f)) {
        return fail("The quadtree tolerance must not be negative.");
    }

    const int r = params.rangeSize;
    const int d = r * 2;
    const int step = std::max(1, params.domainStep);
    const float maxScale = std::clamp(params.maxScale, 0.0f, 1.5f);

    const int numChannels = input.channelCount();
    const bool useYCbCr420 = (numChannels == 3 && params.colorSpace == ColorSpace::YCbCr420);
    const ColorSpace targetSpace = (numChannels == 1)
        ? ColorSpace::Grayscale
        : (useYCbCr420 ? ColorSpace::YCbCr420 : ColorSpace::Rgb);

    const int alignLuma = useYCbCr420 ? (r * 2) : r;
    const int minLuma = useYCbCr420 ? (d * 2) : d;
    if (input.width() < minLuma || input.height() < minLuma) {
        return fail(useYCbCr420
            ? "Image is too small for YCbCr 4:2:0 at this range size; try RGB."
            : "Image is too small for the selected range size.");
    }

    const int outW = (input.width() / alignLuma) * alignLuma;
    const int outH = (input.height() / alignLuma) * alignLuma;
    if (!isWithinCodecLimits(outW, outH, r)) {
        return fail("Image exceeds the maximum supported dimensions.");
    }

    CompressedImage result;
    result.width = outW;
    result.height = outH;
    result.rangeSize = r;
    result.domainSize = d;
    result.domainStep = step;
    result.colorSpace = targetSpace;
    result.partition = params.partition;
    result.maxRangeSize = quadtree ? params.maxRangeSize : 0;

    std::vector<GrayImage> ownedPlanes;
    std::vector<const GrayImage*> planes;
    planes.reserve(numChannels);
    if (useYCbCr420) {
        ownedPlanes.resize(3);
        detail::rgbToYCbCr420(input, outW, outH, ownedPlanes[0], ownedPlanes[1], ownedPlanes[2]);
        for (const auto& p : ownedPlanes) {
            planes.push_back(&p);
        }
    } else if (input.width() != outW || input.height() != outH) {
        // Crop each plane to outW x outH so DomainPool never selects out-of-bounds coordinates.
        ownedPlanes.resize(numChannels);
        for (int ch = 0; ch < numChannels; ++ch) {
            GrayImage& dst = ownedPlanes[ch];
            const GrayImage& src = input.channels[ch];
            dst.width = outW;
            dst.height = outH;
            dst.pixels.resize(static_cast<std::size_t>(outW) * outH);
            for (int y = 0; y < outH; ++y) {
                std::copy_n(
                    src.pixels.data() + static_cast<std::size_t>(y) * src.width,
                    outW,
                    dst.pixels.data() + static_cast<std::size_t>(y) * outW);
            }
            planes.push_back(&dst);
        }
    } else {
        for (int ch = 0; ch < numChannels; ++ch) {
            planes.push_back(&input.channels[ch]);
        }
    }

    std::size_t totalBlocksSize = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        const std::size_t chBlocks = result.expectedBlocksForChannel(ch);
        if (chBlocks == 0
            || totalBlocksSize > static_cast<std::size_t>(std::numeric_limits<int>::max()) - chBlocks) {
            return fail("Image has an unsupported number of range blocks.");
        }
        totalBlocksSize += chBlocks;
    }
    const int totalBlocksAll = static_cast<int>(totalBlocksSize);

    result.channels.reserve(numChannels);
    const ComputeBackend requestedResolved = selectBackend(params);
    result.backendUsed = requestedResolved;
    result.searchStrategyUsed = params.searchStrategy;
    result.blockLevels.resize(quadtree ? static_cast<std::size_t>(numChannels) : 0u);
    int completedOffset = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }

        const int chOffset = completedOffset;
        ProgressCallback channelProgress;
        if (onProgress) {
            channelProgress = [onProgress, chOffset, totalBlocksAll](int done, int /*total*/) {
                onProgress(chOffset + done, totalBlocksAll);
            };
        }

        ComputeBackend channelBackend = requestedResolved;
        std::vector<BlockTransform> transforms;
        if (quadtree) {
            if (!detail::encodePlaneQuadtree(
                    *planes[ch], params, detail::planeGeometry(result, ch), transforms, result.blockLevels[ch],
                    detail::makeMonotonicProgress(channelProgress), cancelFlag, errorOut)) {
                transforms.clear();
            }
        } else {
            transforms = encodePlane(
                *planes[ch], params, r, step, maxScale, channelProgress, cancelFlag, &channelBackend, errorOut);
        }
        if (transforms.empty()) {
            if (errorOut && errorOut->empty() && !detail::isCancelled(cancelFlag)) {
                *errorOut = "The compute backend failed to encode the image.";
            }
            return {};
        }
        if (channelBackend == ComputeBackend::Cpu && result.backendUsed != ComputeBackend::Cpu) {
            result.backendUsed = ComputeBackend::Cpu;
        }
        completedOffset += static_cast<int>(result.expectedBlocksForChannel(ch));
        result.channels.push_back(std::move(transforms));
    }

    return result;
}

} // namespace

CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    // The domain pool budget is based on total physical memory, so allocations
    // can still fail when less is actually available.
    try {
        return encodeImpl(input, params, onProgress, cancelFlag, errorOut);
    } catch (const std::bad_alloc&) {
        if (errorOut) {
            *errorOut = "Not enough memory to encode the image; use a larger domain step or a smaller image.";
        }
        return {};
    }
}

} // namespace fic
