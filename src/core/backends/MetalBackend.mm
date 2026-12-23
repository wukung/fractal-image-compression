#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/ComputeBackend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace fic::detail {
namespace {

struct alignas(4) GpuParams {
    uint32_t imgWidth;
    uint32_t imgHeight;
    uint32_t rangeSize;
    uint32_t blockLen;
    uint32_t gridW;
    uint32_t gridH;
    uint32_t totalBlocks;
    uint32_t domainStep;
    uint32_t countX;
    uint32_t countY;
    uint32_t countD;
    uint32_t blockOffset;
    uint32_t domainStart;
    uint32_t domainEnd;
    float maxScale;
    float varianceEpsilon;
};

struct alignas(4) GpuBlockTransform {
    uint16_t domainX;
    uint16_t domainY;
    uint8_t symmetry;
    uint8_t pad0;
    uint8_t pad1;
    uint8_t pad2;
    float scale;
    float offset;
};

// Best match so far for one range block, carried across domain segments.
struct GpuSearchState {
    float bestScore;
    uint32_t bestDIdx;
    uint32_t bestSym;
    float bestScale;
};

static_assert(sizeof(GpuBlockTransform) == 16, "GpuBlockTransform layout must match Metal shader.");
static_assert(sizeof(GpuSearchState) == 16, "GpuSearchState layout must match Metal shader.");

std::string nsStringToStd(NSString* str, const char* fallback) {
    if (!str) {
        return fallback ? std::string(fallback) : std::string();
    }
    const char* utf8 = [str UTF8String];
    return utf8 ? std::string(utf8) : (fallback ? std::string(fallback) : std::string());
}

constexpr const char* kMetalShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct GpuParams {
    uint imgWidth;
    uint imgHeight;
    uint rangeSize;
    uint blockLen;
    uint gridW;
    uint gridH;
    uint totalBlocks;
    uint domainStep;
    uint countX;
    uint countY;
    uint countD;
    uint blockOffset;
    uint domainStart;
    uint domainEnd;
    float maxScale;
    float varianceEpsilon;
};

struct GpuBlockTransform {
    ushort domainX;
    ushort domainY;
    uchar symmetry;
    uchar pad0;
    uchar pad1;
    uchar pad2;
    float scale;
    float offset;
};

// Best match so far for one range block, carried across domain segments.
struct GpuSearchState {
    float bestScore;
    uint bestDIdx;
    uint bestSym;
    float bestScale;
};

inline void applySymmetry(uint sym, uint x, uint y, uint n, thread uint& ox, thread uint& oy) {
    const uint last = n - 1u;
    switch (sym & 7u) {
    case 0u: ox = x;        oy = y;        break;
    case 1u: ox = last - y; oy = x;        break;
    case 2u: ox = last - x; oy = last - y; break;
    case 3u: ox = y;        oy = last - x; break;
    case 4u: ox = last - x; oy = y;        break;
    case 5u: ox = x;        oy = last - y; break;
    case 6u: ox = y;        oy = x;        break;
    default: ox = last - y; oy = last - x; break;
    }
}

// Builds the un-duplicated domain pool (1x per (dx, dy) instead of 8x for D4 symmetries).
// Stores centered pixels as half (FP16) to halve bandwidth and fit in GPU L2 cache.
kernel void buildDomainPool(
    device const float* pixels [[buffer(0)]],
    device half* domainCentered [[buffer(1)]],
    device float* domainMeans [[buffer(2)]],
    device float* domainNormSq [[buffer(3)]],
    constant GpuParams& p [[buffer(4)]],
    uint dIdx [[thread_position_in_grid]])
{
    if (dIdx >= p.countD) {
        return;
    }

    const uint ix = dIdx % p.countX;
    const uint iy = dIdx / p.countX;
    const uint dx = ix * p.domainStep;
    const uint dy = iy * p.domainStep;
    const uint r = p.rangeSize;
    const uint len = p.blockLen;
    const uint w = p.imgWidth;

    float tmp[256];
    float sum = 0.0f;
    float sumC = 0.0f;
    for (uint y = 0u; y < r; ++y) {
        const uint sy0 = (dy + y * 2u) * w;
        const uint sy1 = sy0 + w;
        for (uint x = 0u; x < r; ++x) {
            const uint sx = dx + x * 2u;
            const float avg = 0.25f * (
                pixels[sy0 + sx] +
                pixels[sy0 + sx + 1u] +
                pixels[sy1 + sx] +
                pixels[sy1 + sx + 1u]);
            tmp[y * r + x] = avg;
            const float yk = avg - sumC;
            const float tk = sum + yk;
            sumC = (tk - sum) - yk;
            sum = tk;
        }
    }
    const float mean = sum / float(len);

    float nSq = 0.0f;
    float nSqC = 0.0f;
    device half* dst = domainCentered + size_t(dIdx) * size_t(len);
    for (uint i = 0u; i < len; ++i) {
        const float v = tmp[i] - mean;
        dst[i] = half(v);
        const float sq = v * v;
        const float yk = sq - nSqC;
        const float tk = nSq + yk;
        nSqC = (tk - nSq) - yk;
        nSq = tk;
    }

    domainMeans[dIdx] = mean;
    domainNormSq[dIdx] = nSq;
}

inline void updateBest(
    float dotv,
    float dNormSq,
    float invDNormSq,
    float maxScale,
    uint dIdx,
    uchar sym,
    thread float& bestScore,
    thread uint& bestDIdx,
    thread uchar& bestSym,
    thread float& bestScale)
{
    const float s = clamp(dotv * invDNormSq, -maxScale, maxScale);
    const float score = s * (s * dNormSq - 2.0f * dotv);
    if (score < bestScore) {
        bestScore = score;
        bestDIdx = dIdx;
        bestSym = sym;
        bestScale = s;
    }
}

// Fast fused kernel specialized for rangeSize == 4 (blockLen == 16).
// One thread per range block -> all 32 lanes in a SIMD group read the SAME
// domain entry (hardware broadcast from L1/L2 cache) while keeping range rows
// and transposed range columns in registers and evaluating all 8 D4 symmetries
// directly without materializing dotMatrix.
kernel void searchBestDomainR4(
    device const float* pixels [[buffer(0)]],
    device const half4* domainCentered4 [[buffer(1)]],
    device const float* domainMeans [[buffer(2)]],
    device const float* domainNormSq [[buffer(3)]],
    device GpuBlockTransform* outTransforms [[buffer(4)]],
    constant GpuParams& p [[buffer(5)]],
    device GpuSearchState* searchState [[buffer(6)]],
    uint localTid [[thread_position_in_grid]])
{
    const uint bIdx = p.blockOffset + localTid;
    if (bIdx >= p.totalBlocks) {
        return;
    }

    const uint gx = bIdx % p.gridW;
    const uint gy = bIdx / p.gridW;
    const uint rx = gx * 4u;
    const uint ry = gy * 4u;
    const uint w = p.imgWidth;

    float4 r0 = float4(pixels[(ry + 0u) * w + rx + 0u], pixels[(ry + 0u) * w + rx + 1u],
                       pixels[(ry + 0u) * w + rx + 2u], pixels[(ry + 0u) * w + rx + 3u]);
    float4 r1 = float4(pixels[(ry + 1u) * w + rx + 0u], pixels[(ry + 1u) * w + rx + 1u],
                       pixels[(ry + 1u) * w + rx + 2u], pixels[(ry + 1u) * w + rx + 3u]);
    float4 r2 = float4(pixels[(ry + 2u) * w + rx + 0u], pixels[(ry + 2u) * w + rx + 1u],
                       pixels[(ry + 2u) * w + rx + 2u], pixels[(ry + 2u) * w + rx + 3u]);
    float4 r3 = float4(pixels[(ry + 3u) * w + rx + 0u], pixels[(ry + 3u) * w + rx + 1u],
                       pixels[(ry + 3u) * w + rx + 2u], pixels[(ry + 3u) * w + rx + 3u]);

    const float4 ones = float4(1.0f);
    const float rMean = (dot(r0, ones) + dot(r1, ones) + dot(r2, ones) + dot(r3, ones)) * 0.0625f;
    r0 -= rMean;
    r1 -= rMean;
    r2 -= rMean;
    r3 -= rMean;

    const float rNormSq = dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
    GpuBlockTransform out;
    if (rNormSq <= p.varianceEpsilon) {
        out.domainX = 0;
        out.domainY = 0;
        out.symmetry = 0;
        out.pad0 = 0;
        out.pad1 = 0;
        out.pad2 = 0;
        out.scale = 0.0f;
        out.offset = rMean;
        outTransforms[bIdx] = out;
        return;
    }

    // Reversed rows for flips/rotations
    const float4 r0r = r0.wzyx;
    const float4 r1r = r1.wzyx;
    const float4 r2r = r2.wzyx;
    const float4 r3r = r3.wzyx;

    // Columns (transpose of r) for 90/270 rotations & transpose/anti-transpose
    const float4 c0 = float4(r0.x, r1.x, r2.x, r3.x);
    const float4 c1 = float4(r0.y, r1.y, r2.y, r3.y);
    const float4 c2 = float4(r0.z, r1.z, r2.z, r3.z);
    const float4 c3 = float4(r0.w, r1.w, r2.w, r3.w);

    const float4 c0r = c0.wzyx;
    const float4 c1r = c1.wzyx;
    const float4 c2r = c2.wzyx;
    const float4 c3r = c3.wzyx;

    float bestScore = INFINITY;
    uint bestDIdx = 0u;
    uchar bestSym = 0u;
    float bestScale = 0.0f;
    if (p.domainStart > 0u) {
        const GpuSearchState prev = searchState[localTid];
        bestScore = prev.bestScore;
        bestDIdx = prev.bestDIdx;
        bestSym = uchar(prev.bestSym);
        bestScale = prev.bestScale;
    }

    const float maxScale = p.maxScale;
    const float varEps = p.varianceEpsilon;

    for (uint e = p.domainStart; e < p.domainEnd; ++e) {
        const float dNormSq = domainNormSq[e];
        if (dNormSq <= varEps) {
            continue;
        }
        const float invDNormSq = 1.0f / dNormSq;
        const size_t base4 = size_t(e) * 4u;
        const float4 d0 = float4(domainCentered4[base4 + 0u]);
        const float4 d1 = float4(domainCentered4[base4 + 1u]);
        const float4 d2 = float4(domainCentered4[base4 + 2u]);
        const float4 d3 = float4(domainCentered4[base4 + 3u]);

        // sym 0: identity       (ox=x,   oy=y)
        updateBest(dot(r0, d0) + dot(r1, d1) + dot(r2, d2) + dot(r3, d3),
                   dNormSq, invDNormSq, maxScale, e, 0u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 1: rot 90 CW      (ox=3-y, oy=x)
        updateBest(dot(c3, d0) + dot(c2, d1) + dot(c1, d2) + dot(c0, d3),
                   dNormSq, invDNormSq, maxScale, e, 1u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 2: rot 180        (ox=3-x, oy=3-y)
        updateBest(dot(r3r, d0) + dot(r2r, d1) + dot(r1r, d2) + dot(r0r, d3),
                   dNormSq, invDNormSq, maxScale, e, 2u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 3: rot 270 CW     (ox=y,   oy=3-x)
        updateBest(dot(c0r, d0) + dot(c1r, d1) + dot(c2r, d2) + dot(c3r, d3),
                   dNormSq, invDNormSq, maxScale, e, 3u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 4: flip H         (ox=3-x, oy=y)
        updateBest(dot(r0r, d0) + dot(r1r, d1) + dot(r2r, d2) + dot(r3r, d3),
                   dNormSq, invDNormSq, maxScale, e, 4u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 5: flip V         (ox=x,   oy=3-y)
        updateBest(dot(r3, d0) + dot(r2, d1) + dot(r1, d2) + dot(r0, d3),
                   dNormSq, invDNormSq, maxScale, e, 5u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 6: transpose      (ox=y,   oy=x)
        updateBest(dot(c0, d0) + dot(c1, d1) + dot(c2, d2) + dot(c3, d3),
                   dNormSq, invDNormSq, maxScale, e, 6u, bestScore, bestDIdx, bestSym, bestScale);
        // sym 7: anti-transpose (ox=3-y, oy=3-x)
        updateBest(dot(c3r, d0) + dot(c2r, d1) + dot(c1r, d2) + dot(c0r, d3),
                   dNormSq, invDNormSq, maxScale, e, 7u, bestScore, bestDIdx, bestSym, bestScale);
    }

    if (p.domainEnd < p.countD) {
        GpuSearchState next;
        next.bestScore = bestScore;
        next.bestDIdx = bestDIdx;
        next.bestSym = uint(bestSym);
        next.bestScale = bestScale;
        searchState[localTid] = next;
        return;
    }

    const uint ix = bestDIdx % p.countX;
    const uint iy = bestDIdx / p.countX;
    out.domainX = ushort(ix * p.domainStep);
    out.domainY = ushort(iy * p.domainStep);
    out.symmetry = bestSym;
    out.pad0 = 0;
    out.pad1 = 0;
    out.pad2 = 0;
    out.scale = bestScale;
    out.offset = rMean - bestScale * domainMeans[bestDIdx];
    outTransforms[bIdx] = out;
}

// Generic fused kernel for arbitrary rangeSize (supports up to r == 16 / blockLen == 256).
kernel void searchBestDomainGeneric(
    device const float* pixels [[buffer(0)]],
    device const half* domainCentered [[buffer(1)]],
    device const float* domainMeans [[buffer(2)]],
    device const float* domainNormSq [[buffer(3)]],
    device GpuBlockTransform* outTransforms [[buffer(4)]],
    constant GpuParams& p [[buffer(5)]],
    device GpuSearchState* searchState [[buffer(6)]],
    uint localTid [[thread_position_in_grid]])
{
    const uint bIdx = p.blockOffset + localTid;
    if (bIdx >= p.totalBlocks) {
        return;
    }

    const uint r = p.rangeSize;
    const uint len = p.blockLen;
    const uint w = p.imgWidth;
    const uint gx = bIdx % p.gridW;
    const uint gy = bIdx / p.gridW;
    const uint rx = gx * r;
    const uint ry = gy * r;

    float rCentered[256];
    float rSum = 0.0f;
    float rSumC = 0.0f;
    for (uint y = 0u; y < r; ++y) {
        const uint row = (ry + y) * w + rx;
        for (uint x = 0u; x < r; ++x) {
            const float v = pixels[row + x];
            rCentered[y * r + x] = v;
            const float yk = v - rSumC;
            const float tk = rSum + yk;
            rSumC = (tk - rSum) - yk;
            rSum = tk;
        }
    }
    const float rMean = rSum / float(len);

    float rNormSq = 0.0f;
    float rNormC = 0.0f;
    for (uint i = 0u; i < len; ++i) {
        const float v = rCentered[i] - rMean;
        rCentered[i] = v;
        const float sq = v * v;
        const float yk = sq - rNormC;
        const float tk = rNormSq + yk;
        rNormC = (tk - rNormSq) - yk;
        rNormSq = tk;
    }

    GpuBlockTransform out;
    if (rNormSq <= p.varianceEpsilon) {
        out.domainX = 0;
        out.domainY = 0;
        out.symmetry = 0;
        out.pad0 = 0;
        out.pad1 = 0;
        out.pad2 = 0;
        out.scale = 0.0f;
        out.offset = rMean;
        outTransforms[bIdx] = out;
        return;
    }

    float bestScore = INFINITY;
    uint bestDIdx = 0u;
    uchar bestSym = 0u;
    float bestScale = 0.0f;
    if (p.domainStart > 0u) {
        const GpuSearchState prev = searchState[localTid];
        bestScore = prev.bestScore;
        bestDIdx = prev.bestDIdx;
        bestSym = uchar(prev.bestSym);
        bestScale = prev.bestScale;
    }

    const float maxScale = p.maxScale;
    const float varEps = p.varianceEpsilon;

    for (uint e = p.domainStart; e < p.domainEnd; ++e) {
        const float dNormSq = domainNormSq[e];
        if (dNormSq <= varEps) {
            continue;
        }
        const float invDNormSq = 1.0f / dNormSq;
        device const half* dPtr = domainCentered + size_t(e) * size_t(len);

        for (uint sym = 0u; sym < 8u; ++sym) {
            float dotv = 0.0f;
            for (uint y = 0u; y < r; ++y) {
                for (uint x = 0u; x < r; ++x) {
                    uint ox = 0u;
                    uint oy = 0u;
                    applySymmetry(sym, x, y, r, ox, oy);
                    dotv += rCentered[oy * r + ox] * float(dPtr[y * r + x]);
                }
            }
            updateBest(dotv, dNormSq, invDNormSq, maxScale, e, uchar(sym), bestScore, bestDIdx, bestSym, bestScale);
        }
    }

    if (p.domainEnd < p.countD) {
        GpuSearchState next;
        next.bestScore = bestScore;
        next.bestDIdx = bestDIdx;
        next.bestSym = uint(bestSym);
        next.bestScale = bestScale;
        searchState[localTid] = next;
        return;
    }

    const uint ix = bestDIdx % p.countX;
    const uint iy = bestDIdx / p.countX;
    out.domainX = ushort(ix * p.domainStep);
    out.domainY = ushort(iy * p.domainStep);
    out.symmetry = bestSym;
    out.pad0 = 0;
    out.pad1 = 0;
    out.pad2 = 0;
    out.scale = bestScale;
    out.offset = rMean - bestScale * domainMeans[bestDIdx];
    outTransforms[bIdx] = out;
}
)METAL";

struct MetalState {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> buildPoolPso = nil;
    id<MTLComputePipelineState> searchR4Pso = nil;
    id<MTLComputePipelineState> searchGenericPso = nil;
    std::string deviceName;
    std::string initError;
    bool ready = false;

    void initOnce() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                initError = "No Metal-capable GPU device found.";
                return;
            }
            deviceName = nsStringToStd(device.name, "Apple Metal GPU");

            queue = [device newCommandQueue];
            if (!queue) {
                initError = "Failed to create Metal command queue.";
                return;
            }

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kMetalShaderSource];
            // Fast math (the Metal default) would optimize away the compensated
            // summation that keeps flat blocks below varianceEpsilon.
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else
#endif
            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                initError = err ? nsStringToStd([err localizedDescription], "Failed to compile Metal shader library.")
                                : "Failed to compile Metal shader library.";
                return;
            }

            id<MTLFunction> fnBuild = [lib newFunctionWithName:@"buildDomainPool"];
            id<MTLFunction> fnR4 = [lib newFunctionWithName:@"searchBestDomainR4"];
            id<MTLFunction> fnGeneric = [lib newFunctionWithName:@"searchBestDomainGeneric"];
            if (!fnBuild || !fnR4 || !fnGeneric) {
                initError = "Missing Metal kernel entry point.";
                return;
            }

            buildPoolPso = [device newComputePipelineStateWithFunction:fnBuild error:&err];
            if (!buildPoolPso) {
                initError = err ? nsStringToStd([err localizedDescription], "Failed to create buildDomainPool pipeline.")
                                : "Failed to create buildDomainPool pipeline.";
                return;
            }
            searchR4Pso = [device newComputePipelineStateWithFunction:fnR4 error:&err];
            if (!searchR4Pso) {
                initError = err ? nsStringToStd([err localizedDescription], "Failed to create searchBestDomainR4 pipeline.")
                                : "Failed to create searchBestDomainR4 pipeline.";
                return;
            }
            searchGenericPso = [device newComputePipelineStateWithFunction:fnGeneric error:&err];
            if (!searchGenericPso) {
                initError = err ? nsStringToStd([err localizedDescription], "Failed to create searchBestDomainGeneric pipeline.")
                                : "Failed to create searchBestDomainGeneric pipeline.";
                return;
            }

            ready = true;
        }
    }
};

MetalState& metalState() {
    static MetalState state;
    static std::once_flag once;
    std::call_once(once, []() { state.initOnce(); });
    return state;
}

} // namespace

bool probeMetalDevice(std::string& deviceNameOut) {
    MetalState& state = metalState();
    if (!state.ready) {
        return false;
    }
    deviceNameOut = state.deviceName;
    return true;
}

bool encodePlaneMetalImpl(
    const float* pixels,
    int width,
    int height,
    int rangeSize,
    int domainStep,
    float maxScale,
    std::vector<BlockTransform>& outTransforms,
    const std::function<void(int, int)>& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

    MetalState& state = metalState();
    if (!state.ready) {
        if (errorOut) *errorOut = state.initError.empty() ? "Metal backend unavailable." : state.initError;
        return false;
    }

    if (!pixels || width <= 0 || height <= 0 || rangeSize < 2 || rangeSize > 16 || domainStep <= 0) {
        if (errorOut) *errorOut = "Unsupported image dimensions or rangeSize (>16) for Metal backend.";
        return false;
    }

    const int d = rangeSize * 2;
    const int maxX = width - d;
    const int maxY = height - d;
    if (maxX < 0 || maxY < 0
        || maxX > static_cast<int>(std::numeric_limits<std::uint16_t>::max())
        || maxY > static_cast<int>(std::numeric_limits<std::uint16_t>::max())) {
        if (errorOut) *errorOut = "Invalid domain search bounds for Metal backend.";
        return false;
    }

    const int gridW = width / rangeSize;
    const int gridH = height / rangeSize;
    const int totalBlocks = gridW * gridH;
    const std::uint32_t countX = static_cast<std::uint32_t>(maxX / domainStep) + 1u;
    const std::uint32_t countY = static_cast<std::uint32_t>(maxY / domainStep) + 1u;
    const std::uint64_t countD64 = static_cast<std::uint64_t>(countX) * static_cast<std::uint64_t>(countY);
    if (totalBlocks <= 0 || countD64 == 0 || countD64 > std::numeric_limits<std::uint32_t>::max()) {
        if (errorOut) *errorOut = "Domain pool size overflow for Metal backend.";
        return false;
    }
    const std::uint32_t countD = static_cast<std::uint32_t>(countD64);
    const std::uint32_t blockLen = static_cast<std::uint32_t>(rangeSize * rangeSize);

    @autoreleasepool {
        const std::size_t pixelBytes = static_cast<std::size_t>(width) * height * sizeof(float);
        const std::size_t poolCenteredBytes = static_cast<std::size_t>(countD) * blockLen * sizeof(uint16_t); // half
        const std::size_t poolMetaBytes = static_cast<std::size_t>(countD) * sizeof(float);
        const std::size_t outBytes = static_cast<std::size_t>(totalBlocks) * sizeof(GpuBlockTransform);

        id<MTLBuffer> pixelBuf = [state.device newBufferWithBytes:pixels
                                                           length:pixelBytes
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> centeredBuf = [state.device newBufferWithLength:poolCenteredBytes
                                                              options:MTLResourceStorageModePrivate];
        id<MTLBuffer> meansBuf = [state.device newBufferWithLength:poolMetaBytes
                                                           options:MTLResourceStorageModePrivate];
        id<MTLBuffer> normSqBuf = [state.device newBufferWithLength:poolMetaBytes
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> outBuf = [state.device newBufferWithLength:outBytes
                                                         options:MTLResourceStorageModeShared];

        if (!pixelBuf || !centeredBuf || !meansBuf || !normSqBuf || !outBuf) {
            if (errorOut) *errorOut = "Failed to allocate Metal buffers.";
            return false;
        }

        GpuParams params{};
        params.imgWidth = static_cast<uint32_t>(width);
        params.imgHeight = static_cast<uint32_t>(height);
        params.rangeSize = static_cast<uint32_t>(rangeSize);
        params.blockLen = blockLen;
        params.gridW = static_cast<uint32_t>(gridW);
        params.gridH = static_cast<uint32_t>(gridH);
        params.totalBlocks = static_cast<uint32_t>(totalBlocks);
        params.domainStep = static_cast<uint32_t>(domainStep);
        params.countX = countX;
        params.countY = countY;
        params.countD = countD;
        params.blockOffset = 0u;
        params.maxScale = maxScale;
        params.varianceEpsilon = 1e-6f;

        // Pass 1: Build compact 1x FP16 domain pool on GPU.
        {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                outTransforms.clear();
                return true;
            }
            id<MTLCommandBuffer> cmd = [state.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:state.buildPoolPso];
            [enc setBuffer:pixelBuf offset:0 atIndex:0];
            [enc setBuffer:centeredBuf offset:0 atIndex:1];
            [enc setBuffer:meansBuf offset:0 atIndex:2];
            [enc setBuffer:normSqBuf offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            const NSUInteger tgSize = std::min<NSUInteger>(256, state.buildPoolPso.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(countD, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                if (errorOut) {
                    *errorOut = cmd.error
                        ? nsStringToStd([cmd.error localizedDescription], "buildDomainPool command buffer failed.")
                        : "buildDomainPool command buffer failed.";
                }
                return false;
            }
        }

        // Pass 2: Fused dot-product + 8x D4 symmetry + arg-min search on GPU.
        id<MTLComputePipelineState> searchPso = (rangeSize == 4) ? state.searchR4Pso : state.searchGenericPso;
        const NSUInteger searchTgSize = std::min<NSUInteger>(
            (rangeSize == 4) ? 128 : 64,
            searchPso.maxTotalThreadsPerThreadgroup);

        // Keep enough range blocks in flight to saturate the GPU, and split the
        // domain scan into segments sized from measured time. Each command buffer
        // then stays short regardless of image size, so cancellation is responsive
        // and the macOS GPU watchdog is never triggered.
        constexpr int kMaxBlocksPerDispatch = 16384;
        constexpr double kTargetSeconds = 0.1;
        constexpr double kMaxGrowth = 4.0;
        constexpr std::uint64_t kInitialPixelOps = 1ull << 28;
        const int chunkSize = std::min(totalBlocks, kMaxBlocksPerDispatch);

        id<MTLBuffer> stateBuf = [state.device
            newBufferWithLength:static_cast<std::size_t>(chunkSize) * sizeof(GpuSearchState)
                        options:MTLResourceStorageModePrivate];
        if (!stateBuf) {
            if (errorOut) *errorOut = "Failed to allocate Metal buffers.";
            return false;
        }

        // Budget in range-domain pairs per command buffer, adapted after each one.
        double pairBudget = static_cast<double>(kInitialPixelOps / blockLen);

        for (int offset = 0; offset < totalBlocks; offset += chunkSize) {
            const int count = std::min(chunkSize, totalBlocks - offset);
            params.blockOffset = static_cast<uint32_t>(offset);

            for (std::uint32_t domStart = 0; domStart < countD; ) {
                if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                    outTransforms.clear();
                    return true;
                }
                const std::uint32_t remaining = countD - domStart;
                const std::uint32_t domCount = static_cast<std::uint32_t>(
                    std::clamp(pairBudget / count, 1.0, static_cast<double>(remaining)));
                params.domainStart = domStart;
                params.domainEnd = domStart + domCount;

                @autoreleasepool {
                    const auto startTime = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cmd = [state.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:searchPso];
                    [enc setBuffer:pixelBuf offset:0 atIndex:0];
                    [enc setBuffer:centeredBuf offset:0 atIndex:1];
                    [enc setBuffer:meansBuf offset:0 atIndex:2];
                    [enc setBuffer:normSqBuf offset:0 atIndex:3];
                    [enc setBuffer:outBuf offset:0 atIndex:4];
                    [enc setBytes:&params length:sizeof(params) atIndex:5];
                    [enc setBuffer:stateBuf offset:0 atIndex:6];

                    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(searchTgSize, 1, 1)];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status != MTLCommandBufferStatusCompleted) {
                        if (errorOut) {
                            *errorOut = cmd.error
                                ? nsStringToStd([cmd.error localizedDescription], "searchBestDomain command buffer failed.")
                                : "searchBestDomain command buffer failed.";
                        }
                        return false;
                    }

                    const double seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - startTime).count();
                    const double pairs = static_cast<double>(count) * domCount;
                    pairBudget = pairs * std::min(kMaxGrowth, kTargetSeconds / std::max(seconds, 1e-6));
                }

                domStart += domCount;
                if (onProgress) {
                    // Interpolate within the chunk so slow chunks still show progress.
                    const auto done = static_cast<int>(static_cast<std::uint64_t>(count) * domStart / countD);
                    onProgress(offset + done, totalBlocks);
                }
            }
        }

        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            outTransforms.clear();
            return true;
        }

        const auto* gpuOut = static_cast<const GpuBlockTransform*>(outBuf.contents);
        outTransforms.resize(static_cast<std::size_t>(totalBlocks));
        for (int i = 0; i < totalBlocks; ++i) {
            BlockTransform t;
            t.domainX = gpuOut[i].domainX;
            t.domainY = gpuOut[i].domainY;
            t.symmetry = gpuOut[i].symmetry;
            t.scale = gpuOut[i].scale;
            t.offset = gpuOut[i].offset;
            outTransforms[static_cast<std::size_t>(i)] = t;
        }
    }

    return true;
}

} // namespace fic::detail
