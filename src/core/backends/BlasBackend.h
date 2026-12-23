#pragma once

#include "core/Codec.h"
#include "core/DomainPool.h"
#include "core/Types.h"

#include <atomic>
#include <vector>

namespace fic::detail {

// Runs the tiled R_tile * D^T GEMM encoder driver for any BLAS/GEMM backend
// (Apple Accelerate, Intel oneMKL, NVIDIA CUDA).
// Returns true if the entire plane completed on `backend`.
// Returns false if cancelled OR if the backend failed (in which case
// `fallbackStartBlockOut` indicates the first block that must be completed on CPU).
bool encodePlaneBlas(
    ComputeBackend backend,
    const GrayImage& input,
    const DomainPool& pool,
    int r,
    float maxScale,
    int workerThreads,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    int& fallbackStartBlockOut);

} // namespace fic::detail
