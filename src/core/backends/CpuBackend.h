#pragma once

#include "core/Codec.h"
#include "core/DomainPool.h"

#include <atomic>
#include <vector>

namespace fic::detail {

// Encodes range blocks in [startBlock, totalBlocks) using portable multi-threaded CPU code.
// Supports runtime AVX2+FMA with 4-range DomainPool batching when `searcher` is null,
// or delegates each active range block to the pluggable `IDomainSearcher`.
// `transforms` must already be sized to `totalBlocks`.
// Returns false if cancelled before completion.
bool encodePlaneCpuRange(
    const GrayImage& input,
    const DomainPool& pool,
    int r,
    float maxScale,
    int workerThreads,
    int startBlock,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    const IDomainSearcher* searcher = nullptr);

} // namespace fic::detail
