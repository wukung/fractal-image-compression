#pragma once

#include "core/Codec.h"
#include "core/DomainPool.h"

#include <atomic>
#include <string>
#include <vector>

namespace fic::detail {

// Encodes range blocks in [startBlock, totalBlocks) with the given search strategy
// using portable multi-threaded CPU code. Exhaustive and QuadrantClass search a
// CompactDomainPool; the other strategies run an IDomainSearcher on a DomainPool.
// `transforms` must already be sized to `totalBlocks`. Returns false if cancelled
// or if the domain pool cannot be built, in which case errorOut (if provided) is set.
bool encodePlaneCpu(
    const GrayImage& input,
    SearchStrategy strategy,
    int r,
    int step,
    float maxScale,
    int workerThreads,
    int startBlock,
    std::vector<BlockTransform>& transforms,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut);

} // namespace fic::detail
