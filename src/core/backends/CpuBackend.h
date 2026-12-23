#pragma once

#include "core/Codec.h"
#include "core/DomainSearch.h"

#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace fic::detail {

struct RangeOrigin {
    int x = 0;
    int y = 0;
};

// Range blocks of one size to encode.
struct RangeJob {
    const GrayImage& plane;
    const IDomainSearcher& searcher; // Already prepared for `plane` and `blockSize`
    int blockSize = 0;
    int count = 0;
    int first = 0; // Skip blocks before this one
    std::function<RangeOrigin(int index)> origin;
    float maxScale = 0.99f;
    int threads = 0; // 0 = one per hardware thread
};

// Finds the best transform of every range block on worker threads. `transforms`,
// and `squaredErrors` unless it is null, must have room for job.count entries.
// Returns false if cancelled.
bool encodeRangesCpu(
    const RangeJob& job,
    BlockTransform* transforms,
    float* squaredErrors,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag);

// Encodes the r x r grid of a plane, starting at block `startBlock`. `transforms`
// must already have one entry per block. Returns false if cancelled or if the domain
// pool cannot be built, in which case errorOut (if provided) is set.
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
