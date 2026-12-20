#pragma once

#include "core/Types.h"

#include <atomic>
#include <functional>
#include <string>

namespace fic {

// May be invoked concurrently from multiple worker threads; completion counts
// can arrive out of order, so callers updating UI progress should be thread-safe
// and enforce monotonicity.
using ProgressCallback = std::function<void(int completedBlocks, int totalBlocks)>;

// Encodes a 1-channel (grayscale) or 3-channel (planar RGB / YCbCr 4:2:0) image
// using a precomputed 1D domain block pool per plane (space-for-time optimization).
CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr);

// Reconstructs a multi-channel image via iterative fixed-point decoding.
Image decode(
    const CompressedImage& compressed,
    int iterations = 10);

// Computes Peak Signal-to-Noise Ratio (dB) across all channels over the
// overlapping top-left region.
double computePsnr(const Image& original, const Image& reconstructed);

// Saves a 1-channel image as .fic v1 (grayscale), a 3-channel RGB image as .fic v2,
// or a YCbCr 4:2:0 image as .fic v3.
bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut = nullptr);

// Loads .fic v1 (grayscale), v2 (RGB), and v3 (explicit ColorSpace, including YCbCr 4:2:0).
bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut = nullptr);

} // namespace fic
