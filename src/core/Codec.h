#pragma once

#include "core/Types.h"

#include <atomic>
#include <functional>
#include <string>

namespace fic {

using ProgressCallback = std::function<void(int completedBlocks, int totalBlocks)>;

// Encodes a grayscale image into fractal affine block transforms using a
// precomputed 1D domain block pool (space-for-time optimization).
CompressedImage encode(
    const GrayImage& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr);

// Reconstructs a grayscale image via iterative fixed-point decoding.
GrayImage decode(
    const CompressedImage& compressed,
    int iterations = 10);

// Computes Peak Signal-to-Noise Ratio (dB) over the overlapping top-left region.
double computePsnr(const GrayImage& original, const GrayImage& reconstructed);

// Saves/loads a compressed fractal image in a simple binary .fic format.
bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut = nullptr);
bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut = nullptr);

} // namespace fic
