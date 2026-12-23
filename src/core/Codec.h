#pragma once

#include "core/Types.h"

#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace fic {

// May be invoked concurrently from multiple worker threads; completion counts
// can arrive out of order, so callers updating UI progress should be thread-safe
// and enforce monotonicity.
using ProgressCallback = std::function<void(int completedBlocks, int totalBlocks)>;

// Stateful fixed-point decoder that advances one iteration per stepOne() call.
// Enables live visualization of iterative convergence without recomputing prior steps.
class Decoder {
public:
    // threads <= 0 uses one thread per hardware thread; the output never depends on it.
    explicit Decoder(const CompressedImage& compressed, int threads = 0);

    [[nodiscard]] bool isValid() const noexcept { return m_valid; }
    [[nodiscard]] int iteration() const noexcept { return m_iteration; }

    // Advances the internal planes by one fixed-point iteration.
    bool stepOne();

    // Returns the current full-resolution image (converting YCbCr 4:2:0 to RGB if needed),
    // or an empty image if the decoder is invalid or memory is exhausted.
    [[nodiscard]] Image currentImage() const;

    // Same, but writes into `out` and reuses its buffers. Prefer this when showing
    // every iteration of a large image.
    void currentImage(Image& out) const;

    // Resets all planes back to mid-gray (128) and iteration to 0.
    void reset();

private:
    CompressedImage m_compressed;
    std::vector<GrayImage> m_currentPlanes;
    std::vector<GrayImage> m_nextPlanes;
    int m_threads = 0;
    int m_iteration = 0;
    bool m_valid = false;
};

// Encodes a 1-channel (grayscale) or 3-channel (planar RGB / YCbCr 4:2:0) image
// using a precomputed 1D domain block pool per plane (space-for-time optimization).
// Returns an empty image on failure or cancellation; errorOut, when provided,
// receives the failure reason and stays empty on cancellation.
CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr,
    std::string* errorOut = nullptr);

// Reconstructs a multi-channel image via iterative fixed-point decoding.
Image decode(
    const CompressedImage& compressed,
    int iterations = 10,
    int threads = 0);

// Computes Peak Signal-to-Noise Ratio (dB) across all channels over the
// overlapping top-left region.
double computePsnr(const Image& original, const Image& reconstructed);

// Returns the exact serialized .fic size in bytes (0 if header is invalid).
[[nodiscard]] std::size_t serializedSizeBytes(const CompressedImage& data) noexcept;

// Saves a compressed image as quantized bit-packed .fic v4 when eligible,
// otherwise falls back to v1 (grayscale), v2 (RGB), or v3 (YCbCr 4:2:0).
bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut = nullptr);

// Loads .fic v1 (grayscale), v2 (RGB), v3 (explicit ColorSpace), and v4 (bit-packed quantized).
bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut = nullptr);

} // namespace fic
