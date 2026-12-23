#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fic {

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels; // Row-major intensities in [0, 255]

    [[nodiscard]] bool empty() const noexcept {
        return width <= 0 || height <= 0
            || pixels.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }

    [[nodiscard]] float at(int x, int y) const noexcept {
        return pixels[static_cast<std::size_t>(y) * width + x];
    }

    float& at(int x, int y) noexcept {
        return pixels[static_cast<std::size_t>(y) * width + x];
    }
};

// Multi-channel image stored as planar floats.
// Valid channel counts are 1 (grayscale) or 3 (RGB).
struct Image {
    std::vector<GrayImage> channels;

    [[nodiscard]] int channelCount() const noexcept {
        return static_cast<int>(channels.size());
    }

    [[nodiscard]] int width() const noexcept {
        return channels.empty() ? 0 : channels[0].width;
    }

    [[nodiscard]] int height() const noexcept {
        return channels.empty() ? 0 : channels[0].height;
    }

    [[nodiscard]] bool hasValidShape() const noexcept {
        const int count = channelCount();
        if (count != 1 && count != 3) {
            return false;
        }
        const int w = channels[0].width;
        const int h = channels[0].height;
        if (w <= 0 || h <= 0) {
            return false;
        }
        for (const auto& plane : channels) {
            if (plane.empty() || plane.width != w || plane.height != h) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool empty() const noexcept {
        return !hasValidShape();
    }
};

enum class ColorSpace : std::uint8_t {
    Grayscale = 0,
    Rgb = 1,
    YCbCr420 = 2,
};

enum class ComputeBackend : std::uint8_t {
    Auto = 0,
    Cpu = 1,
    AppleAccelerate = 2,
    NvidiaCuda = 3,
    IntelOneMkl = 4,
    AppleMetal = 5,
};

enum class SearchStrategy : std::uint8_t {
    Exhaustive = 0,
    NormPruned = 1,
    FisherClass = 2,
    QuadrantClass = 3, // "fast": canonical 3-class quadrant search with one near-tie ordering
    KdTree = 4,        // Approximate nearest neighbors in feature space
};

enum class PartitionMode : std::uint8_t {
    Uniform = 0,  // Every range block has size rangeSize
    Quadtree = 1, // Sizes rangeSize, 2 * rangeSize, ... maxRangeSize; CPU only, saved as .fic v5
};

enum class PostFilter : std::uint8_t {
    None = 0,
    Deblock = 1, // Smooth seams between range blocks after decoding
};

struct CompressionParams {
    int rangeSize = 4;        // Range block side length (e.g., 4 or 8)
    int domainStep = 4;       // Sliding step in pixels when sampling domain blocks
    float maxScale = 0.99f;   // Contrast scale clamp for contractive mapping
    int threads = 0;          // 0 = auto-detect hardware concurrency
    ColorSpace colorSpace = ColorSpace::Rgb; // Used for 3-channel inputs; ignored for 1-channel
    ComputeBackend backend = ComputeBackend::Auto; // Auto selects best detected platform backend
    SearchStrategy searchStrategy = SearchStrategy::Exhaustive; // Domain pool classification/search strategy
    PartitionMode partition = PartitionMode::Uniform;
    int maxRangeSize = 16;         // Quadtree only: largest block, rangeSize times a power of 2
    float quadtreeTolerance = 8.0f; // Quadtree only: split blocks whose RMS error exceeds this
};

// Codec-wide geometry limits, enforced identically by encode, save, load, and
// decode so every image that can be encoded and saved can also be reopened, and
// a tiny crafted .fic header cannot request unbounded decoder memory.
inline constexpr int kMaxRangeSize = 256;
inline constexpr int kMaxImageDimension = 65536;
inline constexpr std::int64_t kMaxImagePixels = std::int64_t{1} << 27; // ~134 MP

[[nodiscard]] constexpr bool isWithinCodecLimits(
    std::int64_t width, std::int64_t height, std::int64_t rangeSize) noexcept {
    return rangeSize <= kMaxRangeSize
        && width <= kMaxImageDimension
        && height <= kMaxImageDimension
        && width * height <= kMaxImagePixels;
}

struct BlockTransform {
    std::uint16_t domainX = 0;
    std::uint16_t domainY = 0;
    std::uint8_t symmetry = 0; // Dihedral group D4 index [0..7]
    float scale = 0.0f;        // Contrast factor (s)
    float offset = 0.0f;       // Brightness offset (o)
};

// Compressed representation for 1 (grayscale) or 3 (RGB / YCbCr 4:2:0) planar channels.
struct CompressedImage {
    int width = 0;            // Cropped to a multiple of rangeSize (or 2*rangeSize for YCbCr420)
    int height = 0;
    int rangeSize = 4;
    int domainSize = 8;
    int domainStep = 4;
    ColorSpace colorSpace = ColorSpace::Grayscale;
    ComputeBackend backendUsed = ComputeBackend::Cpu; // Backend that actually completed encoding
    SearchStrategy searchStrategyUsed = SearchStrategy::Exhaustive; // Runtime-only metadata (not serialized in .fic v1-v4)
    std::vector<std::vector<BlockTransform>> channels;
    PartitionMode partition = PartitionMode::Uniform;
    // Quadtree only (see core/Quadtree.h). Block i of channel c has size
    // rangeSize << blockLevels[c][i]; the levels in order determine all positions.
    int maxRangeSize = 0;
    std::vector<std::vector<std::uint8_t>> blockLevels;

    [[nodiscard]] int channelCount() const noexcept {
        return static_cast<int>(channels.size());
    }

    [[nodiscard]] int planeWidth(int ch) const noexcept {
        return (colorSpace == ColorSpace::YCbCr420 && ch > 0) ? (width / 2) : width;
    }

    [[nodiscard]] int planeHeight(int ch) const noexcept {
        return (colorSpace == ColorSpace::YCbCr420 && ch > 0) ? (height / 2) : height;
    }

    [[nodiscard]] int gridWidth(int ch = 0) const noexcept {
        return rangeSize > 0 ? planeWidth(ch) / rangeSize : 0;
    }

    [[nodiscard]] int gridHeight(int ch = 0) const noexcept {
        return rangeSize > 0 ? planeHeight(ch) / rangeSize : 0;
    }

    [[nodiscard]] std::size_t expectedBlocksForChannel(int ch) const noexcept {
        return static_cast<std::size_t>(gridWidth(ch)) * static_cast<std::size_t>(gridHeight(ch));
    }

    [[nodiscard]] std::size_t totalBlocks() const noexcept {
        std::size_t total = 0;
        for (const auto& ch : channels) {
            total += ch.size();
        }
        return total;
    }

    [[nodiscard]] bool hasValidColorSpace() const noexcept {
        const int count = channelCount();
        if (colorSpace == ColorSpace::Grayscale) {
            return count == 1;
        }
        if (colorSpace == ColorSpace::Rgb || colorSpace == ColorSpace::YCbCr420) {
            return count == 3;
        }
        return false;
    }

    // Lightweight O(channels) check of metadata and block counts.
    [[nodiscard]] bool hasValidHeader() const noexcept {
        if (!hasValidColorSpace()) {
            return false;
        }
        if (rangeSize < 2 || domainStep <= 0 || !isWithinCodecLimits(width, height, rangeSize)) {
            return false;
        }
        if (domainSize != rangeSize * 2) {
            return false;
        }
        if (colorSpace == ColorSpace::YCbCr420) {
            const int minLuma = domainSize * 2;
            const int alignLuma = rangeSize * 2;
            if (width < minLuma || height < minLuma
                || (width % alignLuma) != 0 || (height % alignLuma) != 0) {
                return false;
            }
        } else {
            if (width < domainSize || height < domainSize
                || (width % rangeSize) != 0 || (height % rangeSize) != 0) {
                return false;
            }
        }
        if (partition == PartitionMode::Quadtree
            && (blockLevels.size() != channels.size() || maxRangeSize > kMaxRangeSize
                || maxRangeSize < rangeSize || maxRangeSize % rangeSize != 0
                || ((maxRangeSize / rangeSize) & (maxRangeSize / rangeSize - 1)) != 0)) {
            return false;
        }
        for (int c = 0; c < channelCount(); ++c) {
            const std::size_t expected = expectedBlocksForChannel(c);
            if (expected == 0) {
                return false;
            }
            if (partition == PartitionMode::Uniform) {
                if (channels[c].size() != expected) {
                    return false;
                }
            } else if (channels[c].empty() || channels[c].size() > expected
                || blockLevels[c].size() != channels[c].size()) {
                return false;
            }
        }
        return true;
    }

    // O(totalBlocks) check that the levels of a quadtree image tile every plane and
    // that all domains fit. Requires a valid header.
    [[nodiscard]] bool hasValidPartition() const noexcept;

    // Full O(totalBlocks) check including domain coordinates, symmetry, and finite floats.
    [[nodiscard]] bool hasValidShape() const noexcept {
        if (!hasValidHeader() || (partition == PartitionMode::Quadtree && !hasValidPartition())) {
            return false;
        }
        for (int c = 0; c < channelCount(); ++c) {
            const int maxDomainX = planeWidth(c) - domainSize;
            const int maxDomainY = planeHeight(c) - domainSize;
            for (const auto& t : channels[c]) {
                if (static_cast<int>(t.domainX) > maxDomainX
                    || static_cast<int>(t.domainY) > maxDomainY
                    || t.symmetry >= 8
                    || !std::isfinite(t.scale)
                    || !std::isfinite(t.offset)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Lightweight emptiness check suitable for frequent UI state updates.
    [[nodiscard]] bool empty() const noexcept {
        return !hasValidHeader();
    }
};

} // namespace fic
