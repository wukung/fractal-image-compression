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

struct CompressionParams {
    int rangeSize = 4;        // Range block side length (e.g., 4 or 8)
    int domainStep = 4;       // Sliding step in pixels when sampling domain blocks
    float maxScale = 0.99f;   // Contrast scale clamp for contractive mapping
    int threads = 0;          // 0 = auto-detect hardware concurrency
};

struct BlockTransform {
    std::uint16_t domainX = 0;
    std::uint16_t domainY = 0;
    std::uint8_t symmetry = 0; // Dihedral group D4 index [0..7]
    float scale = 0.0f;        // Contrast factor (s)
    float offset = 0.0f;       // Brightness offset (o)
};

// Compressed representation for 1 (grayscale) or 3 (RGB) planar channels.
struct CompressedImage {
    int width = 0;            // Cropped to a multiple of rangeSize
    int height = 0;
    int rangeSize = 4;
    int domainSize = 8;
    int domainStep = 4;
    std::vector<std::vector<BlockTransform>> channels;

    [[nodiscard]] int channelCount() const noexcept {
        return static_cast<int>(channels.size());
    }

    [[nodiscard]] int gridWidth() const noexcept {
        return rangeSize > 0 ? width / rangeSize : 0;
    }

    [[nodiscard]] int gridHeight() const noexcept {
        return rangeSize > 0 ? height / rangeSize : 0;
    }

    [[nodiscard]] std::size_t expectedBlocksPerChannel() const noexcept {
        return static_cast<std::size_t>(gridWidth()) * static_cast<std::size_t>(gridHeight());
    }

    [[nodiscard]] std::size_t totalBlocks() const noexcept {
        std::size_t total = 0;
        for (const auto& ch : channels) {
            total += ch.size();
        }
        return total;
    }

    // Lightweight O(channels) check of metadata and block counts.
    [[nodiscard]] bool hasValidHeader() const noexcept {
        const int count = channelCount();
        if (count != 1 && count != 3) {
            return false;
        }
        if (rangeSize < 2 || rangeSize > std::numeric_limits<int>::max() / 2 || domainStep <= 0) {
            return false;
        }
        if (domainSize != rangeSize * 2) {
            return false;
        }
        if (width < domainSize || height < domainSize) {
            return false;
        }
        if ((width % rangeSize) != 0 || (height % rangeSize) != 0) {
            return false;
        }
        const std::size_t expected = expectedBlocksPerChannel();
        if (expected == 0) {
            return false;
        }
        for (const auto& ch : channels) {
            if (ch.size() != expected) {
                return false;
            }
        }
        return true;
    }

    // Full O(totalBlocks) check including domain coordinates, symmetry, and finite floats.
    [[nodiscard]] bool hasValidShape() const noexcept {
        if (!hasValidHeader()) {
            return false;
        }
        const int maxDomainX = width - domainSize;
        const int maxDomainY = height - domainSize;
        for (const auto& ch : channels) {
            for (const auto& t : ch) {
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
