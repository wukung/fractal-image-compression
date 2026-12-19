#pragma once

#include <cstdint>
#include <vector>

namespace fic {

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels; // Row-major grayscale intensities in [0, 255]

    [[nodiscard]] bool empty() const noexcept {
        return width <= 0 || height <= 0 || pixels.empty();
    }

    [[nodiscard]] float at(int x, int y) const noexcept {
        return pixels[static_cast<std::size_t>(y) * width + x];
    }

    float& at(int x, int y) noexcept {
        return pixels[static_cast<std::size_t>(y) * width + x];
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

struct CompressedImage {
    int width = 0;            // Cropped to a multiple of rangeSize
    int height = 0;
    int rangeSize = 4;
    int domainSize = 8;
    int domainStep = 4;
    std::vector<BlockTransform> transforms;

    [[nodiscard]] int gridWidth() const noexcept {
        return rangeSize > 0 ? width / rangeSize : 0;
    }

    [[nodiscard]] int gridHeight() const noexcept {
        return rangeSize > 0 ? height / rangeSize : 0;
    }
};

} // namespace fic
