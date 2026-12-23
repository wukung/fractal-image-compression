#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

// Scale and offset quantization shared by the .fic format and the quadtree encoder.
namespace fic::detail {

inline constexpr int kSymBits = 3;
inline constexpr int kScaleBits = 6; // 63 symmetric levels in [-0.99, +0.99]
inline constexpr int kScaleMaxIndex = 62;
inline constexpr std::uint32_t kScaleZeroIndex = kScaleMaxIndex / 2; // Exactly 0.0
inline constexpr float kScaleQuantRange = 0.99f;
inline constexpr int kOffsetBits = 8;
inline constexpr int kOffsetMaxIndex = 255;

// Maps [low, high] to indices 0 .. maxIndex.
inline std::uint32_t quantizeLinear(float value, float low, float high, int maxIndex) noexcept {
    const float norm = (std::clamp(value, low, high) - low) / (high - low);
    return static_cast<std::uint32_t>(
        std::clamp(std::lround(norm * static_cast<float>(maxIndex)), 0L, static_cast<long>(maxIndex)));
}

inline std::uint32_t quantizeScale(float scale) noexcept {
    return std::isfinite(scale)
        ? quantizeLinear(scale, -kScaleQuantRange, kScaleQuantRange, kScaleMaxIndex)
        : kScaleZeroIndex;
}

inline float dequantizeScale(std::uint32_t q) noexcept {
    q = std::min(q, static_cast<std::uint32_t>(kScaleMaxIndex));
    if (q == kScaleZeroIndex) {
        return 0.0f;
    }
    return -kScaleQuantRange + static_cast<float>(q) * (2.0f * kScaleQuantRange / static_cast<float>(kScaleMaxIndex));
}

// .fic v5 offsets. With pixels in [0, 255], a given scale only allows offsets in
// [-255 s, 255] (s >= 0) or [0, 255 - 255 s] (s < 0), so the 256 levels cover just
// that interval. `scale` must be a dequantized scale.
inline float adaptiveOffsetLow(float scale) noexcept { return scale > 0.0f ? -255.0f * scale : 0.0f; }
inline float adaptiveOffsetHigh(float scale) noexcept { return scale < 0.0f ? 255.0f - 255.0f * scale : 255.0f; }

inline std::uint32_t quantizeAdaptiveOffset(float offset, float scale) noexcept {
    return std::isfinite(offset)
        ? quantizeLinear(offset, adaptiveOffsetLow(scale), adaptiveOffsetHigh(scale), kOffsetMaxIndex)
        : 0u;
}

inline float dequantizeAdaptiveOffset(std::uint32_t q, float scale) noexcept {
    const float low = adaptiveOffsetLow(scale);
    return low + static_cast<float>(q) * ((adaptiveOffsetHigh(scale) - low) / static_cast<float>(kOffsetMaxIndex));
}

} // namespace fic::detail
