#pragma once

#include "core/Parallel.h"
#include "core/Types.h"

#include <QImage>

#include <algorithm>
#include <limits>

namespace fic::qt {

enum class ColorMode {
    Rgb,
    Grayscale,
};

inline uchar toByte(float v) noexcept {
    // Branch-free so row loops can be vectorized. NaN and infinities map to 0;
    // halves round up, like std::lround.
    constexpr float kMax = std::numeric_limits<float>::max();
    const float finite = (v >= -kMax && v <= kMax) ? v : 0.0f;
    const float clamped = std::clamp(finite, 0.0f, 255.0f);
    const int whole = static_cast<int>(clamped);
    return static_cast<uchar>(whole + (clamped - static_cast<float>(whole) >= 0.5f ? 1 : 0));
}

inline Image toImage(const QImage& input, ColorMode mode) {
    Image out;
    if (input.isNull()) {
        return out;
    }

    if (mode == ColorMode::Grayscale) {
        const QImage gray = (input.format() == QImage::Format_Grayscale8)
            ? input
            : input.convertToFormat(QImage::Format_Grayscale8);
        GrayImage plane;
        plane.width = gray.width();
        plane.height = gray.height();
        plane.pixels.resize(static_cast<std::size_t>(plane.width) * plane.height);
        for (int y = 0; y < plane.height; ++y) {
            const uchar* line = gray.constScanLine(y);
            for (int x = 0; x < plane.width; ++x) {
                plane.at(x, y) = static_cast<float>(line[x]);
            }
        }
        out.channels.push_back(std::move(plane));
        return out;
    }

    const QImage rgb = (input.format() == QImage::Format_RGB888)
        ? input
        : input.convertToFormat(QImage::Format_RGB888);
    const int w = rgb.width();
    const int h = rgb.height();
    out.channels.resize(3);
    for (int ch = 0; ch < 3; ++ch) {
        out.channels[ch].width = w;
        out.channels[ch].height = h;
        out.channels[ch].pixels.resize(static_cast<std::size_t>(w) * h);
    }

    for (int y = 0; y < h; ++y) {
        const uchar* line = rgb.constScanLine(y);
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            out.channels[0].pixels[idx] = static_cast<float>(line[x * 3 + 0]);
            out.channels[1].pixels[idx] = static_cast<float>(line[x * 3 + 1]);
            out.channels[2].pixels[idx] = static_cast<float>(line[x * 3 + 2]);
        }
    }
    return out;
}

// Strictly accepts 1-channel (grayscale) or 3-channel (planar RGB) images.
// Returns a null QImage for other input or if Qt cannot allocate the pixels.
inline QImage toQImage(const Image& image) {
    if (!image.hasValidShape()) {
        return {};
    }

    const int w = image.width();
    const int h = image.height();

    if (image.channelCount() == 1) {
        const GrayImage& gray = image.channels[0];
        QImage out(w, h, QImage::Format_Grayscale8);
        if (out.isNull()) {
            return out;
        }
        // bits() detaches, so take the pointer once before starting threads.
        uchar* const bits = out.bits();
        const qsizetype stride = out.bytesPerLine();
        detail::parallelRows(h, w, 0, [&](int yBegin, int yEnd) {
            for (int y = yBegin; y < yEnd; ++y) {
                uchar* line = bits + y * stride;
                const float* src = gray.pixels.data() + static_cast<std::size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    line[x] = toByte(src[x]);
                }
            }
        });
        return out;
    }

    if (image.channelCount() == 3) {
        QImage out(w, h, QImage::Format_RGB888);
        if (out.isNull()) {
            return out;
        }
        uchar* const bits = out.bits();
        const qsizetype stride = out.bytesPerLine();
        detail::parallelRows(h, w, 0, [&](int yBegin, int yEnd) {
            for (int y = yBegin; y < yEnd; ++y) {
                uchar* line = bits + y * stride;
                const std::size_t row = static_cast<std::size_t>(y) * w;
                const float* r = image.channels[0].pixels.data() + row;
                const float* g = image.channels[1].pixels.data() + row;
                const float* b = image.channels[2].pixels.data() + row;
                for (int x = 0; x < w; ++x) {
                    line[x * 3 + 0] = toByte(r[x]);
                    line[x * 3 + 1] = toByte(g[x]);
                    line[x * 3 + 2] = toByte(b[x]);
                }
            }
        });
        return out;
    }

    return {};
}

} // namespace fic::qt
