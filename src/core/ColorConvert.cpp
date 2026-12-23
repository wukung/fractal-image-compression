#include "core/ColorConvert.h"

#include "core/Parallel.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace fic::detail {
namespace {

// Bilinear sampling position in a half-resolution chroma row or column.
struct ChromaTap {
    int i0;
    int i1;
    float t;
};

std::vector<ChromaTap> buildChromaTaps(int lumaSize, int chromaSize) {
    std::vector<ChromaTap> taps(lumaSize);
    for (int i = 0; i < lumaSize; ++i) {
        const float f = std::clamp(0.5f * (static_cast<float>(i) + 0.5f) - 0.5f, 0.0f, static_cast<float>(chromaSize - 1));
        const int i0 = static_cast<int>(f);
        taps[i] = {i0, std::min(i0 + 1, chromaSize - 1), f - static_cast<float>(i0)};
    }
    return taps;
}

} // namespace

void rgbToYCbCr420(const Image& rgb, int w, int h, GrayImage& outY, GrayImage& outCb, GrayImage& outCr) {
    const int cw = w / 2;
    const int ch = h / 2;

    outY.width = w;
    outY.height = h;
    outY.pixels.resize(static_cast<std::size_t>(w) * h);

    outCb.width = cw;
    outCb.height = ch;
    outCb.pixels.resize(static_cast<std::size_t>(cw) * ch);

    outCr.width = cw;
    outCr.height = ch;
    outCr.pixels.resize(static_cast<std::size_t>(cw) * ch);

    const GrayImage& rPlane = rgb.channels[0];
    const GrayImage& gPlane = rgb.channels[1];
    const GrayImage& bPlane = rgb.channels[2];

    for (int cy = 0; cy < ch; ++cy) {
        const int y0 = cy * 2;
        const int y1 = y0 + 1;
        for (int cx = 0; cx < cw; ++cx) {
            const int x0 = cx * 2;
            const int x1 = x0 + 1;

            float cbSum = 0.0f;
            float crSum = 0.0f;
            const int xs[2] = {x0, x1};
            const int ys[2] = {y0, y1};
            for (int sy : ys) {
                for (int sx : xs) {
                    const float r = rPlane.at(sx, sy);
                    const float g = gPlane.at(sx, sy);
                    const float b = bPlane.at(sx, sy);
                    outY.at(sx, sy) = std::clamp(0.299f * r + 0.587f * g + 0.114f * b, 0.0f, 255.0f);
                    cbSum += -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
                    crSum += 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
                }
            }
            outCb.at(cx, cy) = std::clamp(0.25f * cbSum, 0.0f, 255.0f);
            outCr.at(cx, cy) = std::clamp(0.25f * crSum, 0.0f, 255.0f);
        }
    }
}

void yCbCr420ToRgb(
    const GrayImage& yPlane, const GrayImage& cbPlane, const GrayImage& crPlane, int threads, Image& rgb) {
    const int w = yPlane.width;
    const int h = yPlane.height;

    rgb.channels.resize(3);
    for (GrayImage& plane : rgb.channels) {
        plane.width = w;
        plane.height = h;
        plane.pixels.resize(static_cast<std::size_t>(w) * h);
    }

    const std::vector<ChromaTap> tapsX = buildChromaTaps(w, cbPlane.width);
    const std::vector<ChromaTap> tapsY = buildChromaTaps(h, cbPlane.height);
    parallelRows(h, w, threads, [&](int yBegin, int yEnd) {
        for (int y = yBegin; y < yEnd; ++y) {
            const ChromaTap ty = tapsY[y];
            const std::size_t row = static_cast<std::size_t>(y) * w;
            const auto sample = [&](const GrayImage& chroma, const ChromaTap& tx) {
                const float* row0 = chroma.pixels.data() + static_cast<std::size_t>(ty.i0) * chroma.width;
                const float* row1 = chroma.pixels.data() + static_cast<std::size_t>(ty.i1) * chroma.width;
                const float top = row0[tx.i0] * (1.0f - tx.t) + row0[tx.i1] * tx.t;
                const float bot = row1[tx.i0] * (1.0f - tx.t) + row1[tx.i1] * tx.t;
                return top * (1.0f - ty.t) + bot * ty.t;
            };
            const float* luma = yPlane.pixels.data() + row;
            float* r = rgb.channels[0].pixels.data() + row;
            float* g = rgb.channels[1].pixels.data() + row;
            float* b = rgb.channels[2].pixels.data() + row;
            for (int x = 0; x < w; ++x) {
                const float cb = sample(cbPlane, tapsX[x]) - 128.0f;
                const float cr = sample(crPlane, tapsX[x]) - 128.0f;
                r[x] = std::clamp(luma[x] + 1.402f * cr, 0.0f, 255.0f);
                g[x] = std::clamp(luma[x] - 0.344136f * cb - 0.714136f * cr, 0.0f, 255.0f);
                b[x] = std::clamp(luma[x] + 1.772f * cb, 0.0f, 255.0f);
            }
        }
    });
}

} // namespace fic::detail
