#include "core/BlockOps.h"
#include "core/Codec.h"
#include "core/ColorConvert.h"
#include "core/Deblock.h"
#include "core/Parallel.h"
#include "core/Quadtree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace fic {
namespace {

// Every symmetry is linear in (x, y), so its output offsets are an origin plus fixed
// steps in x and y.
struct Placement {
    std::ptrdiff_t origin;
    std::ptrdiff_t stepX;
    std::ptrdiff_t stepY;
};

std::array<Placement, 8> buildPlacements(int size, int stride) noexcept {
    std::array<Placement, 8> placements{};
    const auto offsetOf = [&](int sym, int x, int y) {
        int ox = 0;
        int oy = 0;
        detail::applySymmetry(sym, x, y, size, ox, oy);
        return static_cast<std::ptrdiff_t>(oy) * stride + ox;
    };
    for (int sym = 0; sym < 8; ++sym) {
        const std::ptrdiff_t origin = offsetOf(sym, 0, 0);
        placements[sym] = {origin, offsetOf(sym, 1, 0) - origin, offsetOf(sym, 0, 1) - origin};
    }
    return placements;
}

void decodeBlock(
    const GrayImage& current, GrayImage& next, const BlockTransform& t, const detail::RangeBlock& block,
    const Placement& place) noexcept {
    const int r = block.size;
    float* dst = next.pixels.data() + static_cast<std::size_t>(block.y) * next.width + block.x + place.origin;
    for (int y = 0; y < r; ++y) {
        const float* s0 = current.pixels.data()
            + static_cast<std::size_t>(t.domainY + y * 2) * current.width + t.domainX;
        const float* s1 = s0 + current.width;
        for (int x = 0; x < r; ++x) {
            const float avg = 0.25f * (s0[x * 2] + s0[x * 2 + 1] + s1[x * 2] + s1[x * 2 + 1]);
            dst[y * place.stepY + x * place.stepX] = std::clamp(t.scale * avg + t.offset, 0.0f, 255.0f);
        }
    }
}

double computePlaneMse(const GrayImage& original, const GrayImage& reconstructed, int w, int h) {
    // Summing whole rows in order keeps the result independent of the thread count.
    std::vector<double> rowSse(h);
    detail::parallelRows(h, w, 0, [&](int yBegin, int yEnd) {
        for (int y = yBegin; y < yEnd; ++y) {
            double sse = 0.0;
            for (int x = 0; x < w; ++x) {
                const double diff = static_cast<double>(original.at(x, y)) - static_cast<double>(reconstructed.at(x, y));
                sse += diff * diff;
            }
            rowSse[y] = sse;
        }
    });
    double sse = 0.0;
    for (double v : rowSse) {
        sse += v;
    }
    return sse / (static_cast<double>(w) * h);
}

} // namespace

Decoder::Decoder(const CompressedImage& compressed, int threads, PostFilter postFilter)
    : m_postFilter(postFilter)
    , m_threads(threads)
    , m_valid(compressed.hasValidShape()) {
    if (m_valid) {
        try {
            m_compressed = compressed;
            if (m_compressed.partition == PartitionMode::Quadtree) {
                m_blocks.resize(m_compressed.channels.size());
                for (int c = 0; c < m_compressed.channelCount(); ++c) {
                    m_blocks[c].reserve(m_compressed.channels[c].size());
                    detail::walkBlockLevels(
                        detail::planeGeometry(m_compressed, c), m_compressed.blockLevels[c],
                        [&](std::size_t, int x, int y, int level) {
                            m_blocks[c].push_back({x, y, m_compressed.rangeSize << level});
                            return true;
                        });
                }
            }
            reset();
        } catch (const std::bad_alloc&) {
            m_valid = false;
            m_currentPlanes.clear();
            m_nextPlanes.clear();
        }
    }
}

detail::RangeBlock Decoder::blockAt(int channel, int index) const noexcept {
    if (!m_blocks.empty()) {
        return m_blocks[channel][static_cast<std::size_t>(index)];
    }
    const int gridWidth = m_compressed.gridWidth(channel);
    const int r = m_compressed.rangeSize;
    return {index % gridWidth * r, index / gridWidth * r, r};
}

void Decoder::reset() {
    m_iteration = 0;
    if (!m_valid) {
        m_currentPlanes.clear();
        m_nextPlanes.clear();
        return;
    }

    const int numChannels = m_compressed.channelCount();
    m_currentPlanes.resize(numChannels);
    m_nextPlanes.resize(numChannels);
    for (int c = 0; c < numChannels; ++c) {
        const int pw = m_compressed.planeWidth(c);
        const int ph = m_compressed.planeHeight(c);
        const std::size_t count = static_cast<std::size_t>(pw) * ph;
        m_currentPlanes[c].width = pw;
        m_currentPlanes[c].height = ph;
        m_currentPlanes[c].pixels.assign(count, 128.0f);
        m_nextPlanes[c].width = pw;
        m_nextPlanes[c].height = ph;
        m_nextPlanes[c].pixels.assign(count, 0.0f);
    }
}

bool Decoder::stepOne() {
    if (!m_valid) {
        return false;
    }

    const int numChannels = m_compressed.channelCount();
    for (int c = 0; c < numChannels; ++c) {
        const GrayImage& current = m_currentPlanes[c];
        GrayImage& next = m_nextPlanes[c];
        const std::vector<BlockTransform>& transforms = m_compressed.channels[c];

        // Indexed by log2(size / rangeSize)
        std::array<std::array<Placement, 8>, 8> placements{};
        const int maxLevel = detail::planeGeometry(m_compressed, c).maxLevel;
        for (int level = 0; level <= maxLevel; ++level) {
            placements[level] = buildPlacements(m_compressed.rangeSize << level, next.width);
        }

        // Blocks only read `current` and write their own range in `next`, so they are
        // independent and the result does not depend on the thread count.
        const std::size_t pixelsPerBlock = current.pixels.size() / transforms.size();
        detail::parallelRows(static_cast<int>(transforms.size()), pixelsPerBlock, m_threads, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                const BlockTransform& t = transforms[static_cast<std::size_t>(i)];
                const int level = m_blocks.empty() ? 0 : m_compressed.blockLevels[c][static_cast<std::size_t>(i)];
                decodeBlock(current, next, t, blockAt(c, i), placements[level][t.symmetry & 7]);
            }
        });
        m_currentPlanes[c].pixels.swap(m_nextPlanes[c].pixels);
    }
    ++m_iteration;
    return true;
}

Image Decoder::currentImage() const {
    Image result;
    currentImage(result);
    return result;
}

void Decoder::currentImage(Image& out) const {
    if (!m_valid) {
        out.channels.clear();
        return;
    }
    try {
        const bool isYCbCr = m_compressed.colorSpace == ColorSpace::YCbCr420;
        std::vector<GrayImage> filtered;
        if (m_postFilter == PostFilter::Deblock) {
            filtered = m_currentPlanes;
            for (int c = 0; c < m_compressed.channelCount(); ++c) {
                detail::deblockPlane(
                    filtered[c], static_cast<int>(m_compressed.channels[c].size()),
                    [this, c](int index) { return blockAt(c, index); }, m_compressed.rangeSize, m_threads);
            }
        }
        const std::vector<GrayImage>& planes = filtered.empty() ? m_currentPlanes : filtered;
        if (isYCbCr) {
            detail::yCbCr420ToRgb(planes[0], planes[1], planes[2], m_threads, out);
        } else if (!filtered.empty()) {
            out.channels = std::move(filtered);
        } else {
            out.channels = planes;
        }
    } catch (const std::bad_alloc&) {
        out.channels.clear();
    }
}

Image decode(const CompressedImage& compressed, int iterations, int threads, PostFilter postFilter) {
    Decoder decoder(compressed, threads, postFilter);
    if (!decoder.isValid()) {
        return {};
    }
    const int iters = std::max(1, iterations);
    for (int iter = 0; iter < iters; ++iter) {
        decoder.stepOne();
    }
    return decoder.currentImage();
}

double computePsnr(const Image& original, const Image& reconstructed) {
    if (!original.hasValidShape() || !reconstructed.hasValidShape()) {
        return 0.0;
    }
    if (original.channelCount() != reconstructed.channelCount()) {
        return 0.0;
    }

    const int w = std::min(original.width(), reconstructed.width());
    const int h = std::min(original.height(), reconstructed.height());
    if (w <= 0 || h <= 0) {
        return 0.0;
    }

    const int numChannels = original.channelCount();
    double mseSum = 0.0;
    for (int ch = 0; ch < numChannels; ++ch) {
        mseSum += computePlaneMse(original.channels[ch], reconstructed.channels[ch], w, h);
    }

    const double mse = mseSum / static_cast<double>(numChannels);
    if (mse <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

} // namespace fic
