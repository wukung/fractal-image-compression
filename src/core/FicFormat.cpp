#include "core/Codec.h"
#include "core/Quadtree.h"
#include "core/Quantizer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// Reads and writes .fic files.
namespace fic {
namespace {

using detail::kOffsetBits;
using detail::kOffsetMaxIndex;
using detail::kScaleBits;
using detail::kScaleMaxIndex;
using detail::kScaleQuantRange;
using detail::kSymBits;
using detail::dequantizeScale;
using detail::quantizeScale;

constexpr char kMagic[4] = {'F', 'I', 'C', '1'};

std::filesystem::path pathFromUtf8(const std::string& utf8Path) {
    const auto* ptr = reinterpret_cast<const char8_t*>(utf8Path.data());
    return std::filesystem::path(std::u8string(ptr, ptr + utf8Path.size()));
}
constexpr std::uint32_t kFormatVersionV1 = 1;
constexpr std::uint32_t kFormatVersionV2 = 2;
constexpr std::uint32_t kFormatVersionV3 = 3;
constexpr std::uint32_t kFormatVersionV4 = 4; // Quantized bit-packed transforms
constexpr std::uint32_t kFormatVersionV5 = 5; // Quadtree partition, constant blocks without domain
constexpr std::size_t kTransformSerializedBytes =
    sizeof(std::uint16_t) * 2 + sizeof(std::uint8_t) + sizeof(float) * 2;
// .fic v4 offsets: 256 levels in [-255.0, +510.0]
constexpr float kOffsetQuantMin = -255.0f;
constexpr float kOffsetQuantMax = 510.0f;

int bitWidthForMax(std::uint32_t maxVal) noexcept {
    int bits = 0;
    while (maxVal > 0) {
        ++bits;
        maxVal >>= 1;
    }
    return bits;
}

class BitWriter {
public:
    void writeBits(int valueBits, int bits) {
        if (bits <= 0 || bits > 32) {
            return;
        }
        const std::uint32_t value = static_cast<std::uint32_t>(valueBits);
        for (int i = 0; i < bits; ++i) {
            const std::uint8_t bit = static_cast<std::uint8_t>((value >> i) & 1u);
            m_current |= static_cast<std::uint8_t>(bit << m_bitPos);
            ++m_bitPos;
            if (m_bitPos == 8) {
                m_bytes.push_back(m_current);
                m_current = 0;
                m_bitPos = 0;
            }
        }
    }

    std::vector<std::uint8_t> finish() {
        if (m_bitPos > 0) {
            m_bytes.push_back(m_current);
            m_current = 0;
            m_bitPos = 0;
        }
        return std::move(m_bytes);
    }

private:
    std::vector<std::uint8_t> m_bytes;
    std::uint8_t m_current = 0;
    int m_bitPos = 0;
};

class BitReader {
public:
    explicit BitReader(const std::vector<std::uint8_t>& bytes)
        : m_bytes(bytes) {}

    bool readBits(int bits, std::uint32_t& out) noexcept {
        if (bits < 0 || bits > 32) {
            return false;
        }
        std::uint32_t value = 0;
        for (int i = 0; i < bits; ++i) {
            if (m_bytePos >= m_bytes.size()) {
                return false;
            }
            const std::uint32_t bit = (m_bytes[m_bytePos] >> m_bitPos) & 1u;
            value |= (bit << i);
            ++m_bitPos;
            if (m_bitPos == 8) {
                ++m_bytePos;
                m_bitPos = 0;
            }
        }
        out = value;
        return true;
    }

private:
    const std::vector<std::uint8_t>& m_bytes;
    std::size_t m_bytePos = 0;
    int m_bitPos = 0;
};

std::uint32_t quantizeOffset(float offset) noexcept {
    if (!std::isfinite(offset)) {
        return 0;
    }
    const float clamped = std::clamp(offset, kOffsetQuantMin, kOffsetQuantMax);
    const float norm = (clamped - kOffsetQuantMin) / (kOffsetQuantMax - kOffsetQuantMin);
    return static_cast<std::uint32_t>(std::clamp(std::lround(norm * kOffsetMaxIndex), 0L, static_cast<long>(kOffsetMaxIndex)));
}

float dequantizeOffset(std::uint32_t q) noexcept {
    return kOffsetQuantMin + static_cast<float>(q) * ((kOffsetQuantMax - kOffsetQuantMin) / static_cast<float>(kOffsetMaxIndex));
}

std::optional<std::size_t> computeV4PayloadBytes(const CompressedImage& data) noexcept {
    constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t totalBits = 0;
    for (int c = 0; c < data.channelCount(); ++c) {
        const int maxDx = data.planeWidth(c) - data.domainSize;
        const int maxDy = data.planeHeight(c) - data.domainSize;
        if (maxDx < 0 || maxDy < 0
            || maxDx > static_cast<int>(std::numeric_limits<std::uint16_t>::max())
            || maxDy > static_cast<int>(std::numeric_limits<std::uint16_t>::max())) {
            return std::nullopt;
        }
        const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / data.domainStep));
        const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / data.domainStep));
        const std::uint64_t bitsPerBlock = static_cast<std::uint64_t>(bitsX + bitsY + kSymBits + kScaleBits + kOffsetBits);
        const std::uint64_t gw = static_cast<std::uint64_t>(data.gridWidth(c));
        const std::uint64_t gh = static_cast<std::uint64_t>(data.gridHeight(c));
        if (gw == 0 || gh == 0 || gw > kMaxU64 / gh) {
            return std::nullopt;
        }
        const std::uint64_t blocks = gw * gh;
        if (blocks > kMaxU64 / bitsPerBlock) {
            return std::nullopt;
        }
        const std::uint64_t chBits = blocks * bitsPerBlock;
        if (totalBits > kMaxU64 - chBits) {
            return std::nullopt;
        }
        totalBits += chBits;
    }

    const std::uint64_t payloadBytes = (totalBits / 8u) + ((totalBits % 8u) != 0u ? 1u : 0u);
    if (payloadBytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(payloadBytes);
}

bool canEncodeAsV4(const CompressedImage& data) noexcept {
    if (!data.hasValidHeader() || data.partition != PartitionMode::Uniform) {
        return false;
    }
    for (int c = 0; c < data.channelCount(); ++c) {
        for (const auto& t : data.channels[c]) {
            if ((t.domainX % data.domainStep) != 0
                || (t.domainY % data.domainStep) != 0
                || !std::isfinite(t.scale)
                || std::fabs(t.scale) > kScaleQuantRange
                || !std::isfinite(t.offset)
                || t.offset < kOffsetQuantMin
                || t.offset > kOffsetQuantMax) {
                return false;
            }
        }
    }
    return true;
}

// Bits of a v5 domain coordinate for blocks of side `size`.
int domainIndexBits(int planeSize, int size, int step) noexcept {
    return bitWidthForMax(static_cast<std::uint32_t>((planeSize - size * 2) / step));
}

struct BitCounter {
    std::uint64_t bits = 0;
    void writeBits(int, int count) noexcept { bits += static_cast<std::uint64_t>(count); }
};

// Writes the v5 bitstream of every channel to `sink`. Each cell that may stay whole
// has a bit telling whether it splits. A block is its scale, then its domain and
// symmetry unless the scale is 0, then its offset. Returns false if some transform
// cannot be represented. Requires valid block levels.
template <typename Sink>
bool writeV5Payload(const CompressedImage& data, Sink& sink) {
    for (int c = 0; c < data.channelCount(); ++c) {
        const detail::PlaneGeometry g = detail::planeGeometry(data, c);
        const auto& levels = data.blockLevels[c];
        std::size_t next = 0;
        const bool ok = detail::walkQuadtree(
            g,
            [&](int, int, int level, bool& valid) {
                valid = next < levels.size();
                const bool splits = valid && levels[next] < level;
                sink.writeBits(splits ? 1 : 0, 1);
                return splits;
            },
            [&](int, int, int level) {
                if (next >= levels.size()) {
                    return false;
                }
                const BlockTransform& t = data.channels[c][next++];
                const int size = g.rangeSize << level;
                const int step = detail::quadtreeDomainStep(data.domainStep, level);
                if (t.domainX % step != 0 || t.domainY % step != 0 || !(std::fabs(t.scale) <= kScaleQuantRange)
                    || !std::isfinite(t.offset)) {
                    return false;
                }
                const std::uint32_t qScale = quantizeScale(t.scale);
                sink.writeBits(static_cast<int>(qScale), kScaleBits);
                if (qScale != detail::kScaleZeroIndex) {
                    sink.writeBits(t.domainX / step, domainIndexBits(g.width, size, step));
                    sink.writeBits(t.domainY / step, domainIndexBits(g.height, size, step));
                    sink.writeBits(t.symmetry & 7, kSymBits);
                }
                sink.writeBits(
                    static_cast<int>(detail::quantizeAdaptiveOffset(t.offset, dequantizeScale(qScale))), kOffsetBits);
                return true;
            });
        if (!ok) {
            return false;
        }
    }
    return true;
}

// Reads what writeV5Payload wrote into data.channels and data.blockLevels.
bool readV5Payload(BitReader& in, CompressedImage& data) {
    for (int c = 0; c < data.channelCount(); ++c) {
        const detail::PlaneGeometry g = detail::planeGeometry(data, c);
        const bool ok = detail::walkQuadtree(
            g,
            [&](int, int, int, bool& valid) {
                std::uint32_t bit = 0;
                valid = in.readBits(1, bit);
                return bit != 0;
            },
            [&](int, int, int level) {
                const int size = g.rangeSize << level;
                const int step = detail::quadtreeDomainStep(data.domainStep, level);
                std::uint32_t qScale = 0, qx = 0, qy = 0, qSym = 0, qOffset = 0;
                if (!in.readBits(kScaleBits, qScale) || qScale > static_cast<std::uint32_t>(kScaleMaxIndex)) {
                    return false;
                }
                if (qScale != detail::kScaleZeroIndex
                    && (!in.readBits(domainIndexBits(g.width, size, step), qx)
                        || !in.readBits(domainIndexBits(g.height, size, step), qy)
                        || !in.readBits(kSymBits, qSym))) {
                    return false;
                }
                const std::uint64_t dx = std::uint64_t{qx} * static_cast<std::uint32_t>(step);
                const std::uint64_t dy = std::uint64_t{qy} * static_cast<std::uint32_t>(step);
                if (!in.readBits(kOffsetBits, qOffset)
                    || dx > static_cast<std::uint64_t>(g.width - size * 2)
                    || dy > static_cast<std::uint64_t>(g.height - size * 2)
                    || std::max(dx, dy) > std::numeric_limits<std::uint16_t>::max()) {
                    return false;
                }
                BlockTransform t;
                t.domainX = static_cast<std::uint16_t>(dx);
                t.domainY = static_cast<std::uint16_t>(dy);
                t.symmetry = static_cast<std::uint8_t>(qSym);
                t.scale = dequantizeScale(qScale);
                t.offset = detail::dequantizeAdaptiveOffset(qOffset, t.scale);
                data.channels[c].push_back(t);
                data.blockLevels[c].push_back(static_cast<std::uint8_t>(level));
                return true;
            });
        if (!ok) {
            return false;
        }
    }
    return true;
}

template <typename T>
bool writePod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return static_cast<bool>(out);
}

template <typename T>
bool readPod(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

bool writeTransforms(std::ostream& out, const std::vector<BlockTransform>& transforms) {
    for (const auto& t : transforms) {
        if (!writePod(out, t.domainX)
            || !writePod(out, t.domainY)
            || !writePod(out, t.symmetry)
            || !writePod(out, t.scale)
            || !writePod(out, t.offset)) {
            return false;
        }
    }
    return true;
}

bool readTransforms(
    std::istream& in,
    std::size_t expectedCount,
    int maxDomainX,
    int maxDomainY,
    std::vector<BlockTransform>& out) {

    std::uint32_t count = 0;
    if (!readPod(in, count) || static_cast<std::size_t>(count) != expectedCount) {
        return false;
    }

    // Verify enough payload bytes remain in the file before resizing.
    const std::streampos curPos = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streampos endPos = in.tellg();
    if (curPos < 0 || endPos < curPos) {
        return false;
    }
    in.seekg(curPos);

    const std::uint64_t remaining = static_cast<std::uint64_t>(endPos - curPos);
    const std::uint64_t maxCount = std::numeric_limits<std::uint64_t>::max() / kTransformSerializedBytes;
    if (expectedCount > maxCount
        || remaining < static_cast<std::uint64_t>(expectedCount) * kTransformSerializedBytes) {
        return false;
    }

    out.resize(count);
    for (auto& t : out) {
        if (!readPod(in, t.domainX)
            || !readPod(in, t.domainY)
            || !readPod(in, t.symmetry)
            || !readPod(in, t.scale)
            || !readPod(in, t.offset)) {
            return false;
        }
        if (static_cast<int>(t.domainX) > maxDomainX
            || static_cast<int>(t.domainY) > maxDomainY
            || t.symmetry >= 8
            || !std::isfinite(t.scale)
            || !std::isfinite(t.offset)) {
            return false;
        }
    }
    return true;
}

} // namespace

std::size_t serializedSizeBytes(const CompressedImage& data) noexcept {
    if (!data.hasValidHeader()) {
        return 0;
    }

    // Common header: magic (4) + version/width/height/range/domain/step (6 * 4 = 24)
    std::size_t bytes = sizeof(kMagic) + 6 * sizeof(std::uint32_t);
    if (data.partition == PartitionMode::Quadtree) {
        BitCounter counter;
        if (!writeV5Payload(data, counter)) {
            return 0;
        }
        // v5 adds colorSpace (1) + channelCount (4) + maxRangeSize (4) + bitstream
        return bytes + sizeof(std::uint8_t) + 2 * sizeof(std::uint32_t)
            + static_cast<std::size_t>((counter.bits + 7) / 8);
    }
    if (canEncodeAsV4(data)) {
        const auto payloadBytes = computeV4PayloadBytes(data);
        if (!payloadBytes.has_value()) {
            return 0;
        }
        // v4 adds colorSpace (1) + channelCount (4) + packed bitstream bytes
        bytes += sizeof(std::uint8_t) + sizeof(std::uint32_t) + *payloadBytes;
        return bytes;
    }

    const bool isSingleChannel = (data.channelCount() == 1);
    const bool isRgb = (data.channelCount() == 3 && data.colorSpace == ColorSpace::Rgb);
    if (isSingleChannel) {
        bytes += sizeof(std::uint32_t); // count
    } else if (isRgb) {
        bytes += sizeof(std::uint32_t) + static_cast<std::size_t>(data.channelCount()) * sizeof(std::uint32_t);
    } else {
        bytes += sizeof(std::uint8_t) + sizeof(std::uint32_t)
            + static_cast<std::size_t>(data.channelCount()) * sizeof(std::uint32_t);
    }
    bytes += data.totalBlocks() * kTransformSerializedBytes;
    return bytes;
}

bool saveCompressed(const CompressedImage& data, const std::string& path, std::string* errorOut) {
    if (!data.hasValidShape()) {
        if (errorOut) *errorOut = "Invalid compressed image data.";
        return false;
    }

    const bool useV5 = data.partition == PartitionMode::Quadtree;
    BitWriter v5Payload;
    if (useV5 && !writeV5Payload(data, v5Payload)) {
        if (errorOut) *errorOut = "Quadtree transforms cannot be represented in the .fic format.";
        return false;
    }

    std::ofstream out(pathFromUtf8(path), std::ios::binary);
    if (!out) {
        if (errorOut) *errorOut = "Failed to open file for writing: " + path;
        return false;
    }

    const auto width = static_cast<std::uint32_t>(data.width);
    const auto height = static_cast<std::uint32_t>(data.height);
    const auto rangeSize = static_cast<std::uint32_t>(data.rangeSize);
    const auto domainSize = static_cast<std::uint32_t>(data.domainSize);
    const auto domainStep = static_cast<std::uint32_t>(data.domainStep);
    const bool useV4 = canEncodeAsV4(data) && computeV4PayloadBytes(data).has_value();
    const bool isSingleChannel = (data.channelCount() == 1);
    const bool isRgb = (data.channelCount() == 3 && data.colorSpace == ColorSpace::Rgb);
    const std::uint32_t version = useV5
        ? kFormatVersionV5
        : useV4
        ? kFormatVersionV4
        : (isSingleChannel ? kFormatVersionV1 : (isRgb ? kFormatVersionV2 : kFormatVersionV3));

    out.write(kMagic, sizeof(kMagic));
    bool ok = writePod(out, version)
        && writePod(out, width)
        && writePod(out, height)
        && writePod(out, rangeSize)
        && writePod(out, domainSize)
        && writePod(out, domainStep);

    if (ok && useV5) {
        const std::vector<std::uint8_t> payload = v5Payload.finish();
        ok = writePod(out, static_cast<std::uint8_t>(data.colorSpace))
            && writePod(out, static_cast<std::uint32_t>(data.channelCount()))
            && writePod(out, static_cast<std::uint32_t>(data.maxRangeSize));
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        ok = ok && static_cast<bool>(out);
    } else if (ok && useV4) {
        const auto csByte = static_cast<std::uint8_t>(data.colorSpace);
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, csByte) && writePod(out, channelCount);
        if (ok) {
            BitWriter bw;
            for (int c = 0; c < data.channelCount(); ++c) {
                const int maxDx = data.planeWidth(c) - data.domainSize;
                const int maxDy = data.planeHeight(c) - data.domainSize;
                const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / data.domainStep));
                const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / data.domainStep));
                for (const auto& t : data.channels[c]) {
                    const auto qx = static_cast<std::uint32_t>(t.domainX / data.domainStep);
                    const auto qy = static_cast<std::uint32_t>(t.domainY / data.domainStep);
                    const auto qSym = static_cast<std::uint32_t>(t.symmetry & 7u);
                    const std::uint32_t qScale = quantizeScale(t.scale);
                    const std::uint32_t qOffset = quantizeOffset(t.offset);
                    bw.writeBits(qx, bitsX);
                    bw.writeBits(qy, bitsY);
                    bw.writeBits(qSym, kSymBits);
                    bw.writeBits(qScale, kScaleBits);
                    bw.writeBits(qOffset, kOffsetBits);
                }
            }
            const std::vector<std::uint8_t> payload = bw.finish();
            out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            ok = static_cast<bool>(out);
        }
    } else if (ok && isSingleChannel) {
        const auto count = static_cast<std::uint32_t>(data.channels[0].size());
        ok = writePod(out, count) && writeTransforms(out, data.channels[0]);
    } else if (ok && isRgb) {
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, channelCount);
        for (const auto& transforms : data.channels) {
            const auto count = static_cast<std::uint32_t>(transforms.size());
            ok = ok && writePod(out, count) && writeTransforms(out, transforms);
        }
    } else if (ok) {
        const auto csByte = static_cast<std::uint8_t>(data.colorSpace);
        const auto channelCount = static_cast<std::uint32_t>(data.channelCount());
        ok = writePod(out, csByte) && writePod(out, channelCount);
        for (const auto& transforms : data.channels) {
            const auto count = static_cast<std::uint32_t>(transforms.size());
            ok = ok && writePod(out, count) && writeTransforms(out, transforms);
        }
    }

    out.flush();
    ok = ok && !out.fail();
    out.close();
    ok = ok && !out.fail();

    if (!ok && errorOut) {
        *errorOut = "Write error while saving compressed file: " + path;
    }
    return ok;
}

bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut) {
    std::ifstream in(pathFromUtf8(path), std::ios::binary);
    if (!in) {
        if (errorOut) *errorOut = "Failed to open file for reading: " + path;
        return false;
    }

    char magic[4] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        if (errorOut) *errorOut = "Invalid .fic file header.";
        return false;
    }

    std::uint32_t version = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t rangeSize = 0;
    std::uint32_t domainSize = 0;
    std::uint32_t domainStep = 0;

    if (!readPod(in, version)
        || !readPod(in, width)
        || !readPod(in, height)
        || !readPod(in, rangeSize)
        || !readPod(in, domainSize)
        || !readPod(in, domainStep)) {
        if (errorOut) *errorOut = "Corrupted .fic file header.";
        return false;
    }

    // Validate uint32 header fields before casting to int or allocating decoder planes.
    constexpr std::uint32_t kMaxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (rangeSize < 2
        || !isWithinCodecLimits(width, height, rangeSize)
        || domainStep == 0
        || domainStep > kMaxInt
        || domainSize != rangeSize * 2
        || width < domainSize
        || height < domainSize
        || (width % rangeSize) != 0
        || (height % rangeSize) != 0) {
        if (errorOut) *errorOut = "Invalid .fic header geometry.";
        return false;
    }

    CompressedImage loaded;
    loaded.width = static_cast<int>(width);
    loaded.height = static_cast<int>(height);
    loaded.rangeSize = static_cast<int>(rangeSize);
    loaded.domainSize = static_cast<int>(domainSize);
    loaded.domainStep = static_cast<int>(domainStep);

    bool ok = false;
    if (version == kFormatVersionV1) {
        loaded.colorSpace = ColorSpace::Grayscale;
        const std::size_t expectedCount = loaded.expectedBlocksForChannel(0);
        const int maxDomainX = loaded.planeWidth(0) - loaded.domainSize;
        const int maxDomainY = loaded.planeHeight(0) - loaded.domainSize;
        std::vector<BlockTransform> transforms;
        ok = readTransforms(in, expectedCount, maxDomainX, maxDomainY, transforms);
        if (ok) {
            loaded.channels.push_back(std::move(transforms));
        }
    } else if (version == kFormatVersionV2 || version == kFormatVersionV3 || version == kFormatVersionV4
        || version == kFormatVersionV5) {
        std::uint32_t channelCount = 0;
        if (version == kFormatVersionV2) {
            ok = readPod(in, channelCount) && (channelCount == 1 || channelCount == 3);
            loaded.colorSpace = (channelCount == 1) ? ColorSpace::Grayscale : ColorSpace::Rgb;
        } else {
            std::uint8_t csByte = 0;
            ok = readPod(in, csByte) && csByte <= static_cast<std::uint8_t>(ColorSpace::YCbCr420);
            if (ok) {
                loaded.colorSpace = static_cast<ColorSpace>(csByte);
                ok = readPod(in, channelCount)
                    && ((loaded.colorSpace == ColorSpace::Grayscale && channelCount == 1)
                        || ((loaded.colorSpace == ColorSpace::Rgb || loaded.colorSpace == ColorSpace::YCbCr420)
                            && channelCount == 3));
            }
        }

        if (ok && loaded.colorSpace == ColorSpace::YCbCr420) {
            if (loaded.width < loaded.domainSize * 2
                || loaded.height < loaded.domainSize * 2
                || (loaded.width % (loaded.rangeSize * 2)) != 0
                || (loaded.height % (loaded.rangeSize * 2)) != 0) {
                if (errorOut) *errorOut = "Invalid YCbCr 4:2:0 .fic header geometry.";
                return false;
            }
        }

        if (ok && version == kFormatVersionV5) {
            std::uint32_t maxRangeSize = 0;
            ok = readPod(in, maxRangeSize) && maxRangeSize <= static_cast<std::uint32_t>(kMaxRangeSize)
                && detail::quadtreeMaxLevel(loaded.rangeSize, static_cast<int>(maxRangeSize)) >= 0;
            if (ok) {
                loaded.partition = PartitionMode::Quadtree;
                loaded.maxRangeSize = static_cast<int>(maxRangeSize);
                loaded.channels.resize(channelCount);
                loaded.blockLevels.resize(channelCount);

                // No partition needs more than this many bytes, so ignore anything beyond.
                std::uint64_t maxBytes = 0;
                for (int c = 0; c < loaded.channelCount(); ++c) {
                    maxBytes += static_cast<std::uint64_t>(loaded.expectedBlocksForChannel(c)) * 8u;
                }
                const std::streampos curPos = in.tellg();
                in.seekg(0, std::ios::end);
                const std::streampos endPos = in.tellg();
                ok = curPos >= 0 && endPos >= curPos;
                if (ok) {
                    in.seekg(curPos);
                    std::vector<std::uint8_t> payload(static_cast<std::size_t>(
                        std::min(maxBytes, static_cast<std::uint64_t>(endPos - curPos))));
                    in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                    BitReader reader(payload);
                    ok = static_cast<bool>(in) && readV5Payload(reader, loaded);
                }
            }
        } else if (ok && version == kFormatVersionV4) {
            loaded.channels.resize(channelCount);
            const auto expectedPayloadOpt = computeV4PayloadBytes(loaded);
            const std::streampos curPos = in.tellg();
            in.seekg(0, std::ios::end);
            const std::streampos endPos = in.tellg();
            if (!expectedPayloadOpt.has_value() || curPos < 0 || endPos < curPos) {
                ok = false;
            } else {
                const std::size_t expectedPayloadBytes = *expectedPayloadOpt;
                const std::uint64_t remaining = static_cast<std::uint64_t>(endPos - curPos);
                if (remaining < expectedPayloadBytes) {
                    ok = false;
                } else {
                    in.seekg(curPos);
                    std::vector<std::uint8_t> payload(expectedPayloadBytes);
                    in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                    ok = static_cast<bool>(in);
                    if (ok) {
                        BitReader br(payload);
                        constexpr std::uint64_t kMaxU16 = std::numeric_limits<std::uint16_t>::max();
                        for (std::uint32_t c = 0; c < channelCount && ok; ++c) {
                            const int ci = static_cast<int>(c);
                            const int maxDx = loaded.planeWidth(ci) - loaded.domainSize;
                            const int maxDy = loaded.planeHeight(ci) - loaded.domainSize;
                            const int bitsX = bitWidthForMax(static_cast<std::uint32_t>(maxDx / loaded.domainStep));
                            const int bitsY = bitWidthForMax(static_cast<std::uint32_t>(maxDy / loaded.domainStep));
                            const std::size_t count = loaded.expectedBlocksForChannel(ci);
                            auto& transforms = loaded.channels[ci];
                            transforms.resize(count);
                            for (std::size_t i = 0; i < count; ++i) {
                                std::uint32_t qx = 0, qy = 0, qSym = 0, qScale = 0, qOffset = 0;
                                if (!br.readBits(bitsX, qx)
                                    || !br.readBits(bitsY, qy)
                                    || !br.readBits(kSymBits, qSym)
                                    || !br.readBits(kScaleBits, qScale)
                                    || !br.readBits(kOffsetBits, qOffset)) {
                                    ok = false;
                                    break;
                                }
                                const std::uint64_t dx = static_cast<std::uint64_t>(qx) * static_cast<std::uint64_t>(loaded.domainStep);
                                const std::uint64_t dy = static_cast<std::uint64_t>(qy) * static_cast<std::uint64_t>(loaded.domainStep);
                                if (dx > static_cast<std::uint64_t>(maxDx)
                                    || dy > static_cast<std::uint64_t>(maxDy)
                                    || dx > kMaxU16
                                    || dy > kMaxU16
                                    || qSym >= 8
                                    || qScale > static_cast<std::uint32_t>(kScaleMaxIndex)) {
                                    ok = false;
                                    break;
                                }
                                transforms[i].domainX = static_cast<std::uint16_t>(dx);
                                transforms[i].domainY = static_cast<std::uint16_t>(dy);
                                transforms[i].symmetry = static_cast<std::uint8_t>(qSym);
                                transforms[i].scale = dequantizeScale(qScale);
                                transforms[i].offset = dequantizeOffset(qOffset);
                            }
                        }
                    }
                }
            }
        } else if (ok) {
            loaded.channels.reserve(channelCount);
            for (std::uint32_t c = 0; c < channelCount; ++c) {
                const std::size_t expectedCount = loaded.expectedBlocksForChannel(static_cast<int>(c));
                const int maxDomainX = loaded.planeWidth(static_cast<int>(c)) - loaded.domainSize;
                const int maxDomainY = loaded.planeHeight(static_cast<int>(c)) - loaded.domainSize;
                std::vector<BlockTransform> transforms;
                ok = readTransforms(in, expectedCount, maxDomainX, maxDomainY, transforms);
                if (!ok) {
                    break;
                }
                loaded.channels.push_back(std::move(transforms));
            }
        }
    } else {
        if (errorOut) *errorOut = "Unsupported .fic file version.";
        return false;
    }

    if (!ok || !loaded.hasValidHeader()) {
        if (errorOut) *errorOut = "Invalid or truncated .fic file data.";
        return false;
    }

    out = std::move(loaded);
    return true;
}

} // namespace fic
