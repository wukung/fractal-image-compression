#include "core/Codec.h"
#include "core/ComputeBackend.h"
#include "core/DomainSearch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define FIC_X86_RUNTIME_AVX2 1
#include <immintrin.h>
#else
#define FIC_X86_RUNTIME_AVX2 0
#endif

namespace fic {
namespace {

constexpr char kMagic[4] = {'F', 'I', 'C', '1'};
constexpr std::uint32_t kFormatVersionV1 = 1;
constexpr std::uint32_t kFormatVersionV2 = 2;
constexpr std::uint32_t kFormatVersionV3 = 3;
constexpr std::uint32_t kFormatVersionV4 = 4; // Quantized bit-packed transforms
constexpr std::size_t kTransformSerializedBytes =
    sizeof(std::uint16_t) * 2 + sizeof(std::uint8_t) + sizeof(float) * 2;
constexpr int kSymBits = 3;
constexpr int kScaleBits = 6;       // 63 symmetric levels in [-0.99, +0.99], index 31 == 0.0
constexpr int kScaleMaxIndex = 62;
constexpr float kScaleQuantRange = 0.99f;
constexpr int kOffsetBits = 8;      // 256 levels in [-255.0, +510.0]
constexpr int kOffsetMaxIndex = 255;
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

std::uint32_t quantizeScale(float scale) noexcept {
    if (!std::isfinite(scale)) {
        return static_cast<std::uint32_t>(kScaleMaxIndex / 2); // 0.0
    }
    const float clamped = std::clamp(scale, -kScaleQuantRange, kScaleQuantRange);
    const float norm = (clamped + kScaleQuantRange) / (2.0f * kScaleQuantRange);
    return static_cast<std::uint32_t>(std::clamp(std::lround(norm * kScaleMaxIndex), 0L, static_cast<long>(kScaleMaxIndex)));
}

float dequantizeScale(std::uint32_t q) noexcept {
    if (q > static_cast<std::uint32_t>(kScaleMaxIndex)) {
        q = static_cast<std::uint32_t>(kScaleMaxIndex);
    }
    return -kScaleQuantRange + static_cast<float>(q) * (2.0f * kScaleQuantRange / static_cast<float>(kScaleMaxIndex));
}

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
    if (!data.hasValidHeader()) {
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

// Maps source pixel (x, y) in an n x n block under D4 symmetry index [0..7].
void applySymmetry(int sym, int x, int y, int n, int& ox, int& oy) noexcept {
    const int last = n - 1;
    switch (sym & 7) {
    case 0: ox = x;        oy = y;        break; // Identity
    case 1: ox = last - y; oy = x;        break; // Rotate 90 CW
    case 2: ox = last - x; oy = last - y; break; // Rotate 180
    case 3: ox = y;        oy = last - x; break; // Rotate 270 CW
    case 4: ox = last - x; oy = y;        break; // Flip horizontal
    case 5: ox = x;        oy = last - y; break; // Flip vertical
    case 6: ox = y;        oy = x;        break; // Transpose
    case 7: ox = last - y; oy = last - x; break; // Anti-transpose
    }
}

// Downsamples a (2r) x (2r) domain window into an r x r block via 2x2 averaging.
void downsampleDomain(const GrayImage& img, int dx, int dy, int r, float* dst) noexcept {
    for (int y = 0; y < r; ++y) {
        const int sy = dy + y * 2;
        for (int x = 0; x < r; ++x) {
            const int sx = dx + x * 2;
            const float avg = 0.25f * (
                img.at(sx, sy) +
                img.at(sx + 1, sy) +
                img.at(sx, sy + 1) +
                img.at(sx + 1, sy + 1));
            dst[y * r + x] = avg;
        }
    }
}

// Precomputed 1D domain pool builder (shared DomainPool definition lives in core/DomainSearch.h).
DomainPool buildDomainPool(const GrayImage& img, int r, int step) {
    const int d = r * 2;
    const int maxX = img.width - d;
    const int maxY = img.height - d;

    DomainPool pool;
    pool.blockSize = r;
    pool.blockLen = r * r;

    if (maxX < 0 || maxY < 0 || step <= 0) {
        return pool;
    }

    const int uint16Max = static_cast<int>(std::numeric_limits<std::uint16_t>::max());
    if (maxX > uint16Max || maxY > uint16Max) {
        return pool;
    }

    const std::size_t countX = static_cast<std::size_t>(maxX / step) + 1;
    const std::size_t countY = static_cast<std::size_t>(maxY / step) + 1;
    const std::size_t maxEntries = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (countX > maxEntries / 8 || countY > (maxEntries / 8) / countX) {
        return pool;
    }
    const std::size_t totalEntries = countX * countY * 8;

    pool.entryCount = static_cast<int>(totalEntries);
    pool.domainX.resize(totalEntries);
    pool.domainY.resize(totalEntries);
    pool.symmetry.resize(totalEntries);
    pool.means.resize(totalEntries);
    pool.normSq.resize(totalEntries);
    pool.centeredPixels.resize(totalEntries * static_cast<std::size_t>(pool.blockLen));

    std::vector<float> raw(pool.blockLen);
    std::vector<float> centered(pool.blockLen);

    int idx = 0;
    for (int dy = 0; dy <= maxY; dy += step) {
        for (int dx = 0; dx <= maxX; dx += step) {
            downsampleDomain(img, dx, dy, r, raw.data());

            float sum = 0.0f;
            for (int i = 0; i < pool.blockLen; ++i) {
                sum += raw[i];
            }
            const float mean = sum / static_cast<float>(pool.blockLen);

            float nSq = 0.0f;
            for (int i = 0; i < pool.blockLen; ++i) {
                const float v = raw[i] - mean;
                centered[i] = v;
                nSq += v * v;
            }

            for (int sym = 0; sym < 8; ++sym) {
                pool.domainX[idx] = static_cast<std::uint16_t>(dx);
                pool.domainY[idx] = static_cast<std::uint16_t>(dy);
                pool.symmetry[idx] = static_cast<std::uint8_t>(sym);
                pool.means[idx] = mean;
                pool.normSq[idx] = nSq;

                float* dst = pool.centeredPixels.data() + static_cast<std::size_t>(idx) * pool.blockLen;
                for (int y = 0; y < r; ++y) {
                    for (int x = 0; x < r; ++x) {
                        int ox = 0;
                        int oy = 0;
                        applySymmetry(sym, x, y, r, ox, oy);
                        dst[oy * r + ox] = centered[y * r + x];
                    }
                }
                ++idx;
            }
        }
    }

    return pool;
}

#if FIC_X86_RUNTIME_AVX2
bool cpuSupportsAvx2Fma() noexcept;
int searchBestDomainAvx2(
    const DomainPool& pool,
    const float* rCentered,
    int blockLen,
    float rNormSq,
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    float& bestErrorOut,
    float& bestScaleOut) noexcept;
void searchBestDomainBatch4Avx2(
    const DomainPool& pool,
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    int blockLen,
    const float rNormSq[4],
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    int bestIdxOut[4],
    float bestErrorOut[4],
    float bestScaleOut[4]) noexcept;
#endif

inline void updateBestCandidate(
    int e,
    float dot,
    float dNormSq,
    float scale,
    float rNormSq,
    int& bestIdx,
    float& bestError,
    float& bestScale) noexcept {
    const float err = rNormSq - 2.0f * scale * dot + scale * scale * dNormSq;
    if (err < bestError) {
        bestError = err;
        bestScale = scale;
        bestIdx = e;
    }
}

std::vector<BlockTransform> encodePlane(
    const GrayImage& input,
    const CompressionParams& params,
    int r,
    int step,
    float maxScale,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag,
    ComputeBackend* backendUsedOut) {

    const int gridW = input.width / r;
    const int gridH = input.height / r;
    const int totalBlocks = gridW * gridH;

    const bool usePluggableSearcher = !searchStrategySupportsAcceleratedBackend(params.searchStrategy);
    const ComputeBackend activeBackend = usePluggableSearcher
        ? ComputeBackend::Cpu
        : resolveBackend(params.backend);

    // Wrap onProgress with a mutex so concurrent workers invoke it serially
    // and strictly monotonically.
    std::mutex progressMutex;
    int maxReportedDone = 0;
    ProgressCallback monotonicProgress;
    if (onProgress) {
        monotonicProgress = [onProgress, &progressMutex, &maxReportedDone](int done, int total) {
            std::lock_guard<std::mutex> lock(progressMutex);
            if (done > maxReportedDone) {
                maxReportedDone = done;
                onProgress(done, total);
            }
        };
    }

    // Fused Apple Metal GPU path: builds the compact 1x FP16 domain pool on GPU
    // and fuses dot-product + 8x D4 symmetry + arg-min search (no dotMatrix).
    if (activeBackend == ComputeBackend::AppleMetal && input.width >= r * 2 && input.height >= r * 2) {
        std::vector<BlockTransform> metalTransforms;
        std::string metalErr;
        if (encodePlaneMetal(
                input.pixels.data(),
                input.width,
                input.height,
                r,
                step,
                maxScale,
                metalTransforms,
                monotonicProgress,
                cancelFlag,
                &metalErr)) {
            if (backendUsedOut) {
                *backendUsedOut = ComputeBackend::AppleMetal;
            }
            return metalTransforms;
        }
        std::cerr << "Warning: backend '" << backendName(activeBackend)
                  << "' failed; falling back to CPU";
        if (!metalErr.empty()) {
            std::cerr << " (" << metalErr << ")";
        }
        std::cerr << ".\n";
    }

    const DomainPool pool = buildDomainPool(input, r, step);
    if (pool.entryCount <= 0) {
        return {};
    }
    const int blockLen = pool.blockLen;

    std::unique_ptr<IDomainSearcher> searcher;
    if (usePluggableSearcher) {
        searcher = createDomainSearcher(params.searchStrategy);
        if (searcher) {
            searcher->prepare(pool);
        }
    }

    std::vector<BlockTransform> transforms(totalBlocks);

    const unsigned int hw = std::thread::hardware_concurrency();
    const int workerCount = params.threads > 0
        ? params.threads
        : static_cast<int>(std::max(1u, hw));
    const int actualThreads = std::min(workerCount, totalBlocks);

    ComputeBackend actualBackendUsed = ComputeBackend::Cpu;
    int fallbackStartBlock = 0;

    // Accelerated batched matrix multiplication path:
    // Computes dotMatrix = R_tile * D^T for tiles of centered range blocks against
    // the contiguous DomainPool using Apple Accelerate, NVIDIA CUDA, or Intel oneMKL.
    if (activeBackend != ComputeBackend::Cpu && activeBackend != ComputeBackend::AppleMetal && pool.entryCount >= 1) {
        MatMulBContext bCtx;
        std::string initErr;
        const bool ctxReady = bCtx.init(
            activeBackend,
            pool.entryCount,
            blockLen,
            pool.centeredPixels.data(),
            &initErr);

        bool backendFailed = false;
        if (!ctxReady) {
            std::cerr << "Warning: failed to initialize backend '" << backendName(activeBackend)
                      << "'; falling back to CPU";
            if (!initErr.empty()) {
                std::cerr << " (" << initErr << ")";
            }
            std::cerr << ".\n";
            backendFailed = true;
        }

        const bool isCuda = (activeBackend == ComputeBackend::NvidiaCuda);
        const bool useResidentB = (isCuda && bCtx.valid());
        const std::size_t kMaxTileBytes = isCuda
            ? (64u * 1024u * 1024u)  // 64 MiB cap for GPU batching
            : (16u * 1024u * 1024u); // 16 MiB scratch cap for CPU BLAS
        const std::size_t kPreferredTileRows = 256u;

        // Use 2D (M, N) tiling whenever B is not pinned as a single resident GPU
        // matrix so large domain pools (e.g., step=1 on high-res photos) never
        // collapse tileSize to 1, starve AMX/BLAS, or allocate huge dotMatrix rows.
        int tileSize = 1;
        int nTileSize = pool.entryCount;
        if (useResidentB) {
            const std::size_t rowBytes = static_cast<std::size_t>(pool.entryCount) * sizeof(float);
            const std::size_t maxRowsByMem = rowBytes > 0
                ? std::max<std::size_t>(1u, kMaxTileBytes / rowBytes)
                : 1u;
            tileSize = static_cast<int>(std::min<std::size_t>(
                std::min<std::size_t>(kPreferredTileRows, maxRowsByMem),
                static_cast<std::size_t>(totalBlocks)));
        } else {
            tileSize = static_cast<int>(std::min<std::size_t>(
                kPreferredTileRows,
                static_cast<std::size_t>(totalBlocks)));
            const std::size_t colBytes = static_cast<std::size_t>(tileSize) * sizeof(float);
            const std::size_t maxColsByMem = colBytes > 0
                ? std::max<std::size_t>(1u, kMaxTileBytes / colBytes)
                : 1u;
            nTileSize = static_cast<int>(std::min<std::size_t>(
                maxColsByMem,
                static_cast<std::size_t>(pool.entryCount)));
        }

        std::vector<float> rTile(static_cast<std::size_t>(tileSize) * blockLen);
        std::vector<float> rMeans(tileSize);
        std::vector<float> rNormSq(tileSize);
        std::vector<float> bestErrors(tileSize);
        std::vector<BlockTransform> bestTransforms(tileSize);
        std::vector<int> activeBlockIndices;
        activeBlockIndices.reserve(tileSize);
        std::vector<float> dotMatrix;
        dotMatrix.reserve(static_cast<std::size_t>(tileSize) * static_cast<std::size_t>(nTileSize));

        int completed = 0;

        for (int tileStart = 0; tileStart < totalBlocks && !backendFailed; tileStart += tileSize) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return {};
            }

            const int tileEnd = std::min(tileStart + tileSize, totalBlocks);
            activeBlockIndices.clear();
            int activeCount = 0;

            for (int bIdx = tileStart; bIdx < tileEnd; ++bIdx) {
                const int gx = bIdx % gridW;
                const int gy = bIdx / gridW;
                const int rx = gx * r;
                const int ry = gy * r;

                float* dstRow = rTile.data() + static_cast<std::size_t>(activeCount) * blockLen;
                float rSum = 0.0f;
                for (int y = 0; y < r; ++y) {
                    for (int x = 0; x < r; ++x) {
                        const float v = input.at(rx + x, ry + y);
                        dstRow[y * r + x] = v;
                        rSum += v;
                    }
                }
                const float mean = rSum / static_cast<float>(blockLen);

                float normSq = 0.0f;
                for (int i = 0; i < blockLen; ++i) {
                    const float v = dstRow[i] - mean;
                    dstRow[i] = v;
                    normSq += v * v;
                }

                if (normSq <= kVarianceEpsilon) {
                    BlockTransform best;
                    best.domainX = 0;
                    best.domainY = 0;
                    best.symmetry = 0;
                    best.scale = 0.0f;
                    best.offset = mean;
                    transforms[bIdx] = best;
                } else {
                    rMeans[activeCount] = mean;
                    rNormSq[activeCount] = normSq;
                    bestErrors[activeCount] = std::numeric_limits<float>::infinity();
                    bestTransforms[activeCount] = BlockTransform{};
                    activeBlockIndices.push_back(bIdx);
                    ++activeCount;
                }
            }

            if (activeCount > 0) {
                for (int domStart = 0; domStart < pool.entryCount && !backendFailed; domStart += nTileSize) {
                    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                        return {};
                    }

                    const int domCount = std::min(nTileSize, pool.entryCount - domStart);
                    dotMatrix.resize(static_cast<std::size_t>(activeCount) * static_cast<std::size_t>(domCount));
                    const float* bTilePtr = pool.centeredPixels.data()
                        + static_cast<std::size_t>(domStart) * static_cast<std::size_t>(blockLen);
                    MatMulBContext* domCtx = useResidentB ? &bCtx : nullptr;

                    std::string backendErr;
                    if (!matMulNT(
                            activeBackend,
                            activeCount,
                            domCount,
                            blockLen,
                            rTile.data(),
                            bTilePtr,
                            dotMatrix.data(),
                            &backendErr,
                            domCtx)) {
                        std::cerr << "Warning: backend '" << backendName(activeBackend)
                                  << "' failed at runtime; falling back to CPU";
                        if (!backendErr.empty()) {
                            std::cerr << " (" << backendErr << ")";
                        }
                        std::cerr << ".\n";
                        fallbackStartBlock = tileStart;
                        backendFailed = true;
                        break;
                    }

                    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                        return {};
                    }

                    auto selectBest = [&](int rowStart, int rowEnd) {
                        for (int row = rowStart; row < rowEnd; ++row) {
                            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                                return;
                            }
                            const float mean = rMeans[row];
                            const float normSq = rNormSq[row];
                            const float* dots = dotMatrix.data()
                                + static_cast<std::size_t>(row) * static_cast<std::size_t>(domCount);

                            float bestError = bestErrors[row];
                            BlockTransform best = bestTransforms[row];

                            for (int j = 0; j < domCount; ++j) {
                                if ((j & 255) == 0 && cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                                    return;
                                }
                                const int e = domStart + j;
                                const float dNormSq = pool.normSq[e];
                                if (!(dNormSq > kVarianceEpsilon)) {
                                    continue;
                                }
                                const float dot = dots[j];
                                const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
                                const float err = normSq - 2.0f * scale * dot + scale * scale * dNormSq;

                                if (err < bestError) {
                                    bestError = err;
                                    best.domainX = pool.domainX[e];
                                    best.domainY = pool.domainY[e];
                                    best.symmetry = pool.symmetry[e];
                                    best.scale = scale;
                                    best.offset = mean - scale * pool.means[e];
                                }
                            }

                            bestErrors[row] = bestError;
                            bestTransforms[row] = best;
                        }
                    };

                    const int scanThreads = std::min(actualThreads, activeCount);
                    if (scanThreads <= 1 || domCount < 512) {
                        selectBest(0, activeCount);
                    } else {
                        std::vector<std::thread> threads;
                        threads.reserve(scanThreads);
                        const int chunk = (activeCount + scanThreads - 1) / scanThreads;
                        for (int t = 0; t < scanThreads; ++t) {
                            const int rs = t * chunk;
                            const int re = std::min(rs + chunk, activeCount);
                            if (rs < re) {
                                threads.emplace_back(selectBest, rs, re);
                            }
                        }
                        for (auto& th : threads) {
                            th.join();
                        }
                    }
                }

                if (!backendFailed) {
                    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                        return {};
                    }
                    for (int row = 0; row < activeCount; ++row) {
                        transforms[activeBlockIndices[row]] = bestTransforms[row];
                    }
                }
            }

            if (backendFailed) {
                break;
            }

            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return {};
            }

            completed = tileEnd;
            if (monotonicProgress) {
                monotonicProgress(completed, totalBlocks);
            }
        }

        if (!backendFailed) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return {};
            }
            actualBackendUsed = activeBackend;
            if (backendUsedOut) {
                *backendUsedOut = actualBackendUsed;
            }
            return transforms;
        }
        // Resume remaining blocks on the portable CPU implementation so completed
        // tiles are preserved and progress remains monotonic.
    }

    if (backendUsedOut) {
        *backendUsedOut = ComputeBackend::Cpu;
    }

    std::atomic<int> nextBlock{fallbackStartBlock};
    std::atomic<int> completedBlocks{fallbackStartBlock};

    auto worker = [&]() {
#if FIC_X86_RUNTIME_AVX2
        const bool useAvx2 = cpuSupportsAvx2Fma();
#endif
        constexpr int kBatch = 4;
        std::vector<float> batchBuf(static_cast<std::size_t>(kBatch) * blockLen);
        float batchMean[kBatch] = {};
        float batchNormSq[kBatch] = {};
        int batchBlockIdx[kBatch] = {};
        int activePos[kBatch] = {};

        auto finishBlock = [&](int slot, int bestIdx, float bestScale) {
            BlockTransform best;
            if (bestIdx >= 0) {
                best.domainX = pool.domainX[bestIdx];
                best.domainY = pool.domainY[bestIdx];
                best.symmetry = pool.symmetry[bestIdx];
                best.scale = bestScale;
                best.offset = batchMean[slot] - bestScale * pool.means[bestIdx];
            }
            transforms[batchBlockIdx[slot]] = best;
        };

        while (true) {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                return;
            }

            const int baseIdx = nextBlock.fetch_add(kBatch, std::memory_order_relaxed);
            if (baseIdx >= totalBlocks) {
                return;
            }
            const int batchCount = std::min(kBatch, totalBlocks - baseIdx);

            int activeCount = 0;
            for (int s = 0; s < batchCount; ++s) {
                const int bIdx = baseIdx + s;
                batchBlockIdx[s] = bIdx;
                const int gx = bIdx % gridW;
                const int gy = bIdx / gridW;
                const int rx = gx * r;
                const int ry = gy * r;

                float* rCentered = batchBuf.data() + static_cast<std::size_t>(s) * blockLen;
                float rSum = 0.0f;
                for (int y = 0; y < r; ++y) {
                    for (int x = 0; x < r; ++x) {
                        const float v = input.at(rx + x, ry + y);
                        rCentered[y * r + x] = v;
                        rSum += v;
                    }
                }
                const float rMean = rSum / static_cast<float>(blockLen);
                batchMean[s] = rMean;

                float rNormSq = 0.0f;
                for (int i = 0; i < blockLen; ++i) {
                    const float v = rCentered[i] - rMean;
                    rCentered[i] = v;
                    rNormSq += v * v;
                }
                batchNormSq[s] = rNormSq;

                if (rNormSq <= kVarianceEpsilon) {
                    BlockTransform best;
                    best.domainX = 0;
                    best.domainY = 0;
                    best.symmetry = 0;
                    best.scale = 0.0f;
                    best.offset = rMean;
                    transforms[bIdx] = best;
                } else {
                    activePos[activeCount++] = s;
                }
            }

#if FIC_X86_RUNTIME_AVX2
            if (!searcher && useAvx2 && activeCount == kBatch) {
                const float* p0 = batchBuf.data() + static_cast<std::size_t>(activePos[0]) * blockLen;
                const float* p1 = batchBuf.data() + static_cast<std::size_t>(activePos[1]) * blockLen;
                const float* p2 = batchBuf.data() + static_cast<std::size_t>(activePos[2]) * blockLen;
                const float* p3 = batchBuf.data() + static_cast<std::size_t>(activePos[3]) * blockLen;
                const float ns[4] = {
                    batchNormSq[activePos[0]],
                    batchNormSq[activePos[1]],
                    batchNormSq[activePos[2]],
                    batchNormSq[activePos[3]]
                };
                int bestIdx[4] = {-1, -1, -1, -1};
                float bestErr[4] = {
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity()
                };
                float bestScale[4] = {};
                searchBestDomainBatch4Avx2(
                    pool, p0, p1, p2, p3, blockLen, ns, maxScale, cancelFlag, bestIdx, bestErr, bestScale);
                if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                    return;
                }
                for (int k = 0; k < 4; ++k) {
                    finishBlock(activePos[k], bestIdx[k], bestScale[k]);
                }
            } else
#endif
            {
                for (int k = 0; k < activeCount; ++k) {
                    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                        return;
                    }
                    const int s = activePos[k];
                    const float* rCentered = batchBuf.data() + static_cast<std::size_t>(s) * blockLen;
                    const float rNormSq = batchNormSq[s];
                    float bestError = std::numeric_limits<float>::infinity();
                    int bestIdx = -1;
                    float bestScale = 0.0f;

                    if (searcher) {
                        SearchQuery query;
                        query.rCentered = rCentered;
                        query.rNormSq = rNormSq;
                        query.maxScale = maxScale;
                        query.cancelFlag = cancelFlag;
                        const SearchMatch match = searcher->search(pool, query);
                        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                            return;
                        }
                        bestIdx = match.domainIndex;
                        bestScale = match.scale;
                    } else
#if FIC_X86_RUNTIME_AVX2
                    if (useAvx2) {
                        bestIdx = searchBestDomainAvx2(
                            pool, rCentered, blockLen, rNormSq, maxScale, cancelFlag, bestError, bestScale);
                        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                            return;
                        }
                    } else
#endif
                    {
                        for (int e = 0; e < pool.entryCount; ++e) {
                            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                                return;
                            }
                            const float dNormSq = pool.normSq[e];
                            if (!(dNormSq > kVarianceEpsilon)) {
                                continue;
                            }

                            const float* dPtr = pool.centeredPixels.data() + static_cast<std::size_t>(e) * blockLen;
                            float dot = 0.0f;
                            for (int i = 0; i < blockLen; ++i) {
                                dot += rCentered[i] * dPtr[i];
                            }

                            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
                            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
                        }
                    }

                    finishBlock(s, bestIdx, bestScale);
                }
            }

            const int prevDone = completedBlocks.fetch_add(batchCount, std::memory_order_relaxed);
            const int done = prevDone + batchCount;
            if (monotonicProgress && (done == totalBlocks || (prevDone / 16) != (done / 16))) {
                monotonicProgress(done, totalBlocks);
            }
        }
    };

    if (actualThreads <= 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(actualThreads);
        for (int t = 0; t < actualThreads; ++t) {
            threads.emplace_back(worker);
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
        return {};
    }

    return transforms;
}

void decodePlaneStep(
    const GrayImage& current,
    GrayImage& next,
    const std::vector<BlockTransform>& transforms,
    int r,
    int gridW,
    int gridH,
    std::vector<float>& downsampled) {

    for (int gy = 0; gy < gridH; ++gy) {
        for (int gx = 0; gx < gridW; ++gx) {
            const auto& t = transforms[static_cast<std::size_t>(gy) * gridW + gx];
            downsampleDomain(current, t.domainX, t.domainY, r, downsampled.data());

            const int rx = gx * r;
            const int ry = gy * r;
            for (int y = 0; y < r; ++y) {
                for (int x = 0; x < r; ++x) {
                    int ox = 0;
                    int oy = 0;
                    applySymmetry(t.symmetry, x, y, r, ox, oy);
                    const float val = t.scale * downsampled[y * r + x] + t.offset;
                    next.at(rx + ox, ry + oy) = std::clamp(val, 0.0f, 255.0f);
                }
            }
        }
    }
}

double computePlaneMse(const GrayImage& original, const GrayImage& reconstructed, int w, int h) noexcept {
    double sse = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double diff = static_cast<double>(original.at(x, y)) - static_cast<double>(reconstructed.at(x, y));
            sse += diff * diff;
        }
    }
    return sse / (static_cast<double>(w) * h);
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

// Converts full-resolution planar RGB [0, 255] into BT.601 Y (w x h) and
// 4:2:0 subsampled Cb, Cr (w/2 x h/2) planes.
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

// Bilinearly samples a half-resolution chroma plane at full-resolution (x, y).
float sampleChromaBilinear(const GrayImage& chroma, int x, int y) noexcept {
    const float fx = std::clamp(0.5f * (static_cast<float>(x) + 0.5f) - 0.5f, 0.0f, static_cast<float>(chroma.width - 1));
    const float fy = std::clamp(0.5f * (static_cast<float>(y) + 0.5f) - 0.5f, 0.0f, static_cast<float>(chroma.height - 1));

    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = std::min(x0 + 1, chroma.width - 1);
    const int y1 = std::min(y0 + 1, chroma.height - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float top = chroma.at(x0, y0) * (1.0f - tx) + chroma.at(x1, y0) * tx;
    const float bot = chroma.at(x0, y1) * (1.0f - tx) + chroma.at(x1, y1) * tx;
    return top * (1.0f - ty) + bot * ty;
}

Image yCbCr420ToRgb(const GrayImage& yPlane, const GrayImage& cbPlane, const GrayImage& crPlane) {
    const int w = yPlane.width;
    const int h = yPlane.height;

    Image rgb;
    rgb.channels.resize(3);
    for (int c = 0; c < 3; ++c) {
        rgb.channels[c].width = w;
        rgb.channels[c].height = h;
        rgb.channels[c].pixels.resize(static_cast<std::size_t>(w) * h);
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float Y = yPlane.at(x, y);
            const float cb = sampleChromaBilinear(cbPlane, x, y) - 128.0f;
            const float cr = sampleChromaBilinear(crPlane, x, y) - 128.0f;

            rgb.channels[0].at(x, y) = std::clamp(Y + 1.402f * cr, 0.0f, 255.0f);
            rgb.channels[1].at(x, y) = std::clamp(Y - 0.344136f * cb - 0.714136f * cr, 0.0f, 255.0f);
            rgb.channels[2].at(x, y) = std::clamp(Y + 1.772f * cb, 0.0f, 255.0f);
        }
    }
    return rgb;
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

#if FIC_X86_RUNTIME_AVX2
bool cpuSupportsAvx2Fma() noexcept {
    static const bool kSupported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return kSupported;
}

__attribute__((target("avx2,fma")))
inline float hsum256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

// Runtime-dispatched AVX2+FMA domain search keeping range pixels in YMM registers.
__attribute__((target("avx2,fma")))
int searchBestDomainAvx2(
    const DomainPool& pool,
    const float* rCentered,
    int blockLen,
    float rNormSq,
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    float& bestErrorOut,
    float& bestScaleOut) noexcept {

    const int entryCount = pool.entryCount;
    const float* normSqPtr = pool.normSq.data();
    const float* dBase = pool.centeredPixels.data();

    int bestIdx = -1;
    float bestError = bestErrorOut;
    float bestScale = 0.0f;

    if (blockLen == 16) {
        const __m256 r0 = _mm256_loadu_ps(rCentered);
        const __m256 r1 = _mm256_loadu_ps(rCentered + 8);
        for (int e = 0; e < entryCount; ++e) {
            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 16;
            const __m256 d0 = _mm256_loadu_ps(dPtr);
            const __m256 d1 = _mm256_loadu_ps(dPtr + 8);
            const __m256 acc = _mm256_fmadd_ps(r1, d1, _mm256_mul_ps(r0, d0));
            const float dot = hsum256(acc);
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    } else if (blockLen == 64) {
        const __m256 r0 = _mm256_loadu_ps(rCentered + 0);
        const __m256 r1 = _mm256_loadu_ps(rCentered + 8);
        const __m256 r2 = _mm256_loadu_ps(rCentered + 16);
        const __m256 r3 = _mm256_loadu_ps(rCentered + 24);
        const __m256 r4 = _mm256_loadu_ps(rCentered + 32);
        const __m256 r5 = _mm256_loadu_ps(rCentered + 40);
        const __m256 r6 = _mm256_loadu_ps(rCentered + 48);
        const __m256 r7 = _mm256_loadu_ps(rCentered + 56);
        for (int e = 0; e < entryCount; ++e) {
            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 64;
            __m256 acc0 = _mm256_mul_ps(r0, _mm256_loadu_ps(dPtr + 0));
            __m256 acc1 = _mm256_mul_ps(r1, _mm256_loadu_ps(dPtr + 8));
            acc0 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(dPtr + 16), acc0);
            acc1 = _mm256_fmadd_ps(r3, _mm256_loadu_ps(dPtr + 24), acc1);
            acc0 = _mm256_fmadd_ps(r4, _mm256_loadu_ps(dPtr + 32), acc0);
            acc1 = _mm256_fmadd_ps(r5, _mm256_loadu_ps(dPtr + 40), acc1);
            acc0 = _mm256_fmadd_ps(r6, _mm256_loadu_ps(dPtr + 48), acc0);
            acc1 = _mm256_fmadd_ps(r7, _mm256_loadu_ps(dPtr + 56), acc1);
            const float dot = hsum256(_mm256_add_ps(acc0, acc1));
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    } else {
        for (int e = 0; e < entryCount; ++e) {
            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                return -1;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float* dPtr = dBase + static_cast<std::size_t>(e) * blockLen;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= blockLen; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(rCentered + i), _mm256_loadu_ps(dPtr + i), acc);
            }
            float dot = hsum256(acc);
            for (; i < blockLen; ++i) {
                dot += rCentered[i] * dPtr[i];
            }
            const float scale = std::clamp(dot / dNormSq, -maxScale, maxScale);
            updateBestCandidate(e, dot, dNormSq, scale, rNormSq, bestIdx, bestError, bestScale);
        }
    }

    bestErrorOut = bestError;
    bestScaleOut = bestScale;
    return bestIdx;
}

// Processes 4 range blocks per domain-pool scan, reusing each domain load 4x.
// Note: uses precomputed invDNormSq = 1.0f / dNormSq for throughput (may differ
// by ~1 ULP from dot / dNormSq on near-tie domain candidates).
__attribute__((target("avx2,fma")))
void searchBestDomainBatch4Avx2(
    const DomainPool& pool,
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    int blockLen,
    const float rNormSq[4],
    float maxScale,
    const std::atomic<bool>* cancelFlag,
    int bestIdxOut[4],
    float bestErrorOut[4],
    float bestScaleOut[4]) noexcept {

    const int entryCount = pool.entryCount;
    const float* normSqPtr = pool.normSq.data();
    const float* dBase = pool.centeredPixels.data();

    float bErr0 = bestErrorOut[0], bErr1 = bestErrorOut[1], bErr2 = bestErrorOut[2], bErr3 = bestErrorOut[3];
    float bScale0 = 0.0f, bScale1 = 0.0f, bScale2 = 0.0f, bScale3 = 0.0f;
    int bIdx0 = -1, bIdx1 = -1, bIdx2 = -1, bIdx3 = -1;
    const float rns0 = rNormSq[0], rns1 = rNormSq[1], rns2 = rNormSq[2], rns3 = rNormSq[3];

    if (blockLen == 16) {
        const __m256 r0a = _mm256_loadu_ps(r0);
        const __m256 r0b = _mm256_loadu_ps(r0 + 8);
        const __m256 r1a = _mm256_loadu_ps(r1);
        const __m256 r1b = _mm256_loadu_ps(r1 + 8);
        const __m256 r2a = _mm256_loadu_ps(r2);
        const __m256 r2b = _mm256_loadu_ps(r2 + 8);
        const __m256 r3a = _mm256_loadu_ps(r3);
        const __m256 r3b = _mm256_loadu_ps(r3 + 8);

        for (int e = 0; e < entryCount; ++e) {
            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                return;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float invDNormSq = 1.0f / dNormSq;
            const float* dPtr = dBase + static_cast<std::size_t>(e) * 16;
            const __m256 da = _mm256_loadu_ps(dPtr);
            const __m256 db = _mm256_loadu_ps(dPtr + 8);

            const float dot0 = hsum256(_mm256_fmadd_ps(r0b, db, _mm256_mul_ps(r0a, da)));
            const float dot1 = hsum256(_mm256_fmadd_ps(r1b, db, _mm256_mul_ps(r1a, da)));
            const float dot2 = hsum256(_mm256_fmadd_ps(r2b, db, _mm256_mul_ps(r2a, da)));
            const float dot3 = hsum256(_mm256_fmadd_ps(r3b, db, _mm256_mul_ps(r3a, da)));

            updateBestCandidate(e, dot0, dNormSq, std::clamp(dot0 * invDNormSq, -maxScale, maxScale), rns0, bIdx0, bErr0, bScale0);
            updateBestCandidate(e, dot1, dNormSq, std::clamp(dot1 * invDNormSq, -maxScale, maxScale), rns1, bIdx1, bErr1, bScale1);
            updateBestCandidate(e, dot2, dNormSq, std::clamp(dot2 * invDNormSq, -maxScale, maxScale), rns2, bIdx2, bErr2, bScale2);
            updateBestCandidate(e, dot3, dNormSq, std::clamp(dot3 * invDNormSq, -maxScale, maxScale), rns3, bIdx3, bErr3, bScale3);
        }
    } else {
        for (int e = 0; e < entryCount; ++e) {
            if (cancelFlag && (e & 1023) == 0 && cancelFlag->load(std::memory_order_relaxed)) {
                return;
            }
            const float dNormSq = normSqPtr[e];
            if (!(dNormSq > kVarianceEpsilon)) {
                continue;
            }
            const float invDNormSq = 1.0f / dNormSq;
            const float* dPtr = dBase + static_cast<std::size_t>(e) * blockLen;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= blockLen; i += 8) {
                const __m256 dv = _mm256_loadu_ps(dPtr + i);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), dv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), dv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), dv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), dv, a3);
            }
            float dot0 = hsum256(a0);
            float dot1 = hsum256(a1);
            float dot2 = hsum256(a2);
            float dot3 = hsum256(a3);
            for (; i < blockLen; ++i) {
                const float dv = dPtr[i];
                dot0 += r0[i] * dv;
                dot1 += r1[i] * dv;
                dot2 += r2[i] * dv;
                dot3 += r3[i] * dv;
            }

            updateBestCandidate(e, dot0, dNormSq, std::clamp(dot0 * invDNormSq, -maxScale, maxScale), rns0, bIdx0, bErr0, bScale0);
            updateBestCandidate(e, dot1, dNormSq, std::clamp(dot1 * invDNormSq, -maxScale, maxScale), rns1, bIdx1, bErr1, bScale1);
            updateBestCandidate(e, dot2, dNormSq, std::clamp(dot2 * invDNormSq, -maxScale, maxScale), rns2, bIdx2, bErr2, bScale2);
            updateBestCandidate(e, dot3, dNormSq, std::clamp(dot3 * invDNormSq, -maxScale, maxScale), rns3, bIdx3, bErr3, bScale3);
        }
    }

    bestIdxOut[0] = bIdx0; bestIdxOut[1] = bIdx1; bestIdxOut[2] = bIdx2; bestIdxOut[3] = bIdx3;
    bestErrorOut[0] = bErr0; bestErrorOut[1] = bErr1; bestErrorOut[2] = bErr2; bestErrorOut[3] = bErr3;
    bestScaleOut[0] = bScale0; bestScaleOut[1] = bScale1; bestScaleOut[2] = bScale2; bestScaleOut[3] = bScale3;
}
#endif

} // namespace

CompressedImage encode(
    const Image& input,
    const CompressionParams& params,
    const ProgressCallback& onProgress,
    const std::atomic<bool>* cancelFlag) {

    if (!input.hasValidShape()) {
        return {};
    }

    if (params.rangeSize < 2
        || params.rangeSize > std::numeric_limits<int>::max() / 2
        || !std::isfinite(params.maxScale)) {
        return {};
    }

    const int r = params.rangeSize;
    if (r > std::numeric_limits<int>::max() / r) {
        return {};
    }
    const int d = r * 2;
    const int step = std::max(1, params.domainStep);
    const float maxScale = std::clamp(params.maxScale, 0.0f, 1.5f);

    const int numChannels = input.channelCount();
    const bool useYCbCr420 = (numChannels == 3 && params.colorSpace == ColorSpace::YCbCr420);
    const ColorSpace targetSpace = (numChannels == 1)
        ? ColorSpace::Grayscale
        : (useYCbCr420 ? ColorSpace::YCbCr420 : ColorSpace::Rgb);

    if (useYCbCr420 && r > std::numeric_limits<int>::max() / 4) {
        return {};
    }

    const int alignLuma = useYCbCr420 ? (r * 2) : r;
    const int minLuma = useYCbCr420 ? (d * 2) : d;
    if (input.width() < minLuma || input.height() < minLuma) {
        return {};
    }

    const int outW = (input.width() / alignLuma) * alignLuma;
    const int outH = (input.height() / alignLuma) * alignLuma;

    CompressedImage result;
    result.width = outW;
    result.height = outH;
    result.rangeSize = r;
    result.domainSize = d;
    result.domainStep = step;
    result.colorSpace = targetSpace;

    std::vector<GrayImage> ownedPlanes;
    std::vector<const GrayImage*> planes;
    planes.reserve(numChannels);
    if (useYCbCr420) {
        ownedPlanes.resize(3);
        rgbToYCbCr420(input, outW, outH, ownedPlanes[0], ownedPlanes[1], ownedPlanes[2]);
        for (const auto& p : ownedPlanes) {
            planes.push_back(&p);
        }
    } else if (input.width() != outW || input.height() != outH) {
        // Crop each plane to outW x outH so DomainPool never selects out-of-bounds coordinates.
        ownedPlanes.resize(numChannels);
        for (int ch = 0; ch < numChannels; ++ch) {
            GrayImage& dst = ownedPlanes[ch];
            const GrayImage& src = input.channels[ch];
            dst.width = outW;
            dst.height = outH;
            dst.pixels.resize(static_cast<std::size_t>(outW) * outH);
            for (int y = 0; y < outH; ++y) {
                std::copy_n(
                    src.pixels.data() + static_cast<std::size_t>(y) * src.width,
                    outW,
                    dst.pixels.data() + static_cast<std::size_t>(y) * outW);
            }
            planes.push_back(&dst);
        }
    } else {
        for (int ch = 0; ch < numChannels; ++ch) {
            planes.push_back(&input.channels[ch]);
        }
    }

    std::size_t totalBlocksSize = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        const std::size_t chBlocks = result.expectedBlocksForChannel(ch);
        if (chBlocks == 0
            || totalBlocksSize > static_cast<std::size_t>(std::numeric_limits<int>::max()) - chBlocks) {
            return {};
        }
        totalBlocksSize += chBlocks;
    }
    const int totalBlocksAll = static_cast<int>(totalBlocksSize);

    result.channels.reserve(numChannels);
    const ComputeBackend requestedResolved = !searchStrategySupportsAcceleratedBackend(params.searchStrategy)
        ? ComputeBackend::Cpu
        : resolveBackend(params.backend);
    result.backendUsed = requestedResolved;
    result.searchStrategyUsed = params.searchStrategy;
    int completedOffset = 0;
    for (int ch = 0; ch < numChannels; ++ch) {
        if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
            return {};
        }

        const int chOffset = completedOffset;
        ProgressCallback channelProgress;
        if (onProgress) {
            channelProgress = [onProgress, chOffset, totalBlocksAll](int done, int /*total*/) {
                onProgress(chOffset + done, totalBlocksAll);
            };
        }

        ComputeBackend channelBackend = requestedResolved;
        auto transforms = encodePlane(
            *planes[ch], params, r, step, maxScale, channelProgress, cancelFlag, &channelBackend);
        if (transforms.empty()) {
            return {};
        }
        if (channelBackend == ComputeBackend::Cpu && result.backendUsed != ComputeBackend::Cpu) {
            result.backendUsed = ComputeBackend::Cpu;
        }
        completedOffset += static_cast<int>(transforms.size());
        result.channels.push_back(std::move(transforms));
    }

    return result;
}

Decoder::Decoder(const CompressedImage& compressed)
    : m_compressed(compressed)
    , m_valid(compressed.hasValidShape()) {
    if (m_valid) {
        m_scratch.resize(static_cast<std::size_t>(m_compressed.rangeSize) * m_compressed.rangeSize);
        reset();
    }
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
        decodePlaneStep(
            m_currentPlanes[c],
            m_nextPlanes[c],
            m_compressed.channels[c],
            m_compressed.rangeSize,
            m_compressed.gridWidth(c),
            m_compressed.gridHeight(c),
            m_scratch);
        m_currentPlanes[c].pixels.swap(m_nextPlanes[c].pixels);
    }
    ++m_iteration;
    return true;
}

Image Decoder::currentImage() const {
    if (!m_valid) {
        return {};
    }
    if (m_compressed.colorSpace == ColorSpace::YCbCr420) {
        return yCbCr420ToRgb(m_currentPlanes[0], m_currentPlanes[1], m_currentPlanes[2]);
    }
    Image result;
    result.channels = m_currentPlanes;
    return result;
}

Image decode(const CompressedImage& compressed, int iterations) {
    Decoder decoder(compressed);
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

std::size_t serializedSizeBytes(const CompressedImage& data) noexcept {
    if (!data.hasValidHeader()) {
        return 0;
    }

    // Common header: magic (4) + version/width/height/range/domain/step (6 * 4 = 24)
    std::size_t bytes = sizeof(kMagic) + 6 * sizeof(std::uint32_t);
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

    std::ofstream out(path, std::ios::binary);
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
    const std::uint32_t version = useV4
        ? kFormatVersionV4
        : (isSingleChannel ? kFormatVersionV1 : (isRgb ? kFormatVersionV2 : kFormatVersionV3));

    out.write(kMagic, sizeof(kMagic));
    bool ok = writePod(out, version)
        && writePod(out, width)
        && writePod(out, height)
        && writePod(out, rangeSize)
        && writePod(out, domainSize)
        && writePod(out, domainStep);

    if (ok && useV4) {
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

    if (!ok && errorOut) {
        *errorOut = "Write error while saving compressed file: " + path;
    }
    return ok;
}

bool loadCompressed(const std::string& path, CompressedImage& out, std::string* errorOut) {
    std::ifstream in(path, std::ios::binary);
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

    // Validate uint32 header fields before casting to int or computing rangeSize * 2.
    constexpr std::uint32_t kMaxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (rangeSize < 2
        || rangeSize > kMaxInt / 2
        || domainStep == 0
        || domainStep > kMaxInt
        || width > kMaxInt
        || height > kMaxInt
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
    } else if (version == kFormatVersionV2 || version == kFormatVersionV3 || version == kFormatVersionV4) {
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
            if (loaded.rangeSize > std::numeric_limits<int>::max() / 4
                || loaded.width < loaded.domainSize * 2
                || loaded.height < loaded.domainSize * 2
                || (loaded.width % (loaded.rangeSize * 2)) != 0
                || (loaded.height % (loaded.rangeSize * 2)) != 0) {
                if (errorOut) *errorOut = "Invalid YCbCr 4:2:0 .fic header geometry.";
                return false;
            }
        }

        if (ok && version == kFormatVersionV4) {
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
