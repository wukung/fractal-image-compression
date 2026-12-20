#pragma once

#include "core/Types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace fic {

enum class HardwareVendor : std::uint8_t {
    Unknown = 0,
    Apple = 1,
    Intel = 2,
    Nvidia = 3,
    Amd = 4,
    Other = 5,
};

struct HardwareInfo {
    HardwareVendor vendor = HardwareVendor::Unknown;
    std::string vendorName = "Unknown";
    std::string deviceName = "Unknown";
    int cpuThreads = 1;
    ComputeBackend preferredBackend = ComputeBackend::Cpu;
    std::vector<ComputeBackend> availableBackends;
    std::string summary;
};

// Detects host CPU/GPU vendor and compiled+runtime-available parallel matrix backends.
// Result is cached for the lifetime of the process.
const HardwareInfo& detectHardware();

// Returns true if the given concrete backend is available on this machine.
// For ComputeBackend::Auto, returns true if at least one backend is available (always true).
bool isBackendAvailable(ComputeBackend backend);

// Resolves ComputeBackend::Auto (or an unavailable backend) to an available concrete backend.
ComputeBackend resolveBackend(ComputeBackend requested);

// Human-readable name for logs and UI.
const char* backendName(ComputeBackend backend) noexcept;

// Short CLI key ("auto", "cpu", "apple", "nvidia", "intel").
const char* backendShortKey(ComputeBackend backend) noexcept;

// Parses a case-insensitive CLI key into a ComputeBackend value.
bool parseBackendKey(const std::string& key, ComputeBackend& out) noexcept;

// Opaque per-plane matrix-multiplication context that keeps matrix B (the domain
// pool) resident on the accelerator (e.g., GPU memory for CUDA) across tiles.
class MatMulBContext {
public:
    MatMulBContext() = default;
    ~MatMulBContext();

    MatMulBContext(const MatMulBContext&) = delete;
    MatMulBContext& operator=(const MatMulBContext&) = delete;
    MatMulBContext(MatMulBContext&& other) noexcept;
    MatMulBContext& operator=(MatMulBContext&& other) noexcept;

    // Uploads/prepares row-major matrix B (N x K) for repeated matMulNT calls.
    // Returns false if preparation failed; callers may fall back to CPU or stateless matMulNT.
    bool init(
        ComputeBackend backend,
        int N,
        int K,
        const float* B,
        std::string* errorOut = nullptr);

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    [[nodiscard]] ComputeBackend backend() const noexcept { return m_backend; }
    [[nodiscard]] int rowsB() const noexcept { return m_N; }
    [[nodiscard]] int colsB() const noexcept { return m_K; }
    [[nodiscard]] void* rawImpl() const noexcept { return m_impl; }

    void reset() noexcept;

private:
    ComputeBackend m_backend = ComputeBackend::Cpu;
    int m_N = 0;
    int m_K = 0;
    void* m_impl = nullptr;
};

// Computes row-major C = A * B^T where:
//   A is M x K (row-major, lda = K)
//   B is N x K (row-major, ldb = K)
//   C is M x N (row-major, ldc = N)
// If `ctx` is non-null and initialized for the same backend and (N, K), reuses the
// pre-uploaded B matrix on the accelerator.
// Returns true on success. Returns false if the backend is CPU, unavailable,
// or encounters a runtime error (in which case callers should fall back to CPU).
bool matMulNT(
    ComputeBackend backend,
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut = nullptr,
    MatMulBContext* ctx = nullptr);

// Runs the end-to-end fused GPU encoder on Apple Metal (builds the compact FP16
// domain pool on GPU and fuses dot-product + 8x D4 symmetry + arg-min search
// without materializing dotMatrix).
// Returns true on success (including clean cancellation, where outTransforms is empty).
// Returns false if Metal is unavailable or fails at runtime.
bool encodePlaneMetal(
    const float* pixels,
    int width,
    int height,
    int rangeSize,
    int domainStep,
    float maxScale,
    std::vector<BlockTransform>& outTransforms,
    const std::function<void(int, int)>& onProgress = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr,
    std::string* errorOut = nullptr);

} // namespace fic
