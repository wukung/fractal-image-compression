#include "core/ComputeBackend.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define FIC_X86_CPUID 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(FIC_HAVE_ACCELERATE) && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#if defined(FIC_HAVE_MKL)
#include <mkl.h>
#endif

namespace fic {

#if defined(FIC_HAVE_CUDA)
namespace detail {
bool probeCudaDevice(std::string& deviceNameOut);
void* createCudaBContext(int N, int K, const float* B, std::string* errorOut);
void destroyCudaBContext(void* raw) noexcept;
bool cudaMatMulNTWithContext(
    void* rawCtx,
    int M,
    int N,
    int K,
    const float* A,
    float* C,
    std::string* errorOut);
bool cudaMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut);
} // namespace detail
#endif

#if defined(FIC_HAVE_METAL) && defined(__APPLE__)
namespace detail {
bool probeMetalDevice(std::string& deviceNameOut);
bool encodePlaneMetalImpl(
    const float* pixels,
    int width,
    int height,
    int rangeSize,
    int domainStep,
    float maxScale,
    std::vector<BlockTransform>& outTransforms,
    const std::function<void(int, int)>& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut);
} // namespace detail
#endif

namespace {

std::string toLowerAscii(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string trimWhitespace(std::string s) {
    const auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.front()))) {
        s.erase(s.begin());
    }
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    return s;
}

#if defined(__APPLE__)
std::string readSysctlString(const char* name) {
    std::size_t size = 0;
    if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) {
        return {};
    }
    std::string buf(size, '\0');
    if (sysctlbyname(name, buf.data(), &size, nullptr, 0) != 0) {
        return {};
    }
    while (!buf.empty() && buf.back() == '\0') {
        buf.pop_back();
    }
    return trimWhitespace(buf);
}
#endif

#if defined(FIC_X86_CPUID)
void callCpuid(std::array<unsigned int, 4>& regs, unsigned int leaf) {
#if defined(_MSC_VER)
    int tmp[4] = {};
    __cpuid(tmp, static_cast<int>(leaf));
    for (int i = 0; i < 4; ++i) {
        regs[i] = static_cast<unsigned int>(tmp[i]);
    }
#else
    __get_cpuid(leaf, &regs[0], &regs[1], &regs[2], &regs[3]);
#endif
}

std::string readX86Vendor() {
    std::array<unsigned int, 4> regs{};
    callCpuid(regs, 0);
    char vendor[13] = {};
    std::memcpy(vendor + 0, &regs[1], 4); // EBX
    std::memcpy(vendor + 4, &regs[3], 4); // EDX
    std::memcpy(vendor + 8, &regs[2], 4); // ECX
    vendor[12] = '\0';
    return std::string(vendor);
}

std::string readX86BrandString() {
    std::array<unsigned int, 4> regs{};
    callCpuid(regs, 0x80000000u);
    if (regs[0] < 0x80000004u) {
        return {};
    }
    char brand[49] = {};
    for (unsigned int i = 0; i < 3; ++i) {
        callCpuid(regs, 0x80000002u + i);
        std::memcpy(brand + i * 16, regs.data(), 16);
    }
    brand[48] = '\0';
    return trimWhitespace(std::string(brand));
}
#endif

HardwareInfo probeHardware() {
    HardwareInfo info;
    info.cpuThreads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    // 1. Detect CPU / SoC vendor and name.
#if defined(__APPLE__)
    const std::string brand = readSysctlString("machdep.cpu.brand_string");
    if (!brand.empty()) {
        info.deviceName = brand;
    }
    const std::string lowerBrand = toLowerAscii(brand);
    if (lowerBrand.find("apple") != std::string::npos) {
        info.vendor = HardwareVendor::Apple;
        info.vendorName = "Apple";
    } else if (lowerBrand.find("intel") != std::string::npos) {
        info.vendor = HardwareVendor::Intel;
        info.vendorName = "Intel";
    } else {
#if defined(__arm64__) || defined(__aarch64__)
        info.vendor = HardwareVendor::Apple;
        info.vendorName = "Apple";
        if (info.deviceName.empty() || info.deviceName == "Unknown") {
            info.deviceName = "Apple Silicon";
        }
#else
        info.vendor = HardwareVendor::Other;
        info.vendorName = "macOS";
#endif
    }
#elif defined(FIC_X86_CPUID)
    const std::string vendor = readX86Vendor();
    const std::string brand = readX86BrandString();
    if (!brand.empty()) {
        info.deviceName = brand;
    }
    if (vendor == "GenuineIntel") {
        info.vendor = HardwareVendor::Intel;
        info.vendorName = "Intel";
    } else if (vendor == "AuthenticAMD") {
        info.vendor = HardwareVendor::Amd;
        info.vendorName = "AMD";
    } else if (!vendor.empty()) {
        info.vendor = HardwareVendor::Other;
        info.vendorName = vendor;
    }
#endif

    // 2. Collect available backends.
    info.availableBackends.push_back(ComputeBackend::Cpu);

    bool hasCuda = false;
    std::string cudaDeviceName;
#if defined(FIC_HAVE_CUDA)
    hasCuda = detail::probeCudaDevice(cudaDeviceName);
    if (hasCuda) {
        info.availableBackends.push_back(ComputeBackend::NvidiaCuda);
    }
#endif

    bool hasMetal = false;
    std::string metalDeviceName;
#if defined(FIC_HAVE_METAL) && defined(__APPLE__)
    hasMetal = detail::probeMetalDevice(metalDeviceName);
    if (hasMetal) {
        info.availableBackends.push_back(ComputeBackend::AppleMetal);
    }
#endif

    bool hasAccelerate = false;
#if defined(FIC_HAVE_ACCELERATE) && defined(__APPLE__)
    hasAccelerate = true;
    info.availableBackends.push_back(ComputeBackend::AppleAccelerate);
#endif

    bool hasMkl = false;
#if defined(FIC_HAVE_MKL)
    hasMkl = true;
    info.availableBackends.push_back(ComputeBackend::IntelOneMkl);
#endif

    // 3. Choose preferred backend based on detected hardware and availability.
    if (hasCuda) {
        info.preferredBackend = ComputeBackend::NvidiaCuda;
        if (!cudaDeviceName.empty()) {
            info.deviceName = cudaDeviceName + " (Host: " + info.deviceName + ")";
        }
        info.vendor = HardwareVendor::Nvidia;
        info.vendorName = "NVIDIA";
    } else if (hasMetal) {
        info.preferredBackend = ComputeBackend::AppleMetal;
        if (!metalDeviceName.empty() && info.deviceName.find(metalDeviceName) == std::string::npos) {
            info.deviceName = metalDeviceName + " (Host: " + info.deviceName + ")";
        }
    } else if (hasMkl && info.vendor == HardwareVendor::Intel) {
        info.preferredBackend = ComputeBackend::IntelOneMkl;
    } else if (hasAccelerate) {
        info.preferredBackend = ComputeBackend::AppleAccelerate;
    } else if (hasMkl) {
        info.preferredBackend = ComputeBackend::IntelOneMkl;
    } else {
        info.preferredBackend = ComputeBackend::Cpu;
    }

    // 4. Build human-readable summary.
    std::ostringstream oss;
    oss << info.deviceName << " (" << info.vendorName
        << ", " << info.cpuThreads << " threads) -> "
        << backendName(info.preferredBackend);
    info.summary = oss.str();

    return info;
}

} // namespace

const HardwareInfo& detectHardware() {
    static const HardwareInfo kInfo = probeHardware();
    return kInfo;
}

bool isBackendAvailable(ComputeBackend backend) {
    if (backend == ComputeBackend::Auto) {
        return true;
    }
    const auto& avail = detectHardware().availableBackends;
    return std::find(avail.begin(), avail.end(), backend) != avail.end();
}

ComputeBackend resolveBackend(ComputeBackend requested) {
    if (requested == ComputeBackend::Auto) {
        return detectHardware().preferredBackend;
    }
    if (isBackendAvailable(requested)) {
        return requested;
    }
    return ComputeBackend::Cpu;
}

const char* backendName(ComputeBackend backend) noexcept {
    switch (backend) {
    case ComputeBackend::Auto:            return "Auto";
    case ComputeBackend::Cpu:             return "CPU (std::thread)";
    case ComputeBackend::AppleAccelerate: return "Apple Accelerate (BLAS/AMX)";
    case ComputeBackend::AppleMetal:      return "Apple Metal (Fused GPU)";
    case ComputeBackend::NvidiaCuda:      return "NVIDIA CUDA (cuBLAS)";
    case ComputeBackend::IntelOneMkl:     return "Intel oneMKL (BLAS)";
    }
    return "Unknown";
}

const char* backendShortKey(ComputeBackend backend) noexcept {
    switch (backend) {
    case ComputeBackend::Auto:            return "auto";
    case ComputeBackend::Cpu:             return "cpu";
    case ComputeBackend::AppleAccelerate: return "apple";
    case ComputeBackend::AppleMetal:      return "metal";
    case ComputeBackend::NvidiaCuda:      return "nvidia";
    case ComputeBackend::IntelOneMkl:     return "intel";
    }
    return "cpu";
}

bool parseBackendKey(const std::string& key, ComputeBackend& out) noexcept {
    const std::string k = toLowerAscii(key);
    if (k == "auto") {
        out = ComputeBackend::Auto;
        return true;
    }
    if (k == "cpu") {
        out = ComputeBackend::Cpu;
        return true;
    }
    if (k == "apple" || k == "accelerate" || k == "amx") {
        out = ComputeBackend::AppleAccelerate;
        return true;
    }
    if (k == "metal" || k == "apple_metal" || k == "gpu") {
        out = ComputeBackend::AppleMetal;
        return true;
    }
    if (k == "nvidia" || k == "cuda" || k == "cublas") {
        out = ComputeBackend::NvidiaCuda;
        return true;
    }
    if (k == "intel" || k == "mkl" || k == "onemkl") {
        out = ComputeBackend::IntelOneMkl;
        return true;
    }
    return false;
}

MatMulBContext::~MatMulBContext() {
    reset();
}

MatMulBContext::MatMulBContext(MatMulBContext&& other) noexcept
    : m_backend(other.m_backend)
    , m_N(other.m_N)
    , m_K(other.m_K)
    , m_impl(other.m_impl) {
    other.m_backend = ComputeBackend::Cpu;
    other.m_N = 0;
    other.m_K = 0;
    other.m_impl = nullptr;
}

MatMulBContext& MatMulBContext::operator=(MatMulBContext&& other) noexcept {
    if (this != &other) {
        reset();
        m_backend = other.m_backend;
        m_N = other.m_N;
        m_K = other.m_K;
        m_impl = other.m_impl;
        other.m_backend = ComputeBackend::Cpu;
        other.m_N = 0;
        other.m_K = 0;
        other.m_impl = nullptr;
    }
    return *this;
}

void MatMulBContext::reset() noexcept {
    if (m_impl) {
#if defined(FIC_HAVE_CUDA)
        if (m_backend == ComputeBackend::NvidiaCuda) {
            detail::destroyCudaBContext(m_impl);
        }
#endif
        m_impl = nullptr;
    }
    m_backend = ComputeBackend::Cpu;
    m_N = 0;
    m_K = 0;
}

bool MatMulBContext::init(
    ComputeBackend backend,
    int N,
    int K,
    const float* B,
    std::string* errorOut) {

    reset();
    if (N <= 0 || K <= 0 || !B) {
        if (errorOut) {
            *errorOut = "Invalid matrix B dimensions or null pointer.";
        }
        return false;
    }

    const ComputeBackend resolved = resolveBackend(backend);
    if (resolved == ComputeBackend::NvidiaCuda) {
#if defined(FIC_HAVE_CUDA)
        void* raw = detail::createCudaBContext(N, K, B, errorOut);
        if (!raw) {
            return false;
        }
        m_backend = resolved;
        m_N = N;
        m_K = K;
        m_impl = raw;
        return true;
#else
        if (errorOut) {
            *errorOut = "NVIDIA CUDA backend is not compiled in.";
        }
        return false;
#endif
    }

    // CPU BLAS backends (Apple Accelerate / Intel oneMKL) read host memory directly.
    return true;
}

bool matMulNT(
    ComputeBackend backend,
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut,
    MatMulBContext* ctx) {

    if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !C) {
        if (errorOut) {
            *errorOut = "Invalid matrix dimensions or null pointer.";
        }
        return false;
    }

    const ComputeBackend resolved = resolveBackend(backend);

    switch (resolved) {
    case ComputeBackend::AppleAccelerate: {
#if defined(FIC_HAVE_ACCELERATE) && defined(__APPLE__)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            M,
            N,
            K,
            1.0f,
            A,
            K,
            B,
            K,
            0.0f,
            C,
            N);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        return true;
#else
        if (errorOut) {
            *errorOut = "Apple Accelerate backend is not compiled in.";
        }
        return false;
#endif
    }

    case ComputeBackend::IntelOneMkl: {
#if defined(FIC_HAVE_MKL)
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            M,
            N,
            K,
            1.0f,
            A,
            K,
            B,
            K,
            0.0f,
            C,
            N);
        return true;
#else
        if (errorOut) {
            *errorOut = "Intel oneMKL backend is not compiled in.";
        }
        return false;
#endif
    }

    case ComputeBackend::NvidiaCuda: {
#if defined(FIC_HAVE_CUDA)
        if (ctx && ctx->valid()
            && ctx->backend() == ComputeBackend::NvidiaCuda
            && ctx->rowsB() == N && ctx->colsB() == K) {
            return detail::cudaMatMulNTWithContext(ctx->rawImpl(), M, N, K, A, C, errorOut);
        }
        return detail::cudaMatMulNT(M, N, K, A, B, C, errorOut);
#else
        (void)ctx;
        if (errorOut) {
            *errorOut = "NVIDIA CUDA backend is not compiled in.";
        }
        return false;
#endif
    }

    case ComputeBackend::Auto:
    case ComputeBackend::Cpu:
    case ComputeBackend::AppleMetal:
    default:
        return false;
    }
}

bool encodePlaneMetal(
    const float* pixels,
    int width,
    int height,
    int rangeSize,
    int domainStep,
    float maxScale,
    std::vector<BlockTransform>& outTransforms,
    const std::function<void(int, int)>& onProgress,
    const std::atomic<bool>* cancelFlag,
    std::string* errorOut) {

#if defined(FIC_HAVE_METAL) && defined(__APPLE__)
    return detail::encodePlaneMetalImpl(
        pixels,
        width,
        height,
        rangeSize,
        domainStep,
        maxScale,
        outTransforms,
        onProgress,
        cancelFlag,
        errorOut);
#else
    (void)pixels;
    (void)width;
    (void)height;
    (void)rangeSize;
    (void)domainStep;
    (void)maxScale;
    (void)outTransforms;
    (void)onProgress;
    (void)cancelFlag;
    if (errorOut) {
        *errorOut = "Apple Metal backend is not compiled in.";
    }
    return false;
#endif
}

} // namespace fic
