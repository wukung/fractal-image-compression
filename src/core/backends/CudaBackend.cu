#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <new>
#include <string>

namespace fic::detail {

struct CudaBContext {
    cublasHandle_t handle = nullptr;
    float* dB = nullptr;
    float* dA = nullptr;
    float* dC = nullptr;
    std::size_t capA = 0;
    std::size_t capC = 0;
    int N = 0;
    int K = 0;

    ~CudaBContext() {
        if (handle) {
            cublasDestroy(handle);
            handle = nullptr;
        }
        if (dA) {
            cudaFree(dA);
            dA = nullptr;
        }
        if (dB) {
            cudaFree(dB);
            dB = nullptr;
        }
        if (dC) {
            cudaFree(dC);
            dC = nullptr;
        }
    }

    bool ensureHandle(std::string* errorOut) {
        if (handle) {
            return true;
        }
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            handle = nullptr;
            if (errorOut) *errorOut = "cublasCreate failed.";
            return false;
        }
        return true;
    }

    static bool ensureBuffer(float*& ptr, std::size_t& cap, std::size_t neededBytes) {
        if (cap >= neededBytes && ptr != nullptr) {
            return true;
        }
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (cudaMalloc(&ptr, neededBytes) != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            cudaGetLastError();
            return false;
        }
        cap = neededBytes;
        return true;
    }
};

bool probeCudaDevice(std::string& deviceNameOut) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        deviceNameOut = prop.name;
    } else {
        cudaGetLastError();
    }
    return true;
}

void* createCudaBContext(int N, int K, const float* B, std::string* errorOut) {
    if (N <= 0 || K <= 0 || !B) {
        if (errorOut) *errorOut = "Invalid matrix B dimensions or null pointer.";
        return nullptr;
    }

    CudaBContext* ctx = new (std::nothrow) CudaBContext();
    if (!ctx) {
        if (errorOut) *errorOut = "Failed to allocate CudaBContext.";
        return nullptr;
    }
    ctx->N = N;
    ctx->K = K;

    if (!ctx->ensureHandle(errorOut)) {
        delete ctx;
        return nullptr;
    }

    const std::size_t bytesB = static_cast<std::size_t>(N) * K * sizeof(float);
    if (cudaMalloc(&ctx->dB, bytesB) != cudaSuccess) {
        cudaGetLastError();
        if (errorOut) *errorOut = "cudaMalloc for domain pool failed.";
        delete ctx;
        return nullptr;
    }

    if (cudaMemcpy(ctx->dB, B, bytesB, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (errorOut) *errorOut = "cudaMemcpy H2D for domain pool failed.";
        delete ctx;
        return nullptr;
    }

    return ctx;
}

void destroyCudaBContext(void* raw) noexcept {
    delete static_cast<CudaBContext*>(raw);
}

bool cudaMatMulNTWithContext(
    void* rawCtx,
    int M,
    int N,
    int K,
    const float* A,
    float* C,
    std::string* errorOut) {

    auto* ctx = static_cast<CudaBContext*>(rawCtx);
    if (!ctx || !ctx->dB || ctx->N != N || ctx->K != K) {
        if (errorOut) *errorOut = "Invalid or mismatched CudaBContext.";
        return false;
    }

    if (!ctx->ensureHandle(errorOut)) {
        return false;
    }

    const std::size_t bytesA = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t bytesC = static_cast<std::size_t>(M) * N * sizeof(float);

    if (!CudaBContext::ensureBuffer(ctx->dA, ctx->capA, bytesA)
        || !CudaBContext::ensureBuffer(ctx->dC, ctx->capC, bytesC)) {
        if (errorOut) *errorOut = "cudaMalloc for tile buffers failed.";
        return false;
    }

    if (cudaMemcpy(ctx->dA, A, bytesA, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (errorOut) *errorOut = "cudaMemcpy H2D for range tile failed.";
        return false;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Row-major C(MxN) = A(MxK) * B(NxK)^T is equivalent to
    // Column-major C^T(NxM) = B^T(NxK) * A(KxM)
    if (cublasSgemm(
            ctx->handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            ctx->dB,
            K,
            ctx->dA,
            K,
            &beta,
            ctx->dC,
            N) != CUBLAS_STATUS_SUCCESS) {
        // Destroy handle on error so a potentially invalidated handle is not reused.
        cublasDestroy(ctx->handle);
        ctx->handle = nullptr;
        if (errorOut) *errorOut = "cublasSgemm failed.";
        return false;
    }

    if (cudaMemcpy(C, ctx->dC, bytesC, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        if (errorOut) *errorOut = "cudaMemcpy D2H for dot-product tile failed.";
        return false;
    }

    return true;
}

bool cudaMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut) {

    void* raw = createCudaBContext(N, K, B, errorOut);
    if (!raw) {
        return false;
    }
    const bool ok = cudaMatMulNTWithContext(raw, M, N, K, A, C, errorOut);
    destroyCudaBContext(raw);
    return ok;
}

} // namespace fic::detail
