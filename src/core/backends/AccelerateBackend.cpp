#include "core/backends/NativeBlasBackends.h"

#include <Accelerate/Accelerate.h>

#include <string>

namespace fic::detail {

bool accelerateMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* /*errorOut*/) {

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
}

} // namespace fic::detail
