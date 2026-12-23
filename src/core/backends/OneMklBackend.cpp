#include "core/backends/NativeBlasBackends.h"

#include <mkl.h>

#include <string>

namespace fic::detail {

bool oneMklMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* /*errorOut*/) {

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
}

} // namespace fic::detail
