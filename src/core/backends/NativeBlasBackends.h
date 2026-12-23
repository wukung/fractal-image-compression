#pragma once

#include <string>

namespace fic::detail {

#if defined(FIC_HAVE_ACCELERATE) && defined(__APPLE__)
bool accelerateMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut);
#endif

#if defined(FIC_HAVE_MKL)
bool oneMklMatMulNT(
    int M,
    int N,
    int K,
    const float* A,
    const float* B,
    float* C,
    std::string* errorOut);
#endif

} // namespace fic::detail
