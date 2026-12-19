// gemm_cpu.cpp — CPU reference GEMM.
//
// Row-major C(MxN) = A(MxK) @ B(KxN) with a plain triple loop. This is the
// correctness baseline every CUDA kernel is checked against.

#include "gemm.hpp"

namespace lt {

void gemm_cpu(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[m*K + k] * B[k*N + n];
            }
            C[m*N + n] = acc;
        }
    }
}

}  // namespace lt
