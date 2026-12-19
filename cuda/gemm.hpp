// gemm.hpp — GEMM entry points.
//
// All routines compute row-major C = A @ B where
//   A is (M x K), B is (K x N), C is (M x N).
// Pointers are to raw float buffers (host for the CPU ref, device for CUDA).

#pragma once

namespace lt {

// CPU reference (naive triple loop). Correctness baseline — not optimized.
void gemm_cpu(const float* A, const float* B, float* C, int M, int N, int K);

#ifdef LT_WITH_CUDA
// Naive CUDA GEMM: one thread per output element, all reads from global memory.
void gemm_cuda_naive(const float* dA, const float* dB, float* dC, int M, int N, int K);

// Tiled CUDA GEMM: shared-memory tiling to reuse loaded data across a thread block.
void gemm_cuda_tiled(const float* dA, const float* dB, float* dC, int M, int N, int K);
#endif

}  // namespace lt
