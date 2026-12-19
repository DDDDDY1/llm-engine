// gemm.cu — CUDA GEMM kernels: naive and shared-memory tiled.
//
// Row-major C(MxN) = A(MxK) @ B(KxN).
// The benchmark (bench/bench_gemm.cu) checks each kernel against the CPU reference
// and prints GFLOPS.

#include <cstdio>
#include "gemm.hpp"

namespace lt {

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t err_ = (expr);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

// Naive kernel — one thread computes one C[row,col], reading A and B straight
// from global memory. Every element of A is re-read N times (and B, M times),
// so this is bandwidth-bound; it's the baseline the tiled kernel improves on.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row*K + k] * B[k*N + col];
    }
    C[row * N + col] = acc;
}

void gemm_cuda_naive(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    naive_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

// Tiled kernel — shared-memory staging. Each TILE x TILE thread block cooperatively
// loads one tile of A and one of B into shared memory, so each global element is
// read once per tile instead of once per output element. The first __syncthreads()
// guarantees the tile is fully loaded before use; the second guarantees everyone is
// done reading before the next iteration overwrites it.
//
// All threads execute the whole loop (even out-of-range ones, loading zeros) —
// __syncthreads() inside a divergent branch is undefined behavior.
constexpr int TILE = 16;

__global__ void tiled_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;   // column of A this thread loads
        int b_row = t * TILE + ty;   // row of B this thread loads
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

void gemm_cuda_tiled(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    tiled_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace lt
