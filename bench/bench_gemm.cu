// bench_gemm.cu — correctness check + GFLOPS benchmark for the GEMM kernels.
//
// Usage: bench_gemm [M] [N] [K]   (defaults 1024 1024 1024)
//
// Reports, for each kernel: max abs error vs the CPU reference and achieved GFLOPS.
// GFLOPS = 2*M*N*K / seconds (each output element is K multiply-adds = 2K flops).
//
// Note: the CPU reference (gemm_cpu) is single-threaded O(n^3) and becomes the bottleneck
// well before the GPU does. So verification is auto-SKIPPED above 2048^3 — correctness is
// already established at small sizes; large runs are for timing only (finding the L2
// crossover). Iterations are also reduced for very large sizes to keep wall-clock sane.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gemm.hpp"

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t err_ = (expr);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

using lt::gemm_cpu;
using lt::gemm_cuda_naive;
using lt::gemm_cuda_tiled;

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        e = std::fmax(e, std::fabs(double(a[i]) - double(b[i])));
    }
    return e;
}

// Time a device GEMM over `iters` runs with CUDA events; returns avg GFLOPS.
// If host_out is non-null, the result is copied back (for verification); otherwise skipped.
template <typename Fn>
static double bench(Fn fn, const float* dA, const float* dB, float* dC, int M, int N,
                    int K, int iters, std::vector<float>* host_out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    fn(dA, dB, dC, M, N, K);              // warm-up (kernel compile/caches)
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) fn(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double sec_per = (ms / 1000.0) / iters;
    double gflops = (2.0 * M * N * K) / sec_per / 1e9;   // 2.0 first => all-double, no overflow

    if (host_out) {
        CUDA_CHECK(cudaMemcpy(host_out->data(), dC, host_out->size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return gflops;
}

int main(int argc, char** argv) {
    int M = argc > 1 ? std::atoi(argv[1]) : 1024;
    int N = argc > 2 ? std::atoi(argv[2]) : 1024;
    int K = argc > 3 ? std::atoi(argv[3]) : 1024;

    int maxdim = std::max(M, std::max(N, K));
    const int iters = (maxdim >= 8192) ? 5 : 20;
    const bool verify = (M <= 2048 && N <= 2048 && K <= 2048);

    std::printf("GEMM  M=%d N=%d K=%d  (%d timed iters, verify=%s)\n",
                M, N, K, iters, verify ? "yes" : "no");

    std::vector<float> A(size_t(M) * K), B(size_t(K) * N);
    for (auto& x : A) x = float(std::rand()) / RAND_MAX - 0.5f;
    for (auto& x : B) x = float(std::rand()) / RAND_MAX - 0.5f;

    std::vector<float> C_ref;
    if (verify) {
        C_ref.assign(size_t(M) * N, 0.0f);
        gemm_cpu(A.data(), B.data(), C_ref.data(), M, N, K);
    }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> C_out;
    std::vector<float>* out_ptr = nullptr;
    if (verify) { C_out.resize(size_t(M) * N); out_ptr = &C_out; }

    double g_naive = bench(gemm_cuda_naive, dA, dB, dC, M, N, K, iters, out_ptr);
    double e_naive = verify ? max_abs_err(C_out, C_ref) : -1.0;

    double g_tiled = bench(gemm_cuda_tiled, dA, dB, dC, M, N, K, iters, out_ptr);
    double e_tiled = verify ? max_abs_err(C_out, C_ref) : -1.0;

    std::printf("\n%-14s %12s %14s\n", "kernel", "GFLOPS", "max_abs_err");
    if (verify) {
        std::printf("%-14s %12.1f %14.2e\n", "cuda_naive", g_naive, e_naive);
        std::printf("%-14s %12.1f %14.2e\n", "cuda_tiled", g_tiled, e_tiled);
    } else {
        std::printf("%-14s %12.1f %14s\n", "cuda_naive", g_naive, "skipped");
        std::printf("%-14s %12.1f %14s\n", "cuda_tiled", g_tiled, "skipped");
    }
    std::printf("\nspeedup (tiled/naive): %.2fx\n", g_tiled / g_naive);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
