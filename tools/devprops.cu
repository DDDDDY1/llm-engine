// devprops.cu — print the GPU facts the L2-residency analysis needs.
//
//   nvcc -o devprops tools/devprops.cu && ./devprops
//
// No profiler, no injection — just queries the driver. Gives you the L2 size and
// SM count to put on the Milestone-3 slide next to the working-set table, plus a
// per-N "fits in L2?" table (working set = A+B+C = 3 * N^2 * 4 bytes).

#include <cstdio>
#include <cuda_runtime.h>

int main() {
    cudaDeviceProp p;
    cudaError_t err = cudaGetDeviceProperties(&p, 0);
    if (err != cudaSuccess) {
        std::printf("cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    std::printf("GPU:                %s\n", p.name);
    std::printf("Compute capability: %d.%d  (sm_%d%d)\n", p.major, p.minor, p.major, p.minor);
    std::printf("L2 cache:           %.1f MB  (%d bytes)\n",
                p.l2CacheSize / (1024.0 * 1024.0), p.l2CacheSize);
    std::printf("SMs:                %d\n", p.multiProcessorCount);
    std::printf("Global memory:      %.1f GB\n", p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // For each square GEMM size, the working set is A+B+C = 3 * N^2 * 4 bytes.
    std::printf("\n  N      working set (3*N^2*4)   fits in L2?\n");
    for (int N : {512, 1024, 2048, 4096}) {
        double ws_mb = 3.0 * double(N) * N * 4.0 / (1024.0 * 1024.0);
        bool fits = (3.0 * double(N) * N * 4.0) <= p.l2CacheSize;
        std::printf("  %-5d  %8.1f MB              %s\n", N, ws_mb, fits ? "yes" : "NO (spills to DRAM)");
    }
    return 0;
}
