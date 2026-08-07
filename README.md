# llm-engine

Core building blocks of an LLM inference engine, implemented from scratch in **C++17 / CUDA**
to understand how systems like vLLM work under the hood:

- **Strided tensor library** ([include/tensor.hpp](include/tensor.hpp)) — reference-counted
  storage shared across views; shape/stride/offset metadata makes `transpose` and `reshape`
  O(1) zero-copy operations (PyTorch-style).
- **CUDA GEMM kernels** ([kernels/gemm.cu](kernels/gemm.cu)) — naive and shared-memory tiled,
  benchmarked against a CPU reference with CUDA-event timing and GFLOPS reporting.
- **Paged KV cache** ([include/kv_cache.hpp](include/kv_cache.hpp)) — vLLM-style
  PagedAttention bookkeeping: fixed-size blocks in a shared pool, per-sequence block tables
  (the OS-page-table idea applied to KV memory).
- **Continuous-batching scheduler** ([include/scheduler.hpp](include/scheduler.hpp)) —
  iteration-level batching à la Orca/vLLM: FIFO admission with worst-case block reservation,
  per-step decode, immediate retirement and block reuse — so more requests stream through
  than fit in memory at once.

**Scope, honestly:** each component is implemented and tested in isolation; they are not yet
wired into a running model (no weights or attention math). The KV cache stores token ids
rather than K/V vectors — the paging/bookkeeping logic is what's being built here, and it is
identical to the real thing.

## Layout

| Path | What it is |
|------|------------|
| `include/tensor.hpp` | `Tensor`: shapes, strides, views, contiguity |
| `include/kv_cache.hpp` | `PagedKVCache` + `Sequence` block tables |
| `include/scheduler.hpp` | `Scheduler`: continuous batching over the paged cache |
| `kernels/gemm.cu` | naive + tiled CUDA GEMM |
| `kernels/gemm_cpu.cpp` | single-threaded reference GEMM (correctness baseline) |
| `bench/bench_gemm.cu` | correctness check + GFLOPS benchmark (CUDA events) |
| `tests/` | behavioral specs for tensor, KV cache, scheduler |
| `tools/devprops.cu` | prints device properties (SMs, L2 size, bandwidth) |
| `run_sweep.ps1` | GEMM size sweep for cache-effect analysis |

## Build

Requires CMake ≥ 3.18. CUDA is **optional** — without a CUDA toolkit the tensor, KV cache,
and scheduler tests still build and run.

```powershell
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89   # 86 Ampere / 89 Ada / 90 Hopper
cmake --build build --config Release
ctest --test-dir build -C Release                   # tensor, KV cache, scheduler tests
```

## Benchmark

```powershell
./build/Release/bench_gemm.exe 1024 1024 1024   # M N K
```

Prints max abs error vs the CPU reference and achieved GFLOPS for the naive and tiled
kernels. `run_sweep.ps1` sweeps sizes.

### Results (RTX 4090, FP32, square M=N=K)

| size  | naive GFLOPS | tiled GFLOPS | tiled/naive |
|-------|-------------:|-------------:|------------:|
| 512   | 4,579 | 4,077 | 0.89x |
| 1024  | 4,694 | 4,144 | 0.88x |
| 2048  | 5,071 | 4,458 | 0.88x |
| 4096  | 5,200 | 4,627 | 0.89x |
| 8192  | 3,641 | 4,223 | **1.16x** |
| 16384 | 3,388 | 3,617 | 1.07x |

The crossover is the L2 cache. One matrix's working set is `N² × 4` bytes: at N ≤ 4096
(≤ 64 MB) it fits in the 4090's 72 MB L2, so the naive kernel's redundant global loads
are mostly L2 hits and shared-memory tiling only adds `__syncthreads()` overhead. At
N = 8192 (256 MB/matrix) the working set spills to DRAM: naive loses ~30% while the
tiled kernel's explicit reuse holds — and tiling starts to win.

Neither kernel is close to cuBLAS: with one output element per thread, both are limited
by operand bandwidth per FLOP. Register tiling (a per-thread micro-tile) is the next
step — see roadmap.

## Roadmap

- Register tiling / micro-tiles per thread (and a cuBLAS column in the benchmark)
- Real attention over the paged KV cache
- A custom PyTorch op wrapping the best kernel
