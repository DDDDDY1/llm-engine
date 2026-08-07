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
kernels. `run_sweep.ps1` sweeps sizes to show where working sets fall out of L2 and the
tiled kernel's shared-memory reuse starts to pay.

## Roadmap

- Register tiling / micro-tiles per thread (and a cuBLAS column in the benchmark)
- Real attention over the paged KV cache
- A custom PyTorch op wrapping the best kernel
