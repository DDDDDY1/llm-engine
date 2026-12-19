# llm-engine

A small LLM serving engine built bottom-up, to understand how systems like vLLM work by building
each layer: a **C++17 control plane** (paged KV block manager + continuous-batching scheduler, bound
into Python with pybind11), a **PyTorch model runner** for a real Llama-family checkpoint, and
**GPU kernels** (a Triton PagedAttention decode kernel the engine calls, plus standalone CUDA GEMMs).

Greedy output matches Hugging Face `transformers` token for token, on either scheduler backend and
when sequences are preempted and recomputed.

```
                 generate(prompts, SamplingParams)                    minivllm/engine.py
                                 │
     ┌───────────────────────────┴───────────────────────────┐
     │ control plane: who runs this step, which KV blocks     │  csrc/  (C++17, pybind11)
     │ ServingScheduler · BlockManager · preemption           │  or minivllm/scheduler.py (same policy)
     └───────────────────────────┬───────────────────────────┘
                                 │ batch, block tables, slot_mapping
     ┌───────────────────────────┴───────────────────────────┐
     │ model runner: flat token batch, paged K/V cache        │  minivllm/model.py (PyTorch)
     │ packed prefill (cu_seqlens) · paged decode             │
     └───────────────────────────┬───────────────────────────┘
                                 │ decode attention backend
     ┌───────────────────────────┴───────────────────────────┐
     │ kernels: Triton paged attention (block-table gather,   │  minivllm/kernels/  (Triton)
     │ online softmax)  ·  torch reference                    │  cuda/  (standalone CUDA GEMMs)
     └────────────────────────────────────────────────────────┘
```

A request's path through these layers, step by step: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results (RTX 4090)

Measured with [`benchmarks/bench_serving.py`](benchmarks/bench_serving.py) on SmolLM2-135M, fp16.

**Continuous vs static batching:** 64 requests with skewed output lengths (25–256 tokens), 16 slots.

| policy | scheduler | time | tokens/s | engine steps | mean decode batch |
|---|---|---:|---:|---:|---:|
| static (next batch waits for the slowest) | py / C++ | 22.0 s | 415 | 1024 | 8.9 |
| **continuous** (freed slot refilled next step) | py / C++ | **15.1 s** | **605** | 690 | 13.7 |

**1.46× throughput** from keeping the batch full. Both scheduler backends make identical decisions,
so they take the same number of steps (absolute throughput is bound by Python per-step overhead on a
135M model, which is why it is far below vLLM's).

**Decode attention, one step:** 9 query / 3 KV heads, head dim 64, 16-token blocks.

| batch | context | torch gather + SDPA | Triton paged kernel | speedup |
|---:|---:|---:|---:|---:|
| 8 | 256 | 182 µs | 42 µs | 4.3× |
| 32 | 512 | 147 µs | 57 µs | 2.6× |
| 64 | 1024 | 1057 µs | 160 µs | 6.6× |
| 64 | 2048 | 2145 µs | 226 µs | 9.5× |

The torch path first copies every sequence's blocks into a dense tensor; the kernel follows the block
table in place. At batch 64 × 2048 it reads ~100 MB of K/V in 226 µs, about 445 GB/s or 44% of the
4090's DRAM bandwidth: one program per (sequence, head) with no split over long contexts, which is
what vLLM's paged_attention_v2 adds.

**CUDA GEMM** (FP32, square, naive vs shared-memory tiled): see [cuda/](#cuda-gemm-and-the-l2-crossover) below.

## Layout

| Path | Layer | What it is |
|---|---|---|
| [`csrc/include/serving_scheduler.hpp`](csrc/include/serving_scheduler.hpp) | control plane | on-demand allocation, FCFS admission by token budget / batch cap / free blocks, preempt-youngest with recompute |
| [`csrc/include/block_manager.hpp`](csrc/include/block_manager.hpp) | control plane | block pool, free list, per-sequence block tables, slot mapping; owns no K/V data |
| [`csrc/bindings.cpp`](csrc/bindings.cpp) | control plane | pybind11 module `minivllm._lt_core`; only ids, lengths, tables and slots cross the boundary |
| [`csrc/include/tensor.hpp`, `kv_cache.hpp`, `scheduler.hpp`](csrc/include/) | foundations | strided tensor with zero-copy views; the first paged cache and worst-case-reserving scheduler these grew from |
| [`minivllm/engine.py`](minivllm/engine.py) | engine | `step()` = schedule → build flat batch → forward → sample → postprocess; `generate()` |
| [`minivllm/model.py`](minivllm/model.py) | model runner | Llama (RMSNorm, RoPE, GQA, SwiGLU) from safetensors; K/V written by `slot_mapping`; packed prefill with a block-diagonal causal mask from `cu_seqlens`; paged decode |
| [`minivllm/scheduler.py`](minivllm/scheduler.py), [`block_manager.py`](minivllm/block_manager.py) | control plane | the same policy in Python (reference; `scheduler_backend="py"`) |
| [`minivllm/cpp_backend.py`](minivllm/cpp_backend.py) | binding | adapts the C++ scheduler to the engine (`scheduler_backend="cpp"`) |
| [`minivllm/kernels/paged_attention.py`](minivllm/kernels/paged_attention.py) | kernel | Triton paged decode attention: GQA, per-sequence context, fp32 online softmax (`attention_backend="triton"`) |
| [`minivllm/sampler.py`](minivllm/sampler.py) | engine | greedy / temperature / top-k / top-p per request |
| [`cuda/`](cuda/) | kernels | naive and tiled CUDA GEMM + CPU reference |
| [`benchmarks/`](benchmarks/) | — | `bench_serving.py` (batching policy, attention kernel), `bench_gemm.cu`, `run_sweep.ps1` |
| [`tests/`](tests/), [`csrc/tests/`](csrc/tests/) | — | pytest (engine vs HF, C++/Python scheduler parity, Triton kernel) and C++ ctest specs |

## Build and test

```bash
pip install -e ".[test]"         # builds the C++ extension (needs a C++17 compiler); add ".[gpu]" for triton
python -m pytest tests -q        # ~15 s on CPU; Triton tests run when a CUDA GPU is present

cmake -S . -B build -DUSE_CUDA=OFF && cmake --build build --config Release
ctest --test-dir build -C Release            # C++ specs: tensor, kv cache, schedulers

python examples/minivllm_generate.py --scheduler cpp            # CPU, small pool to show a preemption
python examples/minivllm_generate.py --device cuda --attention triton
python benchmarks/bench_serving.py                               # the tables above
```

What the tests pin down:

- **Engine vs Hugging Face** ([tests/test_minivllm.py](tests/test_minivllm.py)): prefill logits at every
  position (< 1e-3, fp32); packed prompts equal each prompt run alone; batched greedy generation equal
  token for token; the same under forced preemption; a freed slot refilled while long requests still
  decode. Engine tests run on both scheduler backends.
- **Scheduler parity** ([tests/test_scheduler_parity.py](tests/test_scheduler_parity.py)): C++ and
  Python schedulers driven by 40 random workloads make identical decisions every step (batch,
  prefill/decode, block tables, preemptions, finish order).
- **C++ specs** ([csrc/tests/](csrc/tests/)): allocator growth at block boundaries and strong failure
  guarantee, preempt-youngest, EOS, slot refill, 200 randomized runs with leak checks.
- **Triton kernel** ([tests/test_triton_attention.py](tests/test_triton_attention.py)): matches the
  reference for GQA, odd head size and block-boundary lengths in fp32/fp16; the engine on the Triton
  path generates the same tokens as on the torch path.

## Not implemented (vLLM has these)

Chunked prefill (prefill slices mixed with decode tokens in one step), prefix caching with
reference-counted shared blocks, swap-to-CPU preemption, CUDA graphs for the decode step, a fused
varlen prefill kernel (prefill builds an N×N mask in PyTorch), split-K decode for long contexts,
tensor parallelism.

## CUDA GEMM and the L2 crossover

[`cuda/gemm.cu`](cuda/gemm.cu): naive and shared-memory tiled kernels, benchmarked against a CPU
reference with CUDA-event timing (`bench_gemm`, built when CMake finds CUDA).

```powershell
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build --config Release
./build/Release/bench_gemm.exe 1024 1024 1024        # M N K;  benchmarks/run_sweep.ps1 sweeps sizes
```

RTX 4090, FP32, square M = N = K:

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
tiled kernel's explicit reuse holds — and tiling starts to win. Neither kernel is close to
cuBLAS: with one output element per thread, both are limited by operand bandwidth per FLOP;
register tiling (a per-thread micro-tile) is the next step.
