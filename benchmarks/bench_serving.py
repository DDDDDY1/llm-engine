"""Serving benchmark: what the engine's design buys, measured.

    python benchmarks/bench_serving.py                     # GPU if available, else CPU (small workload)
    python benchmarks/bench_serving.py --requests 128 --max-num-seqs 32

Part 1: batching policy. The same workload (random prompt lengths, random output lengths) is served:
  static      requests run in fixed batches of max_num_seqs; the next batch starts only when the slowest
              request of the current one finishes (head-of-line blocking)
  continuous  the engine as designed: a finished request's slot is refilled on the next step
Output lengths vary a lot, so static batching spends many steps with mostly-finished batches.

Part 2: decode attention kernel (GPU only). One decode step's attention for B sequences of context L:
  torch   gather each sequence's blocks into a dense (B, L, h_kv, d) tensor, then SDPA
  triton  minivllm/kernels/paged_attention.py: walk the block table inside the kernel, online softmax
"""
import argparse
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minivllm import EngineConfig, LLMEngine, LlamaForCausalLM, SamplingParams  # noqa: E402


def model_dir(arg):
    if arg:
        return arg
    from huggingface_hub import snapshot_download
    return snapshot_download("HuggingFaceTB/SmolLM2-135M", allow_patterns=["*.json", "*.safetensors", "*.txt"])


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def workload(n, seed, max_prompt, max_out):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        prompt = [rng.randint(100, 20000) for _ in range(rng.randint(8, max_prompt))]
        out = int(rng.choice([0.1, 0.25, 0.5, 1.0]) * max_out)          # skewed: many short, some long
        reqs.append((prompt, SamplingParams(max_tokens=max(out, 4), ignore_eos=True)))
    return reqs


def run(model, tok, cfg, reqs, static, device):
    engine = LLMEngine(model, cfg, tok)
    sync(device)
    t0 = time.perf_counter()
    if static:
        for i in range(0, len(reqs), cfg.max_num_seqs):
            chunk = reqs[i:i + cfg.max_num_seqs]
            engine.generate([p for p, _ in chunk], [sp for _, sp in chunk])
    else:
        engine.generate([p for p, _ in reqs], [sp for _, sp in reqs])
    sync(device)
    dt = time.perf_counter() - t0
    gen = sum(sp.max_tokens for _, sp in reqs)
    st = engine.stats
    mean_decode_batch = st.decode_tokens / max(st.decode_steps, 1)     # one token per sequence per decode step
    return dt, gen, st, mean_decode_batch, engine.scheduler.num_preemptions


def bench_batching(args, device, dtype):
    md = model_dir(args.model)
    model = LlamaForCausalLM.from_pretrained(md, dtype=dtype, device=device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(md)
    reqs = workload(args.requests, 0, args.max_prompt, args.max_out)
    print(f"\n== batching policy | {device} {str(dtype).split('.')[-1]} | {len(reqs)} requests | "
          f"max_num_seqs {args.max_num_seqs} | output lengths {sorted({sp.max_tokens for _, sp in reqs})}")
    print(f"{'policy':<12}{'scheduler':<11}{'time s':>8}{'tok/s':>9}{'steps':>7}{'mean batch':>12}{'preempt':>9}")
    rows = {}
    warm = workload(4, 1, 16, 8)
    run(model, tok, EngineConfig(block_size=16, num_blocks=args.num_blocks, max_num_seqs=4), warm, False, device)
    for static in (True, False):
        for sched in args.schedulers:
            cfg = EngineConfig(block_size=16, num_blocks=args.num_blocks, max_num_seqs=args.max_num_seqs,
                               max_num_batched_tokens=args.max_prompt * args.max_num_seqs + args.max_out,
                               scheduler_backend=sched,
                               attention_backend="triton" if device == "cuda" and args.triton else "torch")
            dt, gen, st, mean_b, pre = run(model, tok, cfg, reqs, static, device)
            name = "static" if static else "continuous"
            rows[(name, sched)] = gen / dt
            print(f"{name:<12}{sched:<11}{dt:>8.2f}{gen / dt:>9.0f}{st.prefill_steps + st.decode_steps:>7}{mean_b:>12.1f}{pre:>9}")
    s = args.schedulers[0]
    print(f"continuous / static throughput: {rows[('continuous', s)] / rows[('static', s)]:.2f}x")


def bench_attention(args, dtype):
    from minivllm.kernels.paged_attention import paged_decode_attention
    from minivllm.model import _repeat_kv
    H, Hk, D, bs = 9, 3, 64, 16                       # SmolLM2-135M's attention shape
    print(f"\n== decode attention | cuda {str(dtype).split('.')[-1]} | h={H} h_kv={Hk} d={D} block={bs} | time per call (us)")
    print(f"{'B':>4}{'context':>9}{'torch gather+SDPA':>19}{'triton paged':>14}{'speedup':>9}")
    for B, L in [(8, 256), (32, 512), (64, 1024), (64, 2048)]:
        nblk = B * (L // bs)
        kc = torch.randn(nblk, bs, Hk, D, device="cuda", dtype=dtype)
        vc = torch.randn_like(kc)
        q = torch.randn(B, H, D, device="cuda", dtype=dtype)
        bt = torch.randperm(nblk, device="cuda").view(B, L // bs)
        cl = torch.full((B,), L, device="cuda")

        def torch_path():
            k = _repeat_kv(kc[bt].reshape(B, L, Hk, D).transpose(1, 2), H // Hk)
            v = _repeat_kv(vc[bt].reshape(B, L, Hk, D).transpose(1, 2), H // Hk)
            m = (torch.arange(L, device="cuda")[None] < cl[:, None])[:, None, None, :]
            return torch.nn.functional.scaled_dot_product_attention(q[:, :, None], k, v, attn_mask=m)

        def triton_path():
            return paged_decode_attention(q, kc, vc, bt, cl)

        times = []
        for fn in (torch_path, triton_path):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / 50 * 1000)
        print(f"{B:>4}{L:>9}{times[0]:>19.1f}{times[1]:>14.1f}{times[0] / times[1]:>8.1f}x")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--requests", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--max-prompt", type=int, default=64)
    p.add_argument("--max-out", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=2048)
    p.add_argument("--schedulers", nargs="+", default=["py", "cpp"])
    p.add_argument("--no-triton", dest="triton", action="store_false", help="use the torch decode path on GPU")
    p.add_argument("--skip-attention", action="store_true")
    args = p.parse_args()
    gpu = args.device == "cuda"
    args.requests = args.requests or (64 if gpu else 16)
    args.max_num_seqs = args.max_num_seqs or (16 if gpu else 4)
    args.max_out = args.max_out or (256 if gpu else 32)
    from minivllm import cpp_backend
    if not cpp_backend.available():
        args.schedulers = [s for s in args.schedulers if s != "cpp"]
    dtype = torch.float16 if gpu else torch.float32
    bench_batching(args, args.device, dtype)
    if gpu and not args.skip_attention:
        bench_attention(args, dtype)


if __name__ == "__main__":
    main()
