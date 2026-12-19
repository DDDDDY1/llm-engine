"""Serve a handful of prompts with minivllm and print the outputs plus what the scheduler did.

    python examples/minivllm_generate.py                       # SmolLM2-135M on CPU
    python examples/minivllm_generate.py --scheduler cpp            # C++ control plane (pip install -e . first)
    python examples/minivllm_generate.py --device cuda --attention triton --num-blocks 64
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minivllm import EngineConfig, LLMEngine, SamplingParams  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In a hole in the ground there lived a hobbit.",
    "The three primary colors are",
    "Once upon a time,",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):",
]

p = argparse.ArgumentParser()
p.add_argument("--model", default=None, help="local HF checkpoint dir (default: download SmolLM2-135M)")
p.add_argument("--device", default="cpu")
p.add_argument("--block-size", type=int, default=16)
p.add_argument("--num-blocks", type=int, default=12, help="small on purpose, to show preemption")
p.add_argument("--max-num-seqs", type=int, default=4)
p.add_argument("--max-tokens", type=int, default=48)
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--scheduler", choices=["py", "cpp"], default="py")
p.add_argument("--attention", choices=["torch", "triton"], default="torch")
args = p.parse_args()

model_dir = args.model
if model_dir is None:
    from huggingface_hub import snapshot_download
    model_dir = snapshot_download("HuggingFaceTB/SmolLM2-135M", allow_patterns=["*.json", "*.safetensors", "*.txt"])

cfg = EngineConfig(block_size=args.block_size, num_blocks=args.num_blocks, max_num_seqs=args.max_num_seqs,
                   scheduler_backend=args.scheduler, attention_backend=args.attention)
dtype = torch.float16 if args.device == "cuda" else torch.float32
engine = LLMEngine.from_pretrained(model_dir, cfg, dtype=dtype, device=args.device)
print(f"KV cache: {cfg.num_blocks} blocks x {cfg.block_size} tokens = {engine.kv_bytes / 2**20:.1f} MiB")

t0 = time.perf_counter()
outs = engine.generate(PROMPTS, SamplingParams(temperature=args.temperature, top_p=0.9, max_tokens=args.max_tokens))
dt = time.perf_counter() - t0

for prompt, o in zip(PROMPTS, outs):
    print("-" * 80)
    print(repr(prompt), "->", repr(o["text"]), f"[preempted {o['num_preemptions']}x]" if o["num_preemptions"] else "")
st = engine.stats
gen = sum(len(o["token_ids"]) for o in outs)
print("-" * 80)
print(f"{gen} tokens in {dt:.2f}s ({gen / dt:.1f} tok/s) | prefill steps {st.prefill_steps}, decode steps {st.decode_steps}, "
      f"max batch {st.max_batch}, preemptions {engine.scheduler.num_preemptions}")
