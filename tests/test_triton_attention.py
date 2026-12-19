"""Triton paged decode attention vs the PyTorch reference, and the engine end to end on the Triton path.

Needs a CUDA GPU and triton (e.g. Colab T4). Skipped elsewhere. To check the kernel's logic on a CPU,
run with TRITON_INTERPRET=1 and an installed triton: the kernel test then runs in Triton's interpreter.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"
kernel_ok = HAVE_TRITON and (torch.cuda.is_available() or INTERPRET)
gpu_ok = HAVE_TRITON and torch.cuda.is_available() and not INTERPRET


def reference(q, kc, vc, bt, cl):
    B, H, D = q.shape
    _, bs, Hk, _ = kc.shape
    L = bt.shape[1] * bs
    k = kc[bt.long()].reshape(B, L, Hk, D).transpose(1, 2).repeat_interleave(H // Hk, 1).float()
    v = vc[bt.long()].reshape(B, L, Hk, D).transpose(1, 2).repeat_interleave(H // Hk, 1).float()
    mask = (torch.arange(L, device=q.device)[None, :] < cl[:, None])[:, None, None, :]
    return torch.nn.functional.scaled_dot_product_attention(q[:, :, None].float(), k, v, attn_mask=mask)[:, :, 0]


@pytest.mark.skipif(not kernel_ok, reason="needs triton and a CUDA GPU (or TRITON_INTERPRET=1)")
@pytest.mark.parametrize("B,H,Hk,D,bs,lens,dtype", [
    (3, 9, 3, 64, 16, [5, 40, 17], torch.float32),      # SmolLM2 head layout, GQA 3:1
    (2, 4, 4, 48, 4, [1, 9], torch.float32),            # MHA, head dim not a power of two
    (4, 8, 2, 64, 16, [16, 32, 33, 64], torch.float16),  # block-boundary lengths, fp16 cache
])
def test_kernel_matches_reference(B, H, Hk, D, bs, lens, dtype):
    from minivllm.kernels.paged_attention import paged_decode_attention
    torch.manual_seed(0)
    nb = 32
    kc = torch.randn(nb, bs, Hk, D, device=DEVICE, dtype=dtype)
    vc = torch.randn(nb, bs, Hk, D, device=DEVICE, dtype=dtype)
    q = torch.randn(B, H, D, device=DEVICE, dtype=dtype)
    perm = torch.randperm(nb).tolist()                  # scattered physical blocks exercise the gather
    maxb = max((n + bs - 1) // bs for n in lens)
    bt = torch.zeros(B, maxb, dtype=torch.int32)
    for b, n in enumerate(lens):
        for j in range((n + bs - 1) // bs):
            bt[b, j] = perm.pop()
    bt, cl = bt.to(DEVICE), torch.tensor(lens, device=DEVICE)
    out = paged_decode_attention(q, kc, vc, bt, cl).float()
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(out, reference(q, kc, vc, bt, cl), atol=tol, rtol=tol)


@pytest.mark.skipif(not gpu_ok, reason="needs a CUDA GPU and triton")
def test_engine_triton_matches_torch_backend():
    """fp16 on GPU: the Triton and torch decode paths must agree token for token (greedy)."""
    from test_minivllm import PROMPTS, model_dir, tokenizer
    from minivllm import EngineConfig, LlamaForCausalLM, LLMEngine, SamplingParams

    model = LlamaForCausalLM.from_pretrained(model_dir(), dtype=torch.float16, device="cuda")
    outs = {}
    for backend in ("torch", "triton"):
        engine = LLMEngine(model, EngineConfig(block_size=16, num_blocks=64, attention_backend=backend), tokenizer())
        outs[backend] = engine.generate(PROMPTS, SamplingParams(max_tokens=24, ignore_eos=True))
    agree = [a["token_ids"] == b["token_ids"] for a, b in zip(outs["torch"], outs["triton"])]
    # fp16 rounding can flip a near-tie argmax late in a sequence; require the first 8 tokens everywhere
    # and full agreement on most prompts.
    for a, b in zip(outs["torch"], outs["triton"]):
        assert a["token_ids"][:8] == b["token_ids"][:8]
    assert sum(agree) >= len(agree) - 1, agree
