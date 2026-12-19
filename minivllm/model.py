"""A Llama-family decoder that reads and writes a paged KV cache.

The module names match Hugging Face's LlamaForCausalLM, so a checkpoint's safetensors load directly.
What differs from a textbook transformer is the input format, which is how vLLM's model runner
feeds a model:

  * There is no batch dimension. A step's tokens from all sequences are flattened into one 1-D
    tensor of N tokens, with an explicit position for each token. No padding anywhere.
  * K and V are not returned. Each layer writes the new tokens' K/V into its slice of the paged cache
    at the physical slots given by `slot_mapping`, and attention reads the cache back.
  * Prefill and decode use different attention paths, chosen by `AttentionMetadata.is_prefill`.

Prefill (several prompts packed into one row):
    tokens     [ a0 a1 a2 | b0 b1 | c0 c1 c2 c3 ]       cu_seqlens = [0, 3, 5, 9]
    attention  causal AND same-sequence: a block-diagonal lower-triangular mask, so b0 never sees a2.
    (A real engine calls a varlen FlashAttention kernel with cu_seqlens and never builds the N x N mask.)

Decode (one new token per running sequence):
    query      the newest token of each sequence
    keys       read from the cache through that sequence's block table, masked past context_len.
    Two backends, chosen with set_attention_backend():
      "torch"   reference: gather the blocks into a dense (B, L, h_kv, d) tensor, then SDPA
      "triton"  minivllm/kernels/paged_attention.py: follows the block table inside the kernel with an
                online softmax, never materializing the gathered K/V (GPU only)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from glob import glob

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# ---- per-step metadata ------------------------------------------------------------------------------
@dataclass
class AttentionMetadata:
    is_prefill: bool
    slot_mapping: torch.Tensor                 # (N,) int64: physical cache slot of each input token
    # prefill
    cu_seqlens: torch.Tensor | None = None     # (B+1,) int64: start offset of each sequence in the packed row
    # decode
    block_tables: torch.Tensor | None = None   # (B, max_blocks) int64, padded with 0 (masked out by context_lens)
    context_lens: torch.Tensor | None = None   # (B,) int64: tokens in the cache for each sequence, incl. the new one


# ---- building blocks --------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE in the rotate-half layout (Hugging Face Llama): dims i and i + d/2 form a pair."""

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        # positions (N,), q (N, h, d), k (N, h_kv, d). Positions are per token, so packed sequences
        # each restart at 0 and a decode token gets its true position len(seq) - 1.
        freqs = positions.float()[:, None] * self.inv_freq.float()[None, :]   # (N, d/2), always fp32
        emb = torch.cat([freqs, freqs], dim=-1)                          # (N, d)
        cos, sin = emb.cos()[:, None, :].to(q.dtype), emb.sin()[:, None, :].to(q.dtype)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class LlamaAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.h_kv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)
        self.rotary = RotaryEmbedding(self.d, cfg.rope_theta)
        # This layer's slice of the paged cache, (num_blocks, block_size, h_kv, d). Set by attach_kv_cache.
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None
        self.decode_backend = "torch"

    def forward(self, x: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata) -> torch.Tensor:
        N = x.shape[0]
        q = self.q_proj(x).view(N, self.h, self.d)
        k = self.k_proj(x).view(N, self.h_kv, self.d)
        v = self.v_proj(x).view(N, self.h_kv, self.d)
        q, k = self.rotary(positions, q, k)

        # 1. Write this step's K/V into the cache. A slot is block_id * block_size + offset, so the
        #    cache viewed as (num_blocks * block_size, h_kv, d) is indexed by slot directly.
        self.k_cache.view(-1, self.h_kv, self.d)[meta.slot_mapping] = k
        self.v_cache.view(-1, self.h_kv, self.d)[meta.slot_mapping] = v

        # 2. Attend.
        if meta.is_prefill:
            o = self._prefill_attention(q, k, v, meta.cu_seqlens)
        else:
            o = self._decode_attention(q, meta.block_tables, meta.context_lens)
        return self.o_proj(o.reshape(N, self.h * self.d))

    def _decode_attention(self, q, block_tables, context_lens):
        if self.decode_backend == "triton":
            from .kernels.paged_attention import paged_decode_attention
            return paged_decode_attention(q, self.k_cache, self.v_cache, block_tables, context_lens)
        return self._decode_attention_torch(q, block_tables, context_lens)

    def _prefill_attention(self, q, k, v, cu_seqlens):
        """Packed prompts. Every sequence here starts at position 0 (no prefix caching, no chunked
        prefill), so the keys a query needs are exactly the tokens fed in this step and the cache
        does not have to be read back."""
        N = q.shape[0]
        lens = cu_seqlens[1:] - cu_seqlens[:-1]
        seg = torch.repeat_interleave(torch.arange(len(lens), device=q.device), lens)     # (N,) sequence id
        idx = torch.arange(N, device=q.device)
        mask = (seg[:, None] == seg[None, :]) & (idx[:, None] >= idx[None, :])            # (N, N) block-diagonal causal
        q = q.transpose(0, 1)[None]                                                        # (1, h, N, d)
        k = _repeat_kv(k.transpose(0, 1), self.h // self.h_kv)[None]                       # (1, h, N, d)
        v = _repeat_kv(v.transpose(0, 1), self.h // self.h_kv)[None]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)                        # (1, h, N, d)
        return o[0].transpose(0, 1)                                                        # (N, h, d)

    def _decode_attention_torch(self, q, block_tables, context_lens):
        """One query per sequence against everything that sequence has cached."""
        B, max_blocks = block_tables.shape
        bs = self.k_cache.shape[1]
        L = max_blocks * bs
        # Gather each sequence's blocks: (B, max_blocks, bs, h_kv, d) -> (B, L, h_kv, d) -> (B, h_kv, L, d).
        k = self.k_cache[block_tables].reshape(B, L, self.h_kv, self.d).transpose(1, 2)
        v = self.v_cache[block_tables].reshape(B, L, self.h_kv, self.d).transpose(1, 2)
        k = _repeat_kv(k, self.h // self.h_kv)                                             # (B, h, L, d)
        v = _repeat_kv(v, self.h // self.h_kv)
        # Slots past context_len are the unused tail of the last block or table padding.
        mask = (torch.arange(L, device=q.device)[None, :] < context_lens[:, None])[:, None, None, :]  # (B,1,1,L)
        o = F.scaled_dot_product_attention(q[:, :, None, :], k, v, attn_mask=mask)        # (B, h, 1, d)
        return o[:, :, 0, :]                                                               # (B, h, d)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA: (..., h_kv, T, d) -> (..., h_kv * n_rep, T, d); query head j reads kv head j // n_rep."""
    if n_rep == 1:
        return x
    *lead, h_kv, T, d = x.shape
    return x[..., :, None, :, :].expand(*lead, h_kv, n_rep, T, d).reshape(*lead, h_kv * n_rep, T, d)


class LlamaMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))   # SwiGLU


class LlamaDecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = LlamaAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = LlamaMLP(cfg)

    def forward(self, x, positions, meta):
        x = x + self.self_attn(self.input_layernorm(x), positions, meta)   # pre-norm residual
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LlamaModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids, positions, meta):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions, meta)
        return self.norm(x)


class LlamaForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = LlamaModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata) -> torch.Tensor:
        """input_ids, positions: (N,). Returns hidden states (N, d); call compute_logits on the rows you need."""
        return self.model(input_ids, positions, meta)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden).float()

    def set_attention_backend(self, name: str) -> None:
        """Decode attention: "torch" (reference, any device) or "triton" (paged kernel, CUDA only)."""
        if name not in ("torch", "triton"):
            raise ValueError(f"unknown attention backend {name!r}")
        if name == "triton" and next(self.parameters()).device.type != "cuda":
            raise ValueError("the triton backend needs the model on a CUDA device")
        for layer in self.model.layers:
            layer.self_attn.decode_backend = name

    # ---- KV cache ----------------------------------------------------------------------------------
    def attach_kv_cache(self, num_blocks: int, block_size: int) -> int:
        """Allocate the paged cache once, up front, like vLLM does after profiling free memory.
        Returns its size in bytes."""
        cfg, p = self.cfg, next(self.parameters())
        shape = (num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
        total = 0
        for layer in self.model.layers:
            layer.self_attn.k_cache = torch.zeros(shape, dtype=p.dtype, device=p.device)
            layer.self_attn.v_cache = torch.zeros(shape, dtype=p.dtype, device=p.device)
            total += 2 * layer.self_attn.k_cache.numel() * layer.self_attn.k_cache.element_size()
        return total

    # ---- loading -----------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, model_dir: str, dtype=torch.float32, device="cpu") -> "LlamaForCausalLM":
        from safetensors.torch import load_file

        cfg = ModelConfig.from_hf(model_dir)
        model = cls(cfg)
        state = {}
        for f in sorted(glob(os.path.join(model_dir, "*.safetensors"))):
            state.update(load_file(f))
        if cfg.tie_word_embeddings:
            state.pop("lm_head.weight", None)
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if not m.endswith("inv_freq")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return model.to(device=device, dtype=dtype).eval()
