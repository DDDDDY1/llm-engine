"""Configuration objects: the model's shape, the engine's memory budget, and per-request sampling."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Shape of a Llama-family decoder, read from a Hugging Face config.json."""
    vocab_size: int
    hidden_size: int          # d_model
    intermediate_size: int    # FFN width
    num_layers: int
    num_heads: int            # query heads
    num_kv_heads: int         # key/value heads (GQA when < num_heads)
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    eos_token_id: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_hf(cls, model_dir: str) -> "ModelConfig":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        if c.get("rope_scaling"):
            raise NotImplementedError("rope_scaling is not supported; pick a model without it")
        eos = c.get("eos_token_id", 0)
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            rope_theta=c.get("rope_theta", 10000.0),
            rms_norm_eps=c.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            eos_token_id=eos[0] if isinstance(eos, list) else eos,
        )


@dataclass
class EngineConfig:
    """How much KV memory the engine owns and how much work one step may do.

    block_size              tokens per KV block (vLLM's default is 16)
    num_blocks              size of the physical block pool, fixed at startup; this is the memory budget
    max_num_seqs            cap on sequences in one batch
    max_num_batched_tokens  cap on tokens in one prefill step (the prefill "token budget")
    scheduler_backend       "py" (minivllm/scheduler.py) or "cpp" (csrc/ via pybind11); same policy
    attention_backend       decode attention: "torch" (reference) or "triton" (paged kernel, CUDA only)
    """
    block_size: int = 16
    num_blocks: int = 256
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 2048
    scheduler_backend: str = "py"
    attention_backend: str = "torch"


@dataclass
class SamplingParams:
    """Per-request decoding settings. temperature == 0 means greedy."""
    temperature: float = 0.0
    top_k: int = 0            # 0 = disabled
    top_p: float = 1.0        # 1.0 = disabled
    max_tokens: int = 32
    ignore_eos: bool = False  # keep generating past EOS (useful for tests and benchmarks)
