"""minivllm: a small, readable LLM serving engine in PyTorch.

A real Llama-family model (weights from a Hugging Face checkpoint) served with a paged KV cache,
packed variable-length prefill, paged decode attention and a continuous-batching scheduler with
preemption. CPU or GPU; correctness is checked token-for-token against Hugging Face transformers.
"""
from .block_manager import BlockManager
from .config import EngineConfig, ModelConfig, SamplingParams
from .engine import LLMEngine
from .model import AttentionMetadata, LlamaForCausalLM
from .scheduler import Scheduler
from .sequence import Sequence, Status

__all__ = [
    "AttentionMetadata", "BlockManager", "EngineConfig", "LLMEngine", "LlamaForCausalLM",
    "ModelConfig", "SamplingParams", "Scheduler", "Sequence", "Status",
]
