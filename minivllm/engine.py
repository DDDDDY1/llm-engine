"""The engine loop: schedule -> build the flat batch -> run the model -> sample -> postprocess.

    engine = LLMEngine.from_pretrained(model_dir)
    outputs = engine.generate(["The capital of France is", "def fib(n):"], SamplingParams(max_tokens=32))

step() is one iteration of the loop and is the unit everything else is built from:

    Scheduler.schedule()        which sequences run; prefill or decode; allocates / preempts blocks
    _prepare_prefill/_decode    flatten their tokens, positions, slot_mapping, cu_seqlens or block tables
    model(...)                  writes this step's K/V into the paged cache, returns hidden states
    compute_logits on the last position of each sequence, then sample()
    Scheduler.postprocess()     append tokens, retire finished sequences, free their blocks
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .block_manager import BlockManager
from .config import EngineConfig, SamplingParams
from .model import AttentionMetadata, LlamaForCausalLM
from .sampler import sample
from .scheduler import Scheduler
from .sequence import Sequence


@dataclass
class StepStats:
    prefill_steps: int = 0
    decode_steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    max_batch: int = 0
    batch_sizes: list[int] = field(default_factory=list)


class LLMEngine:
    def __init__(self, model: LlamaForCausalLM, cfg: EngineConfig | None = None, tokenizer=None, seed: int = 0):
        self.model = model
        self.cfg = cfg or EngineConfig()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.kv_bytes = model.attach_kv_cache(self.cfg.num_blocks, self.cfg.block_size)
        model.set_attention_backend(self.cfg.attention_backend)
        if self.cfg.scheduler_backend == "cpp":        # C++ control plane via pybind11 (csrc/)
            from .cpp_backend import CppScheduler
            self.scheduler = CppScheduler(self.cfg, model.cfg.eos_token_id)
            self.block_manager = self.scheduler.bm
        elif self.cfg.scheduler_backend == "py":       # pure-Python reference with the same policy
            self.block_manager = BlockManager(self.cfg.num_blocks, self.cfg.block_size)
            self.scheduler = Scheduler(self.cfg, self.block_manager, model.cfg.eos_token_id)
        else:
            raise ValueError(f"unknown scheduler_backend {self.cfg.scheduler_backend!r}")
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.stats = StepStats()

    @classmethod
    def from_pretrained(cls, model_dir: str, cfg: EngineConfig | None = None, dtype=torch.float32, device="cpu", **kw):
        from transformers import AutoTokenizer   # tokenizer only; the model is ours

        model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype, device=device)
        return cls(model, cfg, AutoTokenizer.from_pretrained(model_dir), **kw)

    # ---- requests ---------------------------------------------------------------------------------
    def add_request(self, prompt: str | list[int], params: SamplingParams | None = None) -> Sequence:
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        seq = Sequence(ids, params or SamplingParams())
        self.scheduler.add(seq)
        return seq

    # ---- one iteration ----------------------------------------------------------------------------
    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            raise RuntimeError("scheduler made no progress: KV pool too small for any waiting request")
        if is_prefill:
            input_ids, positions, meta, last = self._prepare_prefill(seqs)
        else:
            input_ids, positions, meta, last = self._prepare_decode(seqs)

        hidden = self.model(input_ids, positions, meta)                       # (N, d)
        logits = self.model.compute_logits(hidden[last])                      # (B, V): one row per sequence
        tokens = sample(logits, [s.params for s in seqs], self.generator)

        self._record(is_prefill, len(seqs), len(input_ids))
        return self.scheduler.postprocess(seqs, tokens)

    def _prepare_prefill(self, seqs: list[Sequence]):
        """Pack every sequence's uncached tokens into one row (no padding)."""
        ids, pos, slots, cu = [], [], [], [0]
        for s in seqs:
            assert s.num_cached == 0, "prefill always starts at position 0 here (no prefix caching)"
            n = len(s)
            ids += s.token_ids
            pos += range(n)                                                    # positions restart per sequence
            slots += self.block_manager.slots(s, 0, n)
            cu.append(cu[-1] + n)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=self.device)
        cu_t = t(cu)
        meta = AttentionMetadata(is_prefill=True, slot_mapping=t(slots), cu_seqlens=cu_t)
        return t(ids), t(pos), meta, cu_t[1:] - 1                             # last token of each sequence

    def _prepare_decode(self, seqs: list[Sequence]):
        """One token per sequence: its newest, at position len - 1."""
        bs = self.block_manager.block_size
        max_blocks = max(len(s.block_table) for s in seqs)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=self.device)
        ids = [s.last_token for s in seqs]
        pos = [len(s) - 1 for s in seqs]
        slots = [self.block_manager.slot(s, len(s) - 1) for s in seqs]
        tables = [s.block_table + [0] * (max_blocks - len(s.block_table)) for s in seqs]
        meta = AttentionMetadata(is_prefill=False, slot_mapping=t(slots),
                                 block_tables=t(tables), context_lens=t([len(s) for s in seqs]))
        assert max_blocks * bs >= max(len(s) for s in seqs)
        return t(ids), t(pos), meta, torch.arange(len(seqs), device=self.device)

    def _record(self, is_prefill, batch, num_tokens):
        st = self.stats
        if is_prefill:
            st.prefill_steps += 1
            st.prefill_tokens += num_tokens
        else:
            st.decode_steps += 1
            st.decode_tokens += num_tokens
        st.max_batch = max(st.max_batch, batch)
        st.batch_sizes.append(batch)

    # ---- offline API --------------------------------------------------------------------------------
    def generate(self, prompts: list[str | list[int]], params: SamplingParams | list[SamplingParams] | None = None) -> list[dict]:
        """Submit all prompts, run until every one finishes, return results in submission order."""
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.scheduler.has_work():
            self.step()
        assert self.block_manager.num_free_blocks == self.cfg.num_blocks, "KV blocks leaked"
        return [
            {
                "token_ids": s.output_token_ids,
                "text": self.tokenizer.decode(s.output_token_ids) if self.tokenizer else None,
                "num_preemptions": s.num_preemptions,
            }
            for s in seqs
        ]
