"""Continuous batching: decide, every step, which sequences run and what they feed the model.

The policy is vLLM's original (v0) scheduler, which keeps prefill and decode in separate steps:

  1. Prefill first. Admit waiting sequences in FCFS order while all of these hold:
     the token budget (max_num_batched_tokens), the batch cap (max_num_seqs), and enough free
     KV blocks for every token the sequence has. Admitted sequences are prefilled this step.
  2. Otherwise decode. Every running sequence feeds its one newest token. If a sequence needs a new
     block and the pool is empty, preempt the YOUNGEST running sequence (the last admitted): free its
     blocks and put it back at the front of the waiting queue. It will be recomputed later, i.e.
     prefilled again over prompt + everything it had generated, which reproduces its cache exactly.

Because the batch is rebuilt every step, a finished sequence frees its blocks at once and a waiting
one can take them on the next step. That is the difference from static batching, where a batch runs
until its longest member ends.

Not implemented (vLLM has them): chunked prefill (mixing a slice of a prompt with decode tokens in one
step), swap-to-CPU preemption, prefix caching.
"""
from __future__ import annotations

from collections import deque

from .block_manager import BlockManager
from .config import EngineConfig
from .sequence import Sequence, Status


class Scheduler:
    def __init__(self, cfg: EngineConfig, block_manager: BlockManager, eos_token_id: int):
        self.cfg = cfg
        self.bm = block_manager
        self.eos = eos_token_id
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        longest = seq.prompt_len + seq.params.max_tokens
        worst = self.bm.blocks_needed(longest)
        if worst > self.bm.num_blocks:
            raise ValueError(f"request needs up to {worst} blocks but the pool has {self.bm.num_blocks}")
        # A preempted sequence is re-prefilled over ALL its tokens, so it must fit the prefill budget at
        # its longest, or it could never be re-admitted (vLLM v0 requires max_num_batched_tokens >= max_model_len).
        if longest > self.cfg.max_num_batched_tokens:
            raise ValueError(f"prompt + max_tokens = {longest} exceeds max_num_batched_tokens = {self.cfg.max_num_batched_tokens}")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ---- one step -----------------------------------------------------------------------------------
    def schedule(self) -> tuple[list[Sequence], bool]:
        """Returns (sequences to run, is_prefill)."""
        # 1. prefill
        batch, num_tokens = [], 0
        while self.waiting and len(self.running) + len(batch) < self.cfg.max_num_seqs:
            seq = self.waiting[0]
            if num_tokens + len(seq) > self.cfg.max_num_batched_tokens or not self.bm.can_allocate(seq):
                break
            self.waiting.popleft()
            self.bm.allocate(seq)
            seq.status = Status.RUNNING
            batch.append(seq)
            num_tokens += len(seq)
        if batch:
            self.running.extend(batch)
            return batch, True

        # 2. decode
        scheduled = []
        while self.running:
            seq = self.running.popleft()
            while not self.bm.can_append(seq):
                if self.running:
                    self._preempt(self.running.pop())     # youngest first
                else:
                    self._preempt(seq)                    # nothing left to evict but itself
                    break
            else:
                self.bm.append_slot(seq)
                scheduled.append(seq)
        self.running.extend(scheduled)
        return scheduled, False

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.status = Status.WAITING
        seq.num_cached = 0
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    # ---- after the model ran ------------------------------------------------------------------------
    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[Sequence]:
        """Append each sampled token; retire finished sequences. Returns the ones that finished."""
        finished = []
        for seq, tok in zip(seqs, token_ids):
            seq.num_cached = len(seq)          # everything fed this step is now in the cache
            seq.append(tok)
            hit_eos = tok == self.eos and not seq.params.ignore_eos
            if hit_eos or seq.num_generated >= seq.params.max_tokens:
                seq.status = Status.FINISHED
                self.bm.free(seq)
                self.running.remove(seq)
                finished.append(seq)
        return finished
