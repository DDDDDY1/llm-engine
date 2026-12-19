"""One request's state as it moves through the engine."""
from __future__ import annotations

import itertools
from enum import Enum, auto

from .config import SamplingParams


class Status(Enum):
    WAITING = auto()   # queued; holds no KV blocks (new, or preempted and waiting to be recomputed)
    RUNNING = auto()   # in the batch; holds blocks for every token it has
    FINISHED = auto()


_ids = itertools.count()


class Sequence:
    def __init__(self, prompt_token_ids: list[int], params: SamplingParams):
        self.seq_id = next(_ids)
        self.token_ids: list[int] = list(prompt_token_ids)   # prompt + generated, grows by one per step
        self.prompt_len = len(prompt_token_ids)
        self.params = params
        self.status = Status.WAITING
        self.block_table: list[int] = []
        # Number of leading tokens whose K/V is in the cache. Prefill caches every token it is fed;
        # sampling then appends one new token, which the next decode step feeds and caches.
        # Preemption by recompute drops the cache, so this goes back to 0.
        self.num_cached = 0
        self.num_preemptions = 0

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def output_token_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len:]

    @property
    def num_generated(self) -> int:
        return len(self.token_ids) - self.prompt_len

    @property
    def last_token(self) -> int:
        return self.token_ids[-1]

    def append(self, token_id: int) -> None:
        self.token_ids.append(token_id)

    def __repr__(self) -> str:
        return f"Sequence(id={self.seq_id}, len={len(self)}, status={self.status.name}, blocks={self.block_table})"
