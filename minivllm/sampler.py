"""Turn the last-position logits of each sequence into one token, with per-request settings."""
from __future__ import annotations

import torch

from .config import SamplingParams


def sample(logits: torch.Tensor, params: list[SamplingParams], generator: torch.Generator | None = None) -> list[int]:
    """logits (B, V) float32 -> B token ids. Rows are independent; each has its own params."""
    out = []
    for row, p in zip(logits, params):
        if p.temperature == 0:                       # greedy
            out.append(int(row.argmax()))
            continue
        row = row / p.temperature
        if p.top_k > 0:                              # keep the k largest logits
            kth = torch.topk(row, min(p.top_k, row.numel())).values[-1]
            row = row.masked_fill(row < kth, float("-inf"))
        if p.top_p < 1.0:                            # keep the smallest set whose mass reaches top_p
            sorted_logits, order = row.sort(descending=True)
            probs = sorted_logits.softmax(-1)
            # drop a token if the mass BEFORE it already reaches top_p (so the top token always stays)
            drop = probs.cumsum(-1) - probs >= p.top_p
            sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
            row = torch.empty_like(row).scatter_(0, order, sorted_logits)
        out.append(int(torch.multinomial(row.softmax(-1), 1, generator=generator)))
    return out
