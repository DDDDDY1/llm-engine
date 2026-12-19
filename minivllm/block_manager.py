"""Paged KV memory: the physical block pool and each sequence's block table.

This is the Python twin of include/kv_cache.hpp, now backing real K/V tensors (see model.KVCache).

    logical position p of a sequence  ->  block_table[p // block_size], offset p % block_size
    physical slot                      =  block_id * block_size + offset

The slot number is what the model uses to write a token's K and V ("slot_mapping" in vLLM).
Blocks are allocated on demand as a sequence grows, so nothing is reserved up front and the only
waste is the unfilled tail of each sequence's last block.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sequence import Sequence


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Free list as a stack: pop from the end. Reversed so block 0 is handed out first.
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    # ---- prefill ----------------------------------------------------------------------------------
    def can_allocate(self, seq: "Sequence") -> bool:
        return self.blocks_needed(len(seq)) <= self.num_free_blocks

    def allocate(self, seq: "Sequence") -> None:
        """Give a sequence enough blocks for all of its current tokens (its prompt, or prompt +
        generated tokens when it is being recomputed after preemption)."""
        assert not seq.block_table, "sequence already holds blocks"
        n = self.blocks_needed(len(seq))
        if n > self.num_free_blocks:
            raise RuntimeError("out of KV blocks")
        seq.block_table = [self.free_blocks.pop() for _ in range(n)]

    # ---- decode -----------------------------------------------------------------------------------
    def needs_new_block(self, seq: "Sequence") -> bool:
        """A decode step writes the K/V of the newest token, at position len(seq) - 1.
        It needs a fresh block when the table cannot hold len(seq) tokens, which happens exactly
        when that position is the first slot of a new block."""
        return self.blocks_needed(len(seq)) > len(seq.block_table)

    def can_append(self, seq: "Sequence") -> bool:
        return not self.needs_new_block(seq) or self.num_free_blocks > 0

    def append_slot(self, seq: "Sequence") -> None:
        if self.needs_new_block(seq):
            if not self.free_blocks:
                raise RuntimeError("out of KV blocks")
            seq.block_table.append(self.free_blocks.pop())

    # ---- release ----------------------------------------------------------------------------------
    def free(self, seq: "Sequence") -> None:
        """Return every block to the pool (on finish or preemption)."""
        self.free_blocks.extend(reversed(seq.block_table))
        seq.block_table = []

    def slot(self, seq: "Sequence", pos: int) -> int:
        """Physical slot of logical position pos."""
        return seq.block_table[pos // self.block_size] * self.block_size + pos % self.block_size

    def slots(self, seq: "Sequence", begin: int, end: int) -> list[int]:
        """Slots of positions [begin, end): one sequence's slot_mapping for a step."""
        return [self.slot(seq, p) for p in range(begin, end)]
