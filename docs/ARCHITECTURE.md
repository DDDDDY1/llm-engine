# How a request moves through the engine

Three prompts arrive together: A (5 tokens), B (3 tokens), C (6 tokens). Block size is 4, the pool has
8 blocks, at most 3 sequences run at once. Follow them through the layers.

## 1. Submission

`LLMEngine.generate()` tokenizes each prompt and wraps it in a `Sequence` (token ids + `SamplingParams`).
`scheduler.add()` rejects a request that could never finish (more blocks than the pool at its longest,
or longer than the prefill token budget, since a preempted sequence is re-prefilled whole) and queues it.

With `scheduler_backend="cpp"`, `add()` crosses into C++: `ServingScheduler::add(id, prompt_len,
max_tokens, ignore_eos)`. Only integers cross the boundary; token ids stay in Python because only the
model needs them.

## 2. Step 1: schedule → prefill

`schedule()` tries prefill first. FCFS: A needs 2 blocks, B 1, C 2; the token budget and free blocks
allow all three, so all are admitted. `BlockManager::allocate` pops blocks off the free list:

```
A  block_table [0, 1]      B  [2]      C  [3, 4]        free: 5 6 7
```

The engine packs the three prompts into one row, with no padding:

```
input_ids   a0 a1 a2 a3 a4 | b0 b1 b2 | c0 c1 c2 c3 c4 c5          N = 14
positions    0  1  2  3  4 |  0  1  2 |  0  1  2  3  4  5          restart per sequence
slot_mapping 0  1  2  3  4 |  8  9 10 | 12 13 14 15 16 17          block_id * 4 + offset
cu_seqlens  [0, 5, 8, 14]
```

In every layer, `model.py` writes the 14 new K/V rows into the cache at those slots
(`k_cache.view(-1, h_kv, d)[slot_mapping] = k`). Then prefill attention runs over the packed row with a
mask that is causal **and** same-sequence (block-diagonal), so b0 never sees a4. A production engine
passes `cu_seqlens` to a varlen FlashAttention kernel instead of building the 14×14 mask.

Logits are computed only at each sequence's last token (rows `cu_seqlens[1:] - 1` = 4, 7, 13), sampled,
and appended. `postprocess()` records `num_cached = len` before appending, so the new token is the one
uncached token per sequence.

## 3. Step 2 onward: schedule → decode

Nothing is waiting, so the step decodes. Each running sequence feeds its newest token. A is now 6 tokens
long; position 5 sits in its second block, which exists, so no allocation. B is 4 long; position 3 is
the last slot of block 2. When B reaches 5 tokens, position 4 starts a new logical block and
`append_slot` pops block 5.

Decode inputs are one token per sequence:

```
input_ids    [a5, b3, c6]       positions [5, 3, 6]
block_tables [[0, 1], [2, 0], [3, 4]]    (B's row padded; context_lens masks it)
context_lens [6, 4, 7]
```

The K/V of the new token is written at its slot, then attention runs one query per sequence against
its cached K/V:

- `attention_backend="torch"` gathers `k_cache[block_tables]` into a dense (B, L, h_kv, d) tensor and
  masks positions ≥ `context_lens`;
- `attention_backend="triton"` launches one program per (sequence, head). Each walks its block table,
  loads one block of K/V at a time from wherever it lives, and keeps a running max / sum / accumulator
  (online softmax). The dense tensor never exists.

## 4. Running out of blocks: preemption

Suppose all 8 blocks are taken and C needs a 9th for its next token. The decode loop pops sequences
from the front of `running` (oldest first). When one cannot get a slot, the scheduler evicts the
**youngest** running sequence (the back of `running`), frees its blocks, resets `num_cached = 0`, and
puts it at the **front** of the waiting queue. If the sequence needing the block is the only one left,
it evicts itself.

On a later step, when blocks are free, the evicted sequence is admitted again and prefilled over all
its tokens (prompt + everything generated so far). That rebuilds exactly the K/V it lost, so its
output is unchanged; the tests check this token for token against Hugging Face.

## 5. Finishing: continuous batching

`postprocess()` retires a sequence that sampled EOS (unless `ignore_eos`) or reached `max_tokens`,
and returns its blocks to the pool immediately. On the very next step, `schedule()` sees free blocks and
a free batch slot and admits the next waiting request. With static batching that request would wait
for the slowest member of the current batch; the benchmark measures the difference (1.46× on a skewed
workload).

## Where each piece lives

| Concept | Python | C++ |
|---|---|---|
| block pool, tables, slots | `minivllm/block_manager.py` | `csrc/include/block_manager.hpp` |
| admission, decode, preemption | `minivllm/scheduler.py` | `csrc/include/serving_scheduler.hpp` |
| Python ↔ C++ adapter | `minivllm/cpp_backend.py` | `csrc/bindings.cpp` |
| flat batch construction | `LLMEngine._prepare_prefill/_prepare_decode` | — |
| cache write, prefill / decode attention | `minivllm/model.py` | — |
| paged decode kernel | `minivllm/kernels/paged_attention.py` (Triton) | — |
