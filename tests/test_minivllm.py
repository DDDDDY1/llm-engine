"""Correctness checks for minivllm against Hugging Face transformers (the reference implementation).

    pip install -e ".[test]"                 # builds the C++ extension too
    python -m pytest tests -q

The engine-level tests run once per scheduler backend: "py" (minivllm/scheduler.py) and "cpp"
(csrc/ via pybind11; skipped if the extension is not built).

Uses HuggingFaceTB/SmolLM2-135M (Llama architecture, GQA 9q/3kv heads, 30 layers), downloaded on
first run. Set MINIVLLM_MODEL to a local checkpoint directory to use another Llama-family model.
Runs on CPU in fp32 in about a minute.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minivllm import cpp_backend  # noqa: E402
from minivllm import AttentionMetadata, BlockManager, EngineConfig, LLMEngine, LlamaForCausalLM, SamplingParams, Sequence  # noqa: E402

BACKENDS = [
    "py",
    pytest.param("cpp", marks=pytest.mark.skipif(not cpp_backend.available(), reason="C++ extension not built")),
]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet hole,",
    "1, 2, 3, 4,",
]
MAX_NEW = 12

_cache = {}


def model_dir():
    if "dir" not in _cache:
        d = os.environ.get("MINIVLLM_MODEL")
        if not d:
            from huggingface_hub import snapshot_download
            d = snapshot_download("HuggingFaceTB/SmolLM2-135M", allow_patterns=["*.json", "*.safetensors", "*.txt"])
        _cache["dir"] = d
    return _cache["dir"]


def hf_model():
    if "hf" not in _cache:
        from transformers import AutoModelForCausalLM
        _cache["hf"] = AutoModelForCausalLM.from_pretrained(model_dir(), dtype=torch.float32,
                                                            attn_implementation="eager").eval()
    return _cache["hf"]


def tokenizer():
    if "tok" not in _cache:
        from transformers import AutoTokenizer
        _cache["tok"] = AutoTokenizer.from_pretrained(model_dir())
    return _cache["tok"]


def our_model():
    if "ours" not in _cache:
        _cache["ours"] = LlamaForCausalLM.from_pretrained(model_dir())
    return _cache["ours"]


@torch.inference_mode()
def hf_greedy(ids, n):
    """Reference: greedy decoding by re-running the full sequence each step (no cache to get wrong)."""
    ids = list(ids)
    for _ in range(n):
        logits = hf_model()(torch.tensor([ids])).logits[0, -1]
        ids.append(int(logits.argmax()))
    return ids[-n:]


def reference_outputs():
    if "ref" not in _cache:
        _cache["ref"] = [hf_greedy(tokenizer().encode(p), MAX_NEW) for p in PROMPTS]
    return _cache["ref"]


# ---- 1. block manager (no model needed) --------------------------------------------------------------
def test_block_manager_allocate_append_free():
    bm = BlockManager(num_blocks=4, block_size=4)
    s = Sequence(list(range(5)), SamplingParams())          # 5 tokens -> 2 blocks
    bm.allocate(s)
    assert len(s.block_table) == 2 and bm.num_free_blocks == 2
    assert bm.slot(s, 4) == s.block_table[1] * 4 + 0
    for tok, expect_blocks in [(5, 2), (6, 2), (7, 2), (8, 3)]:
        s.append(tok)                                        # sequence now has tok + 1 tokens
        bm.append_slot(s)
        assert len(s.block_table) == expect_blocks, (tok, s.block_table)
    bm.free(s)
    assert bm.num_free_blocks == 4 and s.block_table == []


# ---- 2. one prompt: every position's logits match HF ---------------------------------------------------
@torch.inference_mode()
def test_prefill_logits_match_hf():
    ids = tokenizer().encode(PROMPTS[2])
    m = our_model()
    m.attach_kv_cache(num_blocks=8, block_size=16)
    n = len(ids)
    meta = AttentionMetadata(is_prefill=True, slot_mapping=torch.arange(n), cu_seqlens=torch.tensor([0, n]))
    ours = m.compute_logits(m(torch.tensor(ids), torch.arange(n), meta))
    ref = hf_model()(torch.tensor([ids])).logits[0]
    err = (ours - ref).abs().max().item()
    assert err < 1e-3, f"max abs logit error {err:.2e}"


# ---- 3. packing: prompts packed into one row give the same result as run alone ---------------------------
@torch.inference_mode()
def test_packed_prefill_matches_separate():
    m = our_model()
    m.attach_kv_cache(num_blocks=16, block_size=16)
    seqs = [tokenizer().encode(p) for p in PROMPTS[:3]]

    def run(batch):
        ids = torch.tensor([t for s in batch for t in s])
        pos = torch.tensor([p for s in batch for p in range(len(s))])
        cu = torch.tensor([0] + [len(s) for s in batch]).cumsum(0)
        meta = AttentionMetadata(is_prefill=True, slot_mapping=torch.arange(len(ids)), cu_seqlens=cu)
        return m.compute_logits(m(ids, pos, meta)[cu[1:] - 1])

    packed = run(seqs)
    alone = torch.cat([run([s]) for s in seqs])
    err = (packed - alone).abs().max().item()
    assert err < 1e-4, f"packing leaked across sequences: max err {err:.2e}"


# ---- 4. full engine, batched greedy generation == HF, token for token ---------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_greedy_matches_hf(backend):
    engine = LLMEngine(our_model(), EngineConfig(block_size=16, num_blocks=64, scheduler_backend=backend), tokenizer())
    out = engine.generate(PROMPTS, SamplingParams(max_tokens=MAX_NEW, ignore_eos=True))
    for o, ref, p in zip(out, reference_outputs(), PROMPTS):
        assert o["token_ids"] == ref, f"{p!r}: {o['token_ids']} != {ref}"
    assert engine.stats.decode_steps > 0 and engine.stats.max_batch == len(PROMPTS)


# ---- 5. a tiny KV pool forces preemption; recompute must reproduce the same tokens ----------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_preemption_recompute_matches_hf(backend):
    # block_size 4, 14 blocks = 56 slots. The four prompts need ~42 slots up front and ~90 at the end,
    # so running sequences must be evicted and recomputed partway through.
    cfg = EngineConfig(block_size=4, num_blocks=14, max_num_seqs=4, scheduler_backend=backend)
    engine = LLMEngine(our_model(), cfg, tokenizer())
    out = engine.generate(PROMPTS, SamplingParams(max_tokens=MAX_NEW, ignore_eos=True))
    assert engine.scheduler.num_preemptions > 0, "pool was large enough that nothing was preempted"
    for o, ref, p in zip(out, reference_outputs(), PROMPTS):
        assert o["token_ids"] == ref, f"{p!r} after {o['num_preemptions']} preemptions: {o['token_ids']} != {ref}"


# ---- 6. continuous batching: a freed slot is refilled before the batch drains --------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_continuous_batching_refills_slots(backend):
    # Two slots, four requests. The short one (2 tokens) finishes early; with static batching the third
    # request would wait for the long one (12 tokens). Here it must be admitted as soon as the slot frees.
    cfg = EngineConfig(block_size=16, num_blocks=64, max_num_seqs=2, scheduler_backend=backend)
    engine = LLMEngine(our_model(), cfg, tokenizer())
    lens = [2, MAX_NEW, MAX_NEW, MAX_NEW]
    seqs = [engine.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True)) for p, n in zip(PROMPTS, lens)]
    first_step_of = {}
    step = 0
    while engine.scheduler.has_work():
        engine.step()
        step += 1
        for s in engine.scheduler.running:
            first_step_of.setdefault(s.seq_id, step)
    long_seq_done_at = MAX_NEW + 1          # admitted at step 1, then MAX_NEW - 1 decode steps
    assert first_step_of[seqs[2].seq_id] < long_seq_done_at, first_step_of
    for s, ref in zip(seqs[1:], reference_outputs()[1:]):
        assert s.output_token_ids == ref


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
