"""The C++ scheduler (csrc/serving_scheduler.hpp) and the Python one (minivllm/scheduler.py) implement
the same policy. Drive both with the same randomized workloads and a fake model, and require identical
decisions every step: same batch, same prefill/decode choice, same block tables, same preemptions.
No model weights needed; runs in about a second.
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minivllm import BlockManager, EngineConfig, SamplingParams, Scheduler, Sequence  # noqa: E402
from minivllm import cpp_backend  # noqa: E402

pytestmark = pytest.mark.skipif(not cpp_backend.available(), reason="C++ extension not built")


def make(cfg, eos):
    py_bm = BlockManager(cfg.num_blocks, cfg.block_size)
    return Scheduler(cfg, py_bm, eos), cpp_backend.CppScheduler(cfg, eos)


@pytest.mark.parametrize("seed", range(40))
def test_same_decisions(seed):
    rng = random.Random(seed)
    nb = rng.randint(4, 24)
    cfg = EngineConfig(block_size=rng.choice([2, 4, 8]), num_blocks=nb, max_num_seqs=rng.randint(1, 6),
                       max_num_batched_tokens=rng.randint(16, 96))
    eos = 3
    py, cpp = make(cfg, eos)
    pairs = []
    for _ in range(rng.randint(1, 10)):
        prompt = [rng.randint(0, 9) for _ in range(rng.randint(1, 14))]
        params = SamplingParams(max_tokens=rng.randint(1, 12), ignore_eos=rng.random() < 0.5)
        longest = len(prompt) + params.max_tokens
        if py.bm.blocks_needed(longest) > nb or longest > cfg.max_num_batched_tokens:
            with pytest.raises(ValueError):               # both reject what they could not finish
                py.add(Sequence(prompt, params))
            with pytest.raises(ValueError):
                cpp.add(Sequence(prompt, params))
            continue
        a, b = Sequence(prompt, params), Sequence(prompt, params)
        py.add(a), cpp.add(b)
        pairs.append((a, b))
    twin = {b.seq_id: a for a, b in pairs}

    for step in range(10_000):
        assert py.has_work() == cpp.has_work()
        if not py.has_work():
            break
        pa, pp = py.schedule()
        ca, cp = cpp.schedule()
        assert pp == cp, f"step {step}: prefill/decode differ"
        assert [s.seq_id for s in pa] == [twin[s.seq_id].seq_id for s in ca], f"step {step}: batches differ"
        for a, b in pairs:
            assert a.status == b.status and a.block_table == b.block_table and a.num_cached == b.num_cached, \
                f"step {step}: state of {a.seq_id} differs: {a} vs {b}"
        toks = [rng.randint(0, 9) for _ in pa]        # same fake samples for both; eos (3) shows up sometimes
        fa = py.postprocess(pa, toks)
        fc = cpp.postprocess(ca, toks)
        assert [s.seq_id for s in fa] == [twin[s.seq_id].seq_id for s in fc]
    assert py.num_preemptions == cpp.num_preemptions
    assert py.bm.num_free_blocks == cpp.bm.num_free_blocks == nb
    for a, b in pairs:
        assert a.token_ids == b.token_ids
