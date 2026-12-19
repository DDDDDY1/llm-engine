"""Run the engine on the C++ control plane (csrc/ via pybind11) instead of the Python scheduler.

The C++ side (lt::ServingScheduler, lt::BlockManager) makes every scheduling and allocation decision
and knows only sequence ids and lengths. Python keeps the token ids (the model needs them) and mirrors
the C++ state onto its Sequence objects after each call, so engine.py cannot tell which backend it is
talking to: both expose the same add / has_work / schedule / postprocess / running / waiting surface.

Build the extension first:  pip install -e .   (or: python setup.py build_ext --inplace)
"""
from __future__ import annotations

from .config import EngineConfig
from .sequence import Sequence, Status

try:
    from . import _lt_core as _C
except ImportError as e:  # pragma: no cover - depends on the build
    _C = None
    _IMPORT_ERROR = e

_STATUS = {}
if _C is not None:
    _STATUS = {_C.SeqStatus.WAITING: Status.WAITING, _C.SeqStatus.RUNNING: Status.RUNNING,
               _C.SeqStatus.FINISHED: Status.FINISHED}


def available() -> bool:
    return _C is not None


class CppBlockManager:
    """The engine-facing view of lt::BlockManager: same methods the engine uses on the Python one."""

    def __init__(self, core):
        self._bm = core

    @property
    def num_blocks(self) -> int:
        return self._bm.num_blocks

    @property
    def block_size(self) -> int:
        return self._bm.block_size

    @property
    def num_free_blocks(self) -> int:
        return self._bm.num_free_blocks

    def blocks_needed(self, n: int) -> int:
        return self._bm.blocks_needed(n)

    def slot(self, seq: Sequence, pos: int) -> int:
        return self._bm.slot(seq.seq_id, pos)

    def slots(self, seq: Sequence, begin: int, end: int) -> list[int]:
        return self._bm.slots(seq.seq_id, begin, end)


class CppScheduler:
    def __init__(self, cfg: EngineConfig, eos_token_id: int):
        if _C is None:
            raise ImportError(f"minivllm._lt_core is not built ({_IMPORT_ERROR}); run `pip install -e .`")
        self.cfg = cfg
        self._core = _C.ServingScheduler(cfg.num_blocks, cfg.block_size, cfg.max_num_seqs,
                                         cfg.max_num_batched_tokens, eos_token_id)
        self.bm = CppBlockManager(self._core.block_manager())
        self._seqs: dict[int, Sequence] = {}

    # ---- same surface as scheduler.Scheduler --------------------------------------------------------
    def add(self, seq: Sequence) -> None:
        self._core.add(seq.seq_id, len(seq), seq.params.max_tokens, seq.params.ignore_eos)
        self._seqs[seq.seq_id] = seq

    def has_work(self) -> bool:
        return self._core.has_work()

    def schedule(self) -> tuple[list[Sequence], bool]:
        ids, is_prefill = self._core.schedule()
        self._sync()                       # statuses, block tables, preemptions may all have changed
        return [self._seqs[i] for i in ids], is_prefill

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[Sequence]:
        finished_ids = self._core.postprocess([s.seq_id for s in seqs], token_ids)
        for s, t in zip(seqs, token_ids):
            s.append(t)
        self._sync(seqs)
        finished = [self._seqs.pop(i) for i in finished_ids]
        for i in finished_ids:
            self._core.release(i)
        return finished

    @property
    def running(self) -> list[Sequence]:
        return [self._seqs[i] for i in self._core.running()]

    @property
    def waiting(self) -> list[Sequence]:
        return [self._seqs[i] for i in self._core.waiting()]

    @property
    def num_preemptions(self) -> int:
        return self._core.num_preemptions

    # ---- mirror C++ state onto the Python Sequence objects ------------------------------------------
    def _sync(self, seqs=None) -> None:
        bm = self._core.block_manager()
        for s in seqs if seqs is not None else self._seqs.values():
            st = self._core.state(s.seq_id)
            assert st.len == len(s), f"C++ and Python disagree on the length of sequence {s.seq_id}"
            s.status = _STATUS[st.status]
            s.num_cached = st.num_cached
            s.num_preemptions = st.num_preemptions
            s.block_table = bm.table(s.seq_id)
