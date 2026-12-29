"""Memory-target block sizing of live streamed scoring (#868)."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._precision import Precision
from pyrite.config import TransportKernelTuning
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE
from pyrite.montecarlo.runner import stream_sizing, transport_options
from pyrite.montecarlo.runner.stream_sizing import (
    PROBE_ELECTRONS,
    AdaptiveChunkPlan,
    MemoryBlockSizer,
)


def _rows(electrons, bytes_per_electron):
    return {"L_ang": np.zeros(electrons * bytes_per_electron // 8), "Ne": electrons}


def _walk(sizer, n, density):
    start = 0
    for start, stop in sizer.blocks(n):
        sizer.observe(start, stop, _rows(stop - start, density(start)))
    return sizer.spans


def test_blocks_cover_every_electron_once_and_follow_the_target():
    sizer = MemoryBlockSizer(1024, TransportKernelTuning())  # 256 MiB retained
    spans = _walk(sizer, 1 << 20, lambda _start: 1 << 10)
    assert spans[0] == (0, PROBE_ELECTRONS)
    assert spans[0][0] == 0 and spans[-1][1] == 1 << 20
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert spans[1][1] - spans[1][0] == (256 << 20) // (1 << 10)


def test_a_denser_stretch_shrinks_later_blocks():
    sizer = MemoryBlockSizer(1024, TransportKernelTuning())
    spans = _walk(sizer, 1 << 20, lambda start: 1 << 10 if start == 0 else 1 << 14)
    assert spans[2][1] - spans[2][0] == (256 << 20) // (1 << 14)


def test_lockstep_stream_rounds_down_except_at_population_end():
    width = LOCKSTEP_BLOCK_SIZE
    sizer = MemoryBlockSizer(1, TransportKernelTuning())
    spans = sizer.blocks(4 * width + 1, lockstep=True)
    assert next(spans) == (0, width)
    # The measured density fits two and a fraction of a canonical block.
    sizer.observe(0, width, _rows(width, (1 << 18) // (2 * width + 30)))
    assert list(spans) == [(width, 3 * width), (3 * width, 4 * width + 1)]


def test_lockstep_stream_refuses_a_target_smaller_than_one_block():
    width = LOCKSTEP_BLOCK_SIZE
    sizer = MemoryBlockSizer(1, TransportKernelTuning())
    spans = sizer.blocks(3 * width, lockstep=True)
    assert next(spans) == (0, width)
    sizer.observe(0, width, _rows(width, 1 << 12))
    with pytest.raises(ValueError, match="lockstep"):
        next(spans)


def test_block_is_at_least_one_electron_and_rowless_runs_finish():
    dense = MemoryBlockSizer(1, TransportKernelTuning())
    assert _walk(dense, 2048, lambda _start: 1 << 22)[1] == (PROBE_ELECTRONS, PROBE_ELECTRONS + 1)
    assert MemoryBlockSizer(1, TransportKernelTuning()).next_stop(0, 10) == 10
    assert _walk(MemoryBlockSizer(64, TransportKernelTuning()), 4096, lambda _: 0)[-1][1] == 4096


@pytest.mark.parametrize(
    "core,backend,case,retained,limit",
    [
        ("per-electron", "cpu", {}, False, None),
        ("per-electron", "cpu", {}, True, 301),
        ("per-electron", "cpu", {"secondary_threshold_eV": 50.0}, True, None),
        ("per-electron", "cpu", {"cone_split": {}}, True, None),
        ("per-electron", "cuda", {}, True, None),
        ("cuda", "cuda", {}, True, None),
    ],
)
def test_first_block_preserves_other_schedules(monkeypatch, core, backend, case, retained, limit):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name=backend))
    settings = Precision(target_rse=0.1, min_histories=100, max_histories=100_000)
    old = AdaptiveChunkPlan.for_core(core, block_limit=limit)
    plan = AdaptiveChunkPlan.for_case(core, case, settings, block_limit=limit, retained=retained)
    assert plan.next_stop(0, 100, 100_000) == old.next_stop(0, 100, 100_000)


def test_streamed_limit_overrides_adaptive_floor_and_growth():
    plan = AdaptiveChunkPlan.for_core("cuda", block_limit=16)
    assert plan.next_stop(0, 4096, 4096) == 16
    plan.observe(0, 16, {"electron_id": np.zeros(16)})
    assert plan.next_stop(16, 4096, 4096) == 32
    assert plan.next_stop(4090, 4096, 4096) == 4096


def test_adaptive_memory_limit_observes_rows_before_sizing_the_next_chunk():
    sizer = MemoryBlockSizer(1, TransportKernelTuning())
    plan = AdaptiveChunkPlan.for_core("cuda", block_limit=sizer)
    assert plan.next_stop(0, 4096, 4096) == PROBE_ELECTRONS
    plan.observe(0, PROBE_ELECTRONS, _rows(PROBE_ELECTRONS, 1024))
    assert plan.next_stop(PROBE_ELECTRONS, 4096, 4096) == PROBE_ELECTRONS + 256
    assert sizer.spans == [(0, PROBE_ELECTRONS), (PROBE_ELECTRONS, PROBE_ELECTRONS + 256)]


@pytest.mark.parametrize(
    ("explicit", "scratch", "batch"),
    [({}, 512, 1024), ({"scratch_mib": 7, "electron_batch": 9}, 7, 9)],
)
def test_block_tuning_scales_only_unset_controls(monkeypatch, explicit, scratch, batch):
    seen = {}
    monkeypatch.setattr(
        transport_options,
        "per_electron_config",
        lambda tuning: seen.update(s=tuning.scratch_mib, b=tuning.electron_batch),
    )
    with MemoryBlockSizer(1024, TransportKernelTuning(**explicit)).block_tuning(1024):
        pass
    assert seen == {"s": scratch, "b": batch}


def test_scratch_is_bounded_by_the_target(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        transport_options, "per_electron_config", lambda tuning: seen.update(s=tuning.scratch_mib)
    )
    with MemoryBlockSizer(32_768, TransportKernelTuning()).block_tuning(1 << 20):
        pass
    assert seen["s"] == 4096


@pytest.mark.parametrize(
    ("previous", "applied"),
    [(0, 1024 << 19), (1 << 40, 1024 << 19), (1 << 20, 1 << 20)],
)
def test_pool_limit_never_raises_a_cap_and_restores_it(monkeypatch, previous, applied):
    calls = []
    backend = SimpleNamespace(
        memory_limit_bytes=lambda: previous,
        set_memory_limit_bytes=calls.append,
        device_bytes_outside_pool=lambda: 0,
    )
    monkeypatch.setattr(stream_sizing, "BACKEND", backend)
    with MemoryBlockSizer(1024, TransportKernelTuning()).pool_limit():
        assert calls == [applied]
    assert calls == [applied, previous]


@pytest.mark.parametrize(
    ("target_mib", "outside_mib", "pool_mib"),
    [
        (1024, 512, 512),  # small target: half, best effort
        (8192, 1352, 8192 - 1352 - 512),  # the outside memory binds
        (16_384, 563, 16_384 - 563 - 512),
        (65_536, 563, 0.95 * 65_536),  # fraction binds
    ],
)
def test_pool_cap_leaves_room_for_memory_outside_the_pool(
    monkeypatch, target_mib, outside_mib, pool_mib
):
    calls = []
    backend = SimpleNamespace(
        memory_limit_bytes=lambda: 0,
        set_memory_limit_bytes=calls.append,
        device_bytes_outside_pool=lambda: outside_mib << 20,
    )
    monkeypatch.setattr(stream_sizing, "BACKEND", backend)
    with MemoryBlockSizer(target_mib, TransportKernelTuning()).pool_limit():
        assert calls == [int(pool_mib * (1 << 20))]
