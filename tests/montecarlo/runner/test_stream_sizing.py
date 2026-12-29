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

_SLAB = dict(composition=[("C", 0.11)], bremsstrahlung_model="bremslib")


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
        ("cuda", "cpu", {}, True, None),
        ("cuda", "cuda", {}, False, None),
        ("cuda", "rocm", {}, True, 301),
        ("cuda", "cuda", {"cone_split": {}}, True, None),
        ("cuda", "rocm", {"secondary_threshold_eV": 50.0}, True, None),
    ],
)
def test_first_block_preserves_other_schedules(monkeypatch, core, backend, case, retained, limit):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name=backend))
    monkeypatch.setattr(stream_sizing, "REAL", np.float32)
    settings = Precision(
        target_rse=0.1, min_histories=100, max_histories=100_000, observables=("brem",)
    )
    old = AdaptiveChunkPlan.for_core(core, block_limit=limit)
    plan = AdaptiveChunkPlan.for_case(
        core, _SLAB | case, settings, block_limit=limit, retained=retained
    )
    assert plan.next_stop(0, 100, 100_000) == old.next_stop(0, 100, 100_000)


@pytest.mark.parametrize(
    "params,expected",
    [
        ({}, stream_sizing.CUDA_FILL_HISTORIES),
        ({"observables": ("brem",), "target_rse": 1e-4}, stream_sizing.CUDA_FILL_HISTORIES),
        ({"observables": ("brem",), "pilot_histories": 300}, stream_sizing.CUDA_FILL_HISTORIES),
        ({"observables": ("cxr", "brem"), "brem_target_rse": 1e-4, "brem_max_histories": 500}, 500),
    ],
)
def test_gpu_first_block_avoids_extra_launches_for_late_stops(monkeypatch, params, expected):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(stream_sizing, "REAL", np.float32)
    settings = Precision(
        **({"target_rse": 0.1, "min_histories": 100, "max_histories": 8192} | params)
    )
    plan = AdaptiveChunkPlan.for_case("cuda", _SLAB, settings, block_limit=None, retained=True)
    full = plan.next_stop(0, 100, settings.max_histories)
    assert plan.device_stop(0, full, None) == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"composition": [("Mo", 0.02), ("S", 0.04)]},
        {"composition": [("Si", 0.05)]},
        {"composition": [("W", 0.06)]},
        {"abs_layers": [(0, 1, [("C", 0.11)])]},
        {"shell_ionization_model": "bote-salvat"},
        {"bremsstrahlung_model": "analytical"},
    ],
)
def test_gpu_retains_monitor_schedule_for_other_emission_routes(monkeypatch, changes):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(stream_sizing, "REAL", np.float32)
    settings = Precision(
        target_rse=0.1, min_histories=100, max_histories=8192, observables=("brem",)
    )
    plan = AdaptiveChunkPlan.for_case(
        "cuda", _SLAB | changes, settings, block_limit=None, retained=True
    )
    assert plan.device_first is None
    assert plan.after_brem is None


def test_device_prefix_keeps_all_characteristic_lines_in_one_group(monkeypatch):
    from pyrite.montecarlo.runner import chunking
    from pyrite.montecarlo.spectrum import characteristic

    table = characteristic.load_characteristic_cross_sections("C")
    assert len(table.ionization_shell_labels) == 1 and table.line_energy_eV.size == 2
    limit = characteristic._LINE_BATCH_ELEMENTS // table.line_energy_eV.size
    settings = Precision(
        target_rse=0.1, min_histories=100, max_histories=8192, observables=("brem",)
    )
    monkeypatch.setattr(chunking._RESOURCE_POLICY, "characteristic_chunk", limit + 1)
    assert not stream_sizing._device_prefix_safe(_SLAB, settings)
    assert stream_sizing._device_prefix_safe(dict(_SLAB, characteristic_chunk=limit), settings)


def test_fp64_freeze_probe_only_for_loose_independent_wide_bands(monkeypatch):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name="rocm"))
    monkeypatch.setattr(stream_sizing, "REAL", np.float64)
    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    case = dict(
        _SLAB,
        radiative_model="bremslib-soft-hard",
        E_grid_line=[100, 2400],
        E_grid_brem=np.arange(1, 2773),
    )

    def plan(source=case, **changes):
        policy = dict(
            target_rse=0.05,
            min_histories=200,
            max_histories=20000,
            observables=("cxr", "brem"),
            brem_target_rse=0.05,
            brem_min_histories=200,
            brem_max_histories=20000,
        )
        return AdaptiveChunkPlan.for_case(
            "cuda", source, Precision(**(policy | changes)), block_limit=None, retained=True
        )

    sizing = plan()
    assert sizing.probe_freeze == 267
    assert sizing.device_first is None
    assert sizing.device_stop(0, sizing.floor, None) == sizing.floor
    sizing.observe(0, stream_sizing.PROBE_ELECTRONS, {})
    assert sizing.probe_freeze is None  # no second attempt on a realized-range replay
    assert sizing.after_brem is None
    for count in (267, 294):
        sizing = plan()
        sizing.observe(0, sizing.floor, {"electron_id": np.zeros(50 * sizing.floor)}, cut=count)
        assert sizing.rows_per_electron == 50
        full = sizing.floor + count
        assert sizing.device_stop(count, full, count) == (3909 if count == 267 else full)
    assert plan(dict(case, line_roulette={})).after_brem is None
    assert plan(_SLAB).probe_freeze is None
    assert plan(dict(case, composition=[("Si", 0.05)])).probe_freeze is None
    assert plan(dict(case, E_grid_brem=(1000.0, 30_000.0, 1000.0))).probe_freeze is None
    assert plan(dict(case, pair_production_model="bethe-heitler")).probe_freeze is None
    assert plan(brem_target_rse=0.02).probe_freeze is None
    assert plan(band_eV=(2000, 2010)).probe_freeze is None
    assert plan(brem_min_histories=2000).probe_freeze is None
    assert plan(pilot_histories=2000).probe_freeze is None
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "portable")
    assert plan().probe_freeze is None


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


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_gpu_limits_only_the_first_restart_after_an_early_freeze(monkeypatch, backend, real):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name=backend))
    monkeypatch.setattr(stream_sizing, "REAL", real)
    s = Precision(
        target_rse=0.05,
        min_histories=200,
        max_histories=20000,
        observables=("cxr", "brem"),
        brem_target_rse=0.05,
        brem_min_histories=200,
        brem_max_histories=6000,
    )
    plan = AdaptiveChunkPlan.for_case("cuda", _SLAB, s, block_limit=None, retained=True)
    full = plan.next_stop(0, 200, s.max_histories)
    assert full == plan.floor
    end = plan.device_stop(0, full, None)
    if real == np.float64:
        # A smaller batch can move the FP64 band estimator below its
        # workload threshold, changing the monitor's per-primary samples.
        assert end == plan.floor
        assert plan.after_brem is None
        return
    assert end == 267
    plan.observe(0, end, {"electron_id": np.zeros(end * 50)})
    full = plan.next_stop(end, 294, s.max_histories)
    assert full == end + plan.floor
    assert plan.device_stop(end, full, None) == full
    assert plan.device_stop(end, full, end) == 3909
    plan.observe(end, 3909, {})
    assert plan.device_stop(end, full, end) == full
    roulette = AdaptiveChunkPlan.for_case(
        "cuda", dict(_SLAB, line_roulette={}), s, block_limit=None, retained=True
    )
    assert roulette.after_brem is None


@pytest.mark.parametrize(
    "changes",
    [
        {"target_rse": 1e-4},
        {"max_histories": 7000},
        {"pilot_histories": 1500},
        {"min_histories": 4300},
    ],
)
def test_gpu_keeps_full_fill_for_unlikely_early_line_stop(monkeypatch, changes):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(stream_sizing, "REAL", np.float32)
    settings = Precision(
        **(
            dict(
                target_rse=0.05,
                min_histories=200,
                max_histories=20000,
                observables=("cxr", "brem"),
                brem_target_rse=0.05,
                brem_min_histories=200,
                brem_max_histories=6000,
            )
            | changes
        )
    )
    plan = AdaptiveChunkPlan.for_case("cuda", _SLAB, settings, block_limit=None, retained=True)
    assert plan.after_brem is None
