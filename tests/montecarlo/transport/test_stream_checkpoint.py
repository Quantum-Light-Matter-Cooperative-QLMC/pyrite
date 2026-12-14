"""Interrupted block commits resume the same counter-addressed population (#1527)."""

import numpy as np
import pytest

from pyrite._numerics_groups import TransportKernelTuning
from pyrite.montecarlo.runner import block_transport as bt
from pyrite.montecarlo.runner import stream_checkpoint as checkpoint
from pyrite.montecarlo.runner.adaptive import AdaptiveSettings, StoppingMonitor, without_wall_clock
from pyrite.montecarlo.runner.independent import IndependentStoppingMonitor
from pyrite.montecarlo.runner.stream_sizing import AdaptiveChunkPlan, MemoryBlockSizer


class SumOwner:
    def __init__(self):
        self.total = 0

    def add(self, block):
        self.total += int(np.sum(block["elec_id"]))

    def checkpoint_state(self, directory, sequence):
        return self.total

    def restore_checkpoint(self, state, directory, sequence):
        self.total = state


def _block(start, stop):
    return dict(Ne=stop - start, elec_id=np.arange(stop - start), L_ang=np.ones(stop - start))


def _run_directory(monkeypatch, tmp_path):
    # Exercise the real durable pass files without table preparation.
    monkeypatch.setattr(checkpoint, "_RUN", checkpoint.ContextVar("test_run", default=tmp_path))


@pytest.mark.parametrize("memory_sized", [False, True])
def test_fixed_restart_skips_committed_electrons_and_keeps_totals(
    monkeypatch, tmp_path, memory_sized
):
    _run_directory(monkeypatch, tmp_path)
    calls = []
    failed = False

    def simulate(start, stop):
        nonlocal failed
        calls.append((start, stop))
        if start == 4 and not failed:
            failed = True
            raise InterruptedError("power loss")
        return _block(start, stop)

    def sizing():
        if not memory_sized:
            return 4
        monkeypatch.setattr("pyrite.montecarlo.runner.stream_sizing.PROBE_ELECTRONS", 4)
        sizer = MemoryBlockSizer(1, TransportKernelTuning())
        # The actual memory estimate would fit the rest; cap to two further blocks.
        monkeypatch.setattr(
            MemoryBlockSizer, "next_stop", lambda self, start, limit: min(start + 4, limit)
        )
        return sizer

    def run(owner):
        with checkpoint.checkpoint_pass({}, "score", owner):
            return bt.transport_electron_blocks(
                simulate, 12, sizing(), seed=1, bunch={}, consume=owner.add
            )

    with pytest.raises(InterruptedError):
        run(SumOwner())
    owner = SumOwner()  # fresh objects, as after process exit
    counts = run(owner)
    assert calls == [(0, 4), (4, 8), (4, 8), (8, 12)]
    assert owner.total == sum(range(12))
    assert counts["Ne"] == 12


def _settings(**extra):
    return AdaptiveSettings(
        target_rse=0.001,
        min_histories=8,
        max_histories=32,
        observables=("cxr",),
        max_history_share=1.0,
        min_effective_histories=0,
        max_variance_of_variance=1.0,
        stability_checks=0,
        **extra,
    )


@pytest.mark.parametrize("mode", ["cxr", "independent", "capped"])
def test_monitored_restart_restores_decisions_and_brem_freeze(monkeypatch, tmp_path, mode):
    _run_directory(monkeypatch, tmp_path)

    def measure(start, stop, block):
        return {"cxr": np.arange(start, stop, dtype=float) + 1}

    def brem_measure(start, stop, block):
        return {"brem": np.ones(stop - start)}

    def monitor():
        settings = _settings(pilot_histories=8)
        if mode != "cxr":
            from dataclasses import replace

            settings = replace(
                settings,
                observables=("cxr", "brem"),
                brem_target_rse=1.0,
                brem_min_histories=8,
                brem_max_histories=8 if mode == "capped" else 32,
            )
            return IndependentStoppingMonitor(settings, measure, brem_measure)
        return StoppingMonitor(settings, measure)

    calls = []
    failed = False

    def simulate(start, stop):
        nonlocal failed
        calls.append((start, stop))
        if start >= 16 and not failed:
            failed = True
            raise InterruptedError
        return _block(start, stop)

    def run(current, owner, persistent=True):
        with checkpoint.checkpoint_pass({}, "adaptive" if persistent else "reference", owner):
            counts = bt.transport_monitored_blocks(
                simulate,
                AdaptiveChunkPlan(12 if mode == "capped" else 4),
                current,
                32,
                seed=1,
                bunch={},
                consume=owner.add,
                cap_brem_prefix=mode == "capped",
            )
        return counts

    with pytest.raises(InterruptedError):
        run(monitor(), SumOwner())
    first_attempt = list(calls)
    calls.clear()
    resumed, owner = monitor(), SumOwner()
    counts = run(resumed, owner)
    assert min(start for start, stop in calls) == first_attempt[-1][0]
    reference, reference_owner = monitor(), SumOwner()
    expected = run(reference, reference_owner, persistent=False)
    assert counts == expected
    assert owner.total == reference_owner.total == sum(range(32))
    assert without_wall_clock(resumed.record()) == without_wall_clock(reference.record())
    if mode != "cxr":
        assert resumed.brem_count == 8
    if mode == "capped":
        assert first_attempt[0] == (0, 8)


def test_atomic_checkpoint_failure_preserves_previous_commit(monkeypatch, tmp_path):
    path = tmp_path / "state.pkl"
    checkpoint.atomic_state(path, {"stop": 10})

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.pickle, "dump", fail)
    with pytest.raises(OSError, match="disk full"):
        checkpoint.atomic_state(path, {"stop": 20})
    assert checkpoint.read_state(path) == {"stop": 10}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.slow
@pytest.mark.parametrize(
    "interrupted_phase",
    ["stopping", "grid", "scoring", "energy-range replay", "spacing refinement"],
)
def test_adaptive_fiber_restart_matches_uninterrupted_spectra(
    monkeypatch, tmp_path, interrupted_phase
):
    from dataclasses import replace

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_fiber_line_grid_1489 import _lower

    case = dict(_lower(histories=12))
    case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.01
    if interrupted_phase == "energy-range replay":
        from pyrite.montecarlo.transport.beam_entry import upper_beam_energy_keV

        case.update(energy_spread_frac=0.001, seed=8, Ne=120, Ne_brem=120)
        # A prefix-dependent table range, as uneven cutoffs give; a spread beam
        # alone spans its clamped bound and no longer replays (#1461).
        bound = upper_beam_energy_keV(case["E0_keV"], 0.001)
        monkeypatch.setattr(bt, "_prefix_max_energy", lambda *_: lambda n: bound + 1e-9 * n)
    settings = replace(_settings(), target_rse=1.0, min_histories=8, max_histories=12)
    if interrupted_phase == "energy-range replay":
        settings = replace(settings, max_histories=120)
    case["adaptive_precision"] = settings.to_dict()
    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    if interrupted_phase == "spacing refinement":
        monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "1")
    reference = run_case_streamed(case, 4, transport_core="per-electron")
    original = bt.retry_step_budget
    announce = runner._announce_transport_pass
    phase = None
    failed = False
    resumed = False
    calls = []

    def announced(name):
        nonlocal phase
        phase = name
        return announce(name)

    def interrupted(*args, **kwargs):
        nonlocal failed
        start = kwargs["start"]
        calls.append((resumed, phase, start))
        if phase == interrupted_phase and start > 0 and not failed:
            failed = True
            raise InterruptedError("simulated process exit")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_announce_transport_pass", announced)
    monkeypatch.setattr(bt, "retry_step_budget", interrupted)
    with pytest.raises(InterruptedError):
        run_case_streamed(case, 4, transport_core="per-electron", checkpoint_dir=tmp_path)
    assert failed
    if interrupted_phase == "spacing refinement":
        assert not list(tmp_path.rglob("samples-*.pkl"))
    resumed = True
    out = run_case_streamed(case, 4, transport_core="per-electron", checkpoint_dir=tmp_path)
    resumed_starts = [start for retry, name, start in calls if retry and name == interrupted_phase]
    assert resumed_starts and min(resumed_starts) >= 4
    assert without_wall_clock(out["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    for field in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(out[field], reference[field], err_msg=field)
    assert out["n_segments"] == reference["n_segments"]
    assert out["_streamed_line_grid_pass"]["pilot_certified"]
    assert out["_streamed_line_grid_pass"]["line_population_bytes"] == 0
    # Block restart keeps the measure route: the #1461 pair memo is off.
    route = dict(out["_adaptive_route"])
    assert route.pop("pair_memo") == "off"
    assert route == {k: v for k, v in reference["_adaptive_route"].items() if k != "pair_memo"}
    if interrupted_phase == "spacing refinement":
        record = out["_streamed_line_grid_pass"]
        assert record["spacing_evidence_mode"] == "bounded-bracket"
        assert record["spacing_replays"] == 1
        assert out["_adaptive_route"]["transports"] == 2 + record["grid_transports"]
    assert not list(tmp_path.glob("*/state.pkl"))


@pytest.mark.slow
def test_adaptive_provenance_counts_exact_certification_replays(monkeypatch):
    from dataclasses import replace

    from pyrite.montecarlo.runner import _pilot_tail, cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_fiber_line_grid_1489 import _lower

    case = dict(_lower(histories=12))
    case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.01
    case["adaptive_precision"] = replace(
        _settings(), target_rse=1.0, min_histories=8, max_histories=12
    ).to_dict()
    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    # One pilot coordinate cannot establish an adjacent failing/passing pair.
    monkeypatch.setattr(_pilot_tail, "PILOT_RADIUS", 0)
    out = run_case_streamed(case, 4, transport_core="per-electron")
    record = out["_streamed_line_grid_pass"]
    assert record["pilot_certified"] is False and record["tail_replays"] > 0
    assert out["_adaptive_route"]["transports"] == 2 + record["grid_transports"]


def test_restart_identity_lock_and_success_cleanup(monkeypatch, tmp_path):
    from pyrite.montecarlo.runner import case_tables

    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: {})
    monkeypatch.setattr(checkpoint, "_implementation", lambda: "test-implementation")
    case = dict(Ne=12, seed=1)
    path = None

    def interrupt():
        nonlocal path
        with checkpoint.checkpoint_run(case, 4, "per-electron", tmp_path):
            path = checkpoint._RUN.get()
            with pytest.raises(RuntimeError, match="already in use"):
                with checkpoint.checkpoint_run(case, 4, "per-electron", tmp_path):
                    pytest.fail("a second writer entered")
            checkpoint.atomic_state(path / "saved.pkl", {"prefix": 4})
            raise InterruptedError

    with pytest.raises(InterruptedError):
        interrupt()
    assert path is not None and (path / "saved.pkl").exists()
    with checkpoint.checkpoint_run({**case, "seed": 2}, 4, "per-electron", tmp_path):
        assert checkpoint._RUN.get() != path
    with checkpoint.checkpoint_run(case, 4, "per-electron", tmp_path):
        assert checkpoint._RUN.get() == path
        assert checkpoint.read_state(path / "saved.pkl") == {"prefix": 4}
    assert not path.exists()


def test_refinement_uses_independent_durable_prefix(monkeypatch, tmp_path):
    _run_directory(monkeypatch, tmp_path)
    calls = []
    failed = False

    def simulate(start, stop):
        nonlocal failed
        calls.append(start)
        if start == 4 and not failed:
            failed = True
            raise InterruptedError
        return _block(start, stop)

    owner = SumOwner()
    with pytest.raises(InterruptedError):
        with checkpoint.checkpoint_pass(({}, np.array([100.0, 200.0])), "tail-refinement", owner):
            bt.transport_electron_blocks(simulate, 12, 4, seed=1, bunch={}, consume=owner.add)
    owner = SumOwner()
    with checkpoint.checkpoint_pass(({}, np.array([100.0, 200.0])), "tail-refinement", owner):
        counts = bt.transport_electron_blocks(simulate, 12, 4, seed=1, bunch={}, consume=owner.add)
    assert calls == [0, 4, 4, 8]
    assert counts["Ne"] == 12 and owner.total == sum(range(12))
    # A different candidate vector must collect every electron itself.
    calls.clear()
    owner = SumOwner()
    with checkpoint.checkpoint_pass(({}, np.array([200.0, 300.0])), "tail-refinement", owner):
        bt.transport_electron_blocks(simulate, 12, 4, seed=1, bunch={}, consume=owner.add)
    assert calls == [0, 4, 8]


def test_adaptive_restart_preserves_shared_memory_sizer(monkeypatch, tmp_path):
    _run_directory(monkeypatch, tmp_path)
    monkeypatch.setattr(
        MemoryBlockSizer, "next_stop", lambda self, start, limit: min(start + 4, limit)
    )
    failed = False

    def simulate(start, stop):
        nonlocal failed
        if start == 4 and not failed:
            failed = True
            raise InterruptedError
        return _block(start, stop)

    def run(sizer):
        monitor = StoppingMonitor(
            _settings(), lambda start, stop, block: {"cxr": np.arange(start, stop, dtype=float) + 1}
        )
        owner = SumOwner()
        with checkpoint.checkpoint_pass({}, "adaptive-memory", owner):
            bt.transport_monitored_blocks(
                simulate,
                AdaptiveChunkPlan(4, block_limit=sizer),
                monitor,
                32,
                seed=1,
                bunch={},
                consume=owner.add,
            )

    with pytest.raises(InterruptedError):
        run(MemoryBlockSizer(1, TransportKernelTuning()))
    live = MemoryBlockSizer(1, TransportKernelTuning())
    run(live)
    # The next grid/scoring pass uses this original sizer, not a detached copy
    # hidden inside the restored AdaptiveChunkPlan.
    assert live.bytes_per_electron == 16.0
    assert live.spans[-1][1] == 32


def test_checkpoint_preserves_device_array_residency(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from pyrite import _backend

    class DeviceArray:
        def __init__(self, value):
            self.value = np.asarray(value)

    monkeypatch.setattr(_backend, "is_device_array", lambda value: isinstance(value, DeviceArray))
    monkeypatch.setattr(_backend, "_to_cpu", lambda value: value.value)
    monkeypatch.setattr(_backend.BACKEND, "xp", SimpleNamespace(asarray=DeviceArray))
    host = np.array([1.0, 2.0])
    device = DeviceArray(np.array(3.0, dtype=np.float32))
    path = tmp_path / "mixed.pkl"
    checkpoint.atomic_state(path, {"totals": host, "audit": device})
    restored = checkpoint.read_state(path)
    assert isinstance(restored["totals"], np.ndarray)
    assert isinstance(restored["audit"], DeviceArray)
    np.testing.assert_array_equal(restored["totals"], host)
    np.testing.assert_array_equal(restored["audit"].value, device.value)
    assert restored["audit"].value.dtype == np.float32
