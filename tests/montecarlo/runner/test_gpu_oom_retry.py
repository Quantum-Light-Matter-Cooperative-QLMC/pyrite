import traceback
import weakref
from contextlib import contextmanager

import numpy as np
import pytest

import pyrite.montecarlo.runner as runner
from pyrite.montecarlo.runner import recovery, scheduling
from pyrite.montecarlo.runner._dispatch_record import SweepDispatch


class DummyOOM(Exception):
    pass


@pytest.fixture(autouse=True)
def _chunk_admission_off_device(monkeypatch):
    """Report chunks without real device-memory admission.

    ``_effective_spec_chunk``/``_effective_brem_chunk`` push the requested chunk
    through ``_admit_chunk``, which clamps against free VRAM whenever the policy
    says a GPU is present. On a CUDA box the eight dense EEDL intermediates then
    drag a requested 100_000 brem chunk down to whatever the device budget
    allows, so the fixed expectations below would be hardware-dependent. These
    tests are about retry bookkeeping, not admission, so pin the policy off.
    """
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)


def _tp():
    return {"E_grid": np.zeros(2000), "E_brem": np.zeros(2000)}


def test_retry_succeeds_after_halving(monkeypatch):
    calls = []

    def fake_spectrum(case, tp, record_timing=False):
        calls.append((case.get("spec_chunk"), case.get("brem_chunk")))
        if len(calls) <= 3:
            raise runner._SpectrumPhaseOOM("line", DummyOOM())
        return {"ok": True}

    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    case = {"spec_chunk": 30_000, "brem_chunk": 100_000}
    out = runner._spectrum_case_retry(case, _tp(), max_retries=3)

    assert out["ok"]
    assert case == {"spec_chunk": 30_000, "brem_chunk": 100_000}
    assert calls == [
        (30_000, 100_000),
        (15_000, 100_000),
        (7_500, 100_000),
        (3_750, 100_000),
    ]
    assert out["_attempted_spec_chunk"] == 30_000
    assert out["_effective_spec_chunk"] == 3_750
    assert out["_gpu_oom_retries"] == 3
    assert out["_line_gpu_oom_retries"] == 3
    assert out["_brem_gpu_oom_retries"] == 0
    assert out["_generic_gpu_oom_retries"] == 0


def test_retry_reraises_on_exhaustion(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_spectrum_case",
        lambda c, tp, record_timing=False: (_ for _ in ()).throw(
            runner._SpectrumPhaseOOM("line", DummyOOM())
        ),
    )

    with pytest.raises(DummyOOM):
        runner._spectrum_case_retry({}, _tp(), max_retries=2)


def test_generic_oom_preserves_legacy_dual_chunk_fallback(monkeypatch):
    calls = []

    def fake_spectrum(case, tp, record_timing=False):
        calls.append((case.get("spec_chunk"), case.get("brem_chunk")))
        if len(calls) == 1:
            raise DummyOOM
        return {"ok": True}

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu_oom", (DummyOOM,))
    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    case = {"spec_chunk": 30_000, "brem_chunk": 100_000}

    out = runner._spectrum_case_retry(case, _tp(), max_retries=3)

    assert out["ok"]
    assert calls == [(30_000, 100_000), (15_000, 50_000)]
    assert case == {"spec_chunk": 30_000, "brem_chunk": 100_000}
    assert out["_generic_gpu_oom_retries"] == 1
    assert out["_line_gpu_oom_retries"] == 0
    assert out["_brem_gpu_oom_retries"] == 0


def test_brem_oom_halves_only_brem_and_preserves_original_case(monkeypatch):
    calls = []

    def fake_spectrum(case, tp, record_timing=False):
        calls.append((case.get("spec_chunk"), case.get("brem_chunk")))
        if len(calls) == 1:
            raise runner._SpectrumPhaseOOM("brem", DummyOOM())
        return {"ok": True}

    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    case = {"spec_chunk": 30_000, "brem_chunk": 100_000}

    out = runner._spectrum_case_retry(case, _tp(), max_retries=3)

    assert out["ok"]
    assert calls == [(30_000, 100_000), (30_000, 50_000)]
    assert case == {"spec_chunk": 30_000, "brem_chunk": 100_000}
    assert out["_attempted_brem_chunk"] == 100_000
    assert out["_effective_brem_chunk"] == 50_000
    # Photon-grid blocking is a diagnostic beside the chunk; this grid fits (#819).
    assert out["_brem_photon_block"] == 2000
    assert out["_brem_gpu_oom_retries"] == 1
    assert out["_line_gpu_oom_retries"] == 0


@pytest.mark.parametrize("phase", ["brem", "characteristic"])
def test_delayed_runtime_oom_inside_component_is_phase_tagged(monkeypatch, phase):
    from tests.helpers.segments import runner_transport_payload

    class CUDARuntimeError(Exception):
        pass

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu_oom", ())
    monkeypatch.setattr(
        runner.BACKEND,
        "is_oom_error",
        lambda error: isinstance(error, CUDARuntimeError),
    )
    monkeypatch.setattr(
        runner,
        "_cxr_for_segments",
        lambda *_args, **_kwargs: np.zeros(2),
    )
    monkeypatch.setattr(
        runner,
        "_characteristic_from_segments",
        lambda *_args, **_kwargs: np.zeros(2),
    )
    monkeypatch.setattr(
        runner,
        "_brem_wide_from_segments" if phase == "brem" else "_characteristic_from_segments",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            CUDARuntimeError("cudaErrorMemoryAllocation: out of memory")
        ),
    )
    segments = {
        "n_backscattered": 0,
        "n_missed": 0,
        "Ne": 1,
        "L_ang": np.array([1.0]),
    }
    tp = runner_transport_payload(
        segs=segments,
        E_grid=np.array([100.0, 200.0]),
        E_brem=np.array([100.0, 200.0]),
        n_hat=np.array([0.0, 0.0, 1.0]),
        groove=None,
    )

    with pytest.raises(runner._SpectrumPhaseOOM) as caught:
        runner._spectrum_case(
            {"name": "oom", "crystal": "hopg", "E0_keV": 30.0},
            tp,
        )

    assert caught.value.phase == phase
    assert isinstance(caught.value.error, CUDARuntimeError)


class _SyncProcessPoolExecutor:
    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        future.set_result(fn(*args))
        return future


def test_gpu_pipeline_reuses_successful_line_fallback(monkeypatch):
    calls = []

    def fake_transport(case, record_timing=False, **_kwargs):
        assert record_timing
        return {
            "E_grid": np.zeros(2000),
            "E_brem": np.zeros(2000),
            "_t_transport": 0.1,
            "name": case["name"],
        }

    def fake_spectrum(case, tp, record_timing=False):
        assert record_timing
        calls.append((tp["name"], case.get("spec_chunk"), case.get("brem_chunk")))
        if len(calls) == 1:
            raise runner._SpectrumPhaseOOM("line", DummyOOM())
        return {"name": tp["name"], "_t_spectrum": 0.2}

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", fake_transport)
    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)
    cases = [
        {
            "name": f"case-{index}",
            "spec_chunk": 30_000,
            "brem_chunk": 100_000,
        }
        for index in range(3)
    ]
    timings = []

    out = runner.run_cases(
        cases,
        max_workers=2,
        progress=False,
        on_timing=timings.append,
    )

    assert [item["name"] for item in out] == ["case-0", "case-1", "case-2"]
    assert calls == [
        ("case-0", 30_000, 100_000),
        ("case-0", 15_000, 100_000),
        ("case-1", 15_000, 100_000),
        ("case-2", 15_000, 100_000),
    ]
    assert all(case["spec_chunk"] == 30_000 for case in cases)
    assert all(case["brem_chunk"] == 100_000 for case in cases)
    assert timings[0]["gpu_oom_retry_count"] == 1
    assert timings[0]["line_gpu_oom_retries"] == 1
    assert timings[0]["brem_gpu_oom_retries"] == 0
    assert timings[0]["attempted_spec_chunk"] == 30_000
    assert timings[0]["effective_spec_chunk"] == 15_000
    assert [timing["learned_spec_chunk"] for timing in timings] == [15_000] * 3


def test_gpu_pipeline_auto_fallback_recognizes_delayed_runtime_oom(monkeypatch):
    class CUDARuntimeError(Exception):
        pass

    def fake_transport(case, record_timing=False):
        return {
            "E_grid": np.zeros(2000),
            "E_brem": np.zeros(2000),
            "name": case["name"],
        }

    @contextmanager
    def cpu_spectrum_backend():
        yield

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu_oom", ())
    monkeypatch.setattr(
        runner.BACKEND,
        "is_oom_error",
        lambda error: isinstance(error, CUDARuntimeError),
    )
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(runner, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(scheduling, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", fake_transport)
    monkeypatch.setattr(
        runner,
        "_spectrum_case_retry",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            CUDARuntimeError("cudaErrorMemoryAllocation: out of memory")
        ),
    )
    monkeypatch.setattr(runner, "_cpu_spectrum_backend", cpu_spectrum_backend)
    monkeypatch.setattr(
        runner,
        "_spectrum_case",
        lambda case, *_args, **_kwargs: {"name": case["name"]},
    )
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)
    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")

    timings = []
    with pytest.warns(RuntimeWarning, match="rerunning spectrum phase on CPU NumPy"):
        out = runner.run_cases(
            [{"name": "case-0", "spec_chunk": 30_000, "brem_chunk": 100_000}],
            max_workers=2,
            progress=False,
            engine="auto",
            on_timing=timings.append,
        )

    assert out[0]["name"] == "case-0"
    assert "cudaErrorMemoryAllocation" in timings[0]["backend_fallback_reason"]


def test_spectrum_case_emits_nsys_phase_ranges(monkeypatch):
    from tests.helpers.segments import runner_transport_payload

    entered = []

    @contextmanager
    def record_range(message):
        entered.append(message)
        yield

    monkeypatch.setattr(runner, "_nsys_range", record_range)
    monkeypatch.setattr(
        runner,
        "_cxr_for_segments",
        lambda *_args, **_kwargs: np.array([1.0, 2.0]),
    )
    monkeypatch.setattr(
        runner,
        "_brem_wide_from_segments",
        lambda *_args, **_kwargs: np.array([3.0, 4.0]),
    )
    monkeypatch.setattr(
        runner,
        "_characteristic_from_segments",
        lambda *_args, **_kwargs: np.zeros(2),
    )
    segments = {
        "n_backscattered": 0,
        "n_missed": 0,
        "Ne": 1,
        "L_ang": np.array([1.0]),
    }
    case = {"name": "heavy case", "crystal": "mos2", "E0_keV": 300.0}
    tp = runner_transport_payload(
        segs=segments,
        E_grid=np.array([100.0, 200.0]),
        E_brem=np.array([100.0, 200.0]),
        n_hat=np.array([0.0, 0.0, 1.0]),
        groove=None,
    )

    runner._spectrum_case(case, tp)

    assert entered == [
        "pyrite.spectrum_case:heavy case",
        "pyrite.lines",
        "pyrite.characteristic",
        "pyrite.brem",
        "pyrite.interpolate",
    ]


def test_gpu_pipeline_evaluates_directions_on_the_pipelined_transport(monkeypatch):
    transports = []
    directional_calls = []

    def fake_transport(case, record_timing=False, **_kwargs):
        transports.append(case["name"])
        return {"E_grid": np.zeros(2000), "E_brem": np.zeros(2000), "name": case["name"]}

    def fake_directional(case, tp, directions, spectrum=None):
        assert tp["name"] == case["name"]
        assert spectrum.func is scheduling._spectrum_with_recovery
        directional_calls.append((case["name"], len(directions)))
        return {"spec_by_direction": np.zeros((len(directions), 2))}

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", fake_transport)
    monkeypatch.setattr(
        runner, "_spectrum_case_retry", lambda case, tp, **_kwargs: {"name": case["name"]}
    )
    monkeypatch.setattr(scheduling, "_directional_outputs", fake_directional)
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)

    out = runner.run_cases(
        [{"name": "observed"}, {"name": "scalar"}],
        max_workers=2,
        progress=False,
        observation_directions=[np.zeros((3, 3)), None],
    )

    assert transports == ["observed", "scalar"]
    assert directional_calls == [("observed", 3)]
    assert out[0]["directional"]["spec_by_direction"].shape == (3, 2)
    assert "directional" not in out[1]


def test_device_transport_serial_path_reports_timing(monkeypatch):
    seen = []

    def fake_run_case(case, record_timing=False, **kwargs):
        seen.append((record_timing, kwargs.get("keep_segments_on_device")))
        return {"name": case["name"], "_t_spectrum": 0.3, "_line_axis_nodes": 1234}

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "_cuda_transport_run", lambda cases: True)
    monkeypatch.setattr(scheduling, "case_runtime_plan", lambda case: {})
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(scheduling, "run_case", fake_run_case)
    timings = []

    out = runner.run_cases(
        [{"name": "case-0"}, {"name": "case-1"}],
        progress=False,
        on_timing=timings.append,
    )

    assert [item["name"] for item in out] == ["case-0", "case-1"]
    assert seen == [(True, True), (True, True)]
    assert [item["spectrum_seconds"] for item in timings] == [0.3, 0.3]
    assert all(item["line_axis_nodes"] == 1234 for item in timings)


def test_gpu_pipeline_falls_back_per_case_when_a_later_case_is_infeasible(monkeypatch):
    # #266: only the later wide case exceeds the device budget; earlier cases
    # stay on the device and the run completes.
    from pyrite._backend import BackendResourceError

    def fake_transport(case, record_timing=False):
        return {"E_grid": np.zeros(2), "E_brem": np.zeros(2), "name": case["name"]}

    def fake_retry(case, tp, **_kwargs):
        if case["name"] == "wide":
            raise BackendResourceError("device budget cannot admit 1 segment")
        return {"name": case["name"], "backend": "device"}

    @contextmanager
    def cpu_spectrum_backend():
        yield

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "case_runtime_plan", lambda case: {})
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(runner, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(scheduling, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", fake_transport)
    monkeypatch.setattr(runner, "_spectrum_case_retry", fake_retry)
    monkeypatch.setattr(runner, "_cpu_spectrum_backend", cpu_spectrum_backend)
    monkeypatch.setattr(
        runner,
        "_spectrum_case",
        lambda case, *_args, **_kwargs: {"name": case["name"], "backend": "cpu"},
    )
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)
    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")

    timings = []
    with pytest.warns(RuntimeWarning, match="device_budget_infeasible"):
        out = runner.run_cases(
            [{"name": "narrow-0"}, {"name": "narrow-1"}, {"name": "wide"}],
            max_workers=2,
            progress=False,
            engine="auto",
            on_timing=timings.append,
        )

    assert [(item["name"], item["backend"]) for item in out] == [
        ("narrow-0", "device"),
        ("narrow-1", "device"),
        ("wide", "cpu"),
    ]
    reasons = [timing.get("backend_fallback_reason") for timing in timings]
    assert reasons[:2] == [None, None]
    assert reasons[2].startswith("device_budget_infeasible: ")


def test_gpu_pipeline_reraises_infeasible_case_when_engine_is_forced(monkeypatch):
    from pyrite._backend import BackendResourceError

    def fake_transport(case, record_timing=False):
        return {"E_grid": np.zeros(2), "E_brem": np.zeros(2), "name": case["name"]}

    def fake_retry(case, tp, **_kwargs):
        raise BackendResourceError("device budget cannot admit 1 segment")

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "case_runtime_plan", lambda case: {})
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", fake_transport)
    monkeypatch.setattr(runner, "_spectrum_case_retry", fake_retry)
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)

    with pytest.raises(BackendResourceError, match="cannot admit"):
        runner.run_cases([{"name": "wide"}], max_workers=2, progress=False, engine="gpu")


def test_startup_check_sends_run_to_cpu_when_a_later_case_is_infeasible(monkeypatch):
    # #266: a fresh run used to plan only cases[0] (narrow), stay on the
    # device, and die on the later wide case.
    from pyrite._backend import BackendResourceError

    narrow = {"name": "narrow", "E_grid": [1.0, 2.0], "E_grid_brem": [1.0, 2.0]}
    wide = {"name": "wide", "E_grid": [1.0, 2.0, 3.0], "E_grid_brem": [1.0, 2.0, 3.0]}
    planned = []

    def fake_plan(case):
        planned.append(case["name"])
        if case is wide:
            raise BackendResourceError("device budget cannot admit 1 segment")
        return {}

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "case_runtime_plan", fake_plan)
    monkeypatch.setattr(runner, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(scheduling, "_admit_cpu_fallback", lambda: None)
    monkeypatch.setattr(
        scheduling,
        "run_case",
        lambda case, *_args, **_kwargs: {"name": case["name"], "gpu": runner._RESOURCE_POLICY.gpu},
    )
    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")

    timings = []
    with pytest.warns(RuntimeWarning, match="device_budget_infeasible"):
        out = runner.run_cases(
            [narrow, wide],
            max_workers=0,
            progress=False,
            engine="auto",
            on_timing=timings.append,
        )

    assert planned == ["wide"]
    assert [(item["name"], item["gpu"]) for item in out] == [("narrow", False), ("wide", False)]
    assert all(
        timing["backend_fallback_reason"].startswith("device_budget_infeasible: ")
        for timing in timings
    )


def test_oom_halving_never_raises_a_chunk_below_the_old_1000_floor():
    # #266: a wide grid's adaptive chunk is already below 1000 segments;
    # halving must shrink it, not reset it to 1000.
    tp = _tp()
    case = {"spec_chunk": 150, "brem_chunk": 150}

    runner._halve_case_spec_chunk(case, tp)
    runner._halve_case_brem_chunk(case, tp)
    assert (case["spec_chunk"], case["brem_chunk"]) == (75, 75)

    case = {"spec_chunk": 1, "brem_chunk": 1}
    runner._halve_case_chunks(case, tp)
    assert (case["spec_chunk"], case["brem_chunk"]) == (1, 1)


class _Pinned:
    """Stands in for a device array held by a callee frame."""


def _holder_frame(sink):
    held = _Pinned()
    sink.append(weakref.ref(held))
    gen = (x for x in range(3))
    next(gen)
    raise DummyOOM("out of memory")


def _outer_raiser(sink):
    _holder_frame(sink)


def _assert_released(sink, error):
    import gc

    gc.collect()
    assert sink[0]() is None
    text = "".join(traceback.format_exception(error))
    assert "_holder_frame" in text
    assert "_outer_raiser" in text
    assert 'raise DummyOOM("out of memory")' in text


def test_exhausted_spectrum_oom_releases_traceback_locals(monkeypatch):
    sink, released = [], []
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, DummyOOM))
    monkeypatch.setattr(runner.BACKEND, "release_memory", lambda: released.append(1))
    monkeypatch.setattr(
        runner, "_spectrum_case", lambda case, tp, record_timing=False: _outer_raiser(sink)
    )
    with pytest.raises(DummyOOM) as info:
        runner._spectrum_case_retry({}, _tp(), max_retries=0)
    assert released
    _assert_released(sink, info.value)


def test_explicit_backend_spectrum_oom_releases_traceback_locals(monkeypatch):
    sink, released = [], []
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, DummyOOM))
    monkeypatch.setattr(runner, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(runner.BACKEND, "release_memory", lambda: released.append(1))
    monkeypatch.setattr(
        runner, "_spectrum_case", lambda case, tp, record_timing=False: _outer_raiser(sink)
    )
    with pytest.raises(DummyOOM) as info:
        runner._spectrum_with_recovery({}, _tp(), engine="cuda")
    assert released
    _assert_released(sink, info.value)


def test_transport_oom_without_resident_releases_traceback_locals(monkeypatch):
    sink, released = [], []
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, DummyOOM))
    monkeypatch.setattr(runner.BACKEND, "release_memory", lambda: released.append(1))
    with pytest.raises(DummyOOM) as info:
        recovery.transport_with_recovery(lambda resident: _outer_raiser(sink), False)
    assert released
    _assert_released(sink, info.value)


def test_transport_oom_after_host_replay_releases_traceback_locals(monkeypatch):
    from pyrite.montecarlo.runner import pool

    sink, released = [], []
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, DummyOOM))
    monkeypatch.setattr(runner.BACKEND, "release_memory", lambda: released.append(1))
    monkeypatch.setattr(pool, "_admit_host_segments", lambda: None)
    with pytest.raises(DummyOOM) as info:
        recovery.transport_with_recovery(lambda resident: _outer_raiser(sink), True)
    assert released
    gc_sink = sink[-1:]
    _assert_released(gc_sink, info.value)


def test_keep_oom_frames_flag_preserves_traceback_locals(monkeypatch):
    sink = []
    monkeypatch.setenv("PYRITE_KEEP_OOM_FRAMES", "1")
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, DummyOOM))
    monkeypatch.setattr(runner.BACKEND, "release_memory", lambda: None)
    with pytest.raises(DummyOOM) as info:
        recovery.transport_with_recovery(lambda resident: _outer_raiser(sink), False)
    tb = info.value.__traceback__
    while tb.tb_frame.f_code.co_name != "_holder_frame":
        tb = tb.tb_next
    assert isinstance(tb.tb_frame.f_locals["held"], _Pinned)
    assert sink[0]() is not None


@pytest.mark.parametrize(
    "failing, repeated, reused",
    [
        ("_characteristic_from_segments", 2, ("_cxr_for_segments",)),
        ("_brem_wide_from_segments", 2, ("_cxr_for_segments", "_characteristic_from_segments")),
    ],
)
def test_allocation_retry_keeps_finished_spectrum_phases(monkeypatch, failing, repeated, reused):
    from tests.helpers.segments import runner_transport_payload

    calls = dict.fromkeys(
        ("_cxr_for_segments", "_characteristic_from_segments", "_brem_wide_from_segments"), 0
    )

    def scorer(name):
        def score(*_args, **_kwargs):
            calls[name] += 1
            if name == failing and calls[name] == 1:
                raise DummyOOM
            return np.ones(2)

        return score

    for name in calls:
        monkeypatch.setattr(runner, name, scorer(name))
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu_oom", (DummyOOM,))
    tp = runner_transport_payload(
        segs={"n_backscattered": 0, "n_missed": 0, "Ne": 1, "L_ang": np.array([1.0])},
        E_grid=np.array([100.0, 200.0]),
        E_brem=np.array([100.0, 200.0]),
        n_hat=np.array([0.0, 0.0, 1.0]),
        groove=None,
    )
    case = {"name": "retry", "crystal": "hopg", "E0_keV": 30.0, "brem_chunk": 100}

    out = recovery._spectrum_case_retry(case, tp)

    assert calls[failing] == repeated
    assert all(calls[name] == 1 for name in reused)
    assert "_spectrum_phase_cache" not in case
    np.testing.assert_array_equal(out["spec"], np.ones(2))


def test_characteristic_oom_halves_only_characteristic_chunk(monkeypatch):
    """A characteristic OOM never shrinks the brem chunk (#1455)."""
    calls = []

    def fake_spectrum(case, tp, record_timing=False):
        calls.append((case.get("brem_chunk"), case.get("characteristic_chunk")))
        if len(calls) <= 2:
            raise runner._SpectrumPhaseOOM("characteristic", DummyOOM())
        return {"ok": True}

    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    case = {"spec_chunk": 30_000, "brem_chunk": 100_000, "characteristic_chunk": 40_000}

    out = runner._spectrum_case_retry(case, _tp(), max_retries=3)

    assert calls == [(100_000, 40_000), (100_000, 20_000), (100_000, 10_000)]
    assert case == {"spec_chunk": 30_000, "brem_chunk": 100_000, "characteristic_chunk": 40_000}
    assert out["_attempted_brem_chunk"] == out["_effective_brem_chunk"] == 100_000
    assert out["_attempted_characteristic_chunk"] == 40_000
    assert out["_effective_characteristic_chunk"] == 10_000
    assert out["_characteristic_gpu_oom_retries"] == 2
    assert out["_brem_gpu_oom_retries"] == 0


def test_brem_oom_keeps_the_characteristic_chunk(monkeypatch):
    calls = []

    def fake_spectrum(case, tp, record_timing=False):
        calls.append((case.get("brem_chunk"), case.get("characteristic_chunk")))
        if len(calls) == 1:
            raise runner._SpectrumPhaseOOM("brem", DummyOOM())
        return {"ok": True}

    monkeypatch.setattr(runner, "_spectrum_case", fake_spectrum)
    out = runner._spectrum_case_retry({"brem_chunk": 100_000}, _tp(), max_retries=3)

    assert calls == [(100_000, None), (50_000, None)]
    # The CPU automatic characteristic chunk follows the line grid, not brem.
    automatic = runner._admit_chunk(runner._adaptive_chunk(2000), 2000)
    assert out["_attempted_characteristic_chunk"] == automatic
    assert out["_effective_characteristic_chunk"] == automatic


def test_allocation_retry_counts_pruning_diagnostics_once(monkeypatch):
    """A retry after a finished continuum does not repeat its pruning record (#1600)."""
    from pyrite.montecarlo.runner import absorption_pruning, diffracted_brem
    from pyrite.montecarlo.spectrum import _escape_pruning
    from tests.helpers.segments import runner_transport_payload

    def scored(family):
        def score(*_args, **_kwargs):
            state = _escape_pruning._ACTIVE.get()
            if state is not None:
                state.record(family, 4, 1)
            return np.ones(2)

        return score

    # Exercise the GPU's admitted line-pruning scope even in a CPU test.
    monkeypatch.setattr(absorption_pruning, "line_admission_refusal", lambda: None)
    monkeypatch.setattr(runner, "_cxr_for_segments", scored("cxr"))
    monkeypatch.setattr(runner, "_characteristic_from_segments", lambda *a, **kw: np.ones(2))
    monkeypatch.setattr(runner, "_brem_wide_from_segments", scored("brem"))
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu_oom", (DummyOOM,))
    original = diffracted_brem.case_diffracted_brem
    failures = []

    def diffracted(*args, **kwargs):
        if failures:
            return original(*args, **kwargs)
        failures.append(True)
        raise DummyOOM

    def transport():
        return runner_transport_payload(
            segs={"n_backscattered": 0, "n_missed": 0, "Ne": 1, "L_ang": np.array([1.0])},
            E_grid=np.array([100.0, 200.0]),
            E_brem=np.array([100.0, 200.0]),
            n_hat=np.array([0.0, 0.0, 1.0]),
            groove=None,
        )

    case = {
        "name": "retry",
        "crystal": "hopg",
        "E0_keV": 30.0,
        "brem_chunk": 100,
        "absorption_pruning": {"threshold": 1e-8, "lines": True},
    }
    reference = recovery._spectrum_case_retry(dict(case), transport())
    assert not failures
    monkeypatch.setattr(diffracted_brem, "case_diffracted_brem", diffracted)
    retried = recovery._spectrum_case_retry(dict(case), transport())
    assert failures
    assert reference["absorption_pruning"]["counts"]["cxr"]["calls"] == 1
    assert reference["absorption_pruning"]["counts"]["brem"]["calls"] == 1
    assert retried["absorption_pruning"] == reference["absorption_pruning"]


@pytest.mark.parametrize("bounded, depth, count", [(False, 3, 3), (True, 1, 2)])
def test_process_gpu_dispatch_records_actual_depth(monkeypatch, bounded, depth, count):
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_: 2)
    monkeypatch.setattr(scheduling, "_gpu_pipeline_prefetch", lambda *_: 3)
    monkeypatch.setattr(scheduling, "_device_budget_fallback", lambda *_: None)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(scheduling, "_process_pool_kwargs", lambda **_: {})
    monkeypatch.setattr(scheduling, "_transport_case", lambda case: case)
    monkeypatch.setattr(scheduling, "_spectrum_with_recovery", lambda *_, **kw: {})
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", _SyncProcessPoolExecutor)
    completed = []
    record = SweepDispatch("process", bounded)
    runner.run_cases(
        [{"name": f"case-{index}"} for index in range(3)],
        gpu_transport_executor="process",
        should_stop=(lambda: len(completed) >= count) if bounded else None,
        callback=lambda index, *_: completed.append(index),
        progress=False,
        _dispatch_record=record,
    )
    assert completed == list(range(count))
    assert record.execution_mode == "gpu-pipeline"
    assert record.feeder == "process"
    assert record.effective_workers == 2
    assert record.prefetch_depth == depth
    assert record.dispatched_case_count == count
    assert record.started
