"""Live streamed spectrum scoring over electron blocks (#611).

Streaming scores each transport block as it finishes and keeps none of them.
Spectra must equal the joined full-trajectory path up to summation order,
transport counts must be exact, and unsupported cases must fail before any
transport.
"""

import gc
import weakref

import numpy as np
import pytest

from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.config import TransportKernelTuning
from pyrite.montecarlo import runner
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE
from pyrite.montecarlo.runner import block_transport
from pyrite.montecarlo.runner.stream_sizing import MemoryBlockSizer
from pyrite.montecarlo.runner.streamed_scoring import (
    LIVE_STREAM_REFUSED_KEYS,
    STREAM_REFUSED_KEYS,
    run_case_streamed,
    streaming_refusal,
)
from tests.helpers import scaled_rtol
from tests.helpers.runner import interpreted_cpu

SPECTRA = ("spec", "spec_characteristic", "brem_wide", "brem")


def _case(thickness_ang):
    sweep = Sweep(
        material="hopg",
        # Fixed families: streaming, not measured selection, is under test (#1301).
        n_families=2,
        thickness_ang=thickness_ang,
        beam=BeamSpec(energy_keV=30.0),
        tilt_deg=30.0,
        n_electrons=8,
        n_electrons_brem=8,
    )
    base = dict(build_cases(sweep)[0])
    # A final line grid (no case-local resolution) and unequal populations,
    # which exercise the per-estimator electron limits.
    base.pop("line_grid_policy")
    return {**base, "Ne": 40, "Ne_brem": 52}


@pytest.fixture(scope="module")
def case():
    # Keep histories longer than the 40-row rollback target.
    return _case(1e4)


@pytest.fixture(scope="module")
def recovery_case(case):
    # OOM injection depends on block boundaries and uses a relative row budget.
    return _case(2000.0) if interpreted_cpu() else case


@pytest.fixture(scope="module")
def reference(case):
    transport = runner._transport_case(case, transport_core="per-electron")
    return runner._spectrum_case(case, transport)


def test_case_is_streamable(case):
    assert case.get("line_grid_policy") is None


@pytest.mark.parametrize("block", [7, 20, 52, 1000])
def test_streamed_spectra_match_the_full_trajectory_path(case, reference, block):
    streamed = run_case_streamed(case, block, transport_core="per-electron")
    for key in SPECTRA:
        np.testing.assert_allclose(streamed[key], reference[key], rtol=1e-12, atol=0, err_msg=key)
    np.testing.assert_array_equal(streamed["E_grid"], reference["E_grid"])
    np.testing.assert_array_equal(streamed["E_grid_brem"], reference["E_grid_brem"])
    for key in ("eta", "hit_frac", "n_segments"):
        assert streamed[key] == reference[key], key


@pytest.mark.parametrize("key", STREAM_REFUSED_KEYS + LIVE_STREAM_REFUSED_KEYS)
def test_unsupported_cases_fail_before_transport(monkeypatch, case, key):
    def no_transport(*args, **kwargs):
        raise AssertionError("transport ran")

    monkeypatch.setattr(runner, "_transport_case", no_transport)
    with pytest.raises(ValueError, match="cannot stream"):
        run_case_streamed({**case, key: {"coherence": "x"}}, 10)


def test_bunch_transition_radiation_is_refused(monkeypatch, case):
    monkeypatch.setattr(runner, "_transport_case", None)
    with pytest.raises(ValueError, match="bunch transition radiation"):
        run_case_streamed({**case, "transition_radiation": {"coherence": "bunch"}}, 10)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("secondary_threshold_eV", 1000.0),
        ("pair_production_model", "penelope-2024"),
        ("positron_transport", True),
    ],
)
def test_cascade_keys_are_live_streamable(key, value):
    """Lineage-addressed cascade RNG makes primary blocks exact (#923).

    Joined-vs-streamed equality lives in ``test_streamed_cascades.py``.
    """
    assert streaming_refusal({key: value}, live=True) is None


def test_lockstep_limit_too_small_for_one_block(case):
    with pytest.raises(ValueError, match="lockstep"):
        run_case_streamed(case, 10, transport_core="lockstep")


@pytest.mark.parametrize("memory_target", [False, True])
def test_lockstep_stream_matches_retained_with_short_tail(case, memory_target):
    width = LOCKSTEP_BLOCK_SIZE
    fixed = {**case, "Ne": width - 1, "Ne_brem": width + 3, "thickness_ang": 500.0}
    expected = runner.run_case(fixed, transport_core="lockstep")
    limit = MemoryBlockSizer(1024, TransportKernelTuning()) if memory_target else width + 1
    actual = run_case_streamed(fixed, limit, transport_core="lockstep")
    if isinstance(limit, MemoryBlockSizer):
        assert limit.spans == [(0, width), (width, width + 3)]
    for key in SPECTRA:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=0, err_msg=key)
    for key in ("eta", "hit_frac", "n_segments"):
        assert actual[key] == expected[key]


def test_consumed_blocks_are_released_before_the_next_block(monkeypatch):
    live = []

    def simulate_block(start, stop):
        # The previous block must already be unreachable when the next starts.
        gc.collect()
        assert all(ref() is None for ref in live)
        L = np.ones(3 * (stop - start))
        live.append(weakref.ref(L))
        ids = np.repeat(np.arange(stop - start), 3)
        return {"L_ang": L, "electron_id": ids, "Ne": stop - start, "n_backscattered": 1}

    released = []

    def release():
        gc.collect()
        assert all(ref() is None for ref in live)
        released.append(True)

    monkeypatch.setattr(block_transport.BACKEND, "release_memory", release)
    seen = []
    counts = block_transport.transport_electron_blocks(
        simulate_block,
        10,
        4,
        seed=0,
        bunch={},
        consume=lambda block: seen.append(int(block["electron_id"].max())),
    )
    assert len(released) == 3
    assert seen == [3, 7, 9]  # globalized indices
    assert counts["Ne"] == 10 and counts["n_backscattered"] == 3


@pytest.mark.parametrize("phase", ["transport", "spec_characteristic", "brem_wide"])
def test_streamed_oom_replays_only_failed_block(recovery_case, monkeypatch, phase):
    """A late OOM must neither re-score earlier blocks nor count failed rows."""
    from pyrite.montecarlo.runner import case_driver, pool
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter

    case = recovery_case
    expected = run_case_streamed(case, 20, transport_core="per-electron")
    simulate, evaluate = case_driver.simulate_trajectories, EmissionAdapter.evaluate
    calls, failed = [], []

    class AllocatorOOM(RuntimeError):
        pass

    def transport(*args, **kwargs):
        start, resident = kwargs["_electron_start"], kwargs["keep_segments_on_device"]
        calls.append((start, resident))
        if phase == "transport" and start == 20 and resident and not failed:
            failed.append(True)
            raise AllocatorOOM()
        # Exercise the exact driver/recovery path without requiring hardware.
        kwargs.update(transport_core="per-electron", keep_segments_on_device=False)
        return simulate(*args, **kwargs)

    def score(self, batch, slot, **kwargs):
        if slot == phase and int(batch.segments["electron_id"].min()) == 20 and not failed:
            failed.append(True)
            raise AllocatorOOM()
        return evaluate(self, batch, slot, **kwargs)

    monkeypatch.setattr(runner, "_case_transport_core", lambda *_: "cuda")
    monkeypatch.setattr(case_driver, "simulate_trajectories", transport)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, AllocatorOOM))
    monkeypatch.setattr(pool, "_admit_host_segments", lambda: None)
    monkeypatch.setattr(EmissionAdapter, "evaluate", score)
    actual = run_case_streamed(case, 20, transport_core="cuda")
    assert failed
    assert np.any(expected["spec_characteristic"] > 0) and np.any(expected["brem_wide"] > 0)
    assert calls == (
        [(0, True), (20, True), (20, False), (40, True)]
        if phase == "transport"
        else [(0, True), (20, True), (40, True)]
    )
    if phase == "transport":
        assert actual["_transport_gpu_oom_retries"] == 1
        assert actual["_recovery_path"] == "host_segments"
    for key in SPECTRA:
        np.testing.assert_allclose(
            actual[key],
            expected[key],
            rtol=scaled_rtol(1e-12, eps_multiple=16),
            atol=0,
            err_msg=key,
        )
    for key in ("eta", "hit_frac", "n_segments", "line_data_coverage"):
        np.testing.assert_equal(actual[key], expected[key], err_msg=key)


def _cuda_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.hardware
@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
def test_cuda_blocked_fixed_grid_prism_parity(case, monkeypatch):
    """Reuse the seed and short tail with the production fused path and the array query."""
    from pyrite._backend import BACKEND, REAL
    from pyrite.montecarlo.runner import streamed_scoring
    from pyrite.montecarlo.spectrum import _prism_exit_cuda

    if BACKEND.name != "cuda" or REAL != np.float32:
        pytest.skip("requires CUDA scoring in FP32")
    case = {**case, "crystal_width_mm": 5.0, "crystal_height_mm": 5.0}
    with monkeypatch.context() as patch:
        patch.setattr(streamed_scoring, "_fixed_prism_batch", lambda batch, source_rows: batch)
        reference = run_case_streamed(case, 20, transport_core="cuda")

    kernel = _prism_exit_cuda._kernel
    launches = []

    def observe(cp):
        launches.append(True)
        return kernel(cp)

    monkeypatch.setattr(_prism_exit_cuda, "_kernel", observe)
    actual = run_case_streamed(case, 20, transport_core="cuda")
    assert len(launches) >= 3  # 52 histories in two full blocks and a tail.
    for key in (*SPECTRA, "E_grid", "E_grid_brem"):
        assert actual[key].dtype == reference[key].dtype
        assert actual[key].tobytes() == reference[key].tobytes(), key


@pytest.mark.slow
@pytest.mark.hardware
@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("oom_phase", [None, "transport", "spec_characteristic", "brem_wide"])
def test_cuda_streamed_residency_and_replay(case, monkeypatch, oom_phase):
    """Resident, host and recovered CUDA blocks have identical spectra (#914)."""
    import cupy

    from pyrite.montecarlo.runner import case_driver
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter

    original_transport = runner._transport_case

    def host_transport(*args, **kwargs):
        return original_transport(*args, **{**kwargs, "keep_segments_on_device": False})

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_transport_case", host_transport)
        expected = run_case_streamed(case, 20, transport_core="cuda")

    simulate, evaluate = case_driver.simulate_trajectories, EmissionAdapter.evaluate
    attempts, residency, failed = [], [], []

    def transport(*args, **kwargs):
        start, keep = kwargs.get("_electron_start", 0), kwargs["keep_segments_on_device"]
        attempts.append((start, keep))
        if oom_phase == "transport" and start == 20 and keep and not failed:
            failed.append(True)
            raise cupy.cuda.memory.OutOfMemoryError(1, 1)
        return simulate(*args, **kwargs)

    def score(self, batch, slot, **kwargs):
        start = int(batch.segments["electron_id"].min())
        resident = isinstance(batch.segments["r_mid"], cupy.ndarray)
        residency.append(resident)
        if slot == oom_phase and start == 20 and not failed:
            failed.append(True)
            raise cupy.cuda.memory.OutOfMemoryError(1, 1)
        return evaluate(self, batch, slot, **kwargs)

    raw_residency = []
    original_add = runner.streamed_scoring.BlockSpectrumScorer.add

    def add(self, block):
        raw_residency.append(isinstance(block["r_mid"], cupy.ndarray))
        return original_add(self, block)

    monkeypatch.setattr(case_driver, "simulate_trajectories", transport)
    monkeypatch.setattr(EmissionAdapter, "evaluate", score)
    monkeypatch.setattr(runner.streamed_scoring.BlockSpectrumScorer, "add", add)
    actual = run_case_streamed(case, 20, transport_core="cuda")
    assert residency and all(residency)
    assert attempts == (
        [(0, True), (20, True), (40, True)]
        if oom_phase != "transport"
        else [(0, True), (20, True), (20, False), (40, True)]
    )
    assert raw_residency == (
        [True, True, True] if oom_phase != "transport" else [True, False, True]
    )
    for key in SPECTRA:
        np.testing.assert_allclose(
            actual[key],
            expected[key],
            rtol=scaled_rtol(1e-12, eps_multiple=16),
            atol=0,
            err_msg=key,
        )
    for key in ("eta", "hit_frac", "n_segments", "line_data_coverage"):
        np.testing.assert_equal(actual[key], expected[key], err_msg=key)
    regrouped = {
        "spec_characteristic": {"spec_characteristic"},
        "brem_wide": {"brem", "brem_wide"},
    }.get(oom_phase, set())
    for key in set(SPECTRA) - regrouped:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    if oom_phase is None:
        joined = runner._spectrum_case(case, original_transport(case, transport_core="cuda"))
        # Whole-electron regrouping in fp32: the #611 16-epsilon sum allowance.
        for key in SPECTRA:
            np.testing.assert_allclose(
                actual[key], joined[key], rtol=16 * np.finfo(np.float32).eps, atol=0, err_msg=key
            )
        for key in ("eta", "hit_frac", "n_segments"):
            assert actual[key] == joined[key], key


@pytest.mark.parametrize("component", ["characteristic", "brem", "brem-eedl"])
def test_escape_oom_chunks_rows_without_replaying_transport(recovery_case, monkeypatch, component):
    """Scoring scratch must shrink even when transport's entire block fits (#915)."""
    from pyrite.montecarlo.runner import case_driver
    from pyrite.montecarlo.spectrum import characteristic, segment_escape

    case = recovery_case
    if component == "brem-eedl":
        case = {**case, "radiative_model": None, "bremsstrahlung_model": "eedl"}
    expected = run_case_streamed(case, 20, transport_core="per-electron")
    module = characteristic if component == "characteristic" else segment_escape
    target = "segment_escape_paths" if component == "characteristic" else "_segment_escape_paths"
    escape = getattr(module, target)
    simulate = case_driver.simulate_trajectories
    starts, failures = [], []
    row_budget = []

    class AllocatorOOM(RuntimeError):
        pass

    def transport(*args, **kwargs):
        starts.append(kwargs["_electron_start"])
        return simulate(*args, **kwargs)

    def bounded_escape(segments, index, *args, **kwargs):
        if component != "characteristic" and "_stream_escape_recovery" not in segments:
            return escape(segments, index, *args, **kwargs)
        if not row_budget:
            row_budget.append(max(1, int(index.size) // 4))
        if index.size > row_budget[0]:
            failures.append(int(index.size))
            raise AllocatorOOM("escape scratch exceeds available memory")
        return escape(segments, index, *args, **kwargs)

    monkeypatch.setattr(case_driver, "simulate_trajectories", transport)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda e: isinstance(e, AllocatorOOM))
    monkeypatch.setattr(module, target, bounded_escape)
    actual = run_case_streamed(case, 20, transport_core="per-electron")
    assert failures
    assert starts == [0, 20, 40]
    assert np.any(expected["spec_characteristic"] > 0)
    for key in SPECTRA:
        np.testing.assert_allclose(
            actual[key],
            expected[key],
            rtol=scaled_rtol(1e-12, eps_multiple=16),
            atol=0,
            err_msg=key,
        )
    if component != "characteristic":
        np.testing.assert_array_equal(actual["brem_wide"], expected["brem_wide"])
    for key in ("eta", "hit_frac", "n_segments", "line_data_coverage"):
        assert actual[key] == expected[key], key


@pytest.mark.parametrize("target", [40, "auto"])
def test_segment_batches_rollback_and_keep_histories(case, reference, monkeypatch, target):
    from pyrite.montecarlo.runner.stream_sizing import ScoringBatchTuner
    from pyrite.montecarlo.runner.streamed_scoring import BlockSpectrumScorer

    monkeypatch.setattr(
        ScoringBatchTuner, "for_backend", staticmethod(lambda: ScoringBatchTuner(20))
    )
    original = BlockSpectrumScorer._add
    seen = set()
    failed = False

    def score(self, block):
        nonlocal failed
        ids = set(block["elec_id"])
        assert len(block["L_ang"]) <= 40 or len(ids) == 1
        assert not ids.intersection(seen)
        if seen and not failed:
            failed = True
            raise MemoryError("late slice")
        seen.update(ids)
        original(self, block)

    add = BlockSpectrumScorer.add

    def retry(self, block):
        initial = self.tuner
        try:
            add(self, block)
        except MemoryError:
            assert self.tuner == initial
            seen.clear()
            add(self, block)

    monkeypatch.setattr(BlockSpectrumScorer, "_add", score)
    monkeypatch.setattr(BlockSpectrumScorer, "add", retry)
    actual = run_case_streamed(case, 52, segment_target=target, transport_core="per-electron")
    assert failed
    assert actual["n_segments"] == reference["n_segments"]
    for key in SPECTRA:
        np.testing.assert_allclose(actual[key], reference[key], rtol=1e-12, atol=0)


@pytest.mark.slow
@pytest.mark.hardware
@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("target", [40, "auto"])
def test_cuda_segment_target_matches_electron_blocks(case, target, monkeypatch):
    from pyrite.montecarlo.runner.stream_sizing import ScoringBatchTuner

    monkeypatch.setattr(
        ScoringBatchTuner, "for_backend", staticmethod(lambda: ScoringBatchTuner(40))
    )
    expected = run_case_streamed(case, 20, transport_core="cuda")
    actual = run_case_streamed(case, 20, segment_target=target, transport_core="cuda")
    for key in ("eta", "hit_frac", "n_segments"):
        assert actual[key] == expected[key]
    for key in SPECTRA:
        np.testing.assert_allclose(
            actual[key], expected[key], rtol=scaled_rtol(1e-12, eps_multiple=16), atol=0
        )


@pytest.mark.parametrize("key", ["adaptive_precision", "cone_split", "line_roulette"])
def test_segment_target_refuses_incompatible_cases_before_transport(case, key, monkeypatch):
    monkeypatch.setattr(runner, "_transport_case", None)
    with pytest.raises(ValueError, match="stream_block_segments"):
        run_case_streamed({**case, key: {}}, 20, segment_target=40)


@pytest.mark.parametrize(
    ("costs", "expected"), [((1, 0.7, 0.9), 200), ((1, 2, 0.7), 50), ((1, 0.97, 1), 100)]
)
def test_auto_scoring_compares_median_cost_per_row(costs, expected):
    from pyrite.montecarlo.runner.stream_sizing import ScoringBatchTuner

    tuner = ScoringBatchTuner(100)
    assert tuner.observe(80, 1) is tuner
    assert tuner.observe(101, 1) is tuner
    tuner = tuner.observe(100, 999)
    for i in range(9):
        rows = tuner.target
        assert rows == (100, 200, 50)[i % 3]
        tuner = tuner.observe(rows, rows * costs[i % 3] * (100 if i == 1 else 1))
    assert tuner.target == tuner.chosen == expected
    assert tuner.observe(expected, 10) is tuner


def test_auto_scoring_learns_on_real_histories(case, reference, monkeypatch):
    from pyrite.montecarlo.runner.stream_sizing import ScoringBatchTuner

    monkeypatch.setattr(
        ScoringBatchTuner, "for_backend", staticmethod(lambda: ScoringBatchTuner(50))
    )
    actual = run_case_streamed(case, 52, segment_target="auto", transport_core="per-electron")
    assert actual["_stream_scoring_tuning"]["samples"] > 0
    for key in SPECTRA:
        np.testing.assert_allclose(actual[key], reference[key], rtol=1e-12, atol=0)
    assert actual["n_segments"] == reference["n_segments"]
