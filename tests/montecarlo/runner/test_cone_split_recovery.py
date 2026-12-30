"""Streamed detector-cone checkpoint recovery and step-budget retries.

Validation: detector-cone-variance-reduction
"""

import warnings

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._precision import Precision
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import without_wall_clock
from tests.helpers import host_backend_only
from tests.helpers.chunks import set_chunk_floor
from tests.helpers.runner import interpreted_cpu
from tests.montecarlo.runner.test_cone_split_option import ORIENTATION_ROUTES, _orientation_split


def _recovery_case(n, mode):
    if interpreted_cpu():
        # Shorter tracks with real copies in each block. Seed 2 splits
        # parents 5, 14, 19 and 20, straddling the interruption at 8.
        return {**_orientation_split(n, mode, thickness_ang=2500.0), "seed": 2}
    return _orientation_split(n, mode)


def _assert_same_streamed_split(actual, reference):
    assert reference["cone_split"]["copies"] > 0
    for key in ("cone_split", "n_segments", "brem_lattice_share"):
        assert actual[key] == reference[key]
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)


@host_backend_only("bitwise restart comparison uses deterministic host reductions")
@pytest.mark.parametrize(
    "phase_to_interrupt,mode",
    [
        *(("scoring", mode) for mode in ORIENTATION_ROUTES),
        pytest.param("stopping", "mc-sampled", marks=pytest.mark.slow),
        ("grid", "mc-sampled"),
    ],
)
def test_orientation_split_resumes_a_committed_streamed_prefix(
    monkeypatch, tmp_path, phase_to_interrupt, mode
):
    from pyrite._cxr_grid_policy import resolve_cxr_grid_policy
    from pyrite.montecarlo.runner import block_transport, cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    adaptive = phase_to_interrupt != "scoring"
    case = _recovery_case(24 if adaptive else 16, mode)
    monkeypatch.delenv("PYRITE_STREAM_CHECKPOINT_DIR", raising=False)
    if adaptive:
        case["line_grid_policy"] = resolve_cxr_grid_policy(
            start_eV=200.0,
            stop_eV=3700.0,
            bandwidth_policy="kinematic-ceiling",
            per_call={"quadrature": "bin-mean", "resolution": "sinc-nyquist"},
        ).payload()
        case["adaptive_precision"] = Precision(
            target_rse=0.5,
            min_histories=24,
            max_histories=32,
            observables=("cxr",),
            max_history_share=1.0,
            min_effective_histories=0.0,
            max_variance_of_variance=1.0,
            stability_checks=0,
        ).to_dict()
        set_chunk_floor(monkeypatch, 8)
        monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda _: None)
        monkeypatch.setattr(cxr_grid, "store_coordinates", lambda *_: None)

    transport = block_transport.retry_step_budget
    announce = runner._announce_transport_pass
    phase = None
    starts = []

    def announced(name):
        nonlocal phase
        phase = name
        return announce(name)

    def interrupt(*args, start, **kwargs):
        if phase == phase_to_interrupt:
            starts.append(start)
            if starts == [0, 8]:
                raise InterruptedError("second block interrupted")
        return transport(*args, start=start, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        reference = run_case_streamed(case, 8, transport_core="per-electron")
        monkeypatch.setattr(runner, "_announce_transport_pass", announced)
        monkeypatch.setattr(block_transport, "retry_step_budget", interrupt)
        with pytest.raises(InterruptedError, match="second block interrupted"):
            run_case_streamed(case, 8, transport_core="per-electron", checkpoint_dir=tmp_path)
        assert list(tmp_path.rglob("state.pkl"))
        resumed = run_case_streamed(case, 8, transport_core="per-electron", checkpoint_dir=tmp_path)

    assert starts == ([0, 8, 8, 16] if adaptive else [0, 8, 8])
    assert not list(tmp_path.rglob("state.pkl"))
    _assert_same_streamed_split(resumed, reference)
    if adaptive:
        assert resumed["adaptive_sampling"]["stop_reason"] == "converged"
        assert resumed["adaptive_sampling"]["realized_electrons"] == 24
        assert without_wall_clock(resumed["adaptive_sampling"]) == without_wall_clock(
            reference["adaptive_sampling"]
        )


@host_backend_only("bitwise retry comparison uses deterministic host reductions")
@pytest.mark.parametrize(
    "roulette,mode", [(False, "mc-sampled"), *((True, mode) for mode in ORIENTATION_ROUTES)]
)
def test_orientation_split_retries_a_nonzero_streamed_block(monkeypatch, roulette, mode):
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.transport import TransportStepLimitError

    case = _recovery_case(24, mode)
    if roulette:
        from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette

        case["line_roulette"] = LineRoulette(
            floor=0.5, pilot_histories=2, model=SPLIT_ROULETTE_MODEL
        ).to_dict()
    simulate = runner.case_driver.simulate_trajectories
    attempts = []

    def fail_initial_budget(*args, max_steps, **kwargs):
        start = kwargs["_electron_start"]
        attempts.append((start, max_steps))
        if start == 8 and max_steps == 1000:
            raise TransportStepLimitError(1, args[1], max_steps)
        return simulate(*args, max_steps=max_steps, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        reference = run_case_streamed(case, 8, transport_core="per-electron")
        monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "1000")
        monkeypatch.setattr(runner.case_driver, "simulate_trajectories", fail_initial_budget)
        retried = run_case_streamed(case, 8, transport_core="per-electron")

    assert attempts == [(0, 1000), (8, 1000), (8, 2000), (16, 1000)]
    _assert_same_streamed_split(retried, reference)
    if roulette:
        assert reference["line_roulette"]["primaries_at_floor"] > 0
        assert retried["line_roulette"] == reference["line_roulette"]
