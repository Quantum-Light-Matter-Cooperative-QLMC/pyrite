"""Durable adaptive/grid/scoring restart with per-primary fiber orientations."""

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import block_transport, cxr_grid
from pyrite.montecarlo.runner.adaptive import without_wall_clock
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from tests.helpers.runner import replay_thickness_ang
from tests.montecarlo.runner.test_fiber_adaptive_1503 import _case, _precision


@pytest.mark.slow
@pytest.mark.parametrize(
    ("joint", "spectral"),
    [(False, False), (True, False), (True, True)],
    ids=["roll", "joint", "joint-spectral"],
)
@pytest.mark.parametrize(
    "phase_to_interrupt", ["stopping", "grid", "scoring", "spacing refinement"]
)
def test_history_fiber_restart(monkeypatch, tmp_path, joint, spectral, phase_to_interrupt):
    """A resumed prefix must keep the orientations, stopping decisions and grid."""
    extra = (
        dict(
            spectral_bands_eV=((500.0, 750.0), (750.0, 1000.0)),
            spectral_measured_bands_eV=((500.0, 1000.0),),
            spectral_response=((0.75, 0.5),),
            vov_consecutive_checks=2,
            tail_primary_count=4,
        )
        if spectral
        else {}
    )
    case = dict(
        _case(
            _precision(**extra),
            history=True,
            joint=joint,
            auto_grid=True,
            thickness_ang=replay_thickness_ang(5000.0, interpreted=500.0),
        )
    )
    case["seed"] = 101
    # The small test population need not satisfy a production tail tolerance.
    case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.01
    monkeypatch.delenv("PYRITE_STREAM_CHECKPOINT_DIR", raising=False)
    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    monkeypatch.setattr(cxr_grid, "store_coordinates", lambda key, record: None)
    if phase_to_interrupt == "spacing refinement":
        monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "1")
    reference = run_case_streamed(case, 7, transport_core="per-electron")

    original = block_transport.retry_step_budget
    announce = runner._announce_transport_pass
    phase = None
    interrupted = False
    retrying = False
    starts = []

    def announced(name):
        nonlocal phase
        phase = name
        return announce(name)

    def interrupt(*args, **kwargs):
        nonlocal interrupted
        start = kwargs["start"]
        if phase == phase_to_interrupt:
            if retrying:
                starts.append(start)
            elif start > 0 and not interrupted:
                interrupted = True
                raise InterruptedError("history fiber simulated interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_announce_transport_pass", announced)
    monkeypatch.setattr(block_transport, "retry_step_budget", interrupt)
    with pytest.raises(InterruptedError, match="history fiber simulated interruption"):
        run_case_streamed(case, 7, transport_core="per-electron", checkpoint_dir=tmp_path)
    assert interrupted
    assert list(tmp_path.rglob("state.pkl")), "no durable prefix was written"
    retrying = True
    resumed = run_case_streamed(case, 7, transport_core="per-electron", checkpoint_dir=tmp_path)
    assert starts and starts[0] > 0, "resume did not skip the committed prefix"
    assert without_wall_clock(resumed["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    for field in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid", "E_grid_brem"):
        if BACKEND.name in ("cuda", "rocm") and field == "spec":
            # GPU spectrum reductions may differ at FP64 roundoff level.
            # Keep this tolerance much tighter than cross-route physics parity.
            peak = float(np.max(np.abs(reference[field])))
            np.testing.assert_allclose(
                resumed[field],
                reference[field],
                rtol=1e-12,
                atol=1e-14 * peak,
                equal_nan=False,
                err_msg=field,
            )
        else:
            np.testing.assert_array_equal(resumed[field], reference[field], err_msg=field)
    for field in ("n_segments", "brem_lattice_share"):
        assert resumed[field] == reference[field], field
    # Block restart keeps the measure route: the #1461 pair memo is off.
    route = dict(resumed["_adaptive_route"])
    assert route.pop("pair_memo") == "off"
    assert route == {k: v for k, v in reference["_adaptive_route"].items() if k != "pair_memo"}
    grid = resumed["_streamed_line_grid_pass"]
    assert grid["line_population_bytes"] == 0
    if phase_to_interrupt == "spacing refinement":
        assert grid["spacing_evidence_mode"] == "bounded-bracket"
        assert grid["spacing_replays"] >= 1
    assert not list(tmp_path.rglob("state.pkl")), "successful run leaked restart state"
