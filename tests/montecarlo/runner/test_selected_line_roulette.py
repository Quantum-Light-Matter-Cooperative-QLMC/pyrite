"""Selected-domain roulette: selection stays analog, production uses one draw.

Validation: line-scoring-roulette
Validation: reflection-yield-tolerance-selector
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import reflection_cutoff as rc
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from tests.montecarlo.runner.test_reflection_selection_spectrum import (
    SELECTED_RTOL,
    SELECTION,
    _transported,
)
from tests.montecarlo.transport.test_streamed_selection import assert_same_selection


def test_reference_is_analog_and_production_scores_all_parts(monkeypatch):
    grid = np.array([500.0, 1000.0])
    case = {"hkl_list": [(1, 0, 0), (2, 0, 0), (3, 0, 0)]}
    seen = []

    def score_parts(batch, parts):
        assert batch.truncation_audit == {"sentinel": True}
        seen.extend(hkl for part in parts for hkl in part["hkl_list"])
        return np.ones(2)

    screen = SimpleNamespace(
        n=6, policy=SimpleNamespace(pilot_histories=2), score_parts=score_parts
    )
    batch = EmissionBatch(
        {}, grid, case, None, truncation_audit={"sentinel": True}, line_screen=screen
    )
    record = {"selection_histories": {"lines": 2}}

    def select(_emission, reference, _n, **_kwargs):
        assert reference.line_screen is None
        assert reference.truncation_audit is None
        return case, record

    monkeypatch.setattr(rc, "select_batch_reflections", select)
    monkeypatch.setattr(rc, "selection_call_sizes", lambda *_: {None: 1})
    spec, actual, pruned = rc.selected_batch_spectrum(None, batch, 6)
    assert actual is record
    assert pruned is case
    assert seen == case["hkl_list"]
    np.testing.assert_array_equal(spec, np.ones(2))
    record["selection_histories"]["lines"] = 1
    with pytest.raises(ValueError, match="pilot must fit"):
        rc.selected_batch_spectrum(None, batch, 6)


def test_selected_floor_one_keeps_cutoff_and_spectrum(monkeypatch):
    monkeypatch.setattr(rc, "SELECTION_HISTORIES", 2)
    case, transport = _transported()
    case = {**case, "reflection_selection": SELECTION}
    plain = runner._spectrum_case(case, transport)
    policy = LineRoulette(floor=1.0, pilot_histories=2).to_dict()
    weighted = runner._spectrum_case({**case, "line_roulette": policy}, transport)
    assert_same_selection(weighted["reflection_selection"], plain["reflection_selection"])
    for key in ("spec", "spec_characteristic", "brem_wide", "brem"):
        np.testing.assert_allclose(weighted[key], plain[key], rtol=SELECTED_RTOL, atol=0)
    assert weighted["line_roulette"]["added_mass_variance"] == 0.0


@pytest.mark.parametrize("block", [1, 3])
def test_selected_roulette_streams_like_retained(monkeypatch, block):
    monkeypatch.setattr(rc, "SELECTION_HISTORIES", 2)
    case, _ = _transported()
    case = {k: v for k, v in case.items() if k != "line_grid_policy"}
    policy = LineRoulette(floor=0.5, pilot_histories=2).to_dict()
    case = {
        **case,
        "reflection_selection": {**SELECTION, "automatic": True},
        "line_roulette": policy,
    }
    transport = runner._transport_case(case, transport_core="per-electron")
    retained = runner._spectrum_case(case, transport)
    streamed = run_case_streamed(case, block, transport_core="per-electron")
    assert_same_selection(streamed["reflection_selection"], retained["reflection_selection"])
    for key in ("primaries_scored", "primaries_at_floor", "rows_scored"):
        assert streamed["line_roulette"][key] == retained["line_roulette"][key]
    np.testing.assert_allclose(streamed["spec"], retained["spec"], rtol=SELECTED_RTOL, atol=0)


@pytest.mark.parametrize("streamed", [False, True])
def test_selected_roulette_refuses_a_pilot_beyond_the_row_cap(monkeypatch, streamed):
    monkeypatch.setattr(rc, "SELECTION_ROWS", 1)
    case, _ = _transported()
    case = {
        **case,
        "reflection_selection": {**SELECTION, "automatic": True},
        "line_roulette": LineRoulette(floor=0.5, pilot_histories=2).to_dict(),
    }
    if streamed:
        with pytest.raises(ValueError, match="pilot must fit inside the reflection selection"):
            run_case_streamed(case, 3, transport_core="per-electron")
    else:
        transport = runner._transport_case(case, transport_core="per-electron")
        with pytest.raises(ValueError, match="pilot must fit inside the reflection selection"):
            runner._spectrum_case(case, transport)


def test_selected_roulette_requires_fixed_counts():
    policy = LineRoulette(floor=0.5).to_dict()
    with pytest.raises(ValueError, match="requires fixed counts"):
        LineScreen(
            {"line_roulette": policy, "reflection_selection": SELECTION, "adaptive_precision": {}},
            8,
        )


@pytest.mark.slow
def test_selected_roulette_replay(tmp_path, monkeypatch):
    from pyrite.campaign.profiles import case_content_key
    from pyrite.montecarlo.trajectories import TrajectoryCapture, read_trajectory_artifact
    from pyrite.runs.run import run_sweep
    from tests.montecarlo.spectrum.test_line_roulette import _assert_same_selection

    monkeypatch.setattr(rc, "SELECTION_HISTORIES", 2)
    case, _ = _transported()
    case = {
        **case,
        "reflection_selection": {**SELECTION, "automatic": True},
        "line_roulette": LineRoulette(floor=0.25, pilot_histories=2).to_dict(),
    }
    capture = TrajectoryCapture(root=str(tmp_path / "traj"))

    def sweep(stem, **kwargs):
        results = {}
        run_sweep(
            [case],
            results,
            checkpoint_path=str(tmp_path / stem),
            progress=False,
            max_workers=0,
            content_key_fn=case_content_key,
            **kwargs,
        )
        return results[case["name"]][case["E0_keV"]]

    live = sweep("selected", trajectory_capture=capture)
    path = capture.path_for(case)
    assert live["line_roulette"]["primaries_at_floor"] > 0
    assert case_content_key(case) != case_content_key(
        {k: v for k, v in case.items() if k != "line_roulette"}
    )
    monkeypatch.setattr(runner, "_transport_case", lambda *a, **kw: pytest.fail("retransported"))
    for replay in (
        sweep("selected", cache_read=False),
        sweep("other"),
        runner.spectrum_from_artifact(read_trajectory_artifact(path)),
        runner.stream_spectrum_from_artifact(path, max_segments=1),
    ):
        assert_same_selection(replay["reflection_selection"], live["reflection_selection"])
        _assert_same_selection(replay["line_roulette"], live["line_roulette"])
        assert replay.get("brem_lattice_share") == live.get("brem_lattice_share")
        for key in ("spec", "spec_characteristic", "brem_wide", "brem"):
            np.testing.assert_allclose(replay[key], live[key], rtol=SELECTED_RTOL, atol=0)


def test_selected_roulette_refuses_partial_population_routes(tmp_path):
    from pyrite.montecarlo.runner.shard_scoring import refuse_shard_scoring
    from pyrite.montecarlo.runner.stream_checkpoint import checkpoint_run

    case = {
        "reflection_selection": {**SELECTION, "automatic": True},
        "line_roulette": LineRoulette(floor=0.25).to_dict(),
    }
    with pytest.raises(ValueError, match="line roulette keeps"):
        refuse_shard_scoring(case)
    with (
        pytest.raises(ValueError, match="block restart requires"),
        checkpoint_run(case, 1, "per-electron", tmp_path),
    ):
        pytest.fail("restart admitted a partial roulette population")
