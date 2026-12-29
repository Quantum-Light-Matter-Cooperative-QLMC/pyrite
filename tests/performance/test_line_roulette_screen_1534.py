"""An interrupted #1534 screen must resume the same physical population."""

import os
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo.runner import reflection_cutoff, streamed_selection
from pyrite.montecarlo.runner.line_roulette import LineScreen
from tests.montecarlo.runner.test_reflection_selection_spectrum import SELECTION, _transported


@pytest.fixture
def probe():
    script = Path(__file__).parents[2] / "checks/line_roulette_screen_1534.py"
    with patch.dict(os.environ):
        return runpy.run_path(str(script))


@pytest.mark.slow
def test_resume_selected_screen(tmp_path, monkeypatch, probe):
    capture = probe["capture"]
    monkeypatch.setattr(reflection_cutoff, "SELECTION_HISTORIES", 2)
    case, _ = _transported()
    case = {
        **case,
        "reflection_selection": {**SELECTION, "automatic": True},
        "line_roulette": LineRoulette(floor=0.25, pilot_histories=2).to_dict(),
    }

    def run(path, source=case):
        return capture(source, 2, "per-electron", path, "test-revision")

    baseline = run(tmp_path / "fresh")
    out = tmp_path / "interrupted"
    measure = LineScreen._screen_parts
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError
        return measure(*args, **kwargs)

    with patch.object(LineScreen, "_screen_parts", interrupt), pytest.raises(TimeoutError):
        run(out)
    assert not (out / "population.npz").exists()
    with pytest.raises(ValueError, match="identity"):
        run(out, dict(case, seed=case["seed"] + 1))

    with (
        patch.object(streamed_selection, "_select_on_blocks", side_effect=AssertionError),
        patch.object(LineScreen, "_screen_parts", interrupt),
    ):
        resumed = run(out)
    assert calls == 4  # 1 completed, 1 interrupted, only 2 missing blocks recomputed
    for key in ("selection", "screen", "grid_audit", "analog_tail", "roulette_tail"):
        assert resumed[key] == baseline[key]
    with (
        np.load(out / "population.npz") as actual,
        np.load(tmp_path / "fresh" / "population.npz") as expected,
    ):
        for key in ("grid", "mass", "rows", "p", "kept"):
            np.testing.assert_array_equal(actual[key], expected[key])
        assert actual["mass"].sum() > 0
        assert (actual["p"] < 1).any()


def test_replay_refuses_mixed_or_corrupt_records(tmp_path, monkeypatch, probe):
    case = {"seed": 5, "Ne": 2, "line_roulette": LineRoulette(floor=0.25).to_dict()}
    blocks = [{"elec_id": np.arange(2), "L_ang": np.ones(2)}]
    inputs = {"E_grid": np.array([50.0, 100.0, 200.0])}
    selected = {"hkl_list": [(1, 1, 1)]}, {"selection_histories": {"lines": 2}}
    monkeypatch.setattr(streamed_selection, "_select_on_blocks", lambda *_: selected)

    def open_cache():
        return probe["_Capture"](tmp_path, "id", case, 2, "per-electron", "rev", None)

    cache = open_cache()
    cache.selection(case, inputs, blocks, 10)
    # Same endpoints and count do not identify the interior of the grid.
    with pytest.raises(ValueError, match="grid changed"):
        open_cache().selection(case, {"E_grid": np.array([50.0, 110.0, 200.0])}, blocks, 10)
    with pytest.raises(ValueError, match="input"):
        open_cache().selection(case, inputs, [dict(blocks[0], L_ang=np.ones(2) * 2)], 10)
    # A genuine second pass cannot consume first-pass masses.
    cache.cached("mass-0-0-2", "first", lambda: {"electron_mass": np.ones(2)})
    cache.selection(case, {"E_grid": np.array([50.0, 100.0, 250.0])}, blocks, 10)
    assert "mass-0-0-2" not in cache.axis["records"]
    (tmp_path / "mass-0-0-2").write_bytes(b"truncated")
    resumed = open_cache()
    resumed.selection(case, inputs, blocks, 10)
    with pytest.raises(ValueError, match="checksum"):
        resumed.cached("mass-0-0-2", "first", lambda: pytest.fail("unexpected recomputation"))


def test_ceiling_screen_bounds_dbr_without_splitting_primaries(probe, monkeypatch, tmp_path):
    from pyrite.montecarlo.spectrum import diffracted_brem

    ids = np.repeat(np.arange(8), [2, 1, 1, 2, 2, 1, 1, 2])
    rows = dict(elec_id=ids, L_ang=np.arange(1.0, 13.0))
    seen = []

    def weights(part, *, Ne):
        if len(part["L_ang"]) > 4:
            raise MemoryError("DBR temporary exceeds the test budget")
        seen.append(part["elec_id"])
        return [np.array([part["L_ang"].sum(), len(part["L_ang"])]) / Ne]

    monkeypatch.setattr(diffracted_brem, "dbr_depth_weights", weights)
    policy = dict(
        bandwidth=dict(policy="kinematic-ceiling"),
        resolution=dict(
            policy="sinc-oversampled", max_spacing_eV=3.0, max_points=10, shape_rtol=0.01
        ),
        quadrature="bin-mean",
    )
    case = dict(
        seed=5, Ne=8, line_roulette=LineRoulette(floor=0.25).to_dict(), line_grid_policy=policy
    )

    def run(case, block, *, transport_core, spill=None):
        (result,) = diffracted_brem.dbr_depth_weights(rows, Ne=case["Ne"])
        np.testing.assert_array_equal(result, [78 / 8, 12 / 8])
        assert spill.threshold_bytes == 0
        # Stop before the runner can collect line populations for local refinement.
        from pyrite.montecarlo.runner import cxr_grid

        cxr_grid.uniform_over_budget(policy, 50.0, 966200.0, 1.0)

    monkeypatch.setitem(probe["capture"].__globals__, "case_table_markers", lambda case: ())
    monkeypatch.setitem(probe["capture"].__globals__, "run_case_streamed", run)
    with pytest.raises(ValueError, match="uniform ceiling requires"):
        probe["capture"](case, 8, "cuda", tmp_path, "test-revision")
    np.testing.assert_array_equal(np.concatenate(seen), ids)
    assert all(a[-1] != b[0] for a, b in zip(seen[:-1], seen[1:], strict=True))
    assert diffracted_brem.dbr_depth_weights is weights
