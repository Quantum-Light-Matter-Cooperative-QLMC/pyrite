"""Fixed-count roulette benchmark progress and reducer isolation."""

import json
import os
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("warmup,offset,expected", [(16, 2, "analog"), (0, 3, "roulette")])
def test_interrupted_pair_logs_active_arm(tmp_path, monkeypatch, capsys, warmup, offset, expected):
    script = Path(__file__).parents[2] / "checks" / "line_roulette_selection_1295.py"
    with patch.dict(os.environ, PROFILE="thick_hiE_1295_45deg"):
        production = runpy.run_path(str(script))["production"]
        scope = production.__globals__
        monkeypatch.setenv("PROBE_WARMUP_HISTORIES", str(warmup))
        monkeypatch.setenv("PROBE_PILOT_HISTORIES", "16")

        def case(material, energy, tilt, n, seed):
            return {"Ne": n, "seed": 100 + seed}

        def interrupt(*args, **kwargs):
            raise TimeoutError

        monkeypatch.setitem(scope, "_production_pair_case", case)
        monkeypatch.setitem(scope, "_run_production_arm", interrupt)
        with pytest.raises(TimeoutError):
            production("mos2", 1000, 15, 256, offset, tmp_path / "pair")

    event = json.loads(capsys.readouterr().out)
    assert event["event"] == "started"
    assert event["phase"] == ("warmup" if warmup else "timed")
    assert event["arm"] == expected
    assert event["histories"] == (warmup or 256)
    assert event["seed"] == 103
    assert not (tmp_path / "pair.json").exists()


@pytest.mark.parametrize("route", ["auto", "pairs"])
@pytest.mark.parametrize("roulette", [False, True])
def test_leftover_probe_only_overrides_selected_sparse_subsets(monkeypatch, route, roulette):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import reflection_cutoff, scheduling
    from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as quad

    script = Path(__file__).parents[2] / "checks" / "line_roulette_selection_1295.py"
    with patch.dict(os.environ):
        run = runpy.run_path(str(script))["_run_production_arm"]
    monkeypatch.setenv("PROBE_LEFTOVER_REDUCTION", route)
    methods = []

    def kernel(*args, **kw):
        methods.append(kw.get("method", "auto"))

    def score():
        lines = SimpleNamespace(size=10_000_000)
        quad.run_bin_mean_reduction_kernel(lines, bins=range(314))
        quad.run_bin_mean_reduction_kernel(lines, bins=range(3))
        quad.run_bin_mean_reduction_kernel(lines, method="fourier")
        quad.run_bin_mean_reduction_kernel(lines, bins=range(314), method="tree")
        quad.run_bin_mean_reduction_kernel(lines)

    def cases(*args, **kwargs):
        reflection_cutoff.select_case_reflections()
        if roulette:
            reflection_cutoff.roulette_selected_spectrum({}, SimpleNamespace(line_screen=None), {})
        else:
            reflection_cutoff._selected_spectrum()
        return [{}]

    monkeypatch.setattr(quad, "run_bin_mean_reduction_kernel", kernel)
    monkeypatch.setattr(reflection_cutoff, "select_case_reflections", score)
    monkeypatch.setattr(reflection_cutoff, "_selected_spectrum", score)
    monkeypatch.setattr(reflection_cutoff, "roulette_selected_spectrum", lambda *_: score())
    monkeypatch.setattr(scheduling, "run_cases", cases)
    _, timing = run({})
    unchanged = ["auto", "auto", "fourier", "tree", "auto"]
    assert methods == unchanged + [route, *unchanged[1:]]
    assert timing["leftover_reduction"] == route
    assert timing["leftover_overrides"] == int(route == "pairs")
    assert quad.run_bin_mean_reduction_kernel is kernel


@pytest.mark.parametrize("fault", [None, "spec", "kept", "brem", "overrides", "all_kept"])
def test_reducers_require_matched_weighted_runs(tmp_path, monkeypatch, fault):
    import numpy as np

    script = Path(__file__).parents[2] / "checks" / "line_roulette_selection_1295.py"
    with patch.dict(
        os.environ, PROFILE="thick_hiE_1295_45deg", PROBE_PILOT_HISTORIES="2", ARM="0.25:0.25"
    ):
        reducers = runpy.run_path(str(script))["reducers"]
        scope = reducers.__globals__
        calls = []

        def arm(case, phase, route, *, frozen):
            assert case["seed"] == 15 and case["line_roulette"]["pilot_histories"] == 2
            calls.append((phase, route))
            frozen.update(
                primary_mass=np.ones(4),
                probability=np.array([1.0, 1.0, 0.25, 0.25]),
                kept=np.array([True, True, False, True]),
            )
            result = dict(
                reflection_selection=dict(radiators=[dict(selected_set_sha256="abc")]),
                brem_lattice_share=0.5,
                line_roulette={"primaries_scored": 3},
                E_grid=np.arange(1.0, 4.0),
                spec=np.array([1.0, 1e-4, 0.0]),
                spec_characteristic=np.zeros(3),
                E_grid_brem=np.arange(1.0, 4.0),
                brem=np.ones(3),
                brem_wide=np.ones(3),
            )
            overrides = int(route == "pairs")
            if len(calls) == 5:
                if fault == "kept":
                    frozen["kept"][2:] = [True, False]
                elif fault == "all_kept":
                    frozen["kept"][2] = True
                elif fault == "overrides":
                    overrides = 0
                elif fault:
                    result[fault][0] += 0.01
            return result, dict(
                leftover_overrides=overrides, wall_s=2.0, roulette_scoring_with_screen_s=1.0
            )

        monkeypatch.setitem(scope, "_production_pair_case", lambda *_: dict(Ne=4, seed=15))
        monkeypatch.setitem(scope, "_logged_arm", arm)
        stem = tmp_path / "test"
        if fault:
            with pytest.raises(ValueError, match=r"mismatch|override count|floor histories"):
                reducers("mos2", 1000, 15, 4, 14, stem)
            assert "speedup" not in json.loads(stem.with_suffix(".json").read_text())
            return
        reducers("mos2", 1000, 15, 4, 14, stem)
        assert calls == [("warmup", "pairs"), ("warmup", "auto")] + [
            ("timed", route) for route in ("auto", "pairs", "pairs", "auto")
        ]
        report = json.loads(stem.with_suffix(".json").read_text())
        assert report["speedup"]["wall_s"] == [1.0, 1.0]
        assert report["runs"][-1]["parity"]["weak_bins"] == 1
