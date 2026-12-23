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


@pytest.mark.parametrize(
    "fault", [None, "brem", "brem_wide", "E_grid_brem", "spec_characteristic", "spec"]
)
def test_production_pair_resolves_weak_errors_and_guards_fom(fault):
    import numpy as np

    script = Path(__file__).parents[2] / "checks" / "line_roulette_selection_1295.py"
    with patch.dict(os.environ):
        summarize = runpy.run_path(str(script))["_production_pair_summary"]
    analog = dict(
        reflection_selection=dict(radiators=[dict(selected_set_sha256="abc")]),
        brem_lattice_share=0.5,
        E_grid=np.arange(1.0, 5.0),
        spec=np.array([1.0, 1e-2, 1e-4, 0.0]),
        spec_characteristic=np.zeros(4),
        E_grid_brem=np.arange(1.0, 5.0),
        brem=np.ones(4),
        brem_wide=np.ones(4),
    )
    roulette = dict(
        analog,
        spec=np.array([1.0, 1e-2, 0.0, 0.0]),
        line_roulette=dict(mass_rse_analog=0.1, mass_rse_combined=0.2),
    )
    if fault:
        roulette[fault] = roulette[fault].copy()
        roulette[fault][0] = np.nan if fault == "spec" else 2.0
    arms = dict(
        analog=dict(wall_s=10, analog_scoring_s=8),
        roulette=dict(wall_s=4, roulette_scoring_with_screen_s=2),
    )
    result = summarize(dict(analog=analog, roulette=roulette), arms)
    if fault:
        assert result["whole_profile_mass_production_fom"] is None
        assert result["whole_profile_mass_whole_case_fom"] is None
    else:
        assert result["whole_profile_mass_production_fom"] == 1
        assert result["whole_profile_mass_whole_case_fom"] == 0.625
        assert result["spectrum_errors"]["weak_bins"] == 1
        assert result["spectrum_errors"]["weak_relative_max"] == 1
        assert result["spectrum_errors"]["peak_scaled_max"] == 1e-4


def test_replicates_compare_matched_seeds_on_common_energy_bins(tmp_path):
    import numpy as np

    script = Path(__file__).parents[2] / "checks" / "line_roulette_selection_1295.py"
    with patch.dict(os.environ):
        compare = runpy.run_path(str(script))["replicates"]
    edges = tmp_path / "edges.npy"
    np.save(edges, [0, 1, 3])
    stems = [tmp_path / "first", tmp_path / "second"]
    for i, stem in enumerate(stems):
        # Same physical bins, second seed has twice the resolution. The
        # satellite vanishes in both roulette runs despite its analog signal.
        arrays = {}
        arms = {}
        for name, peak, satellite, wall in (
            ("analog", 1 + 2 * i, 2**-12, 8),
            ("roulette", 1 + 4 * i, 0, 2),
        ):
            arrays[name + "_E_grid"] = (np.arange(4 * (i + 1)) + 0.5) / (i + 1)
            arrays[name + "_spec"] = np.repeat([peak, satellite, satellite, 0.125], i + 1)
            for key in ("brem", "brem_wide", "E_grid_brem", "spec_characteristic"):
                arrays[name + "_" + key] = np.ones(3)
            arms[name] = dict(wall_s=wall, leftover_reduction="pairs", leftover_overrides=1)
        arms["roulette"]["whole_profile_mass_diagnostics"] = {
            name: dict(vov_gate_passes=not i) for name in arms
        }
        record = dict(
            seed=i + 3,
            code_sha="abc",
            profile="test",
            backend="cuda",
            material="mos2",
            E0_keV=1000,
            tilt_deg=15,
            histories=256,
            warmup_histories_per_arm=16,
            policy={"floor": 0.25},
            arms=arms,
            comparison=dict(
                selected_sets_match=True,
                selection_prefix_matches=True,
                continuum_share_matches=True,
                whole_profile_mass_whole_case_fom=1.2,
            ),
        )
        stem.with_suffix(".json").write_text(json.dumps(record))
        np.savez(stem.with_suffix(".npz"), **arrays)

    out = tmp_path / "report"
    compare(edges, out, *stems)
    report = json.loads(out.with_suffix(".json").read_text())
    assert report["analog"]["equal_wall_rse_q95"] == pytest.approx(0.5)
    assert report["roulette"]["equal_wall_rse_q95"] == pytest.approx(0.5)
    assert report["weak_relative_max"] == pytest.approx(1)
    native = report["native_spectrum"]
    assert native["peak_density"]["paired_mean_delta"] == 1
    assert native["peak_density"]["paired_se"] == 1
    assert native["peak_density"]["equal_wall_fom"] == 1
    assert native["yield_in_axis"]["paired_mean_delta"] == pytest.approx(1 - 2**-11)
    assert native["peak_eV"]["paired_mean_delta"] == 0
    assert native["fwhm_eV"] is None  # Peak at left edge, no lower crossing.
    assert not report["all_vov_pass"]
    assert report["excluded_mass_by_seed"][1]["analog"] == {"below": 0, "above": 0.125}
    with np.load(out.with_suffix(".npz")) as data:
        assert data["equal_wall_fom"][0] == pytest.approx(1)
        assert np.isnan(data["equal_wall_fom"][1])
        np.testing.assert_allclose(data["paired_mean_delta"], [1, -(2**-12)])
        np.testing.assert_allclose(data["paired_se"], [1, 0])
    with pytest.raises(ValueError, match="distinct"):
        compare(edges, out, stems[0], stems[0])
    with pytest.raises(ValueError, match="overwrite"):
        compare(edges, stems[0], *stems)
    arrays["roulette_brem"][0] = 2
    np.savez(stem.with_suffix(".npz"), **arrays)
    with pytest.raises(ValueError, match="mismatch in brem"):
        compare(edges, out, *stems)
    arrays["roulette_brem"][0] = 1
    np.savez(stem.with_suffix(".npz"), **arrays)
    np.save(edges, [0, 5])
    with pytest.raises(ValueError, match="support"):
        compare(edges, out, *stems)
    record["histories"] = 128
    stem.with_suffix(".json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="workload"):
        compare(edges, out, *stems)
