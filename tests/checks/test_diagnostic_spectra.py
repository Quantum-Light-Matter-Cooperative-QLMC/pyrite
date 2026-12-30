"""Regression checks for validation inputs and reductions in #344."""

import numpy as np
import pytest

from checks import cross_reflection_coherence as cross
from checks import elsepa_line_sensitivity as elastic
from checks import energy_step_convergence_matrix as matrix
from checks import multilayer_check as multilayer
from checks import radiation_error_estimator_calibration as calibration
from checks import segment_escape_split_ladder as escape
from checks import soft_deflection_line_sensitivity as sensitivity
from tests.helpers import host_backend_only, to_host


def _tracks():
    ids = np.arange(2)
    start = np.full(2, 25.0)
    return {
        "Ne": 2,
        "r_mid": np.array([[0.0, 0.0, 50.0], [0.0, 0.0, 60.0]]),
        "v_hat": np.array([[0.0, 0.0, 1.0]] * 2),
        "L_ang": np.full(2, 100.0),
        "E_keV": start,
        "E_start_keV": start,
        "t_ang": np.zeros(2),
        "t0_ang": np.zeros(2),
        "elec_id": ids,
        "electron_id": ids,
        "layer": np.zeros(2, dtype=int),
    }


def test_sensitivity_arms_cannot_resolve_different_bands(monkeypatch):
    axes = iter((np.arange(10.0), np.arange(15.0)))
    original = {"line_grid_policy": {"bandwidth": {}}, "seed": 7}

    def transport(case):
        assert case is original and "line_grid_policy" in case
        return {"E_grid": next(axes), "diagnostic_grid": {"seed": case["seed"]}}

    monkeypatch.setattr(sensitivity.runner, "_transport_case", transport)
    grid = None
    for _ in range(2):
        fixed, tp = sensitivity.fixed_grid_transport(original, grid)
        grid = tp["E_grid"]
        np.testing.assert_array_equal(grid, np.arange(10.0))
        assert fixed["E_grid_line"] is fixed["E_grid"] is grid
        assert "diagnostic_grid" not in tp and "line_grid_policy" not in fixed


@pytest.mark.parametrize("model", ["mott", "elsepa", "soft"])
def test_sensitivity_baselines_isolate_the_varied_effect(monkeypatch, model):
    class Checked(Exception):
        pass

    def inspect(case, grid):
        assert case["Ne"] == case["Ne_brem"] == 2
        assert not case.get("atomic_electron_deflection")
        assert not case.get("reflection_selection")
        assert not case.get("straggling") and not case.get("radiative_model")
        if model == "soft":
            assert case["inelastic_model"] == "shell-soft-hard"
            assert case["energy_model"] == "midpoint" and case["elastic_model"] == "mott"
        else:
            assert case.get("energy_model", "frozen") == "frozen"
            assert case["elastic_model"] == model
        raise Checked

    cfg = dict(Ne=2, seeds=(1,))
    if model == "soft":
        monkeypatch.setattr(sensitivity, "fixed_grid_transport", inspect)
        with pytest.raises(Checked):
            sensitivity.run(cfg, False)
    else:
        monkeypatch.setattr(elastic, "fixed_grid_transport", inspect)
        with pytest.raises(Checked):
            elastic._run_model("silicon", 30.0, 1000.0, model, cfg, False, [None])


def test_split_ladder_clips_before_splitting_and_keeps_incident_state(monkeypatch):
    case = escape._cases("elsepa", {"Ne": 2})
    assert case["Ne"] == case["Ne_brem"] == 2
    assert case.get("energy_model", "frozen") == "frozen"
    assert not any(case.get(k) for k in ("straggling", "radiative_model", "reflection_selection"))
    tracks = _tracks()
    tracks["initial_E_keV"] = tracks["E_keV"].copy()
    tracks["t_start_ang"] = tracks["t_ang"]
    tracks["r_mid_f64"] = tracks["r_mid"].copy()
    tracks["t_ang_f64"] = tracks["t_ang"].copy()

    def clip(rows, *args, population_limit):
        assert rows is tracks and population_limit == 2
        return {**rows, "L_ang": np.full(2, 80.0)}

    modules = (escape.characteristic, escape.brem, escape.lines_setup)
    for module in modules:
        monkeypatch.setattr(module, "_clip_segments_to_cutoff", clip)
    with escape.split_after_clip(2):
        for module in modules:
            split = module._clip_segments_to_cutoff(tracks, 5.0, None, population_limit=2)
            rows = {k: to_host(v) for k, v in split.items() if k != "Ne"}
            np.testing.assert_array_equal(rows["electron_id"], [0, 0, 1, 1])
            np.testing.assert_array_equal(rows["elec_id"], rows["electron_id"])
            np.testing.assert_array_equal(rows["L_ang"], [40.0] * 4)
            np.testing.assert_array_equal(rows["r_mid"][:, 2], [30.0, 70.0, 40.0, 80.0])
            np.testing.assert_array_equal(rows["initial_E_keV"], [25.0, 25.0])
            np.testing.assert_array_equal(rows["t_ang"], rows["t_start_ang"])
            np.testing.assert_array_equal(rows["r_mid"], rows["r_mid_f64"])
            np.testing.assert_array_equal(rows["t_ang"], rows["t_ang_f64"])
            assert np.all(rows["t_ang"][1::2] > rows["t_ang"][::2])
    assert all(module._clip_segments_to_cutoff is clip for module in modules)


def test_multilayer_backscatter_compares_fixed_channels():
    film, stack = (multilayer._backscatter_case(sub) for sub in (None, "sio2"))
    assert stack["abs_layers"] and not film.get("abs_layers")
    for key in ("hkl_list", "E_grid_line", "E_grid_brem", "Ne", "Ne_brem"):
        np.testing.assert_array_equal(film[key], stack[key])
    for case in (film, stack):
        assert case.get("inelastic_model", "continuous") == "continuous"
        assert "line_grid_policy" not in case and "reflection_selection" not in case


@host_backend_only("The independent attenuation control calls the NumPy EPDL evaluator.")
@pytest.mark.parametrize("tilt", [-30.0, 30.0])
def test_matched_attenuation_isolates_the_slab_geometry(tilt):
    _, n_hat = multilayer.tilted_geometry(multilayer.THETA, np.deg2rad(tilt))
    segs = dict(_tracks(), thickness_ang=multilayer.T_FILM)
    one = [(0.0, multilayer.T_FILM, multilayer.COMP)]
    film = multilayer._line(segs, n_hat, one)
    assert np.max(film) > 0.0
    np.testing.assert_allclose(multilayer._exact_slab(segs, n_hat), film, rtol=1e-9, atol=0.0)


def test_slab_reference_detects_bypassed_attenuation_and_restores_tables(monkeypatch):
    modules = multilayer._batched, multilayer._per_hkl
    before = [mod.escape_mu_tables for mod in modules]
    monkeypatch.setattr(multilayer, "_line", lambda *_: np.ones(3))
    with pytest.raises(RuntimeError, match="did not evaluate"):
        multilayer._exact_slab(_tracks(), None)
    assert [mod.escape_mu_tables for mod in modules] == before


@pytest.mark.parametrize("material", ["hopg", "hbn"])
@pytest.mark.parametrize(
    "fault", [None, "dark", "one harmonic", "nonfinite", "missing contribution"]
)
def test_basal_harmonics_have_an_additive_nonempty_reference(monkeypatch, material, fault):
    tracks = _tracks()
    monkeypatch.setattr(cross, "simulate_trajectories", lambda *args, **kwargs: tracks)
    expected = [(0, 0, i) for i in (2, -2, 4, -4)]
    signals = {hkl: np.zeros(4) for hkl in expected}
    if fault != "dark":
        signals[expected[0]][1:3] = (9, 1)
        if fault != "one harmonic":
            signals[expected[2]][2] = 4
    calls = []

    def score(segments, grid, *, hkl_list, coherent, **kwargs):
        assert segments is tracks and coherent
        calls.append(list(hkl_list))
        result = sum((signals[hkl] for hkl in hkl_list), np.zeros_like(grid, dtype=float))
        if fault == "missing contribution" and len(hkl_list) > 1:
            result[1] = 0
        if fault == "nonfinite" and list(hkl_list) == [expected[1]]:
            result[1] = np.nan
        return result

    monkeypatch.setattr(cross, "mc_cxr_spectrum", score)
    args = ("pilot", material, 30.0, 5000.0, (300.0, 308.0, 2.0), 2, 0, 100)
    if fault:
        with pytest.raises(ValueError, match="pilot:"):
            cross._measure(*args)
        return
    summary, lines, pairs = cross._measure(*args)
    assert calls == [expected, *([hkl] for hkl in expected)]
    assert len(lines) == 2 and len(pairs) == 1
    assert summary["additivity"] == 0.0
    assert summary["worst_significant"] == pytest.approx(4 / 5)
    assert summary["integrated"] == pytest.approx(4 / 14)


def test_subdivision_replaces_parent_fields_and_preserves_distinct_owners(monkeypatch):
    segments = _tracks()
    segments.update(
        E_repr_keV=np.full(2, 24.75),
        E_end_keV=np.full(2, 24.5),
        flight_id=np.zeros(2),
        substep_id=np.zeros(2),
        event_kind=np.zeros(2),
    )
    monkeypatch.setattr(matrix, "_stopping_keV_per_ang", lambda energy, _: -0.005)
    rows, parents, capped = matrix._subdivide(segments, matrix.CARBON, 0.01, rule="midpoint")
    assert not capped
    np.testing.assert_array_equal(parents, [0, 0, 1, 1])
    np.testing.assert_array_equal(rows["L_ang"], [50.0] * 4)
    np.testing.assert_array_equal(rows["E_keV"], [25.0, 24.75] * 2)
    np.testing.assert_array_equal(rows["E_keV"], rows["E_start_keV"])
    np.testing.assert_array_equal(rows["elec_id"], parents)
    np.testing.assert_array_equal(rows["electron_id"], parents)
    # Deliberately score each row as a separate emitter in the incoherent control.
    assert not {"E_repr_keV", "E_end_keV", "flight_id", "substep_id", "event_kind"} & rows.keys()


def test_physical_flight_sum_includes_every_incident_electron(monkeypatch):
    def score(rows, grid, *, coherent, **kwargs):
        assert coherent
        np.testing.assert_array_equal(rows["electron_id"], rows["elec_id"])
        visible = rows["elec_id"] < rows["Ne"]
        return np.full_like(grid, rows["L_ang"][visible].sum() / rows["Ne"])

    monkeypatch.setattr(matrix, "mc_cxr_spectrum", score)
    rows = _tracks()
    rows["L_ang"] = np.array([20.0, 80.0])
    grid = np.array([1000.0, 1100.0])
    result = matrix._flight_incoherent_cxr(rows, np.array([0, 1]), matrix.CARBON, grid, 2)
    np.testing.assert_array_equal(result, [50.0, 50.0])


@pytest.mark.parametrize("bad", [0.0, np.nan])
def test_physical_flight_comparison_needs_a_live_reference(monkeypatch, bad):
    grid = np.array([1000.0, 1100.0])
    monkeypatch.setattr(matrix, "mc_cxr_spectrum", lambda *a, **kw: np.full_like(grid, bad))
    with pytest.raises(ValueError, match="finite positive yield"):
        matrix._flight_incoherent_cxr(_tracks(), np.array([0, 1]), matrix.CARBON, grid, 2)
    with pytest.raises(ValueError, match="nonempty population"):
        matrix._flight_incoherent_cxr(_tracks(), np.array([], dtype=int), matrix.CARBON, grid, 2)


@pytest.mark.parametrize(
    ("default", "grazing", "error"),
    [
        ((1, 1, 1), (0, 0, 0), None),
        ((0, 0, 0), (0, 0, 0), "empty"),
        ((1, 1, 1), (0, 1, 0), "empty"),
        ((1, 1, 1), (0, np.nan, 0), "nonfinite"),
    ],
)
def test_only_dark_grazing_control_can_be_unavailable(monkeypatch, capsys, default, grazing, error):
    values = iter((*default, *grazing))
    monkeypatch.setattr(matrix, "_transport", lambda *a: _tracks())
    monkeypatch.setattr(matrix, "_subdivide", lambda rows, *a, **kw: (rows, None, 0))
    monkeypatch.setattr(
        matrix, "mc_cxr_spectrum", lambda rows, grid, **kw: np.full_like(grid, next(values))
    )
    if error:
        with pytest.raises(ValueError, match=error):
            matrix.part_d(2)
    else:
        matrix.part_d(2)
        assert capsys.readouterr().out.count("unavailable") == 1


@pytest.mark.parametrize("bad", [0.0, np.nan, 1.0])
def test_lossy_calibration_refuses_empty_or_unchanged_spectra(bad):
    with pytest.raises(ValueError, match=r"finite spectra|did not change"):
        calibration._changes(np.ones(2), np.full(2, bad))


def test_calibration_changes_the_scored_energy_on_frozen_tracks(monkeypatch, capsys):
    def transport(**kwargs):
        assert kwargs["energy_model"] == "frozen" and kwargs["radiative_model"] == "uncoupled"
        return _tracks()

    def score(rows, grid, **kwargs):
        np.testing.assert_array_equal(rows["E_start_keV"], [25.0, 25.0])
        np.testing.assert_array_equal(rows["E_keV"], rows["E_start_keV"])
        energy = rows.get("E_repr_keV", rows["E_keV"])
        return np.full_like(grid, energy.mean())

    monkeypatch.setattr(calibration, "CASES", [("C", calibration.CARBON, 25.0, 2000.0)])
    monkeypatch.setattr(calibration, "simulate_trajectories", transport)
    monkeypatch.setattr(calibration, "_flight_E_end_keV", lambda *_: np.array([24.0, 24.0]))
    monkeypatch.setattr(calibration, "mc_brem_spectrum", score)
    monkeypatch.setattr(calibration, "mc_cxr_spectrum", score)
    monkeypatch.setattr(
        calibration,
        "cxr_endpoint_resonance_drift",
        lambda *a, **kw: {"resonance_drift_linewidths": {"p50": 1, "p99": 2}},
    )
    monkeypatch.setattr(
        calibration,
        "brem_endpoint_quadrature_error",
        lambda *a, **kw: {"integrated_relative_error": {"p50": 1, "p99": 2}},
    )
    calibration.main()
    assert capsys.readouterr().out.count("2.00e-02") == 4
