"""Reference grouping, spectral conditional error and held-out predictor contract."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pyrite._backend import BACKEND, REAL
from tests.helpers import scaled_rtol
from tests.helpers.segments import fake_segments, runner_transport_payload


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[2] / "checks" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


analysis = _load("roulette879_analysis")
gate = _load("line_roulette_spectral_gate_879")


def test_exact_bin_variance_catches_tail_that_total_yield_misses():
    f = np.array([[100.0, 0.0], [0.0, 1.0]])
    report, variance = analysis.conditional_errors(
        f,
        np.array([1.0, 0.1]),
        np.ones(2),
        np.eye(2),
        repeats=200,
        seed=879,
    )
    # Second primary's rare retention is 10*1 with prob .1, else zero:
    # variance = .1*9**2 + .9*(-1)**2 = 9. First bin is deterministic.
    np.testing.assert_array_equal(variance, [0.0, 9.0])
    assert report["resampled_peak_height_relative_error_q50_q95"] == [0.0, 0.0]
    assert report["conditional_bin_rse_max"] == 3.0
    assert np.sqrt(variance.sum()) / f.sum() < 0.03
    assert report["bands"][1]["conditional_rse"] == 3.0
    assert report["resampled_max_share_q50_q95"][1] == 1.0


def test_analog_limit_is_exact_in_every_bin_and_band():
    f = np.arange(1.0, 13.0).reshape(3, 4)
    report, variance = analysis.conditional_errors(
        f,
        np.ones(3),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.ones((1, 4)),
        repeats=17,
    )
    np.testing.assert_array_equal(variance, np.zeros(4))
    assert report["resampled_l1_relative_q50_q95_max"] == [0.0, 0.0, 0.0]
    assert report["conditional_bin_rse_max"] == 0.0
    assert report["resampled_bin_error_peak_normalized_q95"] == 0.0


@pytest.mark.parametrize("p", [[0.0, 1.0], [-0.1, 1.0], [1.1, 1.0]])
def test_zero_support_and_invalid_probability_are_rejected(p):
    with pytest.raises(ValueError, match="strictly positive"):
        analysis.conditional_errors(np.eye(2), p, np.ones(2), np.eye(2))


def test_band_overlap_keeps_partial_cells_instead_of_node_masking():
    weights = analysis.band_weights([0.0, 2.0, 5.0], [(1.0, 4.0), (4.0, 5.0)])
    np.testing.assert_array_equal(weights, [[1.0, 2.0], [0.0, 1.0]])


def test_frozen_pilot_threshold_does_not_rerank_heldout_histories():
    x = np.column_stack((np.arange(12.0), np.arange(12.0) ** 2, np.ones(12)))
    pilot = 8
    model = analysis.fit_predictor(x[:pilot], np.exp(np.arange(pilot) / 10))
    pilot_scores = analysis.predict(x[:pilot], model)
    _, threshold = analysis.positive_probabilities(pilot_scores, 0.25, 0.1)
    heldout = analysis.predict(x[pilot:], model)
    original, _ = analysis.positive_probabilities(heldout, 0.25, 0.1, threshold=threshold)
    appended, _ = analysis.positive_probabilities(
        np.r_[heldout, 1e8], 0.25, 0.1, threshold=threshold
    )
    np.testing.assert_array_equal(original, appended[:-1])
    assert np.all(original > 0)


def test_angular_screen_never_discards_off_cone_primary():
    segs = fake_segments(3, ne=4, elec_id=[2, 0, 2])
    features, rows = analysis.angle_features(segs, [1.0, 0.0, 0.0], 4)
    np.testing.assert_array_equal(rows, [1, 0, 2, 0])
    assert np.all(np.isfinite(features))
    p, _ = analysis.positive_probabilities(features[:, 0], 0.25, 0.1)
    assert p.min() > 0


def test_batched_strata_preserve_primary_ids_and_original_normalization():
    segs = fake_segments(6, ne=4, elec_id=[3, 0, 3, 1, 0, 2])
    segs["track_id"] = np.arange(6) + 10
    p = np.array([0.1, 1.0, 0.1, 1.0])
    selected = np.array([True, True, False, True])
    calls = []

    def score(part):
        assert part["Ne"] == 4
        assert len(part["track_id"]) == len(part["elec_id"])
        calls.append(set(part["elec_id"]))
        return np.bincount(part["elec_id"], minlength=4).astype(float) / part["Ne"]

    value = gate.stratum_score(segs, p, selected, score)
    np.testing.assert_array_equal(value, [5.0, 0.25, 0.0, 0.5])
    assert calls == [{0}, {1, 3}]


def test_per_primary_reference_adds_to_production_bin_mean_spectrum(tmp_path):
    from types import SimpleNamespace

    print(f"roulette879 test backend={BACKEND.name} dtype={np.dtype(REAL).name}")
    assert BACKEND.name == (os.environ.get("PYRITE_TEST_BACKEND") or "cpu")
    if os.environ.get("PYRITE_FP64") == "1":
        assert np.dtype(REAL) == np.dtype(np.float64)
    segs = fake_segments(4, ne=4)
    segs["L_ang"][:] = 100.0
    segs["thickness_ang"] = 4000.0
    grid = np.linspace(700.0, 1500.0, 128)
    n_hat = np.array([1.0, 0.0, -0.05]) / np.linalg.norm([1.0, 0.0, -0.05])
    case = dict(
        crystal="hopg",
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        composition=[("C", 0.113)],
        line_quadrature="bin-mean",
    )
    tp = runner_transport_payload(segs, E_grid=grid, n_hat=n_hat)
    case["line_grid_policy"] = {
        "bandwidth": {"policy": "resonance-population", "stop_eV": grid[-1]}
    }
    orders, masses = gate._basal_masses(case, tp, 4)
    assert orders == [2]
    assert masses.sum() > 0
    np.testing.assert_allclose(gate._basal_masses(case, tp, 2)[1], masses[:2])
    whole = gate._lines(case, tp, segs)
    contributions = np.stack(
        [gate._lines(case, tp, gate.primary_subset(segs, np.arange(4) == i)) for i in range(4)]
    )
    assert whole.max() > 0
    np.testing.assert_allclose(
        contributions.sum(axis=0),
        whole,
        rtol=scaled_rtol(1e-10, eps_multiple=32),
        atol=whole.max() * 1e-12,
    )
    args = SimpleNamespace(
        ne=4,
        floor=0.25,
        keep_fraction=0.25,
        pilot=2,
        timing_repeats=2,
        resamples=32,
        resample_seed=879,
        parity_tolerance=5e-5,
    )
    report = gate._mass_comparator(
        args,
        tmp_path,
        {**case, "seed": 879},
        tp,
        contributions,
        np.ones(grid.size),
        np.ones((1, grid.size)),
        1.0,
        1.0,
    )
    assert report["record"]["primaries"] == 4
    with np.load(tmp_path / "production-projected-bin-fom.npz") as data:
        np.testing.assert_array_equal(data["probabilities"][:2], [1.0, 1.0])
        np.testing.assert_array_equal(data["energy_eV"], grid)
    p = np.array([0.1, 1.0, 0.1, 1.0])
    selected = np.array([True, True, False, True])
    candidate = gate.stratum_score(segs, p, selected, lambda s: gate._lines(case, tp, s))
    np.testing.assert_allclose(
        candidate,
        (selected / p) @ contributions,
        rtol=scaled_rtol(1e-10, eps_multiple=32),
        atol=whole.max() * 1e-12,
    )


def test_yield_variance_summary_flags_rare_history_missed_by_predictor():
    mass = np.array([100.0, 1.0, 1.0, 1.0])
    kept = analysis.yield_variance_summary(mass, np.array([1.0, 0.5, 0.5, 0.5]))
    missed = analysis.yield_variance_summary(mass, np.array([0.5, 1.0, 1.0, 1.0]))
    assert kept["added_variance"] == pytest.approx(3.0)
    assert kept["top_primary_probability"] == 1.0
    assert missed["added_variance"] == pytest.approx(1e4)
    assert missed["top_primary_probability"] == 0.5
    assert missed["floor_stratum_mass_share"] == pytest.approx(100 / 103)
    analog = analysis.yield_variance_summary(mass, np.ones(4))
    assert analog["added_variance"] == 0.0
    assert analog["added_over_analog"] == 0.0


def test_equal_wall_electrons_solves_the_fitted_line_within_bounds():
    points = [(512, 20.0), (2048, 50.0)]
    assert analysis.equal_wall_electrons(points, 70.0, minimum=512, maximum=8192) == 3072
    assert analysis.equal_wall_electrons(points, 5.0, minimum=512, maximum=8192) == 512
    assert analysis.equal_wall_electrons(points, 900.0, minimum=512, maximum=8192) == 8192
    with pytest.raises(ValueError, match="grow"):
        analysis.equal_wall_electrons([(512, 9.0), (2048, 3.0)], 5.0, minimum=1, maximum=9)


def test_bin_rse_uses_the_analog_bins_and_rescales_to_equal_wall():
    reference = np.array([100.0, 1.0, 0.01])
    batches = np.array([[90.0, 0.5, 5.0], [110.0, 1.5, 5.0]])
    summary, scaled = analysis.bin_rse_summary(batches, reference, 40.0, 10.0)
    assert summary["bins"] == 2  # the 1e-4-of-peak bin leaves, whatever the arm scores there
    expected = np.array([10.0 / 100.0, 0.5 / 1.0])
    np.testing.assert_allclose(scaled, expected * 2.0)
    assert summary["rse_q50"] == pytest.approx(np.quantile(expected, 0.5))
    assert summary["equal_wall_rse_q95"] == pytest.approx(2.0 * np.quantile(expected, 0.95))
    with pytest.raises(ValueError, match="two batches"):
        analysis.bin_rse_summary(batches[:1], reference, 1.0, 1.0)


def test_equal_wall_se_ratios_pair_bins_before_taking_quantiles():
    # Marginal quantiles are identical. The second bin gets four times noisier.
    analog = np.array([4.0, 1.0, 0.0, 2.0])
    roulette = np.array([1.0, 4.0, 2.0, 0.0])
    result = analysis.se_ratio_summary(analog, roulette)
    assert result["bins"] == 4
    assert result["undefined"] == 2
    assert result["improved"] == 1
    assert result["q05_q50_q95"] == pytest.approx([0.4375, 2.125, 3.8125])
    assert analysis.se_ratio_summary(analog[2:], roulette[2:])["q05_q50_q95"] is None
    with pytest.raises(ValueError, match="matching bins"):
        analysis.se_ratio_summary(analog, roulette[:1])


def test_pilot_targets_protect_narrow_lines_and_weak_bands():
    # A narrow satellite dominates its own bin but barely moves total mass.
    # The third bin is below spectral support yet owns a declared weak band.
    pilot = np.array([[10.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-9]])
    bands = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    families = np.array([[0.0], [1.0], [0.0], [0.0]])
    shares = analysis.pilot_feature_shares(pilot, np.ones(3), bands, families)
    np.testing.assert_allclose(shares, [2 / 3, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="no spectral signal"):
        analysis.pilot_feature_shares(pilot * 0, np.ones(3), bands, families)


def test_projected_bin_fom_charges_the_time_ratio_and_exposes_weak_loss():
    f = np.array([[10.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    analog, added, gain = analysis.spectrum_fom(f, [1.0, 0.1], 2.0)
    np.testing.assert_allclose(analog, [100.0, 1.0, 0.0])
    np.testing.assert_allclose(added, [0.0, 9.0, 0.0])
    np.testing.assert_allclose(gain, [2.0, 0.2, np.nan])


def test_reference_and_production_freeze_the_same_reflections():
    from types import SimpleNamespace

    args = SimpleNamespace(
        material="hbn", energy=5000.0, thickness=1e7, tilt=10.0, azimuth=100.0, ne=512, seed=0
    )
    case = gate._fixed_case(args)
    assert case.get("reflection_selection") is None
    assert case["hkl_list"]
    assert case["Ne"] == case["Ne_brem"] == 512
    assert case["line_grid_policy"]["quadrature"] == "bin-mean"


def test_full_phase_checks_cxr_separately_from_unthinned_dbr(monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import diffracted_brem
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter, EmissionOutput

    cxr = np.array([1.0, 0.0])
    dbr = np.array([0.0, 2.0])

    def production(case, tp):
        lines = EmissionAdapter.evaluate(None, tp, "spec")
        return {"spec": lines.values + diffracted_brem.case_diffracted_brem()}

    monkeypatch.setattr(runner, "_spectrum_case", production)
    monkeypatch.setattr(diffracted_brem, "case_diffracted_brem", lambda: dbr)
    monkeypatch.setattr(EmissionAdapter, "evaluate", lambda *_: EmissionOutput("spec", cxr))
    timing = gate._full_phase({}, {}, cxr, np.ones(2), 5e-5)
    assert timing["reference_parity"]["l1_relative"] == 0
    assert timing["combined_parity"]["max_bin_peak_normalized"] == 0
    with pytest.raises(ValueError, match="parity failed"):
        gate._full_phase({}, {}, cxr + dbr, np.ones(2), 5e-5)


def test_weak_line_loss_is_visible_despite_passing_peak_and_integral():
    # A single primary supplies both weak bins across the chunk boundary.
    # At p=1/2 it contributes zero or twice the reference in both together.
    f = np.zeros((2, 2050))
    f[0, 0] = 1
    f[1, [1, 2048, 2049]] = [1e-6, 1e-3, 1e-8]
    report, _ = analysis.conditional_errors(
        f, [1, 0.5], np.ones(2050), np.ones((1, 2050)), repeats=64, seed=879
    )
    assert report["declared_conditional_spectral_margin"]["passed_l1_and_peak_bin_q95"]
    assert report["resampled_peak_height_relative_error_q50_q95"] == [0, 0]
    weak = report["weak_bins"]
    assert weak["bins"] == 2
    assert weak["conditional_rse_q50_q95_max"] == [1, 1, 1]
    assert weak["resampled_max_abs_relative_error_q50_q95"] == [1, 1]
    assert weak["worst_rse_bin"] == 1


def test_weak_region_absence_is_distinct_from_exact_agreement():
    for value in (0.01, 0.001):
        f = np.diag([1.0, value])
        report, _ = analysis.conditional_errors(f, [1, 1], np.ones(2), np.eye(2))
        weak = report["weak_bins"]
        assert weak["bins"] == int(value < 0.01)
        expected = [0, 0] if value < 0.01 else None
        assert weak["resampled_max_abs_relative_error_q50_q95"] == expected


def test_observable_replay_preserves_shared_draw_and_native_channel_mass(tmp_path):
    import hashlib
    import json

    from pyrite.detectors.timepix_response import TimepixResponse

    # Nonuniform source. The satellite beyond the valley is outside the
    # main peak, though its height also exceeds half the maximum.
    grid = np.array([4000.0, 4500.0, 5100.0, 5200.0, 5400.0])
    spectra = np.array([[0.0, 2.0, 4.0, 0.0, 3.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    np.save(tmp_path / "grid_eV.npy", grid)
    np.save(tmp_path / "per_primary.npy", spectra)
    state = dict(
        code_sha="source",
        complete=True,
        settings={"ne": 2, "seed": 0, "parity_tolerance": 5e-5},
        completed_primaries=2,
        grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        production_mass_screen={"constructed_request_ratio": 2.0},
        one_use_full_population_cost={"request_ratio": 0.5},
    )
    (tmp_path / "state.json").write_text(json.dumps(state))
    for name, p in (("production", [0.5, 1.0]), ("predictor", [1.0, 1.0])):
        np.savez(tmp_path / f"{name}-projected-bin-fom.npz", probabilities=p, energy_eV=grid)
    report = gate.replay_observables(tmp_path)
    result = report["production"]
    assert report["peak_window_eV"] == [4250, 5150]
    assert result["peak_window"]["added_variance"] == (550 * 2 + 350 * 4) ** 2
    assert result["peak_window"]["projected_fom"] == pytest.approx(1.0)
    assert result["in_axis"]["reference"] == 500 + 550 * 2 + 350 * 4 + 200 * 3
    assert report["predictor"]["peak_window"]["projected_fom"] == pytest.approx(0.5)
    response = TimepixResponse(grid, **report["response_settings"])
    signal = response.apply_native(spectra[0])
    below = signal[response.out_edges_eV[1:] <= 5000].sum()
    assert below > 0
    assert result["detector_bands"][0]["added_variance"] == pytest.approx(below**2)
    assert sum(b["reference"] for b in result["detector_bands"]) == pytest.approx(
        response.apply_native(spectra.sum(axis=0)).sum()
    )
    # Signed numerical residue in a region with positive aggregate flux.
    # Clipping each primary would break linearity and change the variance.
    spectra[0, 0] = -1e-6
    np.save(tmp_path / "per_primary.npy", spectra)
    signed = gate.replay_observables(tmp_path)
    correction = response.apply_native(np.array([1e-6, 0, 0, 0, 0]))
    expected = below - correction[response.out_edges_eV[1:] <= 5000].sum()
    assert signed["production"]["detector_bands"][0]["added_variance"] == pytest.approx(
        expected**2, rel=1e-12
    )
    spectra[0, 0] = -0.5
    np.save(tmp_path / "per_primary.npy", spectra)
    with pytest.raises(ValueError, match="negative"):
        gate.replay_observables(tmp_path)
    spectra[0, 0] = 0.0
    np.save(tmp_path / "per_primary.npy", spectra)
    np.savez(
        tmp_path / "production-projected-bin-fom.npz", probabilities=[1.0, 1.0], energy_eV=grid + 1
    )
    with pytest.raises(ValueError, match="grid"):
        gate.replay_observables(tmp_path)
    state["complete"] = False
    (tmp_path / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="complete"):
        gate.replay_observables(tmp_path)
