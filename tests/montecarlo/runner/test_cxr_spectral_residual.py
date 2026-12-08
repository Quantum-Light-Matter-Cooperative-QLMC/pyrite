"""Enumerated draw and weighted-family anchors for the fixed-grid pilot."""

import itertools

import numpy as np
import pytest

from checks.cxr_spectral_residual_1900 import ResidualScreen, conditional_summary, frozen_shape
from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import line_roulette
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from tests.montecarlo.runner.test_split_line_roulette import _frozen


@pytest.mark.parametrize("weighted", [False, True])
def test_residual_reconstruction_and_conditional_variance(monkeypatch, weighted, tmp_path):
    grid = np.array([100.0, 200.0])
    density = np.array([0.001, 0.019])
    if weighted:
        case, segments = _frozen(0.25)
        expected_mass = np.array([6.0, 8.0, 2.0, 3.0, 2.0, 9.0])
    else:
        segments = {"Ne": 6, "electron_id": np.arange(6), "L_ang": [6, 8, 0, 3, 2, 9]}
        expected_mass = np.array(segments["L_ang"], dtype=float)
        segments["L_ang"] = expected_mass
        case = {"seed": 7, "line_roulette": LineRoulette(floor=0.25, pilot_histories=2).to_dict()}

    def score(rows, axis, _case, *_args, Ne, truncation_audit=None, **_kwargs):
        mass = rows["L_ang"].sum()
        if truncation_audit is not None:
            truncation_audit["electron_mass"] = np.bincount(
                rows["electron_id"], weights=rows["L_ang"], minlength=Ne
            )
            return np.zeros_like(axis)
        return np.array([0.02, 0.0]) * mass / Ne

    monkeypatch.setattr(runner, "_cxr_for_segments", score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    batch = EmissionBatch(segments, grid, case, None)
    fine = expected_mass[:, None] * np.array([0.02, 0.0])
    prediction = expected_mass[:, None] * density
    values, weights = [], []
    audit = {}
    for outcomes in itertools.product((False, True), repeat=3 if weighted else 2):
        uniforms = np.where(outcomes, 0.0, 0.5)
        monkeypatch.setattr(
            line_roulette, "roulette_uniforms", lambda *_, uniforms=uniforms: uniforms
        )
        screen = ResidualScreen(case, 6, density, audit)
        value = screen.score(batch)
        np.testing.assert_array_equal(screen.mass, expected_mass)
        multiplier = screen.kept / screen.probability
        expected = (prediction + multiplier[:, None] * (fine - prediction)).mean(axis=0)
        np.testing.assert_allclose(value, expected, atol=4e-17)
        assert screen.record()["line_mass_estimate"] == expected_mass.sum()
        assert screen.record()["added_mass_variance"] == 0
        values.append(value)
        weights.append(0.25 ** sum(outcomes) * 0.75 ** (len(outcomes) - sum(outcomes)))

    mean = np.asarray(weights) @ values
    np.testing.assert_allclose(mean, fine.mean(axis=0), atol=4e-17)
    variance = np.asarray(weights) @ (np.asarray(values) - mean) ** 2
    expected_variance = (1 / screen.probability - 1) @ ((fine - prediction) ** 2) / 6**2
    np.testing.assert_allclose(variance, expected_variance, rtol=2e-15)
    assert min(value[1] for value in values) < 0
    report = conditional_summary(audit, grid, density, 6, tmp_path)
    assert report["stochastic_families"] == len(outcomes)
    assert report["negative_residual_bins"] == len(outcomes)
    with np.load(tmp_path / "conditional.npz") as captured:
        np.testing.assert_allclose(captured["residual_variance"], variance, rtol=2e-15)
        fourth = np.asarray(weights) @ (np.asarray(values) - mean) ** 4
        np.testing.assert_allclose(captured["residual_fourth_centered_moment"], fourth, rtol=3e-15)


def test_frozen_shape_is_normalized_and_immutable_on_nonuniform_grid():
    grid = np.array([50.0, 51.0, 55.0, 100.0, 200.0])
    shape = frozen_shape(grid, np.array([0.0, 0.7, 0.2, 0.1, 0.0]))
    assert np.trapezoid(shape, grid) == pytest.approx(1.0)
    assert (shape >= 0).all()
    assert not shape.flags.writeable
