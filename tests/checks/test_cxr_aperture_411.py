"""Nested angular measures and hit variance for the CPU acceptance comparison."""

import numpy as np
import pytest

from checks import cxr_aperture_411 as study
from pyrite.montecarlo.geometry import tilted_geometry


@pytest.mark.parametrize("refinement", [1, 2])
def test_caps_cover_exact_nested_solid_angles_in_sample_frame(refinement):
    d, w, stops = study.grid(refinement)
    beam, axis = tilted_geometry(*np.deg2rad([119, 17, 130]))
    assert beam @ axis == pytest.approx(np.cos(np.deg2rad(119)))
    assert np.all(w > 0)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1)
    for area, stop in zip(study.AREAS, stops, strict=True):
        assert w[:stop].sum() == pytest.approx(area)
        np.testing.assert_array_equal(d @ axis > 1 - area / (2 * np.pi), np.arange(len(w)) < stop)
        # Integral of the direction over a cap is along its axis.
        np.testing.assert_allclose(
            w[:stop] @ d[:stop], area * (1 - area / (4 * np.pi)) * axis, atol=1e-14
        )


def test_outside_cone_draws_count_as_misses_in_sampling_variance():
    # At probability 1/4 the nonzero response is 4Y, giving variance 3Y^2.
    mass = np.array([[1.0, 100.0], [3.0, 20.0]])
    edges = [0, 1, 2]
    q = [np.array([[0.25, 0.75]])] * 2
    ratio, p = study.variance_ratio(mass, edges, q, 1)
    assert p == pytest.approx(0.25)
    assert ratio == pytest.approx(2 / (2 + 15 / study.DRAWS))
    assert study.variance_ratio(mass, edges, [np.ones((1, 1))] * 2, 1) == (1.0, 1.0)


def test_all_sky_variance_agrees_with_direct_second_moment():
    m = np.array([[0.0, 2.0], [3.0, 4.0], [1.0, 0.0]])
    q = [np.array([[0.1, 0.2], [0.3, 0.4]]), np.array([[0.5, 0.5]])]
    ratio, hit = study.variance_ratio(m, [0, 2, 3], q, 2)
    variance = np.var([9.0, 1.0], ddof=1)
    conditional = np.mean([(m[:2] ** 2 / q[0]).sum() - 81, (m[2:] ** 2 / q[1]).sum() - 1])
    assert ratio == pytest.approx(variance / (variance + conditional / study.DRAWS))
    assert hit == pytest.approx(1.0)


def test_support_caps_integrate_isotropic_band_in_photons_per_primary():
    # For a unit isotropic photon, the fraction inside a cap is (1-cos(theta))/2.
    # Tangencies satisfy D sin(theta) - R cos(theta) = +/- b.
    for support in (0.0, 0.05, study.SLAB_RADIUS_MM):
        d, w, stops = study.support_grid(support, 1)
        fractions = study.cap_totals(np.full((2, len(d)), 1 / (4 * np.pi)), w, stops)
        mu = 1 - 2 * fractions
        residual = 20 * np.sqrt(1 - mu**2) - 2.922 * mu
        np.testing.assert_allclose(residual, [[-support, 0, support]] * 2, atol=1e-13)
        assert np.all(w > 0)


def test_support_caps_refuse_invalid_angular_mass():
    with pytest.raises(ValueError, match="mass"):
        study.cap_totals(np.array([[1.0, -0.1, 2.0]]), np.ones(3), [1, 2, 3])


def test_angular_scan_rotates_cap_without_changing_acceptance():
    for angle in (15, 90, 165):
        d, w, _ = study.grid(areas=[0.066], orders=[(2, 6)], polar_deg=angle)
        _, axis = tilted_geometry(*np.deg2rad([angle, 17, 130]))
        assert w.sum() == pytest.approx(0.066)
        np.testing.assert_allclose(w @ d, 0.066 * (1 - 0.066 / (4 * np.pi)) * axis, atol=1e-14)


def test_select_on_total_yield_and_keep_paired_primary_uncertainty():
    reference = np.array([[1.0, 3.0], [2.0, 2.0]])
    candidate = np.array([[2.0, 0.0], [1.0, 0.0]])
    assert study.weakest({30: candidate, 60: reference}) == 30
    delta, se = study.paired_difference(candidate, reference)
    np.testing.assert_allclose(delta, [0, -2.5, -2.5])
    np.testing.assert_allclose(se, [1, 0.5, 0.5])


def test_band_audit_keeps_primary_ids_and_normalizes_solid_angle_once(monkeypatch):
    counts = np.arange(10, dtype=float).reshape(5, 2)

    def score(rows, grid, **kwargs):
        audit = kwargs["truncation_audit"]
        assert audit["spectral_bands_eV"] == [(i, i + 250) for i in range(250, 1500, 250)]
        audit.update(electron_spectral_mass=counts, band_mass=counts.sum())

    monkeypatch.setattr(study.flight, "mc_cxr_spectrum", score)
    result = study.cone_bands({"Ne": 2}, 165, 1, area=0.04)
    np.testing.assert_allclose(result, 0.04 * counts.T, rtol=1e-14)


@pytest.mark.parametrize("support", [0.0, 0.010, 0.015])
def test_band_caps_preserve_nested_disk_edges_and_primary_weights(monkeypatch, support):
    counts = np.arange(1, 11, dtype=float).reshape(5, 2)

    def score(rows, grid, **kwargs):
        kwargs["truncation_audit"].update(electron_spectral_mass=counts, band_mass=counts.sum())

    monkeypatch.setattr(study.flight, "mc_cxr_spectrum", score)
    d, w, stops = study.support_grid(support, 1, 165)
    caps = study.band_caps({"Ne": 2}, d, w, stops)
    # Recover each tangency from its integrated solid angle, including coincident edges.
    mu = 1 - caps / counts.T / (2 * np.pi)
    offsets = 20 * np.sqrt(1 - mu**2) - 2.922 * mu
    expected = np.broadcast_to(np.array([-support, 0, support])[:, None, None], (3, 2, 5))
    np.testing.assert_allclose(offsets, expected, atol=1e-13)
