"""Measured anchor: GaAs (400) systematic-row X-ray ratio shapes (#1178).

Nuchter & Sigle, Philos. Mag. A 71, 165 (1995), Fig. 6 (digitized in
``tests/data/channeling/nuchter-sigle-1995-gaas400-ratios.json``): 400 keV,
300 K, GaAs (100) wedge 0-303 nm, ratios against ``k_x/g400``, each with one
free scale. The plane-wave (``sigma_xi = 0``) zone prediction is
parameter-free; the computation lives in
``checks/channeling_gaas_systematic_row.py``.

Pass criterion: ``chi^2`` per point <= 1.5 against the drawn error bars, read
as +-1 sigma (the paper does not say), with one fitted scale per ratio
(``N - 1`` degrees of freedom).

- Same-element ratios (Ga-K/Ga-L, As-K/As-L) pass: K-versus-L localization and
  the 400 Bragg dip near ``k_x/g400 = 0.55-0.6`` are reproduced.
- Cross-element ratios (Ga-K/As-L, Ga-K/As-K) fail (chi^2/N 10.8 and 13.1):
  the plane-wave prediction rises too steeply through the weak 200 position
  (``k_x/g400 = 0.25``) and overshoots the peak. An incoherent Gaussian tilt
  spread (the paper states no convergence) lowers them to 2.6-3.2 near
  ``sigma_xi = 0.18-0.21`` (2.1-2.4 mrad rms) without reaching 1.5. Those
  numbers are pinned (+-0.5) so the ledger statement cannot go stale.

#1363: a uniform incoherent disk also misses both cross ratios. Elastic
off-row effects depend on the unknown azimuth, and the threshold dipole
nonlocal estimate is small. Neither diagnostic changes the plane-wave pin.

Convergence (basis 8/16, cells 16/32, dz 10/5 A) moves chi^2/N by <= 0.3 in
the cross ratios and <= 0.15 in the same-element ratios
(``docs/validation/check-records/planar-zone/gaas400-ratios-1178.json``).

Validation: cr-zone-incoherent-flux-weight
"""

import runpy
from pathlib import Path

import numpy as np
import pytest

CHECK = Path(__file__).resolve().parents[3] / "checks/channeling_gaas_systematic_row.py"


@pytest.mark.slow
def test_systematic_row_same_and_cross_element_ratios(subtests):
    # One 57-tilt solve for all four ratios. A module fixture can run once
    # on each xdist worker when the two comparisons land on different workers.
    check = runpy.run_path(str(CHECK))
    xis = check["tilt_grid"](16)
    keys, weights, _ = check["row_weights"](8, 16, 10.0, xis)
    ratios = check["load_ratios"]()

    def chi2_per_point(name, sigma=0.0):
        chi2, _, curve = check["ratio_chi2"](xis, keys, weights, name, ratios[name], sigma)
        return chi2 / len(ratios[name]), curve

    for name in ("Ga-K/Ga-L", "As-K/As-L"):
        with subtests.test(ratio=name):
            value, curve = chi2_per_point(name)
            assert value <= 1.5, (name, value)
            dip = xis[xis < 1.0][curve[xis < 1.0].argmin()]
            assert 0.55 <= dip <= 0.62, (name, dip)

    # Cross-element curves have a measured discrepancy. Keep both pins.
    for name, plane_wave, smeared in (("Ga-K/As-L", 10.79, 2.61), ("Ga-K/As-K", 13.13, 3.18)):
        with subtests.test(ratio=name):
            assert chi2_per_point(name)[0] == pytest.approx(plane_wave, abs=0.5), name
            best = min(chi2_per_point(name, sigma)[0] for sigma in (0.15, 0.18, 0.21, 0.24))
            assert best == pytest.approx(smeared, abs=0.5), name


def test_disk_projects_yields_with_correct_variance():
    average = runpy.run_path(str(CHECK))["disk_average"]
    grid = np.linspace(0, 1, 1025)
    weights = np.column_stack([np.ones_like(grid), grid**2])
    targets = np.array([0.0, 0.25, 0.5])
    # Uniform disk has <x^2> = R^2/4. Linear interpolation of x^2
    # introduces at most dx^2/4 error, including across the mirror.
    for radius in (0.0, 0.5):
        result = average(grid, weights, radius, targets)
        np.testing.assert_allclose(result[:, 0], 1.0, rtol=1e-14)
        np.testing.assert_allclose(result[:, 1], targets**2 + radius**2 / 4, atol=grid[1] ** 2 / 4)
    with pytest.raises(ValueError, match="outside"):
        average(grid, weights, 0.51, targets)


def test_elastic_partition_and_dipole_scale():
    check = runpy.run_path(str(CHECK))
    # At the weak 200 position, compare the same truncation with and
    # without transverse orders. Tolerance covers the 8 -> 10 order shift.
    row = check["partition"](8, 0)["rows"]
    zone = check["partition"](8, 8)["rows"]
    bragg = next(r for r in row if r["xi"] == 0.25)
    assert bragg["ga_k_over_as_k"] == pytest.approx(0.9555, abs=0.0001)
    assert bragg["dipole"]["fractional_change"] == pytest.approx(6e-7, abs=5e-8)
    ratios = [r["ga_k_over_as_k"] for r in zone if r["xi"] == 0.25]
    assert min(ratios) == pytest.approx(0.874, abs=0.005)
    assert max(ratios) == pytest.approx(0.990, abs=0.005)


def test_dipole_diagonal_matches_spherical_average():
    overlap = runpy.run_path(str(CHECK))["dipole_overlap"]
    k = np.array([0.0, 0.0, 3.0])
    # Half the integral of 1/(13 - 12 cos(theta)) over cos(theta).
    assert overlap(k, k, 2.0) == pytest.approx(np.log(25) / 24, rel=1e-14)
