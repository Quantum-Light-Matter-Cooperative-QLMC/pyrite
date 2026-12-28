"""Offline physical limits and reference comparisons for the research scan."""

import numpy as np
import pytest

from checks.xray_cherenkov_588 import (
    BETA,
    FOILS,
    PINHOLES,
    _shared_fraction,
    aperture,
    beam,
    coherency,
    dielectric,
    energy_grid,
    fold,
    measured,
    reflectance,
    scan,
)
from pyrite.materials.crystal import ALPHA_FS, HBARC_EV_ANG
from pyrite.montecarlo.spectrum.transition_radiation import ginzburg_frank_interface


def _appendix_a(energy, theta, eps1, eps2, nm):
    """Literal normal-incidence six-term expression, Uglov & Vukolov A.1-A.9.

    Opaque substrate, oxide, vacuum. At zero oxide thickness recover one
    interface. Use moderate optical depths to keep inverse phases finite.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    sin2 = np.sin(theta) ** 2
    k1, k2, k3 = np.sqrt(eps1 - sin2), np.sqrt(eps2 - sin2), np.cos(theta)
    phase = 10 * nm * energy / HBARC_EV_ANG
    u = np.exp(1j * phase * k2)
    v = np.exp(-1j * phase / BETA)
    plus = eps1 * k2 + eps2 * k1
    minus = eps1 * k2 - eps2 * k1
    d = k2 + eps2 * k3
    a = 1 / (plus * d / u - minus * (k2 - eps2 * k3) * u)
    terms = [
        2 * a * eps2 * k2 * k3 * v / (1 - BETA * k1),
        a * plus * k3 * (1 / u - v) / (1 - BETA * k2),
        a * minus * k3 * (u - v) / (1 + BETA * k2),
        -1 / (2 * (1 - BETA * k3)),
        -(eps2 * k3 - k2) / (2 * (1 + BETA * k3) * d),
        -2 * a * k3 * eps2 * k2 * minus * u / ((1 + BETA * k3) * d),
    ]
    return ALPHA_FS * BETA**2 * sin2 * np.abs(sum(terms)) ** 2 / (np.pi**2 * energy)


@pytest.mark.parametrize("nm", [0, 70, 180])
def test_oxidized_exit_agrees_with_pafomov(nm):
    energy = np.array([58.0, 99.52, 111.29])
    theta = np.radians(6.5)
    ray = np.array([0, np.sin(theta), np.cos(theta)])
    eps1 = np.array([0.96 + 0.02j, 1.025 + 0.004j, 1.031 + 0.003j])
    eps2 = np.array([0.93 + 0.06j, 0.98 + 0.02j, 1.02 + 0.016j])
    tensor = coherency(energy, ray, *beam(1), [(eps2, nm)], eps1)
    expected = _appendix_a(energy, theta, eps1, eps2, nm)
    # Same Maxwell problem, complex128. Allow cancellation near the resonance.
    np.testing.assert_allclose(tensor.trace(axis1=1, axis2=2), expected, rtol=1e-11)
    np.testing.assert_allclose(tensor @ ray, 0.0, atol=1e-18)
    np.testing.assert_allclose(tensor[:, 0, :], 0.0, atol=1e-18)
    if nm == 0:
        np.testing.assert_allclose(
            expected, ginzburg_frank_interface(eps1, BETA, theta, energy), rtol=1e-11
        )


def test_finite_foil_limits_and_incoherent_beam_average():
    e = np.array([100.0, 112.0])
    ray, _ = next(aperture(1))
    eps = 1.021 + 0.008j
    for stack in ([(1, 100), (1, 80)], [(eps, 0)]):
        np.testing.assert_allclose(coherency(e, ray, *beam(3), stack), 0, atol=1e-27)
    thick = coherency(e, ray, *beam(3), [(eps, 26000)])
    np.testing.assert_allclose(thick, coherency(e, ray, *beam(3), [], eps), rtol=1e-11, atol=1e-17)
    # The two opposite tilts have a nonzero intensity even on axis.
    axial = coherency(e, np.array([0, 0, 1]), *beam(3), [], eps)
    assert np.all(axial[:, 0, 0] > 0)
    np.testing.assert_allclose(axial[:, 0, 0], axial[:, 1, 1], rtol=1e-12)


def test_material_splice_full_f1_and_passivity():
    tables = {
        "Be": (np.array([[10, 30], [2, 2], [1, 1]]), np.array([[29.3, 110], [-2, -2], [1, 1]]))
    }
    e = np.array([29.9, 30.0, 100.0])
    eps = dielectric(tables, e, 1.85, {"Be": 1})
    assert eps[0].real < 1 < eps[1].real
    assert np.all(eps.imag > 0)
    np.testing.assert_allclose(eps.imag * e**2, eps[0].imag * e[0] ** 2)
    with pytest.raises(ValueError, match="Missing"):
        dielectric(tables, np.array([111.0]), 1.85, {"Be": 1})


def test_mirror_bare_substrate_and_matched_periods():
    e = np.array([12.0, 100.0, 400.0])
    sine = 0.8
    eps = np.array([0.3 + 2j, 0.95 + 0.03j, 1.001 + 0.001j])
    k = np.sqrt(eps - 1 + sine**2)
    rs, rp = reflectance(e, sine, 1 + 0j, 1 + 0j, eps, pairs=0)
    np.testing.assert_allclose(rs, np.abs((sine - k) / (sine + k)) ** 2)
    np.testing.assert_allclose(rp, np.abs((eps * sine - k) / (eps * sine + k)) ** 2)
    np.testing.assert_allclose(reflectance(e, sine, eps, eps, eps), (rs, rp), atol=1e-15)


def test_period_map_matches_explicit_fresnel_stack():
    """Parratt (1954), iterating every interface without powering a period.

    With zero intermixing each pure layer is half the 7.56 nm period.
    This exercises unlike media, lossy phase and both mirror polarizations.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    energy = np.array([16.0, 99.0, 112.0])
    sine = np.sin(np.radians(52.0))
    mo, carbide, si = 0.75 + 0.09j, 0.91 + 0.02j, 1.03 + 0.04j
    actual = reflectance(energy, sine, mo, carbide, si, pairs=5, mix_nm=0)
    layers = np.array([1, *([carbide, mo] * 5), si])
    k = np.sqrt(layers - 1 + sine**2)
    for power, y in zip(actual, (k, k / layers), strict=True):
        r = 0
        for j in range(len(layers) - 1, 0, -1):
            if j != len(layers) - 1:
                r *= np.exp(2j * k[j] * energy * 37.8 / HBARC_EV_ANG)
            interface = (y[j - 1] - y[j]) / (y[j - 1] + y[j])
            r = (interface + r) / (1 + interface * r)
        np.testing.assert_allclose(power, np.abs(r) ** 2, rtol=1e-12)


def test_central_ray_polarization_and_angular_normalization():
    """A bare interface at normal incidence emits along the polar unit vector.

    Projection onto the tilted ray's s and p axes of Fig. 5 preserves unit
    weight. The zero-mirror-contrast limit gives zero collected photons.

    Validation: xray-cherenkov-uglov-vukolov-2021
    """
    energy = np.array([99.8, 111.5])
    angle = np.array([52.0, 62.0])
    theta = np.radians(6.5)
    eps = 1.021 + 0.004j
    mirror = 0.93 + 0.02j
    incident, reflected = scan(
        energy, angle, (mirror,) * 3, {"exit": ([], eps)}, ray_order=1, beam_order=1
    )
    source = ginzburg_frank_interface(eps, BETA, theta, energy)
    np.testing.assert_allclose(incident["exit"], source, rtol=1e-11)
    g = np.cos(theta) * np.sin(np.radians(angle))
    s_weight = np.cos(np.radians(angle)) ** 2 / (1 - g**2)
    q = np.sqrt(mirror - 1 + g**2)
    rs = np.abs((g - q) / (g + q)) ** 2
    rp = np.abs((mirror * g - q) / (mirror * g + q)) ** 2
    expected = (s_weight * rs + (1 - s_weight) * rp)[:, None] * source
    np.testing.assert_allclose(reflected["exit"], expected, rtol=1e-11)
    _, no_mirror = scan(energy, angle, (1.0,) * 3, {"exit": ([], eps)}, ray_order=1, beam_order=1)
    np.testing.assert_allclose(no_mirror["exit"], 0, atol=1e-27)


def test_detector_limits_and_quadratures():
    energy, widths = energy_grid()
    assert widths.sum() == pytest.approx(400 - 12)
    assert np.all(np.diff(energy) > 0)
    assert np.isclose(sum(weight for _, weight in aperture(3)), 1)
    velocities, weights = beam(5)
    assert weights.sum() == pytest.approx(1)
    assert (weights @ (velocities[:, 0] / velocities[:, 2]) ** 2) == pytest.approx(1e-4)
    spectrum = np.full((2, len(energy)), 2.0)
    for f in (0, 0.015, 1):
        np.testing.assert_allclose(fold(spectrum, widths, 1.0, 0.0, f), 776 * f)
        np.testing.assert_allclose(fold(spectrum, widths, 1.0, 1.0, f), 776)
        np.testing.assert_allclose(fold(spectrum, widths, 0.0, 1.0, f), 0)


def test_figure_11_axis_calibration_and_local_peaks():
    for foil, count, angle, peak in zip(FOILS, (18, 28), (52.73, 62.51), (2.80, 2.53), strict=True):
        x, y, bar, fit = measured(foil)
        assert len(x) == count
        assert np.all(np.diff(x) <= 0)
        window = np.abs(x - foil.angle_deg) <= 3
        assert x[window][y[window].argmax()] == pytest.approx(angle, abs=0.06)  # two pixels
        assert y[window].max() == pytest.approx(peak, abs=0.01)
        assert np.isnan(bar).sum() == np.isnan(fit).sum() == int(foil.element == "Si")


def test_shared_leakage_fit_weights_each_marker_once():
    # Flat intact and fully open scans give 0.5 and 40.5 plotted units.
    # The least-squares prediction must be the pooled mean, including both
    # superposed Si points and excluding the peak windows only on request.
    runs = {}
    all_points, sidebands = [], []
    for foil in FOILS:
        x, y, _, _ = measured(foil)
        angles = np.array([x.min(), x.max()])
        runs[foil] = angles, {"intact": np.full(2, 0.5), "holes": np.full(2, 40.5 * PINHOLES)}, {}
        all_points.extend(y)
        sidebands.extend(y[np.abs(x - foil.angle_deg) > 3])
    assert len(sidebands) == 34
    assert 0.5 + 40 * _shared_fraction(runs) == pytest.approx(np.mean(all_points))
    assert 0.5 + 40 * _shared_fraction(runs, sidebands=True) == pytest.approx(np.mean(sidebands))
