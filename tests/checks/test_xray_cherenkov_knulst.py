"""Offline limits and primary-figure checks for the Knulst two-angle comparison."""

import numpy as np
import pytest

from checks.xray_cherenkov_knulst import (
    BETA,
    GAMMA,
    aperture,
    calculate,
    compare,
    energy_grid,
    fold,
    load_factors,
    measurements,
    mirror,
    mirror_readings,
    plotted_gains,
    readout,
    scan,
    source,
    transmission,
)
from pyrite.materials.atomic import load_henke
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.transition_radiation import ginzburg_frank_interface


def test_figure_4_readings_keep_signs_and_distinguish_angles():
    for view, angle, height, half_width, theory in (
        (5, 80, 24.1, 0.55, 10.48),
        (10, 74, 3.91, 0.54, 7.29),
    ):
        alpha, measured, bars, circles = measurements(view)
        np.testing.assert_array_equal(alpha, np.arange(80, 59, -2))
        assert alpha[measured.argmax()] == angle
        # Two raster pixels in the respective panels. Negative backgrounds survive.
        pixel = 1 / (10.64 if view == 5 else 37.32)
        assert measured.max() == pytest.approx(height, abs=2 * pixel)
        assert measured.min() < 0
        np.testing.assert_allclose(bars, half_width, atol=2 * pixel)
        assert circles.max() == pytest.approx(theory, abs=0.01)


def test_figure_2_mirror_profiles_use_grazing_degrees():
    curves = mirror_readings()
    assert set(curves) == {88.5, 80, 74, 70}
    for alpha, expected in ((88.5, 96.9), (80, 98.2), (74, 99.65), (70, 103.5)):
        e, r = curves[alpha]
        assert np.all(np.diff(e) > 0)
        assert np.all((r >= 0) & (r <= 1))
        # Location of the drawn plateau, not a sub-pixel peak estimator.
        assert e[r.argmax()] == pytest.approx(expected, abs=0.25)
    energy, power = curves[88.5]
    # Text on p. 3000 gives 68.2% at 96.72 eV. Allow three vertical pixels.
    assert np.interp(96.72, energy, power) == pytest.approx(0.682, abs=3 / 360)


def test_kinetic_beam_and_one_detector_patch():
    assert GAMMA == pytest.approx(1 + 5 / 0.51099895)
    assert BETA == pytest.approx(np.sqrt(1 - GAMMA**-2))
    rays, weights = zip(*aperture(4), strict=True)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
    assert np.all(np.array(weights) > 0)
    assert sum(weights) == pytest.approx(1 / 62**2)
    np.testing.assert_allclose(np.average(rays, weights=weights, axis=0)[:2], 0, atol=1e-16)
    assert np.max(np.abs(np.array(rays)[:, 0])) < np.sin(np.radians(0.93 / 2))


@pytest.mark.parametrize("view", [5, 10])
def test_coherent_bare_foil_limits_and_central_s_polarization(view):
    e = np.array([98.0, 99.7])
    eps = np.array([1.016 + 0.004j, 1.043 + 0.0035j])
    theta = np.radians(view)
    ray = np.array([np.sin(theta), 0, np.cos(theta)])
    np.testing.assert_allclose(source(e, ray, eps, thickness_nm=0), 0, atol=1e-26)
    np.testing.assert_allclose(source(e, ray, 1.0), 0, atol=1e-26)
    density = source(e, ray, eps, thickness_nm=100000).trace(axis1=1, axis2=2)
    # Many absorption lengths give the Ginzburg–Frank exit interface.
    np.testing.assert_allclose(density, ginzburg_frank_interface(eps, BETA, theta, e), rtol=1e-11)

    alpha = np.array([68.0, 80.0])
    mo = 0.88 + 0.01j
    incident, reflected = scan(e, alpha, mo, eps, {"foil": eps}, order=1)[view, "foil"]
    tensor = source(e, ray, eps)
    np.testing.assert_allclose(incident, tensor.trace(axis1=1, axis2=2) / 62**2, rtol=1e-12)
    rs, _ = mirror(e, np.sin(np.radians(alpha))[:, None], mo, eps)
    np.testing.assert_allclose(reflected, rs * incident, rtol=1e-12)


def test_mo_si_reduces_to_one_film_on_silicon():
    """Parratt (1954) for one smooth Mo film on Si. Zero contrast gives zero.

    Validation: xray-cherenkov-knulst-2001
    """
    e = np.array([95.2, 99.7, 101.3])
    g = np.sin(np.radians(74))
    mo, si = 0.87 + 0.01j, 1.035 + 0.009j
    q = np.sqrt(np.array([1, mo, si]) - (1 - g**2))
    phase = np.exp(2j * q[1] * 65.2 * (1 - 0.617) * e / HBARC_EV_ANG)
    rs, rp = mirror(e, g, mo, si, pairs=1, sigma_nm=0)
    for result, y in ((rs, q), (rp, q / np.array([1, mo, si]))):
        a = (y[0] - y[1]) / (y[0] + y[1])
        b = (y[1] - y[2]) / (y[1] + y[2])
        np.testing.assert_allclose(result, abs((a + b * phase) / (1 + a * b * phase)) ** 2)
    np.testing.assert_allclose(mirror(e, g, 1.0, 1.0), 0, atol=1e-25)
    with pytest.raises(ValueError, match="one Mo/Si pair"):
        mirror(e, g, mo, si, pairs=0)


def test_transmission_gain_and_beam_normalization():
    e = np.array([99.0, 102.0])
    np.testing.assert_allclose(transmission(e, 1.0, 1.0), 1)
    np.testing.assert_allclose(
        transmission(e, 1 + 0.002j, 1 + 0.005j), np.exp(-12 * e / HBARC_EV_ANG)
    )
    widths = np.array([0.25, 0.5])
    flux = np.array([[4.0, 0], [0, 2.0]])
    t = np.array([0.5, 0.25])
    result = fold(flux, e, widths, t, 0.5)
    np.testing.assert_allclose(result["reflected"], 1)
    np.testing.assert_allclose(result["transmitted"], t)
    expected = np.array([1.0, 0.5 * 102 / 99])
    np.testing.assert_allclose(result["equivalent"], expected)
    np.testing.assert_allclose(result["current_A"], 8.2e-6 * 5 * expected)
    np.testing.assert_allclose(fold(flux, e, widths, 0, 0.5)["current_A"], 0)
    twice = fold(flux, e, widths, t, 0.5, beam_A=16.4e-6)
    np.testing.assert_allclose(twice["current_A"], 2 * result["current_A"])
    np.testing.assert_allclose(twice["equivalent"], expected)


def test_thesis_gain_includes_the_filter_and_keeps_the_same_units():
    a, b = 98.274851, 99.842503
    e = np.array([a, np.sqrt(a * b), b, 101.112678, 120.0])
    gains = plotted_gains(e)
    response = gains["gain_fig4_6"]
    np.testing.assert_allclose(
        response[[0, 2, 3, 4]], [5.34417, 0.944184, 0.00815771, 0], rtol=1e-5
    )
    assert response[1] ** 2 == pytest.approx(response[0] * response[2])
    assert gains["gain_early"][1] < response[1] < gains["gain_late"][1]
    # One photon at each test energy, no extra transmission or E/3.7 factor.
    result = readout(np.eye(e.size), response)
    np.testing.assert_allclose(result["current_A"], 8.2e-6 * response)
    np.testing.assert_allclose(result["equivalent"], response / 5)


def test_one_set_of_optical_data_gives_identical_linear_scans():
    # Exercise both views and both coatings without downloading external data.
    tables = {}
    for element in ("Si", "Mo", "Zr"):
        factors = np.array(load_henke(element))
        tables[element] = (factors, factors)
    angles = np.array([80.0, 74.0])
    _, widths, _, _, _, signals = calculate(tables, tables["Si"][1], angles, order=2)
    for view in (5, 10):
        nominal = signals[view, "henke"]
        for name in ("cxro", "resampled", "chantler"):
            np.testing.assert_allclose(
                signals[view, name]["current_A"], nominal["current_A"], rtol=1e-12
            )
        assert np.all(0 < nominal["transmitted"])
        assert np.all(nominal["transmitted"] < nominal["reflected"])
        assert np.all(nominal["reflected"] < nominal["incident"] @ widths)
        for name in ("fig2_band", "below_edge"):
            assert np.all(signals[view, name]["equivalent"] < nominal["equivalent"])


def test_missing_and_modified_factor_tables_are_rejected_offline(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        load_factors(tmp_path)
    (tmp_path / "f1f2_Henke.dat").write_bytes(b"wrong table")
    with pytest.raises(ValueError, match="SHA-256"):
        load_factors(tmp_path)


def test_sampling_and_scales_never_recalibrate_the_prediction():
    for refine in (1, 2):
        energy, widths = energy_grid(refine)
        assert np.all(np.diff(energy) > 0)
        assert widths.sum() == pytest.approx(150 - 60)
        assert widths[np.abs(energy - 99.7) < 0.2].max() <= 0.00251
    model = {5: measurements(5)[1] / 2, 10: measurements(10)[1] * 2}
    result = compare(model)
    for view, factor in ((5, 2), (10, 0.5)):
        assert result[view]["scale"] == pytest.approx(factor)
        assert result[view]["shape_rms"] == pytest.approx(0.0)
        assert result[view]["rms"] > 0
        np.testing.assert_allclose(model[view] * factor, measurements(view)[1])
    assert 0.5 < result["common_scale"] < 2
    assert result["shift_deg"] == -6
    assert result["peak_ratio_10_over_5"] == pytest.approx(4 * 3.927 / 24.107, rel=1e-3)
