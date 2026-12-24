"""Independent references for the detector forward-model ledger claims (#343).

Expected values come from quadrature, closed forms or tabulated data written out
here, not from implementation helpers. They check the model equations; they do
not calibrate detector hardware.
"""

import numpy as np
import pytest
import scipy.constants as sc
import xraydb
from scipy.integrate import dblquad
from scipy.special import ndtr

from pyrite._planar_geometry import PixelGrid, PlanarPose
from pyrite.detectors import eaglexo_response as eagle
from pyrite.detectors import grating as gr
from pyrite.detectors import timepix_response as tpx
from pyrite.detectors._tabulated import TabulatedEfficiency
from pyrite.detectors.response import convolve_detector, detector_efficiency
from pyrite.detectors.spec import IdealPhotonCounter
from pyrite.instrument.geometry import planar_detector_rays
from pyrite.instrument.model import PlanarDetector
from pyrite.instrument.scene import detector_corners_mm

FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


# ---- silicon sensor -----------------------------------------------------------
def _si_mu_per_um(energy_eV):
    """Photoabsorption coefficient 2 r_e lambda n f2 in 1/um from CODATA and f2."""
    r_e = sc.physical_constants["classical electron radius"][0]
    wavelength = sc.h * sc.c / (energy_eV * sc.e)
    density = 2.329e6 / 28.085 * sc.N_A
    return 2.0 * r_e * wavelength * density * xraydb.f2_chantler("Si", energy_eV) * 1.0e-6


@pytest.mark.parametrize("thickness_um", [16.0, 300.0])
def test_si_absorption_matches_independent_beer_lambert(thickness_um):
    energy = np.array([1000.0, 1800.0, 1900.0, 5000.0, 10000.0, 20000.0])
    expected = 1.0 - np.exp(-_si_mu_per_um(energy) * thickness_um)
    np.testing.assert_allclose(tpx.absorption_efficiency(energy, thickness_um), expected, rtol=1e-6)
    np.testing.assert_allclose(
        eagle.qe_absorption_model(energy, active_um=thickness_um, peak=0.8),
        0.8 * expected,
        rtol=1e-6,
    )


def test_si_absorption_thin_and_thick_limits():
    thin = tpx.absorption_efficiency(20000.0, 1e-3)
    assert thin == pytest.approx(_si_mu_per_um(20000.0) * 1e-3, rel=1e-5)
    assert tpx.absorption_efficiency(20000.0, 1e6) == pytest.approx(1.0, abs=1e-12)


def test_charge_diffusion_is_mobility_free_einstein_drift():
    thickness, bias, temperature, mobility = 300e-6, 100.0, 300.0, 0.14
    diffusivity = mobility * sc.k * temperature / sc.e
    drift_time = thickness**2 / (mobility * bias)
    expected_um = np.sqrt(2.0 * diffusivity * drift_time) * 1e6
    assert tpx.sigma_diffusion_um(300.0, 100.0, 300.0) == pytest.approx(expected_um, rel=1e-6)
    assert tpx.sigma_diffusion_um(300.0, 400.0, 300.0) == pytest.approx(expected_um / 2, rel=1e-6)


def test_charge_sharing_matches_area_quadrature_and_symmetry():
    pitch, sigma, x, y = 55.0, 7.0, 21.0, -24.0
    fractions = tpx._split_fractions(np.array([x]), np.array([y]), sigma, pitch).reshape(3, 3)

    def cloud(v, u):
        return np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)

    for i, kx in enumerate((-1, 0, 1)):
        for j, ky in enumerate((-1, 0, 1)):
            # Clip to 9 sigma so the quadrature resolves the narrow cloud.
            u = np.clip([(kx - 0.5) * pitch, (kx + 0.5) * pitch], x - 9 * sigma, x + 9 * sigma)
            v = np.clip([(ky - 0.5) * pitch, (ky + 0.5) * pitch], y - 9 * sigma, y + 9 * sigma)
            expected = dblquad(cloud, *u, *v, epsabs=1e-11)[0]
            assert fractions[i, j] == pytest.approx(expected, abs=1e-9)

    corner = tpx._split_fractions(np.array([27.5]), np.array([27.5]), sigma, pitch).reshape(3, 3)
    np.testing.assert_allclose(corner[1:, 1:], 0.25, atol=1e-12)
    centred = tpx._split_fractions(np.array([0.0]), np.array([0.0]), 1e-6, pitch).reshape(3, 3)
    assert centred[1, 1] == 1.0


def test_timepix_events_without_sharing_match_the_analytic_threshold_and_peak():
    """A huge bias removes sharing: one Gaussian pixel, threshold and ToT noise."""
    n_mc = 40000
    energy = np.array([1700.0, 525.0 * 3.65, 2200.0, 8000.0])
    result = tpx.build_response(energy, np.arange(0.0, 12000.0, 25.0), bias_v=1e12, n_mc=n_mc)
    pairs = energy / 3.65
    fires = ndtr((pairs - 525.0) / np.sqrt(61.0**2 + 35.0**2 + 0.115 * pairs))
    expected = fires * (1.0 - np.exp(-_si_mu_per_um(energy) * 300.0))
    error = np.sqrt(fires * (1.0 - fires) / n_mc)
    # Pixel-edge hits still share within ~0.02 um; 1e-3 covers that and 5 sigma the noise.
    np.testing.assert_array_less(np.abs(result["P_det"] - expected), 5.0 * error + 1e-3)
    np.testing.assert_allclose(result["R"].sum(axis=0), result["P_det"], atol=1e-12)
    width = FWHM * np.sqrt((124.0 * 3.65) ** 2 + 0.115 * 3.65 * 8000.0)
    assert result["mean_rec"][-1] == pytest.approx(8000.0, abs=25.0)
    assert result["fwhm_rec"][-1] == pytest.approx(width, rel=0.03)


def test_charge_sharing_only_removes_recorded_energy():
    edges = np.arange(0.0, 12000.0, 25.0)
    shared = tpx.build_response([8000.0], edges, bias_v=100.0, n_mc=20000)
    unshared = tpx.build_response([8000.0], edges, bias_v=1e12, n_mc=20000)
    assert shared["mean_rec"][0] < unshared["mean_rec"][0] - 100.0


@pytest.mark.parametrize(
    ("model", "noise_e"),
    [(tpx.energy_fwhm_eV, 124.0), (eagle.energy_fwhm_eV, 2.3), (gr.energy_fwhm_eV, 3.5)],
)
def test_counting_resolution_quadrature_and_limits(model, noise_e):
    energy = np.array([500.0, 5900.0])
    fano = 0.115 * energy / 3.65
    for n_pix in (1, 4):
        expected = FWHM * 3.65 * np.sqrt(fano + n_pix * noise_e**2)
        np.testing.assert_allclose(model(energy, n_pix), expected, rtol=1e-4)
    np.testing.assert_allclose(model(energy, 0), FWHM * 3.65 * np.sqrt(fano), rtol=1e-4)


# ---- Eagle XO -----------------------------------------------------------------
@pytest.mark.parametrize(("coating", "column"), [("BN", 1), ("BEN", 2)])
def test_eagle_qe_reproduces_the_table_and_continues_as_a_power_law(coating, column):
    table = np.genfromtxt(eagle._QE_PATH, delimiter=",", comments="#")
    energy, percent = table[:, 0], table[:, column]
    np.testing.assert_allclose(eagle.qe(energy, coating), percent / 100.0, atol=1e-12)
    middle = np.sqrt(energy[3] * energy[4])
    assert eagle.qe(middle, coating) == pytest.approx((percent[3] + percent[4]) / 200.0)
    assert eagle.qe(0.5 * energy[0], coating) == 0.0
    top = energy[-1]
    first, second, third = eagle.qe(top * np.array([1.0, 1.5, 2.25]), coating)
    assert first == pytest.approx(percent[-1] / 100.0)
    assert second / first == pytest.approx(third / second)
    assert second < first


def test_eagle_charge_is_energy_weighted_detected_photons():
    energy = np.linspace(990.0, 1010.0, 21)
    response = eagle.EagleResponse(energy)
    spectrum = np.zeros(energy.size)
    spectrum[10] = 2.0  # two photons in the 1 eV cell at 1000 eV
    expected = 2.0 * float(eagle.qe(1000.0)) * 1000.0 / 3.65
    assert response.integrated_charge(spectrum) == pytest.approx(expected)
    assert response.integrated_charge(np.zeros(energy.size)) == 0.0


@pytest.mark.parametrize("source", [1000.0, 15000.0])
@pytest.mark.parametrize("stop", [16000.0, 30000.0])
def test_eagle_energy_redistribution_uses_source_width(source, stop):
    """A unit line has the Fano/read width even as the upper grid limit changes."""
    energy = np.arange(100.0, stop, 2.0)
    line = np.zeros_like(energy)
    line[np.searchsorted(energy, source)] = 0.5
    response = eagle.EagleResponse(energy, resolve_energy=True, n_pix=6)
    blurred = response.apply(line)
    mass = blurred.sum() * 2.0
    assert mass == pytest.approx(float(eagle.qe(source)), rel=1e-13)
    # A resolved Gaussian's second central moment gives its FWHM. The nearest
    # edge is >10 sigma away, so tail loss is below float64 roundoff.
    variance = np.sum(blurred * (energy - source) ** 2) * 2.0 / mass
    expected = 2.3548 * 3.65 * np.sqrt(0.115 * source / 3.65 + 6 * 2.3**2)
    assert FWHM * np.sqrt(variance) == pytest.approx(expected, rel=1e-12)


def test_eagle_graded_grid_keeps_detected_mass_and_source_tails():
    energy = np.geomspace(100.0, 20000.0, 500)
    widths = np.gradient(energy)
    spectrum = np.exp(-0.5 * ((energy - 15000.0) / 600.0) ** 2)
    spectrum[[0, -1]] = 1.0
    response = eagle.EagleResponse(energy, resolve_energy=True)
    blurred, (below, above) = response.apply(spectrum, return_outside=True)
    counts = spectrum * eagle.qe(energy) * widths
    sigma = (2.3548 / FWHM) * 3.65 * np.sqrt(0.115 * energy / 3.65 + 4 * 2.3**2)
    assert below == pytest.approx(counts @ ndtr((energy[0] - widths[0] / 2 - energy) / sigma))
    assert above == pytest.approx(counts @ ndtr((energy - energy[-1] - widths[-1] / 2) / sigma))
    assert blurred @ widths + below + above == pytest.approx(counts.sum(), rel=1e-12)


# ---- shared operators ---------------------------------------------------------
def test_gaussian_blur_conserves_each_coarse_source_with_tails():
    energy = np.array([100.0, 110.0, 135.0, 190.0, 230.0])
    widths = np.array([10.0, 17.5, 40.0, 47.5, 40.0])
    # Unit mass per row, including cells wider than four sigma.
    lines = np.eye(energy.size) / widths
    blurred, (below, above) = convolve_detector(energy, lines, 10.0 * FWHM, return_outside=True)
    np.testing.assert_allclose(below, ndtr((95.0 - energy) / 10.0), rtol=1e-13)
    np.testing.assert_allclose(above, ndtr((energy - 250.0) / 10.0), rtol=1e-13)
    np.testing.assert_allclose(blurred @ widths + below + above, 1.0, rtol=1e-14)
    np.testing.assert_array_equal(convolve_detector(energy, lines, 10.0 * FWHM), blurred)


@pytest.mark.parametrize("graded", [False, True])
def test_gaussian_blur_keeps_mass_mean_and_width(graded):
    energy = np.geomspace(800.0, 1300.0, 1501) if graded else np.linspace(800.0, 1300.0, 1501)
    edges = np.concatenate(
        [
            [1.5 * energy[0] - 0.5 * energy[1]],
            0.5 * (energy[1:] + energy[:-1]),
            [1.5 * energy[-1] - 0.5 * energy[-2]],
        ]
    )
    widths = np.diff(edges)
    for source in (700, 5):  # interior, then next to the lower edge
        spectrum = np.zeros(energy.size)
        spectrum[source] = 1.0 / widths[source]
        blurred, (below, above) = convolve_detector(energy, spectrum, 40.0, return_outside=True)
        assert np.sum(blurred * widths) + below + above == pytest.approx(1.0, abs=2e-3)
    spectrum = np.zeros(energy.size)
    spectrum[700] = 1.0 / widths[700]
    blurred = convolve_detector(energy, spectrum, 40.0)
    mean = np.sum(blurred * widths * energy)
    assert mean == pytest.approx(energy[700], abs=0.01)
    spread = np.sqrt(np.sum(blurred * widths * (energy - mean) ** 2))
    assert FWHM * spread == pytest.approx(40.0, rel=2e-3)


@pytest.mark.parametrize("model", [tpx.poisson_counts, eagle.poisson_counts])
def test_poisson_counts_use_cell_widths_and_live_time(model):
    energy = np.array([10.0, 20.0, 40.0])
    density = np.array([2.0, 1.0, 3.0])
    counts, expected = model(energy, density, 5.0, rng=np.random.default_rng(4))
    np.testing.assert_allclose(expected, density * np.array([10.0, 15.0, 20.0]) * 5.0)
    assert np.all(np.abs(counts - expected) < 6.0 * np.sqrt(expected))
    assert not np.any(model(energy, density, 0.0, rng=np.random.default_rng(4))[1])


def test_ideal_counter_integrates_density_over_cells():
    energy = np.array([10.0, 20.0, 40.0])
    native = IdealPhotonCounter().native_score(energy, np.array([2.0, 1.0, 3.0]), scale=0.5)
    np.testing.assert_allclose(native.events, [10.0, 7.5, 30.0])
    assert not np.any(IdealPhotonCounter().native_score(energy, np.zeros(3)).events)


def test_eds_window_layers_multiply_and_vanish():
    energy = np.array([300.0, 530.0, 545.0, 1000.0, 5000.0])
    np.testing.assert_array_equal(detector_efficiency(energy, 0.0, 0.0, 0.6), 0.6)
    both = detector_efficiency(energy, 300.0, 40.0, 1.0)
    polymer = detector_efficiency(energy, 300.0, 0.0, 1.0)
    aluminium = detector_efficiency(energy, 0.0, 40.0, 1.0)
    np.testing.assert_allclose(both, polymer * aluminium, rtol=1e-12)
    np.testing.assert_allclose(detector_efficiency(energy, 600.0, 0.0, 1.0), polymer**2, rtol=1e-12)


def test_tabulated_efficiency_is_linear_inside_and_zero_outside():
    curve = TabulatedEfficiency((100.0, 200.0, 400.0), (0.2, 0.6, 0.1))
    np.testing.assert_allclose(curve([100.0, 150.0, 200.0, 300.0]), [0.2, 0.4, 0.6, 0.35])
    np.testing.assert_array_equal(curve([99.9, 400.1]), 0.0)


# ---- planar face --------------------------------------------------------------
def _face(width, height, distance, polar, roll=0.0, offset=(0.0, 0.0), pixels=None):
    pose = PlanarPose.from_observation(distance, polar, 20.0, roll, offset)
    if pixels is not None:
        return PlanarDetector(pose, pixels=pixels)
    return PlanarDetector(pose, size_mm=(width, height))


def test_planar_face_solid_angle_matches_projected_area_quadrature():
    detector = _face(30.0, 14.0, 25.0, 70.0, 35.0, (12.0, -9.0))
    centre, x_axis, y_axis, normal = (
        np.asarray(v)
        for v in (
            detector.pose.center_mm,
            detector.pose.x_axis,
            detector.pose.y_axis,
            detector.pose.normal,
        )
    )
    nodes, weights = np.polynomial.legendre.leggauss(80)
    u, v = np.meshgrid(15.0 * nodes, 7.0 * nodes, indexing="ij")
    points = centre + u[..., None] * x_axis + v[..., None] * y_axis
    integrand = points @ normal / np.linalg.norm(points, axis=-1) ** 3
    expected = 15.0 * 7.0 * np.einsum("i,j,ij", weights, weights, integrand)
    actual = planar_detector_rays(detector).solid_angle_sr[0, 0]
    assert actual == pytest.approx(expected, rel=1e-10)


def test_planar_face_cube_and_far_field_limits():
    cube = planar_detector_rays(_face(2.0, 2.0, 1.0, 40.0)).solid_angle_sr[0, 0]
    assert cube == pytest.approx(4.0 * np.pi / 6.0, rel=1e-12)
    far = planar_detector_rays(_face(2.0, 3.0, 1e4, 40.0)).solid_angle_sr[0, 0]
    assert far == pytest.approx(6.0 / 1e8, rel=1e-6)
    camera = eagle.geometry("4710", distance_m=0.00665)  # half-width equals distance
    assert camera["domega_sr"] == pytest.approx(4.0 * np.pi / 6.0, rel=1e-12)
    assert camera["dtheta_obs_deg"] == pytest.approx(90.0)


def test_pixel_solid_angles_converge_second_order_to_the_face():
    exact = planar_detector_rays(_face(20.0, 20.0, 30.0, 60.0)).solid_angle_sr[0, 0]
    errors = []
    for n in (8, 16):
        grid = PixelGrid((n, n), (20.0 / n, 20.0 / n))
        pixels = planar_detector_rays(_face(20.0, 20.0, 30.0, 60.0, pixels=grid))
        errors.append(abs(pixels.solid_angle_sr.sum() - exact))
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)


def test_detector_corners_span_the_face():
    corners = detector_corners_mm(_face(6.0, 4.0, 50.0, 30.0, 15.0))
    np.testing.assert_allclose(
        np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1), [6.0, 4.0, 6.0, 4.0]
    )


def test_scalar_projection_is_the_small_face_limit():
    face = _face(0.2, 0.1, 100.0, 60.0)
    scalar = face.scalar_detector()
    exact = planar_detector_rays(face).solid_angle_sr[0, 0]
    assert scalar.observation_angle_deg == pytest.approx(60.0)
    assert scalar.solid_angle_sr == pytest.approx(exact, rel=1e-5)
    assert scalar.polar_acceptance_deg == pytest.approx(np.degrees(0.2 / 100.0), rel=1e-3)


def test_scalar_projection_polar_span_collapses_on_the_lab_axis():
    """Pins the documented limitation: four on-axis corners share one polar angle."""
    scalar = _face(20.0, 10.0, 100.0, 0.0).scalar_detector()
    assert scalar.polar_acceptance_deg < 1e-10


# ---- grating ------------------------------------------------------------------
def test_grating_equation_dispersion_and_resolving_power():
    grating = gr.Grating(groove_density_per_mm=1200.0, alpha_rad=np.deg2rad(87.0))
    energy, distance, pixel = 800.0, 250.0, 0.0135
    spacing = 1e7 / 1200.0
    hc = sc.h * sc.c / sc.e * 1e10

    def angle(wavelength):
        return np.arcsin(wavelength / spacing - np.sin(np.deg2rad(87.0)))

    wavelength, step = hc / energy, 1e-3
    beta = angle(wavelength)
    assert float(grating.diffraction_angle_rad(energy)) == pytest.approx(beta, abs=1e-8)
    slope = (angle(wavelength + step) - angle(wavelength - step)) / (2 * step)
    assert float(grating.angular_dispersion_rad_per_angstrom(energy)) == pytest.approx(
        slope, rel=1e-6
    )
    # A one-pixel shift on the focal plane, solved by finite differences.
    offset = 0.05
    position = [distance * np.tan(angle(wavelength + s) - beta - offset) for s in (-step, step)]
    expected = wavelength * (position[1] - position[0]) / (2 * step) / pixel
    actual = gr.resolving_power(energy, grating, distance, pixel, beta_ref_rad=beta + offset)
    assert float(actual) == pytest.approx(expected, rel=1e-6)
