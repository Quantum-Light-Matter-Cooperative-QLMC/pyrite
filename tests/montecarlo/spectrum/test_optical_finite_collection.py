"""Finite detector-plane polarized CTR/CDR energy/field regression (#616/#617)."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.montecarlo.runner import finite_screen_emission as runner
from pyrite.montecarlo.spectrum.optical_finite_collection import (
    PlaneAcceptance,
    collect_screen_field,
    collect_screen_green,
    finite_screen_bunch_plane_band,
)
from pyrite.montecarlo.spectrum.optical_finite_screen import (
    _E_CHARGE_C,
    _HBAR_EV_S,
    PECCircularScreen,
    circular_pec_transition_field,
    spectral_energy_per_eV,
)

_GRID = dict(nx=64, ny=64, dx_m=0.1e-6, dy_m=0.1e-6)
_ENERGY = 1.0
_Z = 0.5e-6


@dataclass(frozen=True)
class _Source:
    law: str
    physical_electrons: float
    history_weights: np.ndarray | None = None
    factor_override: float | None = None
    inter_electron: str = "independent"
    covariance_ang2: np.ndarray | None = None

    def form_factor_squared(self, energy_eV, direction):
        return np.asarray(self.factor_override if self.factor_override is not None else 1.0)

    def record(self):
        return {"law": self.law, "physical_electrons": self.physical_electrons}


def _screen(**kwargs):
    return PECCircularScreen(outer_radius_m=2e-6, **kwargs)


def _field():
    return circular_pec_transition_field(_ENERGY, _screen(), **_GRID)


def _aperture(**kwargs):
    return PlaneAcceptance("rectangle", width_m=2e-6, height_m=2e-6, **kwargs)


def _bunch(screens, src, energies=(0.9, 1.1), **kwargs):
    return finite_screen_bunch_plane_band(
        energies,
        screens,
        source=src,
        plane_z_m=_Z,
        aperture=_aperture(),
        **_GRID,
        **kwargs,
    )


def test_full_plane_energy_is_propagation_invariant_and_has_correct_units():
    field = _field()
    target = spectral_energy_per_eV(field)
    for distance in (0.1e-6, 0.5e-6, 2e-6):
        result = collect_screen_field(field, plane_z_m=distance)
        np.testing.assert_allclose(result.spectral_energy_j_per_eV, target, rtol=2e-13)
        np.testing.assert_allclose(
            result.photons_per_eV * _ENERGY * _E_CHARGE_C, target, rtol=1e-13
        )
    # Important distinction: these are J/eV, not monochromatic W or photons/eV/sr.
    assert 0 < target < 1e-15


def test_subaperture_is_finite_distance_sensitive_and_passive():
    field = _field()
    patch = _aperture()
    near = collect_screen_field(field, plane_z_m=0.1e-6, aperture=patch)
    far = collect_screen_field(field, plane_z_m=2e-6, aperture=patch)
    reference = spectral_energy_per_eV(field)
    assert 0 < near.spectral_energy_j_per_eV < reference
    assert 0 < far.spectral_energy_j_per_eV < reference
    assert abs(near.spectral_energy_j_per_eV - far.spectral_energy_j_per_eV) > 1e-3 * reference


def test_polarization_projectors_are_power_orthogonal_over_full_cell():
    field = _field()
    sp_s = [[1, 0], [0, 0]]
    sp_p = [[0, 0], [0, 1]]
    total = collect_screen_field(field, plane_z_m=_Z)
    s = collect_screen_field(field, plane_z_m=_Z, jones_sp=sp_s)
    p = collect_screen_field(field, plane_z_m=_Z, jones_sp=sp_p)
    np.testing.assert_allclose(
        s.spectral_energy_j_per_eV + p.spectral_energy_j_per_eV,
        total.spectral_energy_j_per_eV,
        rtol=1e-12,
    )
    assert p.spectral_energy_j_per_eV > 1000 * s.spectral_energy_j_per_eV
    # A 45-degree *phase-retarding* Jones element preserves total power.
    rotated = collect_screen_field(field, plane_z_m=_Z, jones_sp=np.diag([1j, -1]))
    np.testing.assert_allclose(
        rotated.spectral_energy_j_per_eV, total.spectral_energy_j_per_eV, rtol=1e-12
    )
    absorbed = collect_screen_field(field, plane_z_m=_Z, jones_sp=np.eye(2) * 0.3)
    np.testing.assert_allclose(
        absorbed.spectral_energy_j_per_eV, 0.09 * total.spectral_energy_j_per_eV, rtol=1e-12
    )


def test_absolute_arrival_phase_does_not_change_single_electron_collection():
    f = _field()
    shifted = circular_pec_transition_field(1.0, _screen(arrival_time_s=0.76 * _HBAR_EV_S), **_GRID)
    ref = collect_screen_field(f, plane_z_m=_Z, aperture=_aperture())
    later = collect_screen_field(shifted, plane_z_m=_Z, aperture=_aperture())
    np.testing.assert_allclose(later.photons_per_eV, ref.photons_per_eV, rtol=1e-12)


def test_detector_aperture_area_is_covered_by_fractional_pixels():
    field = _field()
    # Rectangle is exact for each pixel overlap and the circle approximates
    # its area through a documented fixed subpixel rule.
    patch = _aperture(center_x_m=0.02e-6, center_y_m=-0.05e-6)
    np.testing.assert_allclose(
        np.sum(patch._weights(field)) * field.dx_m * field.dy_m, 4e-12, rtol=1e-12
    )
    circle = PlaneAcceptance("circle", radius_m=0.88e-6)
    area = np.sum(circle._weights(field)) * field.dx_m * field.dy_m
    assert abs(area / (np.pi * circle.radius_m**2) - 1) < 0.007


def test_bunch_one_electron_matches_single_complex_field_collection():
    f = circular_pec_transition_field(0.9, _screen(), **_GRID)
    actual = collect_screen_field(f, plane_z_m=_Z, aperture=_aperture())
    band = _bunch([_screen()], _Source("sampled", 1))
    np.testing.assert_allclose(
        band.collected_photons_per_eV_per_pulse[0], actual.photons_per_eV, rtol=1e-12
    )
    np.testing.assert_allclose(
        band.self_photons_per_eV_per_electron[0], actual.photons_per_eV, rtol=1e-12
    )
    assert band.pair_photons_per_eV_per_electron_pair[0] == 0


def test_fully_coherent_bunch_scales_as_n_squared_independent_of_samples():
    reference = _bunch([_screen()], _Source("sampled", 1))
    for m in (2, 3, 5):
        result = _bunch([_screen()] * m, _Source("sampled", 20))
        np.testing.assert_allclose(
            result.self_photons_per_eV_per_electron,
            reference.collected_photons_per_eV_per_pulse,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            result.pair_photons_per_eV_per_electron_pair,
            reference.collected_photons_per_eV_per_pulse,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            result.collected_photons_per_eV_per_pulse,
            400 * reference.collected_photons_per_eV_per_pulse,
            rtol=1e-12,
        )


def test_weights_are_importance_weights_not_macro_charge():
    reference = _bunch([_screen()], _Source("sampled", 1))
    sampled = _bunch(
        [_screen()] * 3, _Source("sampled", 10, history_weights=np.array([1.0, 2.0, 7.0]))
    )
    np.testing.assert_allclose(
        sampled.collected_photons_per_eV_per_pulse,
        100 * reference.collected_photons_per_eV_per_pulse,
        rtol=1e-12,
    )


def test_realization_destructive_interference_is_collected_at_plane():
    # Both E and H cancel before flux integration, at every propagation z.
    screens = [_screen(), _screen(arrival_time_s=np.pi * _HBAR_EV_S)]
    result = _bunch(screens, _Source("realization", 2))
    unit = _bunch([_screen()], _Source("sampled", 1))
    assert (
        abs(result.collected_photons_per_eV_per_pulse[0])
        < 0.1 * unit.collected_photons_per_eV_per_pulse[0]
    )
    assert result.self_photons_per_eV_per_electron[0] > 0


def test_analytic_temporal_only_bunch_form_factor_scales_pairs():
    f = 0.3
    src = _Source("gaussian", 5, factor_override=f, covariance_ang2=np.diag([1.0, 0.0, 0.0]))
    result = _bunch([_screen()] * 3, src)
    unit = _bunch([_screen()], _Source("sampled", 1))
    np.testing.assert_allclose(
        result.collected_photons_per_eV_per_pulse,
        5 * (1 + 4 * f) * unit.collected_photons_per_eV_per_pulse,
        rtol=1e-12,
    )


def test_calibrated_detector_handoff_after_finite_spatial_collection():
    band = _bunch([_screen()] * 2, _Source("sampled", 2))
    det = CalibratedPulseEnergyDetector(
        energy_eV=np.array([0.5, 1.5]),
        efficiency=np.array([0.25, 0.25]),
        pulse_gain_v_per_j=1e10,
        calibration_id="synthetic physics test",
    )
    reading = band.detect(det, repetition_hz=1e6)
    assert reading.incident_joule_per_pulse > 0
    np.testing.assert_allclose(
        reading.absorbed_joule_per_pulse, 0.25 * reading.incident_joule_per_pulse, rtol=1e-12
    )
    np.testing.assert_allclose(
        reading.average_incident_power_w, reading.incident_joule_per_pulse * 1e6, rtol=1e-12
    )


def test_rejections_for_invalid_aperture_optics_and_plane():
    field = _field()
    with pytest.raises(ValueError, match="strictly inside"):
        collect_screen_field(
            field, plane_z_m=_Z, aperture=PlaneAcceptance("circle", radius_m=100e-6)
        )
    with pytest.raises(ValueError, match="passive"):
        collect_screen_field(field, plane_z_m=_Z, jones_sp=np.eye(2) * 2)
    with pytest.raises(ValueError, match="downstream"):
        collect_screen_field(field, plane_z_m=0)
    with pytest.raises(TypeError, match="ScreenSpectralField"):
        collect_screen_field(np.zeros((2, 64, 64)), plane_z_m=_Z)
    with pytest.raises(ValueError, match="rectangle"):
        PlaneAcceptance("rectangle", width_m=1e-6)
    with pytest.raises(ValueError, match="shape"):
        PlaneAcceptance("triangle")
    with pytest.raises(ValueError, match="increasing"):
        _bunch([_screen()], _Source("sampled", 1), energies=[1.0, 0.9])


def test_signed_negative_collection_refuses_detector():
    band = _bunch([_screen()], _Source("sampled", 1))
    invalid = replace(
        band, collected_photons_per_eV_per_pulse=-band.collected_photons_per_eV_per_pulse
    )
    with pytest.raises(ValueError, match="signed"):
        invalid.detect(None)


def test_runner_wiring_and_explicit_formation_angle(monkeypatch):
    screens = (_screen(), _screen())
    captured = {}

    def fake_screens(*args, **kwargs):
        captured.update(kwargs)
        return screens

    monkeypatch.setattr(runner, "_case_screens", fake_screens)
    patch = _aperture()
    result = runner.case_finite_screen_plane_band(
        {},
        {},
        [0.9, 1.1],
        source=_Source("sampled", 2),
        outer_radius_m=2e-6,
        aperture=patch,
        plane_z_m=_Z,
        **_GRID,
    )
    direct = _bunch(screens, _Source("sampled", 2))
    np.testing.assert_allclose(
        result.collected_photons_per_eV_per_pulse, direct.collected_photons_per_eV_per_pulse
    )
    assert captured["min_formation_lengths"] is None
    with pytest.raises(ValueError, match="formation_theta_max_rad"):
        runner.case_finite_screen_plane_band(
            {},
            {},
            [0.9, 1.1],
            source=_Source("sampled", 2),
            outer_radius_m=2e-6,
            aperture=patch,
            plane_z_m=_Z,
            min_formation_lengths=3,
            **_GRID,
        )


@pytest.mark.parametrize(
    "change, message",
    [({"window_rtol": bad}, "window_rtol") for bad in (0, -1, 1, np.inf, np.nan)]
    + [
        ({"source": _Source("sampled", 2)}, "realization"),
        ({"jones_sp": np.eye(2)}, "Jones"),
        ({"dy_m": 2e-7}, "square"),
        ({"method": "green"}, "only to the FFT"),
        ({"method": "green", "window_rtol": None, "jones_sp": np.eye(2)}, "Jones"),
        ({"method": "ray", "window_rtol": None}, "method"),
    ],
)
def test_runner_refuses_invalid_window_comparisons_before_transport(change, message):
    options = dict(
        source=_Source("realization", 2),
        outer_radius_m=2e-6,
        aperture=_aperture(),
        plane_z_m=_Z,
        window_rtol=0.03,
        **_GRID,
    )
    with pytest.raises(ValueError, match=message):
        runner.case_finite_screen_plane_band({}, {}, [0.9, 1.1], **(options | change))


_TOLERANCES = dict(pitch_rtol=0.03, energy_rtol=0.03)


def test_plane_convergence_separates_axes_and_keeps_largest_step(monkeypatch):
    """Known quadratic spectrum with a deliberately non-monotone pitch factor."""
    calls = []
    # Largest pitch step comes first, so checking only the last would pass.
    factor = {64: 1.0, 128: 1.10, 256: 1.11}

    def fake_band(case, transport, energies, **kwargs):
        calls.append((len(energies), kwargs))
        # photons * E = E^2 has an exact integral and quarter-step errors.
        return SimpleNamespace(
            collected_photons_per_eV_per_pulse=np.asarray(energies) * factor[kwargs["nx"]],
            configuration={"green_delay_spread_s": 0.0},
        )

    monkeypatch.setattr(runner, "case_finite_screen_plane_band", fake_band)
    result = runner.case_finite_screen_plane_convergence(
        {}, {}, [1.0, 2.0, 4.0], plane_z_m=_Z, **_GRID, **_TOLERANCES
    )
    exact = 21.0 * _E_CHARGE_C
    errors = np.array([joules for _, joules in result.energy_rows]) - exact
    np.testing.assert_allclose(errors[:-1] / errors[1:], 4.0, rtol=1e-10)
    assert [nodes for nodes, _ in result.energy_rows] == [3, 5, 9]
    first, second = (joules for _, joules in result.energy_rows[:2])
    assert result.energy_relative_change == pytest.approx((first - second) / first)
    np.testing.assert_allclose([dx for dx, _ in result.pitch_rows], [1e-7, 5e-8, 2.5e-8])
    assert result.pitch_pointwise_change == pytest.approx(0.10 / 1.10)
    assert not result.converged
    assert replace(result, pitch_rtol=0.10, energy_rtol=0.10).converged
    assert not replace(result, pitch_rtol=0.10, energy_rtol=0.01).converged
    # A single halving cannot establish convergence on the non-monotone axis.
    assert not replace(
        result, pitch_rtol=0.10, energy_rtol=0.10, pitch_rows=result.pitch_rows[:2]
    ).converged
    # One finest-energy band at base pitch supplies every energy level.
    assert len(calls) == 7
    assert all(n == 9 for n, _ in calls)
    assert result.detector_pointwise_change == 0
    assert result.source_pointwise_change == result.pitch_pointwise_change
    for _, kwargs in calls:
        assert kwargs["method"] == "green"
        assert kwargs["nx"] * kwargs["dx_m"] == pytest.approx(6.4e-6)
        assert kwargs["plane_z_m"] == _Z


@pytest.mark.parametrize(
    "change, message",
    [({name: bad}, name) for name in _TOLERANCES for bad in (0, 1, np.nan)]
    + [
        ({"refinements": 0}, "refinements"),
        ({"refinements": True}, "refinements"),
        ({"nx": 2048}, "4096"),
        ({"energy_eV": [1.0]}, "two nodes"),
    ],
)
def test_plane_convergence_refuses_invalid_controls_before_transport(change, message):
    options = dict(energy_eV=[0.9, 1.1], **_GRID, **_TOLERANCES) | change
    with pytest.raises(ValueError, match=message):
        runner.case_finite_screen_plane_convergence({}, {}, **options)


def _single_electron_options(monkeypatch):
    beta = np.sqrt(1 - (1 + 30.0 / 510.99895069) ** -2)
    screen = _screen(beta_z=-beta)
    monkeypatch.setattr(runner, "_case_screens", lambda *args, **kwargs: (screen,))
    return dict(
        source=_Source("realization", 1),
        outer_radius_m=2e-6,
        aperture=_aperture(),
        plane_z_m=_Z,
        xp=None,
    )


def test_window_check_passing_at_some_nodes_does_not_cover_the_band(monkeypatch):
    """A 51.2 um window passes 3% at three nodes and fails between them."""
    options = _single_electron_options(monkeypatch)
    grid = dict(nx=512, ny=512, dx_m=1e-7, dy_m=1e-7, window_rtol=0.03)
    runner.case_finite_screen_plane_band({}, {}, [0.8, 1.0, 1.2], **options, **grid)
    with pytest.raises(ValueError, match=r"FFT window error at 0\.9 eV"):
        runner.case_finite_screen_plane_band({}, {}, [0.8, 0.9, 1.0], **options, **grid)
    green = runner.case_finite_screen_plane_band(
        {}, {}, np.linspace(0.8, 1.2, 9), method="green", **options, **_GRID
    )
    photons = BACKEND.to_cpu(green.collected_photons_per_eV_per_pulse)
    assert green.self_photons_per_eV_per_electron is None
    # The non-periodic spectrum is smooth and falls monotonically.
    assert np.all(np.diff(photons) < 0)
    assert np.max(np.abs(np.diff(photons, 2))) < 0.01 * photons.max()


@pytest.mark.slow
def test_green_convergence_of_resolved_disc_depends_on_requested_tolerance(monkeypatch):
    # 200, 100 and 50 nm pixels over a fixed 6.4 um source extent.
    result = runner.case_finite_screen_plane_convergence(
        {},
        {},
        [0.8, 1.0, 1.2],
        nx=32,
        ny=32,
        dx_m=2e-7,
        dy_m=2e-7,
        pitch_rtol=0.2,
        energy_rtol=0.01,
        **_single_electron_options(monkeypatch),
    )
    assert result.converged
    assert 0 < result.energy_relative_change < 0.01
    # The electron core is not resolved by 200 nm pixels at a tighter request.
    assert not replace(result, pitch_rtol=result.pitch_pointwise_change / 2).converged
    # Successive pitch steps shrink as the electron core is resolved.
    steps = np.abs(np.diff([joules for _, joules in result.pitch_rows]))
    assert steps[1] < steps[0] / 5


def test_convergence_refuses_aliased_interference_between_electrons(monkeypatch):
    """Two electrons 82.71 fs apart: every nested node falls on a maximum."""
    options = _single_electron_options(monkeypatch)
    delay = 2 * np.pi * _HBAR_EV_S / 0.05  # 0.05 eV fringes, the finest spacing
    beta = np.sqrt(1 - (1 + 30.0 / 510.99895069) ** -2)
    one = PECCircularScreen(outer_radius_m=5e-7, beta_z=-beta)
    pair = (one, replace(one, arrival_time_s=delay))
    monkeypatch.setattr(runner, "_case_screens", lambda *args, **kwargs: pair)
    options |= dict(
        source=_Source("realization", 2),
        aperture=PlaneAcceptance("rectangle", width_m=6e-7, height_m=6e-7),
        nx=16,
        ny=16,
        dx_m=1e-7,
        dy_m=1e-7,
    )
    result = runner.case_finite_screen_plane_convergence(
        {}, {}, [0.8, 1.0, 1.2], pitch_rtol=0.99, energy_rtol=0.01, **options
    )
    energies = np.linspace(0.8, 1.2, 161)
    dense = runner.case_finite_screen_plane_band({}, {}, energies, method="green", **options)
    photons = BACKEND.to_cpu(dense.collected_photons_per_eV_per_pulse)
    resolved = np.trapezoid(photons * energies, energies) * _E_CHARGE_C
    # The refinement looks settled but the pulse energy is twice too large.
    assert result.energy_relative_change < 0.01
    assert result.energy_rows[-1][1] == pytest.approx(2 * resolved, rel=0.02)
    assert result.energy_phase_step_rad > 2 * np.pi
    assert not result.converged
    assert replace(result, energy_phase_step_rad=np.pi / 4).converged


def test_delay_spread_adds_arrival_range_and_intercept_travel_time():
    screens = (
        _screen(arrival_time_s=1e-15),
        _screen(electron_x_m=3e-7, arrival_time_s=-2e-15),
        _screen(electron_y_m=4e-7),
    )
    assert runner._delay_spread_s(screens) == pytest.approx(3e-15 + 5e-7 / 299792458.0)
    assert runner._delay_spread_s(screens[:1]) == 0


@pytest.mark.parametrize(
    "aperture",
    [
        PlaneAcceptance("rectangle", width_m=2e-6, height_m=5e-8),
        PlaneAcceptance("circle", radius_m=4e-8),
    ],
)
def test_green_collection_refuses_aperture_below_one_pixel(aperture):
    with pytest.raises(ValueError, match="narrower than one detector pixel"):
        collect_screen_green(_field(), plane_z_m=_Z, aperture=aperture, pitch_m=1e-7)


def test_pitch_errors_cannot_cancel_at_inserted_energy(monkeypatch):
    """Joint refinement and all original energy nodes give exact agreement."""

    def fake_band(case, transport, energies, **kwargs):
        source = kwargs["dx_m"]
        detector = kwargs.get("detector_pitch_m", source)
        values = np.ones_like(energies)
        values[energies == 1.25] *= source / detector
        return SimpleNamespace(
            collected_photons_per_eV_per_pulse=values,
            configuration={"green_delay_spread_s": 0.0},
        )

    monkeypatch.setattr(runner, "case_finite_screen_plane_band", fake_band)
    result = runner.case_finite_screen_plane_convergence({}, {}, [1.0, 2.0], **_GRID, **_TOLERANCES)
    assert not result.converged
    assert result.pitch_pointwise_change == 0
    assert result.source_pointwise_change == pytest.approx(0.5)
    assert result.detector_pointwise_change == pytest.approx(0.5)


def test_green_flux_can_stay_on_field_backend():
    field = circular_pec_transition_field(_ENERGY, _screen(), xp=BACKEND.xp, **_GRID)
    options = dict(plane_z_m=_Z, aperture=_aperture(), pitch_m=2e-7)
    host = collect_screen_green(field, **options)
    device = collect_screen_green(field, to_host=False, **options)
    for name in ("photons_per_eV", "spectral_energy_j_per_eV"):
        scalar = getattr(device, name)
        assert isinstance(scalar, BACKEND.array_type) and scalar.shape == ()
        assert isinstance(getattr(host, name), float)
        np.testing.assert_allclose(BACKEND.to_cpu(scalar), getattr(host, name), rtol=1e-12)


def test_one_annulus_can_alias_without_any_arrival_spread(monkeypatch):
    """Opposite rims interfere at an offset aperture even for one electron."""
    screen = _screen(inner_radius_m=1.7e-6, beta_z=-0.99999)
    monkeypatch.setattr(runner, "_case_screens", lambda *args, **kwargs: (screen,))
    options = dict(
        source=_Source("realization", 1),
        outer_radius_m=screen.outer_radius_m,
        inner_radius_m=screen.inner_radius_m,
        plane_z_m=4e-6,
        aperture=PlaneAcceptance("rectangle", width_m=1e-7, height_m=1e-7, center_x_m=6e-6),
        nx=48,
        ny=48,
        dx_m=1e-7,
        dy_m=1e-7,
    )
    # Deliberately loose spatial tolerance isolates the energy check on one mesh.
    result = runner.case_finite_screen_plane_convergence(
        {}, {}, [0.98, 2.54, 4.10], xp=None, pitch_rtol=0.15, energy_rtol=0.02, **options
    )
    energies = np.linspace(0.98, 4.10, 129)
    dense = runner.case_finite_screen_plane_band({}, {}, energies, method="green", **options)
    density = dense.collected_photons_per_eV_per_pulse * energies * _E_CHARGE_C
    reference = np.trapezoid(density, energies)
    # The active backend must reproduce the same aliased CPU integral.
    np.testing.assert_allclose(
        result.energy_rows[-1][1], np.trapezoid(density[::16], energies[::16]), rtol=1e-10, atol=0
    )
    assert abs(np.trapezoid(density[::2], energies[::2]) / reference - 1) < 0.01
    assert result.energy_rows[-1][1] / reference < 0.35
    assert result.energy_relative_change < 0.02
    assert replace(result, energy_phase_step_rad=0).converged
    assert not result.converged
    assert result.energy_phase_step_rad > 2 * np.pi


def test_green_delay_oblique_illumination_and_common_clock():
    # At large z the geometric delay vanishes. With beta=(0.3, 0, -0.4)
    # the projected phase length is 1.2 times the x displacement.
    aperture = PlaneAcceptance("circle", radius_m=1e-7)
    normal = _screen()
    tilted = _screen(beta_x=0.3, beta_z=-0.4, electron_x_m=1e-6)
    c = 299792458.0
    # The normal history arrives after the tilted history's latest sample.
    late = replace(normal, arrival_time_s=5e-6 / c)
    for offset in (0.0, 1e-12):
        screens = tuple(
            replace(s, arrival_time_s=s.arrival_time_s + offset) for s in (tilted, late)
        )
        spread = runner._green_delay_spread_s(screens, 1e6, aperture, 1e-7)
        assert spread * c == pytest.approx(5e-6 + 1.2 * 3e-6, rel=1e-10, abs=0)


def test_green_delay_inside_hole_includes_partial_detector_pixels():
    screen = _screen(inner_radius_m=1e-6)
    aperture = PlaneAcceptance("circle", radius_m=2e-7, center_x_m=-2e-7, center_y_m=3e-7)
    # With 200 nm pixels, the padded center is (−3,4) in units of 100 nm.
    # Adding the aperture radius gives 700 nm. Nearest metal is 300 nm away.
    spread = runner._green_delay_spread_s((screen,), 1e-6, aperture, 2e-7)
    path = np.hypot(1e-6, 2.7e-6) - np.hypot(1e-6, 3e-7)
    assert spread * 299792458.0 == pytest.approx(path, rel=1e-13, abs=0)


@pytest.mark.parametrize("budget", [-1, True, 1.5])
def test_screen_rejects_invalid_retry_budget(budget):
    with pytest.raises(ValueError, match="max_retries"):
        runner._validate_screen_request({"energy_model": "midpoint"}, {"max_retries": budget})


def test_screen_retry_refines_only_pitch_and_preserves_window(monkeypatch):
    # Coarse source values change by 50%, then stabilize. A constant
    # spectral density makes trapezoidal energy integration exact.
    def band(case, transport, energies, **grid):
        assert grid["nx"] * grid["dx_m"] == _GRID["nx"] * _GRID["dx_m"]
        assert grid["ny"] * grid["dy_m"] == _GRID["ny"] * _GRID["dy_m"]
        assert len(energies) == 9
        return SimpleNamespace(
            collected_photons_per_eV_per_pulse=np.full_like(energies, 1 if grid["nx"] == 64 else 2),
            configuration={"green_delay_spread_s": 0.0},
        )

    monkeypatch.setattr(runner, "case_finite_screen_plane_band", band)
    options = dict(energy_eV=[1.0, 1.5, 2.0], pitch_rtol=0.01, energy_rtol=0.001, **_GRID)
    with pytest.raises(ValueError, match="failed refinement"):
        runner._score_screen_request({}, {}, options)
    request = options | {"max_retries": 1}
    report = runner._score_screen_request({}, {}, request)
    assert request == options | {"max_retries": 1}
    assert report.pitch_rows[0][0] == _GRID["dx_m"] / 2
    assert report.band.configuration["refinement_retries"] == 1
    assert report.pitch_rtol == options["pitch_rtol"]
    assert report.converged


def _auto_options():
    return dict(
        auto_grid=True,
        source=_Source("realization", 1),
        energy_eV=[1.2, 1.28],
        outer_radius_m=22e-6,
        plane_z_m=250e-6,
        aperture=PlaneAcceptance("rectangle", width_m=2e-7, height_m=2e-7, center_x_m=2e-6),
        pitch_rtol=0.02,
        energy_rtol=0.001,
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"auto_grid": "true"}, "auto_grid"),
        ({"dx_m": 1e-7}, "auto_grid"),
        ({"energy_eV": [1.2, 1.1]}, "increasing"),
        ({"refinements": 1}, "refinements"),
        ({"plane_z_m": 0}, "plane_z_m"),
        ({"pitch_rtol": 0}, "pitch_rtol"),
    ],
)
def test_automatic_grid_rejects_invalid_inputs_before_transport(change, reason):
    with pytest.raises(ValueError, match=reason):
        runner._validate_screen_request({"energy_model": "midpoint"}, _auto_options() | change)


def test_automatic_grid_resolves_delay_and_preserves_requested_nodes(monkeypatch):
    # Interference peaks at intervals of 0.05 eV. The initial nodes are
    # all maxima, but the coarsest integration must resolve the fringes.
    delay = 2 * np.pi * _HBAR_EV_S / 0.05
    pair = (_screen(), _screen(arrival_time_s=delay))
    monkeypatch.setattr(runner, "_case_screens", lambda *args, **kwargs: pair)
    request = _auto_options() | dict(
        outer_radius_m=2e-6, source=_Source("realization", 2), energy_eV=[1.0, 1.05, 1.15]
    )

    # Isolate node planning from expensive Green sums. Two equal
    # monochromatic amplitudes give 2 + 2 cos(omega * delay).
    def band(case, transport, energies, **kwargs):
        return SimpleNamespace(
            energy_eV=energies,
            collected_photons_per_eV_per_pulse=2 + 2 * np.cos(energies * delay / _HBAR_EV_S),
            configuration={"green_delay_spread_s": delay},
        )

    monkeypatch.setattr(runner, "case_finite_screen_plane_band", band)
    report = runner._score_screen_request({}, {}, request)
    energies = BACKEND.to_cpu(report.band.energy_eV)
    assert report.converged
    # The cosine integrates to zero over three periods, even weighted by E.
    assert report.energy_rows[-1][1] == pytest.approx((1.15**2 - 1) * _E_CHARGE_C, rel=1e-12, abs=0)
    assert report.energy_phase_step_rad * 4 <= np.pi / 4
    assert np.isin(request["energy_eV"], energies[::4]).all()
    assert report.band.configuration["auto_grid"]["requested_energy_eV"] == request["energy_eV"]
    assert "nx" not in request


@pytest.mark.parametrize("axis", ["source", "detector", "energy"])
def test_automatic_grid_bounds_work_before_field_allocation(monkeypatch, axis):
    request = _auto_options()
    screen = PECCircularScreen(outer_radius_m=request["outer_radius_m"])
    screens = (screen,)
    if axis == "source":
        request["plane_z_m"] = 1e-11
    if axis == "detector":
        request["aperture"] = replace(request["aperture"], center_x_m=1.0)
    if axis == "energy":
        screens = (screen, replace(screen, arrival_time_s=1e-6))
        request["source"] = _Source("realization", 2)
    monkeypatch.setattr(runner, "_case_screens", lambda *args, **kwargs: screens)
    monkeypatch.setattr(runner, "_green_flux", lambda *args: pytest.fail("allocated field"))
    with pytest.raises(ValueError, match=axis):
        runner._score_screen_request({}, {}, request)


def test_automatic_mesh_respects_intercepts_and_core_scale():
    aperture = PlaneAcceptance("circle", radius_m=1e-6)
    disc = _screen()
    edge = replace(disc, electron_x_m=1.9e-6)
    # The furthest electron leaves only 100 nm to the rim.
    assert runner._initial_pitch((disc, edge), 1.0, 1e-3, aperture) <= 1e-7 / 9
    annulus = replace(edge, inner_radius_m=1.96e-6)
    assert runner._initial_pitch((annulus,), 1.0, 1e-3, aperture) <= 4e-8 / 5
    with pytest.raises(ValueError, match="inside the metal"):
        runner._initial_pitch((replace(disc, electron_x_m=2e-6),), 1.0, 1e-3, aperture)
    slow = replace(disc, beta_z=-0.05)
    pitch = runner._initial_pitch((disc, slow), 1.0, 1e-3, aperture)
    assert pitch < 2.1e-8
    circular_pec_transition_field(
        1.0, slow, nx=224, ny=224, dx_m=pitch, dy_m=pitch, subpixel_core=True
    )
