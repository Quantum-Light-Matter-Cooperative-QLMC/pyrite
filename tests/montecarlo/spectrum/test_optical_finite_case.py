"""Real Case transport to the opt-in PEC diagnostic and pulse channel (#616/#617).

These are plumbing/normalization checks, not a material or experimental anchor.
Validation: optical-finite-boundary-field, optical-instrument-observable
"""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite._backend import BACKEND
from pyrite.config import FixedSampling, RadiationNumerics
from pyrite.detectors import EnergyBins
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.finite_screen_emission import (
    case_finite_screen_band,
    case_finite_screen_plane_band,
    case_finite_screen_plane_convergence,
    case_finite_screen_realization_field,
)
from pyrite.montecarlo.spectrum.optical_finite_collection import (
    PlaneAcceptance,
    collect_screen_field,
    collect_screen_green,
)
from pyrite.montecarlo.spectrum.optical_finite_screen import (
    PECCircularScreen,
    circular_pec_transition_field,
    spectral_energy_per_eV,
)
from pyrite.montecarlo.spectrum.optical_transition import OpticalBunchSource
from pyrite.montecarlo.spectrum.transition_radiation_crossings import boundary_crossings

_CHARGE_C = 1.602176634e-19
_ENERGY = np.array([0.8, 1.0, 1.2])
_GRID = dict(nx=64, ny=64, dx_m=0.1e-6, dy_m=0.1e-6)
_HOLE_GRID = dict(nx=64, ny=64, dx_m=2.5e-8, dy_m=2.5e-8)
_RADIUS_M = 2e-6

# Includes real transport and first-use table/kernel setup (>5 s cold).
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def scene_inputs():
    # Preserve the CUDA validation fixture. On CPU, three scored primaries
    # still distinguish field addition (N), flux (N²) and the larger CXR
    # population because the point bunch has identical launch states.
    if BACKEND.name != "cpu":
        return _scene_inputs(30.0)
    return _scene_inputs(30.0, cxr=5, brem=3)


def _scene_inputs(energy_keV, *, cxr=12, brem=8):
    # Ne > Ne_brem exercises selection of scored primaries from real segments.
    # No planar TR is scored; the separately specified PEC is a diagnostic.
    scene = pr.Scene(
        pr.Beam(
            energy_keV=energy_keV,
            transverse=pr.beams.PointSpot(),
            longitudinal=pr.beams.PointBunch(),
        ),
        pr.geometry.Slab(
            "hopg",
            thickness_ang=1e4,
            tilt_deg=0.0,
            footprint=pr.geometry.Footprint(5.0, 5.0),
            allow_normal_incidence=True,
        ),
        pr.Detector(),
        physics=pr.Physics(
            transition_radiation="history",
            radiative_model="uncoupled",
            bremsstrahlung_model="eedl",
        ),
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=cxr, brem_histories=brem),
        radiation=RadiationNumerics(
            energy_bins=EnergyBins(
                cxr=np.linspace(150.0, 1500.0, 28), brem=np.array([500.0, 5000.0])
            )
        ),
    )
    return scene, replace(numerics, seed=11)


@pytest.fixture(scope="module")
def transported(scene_inputs):
    scene, numerics = scene_inputs
    case = api.build_case(scene, numerics)
    transport = runner._transport_case(case)
    crossings = boundary_crossings(transport["segs"], [(0, case.thickness_ang, case.composition)])
    entry = (crossings.layer_before == -1) & (crossings.layer_after == 0)
    np.testing.assert_allclose(crossings.kinetic_energy_keV[entry], 30.0)
    np.testing.assert_allclose(crossings.position_ang[entry, :2], 0.0, atol=1e-8)
    count = int(transport["Ne_brem"])
    assert count == case.Ne_brem
    assert (case.Ne, count) == ((5, 3) if BACKEND.name == "cpu" else (12, 8))
    source = OpticalBunchSource.realization(
        count * _CHARGE_C * 1e12, "seed 11, point bunch of transported physical electrons"
    )
    return case, transport, source


def _single(energy):
    # Independent launch-state expectation: 30 keV, on axis, t=0. No crossing
    # converter is shared with the result under test.
    beta = np.sqrt(1 - (1 + 30.0 / 510.99895069) ** -2)
    screen = PECCircularScreen(outer_radius_m=_RADIUS_M, beta_z=-beta)
    return circular_pec_transition_field(energy, screen, **_GRID)


def test_real_transport_preserves_entrance_fields_and_population(transported):
    case, transport, source = transported
    count = transport["Ne_brem"]
    field = case_finite_screen_realization_field(
        case, transport, 1.0, source=source, outer_radius_m=_RADIUS_M, **_GRID
    )
    # Shared mesh, float64/complex128: allow summation/FFT roundoff only.
    # The absolute floor handles vanishing field components, not model error.
    np.testing.assert_allclose(
        field.electric_xy_v_s_m,
        count * _single(1.0).electric_xy_v_s_m,
        rtol=1e-12,
        atol=1e-30,
    )
    band = case_finite_screen_band(
        case,
        transport,
        _ENERGY,
        source=source,
        outer_radius_m=_RADIUS_M,
        theta_max_rad=np.pi / 2,
        **_GRID,
    )
    expected = np.array([spectral_energy_per_eV(_single(e)) / (e * _CHARGE_C) for e in _ENERGY])
    np.testing.assert_allclose(
        band.collected_photons_per_eV_per_pulse, count**2 * expected, rtol=1e-12
    )


def test_real_transport_plane_collection_to_pulse_voltage(transported):
    case, transport, source = transported
    aperture = PlaneAcceptance("rectangle", width_m=2e-6, height_m=2e-6)
    band = case_finite_screen_plane_band(
        case,
        transport,
        _ENERGY,
        source=source,
        outer_radius_m=_RADIUS_M,
        plane_z_m=0.5e-6,
        aperture=aperture,
        **_GRID,
    )
    single = np.array(
        [
            collect_screen_field(_single(e), plane_z_m=0.5e-6, aperture=aperture).photons_per_eV
            for e in _ENERGY
        ]
    )
    expected = transport["Ne_brem"] ** 2 * single
    np.testing.assert_allclose(band.collected_photons_per_eV_per_pulse, expected, rtol=1e-12)
    detector = CalibratedPulseEnergyDetector(
        _ENERGY, np.full(3, 0.25), 1e9, "synthetic constant absorptance; plumbing only"
    )
    reading = band.detect(detector, repetition_hz=1e3)
    joules = np.trapezoid(expected * _ENERGY, _ENERGY) * _CHARGE_C
    assert joules > 0
    assert reading.incident_joule_per_pulse == pytest.approx(joules, rel=1e-12)
    assert reading.expected_voltage_v == pytest.approx(joules * 0.25e9, rel=1e-12)
    assert reading.average_incident_power_w == pytest.approx(joules * 1e3, rel=1e-12)
    assert reading.response_sha256 == detector.response_sha256


def test_real_transport_formation_guard_refuses_short_straight_runs(transported):
    case, transport, source = transported
    with pytest.raises(ValueError, match="formation-scale"):
        case_finite_screen_band(
            case,
            transport,
            _ENERGY,
            source=source,
            outer_radius_m=_RADIUS_M,
            theta_max_rad=0.8,
            min_formation_lengths=1e6,
            **_GRID,
        )


def test_transported_window_check_rejects_fft_images(transported):
    case, transport, source = transported
    options = dict(
        source=source,
        outer_radius_m=_RADIUS_M,
        aperture=PlaneAcceptance("rectangle", width_m=2e-6, height_m=2e-6),
        plane_z_m=0.5e-6,
        dx_m=1e-7,
        dy_m=1e-7,
        xp=None,
        window_rtol=0.03,
    )
    # Same 30 keV histories and 100 nm pixels. Change only the FFT window.
    with pytest.raises(ValueError, match=r"FFT window.*0\.8 eV"):
        case_finite_screen_plane_band(case, transport, _ENERGY, nx=64, ny=64, **options)
    band = case_finite_screen_plane_band(case, transport, _ENERGY, nx=512, ny=512, **options)
    assert isinstance(band.collected_photons_per_eV_per_pulse, BACKEND.array_type)
    if BACKEND.name != "cpu":
        host = case_finite_screen_plane_band(
            case, transport, _ENERGY, nx=512, ny=512, **(options | {"xp": np})
        )
        np.testing.assert_allclose(
            BACKEND.to_cpu(band.collected_photons_per_eV_per_pulse),
            host.collected_photons_per_eV_per_pulse,
            rtol=1e-10,
        )
    check = band.configuration["window_check"]
    assert check["rtol"] == 0.03
    assert len(check["relative_errors"]) == len(_ENERGY)
    assert 0 < max(check["relative_errors"]) <= check["rtol"]
    # Independent one-electron Green sum with physical population squared.
    expected = [
        transport["Ne_brem"] ** 2
        * collect_screen_green(
            _single(e),
            plane_z_m=options["plane_z_m"],
            aperture=options["aperture"],
            pitch_m=1e-7,
            max_interactions=65536,
        ).photons_per_eV
        for e in _ENERGY
    ]
    actual = BACKEND.to_cpu(band.collected_photons_per_eV_per_pulse)
    np.testing.assert_allclose(actual, expected, rtol=options["window_rtol"])
    np.testing.assert_allclose(check["relative_errors"], abs(actual / expected - 1), atol=1e-11)


def test_transported_green_convergence_scores_the_same_histories(transported):
    case, transport, source = transported
    aperture = PlaneAcceptance("rectangle", width_m=2e-6, height_m=2e-6)
    result = case_finite_screen_plane_convergence(
        case,
        transport,
        _ENERGY,
        source=source,
        outer_radius_m=_RADIUS_M,
        aperture=aperture,
        plane_z_m=0.5e-6,
        nx=32,
        ny=32,
        dx_m=2e-7,
        dy_m=2e-7,
        xp=None,
        pitch_rtol=0.5,
        energy_rtol=0.01,
        refinements=1,
    )
    # Independent one-electron reference at each pitch, population squared.
    beta = np.sqrt(1 - (1 + 30.0 / 510.99895069) ** -2)
    screen = PECCircularScreen(outer_radius_m=_RADIUS_M, beta_z=-beta)
    for (dx_m, joules), nx in zip(result.pitch_rows, (32, 64), strict=True):
        photons = [
            collect_screen_green(
                circular_pec_transition_field(e, screen, nx=nx, ny=nx, dx_m=dx_m, dy_m=dx_m),
                plane_z_m=0.5e-6,
                aperture=aperture,
                pitch_m=dx_m,
            ).photons_per_eV
            for e in _ENERGY
        ]
        expected = transport["Ne_brem"] ** 2 * np.trapezoid(photons * _ENERGY, _ENERGY) * _CHARGE_C
        assert joules == pytest.approx(expected, rel=1e-10)
    assert isinstance(result.band.collected_photons_per_eV_per_pulse, BACKEND.array_type)
    assert [nodes for nodes, _ in result.energy_rows] == [3, 5]
    assert result.energy_rows[0][1] == pytest.approx(result.pitch_rows[0][1], rel=1e-12)
    assert not result.converged  # one halving is not enough evidence


def test_transported_subpixel_flux_matches_resolved_point_source(transported):
    case, transport, source = transported
    aperture = PlaneAcceptance("rectangle", width_m=4e-7, height_m=4e-7)
    options = dict(
        source=source,
        outer_radius_m=_RADIUS_M,
        aperture=aperture,
        plane_z_m=5e-7,
        centre_xy_ang=(-500.0, 500.0),
        subpixel_core=True,
        **_GRID,
    )
    with pytest.raises(ValueError, match="requires method"):
        case_finite_screen_plane_band(case, transport, _ENERGY, **options)
    band = case_finite_screen_plane_band(
        case, transport, _ENERGY, method="green", xp=None, **options
    )
    assert band.configuration["sampling"]["source_core"] == "polar-lagrange-v1"
    # The 50 nm intercept hits a coarse node but lies between fine nodes.
    # Hold detector sampling fixed to isolate source error in both E and H.
    beta = np.sqrt(1 - (1 + 30.0 / 510.99895069) ** -2)
    screen = PECCircularScreen(_RADIUS_M, beta_z=-beta, electron_x_m=5e-8, electron_y_m=5e-8)
    fine = circular_pec_transition_field(1.0, screen, nx=512, ny=512, dx_m=1e-8, dy_m=1e-8)
    expected = (
        collect_screen_green(
            fine, plane_z_m=5e-7, aperture=aperture, pitch_m=1e-7, max_interactions=65536
        ).photons_per_eV
        * transport["Ne_brem"] ** 2
    )
    photons = BACKEND.to_cpu(band.collected_photons_per_eV_per_pulse)
    assert photons[1] == pytest.approx(expected, rel=0.02, abs=0)
    if BACKEND.name != "cpu":
        host = case_finite_screen_plane_band(case, transport, _ENERGY, method="green", **options)
        np.testing.assert_allclose(photons, host.collected_photons_per_eV_per_pulse, rtol=1e-10)


def test_run_case_collects_separate_converged_pec_band(transported):
    case, transport, source = transported
    options = dict(
        source=source,
        energy_eV=_ENERGY,
        outer_radius_m=_RADIUS_M,
        plane_z_m=5e-7,
        aperture=PlaneAcceptance("rectangle", width_m=4e-7, height_m=4e-7),
        centre_xy_ang=(-500.0, 500.0),
        pitch_rtol=0.05,
        energy_rtol=0.01,
        **_GRID,
    )
    with pytest.raises(ValueError, match="transition_radiation"):
        runner.run_case(case, finite_screen=options)
    plain = dict(case)
    del plain["transition_radiation"]
    (out,) = runner.run_cases([plain], finite_screens=[options], progress=False)
    check = out["finite_screen"]
    assert check.converged
    assert "spec_transition" not in out
    assert check.band.configuration["sampling"]["source_core"] == "polar-lagrange-v1"
    assert check.band.energy_eV.size == 9
    assert isinstance(check.band.collected_photons_per_eV_per_pulse, BACKEND.array_type)
    assert np.all(BACKEND.to_cpu(check.band.collected_photons_per_eV_per_pulse) > 0)

    if BACKEND.name != "cpu":
        host = case_finite_screen_plane_convergence(plain, transport, subpixel_core=True, **options)
        assert host.converged
        np.testing.assert_allclose(check.energy_rows, host.energy_rows, rtol=1e-10)
        np.testing.assert_allclose(check.pitch_rows, host.pitch_rows, rtol=1e-10)
        np.testing.assert_allclose(
            BACKEND.to_cpu(check.band.collected_photons_per_eV_per_pulse),
            host.band.collected_photons_per_eV_per_pulse,
            rtol=1e-10,
        )
    with pytest.raises(ValueError, match="failed refinement"):
        runner.run_case(plain, finite_screen=options | {"pitch_rtol": 1e-12, "refinements": 1})


def _hole_options(source):
    # Synthetic quadrature/parity fixture. The small hole does not qualify
    # the physical-optics approximation at these wavelengths.
    return dict(
        source=source,
        energy_eV=[0.95, 1.0, 1.05],
        outer_radius_m=6e-7,
        inner_radius_m=1.5e-7,
        upstream_gap_ang=1e5,
        plane_z_m=5e-7,
        aperture=PlaneAcceptance("rectangle", width_m=1e-7, height_m=1e-7, center_x_m=2e-7),
        pitch_rtol=0.02,
        energy_rtol=0.001,
        **_HOLE_GRID,
    )


@pytest.fixture(scope="module")
def hole_reference(transported):
    # Both entry points replay identical launch snapshots on the host. Share
    # only that read-only reference, once per initial energy grid per worker.
    case, transport, source = transported
    plain = dict(case)
    del plain["transition_radiation"]
    snapshots = {k: v for k, v in transport["segs"].items() if k.startswith("initial_")}
    replay = dict(Ne_brem=transport["Ne_brem"], segs=snapshots)

    @cache
    def reference(automatic):
        options = _hole_options(source)
        if automatic:
            options["energy_eV"] = np.linspace(0.95, 1.05, 5)
        return case_finite_screen_plane_convergence(plain, replay, **options)

    return plain, reference


@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_run_case_through_hole_from_launch_snapshots(transported, hole_reference, automatic):
    _, transport, source = transported
    plain, reference = hole_reference
    request = _hole_options(source)
    if automatic:
        request["auto_grid"] = True
        for name in _HOLE_GRID:
            del request[name]
    (out,) = runner.run_cases([plain.copy()], finite_screens=[request], progress=False)
    check = out["finite_screen"]
    assert check.converged
    assert check.band.configuration["screen"]["upstream_gap_ang"] == 1e5
    photons = check.band.collected_photons_per_eV_per_pulse
    assert isinstance(photons, BACKEND.array_type)
    # Replay with no material rows at all. This also compares CPU to the
    # active device on every refined energy node.
    host = reference(automatic)
    assert host.converged
    np.testing.assert_allclose(check.energy_rows, host.energy_rows, rtol=1e-10)
    np.testing.assert_allclose(check.pitch_rows, host.pitch_rows, rtol=1e-10)
    np.testing.assert_allclose(
        BACKEND.to_cpu(photons), host.band.collected_photons_per_eV_per_pulse, rtol=1e-10
    )
    # A common vacuum flight time cancels from the flux of identical
    # primaries. Compare to a single standalone annulus at the central node.
    screen = PECCircularScreen(
        outer_radius_m=6e-7,
        inner_radius_m=1.5e-7,
        beta_z=-np.sqrt(1 - (1 + 30 / 510.99895069) ** -2),
    )
    single = collect_screen_green(
        circular_pec_transition_field(1.0, screen, **_HOLE_GRID),
        plane_z_m=5e-7,
        aperture=request["aperture"],
        pitch_m=_HOLE_GRID["dx_m"],
    )
    assert single.photons_per_eV > 0
    assert float(photons[len(photons) // 2]) == pytest.approx(
        transport["Ne_brem"] ** 2 * single.photons_per_eV, rel=1e-10, abs=0
    )


@pytest.mark.parametrize("hole", [False, True], ids=["disc", "hole"])
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_simulate_dispatches_converged_screen(
    scene_inputs, transported, hole_reference, hole, automatic
):
    scene, numerics = scene_inputs
    _, transport, source = transported
    physics = replace(scene.physics, transition_radiation="none")
    if hole:
        options = _hole_options(source)
    else:
        # The two endpoints alone leave > pi/4 per refined interval.
        options = dict(
            source=source,
            energy_eV=[0.8, 1.2],
            outer_radius_m=_RADIUS_M,
            plane_z_m=5e-7,
            aperture=PlaneAcceptance("rectangle", width_m=4e-7, height_m=4e-7),
            centre_xy_ang=(-500.0, 500.0),
            pitch_rtol=0.05,
            energy_rtol=0.01,
            **_GRID,
        )
    plain = pr.simulate(scene, numerics=numerics, physics=physics)
    assert plain.finite_screen is None
    request = options | {"max_retries": 1}
    if automatic:
        for name in _GRID:
            del request[name]
        request["auto_grid"] = True
    result = pr.simulate(scene, numerics=numerics, physics=physics, finite_screen=request)
    assert result.transition is None
    assert result.provenance["identity_digest"] == plain.provenance["identity_digest"]
    np.testing.assert_array_equal(result.brem.density, plain.brem.density)
    np.testing.assert_array_equal(result.cxr.incoherent.density, plain.cxr.incoherent.density)
    check = result.finite_screen
    assert check.converged
    assert check.band.configuration["screen"]["outer_radius_m"] == options["outer_radius_m"]
    assert check.band.configuration["refinement_retries"] == int(not hole and not automatic)
    if automatic:
        plan = check.band.configuration["auto_grid"]
        assert plan["requested_energy_eV"] == request["energy_eV"]
        assert plan["initial_pitch_m"] == options["dx_m"]
    if hole:
        expected_case, reference = hole_reference
        np.testing.assert_equal(dict(plain.case), expected_case)
        host = reference(automatic)
    else:
        # Manually replay on a wider source window at the same pitch.
        options["energy_eV"] = np.linspace(0.8, 1.2, 9) if automatic else _ENERGY
        host = case_finite_screen_plane_convergence(
            plain.case, transport, subpixel_core=True, **options
        )
    assert host.converged
    photons = check.band.collected_photons_per_eV_per_pulse
    assert isinstance(photons, BACKEND.array_type)
    # Same Green sums as the runner fixtures. Allow FP64 roundoff well
    # below even the smallest admitted change in the band integral.
    np.testing.assert_allclose(check.energy_rows, host.energy_rows, rtol=1e-10)
    np.testing.assert_allclose(check.pitch_rows, host.pitch_rows, rtol=1e-10)
    np.testing.assert_allclose(
        BACKEND.to_cpu(photons), host.band.collected_photons_per_eV_per_pulse, rtol=1e-10
    )


@pytest.mark.skipif(BACKEND.name != "cuda", reason="requires CPU/CUDA field comparison")
@pytest.mark.parametrize("hole", [True, False], ids=["annulus", "disc"])
def test_automatic_screen_cuda_parity(monkeypatch, hole):
    """10 MeV numerical parity at all 17 energies and seven pitch combinations."""
    from pyrite.montecarlo.spectrum import optical_finite_collection as collection

    scene, numerics = _scene_inputs(10000.0)
    case = api.build_case(scene, numerics)
    transport = runner._transport_case(case)
    options = dict(
        source=OpticalBunchSource.realization(8 * _CHARGE_C * 1e12, "eight physical electrons"),
        outer_radius_m=22e-6,
        plane_z_m=250e-6,
        aperture=PlaneAcceptance("rectangle", width_m=2e-7, height_m=2e-7, center_x_m=2e-6),
        pitch_rtol=0.02,
        energy_rtol=0.001,
    )
    if hole:
        options.update(inner_radius_m=11e-6, upstream_gap_ang=1e7)
        snapshots = {k: v for k, v in transport["segs"].items() if k.startswith("initial_")}
        transport = dict(Ne_brem=8, segs=snapshots)

    # Capture the CPU reference before dispatch. Retain the source only
    # at base pitch to bound memory. Match detector points, not call order.
    original = collection._green_fields
    reference = {}
    errors = []

    def compare(field, points, max_interactions):
        e, h = original(field, points, max_interactions)
        source = field.electric_xy_v_s_m
        key = (field.energy_eV, field.dx_m, points.tobytes())
        if isinstance(source, np.ndarray):
            assert key not in reference
            reference[key] = (source if field.dx_m == 2e-7 else None, e, h)
        else:
            row = []
            for actual, expected in zip((source, e, h), reference.pop(key), strict=True):
                if expected is None:
                    row.append(0.0)
                    continue
                # Peak scaling tolerates vector nulls. FP64 summation
                # error must be negligible beside the 0.1% band tolerance.
                scale = np.max(np.abs(expected))
                assert scale > 0
                error = np.max(np.abs(BACKEND.to_cpu(actual) - expected)) / scale
                assert error < 1e-10
                row.append(error)
            errors.append(row)
        return e, h

    monkeypatch.setattr(collection, "_green_fields", compare)
    plain = dict(case)
    del plain["transition_radiation"]
    host = case_finite_screen_plane_convergence(
        plain,
        transport,
        [1.2, 1.22, 1.24, 1.26, 1.28],
        subpixel_core=not hole,
        nx=222,
        ny=222,
        dx_m=2e-7,
        dy_m=2e-7,
        **options,
    )
    assert host.converged
    result = pr.simulate(
        scene,
        numerics=numerics,
        physics=replace(scene.physics, transition_radiation="none"),
        finite_screen=dict(auto_grid=True, energy_eV=[1.2, 1.28], **options),
    )
    check = result.finite_screen
    assert check.converged
    assert not reference and len(errors) == 119
    photons = check.band.collected_photons_per_eV_per_pulse
    assert isinstance(photons, BACKEND.array_type)
    values = BACKEND.to_cpu(photons)
    expected = host.band.collected_photons_per_eV_per_pulse
    assert np.all(values > 0)
    np.testing.assert_allclose(values, expected, rtol=1e-10)
    np.testing.assert_allclose(check.pitch_rows, host.pitch_rows, rtol=1e-10)
    np.testing.assert_allclose(check.energy_rows, host.energy_rows, rtol=1e-10)
    print("grid", check.band.configuration["auto_grid"], "phase", check.energy_phase_step_rad)
    print(
        "changes",
        check.source_pointwise_change,
        check.detector_pointwise_change,
        check.pitch_pointwise_change,
        check.energy_relative_change,
    )
    print("J/pulse", check.pitch_rows, check.energy_rows)
    print("max relative flux error", np.max(np.abs(values / expected - 1)))
    print("peak-scaled source, detector E and H errors", np.max(errors, axis=0))
