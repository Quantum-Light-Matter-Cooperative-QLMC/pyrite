"""Complex spectral finite-plane field to calibrated MPI polarization input."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS
from pyrite.detectors.optical_detector_schema import OpticalDetectorCalibration
from pyrite.detectors.optical_elements import CalibratedJonesElement, apply_optical_elements
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.detectors.optical_interferometer import (
    IdealMartinPuplett,
    load_optical_interferogram,
    polarized_interferogram,
)
from pyrite.montecarlo.spectrum.optical_finite_collection import (
    PlaneAcceptance,
    collect_screen_field,
)
from pyrite.montecarlo.spectrum.optical_finite_screen import ScreenSpectralField
from pyrite.montecarlo.spectrum.optical_interferometer_handoff import coherency_from_screen_fields

DX = 0.25e-6
N = 128


def _beam(energy, *, x=1.0, y=1.0, phase=0.0, rapidly_varying=False):
    coords = (np.arange(N) - (N - 1) / 2) * DX
    X, Y = np.meshgrid(coords, coords)
    envelope = np.exp(-(X * X + Y * Y) / (2 * (5e-6) ** 2))
    if rapidly_varying:
        envelope *= (-1.0) ** np.arange(N)[None, :]
    fields = np.stack([x * envelope, y * envelope * np.exp(1j * phase)]).astype(complex) * 1e-16
    return ScreenSpectralField(energy, DX, DX, fields)


def _coh(fields, **kw):
    return coherency_from_screen_fields(
        fields,
        plane_z_m=1.2e-6,
        provenance="synthetic Gaussian complex E fields, known phase",
        **kw,
    )


def test_paraxial_handoff_preserves_polarization_phase_and_photon_density():
    fields = [_beam(0.9, phase=np.pi / 3), _beam(1.1, phase=np.pi / 3)]
    result = _coh(fields)
    j = result.photons_per_eV_per_pulse
    assert j.shape == (2, 2, 2)
    np.testing.assert_allclose(j[:, 0, 0].real, j[:, 1, 1].real, rtol=1e-12)
    np.testing.assert_allclose(j[:, 0, 1] / j[:, 0, 0], np.exp(-1j * np.pi / 3), rtol=1e-12)
    for i, f in enumerate(fields):
        ref = collect_screen_field(f, plane_z_m=1.2e-6)
        np.testing.assert_allclose(
            result.total_photons_per_eV_per_pulse[i], ref.photons_per_eV, rtol=0.03
        )


def test_derived_coherency_drives_calibrated_interferometer():
    fields = [_beam(0.8, x=1, y=1), _beam(1.2, x=1, y=1)]
    source = _coh(fields)
    detector = CalibratedPulseEnergyDetector(
        np.array([0.5, 1.5]), np.array([0.5, 0.5]), 1e12, "synthetic detector"
    )
    scan = polarized_interferogram(
        source,
        [0, 1e-6],
        instrument=IdealMartinPuplett("synthetic MPI"),
        detectors=(detector, detector),
    )
    np.testing.assert_allclose(
        scan.incident_joule_per_pulse_ports.sum(axis=1),
        np.trapezoid(source.total_photons_per_eV_per_pulse * source.energy_eV, source.energy_eV)
        * 1.602176634e-19,
        rtol=1e-13,
    )
    assert scan.incident_joule_per_pulse_ports[0, 0] > 0
    np.testing.assert_allclose(scan.incident_joule_per_pulse_ports[0, 1], 0.0, atol=1e-25)


def test_rectangular_detector_plane_aperture_can_handoff():
    plane = PlaneAcceptance("rectangle", width_m=12e-6, height_m=12e-6)
    source = _coh([_beam(0.8), _beam(1.2)], aperture=plane)
    assert np.all(source.total_photons_per_eV_per_pulse > 0)


def test_refuse_nonparaxial_source_and_intensity_only():
    with pytest.raises(ValueError, match="nonparaxial/evanescent"):
        _coh([_beam(0.8, rapidly_varying=True), _beam(1.2, rapidly_varying=True)])
    with pytest.raises(TypeError, match="complex ScreenSpectralField"):
        _coh([np.ones(10), np.ones(10)])
    with pytest.raises(ValueError, match="increasing"):
        _coh([_beam(1.2), _beam(0.8)])
    with pytest.raises(ValueError, match="downstream"):
        coherency_from_screen_fields(
            [_beam(0.8), _beam(1.2)], plane_z_m=0.0, provenance="synthetic"
        )


def test_limited_angular_and_flux_error_settings_are_explicit():
    with pytest.raises(ValueError, match="max_angle_rad"):
        _coh([_beam(0.8), _beam(1.2)], max_angle_rad=np.pi)
    with pytest.raises(ValueError, match="max_flux_relative_error"):
        _coh([_beam(0.8), _beam(1.2)], max_flux_relative_error=0)


def test_aperture_refinement_converges_in_calibrated_port_voltages():
    # Two opposite transverse modes have equal kz, so propagation adds only
    # a common phase. The retarder maps (1, i) onto the 45-degree input grid.
    length = 32e-6
    amplitude = 1e-16
    energies = np.array([0.8, 1.2])
    aperture = PlaneAcceptance("rectangle", width_m=length / 4, height_m=length / 2)
    element = CalibratedJonesElement(
        "lossy retarder", energies, np.stack([np.diag([0.5, -0.5j])] * 2), 0.06, "synthetic"
    )
    calibration = OpticalDetectorCalibration(
        "energy_channel",
        "synthetic absorber",
        energies,
        [0.4, 0.4],
        {"pulse_gain_v_per_j": 1e12, "time_constant_s": 1e-3},
    )
    detector = calibration.build().detector
    # Integral of cos²(2πx/L) over the rectangle, two field components,
    # 1/4 intensity transmission, flat spectral energy density in J/eV.
    area = length**2 * (1 / 8 + 1 / (4 * np.pi)) / 2
    joules = 2 * amplitude**2 * area * 0.25 * (energies[1] - energies[0])
    joules /= np.pi * 6.582119569e-16 * 376.730313412
    expected_v = joules * 0.4 * 1e12

    def scan_volts(n, xp):
        dx = length / n
        x = (np.arange(n) - (n - 1) / 2) * dx
        ex = amplitude * np.broadcast_to(np.cos(2 * np.pi * x / length), (n, n))
        field = xp.asarray(np.stack([ex, 1j * ex]))
        fields = [ScreenSpectralField(e, dx, dx, field) for e in energies]
        source = _coh(fields, aperture=aperture, max_angle_rad=0.05)
        filtered = apply_optical_elements(source, [element], collection_half_angle_rad=0.05)
        scan = polarized_interferogram(
            filtered,
            [0, 0.15e-6],
            instrument=IdealMartinPuplett("synthetic MPI"),
            detectors=(detector, detector),
        )
        assert element.response_sha256 in scan.metadata["source_provenance"]
        assert scan.metadata["detector_response_sha256"] == [detector.response_sha256] * 2
        assert isinstance(scan.reported_voltage_v_ports, xp.ndarray)
        return scan.reported_voltage_v_ports

    errors = []
    for n in (32, 64, 128):
        volts = scan_volts(n, np)
        if BACKEND.name in CUPY_BACKENDS:
            device = BACKEND.to_cpu(scan_volts(n, BACKEND.xp))
            # FP64 FFT and reduction ordering, well below the mesh error.
            np.testing.assert_allclose(device, volts, rtol=1e-11, atol=1e-12 * expected_v)
        assert volts[0, 1] < expected_v * 1e-13
        assert np.all(volts[1] > 0)
        errors.append(np.max(np.abs(volts.sum(axis=1) / expected_v - 1)))
    # Composite midpoint integration is second order. The cosine term's
    # relative error is (2π/n)/sin(2π/n) - 1, weighted by 2/(π+2).
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.01)
    assert errors[-1] < 1.6e-4


def test_saved_scan_distinguishes_acceptance_even_for_identical_spectra(tmp_path):
    fields = [_beam(0.9), _beam(1.1)]
    aperture = PlaneAcceptance("circle", radius_m=np.float32(7e-6), center_x_m=1e-6)
    element = CalibratedJonesElement.from_intensity_transmission(
        "window", [0.8, 1.2], [0.8, 0.8], max_half_angle_rad=0.2, calibration_provenance="synthetic"
    )
    detector = CalibratedPulseEnergyDetector([0.8, 1.2], [0.5, 0.5], 1e12, "synthetic")

    def scan(limit, angle):
        source = _coh(fields, aperture=aperture, max_angle_rad=limit)
        return polarized_interferogram(
            apply_optical_elements(source, [element], collection_half_angle_rad=angle),
            [0, 1e-6],
            instrument=IdealMartinPuplett("synthetic"),
            detectors=(detector, detector),
        )

    saved = load_optical_interferogram(scan(0.15, 0.16).save(tmp_path / "acceptance"))
    for other in (scan(0.14, 0.16), scan(0.15, 0.17)):
        assert saved.metadata["source_spectrum_sha256"] == other.metadata["source_spectrum_sha256"]
        assert (
            saved.metadata["model_configuration_sha256"]
            != other.metadata["model_configuration_sha256"]
        )
    trace = saved.metadata["source_provenance"]
    assert '"shape": "circle"' in trace and '"center_x_m": 1e-06' in trace
    assert '"plane_z_m": 1.2e-06' in trace
    assert "collection_half_angle_rad=0.16" in trace
    with pytest.raises(ValueError, match="provenance"):
        coherency_from_screen_fields(fields, plane_z_m=1.2e-6, provenance=" ")
