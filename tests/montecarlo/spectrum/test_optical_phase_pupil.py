"""Spatial phase at the finite-field to polarized scan boundary (#616, #617)."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.detectors.optical_interferometer import IdealMartinPuplett, polarized_interferogram
from pyrite.montecarlo.spectrum.optical_finite_collection import PlaneAcceptance
from pyrite.montecarlo.spectrum.optical_finite_screen import ScreenSpectralField
from pyrite.montecarlo.spectrum.optical_interferometer_handoff import (
    SpectralPhasePupil,
    coherency_from_screen_fields,
)

_LENGTH = 32e-6
_ENERGY = np.array([0.8, 1.2])
_DISTANCE = 0.32e-3
_APERTURE = PlaneAcceptance(
    "rectangle", center_x_m=_LENGTH / 4, width_m=_LENGTH / 4, height_m=_LENGTH / 2
)


def _setup(n, xp=np):
    dx = _LENGTH / n
    ramp = 2 * np.pi * ((np.arange(n) + 0.5) / n - 0.5)
    phase = np.broadcast_to(ramp, (2, n, n))
    # Equal x,y components along the input grid. The ramp shifts modes (-1,0)
    # to (0,+1), reversing the walk of the fringe at the offset aperture.
    field = xp.asarray((1 + np.exp(-1j * phase)) * 1e-16)
    fields = [ScreenSpectralField(e, dx, dx, field) for e in _ENERGY]
    return fields, SpectralPhasePupil(_ENERGY, phase, dx, dx, 0.0, "synthetic ramp")


def _collect(fields, pupil):
    return coherency_from_screen_fields(
        fields,
        plane_z_m=_DISTANCE,
        aperture=_APERTURE,
        provenance="two modes",
        phase_pupil=pupil,
        max_angle_rad=0.06,
    )


def _scan(n, xp):
    fields, pupil = _setup(n, xp)
    source = _collect(fields, pupil)
    detector = CalibratedPulseEnergyDetector(_ENERGY, [0.5, 0.5], 1e12, "synthetic")
    scan = polarized_interferogram(
        source,
        [0, 0.15e-6],
        instrument=IdealMartinPuplett("synthetic"),
        detectors=(detector, detector),
    )
    assert pupil.response_sha256 in scan.metadata["source_provenance"]
    assert isinstance(scan.reported_voltage_v_ports, xp.ndarray)
    return scan.reported_voltage_v_ports


def test_phase_ramp_converges_to_offset_aperture_voltage():
    # Exact two-mode beating. Average cos(q*x - delta*z) over the rectangle
    # centered at q*x=pi/2. The two energy nodes have equal trapezoid weights.
    q = 2 * np.pi / _LENGTH
    k = _ENERGY / 1.973269804593025e-7
    delta = q**2 / (k + np.sqrt(k**2 - q**2))
    fringe = np.sinc(0.25) * np.sin(delta * _DISTANCE)
    area = _LENGTH**2 / 8
    density = 4e-32 * area * (1 + fringe) / (np.pi * 6.582119569e-16 * 376.730313412)
    expected = density.mean() * 0.4 * 0.5 * 1e12
    errors = []
    for n in (32, 64, 128):
        v = _scan(n, np)
        if BACKEND.name in CUPY_BACKENDS:
            device = BACKEND.to_cpu(_scan(n, BACKEND.xp))
            np.testing.assert_allclose(device, v, rtol=1e-11, atol=1e-12 * expected)
        errors.append(np.max(np.abs(v.sum(axis=1) / expected - 1)))
    # Midpoint factor (pi/n)/sin(pi/n) on the fringe term alone.
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.01)
    assert errors[-1] < 5.1e-5


def test_pupil_identity_and_provenance():
    fields, pupil = _setup(64)
    zero = replace(pupil, phase_rad=np.zeros_like(pupil.phase_rad))
    reference = _collect(fields, None)
    flat = _collect(fields, zero)
    np.testing.assert_allclose(
        flat.photons_per_eV_per_pulse, reference.photons_per_eV_per_pulse, rtol=1e-13
    )
    assert flat.provenance != reference.provenance
    assert zero.response_sha256 != pupil.response_sha256
    assert np.all(
        _collect(fields, pupil).total_photons_per_eV_per_pulse
        > 2 * reference.total_photons_per_eV_per_pulse
    )


def test_refuse_unmatched_or_unresolved_pupil():
    fields, pupil = _setup(32)
    for change in (
        dict(dx_m=2 * pupil.dx_m),
        dict(z_m=1e-9),
        dict(energy_eV=_ENERGY + 0.1),
        dict(phase_rad=pupil.phase_rad[:, :, :-1]),
    ):
        with pytest.raises(ValueError, match="grid"):
            _collect(fields, replace(pupil, **change))
    for phase in (pupil.phase_rad * 1j, pupil.phase_rad * np.nan, 20 * pupil.phase_rad):
        with pytest.raises(ValueError, match="phase"):
            replace(pupil, phase_rad=phase)
    with pytest.raises(ValueError, match="provenance"):
        replace(pupil, provenance=" ")
    with pytest.raises(ValueError, match="leakage"):
        _collect(fields, replace(pupil, phase_rad=3 * pupil.phase_rad))


def test_phase_maps_are_applied_at_their_own_energy_only():
    fields, pupil = _setup(32)
    maps = pupil.phase_rad.copy()
    maps[0] = 0
    mixed = replace(pupil, phase_rad=maps)
    maps[1] = 0
    result = _collect(fields, mixed).photons_per_eV_per_pulse
    for i, reference in enumerate((None, pupil)):
        expected = _collect(fields, reference).photons_per_eV_per_pulse[i]
        np.testing.assert_allclose(result[i], expected, rtol=1e-13)
