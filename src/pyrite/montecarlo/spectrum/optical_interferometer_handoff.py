"""Paraxial complex-field handoff from #616 to the ideal #617 interferometer.

Only an actual coherently summed *field realization*, not a signed pair
intensity estimate, can yield its polarization coherency without additional
assumptions. Cartesian x/y Jones axes approximate physical fixed polarizer
axes only for a demonstrably paraxial collected field. This module therefore
refuses angular/evanescent leakage or a mismatch with exact Maxwell Poynting
flux at the selected plane. Angular, window and mesh convergence remain the
caller's responsibility. No instrument phase is inferred from intensity.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from ..._backend import array_namespace
from ..._optical_coherency import OpticalSpectralCoherency
from .optical_finite_collection import PlaneAcceptance, collect_screen_field
from .optical_finite_screen import (
    _E_CHARGE_C,
    _HBAR_EV_S,
    _Z0_OHM,
    ScreenSpectralField,
    _wavevectors,
    propagate_screen_field,
)
from .optical_wavefront import _apply_phase

__all__ = ["SpectralPhasePupil", "coherency_from_screen_fields"]


@dataclass(frozen=True, eq=False)
class SpectralPhasePupil:
    """One sampled scalar phase screen on the fields' current reference plane.

    Host phase maps are unwrapped radians in (energy, y, x) order on the
    centred field grid. No interpolation, extrapolation or inferred focusing
    law. With exp(-i omega t), the existing thin pupil multiplies both
    Fourier components by exp(+i phase), preserving transverse magnitude
    and V*s/m units. Zero phase is identity. Paraxial use only.

    Validation: optical-wavefront-propagation
    """

    energy_eV: np.ndarray
    phase_rad: np.ndarray
    dx_m: float
    dy_m: float
    z_m: float
    provenance: str

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("phase pupil requires provenance")
        if (
            not np.all(np.isfinite([self.dx_m, self.dy_m, self.z_m]))
            or min(self.dx_m, self.dy_m) <= 0
            or self.z_m < 0
        ):
            raise ValueError("invalid phase pupil grid geometry")
        if np.iscomplexobj(self.phase_rad) or np.iscomplexobj(self.energy_eV):
            raise ValueError("phase and energy must be real")
        energy = np.array(self.energy_eV, dtype=float, copy=True)
        phase = np.array(self.phase_rad, dtype=float, order="C", copy=True)
        if (
            energy.ndim != 1
            or energy.size < 2
            or not np.all(np.isfinite(energy))
            or energy[0] <= 0
            or not np.all(np.diff(energy) > 0)
        ):
            raise ValueError("phase pupil energy grid must be positive, finite and increasing")
        if phase.ndim != 3 or phase.shape[0] != energy.size or not np.all(np.isfinite(phase)):
            raise ValueError("phase maps must be finite with shape (energy, y, x)")
        for axis in (1, 2):
            if np.any(np.abs(np.diff(phase, axis=axis)) >= np.pi):
                raise ValueError("unresolved phase step of pi or more between neighbouring pixels")
        energy.setflags(write=False)
        phase.setflags(write=False)
        object.__setattr__(self, "energy_eV", energy)
        object.__setattr__(self, "phase_rad", phase)

    @property
    def response_sha256(self) -> str:
        geometry = [self.provenance, self.dx_m, self.dy_m, self.z_m, self.phase_rad.shape]
        digest = hashlib.sha256(json.dumps(geometry, default=float).encode())
        digest.update(self.energy_eV.tobytes())
        digest.update(self.phase_rad)
        return digest.hexdigest()

    def _check_grid(self, fields, energies):
        if not np.array_equal(energies, self.energy_eV) or any(
            (f.dx_m, f.dy_m, f.z_m, f.electric_xy_v_s_m.shape[1:])
            != (self.dx_m, self.dy_m, self.z_m, self.phase_rad.shape[1:])
            for f in fields
        ):
            raise ValueError("phase pupil grid must match energy, pitch, plane and field shape")


def coherency_from_screen_fields(
    fields: Sequence[ScreenSpectralField],
    *,
    plane_z_m: float,
    aperture: PlaneAcceptance | None = None,
    phase_pupil: SpectralPhasePupil | None = None,
    provenance: str,
    max_angle_rad: float = 0.15,
    max_angular_leakage: float = 1e-3,
    max_flux_relative_error: float = 0.03,
) -> OpticalSpectralCoherency:
    """Integrate phase-resolved Ex/Ey spectral coherence over a physical plane.

    Input fields are single-realization complex two-sided *temporal* Fourier
    electric fields (V*s/m) already summed coherently across electrons. The
    returned Jones spectral density (photons/eV/pulse) is scaled by the
    paraxial ``(pi*hbar*Z0)^-1`` Poynting normalization, with no field-to-
    monochromatic-power conversion. The measured full-vector flux from
    :func:`collect_screen_field` must agree to within the declared tolerance.

    Optional phase_pupil acts on the input plane before vacuum propagation.
    Its maps must match all energies and the centred grid exactly. Angular
    support is checked on both sides of the pupil and at the detector.

    An input intensity-only ``FinitePlaneBunchBand`` is intentionally refused:
    its weighted pair estimate is a statistical expectation, not a physical
    complex field. An aperture keeps its existing spatial acceptance contract.

    Validation: optical-wavefront-propagation
    """
    if (
        not isinstance(fields, Sequence)
        or len(fields) == 0
        or not all(isinstance(f, ScreenSpectralField) for f in fields)
    ):
        raise TypeError(
            "fields must be a nonempty sequence of complex ScreenSpectralField realizations"
        )
    trace = _plane_provenance(
        provenance, plane_z_m, aperture, max_angle_rad, max_angular_leakage, max_flux_relative_error
    )
    energies = np.array([float(f.energy_eV) for f in fields])
    if energies.size < 2 or not np.all(np.diff(energies) > 0):
        raise ValueError("fields must be sorted on a strictly increasing energy grid of >=2 nodes")
    xp = array_namespace(fields[0].electric_xy_v_s_m)
    if any(array_namespace(f.electric_xy_v_s_m) is not xp for f in fields):
        raise ValueError("screen fields must share one array backend")
    if phase_pupil is not None:
        if not isinstance(phase_pupil, SpectralPhasePupil):
            raise TypeError("phase_pupil must be a SpectralPhasePupil")
        phase_pupil._check_grid(fields, energies)
        trace += (
            f" | input phase pupil {phase_pupil.provenance} sha256={phase_pupil.response_sha256}"
        )
    matrices = [
        _field_coherency(
            f,
            phase_rad=None if phase_pupil is None else phase_pupil.phase_rad[i],
            plane_z_m=plane_z_m,
            aperture=aperture,
            max_angle_rad=max_angle_rad,
            max_angular_leakage=max_angular_leakage,
            max_flux_relative_error=max_flux_relative_error,
        )
        for i, f in enumerate(fields)
    ]
    return OpticalSpectralCoherency(xp.asarray(energies), xp.stack(matrices), trace)


def _plane_provenance(
    provenance, plane_z_m, aperture, max_angle_rad, max_angular_leakage, max_flux_relative_error
) -> str:
    """Validate and record the collection contract before propagating fields."""
    if not np.isfinite(max_angle_rad) or not 0 < max_angle_rad < np.pi / 2:
        raise ValueError("max_angle_rad must be between 0 and pi/2")
    if not np.isfinite(max_angular_leakage) or not 0 <= max_angular_leakage < 1:
        raise ValueError("max_angular_leakage must be in [0,1)")
    if not np.isfinite(max_flux_relative_error) or not 0 < max_flux_relative_error < 1:
        raise ValueError("max_flux_relative_error must be in (0,1)")
    if not np.isfinite(plane_z_m):
        raise ValueError("plane_z_m must be finite")
    if aperture is not None and not isinstance(aperture, PlaneAcceptance):
        raise TypeError("aperture must be a PlaneAcceptance")
    if not provenance or not provenance.strip():
        raise ValueError("source polarization requires nonempty provenance")
    acceptance = json.dumps(
        {
            "plane_z_m": plane_z_m,
            "aperture": None if aperture is None else asdict(aperture),
            "max_angle_rad": max_angle_rad,
            "max_angular_leakage": max_angular_leakage,
            "max_flux_relative_error": max_flux_relative_error,
        },
        sort_keys=True,
        default=float,
    )
    return f"{provenance} -> plane {acceptance}"


def _field_coherency(
    f: ScreenSpectralField,
    *,
    phase_rad,
    plane_z_m,
    aperture,
    max_angle_rad,
    max_angular_leakage,
    max_flux_relative_error,
):
    """2x2 Jones coherency [photons/eV/pulse] of one energy node at the plane."""
    if plane_z_m <= f.z_m:
        raise ValueError("detector plane must be downstream of every field reference plane")
    if phase_rad is not None:
        _check_angular_support(f, max_angle_rad, max_angular_leakage)
        out = f.electric_xy_v_s_m.copy()
        _apply_phase(out, phase_rad, array_namespace(out))
        f = replace(f, electric_xy_v_s_m=out)
        _check_angular_support(f, max_angle_rad, max_angular_leakage)
    plane = propagate_screen_field(f, plane_z_m - f.z_m)
    xp = array_namespace(plane.electric_xy_v_s_m)
    _check_angular_support(plane, max_angle_rad, max_angular_leakage)
    e = plane.electric_xy_v_s_m
    weight = xp.ones(e.shape[1:]) if aperture is None else xp.asarray(aperture._weights(plane))
    # Keep the reduced Jones matrices on the field's device for the instrument.
    matrix = xp.einsum("ayx,byx,yx->ab", e, e.conj(), weight)
    matrix *= plane.dx_m * plane.dy_m / (np.pi * _HBAR_EV_S * _Z0_OHM * f.energy_eV * _E_CHARGE_C)
    # The paraxial scalar-flux approximation is an explicit controlled
    # reduction of the vector Maxwell source, not a silent replacement.
    exact = collect_screen_field(f, plane_z_m=plane_z_m, aperture=aperture).photons_per_eV
    estimate = float(xp.trace(matrix).real)
    if exact <= 0 or abs(estimate - exact) > max_flux_relative_error * exact:
        raise ValueError(
            "paraxial polarization density disagrees with full-vector collected flux; "
            "reduce collection angle or refine spatial sampling"
        )
    return matrix


def _check_angular_support(plane, max_angle_rad, max_angular_leakage):
    xp = array_namespace(plane.electric_xy_v_s_m)
    ft = xp.fft.fft2(plane.electric_xy_v_s_m, axes=(-2, -1))
    k0, kx, ky, _ = _wavevectors(plane)
    outside = (kx * kx + ky * ky) > (k0 * np.sin(max_angle_rad)) ** 2
    power_spectrum = xp.sum(xp.abs(ft) ** 2, axis=0)
    total = float(xp.sum(power_spectrum))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("screen field must have finite positive spectral power")
    leakage = float(xp.sum(power_spectrum[outside]) / total)
    if leakage > max_angular_leakage:
        raise ValueError(
            f"nonparaxial/evanescent field leakage {leakage:.3g} exceeds "
            f"{max_angular_leakage:g}; a fixed-xy Jones model is unsupported"
        )
