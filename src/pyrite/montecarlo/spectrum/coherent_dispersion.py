"""Finite-band enclosures of the production coherent propagation phase (#350).

The phase law is ``w(E) = E (1 - Re sqrt(1 + chi_0(E))) / hbar c``.
Chantler's f1 is a cubic spline selected using the full request's extrema;
f2 is log-linear. Reconstruct that same selection, split at its knots, and
bound the secant residual by ``max |w''| (hi-lo)**2 / 8``. No local call to
``henke_dispersion`` or endpoint-only residual estimate supplies this bound.

Validation: coherent-line-grid-windowed-resolution
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from math import comb

import numpy as np
import xraydb
from scipy.interpolate import PPoly, make_interp_spline

from ...materials.atomic import Z_TABLE
from ...materials.crystal import CRYSTALS, HBARC_EV_ANG, HC_EV_ANG, R_E_ANG
from . import _native_dispersion


def _outward(lo: float, hi: float, scale: float = 0.0) -> tuple[float, float]:
    """Conservative float64 allowance around a real-arithmetic enclosure."""
    margin = 64.0 * np.finfo(float).eps * max(abs(lo), abs(hi), scale)
    return float(np.nextafter(lo - margin, -np.inf)), float(np.nextafter(hi + margin, np.inf))


def _polynomial_range(poly: PPoly, lo: float, hi: float) -> tuple[float, float]:
    """Bernstein convex-hull enclosure on one polynomial piece, including extrema."""
    index = int(np.searchsorted(poly.x, 0.5 * (lo + hi), side="right") - 1)
    index = min(max(index, 0), poly.c.shape[1] - 1)
    powers = poly.c[:, index][::-1]
    degree = powers.size - 1
    offset, width = lo - poly.x[index], hi - lo
    terms = [
        np.array(
            [powers[j] * comb(j, i) * offset ** (j - i) * width**i for j in range(i, degree + 1)]
        )
        for i in range(degree + 1)
    ]
    translated = np.array([term.sum() for term in terms])
    bernstein = np.array(
        [
            sum(translated[i] * comb(k, i) / comb(degree, i) for i in range(k + 1))
            for k in range(degree + 1)
        ]
    )
    return _outward(
        float(bernstein.min()),
        float(bernstein.max()),
        float(sum(np.abs(term).sum() for term in terms)),
    )


@dataclass(frozen=True, slots=True)
class DispersionCertificate:
    """Secant phase law and a uniform residual on one smooth energy interval.

    ``slope``: 1/(Ang eV); ``intercept``/``residual_max``: 1/Ang;
    ``first_derivative_max``: 1/(Ang eV); ``second_derivative_max``:
    1/(Ang eV^2), infinite when not bounded. Bounds describe the reconstructed
    material law, with an explicit float64 evaluation allowance.

    Validation: coherent-line-grid-windowed-resolution
    """

    start_eV: float
    stop_eV: float
    slope: float
    intercept: float
    residual_max: float
    first_derivative_max: float
    second_derivative_max: float = float("inf")

    def phase_range(self) -> tuple[float, float]:
        """Enclosure of ``delta_omega`` on the interval: secant +- residual."""
        ends = (
            self.slope * self.start_eV + self.intercept,
            self.slope * self.stop_eV + self.intercept,
        )
        return _outward(min(ends) - self.residual_max, max(ends) + self.residual_max)


@dataclass(frozen=True, slots=True)
class DispersionBands:
    """Per smooth interval: phase enclosure, slope bound, slope variation.

    ``variation[k]`` bounds the total variation of ``delta_omega'``
    over interval ``k`` plus its jump at the interval's upper knot (zero at
    the axis stop). Units as :class:`DispersionCertificate`. Fields:
    ``phase_min``/``phase_max`` (1/Ang), ``slope_max`` and ``variation``
    (1/(Ang eV)).

    Validation: coherent-line-grid-windowed-resolution
    """

    lo_eV: np.ndarray
    hi_eV: np.ndarray
    phase_min: np.ndarray
    phase_max: np.ndarray
    slope_max: np.ndarray
    variation: np.ndarray


@dataclass(frozen=True, slots=True)
class _AtomLaw:
    count: int
    f1: tuple[PPoly, PPoly, PPoly]
    energies: np.ndarray
    f2: np.ndarray

    def imaginary(self, energies: np.ndarray) -> np.ndarray:
        return np.exp(np.interp(np.log(energies), np.log(self.energies), np.log(self.f2)))


class CoherentDispersionLaw:
    """The full-axis material phase and certified smooth subintervals.

    This adapter follows xraydb's current Chantler selection exactly. Its
    raw table access is intentionally isolated here; changes to xraydb's
    interpolation must update the production-agreement regression too.

    Source: ``chi_0 = -C sum(f1 + i f2)/E**2`` and
    ``delta_omega = E (1 - Re sqrt(1 + chi_0))/hbar c`` from the production
    material/propagation law. Positive finite energy, single crystal and
    float64 interpolation are assumed. Vacuum gives zero propagation phase.

    Validation: coherent-line-grid-windowed-resolution
    """

    def __init__(self, crystal: str, start_eV: float, stop_eV: float, *, use_henke: bool = True):
        self.start, self.stop = float(start_eV), float(stop_eV)
        if (
            not np.isfinite(self.start)
            or not np.isfinite(self.stop)
            or not 0 < self.start < self.stop
        ):
            raise ValueError(
                "a coherent dispersion certificate needs a finite positive energy band"
            )
        info = CRYSTALS[crystal]
        self.prefactor = R_E_ANG * HC_EV_ANG**2 / (np.pi * info["V_cell"])
        self.atoms: list[_AtomLaw] = []
        self.forward_constant = 0.0
        digest = hashlib.sha256()
        digest.update(f"chantler-cubic-log-v1:{xraydb.__version__}".encode())
        digest.update(
            np.asarray([self.start, self.stop, self.prefactor, use_henke], dtype=float).tobytes()
        )
        breaks = [self.start, self.stop]
        use_native = use_henke and _native_dispersion.enabled()
        populations = Counter(element for element, _position in info["basis"])
        for element, count in populations.items():
            digest.update(f"{element}:{count}:{Z_TABLE[element]}".encode())
            if not use_henke:
                self.forward_constant += count * Z_TABLE[element]
                continue
            # _from_chantler trims three native nodes beyond the full query
            # extrema, then interpolates f1 with a not-a-knot cubic. f2 uses
            # the same trimmed table with log-linear interpolation.
            db = xraydb.get_xraydb()
            # xraydb >= 4.6 stores array columns as xz-compressed JSON; its
            # ``unpack`` decodes either encoding.
            unpack = getattr(db, "unpack", json.loads)
            row = db.get_cache("Chantler", column="element", value=element)[0]
            native = np.asarray(unpack(row.energy), dtype=float)
            if self.start <= native.min() or self.stop >= native.max() or self.stop > 1e6:
                raise ValueError(
                    f"coherent dispersion band is outside the supported {element} table"
                )
            first = max(0, int(np.searchsorted(native, self.start, side="right")) - 4)
            last = min(native.size, int(np.searchsorted(native, self.stop, side="right")) + 2)
            energies = native[first : last + 1]
            anomalous = np.asarray(unpack(row.f1), dtype=float)[first : last + 1]
            imaginary = np.asarray(unpack(row.f2), dtype=float)[first : last + 1]
            anomalous = np.where(np.abs(anomalous) < 1e-99, 1e-99, anomalous)
            imaginary = np.where(np.abs(imaginary) < 1e-99, 1e-99, imaginary)
            if (
                energies.size < 4
                or np.any(imaginary <= 0)
                or np.any(~np.isfinite(anomalous))
                or np.any(~np.isfinite(imaginary))
                or np.any(~np.isfinite(energies))
                or np.any(np.diff(energies) <= 0)
            ):
                raise ValueError(f"invalid Chantler interpolation data for {element}")
            for array in (energies, anomalous, imaginary):
                digest.update(array.tobytes())
            # Add Z to the cubic's constant coefficients; it is not part of
            # either derivative. This is chi_0's forward-factor convention.
            if use_native:
                polynomials = _native_dispersion.build(energies, anomalous, Z_TABLE[element])
            else:
                spline = PPoly.from_spline(make_interp_spline(energies, anomalous, k=3))
                spline.c[-1] += Z_TABLE[element]
                polynomials = (spline, spline.derivative(), spline.derivative(2))
            self.atoms.append(_AtomLaw(count, polynomials, energies, imaginary))
            breaks.extend(energies[(energies > self.start) & (energies < self.stop)])
            knots = polynomials[0].x
            breaks.extend(knots[(knots > self.start) & (knots < self.stop)])
        self.breaks = np.unique(breaks)
        self.fingerprint = digest.hexdigest()

    def __call__(self, energies):
        """Evaluate exactly the full-axis interpolation, even for a local query."""
        energy = np.asarray(energies, dtype=float)
        if np.any(~np.isfinite(energy)) or np.any((energy < self.start) | (energy > self.stop)):
            raise ValueError("dispersion evaluation must remain inside its certified full axis")
        forward = np.full(energy.shape, complex(self.forward_constant))
        use_native = bool(self.atoms) and _native_dispersion.enabled()
        for atom in self.atoms:
            f1 = (
                _native_dispersion.evaluate(atom.f1[0], energy)
                if use_native
                else atom.f1[0](energy)
            )
            forward += atom.count * (f1 + 1j * atom.imaginary(energy))
        chi = -self.prefactor * forward / energy**2
        return (1.0 - np.sqrt(1.0 + chi).real) * energy / HBARC_EV_ANG

    def certificate(self, start_eV: float, stop_eV: float) -> DispersionCertificate:
        """Bound the secant residual on an interval without interior interpolation knots.

        Source: ``n'=chi'/(2n)``, ``n''=chi''/(2n)-chi'^2/(4n^3)``
        and ``w''=(-2 Re n' - E Re n'')/hbar c``. Cubic Bernstein bounds
        and power-law endpoint bounds enclose chi and both derivatives.
        A possible zero of ``1+chi`` is refused rather than differentiated.
        Vacuum gives zero real-arithmetic residual; the explicit numerical
        evaluation allowance remains.

        Validation: coherent-line-grid-windowed-resolution
        """
        lo, hi = float(start_eV), float(stop_eV)
        if not self.start <= lo < hi <= self.stop:
            raise ValueError("a dispersion certificate must be inside its full axis")
        if np.any((self.breaks > lo) & (self.breaks < hi)):
            raise ValueError("split the dispersion certificate at every interpolation knot")
        real_lo = real_hi = self.forward_constant
        real_abs = abs(self.forward_constant)
        real_first = real_second = imag_lo = imag_hi = imag_first = imag_second = 0.0
        for atom in self.atoms:
            ranges = [_polynomial_range(poly, lo, hi) for poly in atom.f1]
            real_lo += atom.count * ranges[0][0]
            real_hi += atom.count * ranges[0][1]
            real_abs += atom.count * max(abs(ranges[0][0]), abs(ranges[0][1]))
            real_first += atom.count * max(abs(ranges[1][0]), abs(ranges[1][1]))
            real_second += atom.count * max(abs(ranges[2][0]), abs(ranges[2][1]))
            index = int(np.searchsorted(atom.energies, 0.5 * (lo + hi), side="right") - 1)
            exponent = np.log(atom.f2[index + 1] / atom.f2[index]) / np.log(
                atom.energies[index + 1] / atom.energies[index]
            )
            endpoints = atom.imaginary(np.array([lo, hi]))
            bottom, top = _outward(float(endpoints.min()), float(endpoints.max()))
            imag_lo += atom.count * max(bottom, 0.0)
            imag_hi += atom.count * top
            # Differentiate f2/E^2 directly, retaining its power exponent.
            imag_first += atom.count * abs(exponent - 2.0) * top / lo**3
            imag_second += atom.count * abs((exponent - 2.0) * (exponent - 3.0)) * top / lo**4
        ratios = np.array([real_lo / lo**2, real_lo / hi**2, real_hi / lo**2, real_hi / hi**2])
        x_lo, x_hi = 1.0 - self.prefactor * ratios.max(), 1.0 - self.prefactor * ratios.min()
        minimum_real = max(x_lo, -x_hi, 0.0)
        minimum_imag = self.prefactor * imag_lo / hi**2
        minimum_n = np.sqrt(np.hypot(minimum_real, minimum_imag))
        if not np.isfinite(minimum_n) or minimum_n <= 0.0:
            raise ValueError("the dispersion interval cannot exclude a refractive square-root zero")
        chi_abs = self.prefactor * np.hypot(real_abs, imag_hi) / lo**2
        chi_first = self.prefactor * np.hypot(real_first / lo**2 + 2 * real_abs / lo**3, imag_first)
        chi_second = self.prefactor * np.hypot(
            real_second / lo**2 + 4 * real_first / lo**3 + 6 * real_abs / lo**4, imag_second
        )
        first_bound = (chi_abs + hi * chi_first / (2 * minimum_n)) / HBARC_EV_ANG
        second_bound = (
            chi_first / minimum_n
            + hi * chi_second / (2 * minimum_n)
            + hi * chi_first**2 / (4 * minimum_n**3)
        ) / HBARC_EV_ANG
        values = self(np.array([lo, hi]))
        slope = float((values[1] - values[0]) / (hi - lo))
        intercept = float(values[0] - slope * lo)
        # The analytic secant bound is exact in real arithmetic. Retain a
        # separate allowance for constructing and evaluating the float64
        # interpolant, including cancellation in 1-Re(n) and sE+b.
        rounding = (
            64
            * np.finfo(float).eps
            * ((hi / HBARC_EV_ANG) * (1 + np.sqrt(1 + chi_abs)) + abs(intercept) + hi * abs(slope))
        )
        residual = float(np.nextafter(second_bound * (hi - lo) ** 2 / 8 + rounding, np.inf))
        if not np.all(np.isfinite([slope, intercept, residual, first_bound])):
            raise ValueError("the material interval has no finite float64 dispersion certificate")
        return DispersionCertificate(
            lo,
            hi,
            slope,
            intercept,
            residual,
            float(np.nextafter(first_bound, np.inf)),
            float(np.nextafter(second_bound, np.inf)),
        )

    def slope_jump_bound(self, energy_eV: float) -> float:
        """Bound ``|delta_omega'(E+) - delta_omega'(E-)|`` at one knot.

        ``delta_omega`` is continuous (f1 and f2 are). Its derivative
        ``[(1 - Re n) - E Re n']/hbar c`` jumps only through
        ``chi' = -C (F'/E^2 - 2F/E^3)``, ``F = sum(f1 + i f2)``: f1 is a cubic
        spline and f2 log-linear, so ``Delta F' = sum(Delta f1' + i f2
        Delta p / E)`` with ``p`` the log-log slope either side. With
        ``n' = chi'/(2n)`` the jump is at most ``E C |Delta F'| /
        (2 E^2 |n| hbar c)``. Zero at a point where neither interpolant breaks.

        Validation: coherent-line-grid-windowed-resolution
        """
        energy = float(energy_eV)
        if not self.start < energy < self.stop:
            return 0.0
        real = imag = 0.0
        forward = complex(self.forward_constant)
        for atom in self.atoms:
            spline, slope_poly = atom.f1[0], atom.f1[1]
            forward += atom.count * (spline(energy) + 1j * atom.imaginary(np.array([energy]))[0])
            right = int(np.searchsorted(slope_poly.x, energy, side="right") - 1)
            if 0 < right < slope_poly.c.shape[1] and slope_poly.x[right] == energy:
                left = right - 1
                coefficients = slope_poly.c[:, left]
                offset = energy - slope_poly.x[left]
                value_left = sum(
                    c * offset ** (coefficients.size - 1 - m) for m, c in enumerate(coefficients)
                )
                difference = slope_poly.c[-1, right] - value_left
                real += atom.count * (
                    abs(difference)
                    + 64 * np.finfo(float).eps * (abs(value_left) + np.abs(coefficients).sum())
                )
            index = int(np.searchsorted(atom.energies, energy))
            if 0 < index < atom.energies.size - 1 and atom.energies[index] == energy:
                logs = np.log(atom.f2[index - 1 : index + 2])
                steps = np.diff(np.log(atom.energies[index - 1 : index + 2]))
                powers = np.diff(logs) / steps
                imag += (
                    atom.count
                    * atom.f2[index]
                    * (abs(powers[1] - powers[0]) + 64 * np.finfo(float).eps * np.abs(powers).sum())
                    / energy
                )
        if real == 0.0 and imag == 0.0:
            return 0.0
        chi = -self.prefactor * forward / energy**2
        modulus = abs(1.0 + chi) - 64 * np.finfo(float).eps * (1.0 + abs(chi))
        if not modulus > 0.0:
            return float("inf")
        bound = self.prefactor * np.hypot(real, imag) / (2.0 * energy * np.sqrt(modulus))
        return float(np.nextafter(bound * (1 + 1e-12) / HBARC_EV_ANG, np.inf))

    def bands(self) -> DispersionBands:
        """:class:`DispersionBands` over every smooth interval of the full axis.

        Validation: coherent-line-grid-windowed-resolution
        """
        cached = getattr(self, "_bands", None)
        if cached is not None:
            return cached
        lo, hi = self.breaks[:-1], self.breaks[1:]
        certificates = [self.certificate(a, b) for a, b in zip(lo, hi, strict=True)]
        ranges = np.array([c.phase_range() for c in certificates])
        jumps = np.array([self.slope_jump_bound(b) for b in hi])
        # Inside a smooth interval the variation is at most the integral of
        # |delta_omega''|; a knot adds its jump.
        inner = np.array([c.second_derivative_max for c in certificates]) * (hi - lo)
        self._bands = DispersionBands(
            lo_eV=lo.copy(),
            hi_eV=hi.copy(),
            phase_min=ranges[:, 0],
            phase_max=ranges[:, 1],
            slope_max=np.array([c.first_derivative_max for c in certificates]),
            variation=np.nextafter(inner + jumps, np.inf),
        )
        return self._bands
