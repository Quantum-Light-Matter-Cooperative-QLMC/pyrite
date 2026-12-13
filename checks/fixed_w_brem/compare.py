"""Prescribed W bremsstrahlung source comparison for issue #1039."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import gammainc

from pyrite._bremslib_table import BREMSSTRAHLUNG_BREMSLIB_MODEL
from pyrite._util.hashing import file_sha256
from pyrite.materials import MediumSpec
from pyrite.materials.attenuation import linear_attenuation_inv_mm, plasma_energy_eV
from pyrite.montecarlo.spectrum.brem_bremslib import (
    _integrated_bremslib_segment_state,
    bremslib_segment_state,
    evaluate_bremslib,
    stage_bremslib_table,
)
from pyrite.perf._source_cone import _ring_azimuth, _ring_basis_weights
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables, resolve_element_table

Z = 74
MASS_MEV = 0.510998910
ATOMS_ANG3 = 19.3 * 6.02214076e23 / 183.84 * 1e-24
TUNGSTEN = MediumSpec("fixed-w", (("W", ATOMS_ANG3),))
# Geant4's CLHEP atomic mass unit, reduced Compton wavelength and classical
# radius in MeV and mm. Density is the frozen benchmark value.
PLASMA_MEV = (
    np.sqrt(
        4
        * np.pi
        * 2.8179403262e-12
        * (3.8615926796e-10) ** 2
        * (19.3 / 1000)
        * 6.02214076e23
        * Z
        / 183.84
    )
    * MASS_MEV
)
BR74_SHA256 = "400bb5e6270ac250a3e4e558d099466e263ce0dc2d0286c1c230bd601e958e77"
BEAMS_MEV = (3, 30, 100)
TILTS_DEG = np.array([-2, 0, 0.5, 1, 2, 5, 12, 14, 14.5, 15, 15.5, 16, 18, 20])
CONE_AXES_DEG = np.array([0, 15])
HALF_ANGLE_RAD = np.deg2rad(1)
POINT_ANGLES_DEG = (0, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 90, 180)
ORDERS = (16, 32, 64)


class SeltzerBerger:
    """Read the Geant4 W table and evaluate its electron SDCS in cm²/eV."""

    def __init__(self, path):
        if file_sha256(path) != BR74_SHA256:
            raise ValueError("expected Geant4 EMLOW8.8 brem_SB/br74")
        with path.open() as stream:
            vector_type, nx, ny = map(int, next(stream).split())
            x, y, *rows = [np.fromstring(line, sep=" ") for line in stream if line.strip()]
        self.values = np.array(rows)
        if vector_type != 4 or self.values.shape != (ny, nx) or (x.size, y.size) != (nx, ny):
            raise ValueError("unexpected G4Physics2DVector dimensions")
        self.reduced = x
        self.log_incident = y

    def scaled_table_row(self, beam):
        log_beam = np.clip(np.log(beam), self.log_incident[0], self.log_incident[-1])
        j = max(0, np.searchsorted(self.log_incident, log_beam) - 1)
        y0, y1 = self.log_incident[j : j + 2]
        frac = (log_beam - y0) / (y1 - y0)
        return self.values[j] + frac * (self.values[j + 1] - self.values[j])

    def sdcs(self, beam, photon):
        total = beam + MASS_MEV
        inverse_beta_squared = total**2 / (beam * (beam + 2 * MASS_MEV))
        value = np.interp(photon / beam, self.reduced, self.scaled_table_row(beam))
        return np.divide(
            Z**2 * 1e-27 * inverse_beta_squared * value,
            photon * 1e6,
            out=np.zeros_like(value),
            where=(photon > 0) & (photon <= beam),
        )


def tm(photon, scale):
    return photon**2 / (photon**2 + scale**2)


@cache
def gauss_rule(order):
    return np.polynomial.legendre.leggauss(order)


def nodes(edges, order, *, smooth_ends=False):
    x, w = gauss_rule(order)
    left = edges[:-1, None]
    width = np.diff(edges)[:, None]
    if smooth_ends:
        phase = (x + 1) * np.pi / 2
        return left + width * (1 - np.cos(phase)) / 2, w * width * np.pi * np.sin(phase) / 4
    return left + width * (x + 1) / 2, w * width / 2


def tsai_u_density(u, gamma):
    """Truncated mixture of shape-two gamma densities in u=2 gamma sin(theta/2)."""
    scales = np.array([1.6, 1.6 / 3])
    weights = np.array([0.25, 0.75])
    normalization = weights @ gammainc(2, 2 * gamma / scales)
    return u * np.sum(weights / scales**2 * np.exp(-u[..., None] / scales), axis=-1) / normalization


def tsai_cdf(theta, gamma):
    scales = np.array([1.6, 1.6 / 3])
    weights = np.array([0.25, 0.75])
    u = 2 * gamma * np.sin(theta / 2)
    return (
        gammainc(2, u[..., None] / scales) @ weights / (weights @ gammainc(2, 2 * gamma / scales))
    )


def tsai_density(theta, gamma):
    """Conditional density per sr, including the finite theta=0 limit."""
    u = 2 * gamma * np.sin(theta / 2)
    scales = np.array([1.6, 1.6 / 3])
    weights = np.array([0.25, 0.75])
    normalization = weights @ gammainc(2, 2 * gamma / scales)
    return (
        gamma**2
        / (2 * np.pi * normalization)
        * np.sum(weights / scales**2 * np.exp(-u[..., None] / scales), axis=-1)
    )


def cone_fraction(density, separation, base_edges, theta_to_x, x_to_theta, order):
    """Integrate a 1D angular density over the cone with exact azimuth widths."""
    near = abs(separation - HALF_ANGLE_RAD)
    far = min(separation + HALF_ANGLE_RAD, 2 * np.pi - separation - HALF_ANGLE_RAD)
    tangent = theta_to_x(np.array([near, far]))
    lo = 0.0 if separation < HALF_ANGLE_RAD else tangent[0]
    hi = theta_to_x(np.pi) if separation + HALF_ANGLE_RAD > np.pi else tangent[1]
    edges = np.unique(np.r_[lo, hi, tangent, base_edges[(base_edges > lo) & (base_edges < hi)]])
    x, weight = nodes(edges, order, smooth_ends=True)
    theta = x_to_theta(x)
    azimuth = _ring_azimuth(np.cos(separation), np.sin(separation), theta, np.cos(HALF_ANGLE_RAD))
    return np.sum(density(x) * (azimuth / (2 * np.pi) * weight), axis=(-2, -1))


def tsai_cones(gamma, separations, order):
    def to_u(theta):
        return 2 * gamma * np.sin(theta / 2)

    def to_theta(u):
        return 2 * np.arcsin(u / (2 * gamma))

    return np.array(
        [
            cone_fraction(
                lambda u: tsai_u_density(u, gamma),
                angle,
                np.array([1, 3, 8, 16, 32]),
                to_u,
                to_theta,
                order,
            )
            for angle in separations
        ]
    )


def _two_bs_law(beam, photon, order):
    """Return the normalized Geant4 2BS law in log(1+y)."""
    total = beam + MASS_MEV
    gamma = total / MASS_MEV
    beta = np.sqrt(1 - gamma**-2)
    ymax = 2 * beta * (1 + beta) * gamma**2
    ratio = (1 - photon / total)[:, None, None]
    fz = 0.00008116224 * np.cbrt(Z) * np.cbrt(Z + 1)

    def rejection(y):
        y2 = (1 + y) ** 2
        x = 4 * y * ratio / y2
        return 4 * x - (1 + ratio) ** 2 - (1 + ratio**2 - x) * np.log(fz / y2)

    majorant = np.maximum(rejection(0), rejection(ymax))
    log_max = np.log1p(ymax)
    # Proposal density is proportional to (1+y)^-2. In log1p(y) it
    # is proportional to exp(-x). The common constant cancels below.
    edges = np.linspace(0, log_max, 1 + int(np.ceil(log_max)))

    def density(x):
        acceptance = np.clip(rejection(np.expm1(x)) / majorant, 0, 1)
        return acceptance * np.exp(-x)

    x, w = nodes(edges, order)
    norm = np.sum(density(x) * w, axis=(-2, -1))

    def to_x(theta):
        return np.log1p(ymax * np.sin(theta / 2) ** 2)

    def to_theta(x):
        return 2 * np.arcsin(np.sqrt(np.expm1(x) / ymax))

    return density, norm, edges, to_x, to_theta


def two_bs_cones(beam, photon, separations, order):
    """Integrate the G4 2BS law with the SB energy model fixed."""
    density, norm, edges, to_x, to_theta = _two_bs_law(beam, photon, order)
    return np.array(
        [
            cone_fraction(density, angle, edges, to_x, to_theta, order) / norm
            for angle in separations
        ]
    )


def two_bs_cdf(beam, photon, theta, order=32):
    density, norm, edges, to_x, _ = _two_bs_law(beam, np.array([photon]), order)
    limit = to_x(theta)
    x, w = nodes(np.r_[edges[edges < limit], limit], order)
    return float(np.sum(density(x) * w) / norm.item())


def integrate_band(
    staged, sb, beam, band, order, separations, fractions, plasma_mev, *, escape_paths_mm=None
):
    table = staged.table
    # Break at both tables' cells, including the incident-dependent tip.
    lo, hi = band
    internal = beam * np.r_[table.nominal_reduced_energy, table.top_reduced_energy, sb.reduced]
    edges = np.unique(np.r_[lo, hi, internal[(internal > lo) & (internal < hi)]])
    log_k, weight = nodes(np.log(edges), order)
    k = np.exp(log_k.ravel())
    measure = weight.ravel() * k * 1e6
    k_eV = k * 1e6
    incident = np.full(separations.size, beam * 1000)
    angular = _ring_basis_weights(table.theta_rad, np.cos(separations), HALF_ANGLE_RAD, order)
    state = _integrated_bremslib_segment_state(staged, incident, angular)
    py_cone = evaluate_bremslib(staged, state, k_eV)
    py_sdcs = evaluate_bremslib(staged, bremslib_segment_state(staged, incident[:1]), k_eV)[0]
    g4_sdcs = sb.sdcs(beam, k)
    gamma = 1 + beam / MASS_MEV
    py_measure = measure * tm(k, plasma_mev * gamma)
    g4_measure = measure * tm(k, PLASMA_MEV * gamma)
    bs_fraction = two_bs_cones(beam, k, separations, order)
    if escape_paths_mm is not None:
        # Replay control: identical EPDL removal and geometric path on both DDCSs.
        survival = np.exp(-linear_attenuation_inv_mm(TUNGSTEN, k_eV)[:, None] * escape_paths_mm)
        sb_survival = (g4_sdcs * g4_measure)[:, None] * survival
        return np.stack(
            (
                py_cone @ (py_measure[:, None] * survival),
                bs_fraction @ sb_survival,
                fractions[:, None] * np.sum(sb_survival, axis=0),
            ),
            axis=-1,
        )
    return {
        "bin_MeV": list(band),
        "pyrite_sdcs_cm2": float(py_sdcs @ py_measure),
        "geant4_sdcs_cm2": float(g4_sdcs @ g4_measure),
        "pyrite_vacuum_sdcs_cm2": float(py_sdcs @ measure),
        "geant4_vacuum_sdcs_cm2": float(g4_sdcs @ measure),
        "pyrite_cone_cm2": (py_cone @ py_measure).tolist(),
        "geant4_tsai_cone_cm2": (fractions * (g4_sdcs @ g4_measure)).tolist(),
        "geant4_2bs_cone_cm2": (bs_fraction @ (g4_sdcs * g4_measure)).tolist(),
    }


def point_values(staged, sb, beam, bands, plasma_mev):
    k = np.r_[np.sqrt(bands[1:] * bands[:-1]), beam, np.nextafter(float(beam), np.inf)]
    angle = np.deg2rad(POINT_ANGLES_DEG)
    incident = np.full(angle.size, beam * 1000)
    py_sdcs = evaluate_bremslib(staged, bremslib_segment_state(staged, incident[:1]), k * 1e6)[0]
    py_state = bremslib_segment_state(staged, incident, np.cos(angle))
    py_ddcs = evaluate_bremslib(staged, py_state, k * 1e6)
    g4_sdcs = sb.sdcs(beam, k)
    gamma = 1 + beam / MASS_MEV
    theta, weight = nodes(staged.theta_rad, 12)
    full_state = bremslib_segment_state(
        staged, np.full(theta.size, beam * 1000), np.cos(theta.ravel())
    )
    full_ddcs = evaluate_bremslib(staged, full_state, k[:-1] * 1e6)
    angular_integral = (2 * np.pi * weight * np.sin(theta)).ravel() @ full_ddcs
    normalization_error = float(np.max(abs(angular_integral / py_sdcs[:-1] - 1)))
    if normalization_error > 1e-10 or py_sdcs[-1] != 0 or np.any(py_ddcs[:, -1] != 0):
        raise ValueError("BremsLib normalization or endpoint failed")
    py_density = py_ddcs[:, :-1] / py_sdcs[:-1]
    g4_density = tsai_density(angle, gamma)
    return {
        "photon_MeV": k.tolist(),
        "theta_deg": list(POINT_ANGLES_DEG),
        "pyrite_normalization_max_relative_error": normalization_error,
        "geant4_tsai_normalization": float(tsai_cdf(np.array(np.pi), gamma)),
        "pyrite_sdcs_cm2_eV": (py_sdcs * tm(k, plasma_mev * gamma)).tolist(),
        "geant4_sdcs_cm2_eV": (g4_sdcs * tm(k, PLASMA_MEV * gamma)).tolist(),
        "pyrite_conditional_sr_inverse": py_density.tolist(),
        "geant4_conditional_sr_inverse": g4_density.tolist(),
        "pyrite_ddcs_cm2_eV_sr": (py_ddcs * tm(k, plasma_mev * gamma)).tolist(),
        "geant4_ddcs_cm2_eV_sr": np.outer(g4_density, g4_sdcs * tm(k, PLASMA_MEV * gamma)).tolist(),
    }


def compare(path):
    sb = SeltzerBerger(path)
    table = load_bremsstrahlung_tables(["W"])["W"]
    raw = resolve_element_table(Z)
    staged = stage_bremslib_table(table, array_module=np)
    plasma_mev = float(plasma_energy_eV(TUNGSTEN)) * 1e-6
    separations = np.deg2rad(abs(TILTS_DEG[:, None] - CONE_AXES_DEG)).ravel()
    output = {
        "geant4_br74_sha256": BR74_SHA256,
        "geant4_plasma_eV": PLASMA_MEV * 1e6,
        "pyrite_plasma_eV": plasma_mev * 1e6,
        "pyrite_model": BREMSSTRAHLUNG_BREMSLIB_MODEL,
        "pyrite_table": {
            "key": table.key,
            "manifest_sha256": table.digest,
            "npz_sha256": file_sha256(raw.path),
        },
        "electron_tilts_deg": TILTS_DEG.tolist(),
        "detector_axes_deg": CONE_AXES_DEG.tolist(),
        "cone_half_angle_deg": 1,
        "beams": {},
    }
    for beam in BEAMS_MEV:
        gamma = 1 + beam / MASS_MEV
        bands = np.geomspace(0.01, beam, 7)
        chi = sb.scaled_table_row(beam)
        majorant_ratios = {}
        for cutoff_keV in (1, 10):
            reduced = cutoff_keV / (beam * 1000)
            at_cutoff = np.interp(reduced, sb.reduced, chi)
            maximum = max(at_cutoff, np.max(chi[sb.reduced >= reduced]))
            majorant_ratios[cutoff_keV] = float(maximum / (1.02 * 1.2 * at_cutoff))
        output["beams"][beam] = {
            "geant4_rejection_max_to_majorant": majorant_ratios,
            "pointwise": point_values(staged, sb, beam, bands, plasma_mev),
            "orders": {},
        }
        for order in ORDERS:
            fractions = tsai_cones(gamma, separations, order)
            output["beams"][beam]["orders"][order] = [
                integrate_band(staged, sb, beam, band, order, separations, fractions, plasma_mev)
                for band in zip(bands[:-1], bands[1:], strict=True)
            ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("br74", type=Path, help="Geant4 EMLOW8.8 brem_SB/br74")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.br74), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
