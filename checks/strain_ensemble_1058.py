"""Stage-0 quasi-static strain and tilt ensembles for CBS, PXR and planar CR (#1058).

Research reference, no gate and no production change. Every number comes
from existing surfaces; the only new step is averaging them over a frozen
acoustic (or static) distribution of local plane tilt and lattice parameter:

* CBS: the classical forward resonance ``E = hbar c beta g sin(psi) / (1 - beta)``
  of one planar reflection, convolved with the beam divergence and with the
  arcsine distribution of a sinusoidal tilt of amplitude ``a``. The coherent
  sideband picture (wave along the beam, weights ``J_m(g u0)**2``) is checked
  against it through the second moment.
* PXR: ``pyrite.materials.emission.photon_energies`` (exact recoil root) for
  the tilt lever; the d-spacing lever is exact (``E`` is linear in ``g``).
  ``chi_g`` and ``absorption_length_ang`` give the extinction/absorption
  ratio that decides whether strain can relieve extinction.
* Planar CR: ``channeling_spectrum`` line yields (TDS + electronic kernels,
  1 um, no absorption) versus entrance tilt, then averaged over the arcsine
  distribution with Gauss--Chebyshev nodes. Since #1340 the tilt nodes,
  ensemble average and isotropic lattice strain come from
  :mod:`pyrite.experimental.materials` (``QuasiStaticDistribution``,
  ``planar_strain_ensemble``, ``strained_planar_profile``); the catalog
  ``CRYSTALS`` registry is no longer patched.

Run (CPU, a few minutes per planar case)::

    pixi run python checks/strain_ensemble_1058.py --out scratch/strain-1058.json

``--skip-planar`` runs the analytic parts only (seconds).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import jv

from pyrite.experimental.materials import (
    LatticeStrain,
    QuasiStaticDistribution,
    planar_strain_ensemble,
    strained_planar_profile,
)
from pyrite.materials.crystal import (
    CRYSTALS,
    HBARC_EV_ANG,
    M_E_EV,
    absorption_length_ang,
    chi_g,
)
from pyrite.materials.emission import photon_energies

# Representative shear-wave speeds [m/s] (tilt waves); handbook values, +-10 %.
SHEAR_SPEED = {"silicon": 5.84e3, "diamond": 12.8e3, "quartz": 3.8e3}
TILT_AMPLITUDES = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
R_E_ANG = 2.8179403262e-5


def kinematics(kinetic_eV):
    gamma = 1.0 + kinetic_eV / M_E_EV
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    return gamma, beta


def arcsine_gauss_profile(x, a, sigma):
    """Arcsine(amplitude ``a``) convolved with a unit Gaussian of RMS ``sigma`` on grid ``x``."""
    nodes, weights = QuasiStaticDistribution(0.0, a).nodes(64)  # Gauss-Chebyshev
    prof = np.exp(-0.5 * ((x[:, None] - nodes[None, :]) / sigma) ** 2) @ weights
    return prof / (np.sqrt(2 * np.pi) * sigma)


def cbs_case(material, d_ang, kinetic_eV, psi_rad, divergence_rad, frequency_hz=1.0e9):
    """Forward planar CBS lever: line shift, envelope and sideband check."""
    _gamma, beta = kinematics(kinetic_eV)
    g = 2 * np.pi / d_ang
    scale = HBARC_EV_ANG * beta * g / (1.0 - beta)  # eV per rad of tilt
    e0 = scale * np.sin(psi_rad)
    x = np.linspace(-6, 6, 4001) * (divergence_rad + 3e-3)
    ref = arcsine_gauss_profile(x, 0.0, divergence_rad).max()
    rows = []
    q = 2 * np.pi * frequency_hz / SHEAR_SPEED[material] * 1e-10  # 1/angstrom
    spacing = HBARC_EV_ANG * beta * q / (1.0 - beta)
    for a in TILT_AMPLITUDES:
        prof = arcsine_gauss_profile(x, a, divergence_rad)
        u0 = a / q  # displacement amplitude [angstrom] of a wave along the beam
        z = g * u0
        m = np.arange(-int(z) - 40, int(z) + 41)
        w = jv(m, z) ** 2
        rows.append(
            {
                "tilt_amplitude_rad": a,
                "shift_over_E_at_peak_tilt": a / np.tan(psi_rad),
                "peak_height_ratio": float(prof.max() / ref),
                "rms_width_over_E": float(np.hypot(divergence_rad, a / np.sqrt(2)) / psi_rad),
                "sideband_g_u0": float(z),
                "sideband_weight_sum": float(w.sum()),
                "sideband_rms_eV": float(np.sqrt((w * (m * spacing) ** 2).sum())),
                "arcsine_rms_eV": float(scale * a / np.sqrt(2)),
            }
        )
    return {
        "material": material,
        "d_ang": d_ang,
        "kinetic_MeV": kinetic_eV / 1e6,
        "psi_mrad": psi_rad * 1e3,
        "divergence_mrad": divergence_rad * 1e3,
        "line_eV": float(e0),
        "divergence_fwhm_over_E": float(2.3548 * divergence_rad / psi_rad),
        "acoustic_frequency_GHz": frequency_hz / 1e9,
        "sideband_spacing_eV": float(spacing),
        "rows": rows,
    }


def pxr_case(material, kinetic_eV, theta_obs_deg, hkl, base_tilts_deg=(15.0, 45.0, 75.0)):
    """PXR tilt lever from the exact recoil root; d-spacing lever is exact (-eps).

    At zero sample tilt the default cut puts ``g`` along the beam, so the beam
    meets the planes at ``theta_B = 90 deg - tilt``; the classical root then
    gives ``d ln E / d tilt = -cot(theta_B)``.
    """
    rows = []
    for base in base_tilts_deg:
        tilts = base + np.array([-0.5e-3, 0.5e-3]) * 180 / np.pi  # 1 mrad central step
        e = photon_energies(
            material, kinetic_eV, tilt_deg=tilts, theta_obs_deg=theta_obs_deg, hkl=hkl
        )[0]
        rows.append(
            {
                "sample_tilt_deg": base,
                "theta_B_deg": 90.0 - base,
                "line_eV": float(e.mean()),
                "dlnE_dtilt_per_rad": float((e[1] - e[0]) / e.mean() / 1e-3),
                "minus_cot_theta_B": float(-1.0 / np.tan(np.radians(90.0 - base))),
            }
        )
    return {
        "material": material,
        "hkl": list(hkl),
        "kinetic_MeV": kinetic_eV / 1e6,
        "theta_obs_deg": theta_obs_deg,
        "rows": rows,
        "dlnE_dstrain": -1.0,
    }


def extinction_rows(material, element, hkl, energies_eV):
    """Symmetric-Bragg extinction depth vs absorption length (sigma polarisation)."""
    info = CRYSTALS[material]
    a = float(info["lattice"]["a"])
    d = a / np.sqrt(sum(h * h for h in hkl))
    n = len(info["basis"]) / float(info["V_cell"])
    rows = []
    for energy in energies_eV:
        lam = 2 * np.pi * HBARC_EV_ANG / energy
        s = lam / (2 * d)
        if s >= 1.0:
            continue
        chi = abs(complex(chi_g(material, hkl, energy)))
        l_ext = lam * s / (2 * np.pi * chi)  # 1/e amplitude depth at the Bragg centre
        l_abs = float(absorption_length_ang(element, energy, n))
        darwin = 2 * chi / np.sin(2 * np.arcsin(s))
        rows.append(
            {
                "photon_eV": float(energy),
                "theta_B_deg": float(np.degrees(np.arcsin(s))),
                "extinction_um": float(l_ext / 1e4),
                "absorption_um": float(l_abs / 1e4),
                "abs_over_ext": float(l_abs / l_ext),
                "darwin_width_urad": float(darwin * 1e6),
            }
        )
    return {"material": material, "hkl": list(hkl), "rows": rows}


def _solver(profile, kinetic_eV):
    from pyrite.montecarlo.channeling import DensityMatrixSolver, electronic_kernel, tds_kernel

    kernel = tds_kernel(profile, kinetic_eV) + electronic_kernel(profile, kinetic_eV)
    return DensityMatrixSolver(profile, kinetic_eV, kernel)


def _well_depth(profile):
    x = np.linspace(0.0, profile.period_ang, 2001)
    m = np.arange(profile.potential_eV.size)
    u = 2 * np.real(
        profile.potential_eV[None, 1:]
        * np.exp(2j * np.pi * m[None, 1:] * x[:, None] / profile.period_ang)
    ).sum(axis=1)
    return float(u.max() - u.min())


def _line_sums(spectrum):
    """Bound->bound yield and yield-weighted centre per transition of one member."""
    lines, y = spectrum.lines, spectrum.line_yield
    centre = lines.forward_energy_eV()
    out = {}
    for up, lo, e, w, kind in zip(lines.upper, lines.lower, centre, y, lines.kind, strict=True):
        if kind != 0:
            continue
        acc = out.setdefault(f"{int(up)}-{int(lo)}", [0.0, 0.0])
        acc[0] += float(w)
        acc[1] += float(w * e)
    return out


def _table(sums):
    return {
        k: {"yield": v[0], "centroid_eV": v[1] / v[0] if v[0] > 0 else None}
        for k, v in sums.items()
    }


def planar_case(material, hkl, kinetic_eV, divergence_rad, thickness_um, strains, n_nodes=4):
    """Line yields vs entrance tilt, arcsine tilt ensembles, and isotropic-strain shifts."""
    start = time.perf_counter()
    profile = strained_planar_profile(material, hkl, LatticeStrain(0.0))
    gamma, beta = kinematics(kinetic_eV)
    depth = _well_depth(profile)
    psi_c = float(np.sqrt(2 * depth / (gamma * beta**2 * M_E_EV)))
    thickness = thickness_um * 1e4
    run = {
        "solver_factory": _solver,
        "divergence_rad": divergence_rad,
        "absorption": False,
        "include_capture": False,
    }

    def ensemble(**kwargs):
        return planar_strain_ensemble(
            material, hkl, kinetic_eV, thickness, np.array([1.0]), 0.0, **run, **kwargs
        )

    aligned = _table(_line_sums(ensemble().members[0][0]))
    keys = sorted(aligned, key=lambda k: -aligned[k]["yield"])[:4]
    scan = {0.0: aligned}
    ensembles = []
    for f in (0.1, 0.3, 1.0):
        ens = ensemble(tilt=QuasiStaticDistribution(0.0, f * psi_c), n_tilt=n_nodes, even_tilt=True)
        for t, row in zip(ens.tilt_rad, ens.members, strict=True):
            scan[float(t)] = _table(_line_sums(row[0]))
        avg = {
            k: float(ens.average(lambda m, k=k: _line_sums(m).get(k, [0.0, 0.0])[0])) for k in keys
        }
        ensembles.append(
            {
                "amplitude_over_psi_c": f,
                "amplitude_mrad": f * psi_c * 1e3,
                "yield_ratio_to_aligned": {k: avg[k] / aligned[k]["yield"] for k in keys},
            }
        )
    shifts = {}
    for eps in strains:
        table = _table(_line_sums(ensemble(strain=QuasiStaticDistribution(eps)).members[0][0]))
        shifts[f"{eps:g}"] = {
            k: (table[k]["centroid_eV"] / aligned[k]["centroid_eV"] - 1.0) / eps
            for k in keys
            if k in table and table[k]["centroid_eV"]
        }
    tilts = sorted(scan)
    return {
        "material": material,
        "hkl": list(hkl),
        "kinetic_MeV": kinetic_eV / 1e6,
        "thickness_um": thickness_um,
        "divergence_mrad": divergence_rad * 1e3,
        "well_depth_eV": depth,
        "psi_c_mrad": psi_c * 1e3,
        "lines": keys,
        "aligned": {k: aligned[k] for k in keys},
        "tilt_scan": [
            {"tilt_mrad": t * 1e3, **{k: scan[t][k]["yield"] for k in keys}} for t in tilts
        ],
        "ensembles": ensembles,
        "dlnE_dstrain": shifts,
        "seconds": time.perf_counter() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-planar", action="store_true")
    args = parser.parse_args(argv)
    record = {
        "issue": 1058,
        "cbs": [
            cbs_case("silicon", 5.4309 / np.sqrt(8), 16.92e6, 5e-3, 0.2e-3),
            cbs_case("diamond", 3.5668 / np.sqrt(8), 9.0e6, 5e-3, 0.3e-3),
            cbs_case("quartz", 3.343, 20.0e6, 1.9e-3, 0.5e-3, frequency_hz=1.024e9),
        ],
        "pxr": [
            pxr_case("silicon", 16.92e6, 90.0, (2, 2, 0)),
            pxr_case("diamond", 9.0e6, 90.0, (2, 2, 0)),
        ],
        "extinction": [
            extinction_rows("silicon", "Si", (1, 1, 1), (2.5e3, 8e3, 17.5e3, 30e3)),
            extinction_rows("silicon", "Si", (2, 2, 0), (8e3, 17.5e3, 30e3)),
            extinction_rows("diamond", "C", (2, 2, 0), (3e3, 8e3, 17.5e3, 30e3)),
        ],
    }
    if not args.skip_planar:
        record["planar"] = [
            planar_case("silicon", (1, 1, 0), 16.92e6, 0.2e-3, 1.0, (1e-3,)),
            planar_case("diamond", (1, 1, 0), 9.0e6, 0.3e-3, 1.0, (1e-3,)),
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(json.dumps(record, indent=1, default=float))


if __name__ == "__main__":
    main()
