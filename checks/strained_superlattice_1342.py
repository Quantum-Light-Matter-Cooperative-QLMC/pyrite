"""Planar CR of kinked Ge_xSi_{1-x}/Si superlattices against Ashrafi et al. 1991 (#1342).

Research reference, no gate and no production change. Reproduces the 56 MeV
(110) case of Ashrafi, Saenz, Ueberall & Fusina, JOSA B 8, 2513 (1991) with
:mod:`pyrite.montecarlo.channeling.superlattice`:

* ``levels``: channel directions, transverse levels, 1->0 lines, and the
  entry-population extrema of their Fig. 5;
* ``rocking``: the coarse per-layer rocking curve of their Fig. 6;
* ``coherent``: the scattering-free full model against layer thickness, in a
  line band (20-200 keV) and a hard band (0.2-1.2 MeV);
* ``scatter``: ten 2 x 500 A periods with TDS, electronic and alloy-disorder
  scattering at the two channels and midway, beside the scattering-free result.

Run (CPU; the parts are independent and can run side by side)::

    pixi run python checks/strained_superlattice_1342.py --part all --out scratch/1342.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.channeling.bloch import (
    entry_populations,
    longitudinal_kinematics,
    transverse_states,
)
from pyrite.montecarlo.channeling.superlattice import (
    SuperlatticeLayer,
    SuperlatticeSolver,
    coherent_spectrum,
    layer_line_strengths,
    virtual_crystal_profile,
)

KINETIC_EV = 56e6
#: Ashrafi Sec. 2: RMS displacements and strained lattice constants (Si, SiGe, in-plane).
U_RMS = {"Si": 0.076, "Ge": 0.0784}
LATTICE = {0.15: (5.418, 5.478, 5.448), 0.5: (5.390, 5.590, 5.484)}
#: Tight-binding level spacings quoted in Sec. 2 [eV].
PAPER_SPACING = {
    "Si": (5.62, 3.84, 2.77, 2.12, 1.59, 1.20),
    "SiGe x=0.5": (7.01, 5.04, 3.61, 2.77, 2.08, 1.56, 1.13),
}
BANDS_EV = {
    "line_20_200_keV": (20e3, 200e3),
    "wide_20_300_keV": (20e3, 300e3),
    "wide_20_1200_keV": (20e3, 1.2e6),
    "hard_0.2_1.2_MeV": (200e3, 1.2e6),
}
N_CHUNKS = 4
PARTS = ("levels", "rocking", "coherent", "scatter")


def pair(x: float, thickness_ang: float) -> tuple[SuperlatticeLayer, SuperlatticeLayer]:
    si, sige, parallel = LATTICE[x]
    return (
        SuperlatticeLayer({"Si": 1.0}, si, parallel, thickness_ang, U_RMS),
        SuperlatticeLayer({"Si": 1.0 - x, "Ge": x}, sige, parallel, thickness_ang, U_RMS),
    )


def levels() -> dict:
    gamma, beta = longitudinal_kinematics(KINETIC_EV)
    out: dict = {"axes_mrad": {}, "spacing_eV": {}, "line_keV": {}}
    for x in LATTICE:
        for name, layer in zip(("Si", f"SiGe x={x}"), pair(x, 500.0), strict=True):
            states = transverse_states(virtual_crystal_profile(layer), gamma, 0.0)
            spacing = np.diff(states.energies_eV[: states.n_bound])
            key = f"{name} (x={x} stack)" if name == "Si" else name
            out["axes_mrad"][key] = 1e3 * layer.axis_rad
            out["spacing_eV"][key] = spacing.tolist()
            out["line_keV"][key] = (1e-3 * spacing / (1.0 - beta)).tolist()
    out["paper_spacing_eV"] = PAPER_SPACING
    relaxed = virtual_crystal_profile(SuperlatticeLayer({"Si": 1.0}, 5.4307, 5.4307, 500.0, U_RMS))
    theta = np.linspace(0.0, 1e-3, 201)
    population = entry_populations(relaxed, KINETIC_EV, theta)[:, :6]
    out["fig5"] = {
        f"n={n}": {
            "at_zero": float(population[0, n]),
            "maxima_mrad_value": [
                [float(1e3 * theta[i]), float(population[i, n])]
                for i in range(1, theta.size - 1)
                if population[i, n] > max(population[i - 1, n], population[i + 1, n])
                and population[i, n] > 0.03
            ],
        }
        for n in range(6)
    }
    beat = 2.0 * np.pi * HBARC_EV_ANG * beta / out["spacing_eV"]["Si (x=0.15 stack)"][0]
    out["beat_length_1_0_ang"] = beat
    out["natural_fwhm_keV"] = {
        str(t): 3.5e-3 * np.pi * gamma**2 * HBARC_EV_ANG / t for t in (200, 500)
    }
    return out


def rocking() -> dict:
    theta = np.linspace(-4e-3, 4e-3, 321)
    out = {}
    lines = [layer_line_strengths(layer, KINETIC_EV, theta) for layer in pair(0.15, 500.0)]
    total = sum(line.strength.sum(axis=1) for line in lines)
    for name, mask in (("SiGe", theta < 0.0), ("Si", theta > 0.0)):
        weight = total[mask]
        half = theta[mask][weight > 0.5 * weight.max()]
        out[name] = {
            "centroid_mrad": float(1e3 * np.sum(theta[mask] * weight) / weight.sum()),
            "maximum_mrad": float(1e3 * theta[mask][weight.argmax()]),
            "half_maximum_span_mrad": [float(1e3 * half[0]), float(1e3 * half[-1])],
        }
    out["midway_over_peak"] = float(total[theta.size // 2] / total.max())
    out["theta_mrad"], out["strength"] = (1e3 * theta).tolist(), total.tolist()
    return out


def _bands(energy, spectrum) -> dict:
    out = {}
    for name, (low, high) in BANDS_EV.items():
        keep = (energy >= low) & (energy <= high)
        out[name] = np.trapezoid(spectrum[..., keep], energy[keep], axis=-1).tolist()
    return out


def _coherent_case(case) -> dict:
    thickness, repeats, points = case
    energy = np.linspace(20e3, 1.2e6, points)
    theta = np.linspace(-4e-3, 4e-3, 33)
    layers = pair(0.15, thickness)
    spectrum = np.array(
        [coherent_spectrum(layers, KINETIC_EV, t, energy, repeats=repeats).spectrum for t in theta]
    )
    bands = _bands(energy, spectrum)
    return {
        "thickness_ang": thickness,
        "repeats": repeats,
        "theta_mrad": (1e3 * theta).tolist(),
        "photons_per_sr": bands,
        "midway_over_peak": {k: v[theta.size // 2] / max(v) for k, v in bands.items()},
    }


def _scatter_case(case) -> dict:
    angle_mrad, energy = case
    layers = pair(0.15, 500.0)
    kwargs = {"repeats": 10}
    full = SuperlatticeSolver(layers, KINETIC_EV, n_cells=4).spectrum(
        1e-3 * angle_mrad, energy, **kwargs
    )
    bare = coherent_spectrum(layers, KINETIC_EV, 1e-3 * angle_mrad, energy, **kwargs)
    return {
        "angle_mrad": angle_mrad,
        "energy_keV": (1e-3 * energy).tolist(),
        "scattered": full.spectrum.tolist(),
        "coherent": bare.spectrum.tolist(),
        "trace": float(full.layer_trace[-1]),
    }


def coherent(pool) -> list[dict]:
    cases = ((500.0, 1, 119), (500.0, 10, 237), (5000.0, 1, 600), (20000.0, 1, 1181))
    return list(pool.map(_coherent_case, cases))


def scatter(pool) -> list[dict]:
    angles = [1e3 * layer.axis_rad for layer in pair(0.15, 500.0)] + [0.0]
    chunks = np.array_split(np.linspace(20e3, 200e3, 16), N_CHUNKS)
    parts = list(pool.map(_scatter_case, [(a, c) for a in angles for c in chunks]))
    out = []
    for start in range(0, len(parts), N_CHUNKS):
        group = parts[start : start + N_CHUNKS]
        joined = {
            k: [v for part in group for v in part[k]]
            for k in ("energy_keV", "scattered", "coherent")
        }
        out.append({**group[0], **joined})
    energy = np.array(out[0]["energy_keV"])
    for row in out:
        for key in ("scattered", "coherent"):
            row[f"{key}_band"] = float(1e3 * np.trapezoid(row[key], energy))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("all", *PARTS), default="all")
    parser.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    # One BLAS thread per worker; set before the pool spawns.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import multiprocessing

    result: dict = {}
    wanted = PARTS if args.part == "all" else (args.part,)
    with ProcessPoolExecutor(args.jobs, multiprocessing.get_context("spawn")) as pool:
        for part in wanted:
            result[part] = {
                "levels": levels,
                "rocking": rocking,
                "coherent": lambda: coherent(pool),
                "scatter": lambda: scatter(pool),
            }[part]()
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
