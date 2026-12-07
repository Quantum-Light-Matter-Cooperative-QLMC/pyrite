"""Reduce native Geant4 sampler and attenuation measurements from #1039."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare import (
    ATOMS_ANG3,
    BEAMS_MEV,
    MASS_MEV,
    POINT_ANGLES_DEG,
    TUNGSTEN,
    tsai_cdf,
    two_bs_cdf,
)

from pyrite.materials.attenuation import linear_attenuation_inv_mm
from pyrite.materials.photon_cross_sections import (
    EPDL_TABLE_SHA256,
    photon_cross_sections_ang2,
)
from pyrite.montecarlo.geometry import first_prism_exit


def attenuation(rows):
    energies = np.array([float(row[0]) for row in rows])
    g4_mu = np.array([row[1:] for row in rows], dtype=float)
    py_channels = photon_cross_sections_ang2("W", energies * 1e3)
    py_mu = (
        ATOMS_ANG3
        * 1e7
        * np.column_stack(
            [
                py_channels[name]
                for name in (
                    "photoelectric",
                    "coherent",
                    "incoherent",
                    "pair_nuclear",
                    "pair_electron",
                )
            ]
        )
    )
    py_total = linear_attenuation_inv_mm(TUNGSTEN, energies * 1e3)
    np.testing.assert_allclose(np.sum(py_mu, axis=1), py_total, rtol=1e-12)
    rays = (
        ("axis_at_entrance", [0, 0, 0], [0, 0, 1], 0.1),
        (
            "15deg_midplane",
            [0, 0, 0.05],
            [np.sin(np.deg2rad(15)), 0, np.cos(np.deg2rad(15))],
            0.05 / np.cos(np.deg2rad(15)),
        ),
        ("backward", [0, 0, 0.025], [0, 0, -1], 0.025),
        ("grazing_from_center", [0, 0, 0.05], [1, 0, 0], 5.0),
        ("side_before_face", [4.99, 0, 0.05], [0.8, 0, 0.6], 0.01 / 0.8),
        ("at_exit", [0, 0, 0.1], [0, 0, 1], 0.0),
    )
    distances, faces = first_prism_exit(
        np.array([r[1] for r in rays]) * 1e7,
        np.array([r[2] for r in rays]),
        z_min_ang=0.0,
        z_max_ang=1e6,
        width_ang=1e8,
        height_ang=1e8,
    )
    distances *= 1e-7
    np.testing.assert_allclose(distances, [r[3] for r in rays], atol=1e-14, rtol=1e-13)
    lengths = distances[None, :]
    return {
        "epdl_sha256": EPDL_TABLE_SHA256,
        "photon_keV": energies.tolist(),
        "pyrite_channels": [
            "photoelectric",
            "rayleigh",
            "compton",
            "pair_nuclear",
            "pair_electron",
        ],
        "geant4_channels": ["photoelectric", "rayleigh", "compton", "pair_model"],
        "pyrite_mu_inv_mm": py_mu.tolist(),
        "geant4_mu_inv_mm": g4_mu.tolist(),
        "rays": [
            {
                "name": name,
                "origin_mm": origin,
                "direction": direction,
                "exit_mm": float(distance),
                "face": int(face),
            }
            for (name, origin, direction, _), distance, face in zip(
                rays, distances, faces, strict=True
            )
        ],
        "pyrite_survival": np.exp(-py_total[:, None] * lengths).tolist(),
        "geant4_survival": np.exp(-g4_mu.sum(axis=1)[:, None] * lengths).tolist(),
        "pyrite_survival_no_pair": np.exp(-py_mu[:, :3].sum(axis=1)[:, None] * lengths).tolist(),
        "geant4_survival_no_pair": np.exp(-g4_mu[:, :3].sum(axis=1)[:, None] * lengths).tolist(),
        "zero_attenuation_survival": np.exp(-0.0 * lengths).ravel().tolist(),
    }


def sampler(rows):
    output = {"ModifiedTsai": [], "AngularGen2BS": []}
    for name, beam, photon, angle, count, draws in rows:
        beam, photon, angle = map(float, (beam, photon, angle))
        count, draws = int(count), int(draws)
        theta = np.deg2rad(angle)
        if name == "ModifiedTsai":
            p = float(tsai_cdf(theta, 1 + beam / MASS_MEV))
        else:
            p = two_bs_cdf(beam, photon, theta)
        p = np.clip(p, 0.0, 1.0)
        # Report the binomial error in absolute probability, including rare tails.
        error = float(np.sqrt(p * (1 - p) / draws))
        delta = count / draws - p
        output[name].append(
            {
                "beam_MeV": beam,
                "photon_MeV": photon,
                "theta_deg": angle,
                "count": count,
                "draws": draws,
                "cdf": p,
                "delta": delta,
                "binomial_se": error,
            }
        )
    return output


def reduce(native_path, source_path):
    by_kind = {name: [] for name in ("PIN", "SB", "CDF", "MU")}
    with native_path.open() as stream:
        for kind, *row in csv.reader(stream):
            by_kind[kind].append(row)
    bands = {(str(beam), str(band)) for beam in BEAMS_MEV for band in range(6)}
    sb_keys = [tuple(row[:2]) for row in by_kind["SB"]]
    if len(sb_keys) != len(bands) or set(sb_keys) != bands:
        raise ValueError("missing or duplicate native Seltzer-Berger bands")
    cdf_keys = {tuple(row[:4]) for row in by_kind["CDF"]}
    cdf_size = 2 * len(bands) * (len(POINT_ANGLES_DEG) - 1)
    if len(by_kind["CDF"]) != cdf_size or len(cdf_keys) != cdf_size:
        raise ValueError("missing or duplicate native angular CDF points")
    if len(by_kind["MU"]) != 17:
        raise ValueError("incomplete native attenuation grid")
    if len(by_kind["PIN"]) != 1 or by_kind["PIN"][0][:4] != [
        "1142",
        "eBremSB",
        "ModifiedTsai",
        "0",
    ]:
        raise ValueError("unexpected native Geant4 emission configuration")
    source = json.loads(source_path.read_text())
    sb = []
    for beam, band, sigma in by_kind["SB"]:
        expected = source["beams"][beam]["orders"]["64"][int(band)]["geant4_sdcs_cm2"]
        sb.append(
            {
                "beam_MeV": int(beam),
                "band": int(band),
                "native_cm2": float(sigma),
                "relative_to_split_quadrature": float(sigma) / expected - 1,
            }
        )
    return {
        "sb_integrals": sb,
        "sampler": sampler(by_kind["CDF"]),
        "attenuation": attenuation(by_kind["MU"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(reduce(args.native, args.source), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
