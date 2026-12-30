"""Unmocked channeling on/off detector yields against measured GaAs ratios (#1198).

Nuchter & Sigle, Philos. Mag. A 71, 165 (1995), Fig. 6, measured Ga and As K/L
X-ray ratios against beam tilt ``k_x/g400`` on a GaAs wedge (0-303 nm) at
400 keV and 300 K with a detector 155 deg from the beam. This check runs the
production path for that geometry: ``api.build_case``, native transport with
and without the planar zone, and the runner's ``spec_characteristic`` at the
155 deg direction. ``channeling_gaas_systematic_row.py`` (#1178) tests the zone
kernels alone; here handoff, native scattering, relaxation, line shapes and
photon escape are included.

For line ``c`` the wedge yield is ``Y_c = sum_j w_j N_c(t_j)`` over
Gauss-Legendre thickness nodes and the on/off yield is
``R_c(xi) = Y_c,on(xi) / Y_c,off``. A measured ratio carries one free scale, so
the shape of ``K/L`` is compared with ``R_K(xi) / R_L(xi)`` by ``chi^2`` over
the digitized points. The channeling-off prediction is flat in tilt, so its
``chi^2`` (``flat``) is the null that the zone must beat.

The case is outside the planar admission table and runs with
``admission="accept-inaccurate"``. It runs at the zone's fixed 293.15 K, not
300 K. The beam lies in (010), 8 deg from [100], away from the zone axis;
only the systematic row is modelled. Detector response is not applied.

    pixi run python checks/channeling_gaas_detector_on_off.py --workers 2 \
        --json docs/validation/check-records/planar-zone/gaas400-detector-on-off-1198.json

Report only: exit 0 when every number is finite, 1 otherwise.

Validation: cr-channeling-detector-components
"""

from __future__ import annotations

import argparse
import json
import runpy
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV

ROW = runpy.run_path(str(Path(__file__).with_name("channeling_gaas_systematic_row.py")))
load_ratios = ROW["load_ratios"]
LATTICE_ANG, IN_PLANE_DEG, DETECTOR_DEG = 5.6533, 8.0, 155.0
#: Photon windows [eV]. ``Ga-L`` holds Ga L-alpha only: As Ll (1120 eV) and
#: L-eta (1155 eV) overlap the rest of the Ga L family, EADL overstates those
#: branches several-fold, and As yields move against Ga near alignment.
#: ``Ga-L-band`` is the blended family, recorded to show the effect.
WINDOWS = {
    "Ga-K": (9150.0, 9350.0),
    "As-K": (10400.0, 10650.0),
    "Ga-L": (1075.0, 1107.0),
    "As-L": (1240.0, 1380.0),
    "Ga-L-band": (1060.0, 1180.0),
}
GRID_EV = np.concatenate([np.arange(1000.0, 1500.0, 5.0), np.arange(9000.0, 11000.0, 10.0)])


def beam_tilt_deg(xi: float) -> tuple[float, float]:
    """Slab polar and azimuthal tilt [deg] for ``k_x/g400 = xi`` off (010).

    Validation: cr-channeling-detector-components
    """
    kinetic = ROW["KINETIC_EV"]
    p_inv_ang = np.sqrt(kinetic * (kinetic + 2.0 * M_E_EV)) / HBARC_EV_ANG
    across = xi * 8.0 * np.pi / LATTICE_ANG / p_inv_ang
    along = np.sqrt(1.0 - across**2)
    in_plane = np.deg2rad(IN_PLANE_DEG)
    polar = np.arccos(along * np.cos(in_plane))
    return float(np.rad2deg(polar)), float(np.rad2deg(np.arctan2(across, along * np.sin(in_plane))))


def build_case(
    xi: float,
    thickness_ang: float,
    *,
    channeling: bool,
    histories: int,
    basis: int = 8,
    limit_unused_scoring: bool = False,
) -> dict:
    """Runner case for one tilt and thickness; ``channeling=False`` drops the zone."""
    import pyrite as pr
    from pyrite import api
    from pyrite.config import CxrReflections, FixedSampling, RadiationNumerics
    from pyrite.detectors import EnergyBins, PointDetector

    polar, azimuth = beam_tilt_deg(xi)
    zone = pr.Channeling(
        "planar",
        plane=(0, 1, 0),
        numerics=pr.ChannelingNumerics(basis_size=basis, bloch_cells=16, step_ang=10.0),
        admission="accept-inaccurate",
    )
    scene = pr.Scene(
        pr.Beam(energy_keV=400.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "gaas",
            thickness_ang=thickness_ang,
            tilt_deg=polar,
            tilt_azim_deg=azimuth,
            footprint=pr.geometry.Footprint(5.0, 5.0),
        ),
        PointDetector(DETECTOR_DEG) if limit_unused_scoring else pr.Detector(DETECTOR_DEG),
        physics=pr.Physics(radiative_model="uncoupled"),
        channeling=zone if channeling else None,
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=histories, brem_histories=histories),
        radiation=RadiationNumerics(
            energy_bins=EnergyBins(cxr=GRID_EV, brem=np.array([5000.0, 10000.0])),
            # Fix the same four Kossel families without a yield search for PXR.
            cxr_reflections=CxrReflections(n_families=4 if limit_unused_scoring else None),
        ),
    )
    case = api.build_case(scene, numerics).to_dict()
    case["line_quadrature"] = "bin-mean"
    return case


def line_yields(
    xi: float,
    thickness_ang: float,
    channeling: bool,
    histories: int,
    basis: int = 8,
    *,
    limit_unused_scoring: bool = False,
) -> list[float]:
    """Band yields [photons/sr/electron] of ``WINDOWS`` from the live runner."""
    from pyrite.montecarlo import runner

    case = build_case(
        xi,
        thickness_ang,
        channeling=channeling,
        histories=histories,
        basis=basis,
        limit_unused_scoring=limit_unused_scoring,
    )
    spectrum = np.asarray(
        runner._spectrum_case(case, runner._transport_case(case))["spec_characteristic"]
    )
    out = []
    for low, high in WINDOWS.values():
        keep = (GRID_EV >= low) & (GRID_EV <= high)
        out.append(float(np.trapezoid(spectrum[keep], GRID_EV[keep])))
    return out


def wedge_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre thickness nodes [angstrom] and weights on the wedge."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return 0.5 * ROW["THICKNESS_ANG"] * (nodes + 1.0), 0.5 * weights


def on_off_ratios(
    xis,
    order: int,
    histories: int,
    basis: int = 8,
    mapper=map,
    *,
    limit_unused_scoring: bool = False,
) -> np.ndarray:
    """Wedge-averaged ``R[xi, line]``; the off arm is taken once, at ``xi = 0``.

    Its values are constants that the free scale absorbs. Without the zone the
    yields are flat in tilt to 4e-4, except As-K (up to 1.4%).

    The regression test can omit the angular average of zone radiation
    and the automatic PXR search. Characteristic emission uses only the
    central direction and the original Kossel reflections.

    Validation: cr-channeling-detector-components
    """
    depths, weights = wedge_nodes(order)
    jobs = [(0.0, float(t), False) for t in depths]
    jobs += [(float(x), float(t), True) for x in xis for t in depths]
    columns = [list(c) for c in zip(*jobs, strict=True)]
    score = partial(line_yields, limit_unused_scoring=True) if limit_unused_scoring else line_yields
    rows = list(mapper(score, *columns, repeat(histories), repeat(basis)))
    yields = np.asarray(rows).reshape(len(xis) + 1, order, len(WINDOWS))
    wedge = np.einsum("j,xjl->xl", weights, yields)
    return wedge[1:] / wedge[0]


def shape_chi2(xis, curve, points: np.ndarray) -> tuple[float, float]:
    """``chi^2`` per point and fitted scale of ``curve(xi)`` against measured points."""
    model = np.interp(points[:, 0], xis, curve)
    w = 1.0 / points[:, 2] ** 2
    scale = float(np.sum(w * model * points[:, 1]) / np.sum(w * model**2))
    return float(np.sum(w * (scale * model - points[:, 1]) ** 2) / len(points)), scale


def compare(xis, on_off: np.ndarray) -> dict:
    """Every measured ratio against the on/off shape and the flat off arm."""
    tags = list(WINDOWS)
    out = {}
    measured = load_ratios()
    measured["Ga-K/Ga-L-band"] = measured["Ga-K/Ga-L"]
    for name, points in measured.items():
        num, den = (tags.index(tag) for tag in name.split("/"))
        curve = on_off[:, num] / on_off[:, den]
        chi2, scale = shape_chi2(xis, curve, points)
        flat, _ = shape_chi2(xis, np.ones(len(xis)), points)
        out[name] = {
            "points": len(points),
            "chi2_per_point": chi2,
            "flat_chi2_per_point": flat,
            "scale": scale,
            "curve": [float(v) for v in curve],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the tilt scan, compare with Fig. 6 and record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step", type=float, default=0.125, help="tilt step in k_x/g400")
    parser.add_argument("--order", type=int, default=4, help="wedge thickness nodes")
    parser.add_argument("--histories", type=int, default=200)
    parser.add_argument("--basis", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2, help="about 3 GB each")
    parser.add_argument("--json", default=None, help="write the record here")
    args = parser.parse_args(argv)
    xis = np.arange(0.0, 1.75 + 0.5 * args.step, args.step)
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        on_off = on_off_ratios(xis, args.order, args.histories, args.basis, pool.map)
    ratios = compare(xis, on_off)
    seconds = time.perf_counter() - start
    print(f"{len(xis)} tilts x {args.order} thicknesses, {seconds:.0f} s")
    for name, row in ratios.items():
        print(
            f"  {name:14s} chi2/N {row['chi2_per_point']:6.2f}  flat {row['flat_chi2_per_point']:6.2f}"
        )
    if args.json:
        record = {
            "claim": "cr-channeling-detector-components",
            "issue": 1198,
            "settings": {k: v for k, v in vars(args).items() if k != "json"},
            "seconds": seconds,
            "k_x_over_g400": [float(x) for x in xis],
            "on_off": {tag: [float(v) for v in on_off[:, i]] for i, tag in enumerate(WINDOWS)},
            "ratios": ratios,
        }
        Path(args.json).write_text(json.dumps(record, indent=1) + "\n")
    return 0 if np.isfinite(on_off).all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
