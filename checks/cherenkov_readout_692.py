"""Replay disk or native plane spectra through synthetic isolated-pulse detectors.

Use --plane with the complete job 25622 log for native silica histories.
Pass job 25285, optionally followed by 25302 and then 25326, all complete.
For the half-wavelength offset pass --half-offset-disk and its single log.
Use --wide-offset-disk for the radius-3L repeat.
Use --offset-threshold N_BETA for its matching displaced threshold log.
At --offset-threshold 1, optionally append the complete 112-cell log from 25562.
Use --film-energy to compare closed disk energy with both faces and guided modes.
Each plane is an alternative observation of one crossing per pulse. No measured
calibration, feedback bound or production verdict.

Validation: cherenkov-joint-slab-field
Validation: cherenkov-guided-spectrum, cherenkov-joint-face-energy
Validation: cherenkov-offset-disk, cherenkov-disk-energy, optical-instrument-observable
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector

_SHA = "8d095372838de11ea4a7206f703693c0479138ce"
_PLANE_SHA = "fad8670afa44895cd4334e6c9455b2ef74a9b52d"
_THRESHOLD_SHA = "832371bc3b13e8e8f27bf640b682a5dc34b44059"
_RATIOS = (0.98, 1.0, 1.02)
_WIDE_SHA = "828602ef7e9786073e52fc1aa39b732787449488"
_HALF_SHA = "0301018a1bdf40f34fee19a4dea82c1ac12688d7"
_GRID = np.linspace(1.5, 2.5, 17)
_GEOMETRY = dict(
    reference_energy_eV=2,
    beta=0.8,
    index=1.46,
    depth_L=1,
    radius_L=2,
    offset_L=0.25,
    annulus_L=[0.5, 2],
    distances_L=[1, 2],
    clearance_L=0.5,
    energy_columns=["upstream", "downstream", "side", "work"],
)


def _records(path, revision=_SHA):
    lines = path.read_text(encoding="utf-8").splitlines()
    if revision not in lines:
        raise ValueError("missing paired-study revision")
    return [json.loads(line) for line in lines if line.startswith("{")]


def _modes(rows, expected, orders=7):
    result = {}
    for row in rows:
        key = row["cells_per_L"], row["padding_L"], row["energy_eV"]
        if key not in expected or key in result:
            raise ValueError(f"unexpected or duplicate disk sample {key}")
        flux = np.asarray(row["by_abs_m_photons_per_eV"], dtype=float)
        energy = np.asarray(row["by_abs_m_eV_per_eV"], dtype=float)
        if (
            flux.shape != (orders, 2)
            or energy.shape != (orders, 4)
            or not (np.isfinite(flux).all() and np.isfinite(energy).all())
        ):
            raise ValueError(f"invalid modal data at {key}")
        # Check each order before cancellation across modes or energies.
        if not np.allclose(energy[:, :3].sum(axis=1), energy[:, 3], rtol=1e-9, atol=1e-15):
            raise ValueError(f"surface and work disagree at {key}")
        result[key] = np.column_stack((flux, energy))
    if result.keys() != expected:
        raise ValueError("incomplete disk grid")
    return result


def _threshold_refinement(path, geometry):
    rows = _records(path, _THRESHOLD_SHA)
    # Job 25562 uses the same _paired_disk_modes column order but its
    # standalone header omits the column names and it prints no integrals.
    header = geometry.copy()
    del header["energy_columns"]
    if not rows or rows[0] != header:
        raise ValueError("expected job 25562 threshold geometry")
    return _modes(rows[1:], {(112, 1, e) for e in _GRID}, orders=11)


def _load(base, supplement, interleaved, *, half_offset, radius, ratio):
    if half_offset and (interleaved is not None or (supplement is not None and ratio != 1.0)):
        raise ValueError("half-offset study requires a single log")
    if radius not in (2, 3) or (radius == 3 and not half_offset):
        raise ValueError("unsupported offset and radius")
    revision = _WIDE_SHA if radius == 3 else (_HALF_SHA if half_offset else _SHA)
    geometry = _GEOMETRY | {"offset_L": 0.5, "radius_L": radius} if half_offset else _GEOMETRY
    if ratio is not None:
        if radius != 3 or ratio not in _RATIOS:
            raise ValueError("unsupported threshold study")
        revision = _THRESHOLD_SHA
        geometry = geometry | {"beta": ratio / geometry["index"]}
    rows = _records(base, revision)
    if len(rows) != 59 or rows[0] != geometry:
        raise ValueError("expected complete paired-disk log for the displaced geometry")
    for row, nodes in zip(rows[1:3], (1024, 2048), strict=True):
        film = np.asarray(row["photons_per_eV"], dtype=float)
        if (
            row["propagating_nodes"] != nodes
            or row["energy_eV"] != _GRID.tolist()
            or film.shape != (17, 2)
            or not np.all(np.isfinite(film) & (film > 0))
            or not np.allclose(
                np.trapezoid(film, _GRID, axis=0), row["photons"], rtol=1e-12, atol=0
            )
        ):
            raise ValueError("invalid propagating control")
    grids = {(32, 1): _GRID, (32, 2): _GRID[::2], (64, 1): _GRID, (96, 1): _GRID[::2]}
    if half_offset:
        grids[32, 1] = _GRID[::2]
        grids[96, 1] = _GRID
    expected = {(c, p, e) for (c, p), grid in grids.items() for e in grid}
    disk = _modes(
        [r for r in rows[3:] if "energy_eV" in r], expected, orders=11 if half_offset else 7
    )
    for row in rows[3:]:
        if "energies" in row:
            c, p = row["cells_per_L"], row["padding_L"]
            grid = grids.pop((c, p))
            total = np.trapezoid([disk[c, p, e].sum(axis=0) for e in grid], grid, axis=0)
            if row["energies"] != len(grid) or not np.allclose(
                [*total, total[2:5].sum()],
                [*row["photons"], *row["integrated_eV"], row["radiated_eV"]],
                rtol=1e-12,
                atol=0,
            ):
                raise ValueError("inconsistent disk integral")
    if grids:
        raise ValueError("missing disk integral")
    if half_offset and supplement is not None:
        disk.update(_threshold_refinement(supplement, geometry))
    elif supplement is not None:
        expected = {(96, 1, e) for e in _GRID[1::2]} | {(112, 1, e) for e in _GRID[::2]}
        disk.update(_modes(_records(supplement), expected))
    if interleaved is not None:
        if supplement is None:
            raise ValueError("112-cell interleaved samples require job 25302")
        disk.update(_modes(_records(interleaved), {(112, 1, e) for e in _GRID[1::2]}))
    return film, disk, revision, geometry["beta"]


def _readout(grid, spectra, *, native=False):
    """Reduce the energy axis of (..., energy, plane) for isolated pulses."""
    # The disk calibration ends at 2.5 eV. The separate silica curves
    # span 1.5-3 eV with all knots present even on the nine-node grid.
    upper = 3 if native else 2.5
    peak = [1.875, 2.25, 2.625] if native else [1.875, 2, 2.125]
    readings = {}
    for name, knots, efficiency in (
        ("ramp", [1.5, upper], [0.2, 0.8]),
        ("triangle", [1.5, *peak, upper], [0, 0, 1, 0, 0]),
    ):
        detector = CalibratedPulseEnergyDetector(
            np.array(knots), np.array(efficiency), 1e12, f"synthetic-692-{name}"
        )
        pulse = detector.predict_batch(grid, spectra.swapaxes(-1, -2))
        readings[name] = dict(
            response_sha256=pulse.response_sha256,
            absorbed_J=pulse.absorbed_joule_per_pulse.tolist(),
            expected_V=pulse.expected_voltage_v.tolist(),
        )
    return readings


def plane_report(path):
    """Replay the pinned native study with one incident electron per pulse."""
    from checks.cherenkov_joint_692 import _PLANE_CONTROLS, _plane_summary

    records = _records(path, _PLANE_SHA)
    grid = np.linspace(1.5, 3, 33)
    if len(records) != 1 + len(_PLANE_CONTROLS):
        raise ValueError("expected complete native plane study")
    header = records[0]
    if header != dict(
        seed=11,
        thickness_mm=0.001,
        distances_mm=[0.001, 0.002],
        bounds_mm=[0.00025, 0.00225, -0.002, 0.002],
        energy_eV=grid.tolist(),
        rows=[3, 5, 3, 8, 3, 5],
        exit_upstream=[False] * 6,
    ):
        raise ValueError("unexpected native histories or plane geometry")
    controls = []
    resolved = {}
    for row, settings in zip(records[1:], _PLANE_CONTROLS, strict=True):
        config = dict(zip(("method", "nodes", "cells", "padding"), settings, strict=True))
        if any(row.get(k) != v for k, v in config.items()):
            raise ValueError("unexpected plane control")
        spectra = np.asarray(row["photons_per_eV"], dtype=float)
        if spectra.shape != (6, 33, 2) or not np.all(np.isfinite(spectra) & (spectra >= 0)):
            raise ValueError("invalid collected photon spectra")
        resolved[settings] = spectra
        for step in (4, 2, 1):
            energy, samples = grid[::step], spectra[:, ::step]
            band = _plane_summary(samples, energy)
            logged = row["bands"][str(len(energy))]
            for key, value in band.items():
                actual = np.asarray(logged[key])
                if actual.shape != np.shape(value) or not np.allclose(
                    actual, value, rtol=1e-12, atol=0
                ):
                    raise ValueError("inconsistent plane integral or sampling statistics")
            controls.append(
                dict(
                    **config,
                    energies=len(energy),
                    band=band,
                    detector=_readout(energy, samples, native=True),
                )
            )
    # Same propagating modes, aperture pixels and clock. Use the paired
    # band benchmark tolerance for rounded alpha and phase arithmetic.
    if not np.allclose(
        resolved["joint", 128, 2, 2], resolved["reciprocal", 128, 2, 2], rtol=1e-8, atol=0
    ):
        raise ValueError("paired plane spectra disagree on the common mesh")
    return dict(revision=_PLANE_SHA, geometry=header, controls=controls)


def report(
    base,
    supplement=None,
    interleaved=None,
    *,
    half_offset=False,
    radius=2,
    ratio=None,
    film_energy=False,
):
    film, disk, revision, beta = _load(
        base, supplement, interleaved, half_offset=half_offset, radius=radius, ratio=ratio
    )
    controls = {}
    for c, p in sorted({(c, p) for c, p, _ in disk}):
        for stride in (2, 1):
            grid = _GRID[::stride]
            if (c, p, grid[1]) not in disk:
                continue
            modes = np.array([disk[c, p, e] for e in grid])
            samples = modes.sum(axis=1)
            reference = samples[:, :2]
            if np.any(reference <= 0):
                raise ValueError("unresolved disk yield")
            prediction = film[::stride]
            actual = _readout(grid, reference)
            model = _readout(grid, prediction)
            spectral_error = 100 * (prediction / reference - 1)
            # Compare |m| <= 8 against 10 (4 against 6 for the earlier study).
            truncated = modes[:, :-2, :2].sum(axis=1)
            peak = np.argmax(np.abs(spectral_error), axis=0)
            radiated = float(np.trapezoid(samples[:, 2:5].sum(axis=1), grid))
            row = dict(
                revision=revision,
                beta=beta,
                radius_L=radius,
                offset_L=0.5 if half_offset else 0.25,
                max_abs_m=modes.shape[1] - 1,
                max_truncation_change_percent=(100 * np.abs(truncated / reference - 1))
                .max(axis=0)
                .tolist(),
                peak_error_percent=spectral_error[peak, np.arange(2)].tolist(),
                peak_energy_eV=grid[peak].tolist(),
                distances_L=[1, 2],
                cells_per_L=c,
                padding_L=p,
                energies=len(grid),
                disk=actual,
                film=model,
                disk_photons=np.trapezoid(reference, grid, axis=0).tolist(),
                film_photons=np.trapezoid(prediction, grid, axis=0).tolist(),
                radiated_eV=radiated,
                absorbed_error_percent={
                    name: (
                        100 * (np.array(model[name]["absorbed_J"]) / reading["absorbed_J"] - 1)
                    ).tolist()
                    for name, reading in actual.items()
                },
            )

            if film_energy:
                from checks.cherenkov_joint_692 import _film_energy

                if radiated <= 0:
                    raise ValueError("unresolved disk energy")
                if stride not in controls:
                    controls[stride] = _film_energy(grid, 128, beta=beta)
                components = controls[stride]
                total = sum(components.values())
                row["film_energy"] = dict(
                    **components,
                    n_cos=128,
                    total_eV=total,
                    error_percent=100 * (total / radiated - 1),
                )
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("supplement", type=Path, nargs="?")
    parser.add_argument("interleaved", type=Path, nargs="?")
    parser.add_argument("--film-energy", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--plane", action="store_true")
    study.add_argument("--half-offset-disk", action="store_true")
    study.add_argument("--wide-offset-disk", action="store_true")
    study.add_argument("--offset-threshold", type=float, choices=_RATIOS)
    args = parser.parse_args()
    if args.plane:
        if args.supplement or args.interleaved or args.film_energy:
            parser.error("--plane expects one native log and no disk options")
        result = plane_report(args.base)
    else:
        wide = args.wide_offset_disk or args.offset_threshold is not None
        result = list(
            report(
                args.base,
                args.supplement,
                args.interleaved,
                half_offset=args.half_offset_disk or wide,
                radius=3 if wide else 2,
                ratio=args.offset_threshold,
                film_energy=args.film_energy,
            )
        )
    print(json.dumps(result, allow_nan=False, indent=2))
