"""Remote CPU comparison of propagating and Maxwell flux through a rectangle.

Use the silica response, band and downstream windows of job 25622 with
one prescribed, straight 230 keV electron crossing at constant speed.
The rim is circular. The extended-film control includes evanescent waves.
The Maxwell comparison covers one crossing. No calibration or production verdict.
Use --refine remotely for the 65-energy study at 128 and 160 cells/µm.
Use --compare LOG locally with the complete pinned run from 1402f1adee38.
Add --refinement LOG for the matching study from f82ee5bea401.
Add --native LOG for transported-path sensitivity from fad8670afa44.

Validation: cherenkov-disk-rectangle, cherenkov-finite-disk
Validation: cherenkov-joint-slab-field, optical-instrument-observable
"""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.cherenkov_readout_692 import _readout, _records, plane_report
from pyrite.materials.crystal import M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from tests.montecarlo.spectrum.test_cherenkov_disk import _normal_passage
from tests.montecarlo.spectrum.test_cherenkov_disk_rectangle import (
    _BOUNDS_UM,
    _DISTANCES_UM,
    _disk_rectangle,
)
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import _rectangle_photons

_FINE_GRID = np.linspace(1.5, 3.0, 65)
_GRID = _FINE_GRID[::2]
_FFT = ((128, 2), (128, 4), (256, 4))
_MESHES = ((64, 1, 2), (64, 2, 2), (96, 1, 2), (128, 1, 1))
_RADII = (None, 2, 4)
_KINETIC_EV = 230_000
_BETA = float(np.sqrt(1 - (1 + _KINETIC_EV / M_E_EV) ** -2))


def _propagating(medium, energy, nodes, padding):
    depth_mm = 0.001
    passage = _normal_passage(depth_mm, _BETA)

    def field(nx, ny):
        return _joint_slab_field(
            passage,
            medium,
            nx,
            ny,
            energy_eV=energy,
            thickness_mm=depth_mm,
            subdivisions=1,
        )

    return [
        _rectangle_photons(
            field, energy, distance * 1e-3, nodes, np.array(_BOUNDS_UM) * 1e-3, padding=padding
        )
        for distance in _DISTANCES_UM
    ]


def _record(grid, values, **settings):
    spectrum = np.asarray(values)
    if spectrum.shape != (len(grid), 2) or not np.isfinite(spectrum).all():
        raise ValueError("expected a finite spectrum for each of two planes")
    # Keep the signed Maxwell values. Negative flux cannot be fed to
    # an energy-integrating detector or silently clipped to zero.
    bands = {}
    for count in (9, 17, 33, 65):
        if count > len(grid):
            continue
        step = (len(grid) - 1) // (count - 1)
        energy, samples = grid[::step], spectrum[::step]
        bands[count] = dict(
            photons=np.trapezoid(samples, energy, axis=0).tolist(),
            detector=_readout(energy, samples, native=True) if np.all(samples >= 0) else None,
        )
    return dict(**settings, energy_eV=grid.tolist(), photons_per_eV=spectrum.tolist(), bands=bands)


def _header(medium, energy, index):
    return dict(
        kinetic_eV=_KINETIC_EV,
        beta=_BETA,
        medium_digest=medium.digest,
        depth_um=1,
        bounds_um=_BOUNDS_UM,
        distances_um=_DISTANCES_UM,
        energy_eV=energy.tolist(),
        n=index.real.tolist(),
        kappa=index.imag.tolist(),
    )


def _controls(refine):
    if refine:
        return _FINE_GRID, ((256, 4),), ((128, 1, 1), (160, 1, 1))
    return _GRID, _FFT, _MESHES


def study(*, refine=False):
    energies, fft, meshes = _controls(refine)
    medium = fused_silica_cherenkov_medium((_GRID[0], _GRID[-1]))
    index = np.sqrt(medium.response.epsilon(energies))
    yield _header(medium, energies, index)
    for nodes, padding in fft:
        values = [_propagating(medium, e, nodes, padding) for e in energies]
        yield _record(energies, values, nodes=nodes, fft_padding=padding)

    for cells, pad, stride in meshes:
        grid = energies[::stride]
        for radius in _RADII:
            values = [
                _disk_rectangle(
                    energy_eV=e,
                    index=n,
                    beta=_BETA,
                    radius_um=radius,
                    cells_per_um=cells,
                    padding_um=pad,
                )
                for e, n in zip(grid, index[::stride], strict=True)
            ]
            yield _record(grid, values, cells_per_um=cells, padding_um=pad, radius_um=radius)


_REVISION = "1402f1adee38e2b8ac0c696d3107635f7b913a2e"
_REFINEMENT_REVISION = "f82ee5bea401634a9103994903b3733beda49d8d"


def _same_pair(logged, expected):
    return np.shape(logged) == (2,) and np.allclose(logged, expected, rtol=1e-12, atol=0)


def _verified_spectra(path, *, refine=False):
    """Validate the pinned study before joining predictions and references."""
    rows = _records(path, _REFINEMENT_REVISION if refine else _REVISION)
    energy, fft, meshes = _controls(refine)
    grids = {("fft", nodes, pad): energy for nodes, pad in fft}
    grids.update(
        {
            (radius, cells, pad): energy[::stride]
            for radius in _RADII
            for cells, pad, stride in meshes
        }
    )
    if len(rows) != 1 + len(grids):
        raise ValueError("expected the complete rectangle study")
    medium = fused_silica_cherenkov_medium((_GRID[0], _GRID[-1]))
    expected_header = _header(medium, energy, np.sqrt(medium.response.epsilon(energy)))
    header = rows[0]
    # Pin the digest exactly. Allow roundoff in the complex square
    # root of epsilon on different CPUs, without relaxing the grid.
    for key in ("n", "kappa"):
        observed = np.asarray(header.pop(key))
        if observed.shape != energy.shape or not np.allclose(
            observed, expected_header.pop(key), rtol=1e-14, atol=0
        ):
            raise ValueError("inconsistent optical index")
    if header != json.loads(json.dumps(expected_header)):
        raise ValueError("unexpected rectangle geometry, speed or silica response")
    spectra = {}
    for row in rows[1:]:
        if "nodes" in row:
            key = ("fft", row["nodes"], row["fft_padding"])
        else:
            key = (row["radius_um"], row["cells_per_um"], row["padding_um"])
        if key not in grids:
            raise ValueError("unknown or duplicate control")
        grid = grids.pop(key)
        if row["energy_eV"] != grid.tolist():
            raise ValueError("unexpected energy grid")
        samples = np.asarray(row["photons_per_eV"], dtype=float)
        expected = _record(grid, samples)
        if np.any(samples <= 0):
            raise ValueError("relative study requires positive spectra on both planes")
        if row["bands"].keys() != {str(n) for n in expected["bands"]}:
            raise ValueError("unexpected band grids")
        for n, band in expected["bands"].items():
            logged = row["bands"][str(n)]
            if not _same_pair(logged["photons"], band["photons"]):
                raise ValueError("inconsistent band integral")
            for name, pulse in band["detector"].items():
                actual = logged["detector"][name]
                if actual["response_sha256"] != pulse["response_sha256"] or any(
                    not _same_pair(actual[k], pulse[k]) for k in ("absorbed_J", "expected_V")
                ):
                    raise ValueError("inconsistent synthetic pulse response")
        spectra[key] = samples
    return spectra


def _percent(first, second):
    return 100 * (np.asarray(first) / np.asarray(second) - 1)


def _compare(grid, first, second):
    """Signed percentages at both distances, always relative to the second spectrum."""

    error = _percent(first, second)
    peak = np.argmax(np.abs(error), axis=0)
    a, b = (_readout(grid, s, native=True) for s in (first, second))
    return dict(
        energies=len(grid),
        band_percent=_percent(
            np.trapezoid(first, grid, axis=0), np.trapezoid(second, grid, axis=0)
        ).tolist(),
        peak_percent=error[peak, np.arange(2)].tolist(),
        peak_eV=grid[peak].tolist(),
        absorbed_percent={
            name: _percent(a[name]["absorbed_J"], b[name]["absorbed_J"]).tolist() for name in a
        },
    )


def _paired_rim(samples, radius, *, refine=False):
    """Difference of disk/film percentages, varying just one resolution at a time."""
    energy, _, meshes = _controls(refine)
    # Match the mesh comparison at 17 energies in the original run,
    # 65 in the refinement. Vary quadrature at fixed mesh separately.
    common = max(step for _, _, step in meshes)
    levels = {}
    changes = {}
    previous = None
    for cells, pad, step in meshes:
        if pad != 1:
            continue
        disk = samples[radius, cells, pad]
        film = samples[None, cells, pad]
        bands = {}
        for stride in (2, 1) if step == 1 else (2,):
            grid = energy[::stride]
            skip = stride // step
            pair = _compare(grid, disk[::skip], film[::skip])
            levels[f"{cells}cells_{len(grid)}energies"] = pair
            bands[stride] = np.asarray(pair["band_percent"])
        if step == 1:
            changes[f"quadrature_{cells}cells"] = dict(band_pp=(bands[1] - bands[2]).tolist())
        ratio = (disk / film)[:: common // step]
        if previous is not None:
            last, old_band, old_ratio = previous
            changes[f"mesh_{last}_to_{cells}"] = dict(
                band_pp=(bands[common] - old_band).tolist(),
                max_abs_spectral_pp=(100 * np.max(np.abs(ratio - old_ratio), axis=0)).tolist(),
            )
        previous = cells, bands[common], ratio
    return dict(disk_over_film=levels, changes=changes)


def _refinement(samples, path):
    refined = _verified_spectra(path, refine=True)
    for key in samples.keys() & refined.keys():
        if not np.allclose(refined[key][::2], samples[key], rtol=1e-12, atol=0):
            raise ValueError(f"shared spectrum changed for {key}")
    result = {}
    for radius in _RADII:
        fine = refined[radius, 160, 1]
        name = "film" if radius is None else f"disk_{radius}um"
        result[name] = dict(
            prediction_over_reference=[
                _compare(_FINE_GRID[::step], refined["fft", 256, 4][::step], fine[::step])
                for step in (2, 1)
            ],
            mesh_128_over_160=_compare(_FINE_GRID, refined[radius, 128, 1], fine),
        )
        if radius is not None:
            result[name]["paired_rim"] = _paired_rim(refined, radius, refine=True)
    return dict(revision=_REFINEMENT_REVISION, maxwell=result)


def _path_sensitivity(samples, path):
    """Compare two propagating predictions. Only the transported paths are random."""
    native = plane_report(path)
    controls = []
    for row in native["controls"]:
        if (row["method"], row["nodes"], row["cells"], row["energies"]) != ("joint", 128, 2, 33):
            continue
        padding = row["padding"]
        straight = _record(_GRID, samples["fft", 128, padding])["bands"][33]
        # Each primary is a single sample, even though it contributes
        # to both planes and all 33 energies.
        change = _percent(row["band"]["photons"], straight["photons"])
        controls.append(
            dict(
                fft_padding=padding,
                straight_photons=straight["photons"],
                per_primary_percent=change.tolist(),
                mean_percent=change.mean(axis=0).tolist(),
                sem_pp=(change.std(axis=0, ddof=1) / np.sqrt(len(change))).tolist(),
                absorbed_percent={
                    name: _percent(
                        row["detector"][name]["absorbed_J"], pulse["absorbed_J"]
                    ).tolist()
                    for name, pulse in straight["detector"].items()
                },
            )
        )
    return dict(revision=native["revision"], controls=controls)


def compare(path, *, refinement=None, native=None):
    """Keep rim, mode truncation and numerical sensitivities separate."""
    samples = _verified_spectra(path)
    p = samples["fft", 256, 4]
    film = samples[None, 128, 1]
    result = {
        "revision": _REVISION,
        "distances_um": _DISTANCES_UM,
        "fft_padding_2_over_4": _compare(_GRID, samples["fft", 128, 2], samples["fft", 128, 4]),
        "fft_nodes_128_over_256": _compare(_GRID, samples["fft", 128, 4], p),
        "maxwell": {},
    }
    for radius in _RADII:
        fine = samples[radius, 128, 1]
        name = "film" if radius is None else f"disk_{radius}um"
        result["maxwell"][name] = dict(
            prediction_over_reference=[
                _compare(_GRID[::step], p[::step], fine[::step]) for step in (4, 2, 1)
            ],
            reference_over_film=_compare(_GRID, fine, film) if radius is not None else None,
            mesh_64_over_96=_compare(_GRID[::2], samples[radius, 64, 1], samples[radius, 96, 1]),
            mesh_96_over_128=_compare(_GRID[::2], samples[radius, 96, 1], fine[::2]),
            absorber_1_over_2=_compare(_GRID[::2], samples[radius, 64, 1], samples[radius, 64, 2]),
        )
        if radius is not None:
            result["maxwell"][name]["paired_rim"] = _paired_rim(samples, radius)
    if refinement is not None:
        result["refinement"] = _refinement(samples, refinement)
    if native is not None:
        result["transported_over_straight"] = _path_sensitivity(samples, native)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine", action="store_true")
    mode.add_argument("--compare", type=Path, metavar="LOG")
    parser.add_argument("--refinement", type=Path, metavar="LOG")
    parser.add_argument("--native", type=Path, metavar="LOG")
    args = parser.parse_args()
    if args.native and not args.compare:
        parser.error("--native requires --compare")
    if args.refinement and not args.compare:
        parser.error("--refinement requires --compare")
    if args.compare:
        print(
            json.dumps(
                compare(args.compare, refinement=args.refinement, native=args.native),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        for record in study(refine=args.refine):
            print(json.dumps(record, allow_nan=False), flush=True)
