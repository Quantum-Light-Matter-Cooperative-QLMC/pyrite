"""Read checked spectra and reduce their configured energy bands."""

import numpy as np

from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.spectrum._characteristic_profiles import _energy_bin_edges_and_widths
from pyrite.results.spectral_support import rebin_bin_means


def integrate(grid, values, low, high, method):
    if method == "bin_mass":
        edges, _ = _energy_bin_edges_and_widths(grid)
        return float(rebin_bin_means(edges, values, (low, high), boundary="raise").mass[0])
    if method != "trapezoid" or not grid[0] <= low < high <= grid[-1]:
        raise ValueError("invalid integration method or band outside spectrum")
    inside = (grid > low) & (grid < high)
    left, right = np.interp([low, high], grid, values)
    return float(np.trapezoid(np.r_[left, values[inside], right], np.r_[low, grid[inside], high]))


def scores(fields, observables):
    result = {
        name: integrate(fields[row["grid"]], fields[row["field"]], *row["band_eV"], row["method"])
        for name, row in observables.items()
    }
    if not all(np.isfinite(tuple(result.values()))):
        raise FloatingPointError("nonfinite observable")
    return result


def read_fields(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"artifact digest mismatch: {path}")
    with np.load(path, allow_pickle=False) as artifact:
        fields = {name: artifact[name] for name in artifact.files}
    if not all(np.isfinite(field).all() for field in fields.values()):
        raise FloatingPointError(f"nonfinite spectrum: {path}")
    return fields


def check_centers(values, centers, observables):
    for name, value in values.items():
        np.testing.assert_allclose(value, centers[name], atol=1e-25, rtol=observables[name]["rtol"])


def write_output(run, offsets, records, decision, observables):
    arrays = [
        read_fields(run / f"{offset}-output.npz", item["matched_output"]["spectrum_sha256"])
        for offset, item in zip(offsets[: len(records)], records, strict=True)
    ]
    pooled = {}
    grids = {row["grid"] for row in observables.values()} | {"E_grid", "E_grid_brem"}
    for key in arrays[0]:
        if key in grids:
            for row in arrays[1:]:
                np.testing.assert_array_equal(row[key], arrays[0][key])
            pooled[key] = arrays[0][key]
        else:
            pooled[key] = np.mean([row[key] for row in arrays], axis=0)
    path = run / "pooled.npz"
    np.savez(path, **pooled)
    digest = file_sha256(path)
    centers = {
        name: row["certificate"]["output_center"] for name, row in decision["statistics"].items()
    }
    check_centers(scores(read_fields(path, digest), observables), centers, observables)
    return digest
