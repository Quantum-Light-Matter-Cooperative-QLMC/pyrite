"""Sparse ideal-pixel tallies of transported photons."""

from dataclasses import dataclass

import numpy as np

PIXEL_MODEL = "ordinary-hit-pixels.v1"
PIXEL_ARRAYS = ("pixel_index", "pixel_counts_per_primary")


@dataclass(frozen=True, slots=True)
class PhotonPixelTally:
    """Nonzero weighted pixel/energy counts in photons per incident electron.

    Each row of `index` is (pixel y, pixel x, energy bin), ordered
    lexicographically. Pixel (0, 0) is the negative-y, negative-x corner.
    Energy indices refer to the parent aperture tally's `edges_eV`; the
    index after the final bin collects all out-of-band hits. The two columns
    of `counts_per_primary` are direct and redistributed yield.
    """

    shape: tuple[int, int]
    index: np.ndarray
    counts_per_primary: np.ndarray


def pixel_shape(record, n_bins: int) -> tuple[int, int]:
    if set(record) != {"model", "shape"} or record["model"] != PIXEL_MODEL:
        raise ValueError("unsupported photon pixel scoring model")
    shape = tuple(record["shape"])
    if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("photon pixel shape must contain two positive integers")
    ny, nx = shape
    if ny * nx * (n_bins + 1) > np.iinfo(np.int64).max:
        raise ValueError("photon pixel and energy grid exceeds the index range")
    return ny, nx


def score_pixels(score, aperture, shape: tuple[int, int], direct_exits: np.ndarray) -> dict:
    exits = score.histories.exits
    hit = np.asarray(exits["detected"], dtype=bool)
    local = exits["local_ang"][hit]
    ny, nx = shape
    # Search in local coordinates so rounding of a rescaled coordinate cannot
    # move a hit across an internal edge. The closed outer faces are included.
    x_edges = np.linspace(-aperture.half_width_ang, aperture.half_width_ang, nx + 1)
    y_edges = np.linspace(-aperture.half_height_ang, aperture.half_height_ang, ny + 1)
    x = np.searchsorted(x_edges[1:-1], local[:, 0], side="right")
    y = np.searchsorted(y_edges[1:-1], local[:, 1], side="right")
    edges = score.edges_eV
    n_bins = len(edges) - 1
    energy = exits["energy_eV"][hit]
    energy_bin = np.searchsorted(edges[1:-1], energy, side="right")
    energy_bin[(energy < edges[0]) | (energy > edges[-1])] = n_bins

    keys = (y * nx + x) * (n_bins + 1) + energy_bin
    occupied, inverse = np.unique(keys, return_inverse=True)
    weights = exits["weight"][hit]
    direct = direct_exits[hit]
    counts = np.column_stack(
        [
            np.bincount(inverse[category], weights=weights[category], minlength=occupied.size)
            for category in (direct, ~direct)
        ]
    )
    pixel, energy_bin = np.divmod(occupied, n_bins + 1)
    y, x = np.divmod(pixel, nx)
    return dict(
        pixel_index=np.column_stack((y, x, energy_bin)),
        pixel_counts_per_primary=counts / score.n_primaries,
    )


def pixels_from_payload(metadata, arrays) -> PhotonPixelTally | None:
    record = metadata["provenance"].get("pixel_scoring")
    present = set(PIXEL_ARRAYS) & arrays.keys()
    if record is None and not present:
        return None
    if record is None or present != set(PIXEL_ARRAYS):
        raise ValueError("incomplete transported photon pixel tally")
    edges = arrays["edges_eV"]
    widths = np.diff(edges)
    n_bins = widths.size
    ny, nx = pixel_shape(record, n_bins)
    index, counts = (arrays[key] for key in PIXEL_ARRAYS)
    if (
        index.dtype.kind != "i"
        or index.ndim != 2
        or index.shape[1] != 3
        or np.any(index < 0)
        or np.any(index >= (ny, nx, n_bins + 1))
        or counts.dtype.kind != "f"
        or counts.shape != (index.shape[0], 2)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("invalid transported photon pixel tally arrays")
    y, x, energy_bin = index.astype(np.int64, copy=False).T
    keys = (y * nx + x) * (n_bins + 1) + energy_bin
    if np.any(np.diff(keys) <= 0):
        raise ValueError("photon pixel index must be sorted and unique")
    direct, redistributed = (
        np.bincount(energy_bin, weights=category, minlength=n_bins + 1) for category in counts.T
    )
    expected = (
        arrays["direct_per_primary_eV"] * widths,
        arrays["redistributed_per_primary_eV"] * widths,
        metadata["unbinned_detected_per_primary"],
    )
    actual = (direct[:-1], redistributed[:-1], direct[-1] + redistributed[-1])
    if any(
        not np.allclose(a, b, rtol=1e-12, atol=0) for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError("pixel sums disagree with the photon aperture tally")
    return PhotonPixelTally((ny, nx), index, counts)
