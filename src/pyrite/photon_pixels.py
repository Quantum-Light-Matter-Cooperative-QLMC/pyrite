"""Sparse ideal-pixel tallies of transported photons."""

import numpy as np

from .photon_observation import _marginal_rtol

PIXEL_MODEL = "ordinary-hit-pixels.v1"
PIXEL_ARRAYS = ("pixel_index", "pixel_counts_per_primary")
ACQUISITION_ARRAYS = ("pixel_acquisition_index", "pixel_acquisition_per_primary")


def pixel_shape(record, n_bins: int) -> tuple[int, int]:
    if set(record) - {"model", "shape", "acquisition"} or record["model"] != PIXEL_MODEL:
        raise ValueError("unsupported photon pixel scoring model")
    shape = tuple(record["shape"])
    if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("photon pixel shape must contain two positive integers")
    ny, nx = shape
    if "acquisition" in record:
        settings = record["acquisition"]["settings"]
        n_bins = max(n_bins, len(settings["measured_edges_eV"]) + 1)
    if ny * nx * (n_bins + 1) > np.iinfo(np.int64).max:
        raise ValueError("photon pixel and energy grid exceeds the index range")
    return ny, nx


def _sparse_bins(pixel, bin_index, nx, n_bins):
    occupied, inverse = np.unique(pixel * n_bins + bin_index, return_inverse=True)
    pixel, bin_index = np.divmod(occupied, n_bins)
    y, x = np.divmod(pixel, nx)
    return np.column_stack((y, x, bin_index)), inverse


def _score_acquisition(record, energy, pixel, nx, weights, n_primaries):
    settings = record["settings"]
    edges = np.asarray(settings["measured_edges_eV"])
    # Report the actual hit energy after the unit-efficiency, energy-preserving
    # response. The side channels follow the shared range-first convention.
    channel = np.searchsorted(edges, energy, side="right") + 2
    channel[energy < settings.get("hit_threshold_eV", 0.0)] = 2
    channel[energy < edges[0]] = 0
    channel[energy >= edges[-1]] = 1
    index, inverse = _sparse_bins(pixel, channel, nx, edges.size + 2)
    return dict(
        pixel_acquisition_index=index,
        pixel_acquisition_per_primary=np.bincount(inverse, weights=weights) / n_primaries,
    )


def score_pixels(score, aperture, record, direct_exits: np.ndarray) -> dict:
    exits = score.histories.exits
    hit = np.asarray(exits["detected"], dtype=bool)
    local = exits["local_ang"][hit]
    ny, nx = record["shape"]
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

    pixel = y * nx + x
    index, inverse = _sparse_bins(pixel, energy_bin, nx, n_bins + 1)
    weights = exits["weight"][hit]
    direct = direct_exits[hit]
    counts = np.column_stack(
        [
            np.bincount(inverse[category], weights=weights[category], minlength=index.shape[0])
            for category in (direct, ~direct)
        ]
    )
    arrays = dict(pixel_index=index, pixel_counts_per_primary=counts / score.n_primaries)
    if "acquisition" in record:
        arrays.update(
            _score_acquisition(record["acquisition"], energy, pixel, nx, weights, score.n_primaries)
        )
    return arrays


def validate_pixels(metadata, arrays) -> tuple[int, int] | None:
    record = metadata["provenance"].get("pixel_scoring")
    present = set(PIXEL_ARRAYS) & arrays.keys()
    if record is None and not (present or set(ACQUISITION_ARRAYS) & arrays.keys()):
        return None
    if record is None or present != set(PIXEL_ARRAYS):
        raise ValueError("incomplete transported photon pixel tally")
    edges = arrays["edges_eV"]
    widths = np.diff(edges)
    n_bins = widths.size
    ny, nx = pixel_shape(record, n_bins)
    index, counts = (arrays[key] for key in PIXEL_ARRAYS)
    energy_bin = _validate_pixel_bins(index, counts, (ny, nx, n_bins + 1), (2,))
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
    _validate_acquisition(record, metadata, arrays, (ny, nx))
    return ny, nx


def _validate_pixel_bins(index, counts, dimensions, trailing_shape):
    if (
        index.dtype.kind != "i"
        or index.ndim != 2
        or index.shape[1] != 3
        or np.any(index < 0)
        or np.any(index >= dimensions)
        or counts.dtype.kind != "f"
        or counts.shape != (index.shape[0], *trailing_shape)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("invalid transported photon pixel tally arrays")
    y, x, channel = index.astype(np.int64, copy=False).T
    _, nx, n_channels = dimensions
    keys = (y * nx + x) * n_channels + channel
    if np.any(np.diff(keys) <= 0):
        raise ValueError("photon pixel index must be sorted and unique")
    return channel


def _validate_acquisition(record, metadata, arrays, shape):
    present = set(ACQUISITION_ARRAYS) & arrays.keys()
    acquisition = record.get("acquisition")
    if acquisition is None and not present:
        return
    if acquisition is None or present != set(ACQUISITION_ARRAYS):
        raise ValueError("incomplete transported photon acquisition")
    index, counts = (arrays[name] for name in ACQUISITION_ARRAYS)
    n_channels = len(acquisition["settings"]["measured_edges_eV"]) + 2
    _validate_pixel_bins(index, counts, (*shape, n_channels), ())
    if not np.isclose(
        np.sum(counts), metadata["detected_per_primary"], rtol=_marginal_rtol(metadata), atol=0
    ):
        raise ValueError("acquisition counts disagree with the photon aperture tally")
