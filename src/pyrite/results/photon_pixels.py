"""Public view of transported photon pixel and acquisition tallies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..photon_pixels import ACQUISITION_ARRAYS, PIXEL_ARRAYS, validate_pixels

if TYPE_CHECKING:
    from ..instrument.acquisition import AcquisitionBatch
    from ..instrument.observation import Acquisition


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
    _acquisition: _PixelAcquisition | None = None

    def acquire(self, coordinates) -> AcquisitionBatch:
        """Return exposure-scaled counts at the requested integer (row, column) pairs."""
        if self._acquisition is None:
            raise ValueError("the photon pixel tally has no acquisition")
        return self._acquisition.count(self.shape, coordinates)


@dataclass(frozen=True, slots=True)
class _PixelAcquisition:
    settings: Acquisition
    normalization: dict[str, float]
    digest: str
    index: np.ndarray
    counts_per_primary: np.ndarray

    def count(self, shape, coordinates) -> AcquisitionBatch:
        from ..instrument.acquisition import _finish_acquisition

        coordinates = np.asarray(coordinates)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or coordinates.dtype.kind not in "iu"
            or np.any(coordinates < 0)
            or np.any(coordinates >= shape)
        ):
            raise ValueError("coordinates must be integer (row, column) pairs inside the grid")
        coordinates = coordinates.astype(np.int64, copy=False)
        nx = shape[1]
        occupied = self.index[:, 0] * nx + self.index[:, 1]
        pixels = coordinates[:, 0] * nx + coordinates[:, 1]
        start = np.searchsorted(occupied, pixels)
        stop = np.searchsorted(occupied, pixels, side="right")
        n_channels = len(self.settings.measured_edges_eV) + 2
        partition = np.zeros((coordinates.shape[0], n_channels))
        for row, (a, b) in enumerate(zip(start, stop, strict=True)):
            partition[row, self.index[a:b, 2]] = self.counts_per_primary[a:b]
        return _finish_acquisition(
            (partition[:, 3:], partition[:, 0], partition[:, 1], partition[:, 2]),
            self.settings,
            **self.normalization,
            observation_digest=self.digest,
            coordinates=coordinates,
            component="transported-photons",
        )


def acquisition_settings(record) -> tuple[Acquisition, dict[str, float]]:
    from ..instrument.acquisition import MAX_NATIVE_REPORTING_BINS, electron_count
    from ..instrument.observation import Acquisition

    if record["response"] != "ideal-photon-counter.v1":
        raise ValueError("unsupported transported photon acquisition response")
    settings = Acquisition(**record["settings"])
    if len(settings.measured_edges_eV) - 1 > MAX_NATIVE_REPORTING_BINS:
        raise ValueError("photon acquisition exceeds 65,536 reporting bins")
    normalization = {key: record[key] for key in ("rep_rate_hz", "bunch_charge_pc")}
    electron_count(settings, **normalization)
    return settings, normalization


def pixels_from_payload(metadata, arrays) -> PhotonPixelTally | None:
    shape = validate_pixels(metadata, arrays)
    if shape is None:
        return None
    record = metadata["provenance"]["pixel_scoring"].get("acquisition")
    acquisition = None
    if record is not None:
        settings, normalization = acquisition_settings(record)
        index, counts = (arrays[name] for name in ACQUISITION_ARRAYS)
        acquisition = _PixelAcquisition(
            settings, normalization, metadata["observation_identity_digest"], index, counts
        )
    return PhotonPixelTally(shape, *(arrays[name] for name in PIXEL_ARRAYS), acquisition)
