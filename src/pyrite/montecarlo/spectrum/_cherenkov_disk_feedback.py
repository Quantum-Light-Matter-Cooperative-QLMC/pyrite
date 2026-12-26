"""Private continuum energy screen for a nondispersive disk.

Validation: cherenkov-disk-feedback
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...materials.crystal import M_E_EV
from ...materials.optical_media import CherenkovMedium
from ._cherenkov_accounting import _joint_energy_bound_eV
from ._cherenkov_field import _crossing


def _require_constant_disk(medium: CherenkovMedium) -> None:
    """Check original interpolation ordinates, including both bracketing knots."""
    lo, hi = medium.band_eV
    if not 1.5 <= lo < hi <= 3.0:
        raise ValueError("disk feedback requires a band within 1.5–3 eV")
    for energy, eps in medium.response.segments:
        if energy[0] <= lo and hi <= energy[-1]:
            first = np.searchsorted(energy, lo, side="right") - 1
            last = np.searchsorted(energy, hi)
            value = eps[first]
            if (
                medium.absorption_basis == "assumed-lossless"
                and value.imag == 0
                and 1.45**2 <= value.real <= 1.47**2
                and np.all(eps[first : last + 1] == value)
            ):
                return
    raise ValueError("disk feedback requires explicit constant lossless index in [1.45, 1.47]")


def _lossless_disk_bound_eV(
    segments: Mapping[str, Any], medium: CherenkovMedium, *, thickness_mm: float, radius_mm: float
) -> float:
    """Screen the total in-band energy of one prescribed electron in eV.

    Poynting balance (Jackson §6.7), unitary Maxwell evolution (De Nittis
    and Lein, arXiv:1710.10148) and the reciprocal film and guided spectra.
    Use compact temporal majorants to compare finite packets before any
    return from the rim. At fixed clearance, a shrinking band need not
    shrink this uniform bound. No extrapolation to dispersive media.

    Validation: cherenkov-disk-feedback
    """
    _require_constant_disk(medium)
    if thickness_mm != 0.001 or not 0 < radius_mm < math.inf:
        raise ValueError("expected 1 µm thickness and positive finite disk radius")
    rows, _, upstream = _crossing(segments, thickness_mm)
    if (
        upstream
        or np.any(rows.direction[:, 2] <= 0)
        or np.any(np.linalg.norm(rows.direction[:, :2], axis=1) > 0.07)
    ):
        raise ValueError("disk feedback requires forward direction within transverse limit 0.07")

    # The disk axis is x=y=0. Convexity makes the two endpoints sufficient.
    start = rows.start_ang[:, :2]
    end = start + rows.length_ang[:, None] * rows.direction[:, :2]
    radial_ang = np.linalg.norm(np.vstack((start, end)), axis=1)
    if radius_mm * 1e7 - radial_ang.max() < 19200:
        raise ValueError("disk feedback requires at least 1.92 µm rim clearance")
    # Linear kinetic energy makes the endpoint speed bounds valid in every
    # clock cell, including the continuations into the exterior vacuum.
    minimum = float(rows.kinetic_end_keV.min() * 1000)
    maximum = float(rows.kinetic_start_keV.max() * 1000)
    gamma = 1 + np.array([minimum, maximum]) / M_E_EV
    inverse_beta = 1 / np.sqrt(1 - gamma**-2)
    if not 1.37 <= inverse_beta[1] <= inverse_beta[0] <= 1.39:
        raise ValueError("disk feedback requires inverse speed c/v in [1.37, 1.39]")

    # Uniform, rounded-up continuum bound from cherenkov-disk-feedback.
    # It replaces all numerical hemisphere integrals, including rim escape.
    return _joint_energy_bound_eV(
        downstream_eV=0.0,
        upstream_eV=0.0,
        remainder_bound_eV=4.60,
        soft_loss_eV=float(np.sum(rows.kinetic_start_keV - rows.kinetic_end_keV) * 1000),
        min_kinetic_eV=minimum,
        max_photon_eV=medium.band_eV[1],
    )


def _screened_disk_passages(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    *,
    n_incident: int,
    thickness_mm: float,
    radius_mm: float,
) -> list[dict[str, np.ndarray]]:
    """Check every primary before returning any CPU rows for optical scoring.

    Apply the Poynting bound in _lossless_disk_bound_eV per passage.
    Never discard an outlying path or offset it with another primary's
    soft loss. Require local, zero-based history IDs in this batch.
    Passing this energy screen gives no detector accuracy guarantee.

    Validation: cherenkov-disk-feedback
    """
    ids = np.asarray(segments.get("electron_id"))
    if (
        isinstance(n_incident, bool)
        or not isinstance(n_incident, (int, np.integer))
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not 0 < n_incident <= ids.size
        or segments.get("Ne", n_incident) != n_incident
    ):
        raise ValueError("expected a positive incident count and integer electron_id rows")
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    starts = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    if sorted_ids[0] != 0 or not np.array_equal(sorted_ids[starts], np.arange(1, n_incident)):
        raise ValueError("expected every incident electron_id from zero through n_incident - 1")
    vacuum = segments.get("vacuum_elec_id")
    if vacuum is not None and np.size(vacuum):
        raise ValueError("grooved transport is outside the disk contract")
    if segments.get("secondary_tracks") is not None:
        raise ValueError("disk feedback requires primary-only transport")

    # Validate row shapes before slicing. A malformed field must never
    # silently disappear just because its leading dimension differs.
    fields = {}
    for key in (
        "electron_id",
        "layer",
        "event_kind",
        "t_start_ang",
        "r_mid",
        "v_hat",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "track_id",
        "generation",
        "channeling_zone",
    ):
        if key in ("track_id", "generation", "channeling_zone") and segments.get(key) is None:
            continue
        values = np.asarray(segments.get(key))
        expected = (ids.size, 3) if key in ("r_mid", "v_hat") else ids.shape
        if values.shape != expected:
            raise ValueError(f"expected {key} rows of shape {expected}")
        fields[key] = values

    paths = []
    for primary, indices in enumerate(np.split(order, starts)):
        path = {key: values[indices] for key, values in fields.items()}
        try:
            _lossless_disk_bound_eV(path, medium, thickness_mm=thickness_mm, radius_mm=radius_mm)
        except ValueError as exc:
            raise ValueError(f"electron_id={primary}: {exc}") from exc
        paths.append(path)
    return paths
