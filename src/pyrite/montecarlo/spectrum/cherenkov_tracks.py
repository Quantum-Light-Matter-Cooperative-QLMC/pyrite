r"""Frank--Tamm Cherenkov source integrated along transported charged tracks (#692).

Stage 2 of the production Cherenkov contract
(``docs/research/physics/production-cherenkov.md``): the *internal* source
of electron and positron histories in one homogeneous weak-loss dielectric
layer, before any absorption, boundary or detector factor.

Each ``energy_model="midpoint"`` transport row is one straight piece of track
of length ``L`` along a constant direction, whose kinetic energy falls
continuously from ``E_start_keV`` to ``E_end_keV`` (hard losses sit between
rows). Inside a row the kinetic energy, hence the Lorentz factor ``gamma``,
is taken linear in path length, the only interpolation the stored endpoints
support. The local Frank--Tamm law
(Validation: frank-tamm-homogeneous-dielectric) then integrates in closed form:

.. math::

    \frac{dN_r}{dE} = \frac{\alpha z^2}{\hbar c}\,
    \frac{L}{|\gamma_1-\gamma_0|}\int_{\max(\gamma_{lo},\gamma_t)}^{\gamma_{hi}}
    \left(1-\frac{\gamma^2}{(\gamma^2-1)\,n^2(E)}\right)d\gamma,
    \qquad \gamma_t^2 = \frac{n^2}{n^2-1},

    \int\left(1-\frac{\gamma^2}{(\gamma^2-1)n^2}\right)d\gamma
    = \gamma - \frac{1}{n^2}\left(\gamma + \tfrac12\ln\frac{\gamma-1}{\gamma+1}\right),

with ``gamma_lo``/``gamma_hi`` the row's smaller/larger endpoint, ``gamma_t``
the per-photon-energy threshold (no emission where ``n <= 1``), and the
``gamma_0 = gamma_1`` limit equal to the constant-speed law times ``L``.
The dispersive threshold is crossed exactly inside a row, and splitting a
row at any interior point of its linear interpolation leaves the sum
unchanged, so substep segmentation and batching cannot double count.

Normalization: photons per eV of photon energy per *incident primary*,
dividing by the caller's incident count including zero-yield primaries.
Secondary electrons and positrons are analog (unit weight) tracks of their
primary's history and add with charge number ``z = 1``. The scorer draws no
random numbers.

Electron/positron rows only (rest energy ``m_e c^2``); only transported
tracks radiate, so delta rays deposited locally (below the secondary
threshold, or all of them without secondary transport) add no light.
Validity gates (refused, not clipped): midpoint rows only; grooved or
channeling-zone rows; photon grid outside the bound medium band; emitted in-band optical energy above ``max_energy_fraction`` of
the soft (continuous) loss of the scored rows, since the transport does not
feed radiation back; largest photon energy above ``max_recoil_fraction`` of
the smallest radiating kinetic energy (single-photon recoil). Interface and
transition radiation, escape, absorption and detection are out of scope.

Validation: cherenkov-track-integration
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...materials.crystal import M_E_EV
from ...materials.optical_media import CherenkovMedium
from ..transport.events import EVENT_GROOVE_SURFACE
from .cherenkov import FRANK_TAMM_PER_EV_M, gated_refractive_index

__all__ = [
    "CHERENKOV_TRACK_MODEL",
    "DEFAULT_MAX_ENERGY_FRACTION",
    "DEFAULT_MAX_RECOIL_FRACTION",
    "CherenkovTrackRows",
    "CherenkovTrackSource",
    "cherenkov_track_rows",
    "cherenkov_track_source",
    "row_cherenkov_yield",
]

#: Identity of the track-integrated source: linear-gamma rows, closed form.
CHERENKOV_TRACK_MODEL = "frank-tamm-track-linear-gamma-v1"
#: Largest allowed in-band optical energy / soft loss of the scored rows.
DEFAULT_MAX_ENERGY_FRACTION = 1e-2
#: Largest allowed photon energy / smallest radiating kinetic energy.
DEFAULT_MAX_RECOIL_FRACTION = 1e-3
_LAUNCH_POSITRON = 3  # transport.secondaries.LAUNCH_POSITRON
_ROW_CHUNK = 1 << 15


def _host(a: Any) -> np.ndarray:
    return a.get() if hasattr(a, "get") else np.asarray(a)


@dataclass(frozen=True)
class CherenkovTrackRows:
    """Transport rows inside the Cherenkov layer, in input order.

    ``start_ang`` is each row's start point ``(n, 3)`` [Angstrom] and
    ``direction`` its constant unit direction; ``length_ang`` [Angstrom];
    ``kinetic_start_keV``/``kinetic_end_keV`` the continuous-loss endpoints;
    ``charge`` ``-1``/``+1``; ``primary`` True on generation-0 rows;
    ``electron_id`` the primary history.
    """

    electron_id: np.ndarray
    track_id: np.ndarray
    primary: np.ndarray
    charge: np.ndarray
    start_ang: np.ndarray
    direction: np.ndarray
    length_ang: np.ndarray
    kinetic_start_keV: np.ndarray
    kinetic_end_keV: np.ndarray

    def __len__(self) -> int:
        return int(self.length_ang.size)


def _charges(segments: Mapping[str, Any], track: np.ndarray) -> np.ndarray:
    tracks = segments.get("secondary_tracks")
    if tracks is None or "launch_kind" not in tracks or track.size == 0:
        return np.full(track.size, -1, dtype=np.int8)
    ids = _host(tracks["track_id"]).astype(np.int64)
    kind = np.full(max(int(ids.max()), int(track.max())) + 1, -1, dtype=np.int64)
    kind[ids] = _host(tracks["launch_kind"])
    return np.where(kind[track] == _LAUNCH_POSITRON, 1, -1).astype(np.int8)


def cherenkov_track_rows(segments: Mapping[str, Any], *, layer: int = 0) -> CherenkovTrackRows:
    """Select the midpoint rows of transport layer ``layer``.

    ``segments`` is a transport result (host or device arrays) or a stored
    trajectory view with the same row fields. Rows without ``E_end_keV``
    (frozen energy model), grooved or channeling-zone results are refused:
    their stored rows do not define the in-material path and speed.

    Validation: cherenkov-track-integration
    """
    if segments.get("E_end_keV") is None or segments.get("event_kind") is None:
        raise ValueError("Cherenkov track scoring needs midpoint rows (energy_model='midpoint')")
    kind = _host(segments["event_kind"])
    vacuum = segments.get("vacuum_elec_id")
    if np.any(kind == EVENT_GROOVE_SURFACE) or (vacuum is not None and _host(vacuum).size):
        raise ValueError("grooved transport is outside the Cherenkov slab contract")
    zone = segments.get("channeling_zone")
    if zone is not None and np.any(_host(zone)):
        raise ValueError("channeling-zone rows are not amorphous-medium track rows")
    keep = _host(segments["layer"]) == int(layer)
    electron = _host(segments["electron_id"]).astype(np.int64)[keep]
    track = segments.get("track_id")
    track = electron if track is None else _host(track).astype(np.int64)[keep]
    generation = segments.get("generation")
    primary = (
        np.ones(electron.size, dtype=bool) if generation is None else _host(generation)[keep] == 0
    )
    direction = _host(segments["v_hat"])[keep].astype(float)
    length = _host(segments["L_ang"])[keep].astype(float)
    mid = _host(segments["r_mid"])[keep].astype(float)
    start = _host(segments["E_start_keV"])[keep].astype(float)
    end = _host(segments["E_end_keV"])[keep].astype(float)
    if np.any(~np.isfinite(length) | (length < 0.0)):
        raise ValueError("row lengths must be finite and nonnegative")
    if np.any(~np.isfinite(start) | ~np.isfinite(end) | (end < 0.0) | (end > start)):
        raise ValueError("row kinetic energies must be finite, nonnegative and nonincreasing")
    return CherenkovTrackRows(
        electron_id=electron,
        track_id=track,
        primary=primary,
        charge=_charges(segments, track),
        start_ang=mid - 0.5 * length[:, None] * direction,
        direction=direction,
        length_ang=length,
        kinetic_start_keV=start,
        kinetic_end_keV=end,
    )


def _log1p_ratio(x, xp):
    """``log1p(x)/x`` for ``x >= 0``, 1 at 0."""
    small = x < 1e-8
    safe = xp.where(small, 1.0, x)
    return xp.where(small, 1.0 - 0.5 * x, xp.log1p(safe) / safe)


def row_cherenkov_yield(
    kinetic_start_eV: Any,
    kinetic_end_eV: Any,
    length_m: Any,
    charge: Any,
    refractive_index: Any,
    *,
    rest_energy_eV: float = M_E_EV,
) -> Any:
    """Exact linear-gamma Frank--Tamm integral of each row, ``(rows, energies)``.

    Rows have kinetic endpoints [eV] (either order), path length [m] and
    charge number; ``refractive_index`` is ``n(E)`` on the photon grid.
    Returns photons per eV of photon energy emitted along each row.
    Stage all arrays with the same NumPy or CuPy backend before calling.

    Validation: cherenkov-track-integration
    """
    from ..._backend import array_namespace

    xp = array_namespace(kinetic_start_eV, kinetic_end_eV, length_m, charge, refractive_index)
    n = xp.asarray(refractive_index, dtype=float)[None, :]
    g0 = 1.0 + xp.asarray(kinetic_start_eV, dtype=float)[:, None] / rest_energy_eV
    g1 = 1.0 + xp.asarray(kinetic_end_eV, dtype=float)[:, None] / rest_energy_eV
    lo, hi = xp.minimum(g0, g1), xp.maximum(g0, g1)
    n2 = n * n
    radiates = n > 1.0
    gamma_t = xp.sqrt(xp.where(radiates, n2 / xp.where(radiates, n2 - 1.0, 1.0), xp.inf))
    a = xp.maximum(lo, gamma_t)
    width = xp.maximum(hi - a, 0.0)
    span = hi - lo
    # Fraction of the row above threshold; a constant-speed row is all or nothing.
    above = xp.where(span > 0.0, width / xp.where(span > 0.0, span, 1.0), (lo > gamma_t) * 1.0)
    a_fin = xp.where(xp.isfinite(a), a, 2.0)
    mean = (1.0 - 1.0 / n2) - 0.5 / n2 * (
        _log1p_ratio(width / (a_fin - 1.0), xp) / (a_fin - 1.0)
        - _log1p_ratio(width / (a_fin + 1.0), xp) / (a_fin + 1.0)
    )
    mean = xp.where(above > 0.0, xp.maximum(mean, 0.0), 0.0)
    z2 = xp.asarray(charge, dtype=float)[:, None] ** 2
    length = xp.asarray(length_m, dtype=float)[:, None]
    return FRANK_TAMM_PER_EV_M * z2 * length * above * mean


@dataclass(frozen=True, eq=False)
class CherenkovTrackSource:
    """Track-integrated internal Cherenkov source on a photon-energy grid.

    ``photons_per_eV_sum`` / ``primary_photons_per_eV_sum`` are history sums
    [photons eV^-1] (node densities); divide by ``n_incident`` with
    :attr:`photons_per_eV`. ``emitted_energy_eV_sum`` is the trapezoidal
    in-band optical energy and ``soft_loss_eV_sum`` the continuous loss of
    the scored rows; ``min_radiating_kinetic_eV`` is the smallest kinetic
    energy at which a scored row radiates (inf if none). Sums of disjoint
    batches combine with :meth:`combine`.

    Validation: cherenkov-track-integration
    """

    model: str
    medium_digest: str
    energy_eV: np.ndarray
    n_incident: int
    photons_per_eV_sum: np.ndarray
    primary_photons_per_eV_sum: np.ndarray
    emitted_energy_eV_sum: float
    soft_loss_eV_sum: float
    min_radiating_kinetic_eV: float
    n_rows: int
    n_radiating_rows: int
    gates: dict[str, float] = field(default_factory=dict)

    @property
    def photons_per_eV(self) -> np.ndarray:
        """``dN/dE`` per incident primary [photons eV^-1]."""
        return self.photons_per_eV_sum / self.n_incident

    @property
    def energy_fraction(self) -> float:
        """In-band optical energy over the soft loss of the scored rows."""
        if self.emitted_energy_eV_sum == 0.0:
            return 0.0
        if self.soft_loss_eV_sum <= 0.0:
            return float("inf")
        return self.emitted_energy_eV_sum / self.soft_loss_eV_sum

    def combine(self, other: CherenkovTrackSource) -> CherenkovTrackSource:
        """Sum of two disjoint batches of the same case."""
        if (
            other.model != self.model
            or other.medium_digest != self.medium_digest
            or other.gates != self.gates
            or not np.array_equal(other.energy_eV, self.energy_eV)
        ):
            raise ValueError("cannot combine Cherenkov sources of different model/medium/grid")
        return CherenkovTrackSource(
            model=self.model,
            medium_digest=self.medium_digest,
            energy_eV=self.energy_eV,
            n_incident=self.n_incident + other.n_incident,
            photons_per_eV_sum=self.photons_per_eV_sum + other.photons_per_eV_sum,
            primary_photons_per_eV_sum=(
                self.primary_photons_per_eV_sum + other.primary_photons_per_eV_sum
            ),
            emitted_energy_eV_sum=self.emitted_energy_eV_sum + other.emitted_energy_eV_sum,
            soft_loss_eV_sum=self.soft_loss_eV_sum + other.soft_loss_eV_sum,
            min_radiating_kinetic_eV=min(
                self.min_radiating_kinetic_eV, other.min_radiating_kinetic_eV
            ),
            n_rows=self.n_rows + other.n_rows,
            n_radiating_rows=self.n_radiating_rows + other.n_radiating_rows,
            gates=dict(self.gates),
        )


def _check_grid(energy: np.ndarray, medium: CherenkovMedium) -> None:
    if energy.ndim != 1 or energy.size < 2 or np.any(np.diff(energy) <= 0.0):
        raise ValueError("energy_eV must be a strictly increasing 1-D grid")
    medium.require_photon_band(float(energy[0]), float(energy[-1]))


def _check_gates(source: CherenkovTrackSource) -> None:
    fraction = source.energy_fraction
    limit = source.gates["max_energy_fraction"]
    if fraction > limit:
        raise ValueError(
            f"in-band Cherenkov energy is {fraction:.3g} of the scored soft loss "
            f"(limit {limit:g}): radiation feedback on transport is not modelled"
        )
    if source.n_radiating_rows:
        recoil = float(source.energy_eV[-1]) / source.min_radiating_kinetic_eV
        if recoil > source.gates["max_recoil_fraction"]:
            raise ValueError(
                f"photon energy reaches {recoil:.3g} of the radiating kinetic energy "
                f"(limit {source.gates['max_recoil_fraction']:g}): recoil is not modelled"
            )


def cherenkov_track_source(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: Any,
    *,
    n_incident: int,
    layer: int = 0,
    max_energy_fraction: float = DEFAULT_MAX_ENERGY_FRACTION,
    max_recoil_fraction: float = DEFAULT_MAX_RECOIL_FRACTION,
) -> CherenkovTrackSource:
    """Internal Cherenkov ``dN/dE`` of the transported tracks in ``layer``.

    ``medium`` binds the explicit optical response to the transport medium
    of that layer; the caller owns that layer/medium correspondence.
    ``energy_eV`` must lie in ``medium.band_eV``. ``n_incident`` is the
    number of incident primaries of this batch, including those that never
    radiate; it must be at least the number of distinct ``electron_id``.

    Validation: cherenkov-track-integration
    """
    rows = cherenkov_track_rows(segments, layer=layer)
    energy = np.asarray(energy_eV, dtype=float)
    _check_grid(energy, medium)
    if int(n_incident) != n_incident or n_incident < 1:
        raise ValueError("n_incident must be a positive integer")
    if np.unique(rows.electron_id).size > n_incident:
        raise ValueError("n_incident is smaller than the number of scored histories")
    n = gated_refractive_index(energy, medium.response, max_loss_tangent=medium.max_loss_tangent)
    total = np.zeros(energy.size)
    primary = np.zeros(energy.size)
    radiating = 0
    min_kinetic = np.inf
    nmax = float(n.max())
    # Rows that never reach the band's lowest threshold contribute nothing.
    gamma_floor = np.sqrt(nmax**2 / (nmax**2 - 1.0)) if nmax > 1.0 else np.inf
    hot = np.flatnonzero(1.0 + rows.kinetic_start_keV * 1e3 / M_E_EV > gamma_floor)
    for lo in range(0, hot.size, _ROW_CHUNK):
        idx = hot[lo : lo + _ROW_CHUNK]
        rows_yield = row_cherenkov_yield(
            rows.kinetic_start_keV[idx] * 1e3,
            rows.kinetic_end_keV[idx] * 1e3,
            rows.length_ang[idx] * 1e-10,
            rows.charge[idx],
            n,
        )
        total += rows_yield.sum(axis=0)
        primary += rows_yield[rows.primary[idx]].sum(axis=0)
        emits = np.any(rows_yield > 0.0, axis=1)
        radiating += int(np.count_nonzero(emits))
        if np.any(emits):
            min_kinetic = min(min_kinetic, float(rows.kinetic_end_keV[idx][emits].min()) * 1e3)
    if radiating:
        # The end point may be subthreshold; the radiating part starts at gamma_t(n_max).
        min_kinetic = max(min_kinetic, (gamma_floor - 1.0) * M_E_EV)
    source = CherenkovTrackSource(
        model=CHERENKOV_TRACK_MODEL,
        medium_digest=medium.digest,
        energy_eV=energy,
        n_incident=int(n_incident),
        photons_per_eV_sum=total,
        primary_photons_per_eV_sum=primary,
        emitted_energy_eV_sum=float(np.trapezoid(total * energy, energy)),
        soft_loss_eV_sum=float(np.sum(rows.kinetic_start_keV - rows.kinetic_end_keV)) * 1e3,
        min_radiating_kinetic_eV=float(min_kinetic),
        n_rows=len(rows),
        n_radiating_rows=radiating,
        gates={
            "max_energy_fraction": float(max_energy_fraction),
            "max_recoil_fraction": float(max_recoil_fraction),
        },
    )
    _check_gates(source)
    return source
