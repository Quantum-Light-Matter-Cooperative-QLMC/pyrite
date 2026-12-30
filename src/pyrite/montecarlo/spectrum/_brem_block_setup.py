"""Continuum setup shared over photon blocks or over one case.

The experimental sweep-local cache retains row data only while the photon
dispatcher guarantees identical non-photon arguments. Outside such a sweep,
an open case scope can retain a photon axis and its material attenuation.
"""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from ..._backend import _to_cpu, is_device_array
from ..._device_constants import active_case_constants
from ...materials.attenuation import _continuum_mu_rows
from ..transport._photon_geometry import PhotonGeometry, layer_compositions


@dataclass(slots=True)
class BremSetupStats:
    reuse: bool
    synchronize: Callable[[], Any] | None
    reuse_certificate: bool = False
    photon_stops: tuple[int, ...] | None = None
    # (nodes, source segments, original pieces, retained pieces) per capture.
    blocks: list[tuple[int, int, int, int]] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    hits: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


_POLICY: ContextVar[BremSetupStats | None] = ContextVar("brem_setup_policy", default=None)
_CACHE: ContextVar[dict[str, Any] | None] = ContextVar("brem_setup_cache", default=None)


@contextmanager
def brem_setup_override(
    *,
    reuse: bool = True,
    synchronize: Callable[[], Any] | None = None,
    reuse_certificate: bool = False,
    photon_stops: tuple[int, ...] | None = None,
):
    """Opt in for one experiment. Custom stops apply only to already blocked,
    pruned BremsLib final spectra. A grid that fits in one block stays intact.
    """
    stats = BremSetupStats(reuse, synchronize, reuse_certificate, photon_stops)
    token = _POLICY.set(stats)
    try:
        yield stats
    finally:
        _POLICY.reset(token)


@contextmanager
def brem_block_scope():
    # Mark blocked sweeps even without experimental setup reuse. Their photon
    # arrays must die at the end of each block, not at the end of the case.
    token = _CACHE.set({})
    try:
        yield
    finally:
        _CACHE.reset(token)


def timed_brem_setup(label, evaluate, *args, **kwargs):
    policy = _POLICY.get()
    if policy is None:
        return evaluate(*args, **kwargs)
    policy.calls[label] = policy.calls.get(label, 0) + 1
    synchronize = policy.synchronize
    if synchronize is None:
        return evaluate(*args, **kwargs)
    synchronize()
    start = perf_counter()
    result = evaluate(*args, **kwargs)
    synchronize()
    policy.seconds[label] = policy.seconds.get(label, 0.0) + perf_counter() - start
    return result


def cached_brem_setup(label, evaluate, *args, **kwargs):
    cache = _CACHE.get()
    policy = _POLICY.get()
    if cache is None or policy is None or not policy.reuse:
        return timed_brem_setup(label, evaluate, *args, **kwargs)
    if label in cache:
        policy.hits[label] = policy.hits.get(label, 0) + 1
        return cache[label]
    result = timed_brem_setup(label, evaluate, *args, **kwargs)
    cache[label] = result
    return result


def certificate_setup(label, evaluate):
    """Reuse only original piece coordinates and per-element brackets within a sweep."""
    policy = _POLICY.get()
    if policy is None or not policy.reuse_certificate:
        return evaluate()
    return cached_brem_setup(label, evaluate)


def photon_slices(size, block, model, weights):
    """Partition a pruned experiment without exceeding the scorer's block ceiling."""
    from ._escape_pruning import pruning_bremslib

    policy = _POLICY.get()
    stops = policy.photon_stops if policy is not None else None
    if stops is None or weights is not None or model != "bremslib" or not pruning_bremslib():
        return (slice(start, start + block) for start in range(0, size, block))
    return partition_slices(size, block, stops)


def partition_slices(size, block, stops):
    """Validate ordered exclusive endpoints for scoring and certificate readback."""
    starts = (0, *stops[:-1])
    if (
        not stops
        or stops[-1] != size
        or any(
            type(stop) is not int or not 0 < stop - start <= block
            for start, stop in zip(starts, stops, strict=True)
        )
    ):
        raise ValueError("invalid photon partition for this grid or block ceiling")
    return tuple(slice(start, stop) for start, stop in zip(starts, stops, strict=True))


def validate_brem_source(layers, segments, comp, xp):
    """Check the original material chords before population or energy clipping."""
    if isinstance(layers, PhotonGeometry):
        from ._assembly_escape import validate_emitting_occurrence

        validate_emitting_occurrence(layers, segments, comp, xp, channel="bremsstrahlung")


def stage_brem_grid(grid, comp, layers, *, lookup, xp, real):
    """Stage the photon axis and all absorber rows with one host upload.

    Grid identity is by value after the scoring cast. A caller can pass
    equivalent slices or mutate its own axis without changing cached bytes.
    Device inputs keep their axis and need one download for host EPDL.
    Validation: segment-escape-average
    """
    absorbers = [comp, *layer_compositions(layers or ())]
    device = is_device_array(grid)
    axis = xp.asarray(grid, dtype=real) if device else np.asarray(grid, dtype=real)
    host = _to_cpu(axis) if device else axis

    def stage():
        rows = _continuum_mu_rows(
            absorbers, host, "mc_brem_spectrum E_grid_eV", lookup=lookup, real=real
        )
        if device:
            packed = xp.asarray(np.stack(rows), dtype=real)
            return axis, packed[0], list(packed[1:])
        packed = xp.asarray(np.stack([host, *rows]), dtype=real)
        return packed[0], packed[1], list(packed[2:])

    scope = active_case_constants()
    if scope is None or device or _CACHE.get() is not None:
        return stage()
    materials = tuple(tuple((el, n) for el, n in c) for c in absorbers)
    key = (host.shape, host.dtype.str, host.tobytes(), materials)
    return scope.constant("brem-grid", (xp, lookup), key, stage)


def prepare_brem_rows(segments, n_electrons, *, xp, real):
    """Select the original rows once, before photon-dependent escape pruning."""
    from .cxr._packed_rows import full_population

    ids = xp.asarray(segments["elec_id"])
    field = "E_repr_keV" if segments.get("E_repr_keV") is not None else "E_keV"
    lengths = xp.asarray(segments["L_ang"], dtype=real)
    energy = xp.asarray(segments[field], dtype=real)
    if full_population(segments, n_electrons):
        return ids, xp.arange(ids.size), lengths, energy
    rows = xp.flatnonzero(ids < n_electrons)
    return ids, rows, lengths[rows], energy[rows]


def cached_escape_geometry(evaluate, segments, rows, n_hat, layers, groove, xp):
    """Reuse escape geometry within a photon sweep or qualified retained selection."""
    from ._selection_setup_reuse import geometry_reuse

    return cached_brem_setup(
        "geometry", geometry_reuse, evaluate, segments, rows, n_hat, layers, groove, xp
    )


@dataclass(frozen=True, slots=True)
class EscapeRows:
    """Escape pieces after coverage staging and optional absorption pruning."""

    pieces: tuple[Any, Any, Any, Any]
    staged: Any
    covers: Any
    unpruned_rows: int


def staged_escape_rows(
    segments,
    rows,
    n_hat,
    layers,
    groove,
    *,
    xp,
    model,
    geometry,
    stage,
    attenuation,
    electron_band_weights,
    certificate=None,
):
    """Split rows into escape pieces with ``geometry``, stage coverage on all, then prune.

    Coverage is staged before pruning so opaque pieces cannot hide missing
    tables. ``unpruned_rows`` lets dispatch ignore the pruned row count.
    """
    from ._escape_pruning import prune_brem_pieces, stage_brem_before_pruning

    stage_tables, comp, tables, energy, plasma_eV = stage
    mu, layer_mu = attenuation
    if isinstance(layers, PhotonGeometry) and len(rows):
        geometry = partial(geometry, intensity_source=int(segments["layer"][0]))
    owner, fraction, start, end = cached_escape_geometry(
        geometry, segments, rows, n_hat, layers, groove, xp
    )
    staged, covers = cached_brem_setup(
        "coverage",
        stage_brem_before_pruning,
        stage_tables,
        model,
        comp,
        tables,
        energy,
        owner,
        plasma_eV,
    )
    unpruned = int(owner.size)
    capture = None
    if certificate is not None:
        capture = partial(certificate, staged, covers)
    pieces = timed_brem_setup(
        "screen_and_compact",
        prune_brem_pieces,
        owner,
        fraction,
        start,
        end,
        mu,
        layer_mu,
        electron_band_weights,
        xp=xp,
        plasma_eV=plasma_eV,
        model=model,
        certificate=capture,
    )
    if certificate is not None and (policy := _POLICY.get()) is not None:
        policy.blocks.append((int(mu.size), int(rows.size), unpruned, int(pieces[0].size)))
    return EscapeRows(tuple(pieces), staged, covers, unpruned)
