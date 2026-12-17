"""Admission and ordered merge for resident planar photon histories."""

import logging

import numpy as np

from ... import _backend
from ..._backend import BackendResourceError, BackendUnavailableError, select_cupy_backend
from .._resources import admitted_chunk, resolve_resource_policy
from ..eadl_relaxation import load_eadl_relaxation
from . import photon_histories as h
from ._assembly_intervals import UnresolvedPlaneError
from ._photon_geometry import _Facets, _Shell
from ._resident_queue import _CUTOFF, _capacity, _join, resident_queue
from .photon_navigation import PhotonCylinder

# Shared conservative floor for both devices and both stack families.
AUTO_MIN_PHOTONS = 4096
_LOG = logging.getLogger(__name__)
_ELEMENTS = frozenset(("Al", "Si", "Cu", "Ge", "Ga", "As", "Se", "Au", "Pb"))


class _UnsupportedAssembly(ValueError):
    """Request is outside resident execution coverage."""


def dispatch(request, model, compositions, batch, **options):
    """Return a resident result, or None to run the original CPU reference."""
    if request == "cuda":
        return track_assembly(model, compositions, batch, **options)
    device = _backend.BACKEND.name
    if device not in _backend.CUPY_BACKENDS or len(batch[2]) < AUTO_MIN_PHOTONS:
        _LOG.info("Prepared photon queue on CPU (%s, %d photons)", device, len(batch[2]))
        return None
    try:
        return track_assembly(model, compositions, batch, **options)
    except (_UnsupportedAssembly, BackendUnavailableError, UnresolvedPlaneError) as error:
        _LOG.info("Prepared photon queue on CPU: %s", error)
        return None


def _workspace(model, compositions):
    """Bound initial ray admission by geometry and largest tabulated decay tree."""
    symbols = {symbol for c in compositions for symbol, _ in c}
    if not all(compositions) or not symbols <= _ELEMENTS:
        raise _UnsupportedAssembly("unsupported resident material, use CPU photon transport")
    columns = planes = 0
    try:
        bodies = model._escape_solids("resident flight")
    except ValueError as error:
        raise _UnsupportedAssembly(f"{error}. Use CPU photon transport") from error
    for body in bodies:
        if isinstance(body, (PhotonCylinder, _Shell)):
            raise _UnsupportedAssembly(
                "non-planar or unfactored assemblies require CPU photon transport"
            )
        leaves = body[0] if isinstance(body, tuple) else (body,)
        columns += len(leaves)
        for leaf in leaves:
            if isinstance(leaf, _Facets):
                planes = max(planes, len(leaf.normals))
    # Include dense interval/CDF scratch and per-event direction, energy,
    # terminal and emission columns. Retry a whole source chunk on device OOM.
    return 4096 + 256 * (
        columns
        + planes
        + len(compositions) * max(map(len, compositions))
        + max(map(_capacity, symbols))
    )


def _pieces(backend, model, compositions, source, aperture, requested, row_bytes, generations):
    policy = resolve_resource_policy(backend)
    free = int(backend.xp.cuda.runtime.memGetInfo()[0])
    budget = policy.device_budget_bytes
    chunk = admitted_chunk(
        requested_chunk=min(requested, 8192),
        bins=row_bytes,
        itemsize=1,
        budget_bytes=min(free, free if budget is None else budget),
        minimum_chunk=1,
    )
    start = retries = 0
    while start < len(source[0]):
        stop = min(start + chunk, len(source[0]))
        try:
            piece = resident_queue(
                backend.xp,
                model,
                compositions,
                tuple(x[start:stop] for x in source),
                aperture,
                generations,
            )
        except Exception as error:
            if not backend.is_oom_error(error):
                raise
            if stop - start == 1 or retries >= policy.oom_retries:
                raise BackendResourceError(
                    "resident photon chunk exhausted device memory"
                ) from error
            chunk = (stop - start) // 2
            retries += 1
        else:
            yield start, piece
            start = stop
            retries = 0
            continue
        # Drop the exception traceback and its live device buffers before retry.
        backend.release_memory()


def _merge(pieces, history, kinds, timed):
    """Restore breadth-first order and original labels after root partitioning.

    A root and its descendants always occupy one piece. Stable generation
    order therefore preserves parent and daughter order (PENELOPE §1.4).
    Validation: photon-history-queue
    """

    def records(group):
        table = _join([getattr(piece, group) for _, piece in pieces])
        rows = np.concatenate(
            [getattr(piece, group)["history_id"] + start for start, piece in pieces]
        )
        table["history_id"] = history[rows]
        if group in ("charged", "exits"):
            table["source_kind"] = kinds[rows]
            if not timed:
                del table["time_ang"]
        order = np.argsort(table["generation"], kind="stable")
        return {name: values[order] for name, values in table.items()}

    ledger = _join([piece.ledger for _, piece in pieces])
    ledger["history_id"] = history
    order = np.argsort(history)
    return h.PhotonHistories(
        records("exits"),
        records("charged"),
        records("interactions"),
        {name: values[order] for name, values in ledger.items()},
    )


def track_assembly(
    model,
    compositions,
    batch,
    *,
    seed,
    stream_key,
    source_time,
    kinds,
    aperture,
    photon_cutoff,
    electron_cutoff,
    generations,
    relaxation,
    batch_size,
):
    """Run one independent unit-weight photon per history on CUDA or HIP."""
    position, direction, energy, weight, history, event = batch
    if photon_cutoff != _CUTOFF or electron_cutoff != _CUTOFF or np.any(energy > 100000):
        raise _UnsupportedAssembly(
            "resident photons require 1 keV cutoffs and energies up to 100 keV"
        )
    if relaxation is not load_eadl_relaxation:
        raise _UnsupportedAssembly("resident photons require canonical EADL")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("cuda_batch_size must be a positive integer")
    if not np.all(weight == 1):
        raise _UnsupportedAssembly("resident photons require unit weights")
    if np.unique(history).size != history.size:
        raise _UnsupportedAssembly("resident photons require one source per history")
    keys = h._root_keys(seed, history, event, stream_key)
    source = position, direction, energy, keys, h._source_clock(energy, source_time)
    size = _workspace(model, compositions)
    backend = select_cupy_backend()
    _LOG.info("Prepared photon queue on %s (%d photons)", backend.name, energy.size)
    timed = source_time is not None
    if not energy.size:
        return h._assemble(h._Queue(history, _CUTOFF, _CUTOFF, timed=timed), history, energy)
    pieces = list(
        _pieces(backend, model, compositions, source, aperture, batch_size, size, generations)
    )
    return _merge(pieces, history, kinds, timed)
