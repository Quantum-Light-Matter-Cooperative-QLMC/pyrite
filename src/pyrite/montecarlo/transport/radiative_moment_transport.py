"""Caller-owned packed radiative moments for CPU/CUDA transport totals.

The leading physical plasma entries remain available to exact event samplers.
The tail is offsets, counts, physical energies, log energies and three moments.
A bounded process-local host cache reuses identical read-only buffers across
passes (e.g. runner blocks sharing one table range); it is keyed by the exact
quadrature input bytes, so a hit is bit-identical to a rebuild. There is no
device cache; batching uploads this buffer once per pass.
Validation: radiative-moment-interpolation
"""

import hashlib
import threading
from collections import OrderedDict
from dataclasses import asdict

import numpy as np

from ..._radiative_moment_policy import RADIATIVE_MOMENT_MODEL
from ._thread_table_pins import lookup_thread_table, remember_thread_table
from .radiative_moments import MomentPolicy, _prepare_layer_moments, prepare_radiative_moments

_CACHE_SIZE = 8
_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_cache_lock = threading.Lock()


def validate_moment_policy(policy, mode, coupled):
    """Private convergence override; never silently ignore a requested policy."""
    if policy is None:
        return
    if not isinstance(policy, MomentPolicy):
        raise TypeError("radiative moment policy must be a MomentPolicy")
    if mode != "table" or not coupled:
        raise ValueError("radiative moment policy requires coupled table transport")


def _cache_key(compositions, tables, lo, hi, cutoff, exact, policy, bank_bounds):
    digest = hashlib.sha256(
        repr((RADIATIVE_MOMENT_MODEL, lo, hi, cutoff, policy, bank_bounds)).encode()
    )
    # Source admission reads table endpoints; moments read only ``exact``.
    for element in sorted({element for comp in compositions for element, _ in comp}):
        table = tables[element]
        digest.update(
            repr(
                (
                    element,
                    table.key,
                    table.digest,
                    table.minimum_incident_energy_keV,
                    table.maximum_incident_energy_keV,
                )
            ).encode()
        )
    for array in exact:
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(array)))
    return digest.hexdigest()


def _readonly_moments(value: np.ndarray) -> np.ndarray:
    # The ordinary moment cache already publishes owning read-only arrays.
    if value.flags.writeable:
        value = value.copy()
        value.flags.writeable = False
    return value


def pack_transport_moments(
    compositions, tables, lo, hi, cutoff, exact, *, policy=None, bank_bounds=None
):
    """Packed moment buffer for the exact ``pack_radiative_layer_tables`` output.

    ``exact`` must be that packer's tuple for the same compositions, tables
    and ``[lo, hi]`` eV range with dielectric suppression; its last entry is
    the per-layer plasma energy that leads the returned buffer.
    """
    policy = MomentPolicy() if policy is None else policy
    key = _cache_key(
        compositions, tables, float(lo), float(hi), float(cutoff), exact, policy, bank_bounds
    )
    pinned = lookup_thread_table("radiative moments", key)
    if pinned is not None:
        return pinned
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return remember_thread_table("radiative moments", key, _cache[key], _readonly_moments)
    if bank_bounds is None:
        prepared = prepare_radiative_moments(
            compositions, tables, lo, hi, cutoff, policy=policy, source_admission="exact-reference"
        )
        grids, logs, moments = prepared.energy_eV, prepared.log_energy, prepared.moments
    else:
        grids, moments, _ = zip(
            *(
                _prepare_layer_moments(exact, layer, left, right, cutoff, policy)
                for layer, (left, right) in enumerate(bank_bounds)
            ),
            strict=True,
        )
        logs = tuple(np.log(grid) for grid in grids)
    counts = np.asarray([g.size for g in grids], dtype=np.int64)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    packed = np.ascontiguousarray(
        np.r_[
            exact[-1],
            starts,
            counts,
            *grids,
            *logs,
            np.concatenate(moments).ravel(),
        ],
        dtype=np.float64,
    )
    packed.flags.writeable = False
    with _cache_lock:
        _cache[key] = packed
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return remember_thread_table("radiative moments", key, packed, _readonly_moments)


def add_moment_identity(result, arguments, policy=None, *, candidate=False):
    """Persist exact/table policy and the actual numerical-buffer content pin."""
    layers = arguments[2].size
    packed = arguments[-1]
    table = packed.size > layers
    result["radiative"]["moment_model"] = RADIATIVE_MOMENT_MODEL if table else "exact"
    if table:
        if candidate:
            result["radiative"]["moment_model"] = f"dual-bank-{RADIATIVE_MOMENT_MODEL}"
        result["radiative"]["moment_table_sha256"] = hashlib.sha256(
            memoryview(np.ascontiguousarray(packed))
        ).hexdigest()
    if policy is not None:
        # Diagnostic policies must never masquerade as the released approximation.
        result["radiative"]["moment_model"] = "diagnostic-radiative-moments-v1"
        starts = packed[layers : 2 * layers].astype(np.int64)
        counts = packed[2 * layers : 3 * layers].astype(np.int64)
        energies = packed[3 * layers : 3 * layers + int(counts.sum())]
        result["radiative"]["moment_policy"] = asdict(policy)
        result["radiative"]["moment_energy_eV_by_layer"] = [
            energies[start : start + count].tolist()
            for start, count in zip(starts, counts, strict=True)
        ]
