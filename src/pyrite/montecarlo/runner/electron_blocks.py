"""Electron-aligned segment blocks for over-budget incoherent line sums (#192).

An incoherent line sum is a sum over segments normalized by a fixed electron
count, so disjoint electron subsets add. Splitting by whole electrons keeps
every flight and secondary track of an electron together. Cases whose segments
fit the device run as one block, unchanged.
"""

import sys
from math import ceil

import numpy as np

from ..._backend import BACKEND, _to_cpu
from ..spectrum.cxr._kernels import _SEG_ARRAYS

#: Peak device bytes one segment costs in an incoherent line sum: resident rows
#: (~86 B at FP32) plus the per-segment setup arrays that the kernel's
#: ``(n_block, N_g)`` bound does not cover. SLURM 209 (h-BN 5 MeV, 1 mm,
#: 22-86 M segments, 11.4 GiB pool): blocks at ~1,000 B of headroom per
#: segment fit, blocks at ~500 B overran.
CXR_DEVICE_BYTES_PER_SEGMENT = 1024

#: Largest block count the OOM retry doubles to before re-raising to the
#: spectrum phase's own chunk-halving retry.
MAX_ELECTRON_BLOCKS = 256


def device_headroom_bytes():
    """Bytes the CuPy pool can still hand out, or ``None`` off a CUDA device."""
    cp = getattr(BACKEND, "cp", None)
    if cp is None:
        return None
    pool = cp.get_default_memory_pool()
    used = int(pool.used_bytes())
    free, _ = cp.cuda.runtime.memGetInfo()
    headroom = int(free) + int(pool.total_bytes()) - used
    limit = int(pool.get_limit())
    if limit > 0:
        headroom = min(headroom, limit - used)
    return max(0, headroom)


def electron_block_count(n_segments, headroom_bytes, bytes_per_segment=None):
    """Blocks needed so one block's segments fit ``headroom_bytes``."""
    per_segment = CXR_DEVICE_BYTES_PER_SEGMENT if bytes_per_segment is None else bytes_per_segment
    if headroom_bytes is None or n_segments <= 0:
        return 1
    if headroom_bytes <= 0:
        return MAX_ELECTRON_BLOCKS
    return min(MAX_ELECTRON_BLOCKS, max(1, ceil(n_segments * per_segment / headroom_bytes)))


def _electron_ids(segments):
    key = "electron_id" if "electron_id" in segments else "elec_id"
    return np.asarray(_to_cpu(segments[key]))


def _take(array, rows):
    if isinstance(rows, slice) or isinstance(array, np.ndarray):
        return array[rows]
    return array[BACKEND.xp.asarray(rows)]


def iter_electron_blocks(segments, n_blocks):
    """Partition ``segments`` into at most ``n_blocks`` electron-aligned blocks.

    Blocks hold about equal segment counts and never split an electron. Scalar
    fields (``Ne``, geometry) are shared, so per-electron normalization is
    unchanged. Electron-sorted rows yield zero-copy slices; otherwise each block
    gathers its rows in their original order.
    """
    ids = _electron_ids(segments)
    n = ids.size
    if n_blocks <= 1 or n == 0:
        yield segments
        return
    ordered = bool(np.all(ids[1:] >= ids[:-1]))
    order = None if ordered else np.argsort(ids, kind="stable")
    sorted_ids = ids if ordered else ids[order]
    cuts = [0]
    for k in range(1, n_blocks):
        target = (k * n) // n_blocks
        # Snap to the first row of the electron that owns the target row.
        cut = int(np.searchsorted(sorted_ids, sorted_ids[target], side="left"))
        if cut > cuts[-1]:
            cuts.append(cut)
    cuts.append(n)
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        rows = slice(start, stop) if order is None else np.sort(order[start:stop])
        block = dict(segments)
        for key in _SEG_ARRAYS:
            if key in block:
                block[key] = _take(block[key], rows)
        yield block


def iter_sized_electron_blocks(segments, block_rows):
    """Consecutive electron-aligned blocks of about ``block_rows()`` rows each.

    ``block_rows`` is asked before every block, so a consumer can size the next
    block from what the last one produced. A block never splits an electron, so
    an electron owning more rows than asked is yielded whole. Scalar fields are
    shared, as in :func:`iter_electron_blocks`, and detector-cone copies follow
    their primaries through ``parent_range`` (#379). A population within the
    first request is yielded unchanged.
    """
    n = int(segments["L_ang"].shape[0])
    size = max(1, int(block_rows()))
    if size >= n:
        yield segments
        return
    ids = _electron_ids(segments)
    ordered = bool(np.all(ids[1:] >= ids[:-1]))
    order = None if ordered else np.argsort(ids, kind="stable")
    sorted_ids = ids if ordered else ids[order]
    record = segments.get("cone_split")
    low, high = (record or {}).get("parent_range", (0, sys.maxsize))
    start = 0
    while start < n:
        if start:
            size = max(1, int(block_rows()))
        stop = n
        if start + size < n:
            # Cut before the electron owning the target row, else after it.
            owner = sorted_ids[start + size]
            stop = int(np.searchsorted(sorted_ids, owner, side="left"))
            if stop <= start:
                stop = int(np.searchsorted(sorted_ids, owner, side="right"))
        rows = slice(start, stop) if order is None else np.sort(order[start:stop])
        block = dict(segments)
        for key in _SEG_ARRAYS:
            if key in block:
                block[key] = _take(block[key], rows)
        if record is not None:
            first = low if start == 0 else int(sorted_ids[start])
            last = high if stop == n else int(sorted_ids[stop])
            block["cone_split"] = {**record, "parent_range": (first, last)}
        yield block
        start = stop


def electron_prefix(segments, n_electrons):
    """Rows of the electrons ``elec_id < n_electrons``, with ``Ne = n_electrons``.

    The prefix of the counter-addressed population (#1281). Every flight and
    secondary of a kept electron stays, and scalar fields are shared, so a
    per-electron incoherent sum over the prefix is the same estimator on fewer
    histories. Electron-sorted rows give a zero-copy slice.
    """
    ids = _electron_ids(segments)
    n = int(n_electrons)
    if np.all(ids[1:] >= ids[:-1]):
        rows = slice(0, int(np.searchsorted(ids, n, side="left")))
    else:
        rows = np.flatnonzero(ids < n)
    block = dict(segments)
    for key in _SEG_ARRAYS:
        if key in block:
            block[key] = _take(block[key], rows)
    block["Ne"] = n
    return block


def row_budget_prefix(blocks, cap, rows):
    """``(k, rows(elec_id < k))``: the smallest ``k <= cap`` whose rows reach ``rows``.

    The row-budget selection prefix (#1368). ``blocks`` are electron-aligned
    segment tables in any order; only their ``elec_id < cap`` rows are counted,
    on the device that holds them. A population whose first ``cap`` electrons
    leave fewer than ``rows`` rows gives ``k = cap``.

    Validation: reflection-yield-tolerance-selector
    """
    from ..._backend import array_namespace

    cap = int(cap)
    counts = np.zeros(max(cap, 0), dtype=np.int64)
    for block in blocks:
        key = "electron_id" if "electron_id" in block else "elec_id"
        ids = block[key]
        xp = array_namespace(ids)
        kept = ids[ids < cap]
        if kept.size:
            counts += np.asarray(_to_cpu(xp.bincount(kept, minlength=cap)), dtype=np.int64)
    cumulative = np.cumsum(counts)
    k = min(cap, int(np.searchsorted(cumulative, int(rows), side="left")) + 1)
    return k, int(cumulative[k - 1]) if k > 0 else 0


def score_in_electron_blocks(score, segments):
    """Sum an additive per-row ``score(segments)`` over electron-aligned blocks.

    Characteristic and continuum scoring clip and expand every row they receive,
    so chunk-halving alone cannot bound their device peak (#278). A population
    that fits the pool headroom runs as one unchanged call; otherwise a block OOM
    doubles the block count up to ``MAX_ELECTRON_BLOCKS``, then re-raises to the
    spectrum phase's retry. Non-GPU policies never split.
    """
    from .. import runner

    if not runner._RESOURCE_POLICY.gpu:
        return score(segments)
    n_segments = int(segments["L_ang"].shape[0])
    n_blocks = electron_block_count(n_segments, device_headroom_bytes())
    while True:
        try:
            if n_blocks == 1:
                return score(segments)
            total = None
            for block in iter_electron_blocks(segments, n_blocks):
                part = score(block)
                total = part if total is None else total + part
            return total
        except Exception as error:
            if not runner._is_gpu_oom(error) or n_blocks >= MAX_ELECTRON_BLOCKS:
                raise
            # A retained traceback would pin the failed block's device scratch.
            error.__traceback__ = None
        total = part = block = None
        BACKEND.release_memory()
        n_blocks = min(MAX_ELECTRON_BLOCKS, 2 * n_blocks)


#: Audit entries that blocks append to rather than sum into.
_APPENDED = ("collect", "attribution")
#: Audit entries that blocks sum into (``cxr._kernels._accumulate_edge_truncation``).
_SUMMED = (
    "line_mass",
    "mass_above",
    "mass_below",
    "band_mass",
    "electron_mass",
    "electron_spectral_mass",
    "mass_above_extension",
)


def audit_sums(audit):
    """The accumulated part of ``audit`` on the host: what :func:`merge_audit` adds (#1395)."""
    if audit is None:
        return None
    sums = {k: np.asarray(_to_cpu(v)) for k, v in audit.items() if k in _SUMMED}
    return sums | {k: list(v) for k, v in audit.items() if k in _APPENDED}


def merge_audit(audit, sums) -> None:
    """Add another scorer's :func:`audit_sums` to ``audit``: sums add, lists extend.

    Configuration entries (axis edges, ceiling, ladder, electron count) are the
    frozen plan's and stay as they are.
    """
    if audit is None or sums is None:
        return
    for key, value in sums.items():
        if key in _APPENDED:
            audit.setdefault(key, []).extend(value)
        else:
            audit[key] = audit.get(key, 0.0) + value


def snapshot_audit(audit):
    """State needed to undo a partially accumulated truncation audit."""
    if audit is None:
        return None
    lists = {k: len(v) for k, v in audit.items() if k in _APPENDED}
    return {k: v for k, v in audit.items() if k not in _APPENDED}, lists


def restore_audit(audit, snapshot):
    """Undo accumulations made since :func:`snapshot_audit`."""
    if audit is None:
        return
    values, lists = snapshot
    for key in [k for k in audit if k not in _APPENDED and k not in values]:
        del audit[key]
    audit.update(values)
    for key in [k for k in audit if k in _APPENDED]:
        del audit[key][lists.get(key, 0) :]
