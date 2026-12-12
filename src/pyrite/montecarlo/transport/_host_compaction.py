"""Compact complete per-electron prefixes directly into admitted host columns (#2013)."""

import numpy as np
from numba import njit

from .host_memory import _GrowingColumn


@njit(cache=True, nogil=True)
def _copy_prefixes(dst, src, counts, cap, row_bytes):
    """One flat byte signature for all scalar and vector columns, including FP64."""
    offset = 0
    for i in range(counts.size):
        start = i * cap * row_bytes
        size = counts[i] * row_bytes
        dst[offset : offset + size] = src[start : start + size]
        offset += size


def warm_host_compaction():
    """Load the single Numba signature before a worker owns any scratch.

    A cold compilation can retain its calling frames until cyclic GC runs.
    Empty arrays exercise dispatch without borrowing a worker's buffers.
    """
    empty = np.empty(0, np.uint8)
    _copy_prefixes(empty, empty, np.empty(0, np.int64), 1, 1)


def compact_reserved_rows(out_bufs, slots, counts, nseg, total):
    """Copy only occupied prefixes, preserving electron-major, step-minor order.

    The driver has already replayed capacity overflow and summed the counts.
    Only the shared growing owner can admit every destination before we write.
    Other destinations keep the accounted mask/gather path. The views below
    never own storage and cannot extend the lifetime of a completed batch.
    """
    if not out_bufs or not isinstance(out_bufs[0], _GrowingColumn):
        return False
    owner = out_bufs[0].owner
    for buf, rows in zip(out_bufs, slots, strict=True):
        if rows is None:
            continue
        if (
            not isinstance(buf, _GrowingColumn)
            or buf.owner is not owner
            or buf.dtype != rows.dtype
            or buf.shape[1:] != rows.shape[2:]
            or not rows.flags.c_contiguous
        ):
            return False

    owner.reserve(nseg + total)
    if not total:
        return True
    for buf, rows in zip(out_bufs, slots, strict=True):
        if rows is None:
            continue
        dst = buf[nseg : nseg + total]
        if counts.size == 1:
            # A serial CPU batch is one dense prefix. NumPy can copy it
            # directly without constructing slices in the per-prefix loop.
            np.copyto(dst, rows[0, :total], casting="no")
        else:
            dst_bytes = dst.reshape(-1).view(np.uint8)
            src_bytes = rows.reshape(-1).view(np.uint8)
            _copy_prefixes(dst_bytes, src_bytes, counts, rows.shape[1], dst_bytes.size // total)
    return True
