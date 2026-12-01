"""Reduction units and launch grouping of the batched incoherent route (#906, #1588).

``seg_block`` rows are the reduction unit: the line batch is cut at unit
boundaries, which fixes the order of every float sum in the spectrum. Launches
may span several whole units when the per-pair work is elementwise.
"""

import numpy as np

from ...._backend import REAL, _to_cpu, xp
from .._escape_pruning import queue_kept_lines
from . import _policy
from ._band_mass import band_only_device_audit
from ._kernels import _accumulate_edge_truncation, _audit_skips_reduction

__all__ = ["launch_rows", "queue_unit_lines", "reduction_unit_cuts"]


def launch_rows(bt, cxr_batch, coherent, audit):
    """Segment rows per launch of the incoherent fused-reduction path, or of
    a band-only mass audit on the device (#1588), which sums each unit alone.

    ``bt.seg_block`` rows are the reduction unit: the line batch is cut at
    unit boundaries, which fixes the order of every float sum in the spectrum.
    The per-unit work is elementwise, so one launch over several whole units
    gives every pair the same value bit for bit, and
    :func:`reduction_unit_cuts` restores the unit boundaries for the batch.
    Each CuPy call costs ~10 us of host time over ~200 calls per launch, so
    on a fast GPU the unit-sized launches were host-bound (#906). The group
    takes at most ``_JIT_CXR_LAUNCH_HEADROOM_SHARE`` of the device headroom
    left after setup, so it cannot push a case into the out-of-memory retry
    that re-blocks electrons. Line attribution ranks per launch, so it and
    every other route keep unit-sized launches.
    """
    grouped = cxr_batch is not None or band_only_device_audit(audit)
    if not grouped or coherent or (audit is not None and "attribute" in audit):
        return bt.seg_block
    from ...runner.electron_blocks import device_headroom_bytes

    unit_pairs = bt.seg_block * bt.N_g
    budget = (device_headroom_bytes() or 0) * _policy._JIT_CXR_LAUNCH_HEADROOM_SHARE
    # The per-pair budget was measured on FP32 temporaries; FP64 doubles it.
    pair_bytes = _policy._JIT_CXR_LAUNCH_BYTES_PER_PAIR * max(1, np.dtype(REAL).itemsize // 4)
    units = min(
        budget // (unit_pairs * pair_bytes),
        _policy._JIT_CXR_LAUNCH_PAIR_TARGET // unit_pairs,
    )
    return bt.seg_block * max(1, int(units))


def reduction_unit_cuts(bt, blk, gm_idx):
    """``(start, stop)`` survivor ranges of each reduction unit in ``blk``.

    ``gm_idx`` indexes the block's row-major ``(rows, N_g)`` pairs in ascending
    order, so unit ``u`` owns the survivors below ``(u + 1) * seg_block * N_g``;
    one small readback locates every boundary. Empty units are dropped, as the
    unit-sized loop skipped them.
    """
    n_rows = blk.sb.stop - blk.sb.start
    cuts = [0, int(gm_idx.size)]
    if n_rows > bt.seg_block:
        edges = xp.arange(bt.seg_block, n_rows, bt.seg_block, dtype=gm_idx.dtype) * bt.N_g
        cuts[1:1] = (int(c) for c in _to_cpu(xp.searchsorted(gm_idx, edges)))
    return [(lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:], strict=True) if hi > lo]


def queue_unit_lines(audit, cxr_batch, bt, blk, gm_idx, lines, electron, keep):
    """Audit all surviving lines and queue retained lines in reduction units."""
    for lo, hi in reduction_unit_cuts(bt, blk, gm_idx):
        unit = slice(lo, hi)
        E_r, aw, w = (a[unit] for a in lines)
        _accumulate_edge_truncation(audit, E_r, aw, w, None if electron is None else electron[unit])
        if not _audit_skips_reduction(audit):
            queue_kept_lines(cxr_batch, (E_r, aw, w), keep, unit)
