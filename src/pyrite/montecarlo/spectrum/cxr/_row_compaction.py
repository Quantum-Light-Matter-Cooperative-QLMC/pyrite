"""Qualification-only row compaction ahead of CXR amplitudes (#1569).

Late rejection (``_escape_pruning.cxr_batched_keep``) drops lines only after
step 5 (``|A|^2``) and step 6/7 weights are computed for every (row, g) pair.
The step-6 transmission needs only step-3 ``mu(E_res)``, so a row whose every
pair fails the same keep rule can leave the block before step 5. Rows keep
their order and their original reduction-unit membership, so the retained
lines reach the fused reduction in the same units and order. GPU atomic
reductions still vary at roundoff level. Census item counts exclude compacted
rows. Calls carrying a truncation or line-mass audit keep all source rows
through amplitude evaluation so the audit sees the same lines as analog
scoring.

Off unless :func:`row_compaction_override` is open.

Validation: absorption-pruning-escape-bound
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, replace

from ...._backend import _to_cpu, xp
from .._escape_pruning import _cxr_policy, _line_keep
from ..segment_escape import _cxr_piece_mean_transmission
from . import _fused
from ._escape_mu import escape_mu

_ENABLED: ContextVar[bool] = ContextVar("cxr_row_compaction", default=False)
#: Rows dropped and kept by compaction, for the qualification census.
STATS = {"blocks": 0, "rows": 0, "kept_rows": 0}


@contextmanager
def row_compaction_override():
    token = _ENABLED.set(True)
    try:
        yield STATS
    finally:
        _ENABLED.reset(token)


def block_transmission(st, blk, mu_tables=None):
    """Step-6 piece-mean ``T_abs`` times the piece fraction, as ``_escape_weights``."""
    frac, path_start, path_end = (a[blk.sb] for a in st.escape_pieces)
    piece_fraction = st.piece_fraction[blk.sb][:, None]
    mu = blk.mu[..., None] if mu_tables is None else escape_mu(mu_tables, blk.E_res)
    T_abs = None
    if mu.shape[-1] == 1:
        T_abs = _fused.piece_transmission(frac, path_start, path_end, mu[..., 0], piece_fraction)
    if T_abs is None:
        T_abs = _cxr_piece_mean_transmission(frac, path_start, path_end, mu, xp=xp)
        T_abs *= piece_fraction
    return T_abs


def compact_block(st, bt, blk):
    """``(blk, T_abs, rows)``: ``rows`` maps compacted to block-local rows, or ``None``.

    A block with no keepable row compacts to zero rows (``rows.size == 0``);
    the caller returns before any amplitude work.
    """
    if not _ENABLED.get() or not isinstance(blk.sb, slice):
        return blk, None, None
    # The history-batched route gathers polarization and g.e per row, shaped
    # (rows, N_g[, 3]); only the per-electron route shares (N_g,) tables.
    if bt.ES.ndim == 3:
        return blk, None, None
    if st.request.truncation_audit is not None:
        return blk, None, None
    policy = _cxr_policy(st, count_bypass=False)
    if policy is None:
        return blk, None, None
    T_abs = block_transmission(st, blk, bt.escape_mu)
    fraction = st.piece_fraction[blk.sb][:, None]
    candidate = blk.keep & _line_keep(T_abs, fraction, policy.threshold, xp)
    row_any = candidate.any(axis=1)
    n_rows = blk.sb.stop - blk.sb.start
    rows = _surviving_rows(row_any)
    kept = int(rows.size)
    STATS["blocks"] += 1
    STATS["rows"] += n_rows
    STATS["kept_rows"] += kept
    if kept == n_rows:
        return blk, T_abs, None
    return _gather_rows(blk, T_abs, rows, n_rows)


def _surviving_rows(row_any):
    return xp.flatnonzero(row_any)


def _gather_rows(blk, T_abs, rows, n_rows):
    changes = {"sb": blk.sb.start + rows}
    for f in fields(blk):
        value = getattr(blk, f.name)
        if f.name != "sb" and getattr(value, "ndim", 0) >= 1 and value.shape[0] == n_rows:
            changes[f.name] = value[rows]
    return replace(blk, **changes), T_abs[rows], rows


def unit_cuts(bt, gm_idx, rows):
    """Survivor ranges per original reduction unit of a compacted block."""
    unit = rows[gm_idx // bt.N_g] // bt.seg_block
    if unit.size == 0:
        return []
    first, last = (int(v) for v in _to_cpu(unit[xp.asarray([0, -1])]))
    edges = xp.arange(first + 1, last + 1, dtype=unit.dtype)
    cuts = [0, *(int(c) for c in _to_cpu(xp.searchsorted(unit, edges))), int(gm_idx.size)]
    return [(lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:], strict=True) if hi > lo]
