"""Ordered commit of one per-hkl reflection's incoherent lines (#1970).

:func:`._per_hkl._reflection_lines` builds a reflection's lines without
writing scoring state; :func:`commit_reflection_lines` then audits, prunes and
reduces them (step 7 of the per-hkl route), so concurrently built rows still
commit in their sequential order.
"""

from typing import Any, NamedTuple

from ...._backend import _to_cpu, xp
from ....materials.crystal import HBARC_EV_ANG
from .._escape_pruning import cxr_per_hkl_keep
from ._bin_quadrature import sincsq_bin_lineshape
from ._chunk_slices import _sinc_window_bounds
from ._cpu_reduce import accumulate_sincsq, numpy_backend
from ._kernels import _accumulate_edge_truncation, _audit_skips_reduction, _sincsq_lineshape
from ._node_window import accumulate_sincsq_windowed
from ._temporal import add_boxes


class ReflectionLines(NamedTuple):
    """One reflection's incoherent lines, before audit, pruning and reduction."""

    targets: list
    E_r: Any
    a_width: Any
    weight: Any
    idx: Any
    T_abs: Any


def commit_reflection_lines(st, lines):
    """Audit, prune and reduce one reflection's lines; ``None`` is a no-op.

    Mutates ``st`` (audit, temporal buffer, pruning counts, targets or
    queue), so rows commit in their sequential order. In the private
    sampled CXR trial each copy's dimensionless weight scales its line
    coefficients once, before both the audit and reduction. Unit weights
    leave the lines unchanged. See detector-cone-variance-reduction.md.

    Validation: temporal-intensity-profile
    Validation: detector-cone-variance-reduction
    """
    if lines is None:
        return
    if st.stokes is not None:
        targets, E_r, a_width, weight, idx, T_abs = lines
        good = xp.isfinite(weight) & (weight > 0)
        good = cxr_per_hkl_keep(st, T_abs, st.piece_fraction[idx], good, xp=xp, record=False)
        _reduce_lineshapes(st, targets, E_r, a_width, good)
        return
    # NVTX sub-ranges are a no-op off the profiled GPU path. Lazy import:
    # runner imports this module, so a top-level import would be circular.
    from ...runner import _nsys_pop, _nsys_push

    _nsys_push("pyrite.lines.accum")
    targets, E_r, a_width, weight, idx, T_abs = lines
    audit = st.request.truncation_audit
    copy_weights = st.segments.get("_cxr_copy_weights")
    electron = None
    if copy_weights is not None or (audit is not None and audit.get("n_electrons") is not None):
        electron = st.seg_elec_id[idx]
    if copy_weights is not None:
        # The runner rescales the copy-normalized sum by n_c / N.
        weight = weight * copy_weights[electron]
        targets = [(weight, st.spec)]
    good = xp.isfinite(weight) & (weight > 0)
    if audit is not None:
        _accumulate_edge_truncation(
            audit,
            E_r[good],
            a_width[good],
            weight[good],
            None if electron is None else electron[good],
        )
        if _audit_skips_reduction(audit):
            _nsys_pop()
            return
    if st.temporal_buf is not None:
        # Each line's inverse transform is a box of duration 2 hbar c a_width
        # carrying its whole sinc^2 mass. Validation: temporal-intensity-profile
        add_boxes(
            st.request.temporal,
            st.temporal_buf,
            st.temporal_tau[idx][good],
            HBARC_EV_ANG * a_width[good],
            weight[good] * xp.pi / a_width[good],
        )

    good = cxr_per_hkl_keep(st, T_abs, st.piece_fraction[idx], good, xp=xp)
    _reduce_lineshapes(st, targets, E_r, a_width, good)
    _nsys_pop()


def _reduce_bin_mean(st, targets, E_r, a_width, good):
    """Bin-mean quadrature (setup refused sinc_cutoff): each row's profile
    integrated over each node's bin, written as the bin mean. When the
    device Fourier reduction applies (#1192), the rows are queued instead and
    reduced together after the last row.

    Validation: sinc-bin-integration
    """
    if st.bin_line_queues is not None:
        st.bin_line_queues.add(targets, E_r, a_width, good)
        return
    chunk = st.request.chunk
    n_rows = E_r.size
    for j0 in range(0, n_rows, chunk):
        sl = slice(j0, min(j0 + chunk, n_rows))
        m = good[sl]
        if not m.any():
            continue
        S = sincsq_bin_lineshape(a_width[sl][m], E_r[sl][m], st.bin_edges, st.bin_inv_width)
        for w, tgt in targets:
            tgt += w[sl][m] @ S


def _reduce_lineshapes(st, targets, E_r, a_width, good):
    """Step 7 reduction: add each ``(w, tgt)`` pair's ``w @ sinc^2`` for the
    ``good`` rows, under bin-mean, full-axis node, or ``sinc_cutoff``-windowed
    quadrature. On NumPy the node path takes the fused CPU kernel.
    """
    chunk = st.request.chunk
    sinc_cutoff = st.request.sinc_cutoff
    E_grid = st.E_grid
    n_rows = E_r.size
    if st.bin_edges is not None:
        _reduce_bin_mean(st, targets, E_r, a_width, good)
    elif st.row_tail is not None:
        # Support-windowed node reduction with the analytic far tail.
        # Validation: node-support-window-tail
        accumulate_sincsq_windowed(
            E_r[good],
            a_width[good],
            [w[good] for w, _ in targets],
            E_grid,
            [t for _, t in targets],
            st.row_tail,
            range(len(targets)),
        )
    elif sinc_cutoff is None and numpy_backend():
        energy, width = E_r[good], a_width[good]
        for start in range(0, len(targets), 3):
            block = targets[start : start + 3]
            accumulate_sincsq(
                energy, width, [w[good] for w, _ in block], E_grid, [t for _, t in block]
            )
    elif sinc_cutoff is None:
        for j0 in range(0, n_rows, chunk):
            sl = slice(j0, min(j0 + chunk, n_rows))
            m = good[sl]
            if not m.any():
                continue
            S = _sincsq_lineshape(a_width[sl][m, None], E_grid[None, :], E_r[sl][m, None])
            for w, tgt in targets:
                tgt += w[sl][m] @ S
    else:
        order = xp.argsort(E_r)
        blk = 8192
        for j0 in range(0, order.size, blk):
            sel = order[j0 : j0 + blk]
            sel = sel[good[sel]]
            if sel.size == 0:
                continue
            half = sinc_cutoff / a_width[sel]
            lo = float(_to_cpu((E_r[sel] - half).min()))
            hi = float(_to_cpu((E_r[sel] + half).max()))
            i0, i1 = _sinc_window_bounds(E_grid, lo, hi)
            if i1 <= i0:
                continue
            S = _sincsq_lineshape(a_width[sel][:, None], E_grid[None, i0:i1], E_r[sel][:, None])
            for w, tgt in targets:
                tgt[i0:i1] += w[sel] @ S
