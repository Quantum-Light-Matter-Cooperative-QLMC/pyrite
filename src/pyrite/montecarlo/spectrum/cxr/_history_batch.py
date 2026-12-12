"""Opt-in bounded pair tiles for joint history roll/mosaic CUDA scoring.

Reuse the established batched incoherent Snell/recoil, coupling interpolation,
polarization amplitudes, escape and audit code. Unlike static orientations,
geometry is (segment, reflection, xyz) in this route. Never allocate a
segment x reflection x photon-energy tensor.
"""

from types import SimpleNamespace

import numpy as np

from ...._backend import REAL, xp
from ....materials.crystal import reciprocal_g_vector
from ._history_geometry_gpu import batched_history_geometry, fused_history_gather
from ._history_tuning import history_tile_limits

# Internal fixed bounds, not a new scientific knob. Outer device admission and
# transactional OOM replay still own the complete spectrum call.
PAIR_TARGET = 131072
REFLECTION_TILE = 16


def can_batch_history(st):
    """Only the existing ordinary joint incoherent HOPG envelope."""
    req = st.request
    return (
        st.mosaic_sampled is not None
        and not st.grouped
        and st.gid_all is None
        and st.bin_edges is not None
        and st.row_tail is None
        and (req.truncation_audit is None or req.truncation_audit.get("attribute") is None)
    )


def _reciprocal_vectors(st):
    vectors = []
    for hkl in st.request.hkl_list:
        g, _ = reciprocal_g_vector(hkl, st.info["lattice"])
        vectors.append(g if st.R_orient is None else st.R_orient @ g)
    return np.asarray(vectors, dtype=np.float64).reshape(-1, 3)


def _segment_columns(st):
    from ._kernels import _escape_length, _line_keep_window, _segment_escape_distance

    lo, hi = _line_keep_window(st.E_grid_host, st.request.truncation_audit)
    if st.escape_ends is not None:
        escape = 0.5 * (st.escape_ends[0] + st.escape_ends[1])
    elif st.finite_footprint:
        escape = _segment_escape_distance(st.segments, st.n_hat, xp=xp)
    else:
        escape = _escape_length(st.seg_r[:, 2], st.thickness, float(st.n_hat[2]))
    return dict(
        lo_keep=lo,
        hi_keep=hi,
        gamma_full=st.gamma_all[:, None],
        t_L_full=st.t_L_all[:, None],
        L_esc_full=escape[:, None],
    )


def _score_tile(st, columns, tables, geom, rows, g2, weight, mu_tables):
    from ._batched import _batched_block, _batched_incoherent_block

    ng = int(g2.size)
    chi_re, chi_im, u_re, u_im = tables
    row_table = xp.arange(ng, dtype=np.int32)
    # Geometry is computed once per represented primary, then the bounded
    # gather below repeats it only for the segments in the current tile.
    _, pair_target = history_tile_limits()
    step = max(1, pair_target // ng)
    bt = SimpleNamespace(
        **columns,
        N_g=ng,
        g2=g2[None, :],
        WM=xp.full((1, ng), weight, dtype=REAL),
        CHI_RE=chi_re,
        CHI_IM=chi_im,
        U_RE=u_re,
        U_IM=u_im,
        ROW_TABLE=row_table,
        escape_mu=mu_tables,
    )
    for start in range(0, int(rows.size), step):
        sb = slice(start, min(start + step, int(rows.size)))
        G, ES, EP, ng_dot, ges, gep = fused_history_gather(geom, rows[sb], st.n_hat_d)
        bt.gx, bt.gy, bt.gz = G[..., 0], G[..., 1], G[..., 2]
        bt.ES, bt.EP = ES, EP
        bt.n_dot_g, bt.G_DOT_ES, bt.G_DOT_EP = ng_dot, ges, gep
        blk = _batched_block(st, bt, sb)
        # Existing per-call line queue and audit; do not flush an outer sink
        # or change the incident-primary denominator. The compacted pair
        # order differs from the per-hkl reference and needs parity testing.
        _batched_incoherent_block(st, bt, blk, None)
        del blk


def accumulate_history_batched(st, tables, c, s, rows, mu_tables):
    from ._fiber_history import tilt_terms

    vectors = _reciprocal_vectors(st)
    g2 = np.asarray([float(g @ g) for g in vectors], dtype=REAL)
    columns = _segment_columns(st)
    n = xp.asarray(st.n_hat, dtype=np.float64)
    sampled = st.mosaic_sampled
    if sampled.tilts.shape[0] != c.size:
        raise RuntimeError("sampled mosaic and fiber history populations disagree")
    # Bound both primary geometry and segment/reflection intermediates.
    reflection_tile, pair_target = history_tile_limits()
    width = min(reflection_tile, max(1, pair_target // max(1, int(c.size))))
    for draw in range(sampled.draws):
        terms = tilt_terms(sampled.tilts[:, draw, :], xp=xp)
        for start in range(0, len(vectors), width):
            tile = slice(start, min(start + width, len(vectors)))
            geom = batched_history_geometry(vectors[tile], c, s, n, terms)
            _score_tile(
                st,
                columns,
                tuple(a[tile] for a in tables),
                geom,
                rows,
                xp.asarray(g2[tile]),
                1.0 / sampled.draws,
                mu_tables,
            )
            del geom
