"""The surviving lines of a batched CXR block and their reduction onto the
energy grid (steps 6 and 7 of ``_batched._batched_incoherent_block``).

Split from ``_batched.py`` to keep that module under the line budget.
"""

from ...._backend import xp
from ....materials.crystal import ALPHA_FS, HBARC_EV_ANG
from ..segment_escape import piece_mean_transmission
from . import _native_line
from ._bin_quadrature import sincsq_bin_lineshape
from ._cpu_reduce import accumulate_sincsq
from ._cpu_reduce import numpy_backend as _numpy_backend
from ._escape_mu import escape_mu
from ._kernels import _PREF_C1, _sincsq_lineshape
from ._node_window import accumulate_sincsq_windowed


def escape_survivors(st, blk, A2, WM, mu_tables=None):
    """Steps 6+7 on the production route: the surviving lines' ``(gm_idx, E_r,
    a_width, weight)`` in ``flatnonzero`` order, the values
    ``_batched._escape_weights`` and the survivor gathers of
    ``_batched._batched_incoherent_block`` produce, from one native pass under
    ``rust``. ``None`` when the fused twin does not apply.

    Validation: segment-escape-average
    """
    if not _native_line.survivor_route(blk.omega_res, blk.E_res, blk.keep):
        return None
    frac, path_start, path_end = (a[blk.sb] for a in st.escape_pieces)
    piece_fraction = st.piece_fraction[blk.sb][:, None]
    mu = blk.mu[..., None] if mu_tables is None else escape_mu(mu_tables, blk.E_res)
    # On the NumPy backend ``_fused.piece_transmission`` never applies.
    T_raw = piece_mean_transmission(frac, path_start, path_end, mu, xp=xp)
    return _native_line.escape_survivors(
        blk.omega_res, blk.t_L, T_raw, piece_fraction, blk.slope, A2, WM,
        ALPHA_FS, _PREF_C1, 2.0 * HBARC_EV_ANG, blk.E_res, blk.keep,
    )  # fmt: skip


def reduce_lines(st, E_r_f, aw_f, targets):
    """Add the surviving lines' ``sinc^2`` profiles to each target spectrum;
    ``targets`` pairs each spectrum with its weights at the survivors."""
    E_grid = st.E_grid
    # Existing accumulation retained as the CPU / compatibility fallback.
    if st.row_tail is not None:  # Validation: node-support-window-tail
        accumulate_sincsq_windowed(
            E_r_f,
            aw_f,
            [w for w, _ in targets],
            E_grid,
            [tgt for _, tgt in targets],
            st.row_tail,
            range(len(targets)),
        )
        return
    if st.bin_line_queues is not None:  # Validation: cxr-line-fourier-reduction
        st.bin_line_queues.add(targets, E_r_f, aw_f, slice(None))
        return
    if st.bin_edges is None and _numpy_backend():
        accumulate_sincsq(E_r_f, aw_f, [w for w, _ in targets], E_grid, [tgt for _, tgt in targets])
        return
    chunk = st.request.chunk
    for w_f, tgt in targets:
        for j0 in range(0, E_r_f.size, chunk):
            sl2 = slice(j0, min(j0 + chunk, E_r_f.size))
            if st.bin_edges is not None:  # Validation: sinc-bin-integration
                S = sincsq_bin_lineshape(aw_f[sl2], E_r_f[sl2], st.bin_edges, st.bin_inv_width)
            else:
                S = _sincsq_lineshape(aw_f[sl2][:, None], E_grid[None, :], E_r_f[sl2][:, None])
            tgt += w_f[sl2] @ S
