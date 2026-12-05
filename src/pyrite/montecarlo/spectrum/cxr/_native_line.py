"""CPU dispatch of the batched CXR line interpolation to the Rust core.

Under ``PYRITE_KERNEL_BACKEND=rust`` with the NumPy array backend, the line
bracket, the table gather and the ``delta_tab`` interpolation of
:mod:`._kernels` route to their ``pyrite._native`` twins
(``spectrum_line_bracket``, ``spectrum_line_gather``, ``spectrum_interp_index``,
``spectrum_interp_gather1d``), each launched with Numba's thread count so the
rayon pool matches the Numba kernels. The fused block chains -- the in-medium
resonance root of :mod:`._kernels` and the two-polarization line amplitude of
:mod:`._batched`, and the block kinematics and slope guard of
:mod:`._block_prologue` -- route to ``spectrum_host_in_medium_kinematics``,
``spectrum_host_line_amplitudes``, ``spectrum_host_block_kinematics`` and
``spectrum_host_slope_allowed`` the same way. Every entry point returns
``None`` when the twin does not apply -- a non-``rust`` backend, a non-NumPy
``xp``, an unexpected dtype or a non-C-contiguous array -- and the caller keeps
the NumPy reference. The bracket twin additionally requires the calibrated
``numpy_signed_zero`` rounding site, because its ``log_frac`` bounds with
``minimum``/``maximum``; see :func:`pyrite._util.kernel_backend.native_rounding_verified`.
"""

import numpy as np
from numba import get_num_threads

from ...._backend import REAL, xp
from ...._util.kernel_backend import kernel_backend, native_rounding_verified


def _native_ok(dtypes, *arrays):
    """True under ``rust`` for C-contiguous CPU NumPy arrays of these dtypes."""
    return (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and all(
            a.dtype == dt and a.flags.c_contiguous for a, dt in zip(arrays, dtypes, strict=True)
        )
    )


def line_bracket(omega_res, delta, grad2, cxr_electron, e_tab_g, hbarc, lo_keep, hi_keep):
    """The fused ``spectrum_line_bracket`` twin of ``_batched._line_bracket``.

    Returns ``(k_mag, E_res, keep, idx, frac, log_frac, below, above)``, or
    ``None`` when the twin does not apply. The twin's ``log_frac`` bounds with
    ``minimum``/``maximum``, so it routes only when the ``numpy_signed_zero``
    site is verified.
    """
    if not (
        _native_ok((np.float64,) * 4 + (np.bool_,), omega_res, delta, grad2, e_tab_g, cxr_electron)
        and native_rounding_verified("numpy_signed_zero")
    ):
        return None
    from pyrite import _native

    return _native.spectrum_line_bracket(
        omega_res,
        delta,
        grad2,
        cxr_electron,
        e_tab_g,
        hbarc,
        lo_keep,
        hi_keep,
        threads=get_num_threads(),
    )


def gather_line_tables(*args):
    """The fused ``spectrum_line_gather`` twin of ``_interp_gather_cxr_tables``.

    ``args`` are ``(idx, frac, log_frac, below, above, chi_re_tab, chi_im_tab,
    u_re_tab, u_im_tab, log_mu_tab, table_row)``; returns the five gathered
    tables, or ``None`` when the twin does not apply.
    """
    dtypes = (np.intp, np.float64, np.float64, np.bool_, np.bool_) + (np.float64,) * 5 + (np.int32,)
    if not _native_ok(dtypes, *args):
        return None
    from pyrite import _native

    return _native.spectrum_line_gather(*args, threads=get_num_threads())


def interp_index(x, grid):
    """The ``spectrum_interp_index`` twin of ``_kernels._interp_index``.

    Returns ``(idx, frac, below, above)`` for ``x`` against ``grid``, or
    ``None`` when the twin does not apply.
    """
    if not _native_ok((np.float64, np.float64), x, grid):
        return None
    from pyrite import _native

    return _native.spectrum_interp_index(x, grid, threads=get_num_threads())


def interp_gather1d(idx, frac, below, above, f):
    """The ``spectrum_interp_gather1d`` twin of ``_kernels._interp_gather1d``.

    Returns the gathered 1-D table ``f`` at the shared bracket, or ``None``
    when the twin does not apply.
    """
    dtypes = (np.intp, np.float64, np.bool_, np.bool_, np.float64)
    if not _native_ok(dtypes, idx, frac, below, above, f):
        return None
    from pyrite import _native

    return _native.spectrum_interp_gather1d(idx, frac, below, above, f, threads=get_num_threads())


def _float64_arg(value):
    """True for a float64 ndarray of any shape and strides, or a real scalar."""
    if isinstance(value, np.ndarray):
        return value.dtype == np.float64
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _table_ok(value):
    """True for a 1-D float64 ndarray (borrowed or copied by the binding)."""
    return isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype == np.float64


def in_medium_root(denom_vac, v_dot_g, delta_tab, e_tab, v_dot_grad=None, grad2=None):
    """The fused ``spectrum_host_in_medium_kinematics`` twin of
    ``_kernels._in_medium_kinematics``; same argument order, ``hbarc`` and
    ``rtol`` pinned to ``HBARC_EV_ANG`` and ``_kernels._RESONANCE_ROOT_RTOL``.

    Returns ``(denom, delta)``, or ``None`` when the twin does not apply: a
    non-``rust`` backend, a non-NumPy ``xp``, an operand that is neither a
    float64 array (any shape and strides) nor a real scalar (``v_dot_grad``
    and ``grad2`` may also be ``None``), a table that is not a 1-D float64
    array of the other's length with at least two nodes, or operands whose
    shapes do not broadcast together.
    """
    from ....materials.crystal import HBARC_EV_ANG
    from ._kernels import _RESONANCE_ROOT_RTOL  # lazy: _kernels imports this module

    operands = (denom_vac, v_dot_g, v_dot_grad, grad2)
    if not (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and all(a is None or _float64_arg(a) for a in operands)
        and _table_ok(delta_tab)
        and _table_ok(e_tab)
        and delta_tab.size == e_tab.size
        and e_tab.size >= 2
    ):
        return None
    try:
        np.broadcast_shapes(*[np.shape(a) for a in operands if a is not None])
    except ValueError:
        return None
    from pyrite import _native

    return _native.spectrum_host_in_medium_kinematics(
        denom_vac,
        v_dot_g,
        v_dot_grad,
        grad2,
        delta_tab,
        e_tab,
        float(HBARC_EV_ANG),
        float(_RESONANCE_ROOT_RTOL),
        threads=get_num_threads(),
    )


def line_amplitudes(st, bt, blk, with_components):
    """The fused ``spectrum_host_line_amplitudes`` twin of
    ``_batched._line_amplitudes``.

    Returns ``(A2, A2_pxr, A2_cbs)``, or ``None`` when the twin does not apply:
    a non-``rust`` backend, a non-NumPy ``xp``, an argument that is neither a
    float64 array (any shape and strides) nor a real scalar, or arguments whose
    shapes do not broadcast together.
    """
    grad = st.escape_gradient[blk.sb]
    es, ep = bt.ES, bt.EP
    args = (
        blk.vx,
        blk.vy,
        blk.vz,
        es[:, 0][None, :],
        es[:, 1][None, :],
        es[:, 2][None, :],
        ep[:, 0][None, :],
        ep[:, 1][None, :],
        ep[:, 2][None, :],
        grad[:, 0, None],
        grad[:, 1, None],
        grad[:, 2, None],
        blk.omega_res,
        blk.delta,
        bt.G_DOT_ES[None, :],
        bt.G_DOT_EP[None, :],
        blk.chi_re,
        blk.chi_im,
        blk.u_re,
        blk.u_im,
        bt.g2,
        blk.k_mag,
        blk.vdg,
        blk.k_dot_g,
        blk.k_dot_v,
        blk.gamma,
        blk.detuning,
    )
    if not (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and all(_float64_arg(a) for a in args)
    ):
        return None
    try:
        np.broadcast_shapes(*[np.shape(a) for a in args])
    except ValueError:
        return None
    from pyrite import _native

    from ._recoil import _recoil_compton_ang

    return _native.spectrum_host_line_amplitudes(
        *args, _recoil_compton_ang(), bool(with_components), threads=get_num_threads()
    )


def polarization_terms(vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta):
    """The fused ``spectrum_host_polarization_terms`` twin of ``_batched._polarization_terms``.

    Returns ``(v_dot_e, k_dot_e)`` over the NumPy broadcast of the arguments,
    or ``None`` when the twin does not apply: a non-``rust`` backend, a
    non-NumPy ``xp``, an argument that is neither a float64 array (any
    shape and strides, zero strides included) nor a real scalar, or
    arguments whose two results would not share one broadcast shape (the
    twin writes both on the joint grid; the reference broadcasts each alone).
    """
    args = (vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta)
    if not (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and all(_float64_arg(a) for a in args)
    ):
        return None
    shapes = [np.shape(a) for a in args]
    try:
        joint = np.broadcast_shapes(*shapes)
        if np.broadcast_shapes(*shapes[:6]) != joint or np.broadcast_shapes(*shapes[3:]) != joint:
            return None
    except ValueError:
        return None
    from pyrite import _native

    return _native.spectrum_host_polarization_terms(*args, threads=get_num_threads())


def _broadcast_route(spanning, rest):
    """The common checks of the fused elementwise twins.

    True under ``rust`` on the NumPy backend when every argument is a float64
    array (any shape and strides) or a real scalar, the arguments broadcast
    together, and the ``spanning`` ones alone already span the full grid, so
    every reference output has the grid's shape.
    """
    args = (*spanning, *rest)
    if not (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and all(_float64_arg(a) for a in args)
    ):
        return False
    try:
        grid = np.broadcast_shapes(*[np.shape(a) for a in args])
        return np.broadcast_shapes(*[np.shape(a) for a in spanning]) == grid
    except ValueError:
        return False


def block_kinematics(
    vx, vy, vz, gx, gy, gz, g0, g1, g2_grad, n_dot_g, delta, denom, g2, r_num, r_den
):
    """The fused ``spectrum_host_block_kinematics`` twin of ``block_n_dot_g``
    followed by ``_kernels._cxr_kin_core``.

    Returns ``(omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg, k_dot_v)``, or
    ``None`` when the twin does not apply (see :func:`_broadcast_route`; ``v.g``,
    from the velocity and ``g`` components, must span the grid).
    """
    spanning = (vx, vy, vz, gx, gy, gz)
    rest = (g0, g1, g2_grad, n_dot_g, delta, denom, g2, r_num, r_den)
    if not _broadcast_route(spanning, rest):
        return None
    from pyrite import _native

    return _native.spectrum_host_block_kinematics(*spanning, *rest, threads=get_num_threads())


def slope_allowed(denom, omega_res, inv_E, gamma):
    """The fused ``spectrum_host_slope_allowed`` twin of the slope and guard of
    ``_block_prologue.block_slope_keep``.

    Returns ``(slope, allowed)``, or ``None`` when the twin does not apply (see
    :func:`_broadcast_route`; the slope's ``denom, omega_res, inv_E`` must span
    the grid).
    """
    if not _broadcast_route((denom, omega_res, inv_E), (gamma,)):
        return None
    from pyrite import _native

    return _native.spectrum_host_slope_allowed(
        denom, omega_res, inv_E, gamma, threads=get_num_threads()
    )


def escape_weights(
    omega_res, t_L, t_raw, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc
):
    """The fused ``spectrum_host_escape_weights`` twin of ``_batched._escape_weights``
    after its transmission call.

    Returns ``(T_abs, pref, a_width, weight, ok)`` with ``ok`` the finite and
    positive guard of ``weight`` (the caller applies ``keep & ok``), or
    ``None`` when the twin does not apply (see :func:`_broadcast_route`;
    ``omega_res`` and ``t_raw`` must span the grid, so every output has it).
    """
    spanning = (omega_res, t_raw)
    rest = (t_L, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc)
    if not _broadcast_route(spanning, rest) or np.shape(omega_res) != np.shape(t_raw):
        return None
    from pyrite import _native

    return _native.spectrum_host_escape_weights(
        omega_res, t_L, t_raw, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc,
        threads=get_num_threads(),
    )  # fmt: skip


def survivor_route(omega_res, E_res, keep):
    """True when :func:`escape_survivors` can take a block, checked before its
    transmission is computed: ``rust`` on the NumPy backend, float64
    ``omega_res`` and ``E_res`` of one shape, and a C-contiguous bool ``keep``
    of that shape.
    """
    return (
        kernel_backend() == "rust"
        and getattr(xp, "__name__", "") == "numpy"
        and isinstance(omega_res, np.ndarray)
        and omega_res.dtype == np.float64
        and isinstance(E_res, np.ndarray)
        and E_res.dtype == np.float64
        and E_res.shape == omega_res.shape
        and isinstance(keep, np.ndarray)
        and keep.dtype == np.bool_
        and keep.shape == omega_res.shape
        and keep.flags.c_contiguous
    )


def escape_survivors(
    omega_res, t_L, t_raw, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc, E_res, keep
):
    """The fused ``spectrum_host_escape_survivors`` twin of ``_escape_weights``
    after its transmission call, then ``flatnonzero(keep & ok)`` and the
    gathers of ``E_res``, ``a_width`` and ``weight``.

    Returns ``(gm_idx, E_r, a_width, weight)``, or ``None`` when the twin does
    not apply: see :func:`_broadcast_route`; ``omega_res``, ``t_raw`` and
    ``E_res`` must span the grid, and ``keep`` must be a C-contiguous bool
    array of the grid's shape.
    """
    spanning = (omega_res, t_raw, E_res)
    rest = (t_L, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc)
    if not _broadcast_route(spanning, rest):
        return None
    grid = np.shape(omega_res)
    if not (
        np.shape(t_raw) == grid
        and np.shape(E_res) == grid
        and isinstance(keep, np.ndarray)
        and keep.dtype == np.bool_
        and keep.shape == grid
        and keep.flags.c_contiguous
    ):
        return None
    from pyrite import _native

    return _native.spectrum_host_escape_survivors(
        omega_res, t_L, t_raw, piece_fraction, denom, A2, WM, alpha_fs, pref_c1, two_hbarc,
        E_res, keep, threads=get_num_threads(),
    )  # fmt: skip


def formation_parts(v, apb, bma, q, series_w2, xp):
    """The fused ``spectrum_host_formation_factor`` twin of
    ``_formation.formation_factor`` up to its complex assembly.

    Returns ``(re, im)``, or ``None`` when the twin does not apply: ``xp`` is
    not NumPy, see :func:`_broadcast_route` (``v`` must span the grid), or
    NumPy's error state would raise on the reference's warnings.
    """
    if xp is not np or not _broadcast_route((v,), (apb, bma, q)):
        return None
    if "raise" in np.geterr().values():
        return None
    from pyrite import _native

    return _native.spectrum_host_formation_factor(
        v, apb, bma, q, float(series_w2), threads=get_num_threads()
    )


def recoil_pair_tail(vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den):
    """The fused ``spectrum_host_recoil_pair_tail`` twin of the tail of
    ``_block_prologue.block_recoil_pair``: ``(denom_row + r_den,
    (vx gx + vy gy + vz gz) - r_num)``, or ``None`` when the twin does not
    apply (see :func:`_broadcast_route`; both reference outputs must span the
    grid).
    """
    args = (vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den)
    if not _broadcast_route((vx, vy, vz, gx, gy, gz, r_num), (denom_row, r_den)):
        return None
    try:
        grid = np.broadcast_shapes(*[np.shape(a) for a in args])
        if np.broadcast_shapes(np.shape(denom_row), np.shape(r_den)) != grid:
            return None
    except ValueError:
        return None
    from pyrite import _native

    return _native.spectrum_host_recoil_pair_tail(*args, threads=get_num_threads())


def _c_array(value, shape, dtype=np.float64):
    return (
        type(value) is np.ndarray
        and value.dtype == dtype
        and value.flags.c_contiguous
        and value.flags.aligned
        and value.shape == shape
    )


def _block_tables(st, bt):
    """Validate the reflection, coupling and attenuation layout of a block."""
    cols = bt.N_g
    vectors = (bt.G, bt.ES, bt.EP)
    reflection_rows = (bt.g2, bt.n_dot_g, bt.WM)
    dots = (bt.G_DOT_ES, bt.G_DOT_EP)
    if not (
        all(_c_array(a, (cols, 3)) for a in vectors)
        and all(_c_array(a, (1, cols)) for a in reflection_rows)
        and all(_c_array(a, (cols,)) for a in dots)
        and _c_array(bt.ROW_TABLE, (cols,), np.int32)
    ):
        return None
    energy, delta, log_mu = st.E_tab_g, st.delta_tab_g, st.log_mu_tab_g
    couplings = (bt.CHI_RE, bt.CHI_IM, bt.U_RE, bt.U_IM)
    if not (_table_ok(energy) and energy.size >= 2 and _c_array(energy, energy.shape)):
        return None
    if not (
        _c_array(delta, energy.shape)
        and all(
            isinstance(a, np.ndarray) and a.ndim == 2 and _c_array(a, (a.shape[0], energy.size))
            for a in (*couplings, log_mu)
        )
        and all(a.shape == couplings[0].shape for a in couplings)
        and np.all((bt.ROW_TABLE >= 0) & (bt.ROW_TABLE < couplings[0].shape[0]))
    ):
        return None

    reflections = (*vectors, bt.g2[0], bt.n_dot_g[0], *dots, bt.WM[0], bt.ROW_TABLE)
    return reflections, (energy, delta, couplings, log_mu)


def _layer_attenuation_tables(tables):
    """Borrow the exact EPDL tables used by the native layered escape route."""
    from ....materials.photon_cross_sections import EPDL_E_MAX_EV, EPDL_E_MIN_EV
    from ._escape_mu import ExactMuTable

    exact = []
    for table in tables:
        if type(table) is not ExactMuTable or not _table_ok(table.knots):
            return None
        columns = (table.knots, table.value, table.slope)
        if table.knots.size < 2 or not all(_c_array(a, table.knots.shape) for a in columns):
            return None
        exact.append(columns)
    return (exact, EPDL_E_MIN_EV, EPDL_E_MAX_EV) if exact else None


def _block_rows(st, bt, sb, layers):
    """Check row slices and hoist the same two NumPy length-three reductions."""
    source = (
        st.v_all, st.escape_gradient, st.denom_all, st.piece_fraction,
        bt.gamma_full, bt.t_L_full, st.cxr_electron, *st.escape_pieces,
    )  # fmt: skip
    if any(type(a) is not np.ndarray or a.ndim == 0 for a in source):
        return None
    v, grad, denom, piece_fraction, gamma, t_l, electron, fraction, start, end = (
        a[sb] for a in source
    )
    n = len(v)
    # The groove uses one gradient broadcast over all rows.
    if grad.shape == (n, 3) and grad.strides == (0, grad.itemsize):
        grad = np.ascontiguousarray(grad)
    if not (
        _c_array(v, (n, 3))
        and _c_array(grad, (n, 3))
        and all(_c_array(a, (n,)) for a in (denom, piece_fraction))
        and all(_c_array(a, (n, 1)) for a in (gamma, t_l))
        and _c_array(electron, (n,), np.bool_)
        and fraction.ndim == 2
        and fraction.shape[1] > 0
        and _c_array(fraction, (n, fraction.shape[1]))
        and all(_c_array(a, (*fraction.shape, layers)) for a in (start, end))
    ):
        return None
    grad2 = (grad**2).sum(axis=1)
    v_dot_grad = (v * grad).sum(axis=1)
    return (
        v, grad, grad2, v_dot_grad, denom, gamma[:, 0], t_l[:, 0], electron,
        piece_fraction, fraction, start, end,
    )  # fmt: skip


def incoherent_block(st, bt, sb, cxr_batch=None):
    """Return one CPU block's compacted survivors, or `None` for the existing chain."""
    from ....materials.crystal import ALPHA_FS, HBARC_EV_ANG
    from ._kernels import _PREF_C1, _RESONANCE_ROOT_RTOL
    from ._recoil import _RECOIL_HBARC_EV_ANG, _recoil_compton_ang

    req = st.request
    if (
        kernel_backend() != "rust"
        or req.coherent
        or req.components
        or req.truncation_audit is not None
        or cxr_batch is not None
        or getattr(xp, "__name__", "") != "numpy"
        or np.dtype(REAL) != np.float64
        or "raise" in np.geterr().values()
        or _RECOIL_HBARC_EV_ANG != HBARC_EV_ANG
        or not native_rounding_verified("numpy_signed_zero")
    ):
        return None
    tables = _block_tables(st, bt)
    if tables is None:
        return None
    reflections, couplings = tables
    exact = None
    if bt.escape_mu is not None:
        exact = _layer_attenuation_tables(bt.escape_mu)
        if exact is None:
            return None
    rows = _block_rows(st, bt, sb, 1 if exact is None else len(exact[0]))
    if rows is None:
        return None
    from pyrite import _native

    params = (
        HBARC_EV_ANG, _RESONANCE_ROOT_RTOL, bt.lo_keep, bt.hi_keep,
        _recoil_compton_ang(), ALPHA_FS, _PREF_C1,
    )  # fmt: skip
    return _native.spectrum_host_incoherent_block(
        *rows, *reflections, *couplings, exact, params, threads=get_num_threads()
    )


def accumulate_incoherent_block(st, bt, sb, cxr_batch):
    """Use the standard reducer when the fused block applies."""
    survivors = incoherent_block(st, bt, sb, cxr_batch)
    if survivors is None:
        return False
    gm_idx, energy, width, weight = survivors
    if gm_idx.size:
        from ...runner import _nsys_pop, _nsys_push
        from ._line_reduce import reduce_lines

        _nsys_push("pyrite.lines.accum")
        reduce_lines(st, energy, width, [(weight, st.spec)])
        _nsys_pop()
    return True
