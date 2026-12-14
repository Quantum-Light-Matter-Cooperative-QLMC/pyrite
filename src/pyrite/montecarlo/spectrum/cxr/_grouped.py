"""Flight-grouped incoherent reduction: rows of one flight add as fields.

``sum_f sum_pol |sum_{j in f} c_pol,j F_j(E) exp(i phi_j(E))|^2`` with
``phi_j = d_j omega - g.r_j - L_esc,j delta omega`` (``_per_hkl`` §7b);
through a K-layer stack the escape term is ``sum_l L_l delta_l omega``. Every
row's phase terms are first referenced to its flight's first row: a phase
common to one flight cancels in ``|field|^2``, so this is exact, and it keeps
the arguments at the flight's own extent instead of the trajectory's absolute
age and position (~1e4 rad), which float32 cannot resolve. The references are
formed in float64 from ``st.grouped_phase64``.

The NumPy backend takes the fused host kernel
(:func:`._cpu_reduce.accumulate_grouped_formation`); float32 CuPy takes the
segmented intensity kernel of the coherent streaming route, keyed by flight
instead of electron. ``_setup`` refuses every other backend.

Validation: coherent-formation-absorption, xray-layered-escape-phase
"""

from dataclasses import replace

import numpy as np

from ...._backend import REAL, _to_cpu, xp
from ....materials.crystal import ALPHA_FS, HBARC_EV_ANG
from ._cpu_reduce import accumulate_grouped_formation, numpy_backend
from ._formation import _escape_phase, _formation_good, _formation_SP
from ._kernels import _energy_slices, _flight_blocks
from ._mosaic_sampled import kept_orientation
from ._node_window import accumulate_grouped_windowed, grouped_window_plan
from ._stokes import _add_stokes, _stokes_powers, lab_fields
from ._temporal import add_boxes, formation_mean_transmission


def _flight_layout(gid):
    """Stable flight order, group bounds and each sorted row's flight index."""
    perm = xp.argsort(gid, kind="stable")
    gid = gid[perm]
    new = xp.ones(gid.size, dtype=bool)
    new[1:] = gid[1:] != gid[:-1]
    starts = xp.flatnonzero(new)
    bounds = xp.concatenate((starts, xp.asarray([gid.size], dtype=starts.dtype)))
    return perm, starts, bounds, xp.cumsum(new) - 1


def _referenced_phases(st, idx, sel, starts, flight, recoil_phase, g_vec_d, L_esc):
    """Float64 ``(d, g.r, L_esc)`` per sorted row minus its flight's first row.

    ``g_vec_d`` is one vector, or per row ``(n, 3)`` aligned with ``idx``
    under the sampled mosaic. Validation: mosaic-mc-sampled
    """
    d64, r64 = st.grouped_phase64
    f64 = np.float64

    def minus_first(a):
        return a - a[starts][flight]

    rows = idx[sel]
    d = minus_first(d64[rows] + recoil_phase[0][sel].astype(f64))
    dr = minus_first(r64[rows])
    if g_vec_d.ndim == 2:
        # Per-history crystallite (``g_vec_d`` aligned with ``idx``): every row
        # of one flight shares its history's g, so the flight-common phase
        # still cancels.
        g_dot_dr = (dr * g_vec_d[sel].astype(f64)).sum(axis=1)
    else:
        g_dot_dr = dr @ g_vec_d.astype(f64)
    g_phase = g_dot_dr + minus_first(recoil_phase[1][sel].astype(f64))
    return d, g_phase, minus_first(L_esc[sel].astype(f64))


def accumulate_flight_grouped(st, idx, sel, coefs, cxr_rows, L_esc, recoil_phase, g_vec_d, wm):
    """Add one reflection's flight-grouped intensity, times ``wm``, into ``st.spec``.

    ``idx`` are the reflection's kept rows, ``sel`` the finite ones within
    them; ``coefs``, ``cxr_rows``, ``L_esc`` and ``recoil_phase`` are indexed
    like ``idx``; so is ``g_vec_d`` when it is per row ``(n, 3)`` (sampled
    mosaic). Validation: coherent-formation-absorption,
    xray-layered-escape-phase
    """
    perm, starts, bounds, flight = _flight_layout(st.gid_all[idx[sel]])
    sel = sel[perm]
    d, g_phase, L_rel = _referenced_phases(
        st, idx, sel, starts, flight, recoil_phase, g_vec_d, L_esc
    )
    lines = cxr_rows.take(sel)
    sel_coefs = [c[sel] for c in coefs]
    # A layered stack carries (n, K) paths against the (K, n_E) per-layer grid.
    # Validation: xray-layered-escape-phase
    layer_dom = getattr(st, "layer_delta_omega", None)
    grids = (st.E_grid, st.omega_grid, st.delta_omega_grid if layer_dom is None else layer_dom)
    # The window plans a scalar delta-omega grid; a layered stack takes the
    # full-node reduction, which is the reference the window approximates.
    if st.node_tail is not None and layer_dom is None:  # Validation: node-support-window-tail
        accumulate_grouped_windowed(
            lines, d, g_phase, L_rel, sel_coefs, bounds, grids, st.spec, wm, st.node_tail
        )
        return
    if numpy_backend():
        accumulate_grouped_formation(
            lines, d, g_phase, L_rel, sel_coefs, bounds, grids, st.spec, wm
        )
        return
    _device_grouped(lines, d, g_phase, L_rel, sel_coefs, bounds, grids, st.spec, wm)


def _device_grouped(lines, d, g_phase, L_rel, coefs, bounds, grids, spec, wm):
    """Float32 CuPy segmented reduction of the referenced rows.

    Layered rows go to the kernel layer-major. Validation: xray-layered-escape-phase
    """
    from ..coherent_grouped_jit_kernel import run_coherent_grouped_intensity_kernel

    def f32(a):
        return xp.ascontiguousarray(a, dtype=xp.float32)

    E_vac, a_vac, half_dL, apb, bma, q = (f32(a) for a in lines)
    sigma = coefs[0]
    pi = coefs[1] if len(coefs) > 1 else xp.zeros_like(sigma)
    E_grid, _, delta_omega = grids
    n_layers = 1 if delta_omega.ndim == 1 else int(delta_omega.shape[0])
    if n_layers > 1:
        # Layer-major flattening: column k of every row, then row k of the grid.
        # The kernel indexes flat ``layer * n + i``, so pass 1-D buffers.
        L_rel = f32(L_rel.T).ravel()
        half_dL = f32(xp.asarray(lines[2]).T).ravel()
        delta_omega = f32(delta_omega).ravel()
    out = xp.zeros(E_grid.size, dtype=xp.float32)
    run_coherent_grouped_intensity_kernel(
        E_vac,
        a_vac,
        f32(d / HBARC_EV_ANG),
        f32(g_phase),
        f32(sigma.real),
        f32(sigma.imag),
        f32(pi.real),
        f32(pi.imag),
        f32(E_grid),
        xp.ascontiguousarray(bounds, dtype=xp.uint32),
        out=out,
        n_g=1,
        n_seg=int(E_vac.size),
        L_esc=f32(L_rel),
        delta_omega=f32(delta_omega),
        half_dL=half_dL,
        apb=apb,
        bma=bma,
        q=q,
        sinc_cutoff=None,
        n_layers=n_layers,
    )
    spec += out * wm


def _reduce_grouped_fields(st, bounds, cxr_rows_p, d_p, gp_p, Lesc_p, coefs_p, *, stokes):
    """Sum fields within a contiguous group, then add power or signed Stokes."""
    chunk = st.request.chunk
    E_grid = st.E_grid
    omega_grid = st.omega_grid
    delta_omega_grid = st.delta_omega_grid
    sinc_cutoff = st.request.sinc_cutoff
    shape = (len(st.stokes), E_grid.size) if stokes else E_grid.size
    row_total = xp.zeros(shape, dtype=xp.float64 if stokes else REAL)
    for ka, kb in _flight_blocks(bounds, chunk):
        rows = slice(bounds[ka], bounds[kb])
        block_lines = cxr_rows_p.take(rows)
        offsets = bounds[ka:kb] - bounds[ka]
        for e_sl in _energy_slices(bounds[kb] - bounds[ka], chunk, E_grid.size):
            arg = d_p[rows][:, None] * omega_grid[None, e_sl] - gp_p[rows][:, None]
            arg = arg - _escape_phase(Lesc_p[rows], delta_omega_grid[..., e_sl])
            SP = _formation_SP(st, block_lines, e_sl, sinc_cutoff=sinc_cutoff) * xp.exp(1j * arg)
            if stokes:
                x, y = (xp.add.reduceat(c[rows, None] * SP, offsets, axis=0) for c in coefs_p)
                for target, value in zip(row_total, _stokes_powers(st, x, y), strict=True):
                    target[e_sl] += value.sum(axis=0, dtype=xp.float64)
            else:
                for c in coefs_p:
                    field = xp.add.reduceat(c[rows][:, None] * SP, offsets, axis=0)
                    row_total[e_sl] += (xp.abs(field) ** 2).sum(axis=0)
    return row_total


def _flight_stokes(st, idx, sel, coefs, lines, L_esc, recoil_phase, g_vec_d, wm, e_s, e_p):
    perm, starts, bounds, flight = _flight_layout(st.gid_all[idx[sel]])
    sel = sel[perm]
    d, g_phase, L_rel = _referenced_phases(
        st, idx, sel, starts, flight, recoil_phase, g_vec_d, L_esc
    )
    lines = lines.take(sel)
    coefs = [c[sel] for c in coefs]
    e_s, e_p = kept_orientation(sel, g_vec_d, e_s, e_p)[1:]
    lab = lab_fields(st.stokes_basis, e_s, e_p, *coefs)
    if st.node_tail is not None and st.layer_delta_omega is None:
        _windowed_flight_stokes(st, lines, d, g_phase, L_rel, coefs, lab, bounds, wm)
        return
    phase_grid = st.delta_omega_grid if st.layer_delta_omega is None else st.layer_delta_omega
    st = replace(st, delta_omega_grid=phase_grid, request=replace(st.request, sinc_cutoff=None))
    powers = _reduce_grouped_fields(
        st,
        _to_cpu(bounds),
        lines,
        d,
        g_phase,
        L_rel,
        lab,
        stokes=True,
    )
    _add_stokes(st, powers, wm)


def _windowed_flight_stokes(st, lines, d, phase, L_esc, coefs, lab, bounds, wm):
    """Use common scalar support and subtract orthogonal analyzer powers."""
    grids = (st.E_grid, st.omega_grid, st.delta_omega_grid)
    tail = st.node_tail
    layout = grouped_window_plan(
        tail,
        tuple(_to_cpu(a) for a in lines),
        _to_cpu(d),
        _to_cpu(phase),
        _to_cpu(L_esc),
        [_to_cpu(c) for c in coefs],
        _to_cpu(bounds),
        tuple(_to_cpu(g) for g in grids),
    )[:4]
    x, y = lab
    a = 1.0 / np.sqrt(2.0)
    pairs = ((x, y), (a * (x + y), a * (x - y)), (a * (x - 1j * y), a * (x + 1j * y)))
    start = len(st.stokes) - 3
    if start:
        accumulate_grouped_windowed(
            lines, d, phase, L_esc, coefs, bounds, grids, st.stokes[0], wm, tail, layout=layout
        )
    for slot, (positive, negative) in enumerate(pairs, start):
        for field, sign in ((positive, 1), (negative, -1)):
            accumulate_grouped_windowed(
                lines,
                d,
                phase,
                L_esc,
                [field],
                bounds,
                grids,
                st.stokes[slot],
                sign * wm,
                tail,
                slot=slot,
                layout=layout,
            )


def _accumulate_grouped_row(
    st, idx, om, t_L, pol_A, cxr_rows, L_esc, recoil_phase, g_vec_d, wm, e_s, e_p
):
    """Build finite-time coefficients for one reflection's physical flights."""
    req = st.request
    polarized = st.stokes is not None
    amp = xp.sqrt(ALPHA_FS * om / (4.0 * xp.pi**2 * HBARC_EV_ANG))
    coefs = [(amp * t_L) * A_e for A_e in pol_A]
    good = _formation_good(amp, t_L, cxr_rows, coefs)
    sel = xp.flatnonzero(good)
    if sel.size == 0:
        return
    if st.temporal_buf is not None:
        # Substep pieces tile their flight's pulse in arrival time, so
        # per-piece boxes square per flight. Validation: temporal-intensity-profile
        _, a_vac, _, apb, bma, q = (a[sel] for a in cxr_rows)
        c2 = sum(xp.abs(c[sel]) ** 2 for c in coefs)
        mass = c2 * xp.pi * formation_mean_transmission(apb, bma, q) / a_vac * wm
        add_boxes(
            req.temporal,
            st.temporal_buf,
            st.temporal_tau[idx[sel]],
            HBARC_EV_ANG * a_vac,
            mass,
        )
    if polarized:
        _flight_stokes(st, idx, sel, coefs, cxr_rows, L_esc, recoil_phase, g_vec_d, wm, e_s, e_p)
    else:
        accumulate_flight_grouped(st, idx, sel, coefs, cxr_rows, L_esc, recoil_phase, g_vec_d, wm)
