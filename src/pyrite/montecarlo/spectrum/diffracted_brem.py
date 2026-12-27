"""Diffracted bremsstrahlung (DBR): forward incoherent brem Bragg-diffracted into ``n`` (#1166).

A crystal reflection ``g`` diffracts photons travelling along
``Q = k n + g`` into the detector direction ``n`` near the Bragg energy
``E_B = -hbar c g^2 / (2 n.g)`` (``n.g < 0``). Incoherent bremsstrahlung
emitted along ``Q_hat`` (forward, inside the brem cone when ``Q_hat`` is near
the beam) therefore reaches a Bragg-angle detector as a narrow line at
``E_B``. Native PXR/CBS scoring omits it, even without channeling.

**Laue geometry.** The photon mode of ``n`` is the time-reversed two-beam Laue
mode: it enters through the exit face with unit transmitted and zero
diffracted amplitude and obeys, along the inward depth ``u`` from the exit
face, ``dP/du = i N P`` with::

    N = [[k chi_0 / (2 n_s), a], [b, q + k^2 chi_0 / (2 Q_s)]],  q = -det / (2 Q_s),
    a b = k^4 |chi_g|^2 C_s^2 / (4 k n_s Q_s),  |b|^2 = k^4 |chi_g|^2 C_s^2 / (4 Q_s^2)

(``det = g^2 + 2 k n.g``, subscript ``s`` the inward face-normal component,
``C_s`` the polarization factor, ``Im chi_0 > 0`` absorbing). Its diffracted
field amplitude at depth ``u`` is
``D_s(u) = b [exp(i lambda_1 u) - exp(i lambda_2 u)] / (lambda_1 - lambda_2)``,
``lambda_1,2`` the eigenvalues of ``N``. An incoherent source radiates into a
mode in proportion to the squared mode amplitude, so a segment emitting the
unattenuated brem density ``j(Q_hat, E)`` [photons/eV/sr] at depth ``z``
contributes ``j(Q_hat, E) (1/2) sum_s |D_s(L - z, E)|^2`` per steradian of
``n`` (``|Q| = k`` to first order in ``chi``). ``Im chi_0`` carries the
absorption of both beams, ``Re chi_0`` the refraction shift and ``ab`` the
Pendelloesung depletion. Kinematically (``ab, chi_0 -> 0``)
``int dE |D|^2 = |b|^2 2 pi u hbar c Q_s / |n.g|``, linear in the remaining
depth.

For Bragg geometry the reciprocal mode instead satisfies T(0)=1 and
D(L)=0, with depth measured from the detector face (see _slab_modes).
Both geometries are scored from either face.

**Estimator.** The brem density per row is the track-length estimator of
:func:`~pyrite.montecarlo.spectrum.brem.mc_brem_spectrum` toward ``Q_hat`` at
``E_B``, without its escape factor (the mode carries it). Rows are
distributed uniformly over their depth range onto a depth grid; the line
shape is the depth-weighted ``|D|^2`` on a fine energy grid around ``E_B``,
then averaged onto the output bins or sampled at the nodes.

Assumptions: ``chi_g chi_-g`` replaced by ``|chi_g|^2`` (no anomalous,
Borrmann, absorption: negligible for thin crystals, conservative for thick
ones); two-beam Laue or Bragg geometry, both angles
above ``3 sqrt(|chi_0|)``; perfect single-slab crystal (no mosaic, no layer
stacks, laterally infinite); first-order two-beam equations with ``chi_g``,
``chi_0`` flat across the line; unpolarized brem; brem density and direction
frozen at ``E_B`` and ``Q_hat(E_B)`` across the line (it is eV wide); the
extinction dip of the forward brem toward ``n`` itself (at most
``j(n) int |D|^2``) is not subtracted from the continuum. Routes that score
lines through ``_cxr_for_segments`` alone -- the adaptive ``"cxr"`` stopping
measure, the energy-grid bandwidth and convergence probes and line roulette --
do not see the DBR line.

Validation: diffracted-bremsstrahlung
"""

from __future__ import annotations

from itertools import batched

import numpy as np

from ..._backend import BACKEND, _to_cpu, xp
from ..._gpu_phases import phase
from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from ._ordered_bincount import _host_bincount, _prepare_bins, _route, _sum_prepared_bins

#: Native two-beam slab model marker: DBR in the line spectra (#1166) and the
#: Kossel term of the characteristic spectrum (v2, #1176). Restricting the
#: mode solve to node interpolation support changes GEMV roundoff in v4 (#2092).
DIFFRACTED_BREM_MODEL = "two-beam-slab-dbr-kossel-v4"

_HBARC_EV_ANG = 1973.269804
_DEPTH_BINS = 64
_WIDTHS = 200.0
_MAX_NODES = 40000


def laue_mode_intensities(energy_eV, n_hat, g, s_hat, chi_g_abs, chi_0, depth_ang, cross=False):
    """Polarization-mean ``(|T_s(u, E)|^2, |D_s(u, E)|^2)`` of the two-beam Laue mode.

    With ``cross=True`` a third array ``X = (1/2) sum_s 2 C_s conj(T_s) D_s``
    (complex) is returned, with ``D_s`` for a real positive coupling ``b``; a
    coupling of phase ``e^{i phi}`` multiplies it by ``e^{i phi}`` (#1176).

    Both arrays are ``(n_depth, n_E)``. ``T`` is the transmitted amplitude
    (``P(0) = (1, 0)``), ``T(u) = exp(i lambda_2 u) [(lambda_2 - N_22)
    (exp(i x) - 1)/(lambda_1 - lambda_2) + exp(i x)]`` with
    ``x = (lambda_1 - lambda_2) u``; it reduces to ``exp(i k chi_0 u / 2 n_s)``
    for ``chi_g -> 0`` and obeys ``n_s |T|^2 + (Q_s/k) |D|^2 = n_s`` without
    absorption (#1176).

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """
    return _laue_modes(energy_eV, n_hat, g, s_hat, chi_g_abs, chi_0, depth_ang, cross=cross)


def _laue_modes(
    energy_eV,
    n_hat,
    g,
    s_hat,
    chi_g_abs,
    chi_0,
    depth_ang,
    *,
    cross=False,
    diffracted_only=False,
    support=None,
):
    E = np.atleast_1d(np.asarray(energy_eV, dtype=float))
    u = np.atleast_1d(np.asarray(depth_ang, dtype=float))
    terms = _laue_mode_terms(E, n_hat, g, s_hat, chi_g_abs, chi_0)
    if BACKEND.name == "cpu" and env_value("PYRITE_FERRITE_LAUE_MODES") == "1":
        native = load_native_cpu(force=True)
        kernel = getattr(native, "spectrum_host_laue_modes", None)
        if not callable(kernel):
            raise RuntimeError("PYRITE_FERRITE_LAUE_MODES=1 requires a wheel with Laue modes.")
        terms = tuple(terms)
        if u.ndim == 1 and all(term.shape == E.shape for pol in terms for term in pol):
            packed = np.stack([np.column_stack(pol) for pol in terms]).astype(
                np.complex128, copy=False
            )
            result = kernel(
                np.require(u, requirements=["C", "A"]), packed, not diffracted_only, cross
            )
            if result is not None:
                return result if cross else result[:2]
    return _numpy_laue_modes(E, u, terms, cross, diffracted_only, support)


def _laue_mode_terms(E, n_hat, g, s_hat, chi_g_abs, chi_0):
    n = np.asarray(n_hat, float)
    g = np.asarray(g, float)
    k = E / _HBARC_EV_ANG
    Q = k[:, None] * n[None, :] + g[None, :]
    Qs = Q @ s_hat
    ns = float(n @ s_hat)
    q = -(g @ g + 2.0 * k * (n @ g)) / (2.0 * Qs)
    kap0 = k * chi_0 / (2.0 * ns)
    kaph = k**2 * chi_0 / (2.0 * Qs)
    es = np.cross(n, g)
    if not np.any(es):
        es = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    es /= np.linalg.norm(es)
    Qhat = Q / np.linalg.norm(Q, axis=1)[:, None]
    for e in (es, np.cross(es, n)):
        C = np.linalg.norm(e[None, :] - Qhat * (Qhat @ e)[:, None], axis=1)
        b2 = k**4 * chi_g_abs**2 * C**2 / (4.0 * Qs**2)
        ab = k**4 * chi_g_abs**2 * C**2 / (4.0 * k * ns * Qs)
        half = 0.5 * (q + kaph - kap0)
        root = np.sqrt(half * half + ab + 0j)
        # The expression is symmetric in lambda_1 <-> lambda_2; Im(root) >= 0 keeps
        # exp(i (lambda_1 - lambda_2) u) bounded in thick absorbing crystals.
        root = np.where(root.imag < 0.0, -root, root)
        lam2 = 0.5 * (kap0 + q + kaph) - root
        split = 2.0 * root  # lambda_1 - lambda_2
        yield split, lam2, lam2 - q - kaph, np.sqrt(b2), C


def _node_support(window, grid):
    """Columns read by linear interpolation. Keep the full layout for GEMV roundoff."""
    if grid is None or not np.all(np.isfinite(grid)):
        return None
    nodes = grid[(grid >= window[0]) & (grid <= window[-1])]
    if 2 * nodes.size >= window.size:
        return None
    right = window.searchsorted(nodes)
    support = np.zeros(window.size, dtype=bool)
    support[right] = True
    support[np.maximum(right - 1, 0)] = True
    return support


def _mode_exp(func, argument, support):
    """Skip expensive complex exponentials outside the sampled node pairs."""
    if support is None:
        return func(argument)
    return func(argument, where=support, out=np.zeros_like(argument))


def _sampled_terms(terms, support):
    """Narrow only the depth expansion for DBR, keeping the original 1-D solves.

    Scatter back before the depth dot product to preserve its reduction order.
    Kossel also needs the transmitted amplitude, whose complex multiplication
    can round differently on a smaller array. Keep its full layout.
    """
    for polarization in terms:
        yield tuple(term[support] for term in polarization)


def _slab_modes(
    energy,
    n,
    g,
    s,
    chi,
    chi0,
    depth,
    thickness,
    *,
    cross=False,
    node_grid=None,
    diffracted_only=False,
):
    """Reciprocal fields at depths measured from the +s face [angstrom].

    Same two-wave N as Laue. Orient s toward the detector. For Qs < 0,
    propagate (1,0) back from the far face and normalize T(0)=1. Factor
    out exp(-i lambda_plus v) at distance v from that face to avoid growth.
    D(L)=0 and the zero-coupling field is the bare attenuated wave.
    With a node grid, only columns used by interpolation are meaningful.

    Validation: photon-bragg-reciprocity
    """
    E = np.atleast_1d(np.asarray(energy, float))
    u = np.atleast_1d(depth)
    if np.dot(n, s) < 0:
        s = -np.asarray(s)
        u = thickness - u
    qs = E / _HBARC_EV_ANG * np.dot(n, s) + np.dot(g, s)
    # Exclude grazing samples in the wings as well as at line centre.
    k = E / _HBARC_EV_ANG
    floor = 3 * np.sqrt(abs(chi0)) * np.linalg.norm(k[:, None] * np.asarray(n) + g, axis=1)
    forward = qs > floor
    back = qs < -floor
    support = _node_support(E, node_grid)
    if np.all(forward):
        return _laue_modes(
            E,
            n,
            g,
            s,
            chi,
            chi0,
            u,
            cross=cross,
            diffracted_only=diffracted_only,
            support=support,
        )
    T = np.zeros((u.size, E.size))
    D = np.zeros_like(T)
    X = np.zeros_like(T, dtype=complex) if cross else None
    result = (T, D, X) if X is not None else (T, D)
    grazing = ~(forward | back)
    if grazing.any():
        T[:, grazing] = np.exp(-k[grazing] * np.imag(chi0) * u[:, None] / np.dot(n, s))
    if forward.any():
        for dest, values in zip(
            result, _laue_modes(E[forward], n, g, s, chi, chi0, u, cross=cross), strict=True
        ):
            dest[:, forward] = values
    if not back.any():
        return result

    def ratio(distance, delta, active=None):
        return np.where(
            delta == 0,
            1j * distance,
            _mode_exp(np.expm1, 1j * delta * distance, active) / np.where(delta == 0, 1, delta),
        )

    v = (thickness - u)[:, None]
    active = None if support is None else support[back]
    terms = _laue_mode_terms(E[back], n, g, s, chi, chi0)
    if diffracted_only and active is not None:
        terms = _sampled_terms(terms, active)
        back = back & support
        active = None
    columns = slice(None) if back.all() else back
    for split, lower, mode, coupling, C in terms:
        # mode = lambda_minus - N22 = N11 - lambda_plus.
        r = ratio(v, split, active)
        scale = _mode_exp(np.exp, 1j * (lower + split) * u[:, None], active) / (
            1 - mode * ratio(thickness, split)
        )
        d = scale * coupling * r  # N21 is negative for the backward wave
        D[:, columns] += 0.5 * abs(d) ** 2
        if diffracted_only:
            continue
        t = scale * (1 - mode * r)
        T[:, columns] += 0.5 * abs(t) ** 2
        if X is not None:
            X[:, columns] += C * np.conj(t) * d
    return result


def _numpy_laue_modes(E, u, terms, cross, diffracted_only, support):
    T2 = np.zeros((u.size, E.size))
    D2 = np.zeros((u.size, E.size))
    X = np.zeros((u.size, E.size), dtype=complex) if cross else None
    columns = slice(None)
    if diffracted_only and support is not None:
        terms = _sampled_terms(terms, support)
        columns, support = support, None
    for split, lam2, mode, coupling, C in terms:
        x = split[None, :] * u[:, None]
        ratio = np.where(
            np.abs(x) > 1e-6,
            _mode_exp(np.expm1, 1j * x, support) / np.where(split == 0, 1.0, split)[None, :],
            1j * u[:, None] * (1.0 + 0.5j * x),
        )
        phase = _mode_exp(np.exp, 1j * lam2[None, :] * u[:, None], support)
        diffracted = coupling[None, :] * phase * ratio
        D2[:, columns] += 0.5 * np.abs(diffracted) ** 2
        if diffracted_only:
            continue
        transmitted = phase * (mode[None, :] * ratio + _mode_exp(np.exp, 1j * x, support))
        T2 += 0.5 * np.abs(transmitted) ** 2
        if X is not None:
            X += C[None, :] * np.conj(transmitted) * diffracted
    return (T2, D2, X) if X is not None else (T2, D2)


def laue_diffracted_intensity(energy_eV, n_hat, g, s_hat, chi_g_abs, chi_0, depth_ang):
    """Polarization-mean ``|D_s(u, E)|^2`` of the two-beam Laue mode, ``(n_depth, n_E)``.

    Validation: diffracted-bremsstrahlung
    """
    return _laue_modes(
        energy_eV, n_hat, g, s_hat, chi_g_abs, chi_0, depth_ang, diffracted_only=True
    )[1]


def _dbr_rows(segments, composition, Ne, E_cut_keV):
    """Depth intervals and source rows common to every reflection in a block.

    Validation: diffracted-bremsstrahlung
    """
    from .channeling_flux import flux_scaled_length
    from .cxr import _clip_segments_to_cutoff

    segments = _clip_segments_to_cutoff(segments, E_cut_keV, composition)
    rows = xp.flatnonzero(xp.asarray(segments["elec_id"]) < Ne)
    L = xp.asarray(segments["L_ang"], dtype=float)[rows]
    field = "E_repr_keV" if segments.get("E_repr_keV") is not None else "E_keV"
    T = xp.asarray(segments[field], dtype=float)[rows]
    v = xp.asarray(segments["v_hat"], dtype=float)[rows]
    z = xp.asarray(segments["r_mid"], dtype=float)[rows, 2]
    half = 0.5 * xp.abs(L * v[:, 2])
    path_cm = flux_scaled_length(segments, L, rows) * 1e-8
    return z - half, z + half, T, v, path_cm


def _segment_density(T, v, path_cm, energy_eV, direction, composition, *, model, tables, Ne):
    """Unattenuated brem density [photons/eV/sr/incident electron] per row.

    Evaluate toward ``direction`` at ``energy_eV``. Table coverage and fallback
    accounting still apply separately to each reflection.

    Validation: diffracted-bremsstrahlung
    """
    from ..transport import TRANSPORT_ELEMENTS
    from ._brem_single_energy import single_energy_evaluator
    from .brem import _brem_dsigma_dk, _evaluate_prepared_eedl
    from .brem_bremslib import stage_bremslib_elements
    from .brem_fallbacks import _prepare_mc_eedl_contexts
    from .cxr import _matvec3

    E = xp.asarray([float(energy_eV)])
    density = xp.zeros(int(T.size))
    staged, covers = {}, {}
    if model == "bremslib":
        staged, covers = stage_bremslib_elements(composition, tables, T, sparse=True)
    if staged:
        direction_device = xp.asarray(direction, dtype=float)
        # Keep the row-wise addition order independent of the GPU BLAS launch.
        cos_theta = v @ direction_device if xp is np else _matvec3(v, direction_device)
        evaluate = single_energy_evaluator(staged, T, cos_theta, E)
    contexts = _prepare_mc_eedl_contexts(
        composition, T, E, tables if staged else None, covers=covers
    )
    for element, n_i in composition:
        context = contexts.get(element)
        directional = None
        if element in staged:
            available, dsig = evaluate(staged[element])
            if covers[element]:
                density += n_i * 1e24 * path_cm * dsig[:, 0]
                continue
            directional = (available, dsig)
        if context is not None:
            dsig = _evaluate_prepared_eedl(context.prepared, context.state, E)
            if not context.all_available:
                fallback = _brem_dsigma_dk(TRANSPORT_ELEMENTS[element]["Z"], T, E)
                dsig = xp.where(context.state.available[:, None], dsig, fallback)
        else:
            dsig = _brem_dsigma_dk(TRANSPORT_ELEMENTS[element]["Z"], T, E)
        if directional is not None:
            dsig = xp.where(directional[0][:, None], directional[1], dsig)
        density += n_i * 1e24 * path_cm * dsig[:, 0]
    return density / (4.0 * np.pi) / Ne


def _depth_bin_plan(index, n_bins, n_columns):
    """Share one stable CUDA sort across shells when it fits the existing block."""
    # RTX 5080: for a single column the occupancy check and sort paid off at
    # 65,536 rows. Multiple shells reuse the sort even on small inputs.
    if BACKEND.name != "cuda" or (n_columns == 1 and index.size < 4 * 65536):
        return None
    from ..runner.electron_blocks import device_headroom_bytes

    # Four int64 contributions per row. Allow 256 extra bytes/row for sort
    # workspace and gathers (measured pool growth ~100 bytes/row).
    if (device_headroom_bytes() or 0) < 8 * index.nbytes:
        return None
    try:
        with phase("ordered_bincount.prepare"):
            if _route(xp, index, n_bins, None) == "device":
                return _prepare_bins(xp, index, n_bins)
    except Exception as error:
        if not BACKEND.is_oom_error(error):
            raise
    return None


def _depth_histogram(z0, z1, weight, thickness, bins):
    """Row weights spread uniformly over ``[z0, z1]`` onto ``bins`` equal depth bins.

    ``weight`` is ``(n_row,)`` or ``(n_row, m)``; the result is ``(bins,)`` or
    ``(bins, m)`` on the host. Ranges are clipped to the slab; a zero-width row
    deposits in the bin holding it (none at ``z = thickness``). The scatter runs
    in input order in ``O(n_row)``: a row's partial first and last bins
    are deposited directly and its full interior bins through a difference
    array. CUDA can sum in the same order on device. Small single-column,
    skewed and memory-constrained inputs retain the host reduction.

    Validation: diffracted-bremsstrahlung
    """
    thickness = float(thickness)
    edges = np.linspace(0.0, thickness, bins + 1)
    weight = xp.asarray(weight, dtype=float)
    columns = weight.reshape(weight.shape[0], int(np.prod(weight.shape[1:])))
    m = columns.shape[1]
    if not columns.size:
        return edges, np.zeros(bins if weight.ndim == 1 else (bins, m))
    dz = thickness / bins
    lo = xp.clip(xp.asarray(z0, dtype=float), 0.0, thickness)
    hi = xp.clip(xp.asarray(z1, dtype=float), 0.0, thickness)
    first = xp.minimum(xp.floor(lo / dz).astype(xp.int64), bins - 1)
    last = xp.minimum(xp.floor(hi / dz).astype(xp.int64), bins - 1)
    width = hi - lo
    point = width <= 0.0
    keep = ~point | (lo < thickness)  # a point exactly at the far face is dropped
    single = point | (first == last)
    # Per-row fractions of the weight: partial first bin, partial last bin,
    # and each full interior bin (zero unless the row spans three bins).
    inverse = xp.where(keep, 1.0, 0.0) / xp.where(single, 1.0, width)
    head = xp.where(single, 1.0, (first + 1) * dz - lo) * inverse
    tail = xp.where(single, 0.0, hi - last * dz) * inverse
    inner = xp.where(last - first > 1, dz * inverse, 0.0)
    # One bincount per column over (bins + 1) slots for each part; the
    # difference array's closing entry may land at slot ``bins``.
    index = xp.concatenate([first, last, first + 1 + (bins + 1), last + (bins + 1)])
    fraction = xp.stack([head, tail, inner, -inner])
    n_bins = 2 * (bins + 1)
    plan = _depth_bin_plan(index, n_bins, m)
    if plan is None:
        # All columns share the same in-range indices. Download them once,
        # even when a tight pool or a long bin precludes the device sort.
        index = _to_cpu(index)
    out = xp.empty((bins, m))
    for c in range(m):
        weights = (fraction * columns[:, c]).ravel()
        if plan is None:
            with phase("ordered_bincount.host_sum"):
                both = _host_bincount(xp, index, weights, n_bins)
        else:
            with phase("ordered_bincount.device_sum", kernel="pyrite_ordered_bincount"):
                both = _sum_prepared_bins(xp, weights, *plan)
        out[:, c] = both[:bins] + xp.cumsum(both[bins + 1 :])[:bins]
    out = _to_cpu(out)
    return edges, (out[:, 0] if weight.ndim == 1 else out)


def bragg_window(thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0, max_step=np.inf):
    """Fine energy nodes around the refraction-shifted Bragg energy of one reflection.

    The grid resolves ``2 pi / L`` in ``q`` (and ``max_step``) over ``+-200``
    kinematic widths plus 20 Pendelloesung widths, within +-1.5 keV and
    ``_MAX_NODES`` nodes.

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """
    centre, span, step = _bragg_window_parts(
        thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0, max_step
    )
    return centre + np.arange(-span, span + step, step)


def _bragg_window_parts(thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0, max_step=np.inf):
    """``(centre, span, step)`` of :func:`bragg_window` [eV]."""
    k = E_B / _HBARC_EV_ANG
    Qs = float((k * n_hat + g) @ s_hat)
    dE_dq = _HBARC_EV_ANG * Qs / abs(float(n_hat @ g))
    coupling = k**2 * chi_g_abs / np.sqrt(4.0 * k * abs(float(n_hat @ s_hat) * Qs))
    width_q = 2.0 * np.pi / thickness
    half_q = _WIDTHS * width_q + 20.0 * 2.0 * coupling
    span = min(half_q * abs(dE_dq), 1500.0)
    step = min(width_q / 4.0 * abs(dE_dq), 2.0 * span / 2000.0, max_step)
    step = max(step, 2.0 * span / _MAX_NODES)
    # Resonance q = Re(kappa_0 - kappa_h): the refraction shift of the line.
    shift = float(np.real(chi_0)) * (k / (2.0 * float(n_hat @ s_hat)) - k**2 / (2.0 * Qs)) * dE_dq
    return E_B + shift, span, step


def bragg_window_upper_eV(thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0):
    """Upper bound on the last :func:`bragg_window` node of one reflection [eV].

    ``centre + span + step`` at the default (largest) step: ``arange`` ends
    below ``span + step``, and a smaller ``max_step`` (Kossel) can only lower
    both the step and the endpoint. Rounded up by a relative ``1e-12`` so no
    floating-point endpoint exceeds it.

    Validation: line-grid-resonance-bandwidth
    """
    centre, span, step = _bragg_window_parts(thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0)
    upper = centre + span + step
    return upper + 1e-12 * abs(upper)


def _node_deposition_window(window, grid):
    """Keep both fine nodes bracketing the output endpoints for interpolation."""
    if grid.size == 0:
        return window[:0]
    lower, upper = np.min(grid), np.max(grid)
    if np.isnan(lower):
        return window
    if upper < window[0] or lower > window[-1]:
        return window[:0]
    lo = max(int(window.searchsorted(lower, side="left")) - 1, 0)
    hi = int(window.searchsorted(upper, side="right")) + 1
    return window[lo:hi]


def reflection_line(depth_weight, edges, energy_grid, n_hat, g, s_hat, E_B, chi_g_abs, chi_0):
    """``(E_fine, S)`` of one reflection: the depth-weighted DBR line [photons/eV/sr].

    ``depth_weight[k]`` is the brem density emitted in depth bin ``k``; the
    line ``S(E) = sum_k depth_weight_k |D(L - z_k, E)|^2`` is sampled on
    :func:`bragg_window`.

    Validation: diffracted-bremsstrahlung
    """
    return _reflection_line(depth_weight, edges, n_hat, g, s_hat, E_B, chi_g_abs, chi_0)


def _reflection_line(
    depth_weight, edges, n_hat, g, s_hat, E_B, chi_g_abs, chi_0, *, node_grid=None
):
    thickness = float(edges[-1])
    u = thickness - 0.5 * (edges[:-1] + edges[1:])
    E = bragg_window(thickness, n_hat, g, s_hat, E_B, chi_g_abs, chi_0)
    if node_grid is not None:
        E = _node_deposition_window(E, node_grid)
    if E.size == 0:
        return E, np.empty(0)
    _, diffracted = _slab_modes(
        E,
        n_hat,
        g,
        s_hat,
        chi_g_abs,
        chi_0,
        u,
        thickness,
        node_grid=node_grid,
        diffracted_only=True,
    )
    S = depth_weight @ diffracted
    return E, S


def deposit(E_fine, S, grid, quadrature):
    """Bin-mean average (band-conserving) or node samples of ``S`` on ``grid``.

    Validation: diffracted-bremsstrahlung
    """
    grid = np.asarray(grid, dtype=float)
    if quadrature != "bin-mean":
        return np.interp(grid, E_fine, S, left=0.0, right=0.0)
    edges = np.concatenate(
        ([grid[0] - 0.5 * (grid[1] - grid[0])], 0.5 * (grid[1:] + grid[:-1]),
         [grid[-1] + 0.5 * (grid[-1] - grid[-2])])
    )  # fmt: skip
    cumulative = np.concatenate(([0.0], np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(E_fine))))
    at = np.interp(edges, E_fine, cumulative)
    return np.diff(at) / np.diff(edges)


def bragg_reflections(case, n_hat, energy_grid, margin_eV=1500.0, detail=False):
    """``[(g_sample, |chi_g|, chi_0), ...]`` of ``case`` with a Laue Bragg line in the grid.

    ``detail=True`` appends ``(hkl, chi_mode)`` to each entry: ``chi_mode =
    conj(chi(-hkl))`` is the complex coupling of the time-reversed mode (the
    incoming wave along ``-n`` diffracts with ``-g``; ``e^{-i omega t}``
    fields), of modulus ``|chi_g|``.

    A reflection qualifies when ``n.g < 0`` puts ``E_B`` within ``margin_eV``
    of the grid and both ``|n.s|`` and ``|Q_hat.s|`` exceed ``3 sqrt(|chi_0|)``
    (outside total external reflection). ``chi_0`` is returned with
    ``Im > 0`` absorbing.

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """
    from ...materials.crystal import (
        CRYSTALS,
        _orientation_R,
        chi_0,
        emission_coupling_tables,
        reciprocal_g_vector,
    )

    lattice = CRYSTALS[case["crystal"]]["lattice"]
    rotation = _orientation_R(
        lattice,
        case.get("beam_uvw"),
        case.get("azimuth_rad", 0.0),
        case.get("recip_miscut_rad"),
        surface_hkl=case.get("surface_hkl"),
    )
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    n = np.asarray(n_hat, dtype=float)
    n = n / np.linalg.norm(n)
    s_hat = np.array([0.0, 0.0, 1.0])
    grid = np.asarray(energy_grid, dtype=float)
    out = []
    for hkl in (tuple(int(v) for v in h) for h in case["hkl_list"]):
        g = rotation @ np.asarray(reciprocal_g_vector(hkl, lattice)[0], dtype=float)
        if n @ g >= 0.0:
            continue
        E_B = -_HBARC_EV_ANG * float(g @ g) / (2.0 * float(n @ g))
        if not grid[0] - margin_eV <= E_B <= grid[-1] + margin_eV:
            continue
        Q = E_B / _HBARC_EV_ANG * n + g
        c0 = complex(chi_0(case["crystal"], E_B))
        floor = 3.0 * np.sqrt(abs(c0))
        if abs(n @ s_hat) <= floor or abs(Q @ s_hat) <= floor * np.linalg.norm(Q):
            continue
        cr, ci, _, _ = emission_coupling_tables(
            case["crystal"], [hkl], np.array([E_B]), case.get("B_ang2", 0.0), use_henke=True
        )
        chi_mode = complex(float(np.ravel(cr)[0]), float(np.ravel(ci)[0]))
        entry = (g, abs(chi_mode), complex(c0.real, abs(c0.imag)))
        out.append((*entry, (hkl, chi_mode)) if detail else entry)
    return out


def _bragg_energy(g, n):
    return -_HBARC_EV_ANG * float(g @ g) / (2.0 * float(n @ g))


def _reflection_batch_size(rows):
    """Share a depth scatter across at most eight float64 density columns."""
    if BACKEND.name == "cuda":
        from ..runner.electron_blocks import device_headroom_bytes

        # Allow the columns up to 1/8 of device headroom. One needs no stack.
        return min(8, max(1, (device_headroom_bytes() or 0) // (64 * max(1, rows))))
    return 8


def dbr_depth_weights(
    segments, reflections, n_hat, composition, thickness_ang, *, model, tables, Ne, E_cut_keV
):  # fmt: skip
    """Per-reflection DBR source depth weights, ``[(bins,), ...]`` on the host.

    Each is the unattenuated brem density toward the reflection's ``Q_hat`` at
    its Bragg energy [photons/eV/sr/electron], binned in depth. Linear in the
    segments, so whole-electron blocks add.

    Validation: diffracted-bremsstrahlung
    """
    if not reflections:
        return []
    n = np.asarray(n_hat, dtype=float)
    n = n / np.linalg.norm(n)
    z0, z1, T, v, path_cm = _dbr_rows(segments, composition, Ne, E_cut_keV)

    def density(g):
        E_B = _bragg_energy(g, n)
        direction = E_B / _HBARC_EV_ANG * n + g
        direction /= np.linalg.norm(direction)
        return _segment_density(
            T, v, path_cm, E_B, direction, composition, model=model, tables=tables, Ne=Ne
        )

    out = []
    for batch in batched(reflections, _reflection_batch_size(T.size), strict=False):
        if len(batch) == 1:
            columns = density(batch[0][0])[:, None]
        else:
            columns = xp.empty((T.size, len(batch)), dtype=float)
            for i, (g, _, _) in enumerate(batch):
                columns[:, i] = density(g)
        hist = _depth_histogram(z0, z1, columns, thickness_ang, _DEPTH_BINS)[1]
        out.extend(hist.T.copy())
        del columns
    return out


def dbr_from_depth_weights(
    weights, energy_grid, reflections, n_hat, thickness_ang, *,
    quadrature="node", s_hat=(0.0, 0.0, 1.0),
):  # fmt: skip
    """DBR density on ``energy_grid`` from :func:`dbr_depth_weights` output.

    Validation: diffracted-bremsstrahlung
    """
    grid = np.asarray(energy_grid, dtype=float)
    out = np.zeros(grid.size)
    n = np.asarray(n_hat, dtype=float)
    n = n / np.linalg.norm(n)
    s = np.asarray(s_hat, dtype=float)
    edges = np.linspace(0.0, float(thickness_ang), _DEPTH_BINS + 1)
    for (g, chi_g_abs, chi_0), weight in zip(reflections, weights, strict=True):
        if not np.any(weight > 0.0):
            continue
        E_B = _bragg_energy(g, n)
        E, S = _reflection_line(
            weight, edges, n, g, s, E_B, chi_g_abs, chi_0,
            node_grid=grid if quadrature != "bin-mean" else None,
        )  # fmt: skip
        if E.size:
            out += deposit(E, S, grid, quadrature)
    return out


def diffracted_brem_spectrum(
    segments, energy_grid, reflections, n_hat, composition, thickness_ang, *,
    model, tables, Ne, E_cut_keV, quadrature="node", s_hat=(0.0, 0.0, 1.0),
):  # fmt: skip
    """DBR density on ``energy_grid`` toward ``n_hat`` [photons/eV/sr/incident electron].

    ``reflections`` is ``[(g_sample, chi_g_abs, chi_0), ...]`` with ``chi_0``
    in the absorbing ``Im > 0`` convention, each evaluated at its Bragg energy
    (see :func:`bragg_reflections`).

    Validation: diffracted-bremsstrahlung
    """
    weights = dbr_depth_weights(
        segments, reflections, n_hat, composition, thickness_ang,
        model=model, tables=tables, Ne=Ne, E_cut_keV=E_cut_keV,
    )  # fmt: skip
    return dbr_from_depth_weights(
        weights, energy_grid, reflections, n_hat, thickness_ang, quadrature=quadrature, s_hat=s_hat
    )


def integrated_dbr_yield(perfect_yield, slab, depth_weights, *, tilt=None, nodes=8, resolution=1):
    """Rocking-integrated symmetric Bragg sigma DBR in the input yield units.

    Takagi–Taupin (arXiv:0802.3722, Eq. 1) for flat angular density.
    Use unattenuated emission masses from the detector face in equal bins.
    Zero differential tilt [rad] preserves the perfect yield.

    Validation: dtr-dbr-extinction-relief
    """
    from .extinction import integrated_gain

    if depth_weights is None:
        raise ValueError("DBR requires depth weights")
    return perfect_yield * integrated_gain(
        slab, tilt, depth_weights=depth_weights, nodes=nodes, resolution=resolution
    )
