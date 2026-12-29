"""Fused NumPy-backend BremsLib continuum reduction without ``(rows, NE)`` temporaries.

The portable CPU path evaluates the direction-resolved BremsLib cells as about
ten dense ``(chunk, NE)`` NumPy passes per element (``_along_reduced_energy``
twice, the ``ln T`` blend, the physical mask, the Ter--Mikaelian factor, the
per-layer optical depths and :func:`.segment_escape.mean_transmission`) and
contracts them with a BLAS product. Those passes stream far beyond the
last-level cache and stall on DRAM (#1425). This module is the float64 CPU twin
of the CUDA reducer in :mod:`.brem_jit_kernel`
(``_bremslib_or_fallback_weighted_scalar``, ``_transmission_scalar``) for the
covered case: every composition element has a BremsLib table covering every
row energy, so no EEDL/Bethe--Heitler fallback is reached. All elements are
scored in one pass, so each ``(row, photon)`` transmission is evaluated once.

Per-cell arithmetic follows the portable expressions: the ``k/T`` interpolation
with the held top node, the ``ln T`` blend, the physical
mask ``0 < k <= T``, the cm² scaling ``4 pi * (scaled * 1e-27 * Z * Z / k)``,
the optional Ter--Mikaelian ``(k / hypot(k, gamma Ep))**2``, the layer depths
summed in layer order, and the segment-mean transmission with its
``d <= 1e-4`` series. The row cutoff and dielectric scale are staged once.
Ordered bands walk their node brackets. On wide ordered spectrum grids,
threads own disjoint photon tiles and update runs that share an interpolation
bracket. LLVM can vectorize those independent bins with strict FP64 arithmetic.
Each output retains a fixed accumulation order:

* spectrum: each photon bin sums its rows sequentially in row order (the
  elements of one row in composition order), so the result does not depend on
  the thread count, on row chunking, or on photon blocking;
* per-row band integrals: each row sums its photon bins sequentially in grid
  order, per element, and adds the elements in composition order, so a row's
  value does not depend on its neighbours (#1253).

Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression
"""

from functools import partial as bind

import numpy as np
from numba import njit, prange

from ..._backend import REAL, xp
from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from .._host_limits import THREAD_LIMIT
from . import _fast_scoring

#: Scalar spectrum path: keep the row node values cache-resident.
_ROW_TILE = 256
#: Contiguous bins owned by one parallel spectrum task.
_PHOTON_TILE = 64
#: Rows staged per block; bounds the O(rows * elements * 36) node state.
FUSED_ROW_BLOCK = 1 << 16

_MB_CM2 = 1.0e-27
_ELECTRON_REST_EV = 510998.95
_FOUR_PI = 4.0 * np.pi


@njit(cache=True, inline="always")
def _lower_node(reduced, nominal):  # pragma: no cover - numba
    """``searchsorted(nominal[1:-1], reduced, side="right")`` by bisection."""
    lo = 0
    hi = nominal.shape[0] - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if nominal[mid + 1] <= reduced:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, inline="always")
def _scaled_along(reduced, lower, top, values, el, r, nominal):  # pragma: no cover - numba
    """``_along_reduced_energy`` for one element row at one ``k/T`` node bracket."""
    x0 = nominal[lower]
    x1 = top if lower == nominal.shape[0] - 2 else nominal[lower + 1]
    fraction = (reduced - x0) / (x1 - x0)
    if fraction < 0.0:
        fraction = 0.0
    elif fraction > 1.0:
        fraction = 1.0
    v0 = values[el, r, lower]
    return v0 + fraction * (values[el, r, lower + 1] - v0)


@njit(cache=True, inline="always", error_model="numpy")
def _cell_cross_section(scaled, z, k):  # pragma: no cover - numba
    return _FOUR_PI * (scaled * _MB_CM2 * z * z / max(k, 1.0e-30))


@njit(cache=True, inline="always")
def _suppression(k, scale, plasma_eV):  # pragma: no cover - numba
    if plasma_eV > 0.0:
        ratio = k / np.hypot(k, scale)
        return ratio * ratio
    return 1.0


@njit(cache=True, inline="always")
def _cross_section(el, r, k, reduced, rows, table, lower):  # pragma: no cover - numba
    """Portable ``4 pi d2sigma/(dk dOmega)`` [cm²/eV/sr] of element ``el``, row ``r``.

    Both incident-energy rows share the ``k/T`` node bracket; only the held
    top node differs between them.

    Validation: bremslib-angular-model
    """
    _, fraction, top_lo, top_hi, lower_values, upper_values, _, _, _ = rows
    nominal, Z, _ = table
    grid = nominal[el]
    lo = _scaled_along(reduced, lower, top_lo[el, r], lower_values, el, r, grid)
    hi = _scaled_along(reduced, lower, top_hi[el, r], upper_values, el, r, grid)
    scaled = lo + fraction[el, r] * (hi - lo)
    return _cell_cross_section(scaled, Z[el], k)


@njit(cache=True, inline="always")
def _transmission(r, e, rows, layer_mu):  # pragma: no cover - numba
    """:func:`.segment_escape.mean_transmission` of row ``r`` at bin ``e``.

    Validation: segment-escape-average
    """
    start = rows[6]
    end = rows[7]
    tau0 = start[r, 0] * layer_mu[0, e]
    tau1 = end[r, 0] * layer_mu[0, e]
    for layer in range(1, layer_mu.shape[0]):
        tau0 = tau0 + start[r, layer] * layer_mu[layer, e]
        tau1 = tau1 + end[r, layer] * layer_mu[layer, e]
    lo_tau = min(tau0, tau1)
    d = abs(tau1 - tau0)
    if d > 1.0e-4:
        ratio = -np.expm1(-d) / d
    else:
        ratio = 1.0 - 0.5 * d + d * d / 6.0
    return np.exp(-lo_tau) * ratio


@njit(cache=True, inline="always")
def _reduced(r, k, rows):  # pragma: no cover - numba
    """``k/T`` of row ``r``, or ``-1`` outside the physical ``0 < k <= T``."""
    cutoff = rows[0][r]
    if 0.0 < k <= cutoff:
        return k / cutoff
    return -1.0


@njit(parallel=True, cache=True)
def _spectrum_tile(rows, weight, first, stop, E_grid, layer_mu, table, out):  # pragma: no cover
    n_el = weight.shape[0]
    scale_eV = rows[8]
    nominal, _, plasma_eV = table
    for e in prange(E_grid.shape[0]):
        k = E_grid[e]
        acc = out[e]
        for r in range(first, stop):
            reduced = _reduced(r, k, rows)
            if reduced < 0.0:
                continue
            transmission = _transmission(r, e, rows, layer_mu)
            suppression = _suppression(k, scale_eV[r], plasma_eV)
            for el in range(n_el):
                lower = _lower_node(reduced, nominal[el])
                dsig = _cross_section(el, r, k, reduced, rows, table, lower)
                acc += weight[el, r] * ((dsig * suppression) * transmission)
        out[e] = acc


@njit(parallel=True, cache=True)
def _band_rows(
    rows, weight, band_q, E_grid, layer_mu, table, out, ordered, first
):  # pragma: no cover
    n_el = weight.shape[0]
    scale_eV = rows[8]
    nominal, _, plasma_eV = table
    for r in prange(weight.shape[1]):
        acc = np.zeros(n_el)
        hints = np.zeros(n_el, dtype=np.int64)
        stop = np.searchsorted(E_grid, rows[0][r], side="right") if ordered else E_grid.size
        for e in range(first, stop):
            k = E_grid[e]
            reduced = _reduced(r, k, rows)
            if reduced < 0.0:
                continue
            transmission = _transmission(r, e, rows, layer_mu)
            suppression = _suppression(k, scale_eV[r], plasma_eV)
            for el in range(n_el):
                grid = nominal[el]
                if ordered:
                    lower = hints[el]
                    while lower < grid.size - 2 and grid[lower + 1] <= reduced:
                        lower += 1
                    hints[el] = lower
                else:
                    lower = _lower_node(reduced, grid)
                dsig = _cross_section(el, r, k, reduced, rows, table, lower)
                acc[el] += (dsig * suppression) * transmission * band_q[e]
        total = out[r]
        for el in range(n_el):
            total += weight[el, r] * acc[el]
        out[r] = total


@njit(cache=True, inline="always", error_model="numpy")
def _run_end(E, first, stop, cutoff, node):  # pragma: no cover - numba
    """First photon whose divided reduced energy reaches the next node."""
    while first < stop:
        mid = (first + stop) // 2
        if E[mid] / cutoff < node:
            first = mid + 1
        else:
            stop = mid
    return first


@njit(cache=True, error_model="numpy")
def _add_photon_run(E, cutoff, transmission, suppression, params, weight, out):  # pragma: no cover
    """Update independent bins of one row and element in strict FP64."""
    x0, width_lo, width_hi, lo, lo_delta, hi, hi_delta, blend, z = params
    # The slice gives LLVM a zero-based loop with contiguous loads and stores.
    for e in range(E.size):
        k = E[e]
        dx = k / cutoff - x0
        fa = min(1.0, max(0.0, dx / width_lo))
        fb = min(1.0, max(0.0, dx / width_hi))
        a = lo + fa * lo_delta
        b = hi + fb * hi_delta
        scaled = a + blend * (b - a)
        dsig = _cell_cross_section(scaled, z, k)
        out[e] += weight * ((dsig * suppression[e]) * transmission[e])


@njit(parallel=True, cache=True, error_model="numpy")
def _spectrum_photon_tiles(rows, weight, E, layer_mu, table, positive, out):  # pragma: no cover
    cutoffs, blend, top_lo, top_hi, lower, upper, _, _, scale_eV = rows
    nominal, Z, plasma_eV = table
    n_tiles = (E.size - positive + _PHOTON_TILE - 1) // _PHOTON_TILE
    for tile in prange(n_tiles):
        first = positive + tile * _PHOTON_TILE
        stop = min(first + _PHOTON_TILE, E.size)
        photons = E[first:stop]
        partial = out[first:stop]
        transmission = np.empty(_PHOTON_TILE)
        suppression = np.empty(_PHOTON_TILE)
        for r in range(cutoffs.size):
            cutoff = cutoffs[r]
            if photons[0] > cutoff:
                continue
            end = photons.size
            if photons[-1] > cutoff:
                end = np.searchsorted(photons, cutoff, side="right")
            for e in range(end):
                transmission[e] = _transmission(r, first + e, rows, layer_mu)
                suppression[e] = _suppression(photons[e], scale_eV[r], plasma_eV)
            for el in range(weight.shape[0]):
                grid = nominal[el]
                start = 0
                bracket = _lower_node(photons[0] / cutoff, grid)
                while start < end:
                    if bracket == grid.size - 2:
                        next_e = end
                        x_lo = top_lo[el, r]
                        x_hi = top_hi[el, r]
                    else:
                        x_lo = x_hi = grid[bracket + 1]
                        next_e = _run_end(photons, start + 1, end, cutoff, x_lo)
                    x0 = grid[bracket]
                    lo = lower[el, r, bracket]
                    hi = upper[el, r, bracket]
                    params = (
                        x0,
                        x_lo - x0,
                        x_hi - x0,
                        lo,
                        lower[el, r, bracket + 1] - lo,
                        hi,
                        upper[el, r, bracket + 1] - hi,
                        blend[el, r],
                        Z[el],
                    )
                    run = slice(start, next_e)
                    _add_photon_run(
                        photons[run], cutoff, transmission[run], suppression[run],
                        params, weight[el, r], partial[run],
                    )  # fmt: skip
                    start = next_e
                    if start < end:
                        bracket = _lower_node(photons[start] / cutoff, grid)


def _f64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _staged_rows(staged_tables, T_keV, cos_theta, path_start, path_end, n_layers, plasma_eV):
    from .brem_bremslib import bremslib_segment_state

    states = [bremslib_segment_state(staged, T_keV, cos_theta) for staged in staged_tables]
    T_eV = _f64(T_keV) * 1e3
    return (
        np.maximum(T_eV, 1e-30),
        _f64([state.energy_fraction for state in states]),
        _f64(
            [s.top_reduced_energy[x.lower_row] for s, x in zip(staged_tables, states, strict=True)]
        ),
        _f64(
            [
                s.top_reduced_energy[x.lower_row + 1]
                for s, x in zip(staged_tables, states, strict=True)
            ]
        ),
        _f64([state.lower_values for state in states]),
        _f64([state.upper_values for state in states]),
        _f64(np.reshape(path_start, (-1, n_layers))),
        _f64(np.reshape(path_end, (-1, n_layers))),
        (1.0 + T_eV / _ELECTRON_REST_EV) * plasma_eV,
    )


def _native_accumulator():
    native = load_native_cpu(force=env_value("PYRITE_FERRITE_BREM") == "1")
    if native is None:
        return None
    accumulate_native = getattr(native, "brem_accumulate", None)
    if not callable(accumulate_native):
        raise RuntimeError(
            "PYRITE_FERRITE_BREM=1 requires a pyrite-ferrite wheel with BremsLib kernels."
        )
    # Omit the keyword by default to keep compatibility with older wheels.
    threads = env_value("PYRITE_FERRITE_BREM_THREADS")
    scoped = THREAD_LIMIT.get()
    if scoped is not None:
        threads = str(min(int(threads), scoped)) if threads else str(scoped)
    return bind(accumulate_native, threads=int(threads)) if threads else accumulate_native


def _band_window(q, first):
    """Trim zero-weight edges, retaining interpolation nodes and interior zeros."""
    stop = q.size
    if first >= stop or (q[first] != 0.0 and q[-1] != 0.0):
        return first, stop
    if not np.isfinite(q).all():
        return first, stop
    active = np.flatnonzero(q[first:])
    if not active.size:
        return first, first
    return first + int(active[0]), first + int(active[-1]) + 1


def _photon_span(E, q):
    """Ordered CPU loops can skip nonpositive energies and zero-weight edges."""
    ordered = bool(np.all(E[1:] >= E[:-1]))
    if not ordered:
        return False, 0, E.size
    first = int(np.searchsorted(E, 0.0, side="right"))
    if q is None:
        return True, first, E.size
    return True, *_band_window(q, first)


def _accumulate_spectrum(rows, weight, energy, mu, table, ordered, positive, out):
    """Select a CPU spectrum reduction after native and band dispatch."""
    if ordered and energy.size - positive >= 2 * _PHOTON_TILE:
        if positive == 0 and _fast_scoring.enabled("continuum"):
            from ._brem_cpu_fast import try_spectrum

            if try_spectrum(rows, weight, energy, mu, table, out):
                return
        _spectrum_photon_tiles(rows, weight, energy, mu, table, positive, out)
        return
    for tile in range(0, weight.shape[1], _ROW_TILE):
        stop = min(tile + _ROW_TILE, weight.shape[1])
        _spectrum_tile(rows, weight, tile, stop, energy, mu, table, out)


def accumulate_bremslib_fused(
    staged_tables,
    row_weights,
    T_keV,
    cos_theta,
    path_start,
    path_end,
    layer_mu,
    E_grid,
    out,
    *,
    plasma_eV=0.0,
    band_weights=None,
):
    """Add covered BremsLib continuum cells into ``out``.

    ``staged_tables`` and ``row_weights`` hold one staged table and one
    ``(rows,)`` weight ``n * 1e24 * path_cm`` per composition element, in
    composition order. ``path_start``/``path_end`` are the ``(rows, K)``
    escape paths in angstrom and ``layer_mu`` the ``(K, NE)`` attenuation in
    1/angstrom. Without ``band_weights`` the call adds
    ``sum_el row_weight_el @ cells_el`` into the ``(NE,)`` spectrum ``out``;
    with ``(NE,)`` ``band_weights`` it adds each row's
    ``sum_el row_weight_el * sum_E q_E cell_el,E`` into the ``(rows,)`` ``out``.
    Cells are the portable ``4 pi d2sigma/(dk dOmega) * <exp(-tau)>`` in cm²
    per eV per sr. Every row must lie inside every table (the caller checks
    coverage). NumPy float64 arrays only.

    Validation: bremslib-angular-model
    """
    n_rows = int(T_keV.shape[0])
    E = _f64(E_grid)
    if n_rows == 0 or E.size == 0 or not staged_tables:
        return
    mu = _f64(np.reshape(layer_mu, (-1, E.size)))
    table = (
        _f64([staged.nominal_reduced_energy for staged in staged_tables]),
        _f64([staged.table.atomic_number for staged in staged_tables]),
        float(plasma_eV),
    )
    q = None if band_weights is None else _f64(band_weights)
    accumulate_native = _native_accumulator()
    ordered, positive, last = _photon_span(E, q if accumulate_native is None else None)
    if q is not None and positive == last and accumulate_native is None:
        return
    for first in range(0, n_rows, FUSED_ROW_BLOCK):
        block = slice(first, min(first + FUSED_ROW_BLOCK, n_rows))
        rows = _staged_rows(
            staged_tables, T_keV[block], cos_theta[block], path_start[block], path_end[block],
            mu.shape[0], plasma_eV,
        )  # fmt: skip
        weight = _f64([w[block] for w in row_weights])
        if accumulate_native is not None:
            selected = out if q is None else out[block]
            partial = _f64(selected)
            accumulate_native(rows, weight, E, mu, table, partial, q)
            if partial is not selected:
                selected[:] = partial
            continue
        if q is not None:
            partial = _f64(out[block])
            # Keep original indices into the weights and attenuation. Only
            # the search axis needs an upper bound.
            _band_rows(rows, weight, q, E[:last], mu, table, partial, ordered, positive)
            out[block] = partial
            continue
        _accumulate_spectrum(rows, weight, E, mu, table, ordered, positive, out)


def score_covered_bremslib(
    comp, seg_E, *, enabled, model, isotropic_shares, staged, covers, rows, photons, out
):
    """Score a covered float64 CPU BremsLib call fused; return the rows left.

    ``mc_brem_spectrum`` hands over its row state: ``rows`` is
    ``(seg_L, cos_theta, path_start, path_end)``, ``photons`` is
    ``(mu_by_layer, E_grid, plasma_eV)`` and ``out`` is
    ``(spectrum, band_weights, row_band)``. When the fused reducer applies --
    ``enabled``, the BremsLib model on the float64 NumPy backend, no
    lattice-coherent shares, and a staged table covering every row for every
    composition element -- it accumulates every row into ``out`` and returns
    ``0``; otherwise it does nothing and returns ``seg_E.size``, the rows the
    portable chunked path must score. Unsupported cases are never an error.

    Validation: bremslib-angular-model
    """
    applies = (
        enabled
        and model == "bremslib"
        and not isotropic_shares
        and getattr(xp, "__name__", "") == "numpy"
        and np.dtype(REAL) == np.dtype(np.float64)
        and len(staged) == len(comp)
        and all(covers.get(element, False) for element, _ in comp)
    )
    if not applies:
        return int(seg_E.size)
    seg_L, cos_theta, path_start, path_end = rows
    layer_mu, E_grid, plasma_eV = photons
    spectrum, band_weights, row_band = out
    path_cm = seg_L * 1e-8
    accumulate_bremslib_fused(
        [staged[element] for element, _ in comp],
        [n_i * 1e24 * path_cm for _, n_i in comp],
        seg_E,
        cos_theta,
        path_start,
        path_end,
        layer_mu,
        E_grid,
        spectrum if band_weights is None else row_band,
        plasma_eV=plasma_eV,
        band_weights=band_weights,
    )
    return 0
