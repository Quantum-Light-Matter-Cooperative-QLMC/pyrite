"""CuPy JIT (CUDA/ROCm) per-primary band scoring, without segment × photon matrices.

Cell physics and per-row photon quadrature use FP32; original-ID primary
accumulation uses FP64, in row order on ROCm (reruns replay bitwise) and by
atomics on CUDA (:func:`grouping_route`, #1621). Reduction order differs
from the portable FP32 GEMV.
Memory is linear in escaped rows plus staged EEDL panels and layer paths.
"""

from collections import OrderedDict
from functools import cache
from types import FunctionType

import cupy as xp
import numpy as np

from .._cupy_jit import jit
from ._brem_band_batch import DEFAULT_BAND_ROWS
from ._brem_primary_bands import _record_band_tile
from .brem_jit_kernel import (
    F32_1E3,
    F32_MC2_EV,
    F32_ONE,
    F32_ZERO,
    U32_LAST_INNER_NODE,
    U32_ONE,
    U32_RATIO_COUNT,
    U32_TWO,
    U32_ZERO,
    _bremslib_scaled_scalar,
    _eedl_or_bh_weighted_scalar,
    _transmission_scalar,
)

ROW_ACCUMULATION_DTYPE = np.float32
_ACCUM_REAL = np.float64
# Exact absorption rejection (#1589): cells whose FP32 transmission is exactly
# zero skip the cross section. Bitwise equal to evaluating them while the cross
# section is finite (0 * inf would be NaN); ``True`` restores full evaluation
# for A/B measurements and regression tests.
_EVALUATE_ABSORBED = False
_UNIT_TRANSMISSION = False
_SORTED_NODES = False


_SHARED_BRACKET = False
_WARP_TAIL = False
_ALL_BANDS = False
_WARP_SIZE = np.uint32(32)
_WARP_MASK = np.uint32(0xFFFFFFFF)
_LAST_STRIDE = U32_ZERO
# #1888 B14 revisit: exact 256-bucket bracket lookup on the packed source
# route. Trial only (default off); ``_interval_lut`` declines grids where a
# bucket holds more than one interior knot.
INTERVAL_LUT = False
_INTERVAL_LUT = False
# Trial: admit the shared-bracket and narrow-CTA source route on HIP, keeping
# the barrier reduction (no warp shuffles).
HIP_SOURCE = False
# #2054 B13 trial: also use the 32-lane shuffle tail on HIP (needs wave32).
HIP_WARP_TAIL = False
_LUT_BUCKETS = 256
_F32_LUT_SCALE = np.float32(_LUT_BUCKETS)
_U32_LUT_LAST = np.uint32(_LUT_BUCKETS - 1)


def _scaled_pair_body(
    reduced,
    lower_top,
    upper_top,
    line_id,
    lower_values,
    upper_values,
    nominal_ratio,
    incident_mix,
    interval_lut,
):
    """Blend incident rows with one exact bracket and shared ordinary fraction.

    Both rows use the same nominal knots. Only their last upper edges differ;
    keep those two tip fractions and the original interpolation order.
    Validation: bremslib-angular-model
    """
    if _INTERVAL_LUT:
        # Same comparison as the search; each bucket holds <= 1 interior knot.
        bucket = np.uint32(reduced * _F32_LUT_SCALE)
        if bucket > _U32_LUT_LAST:
            bucket = _U32_LUT_LAST
        lower = np.uint32(interval_lut[bucket])
        if lower < U32_LAST_INNER_NODE and reduced >= nominal_ratio[lower + U32_ONE]:
            lower += U32_ONE
    else:
        lower = U32_ZERO
        last = U32_LAST_INNER_NODE
        while lower < last:
            middle = (lower + last) // U32_TWO
            if reduced >= nominal_ratio[middle + U32_ONE]:
                lower = middle + U32_ONE
            else:
                last = middle
    lower_reduced_energy = nominal_ratio[lower]
    upper_reduced_energy = nominal_ratio[lower + U32_ONE]
    if lower == U32_LAST_INNER_NODE:
        upper_reduced_energy = lower_top
    fraction = (reduced - lower_reduced_energy) / (upper_reduced_energy - lower_reduced_energy)
    if fraction < F32_ZERO:
        fraction = F32_ZERO
    elif fraction > F32_ONE:
        fraction = F32_ONE
    offset = line_id * U32_RATIO_COUNT + lower
    a = lower_values[offset] + fraction * (lower_values[offset + U32_ONE] - lower_values[offset])
    if lower == U32_LAST_INNER_NODE:
        fraction = (reduced - lower_reduced_energy) / (upper_top - lower_reduced_energy)
        if fraction < F32_ZERO:
            fraction = F32_ZERO
        elif fraction > F32_ONE:
            fraction = F32_ONE
    b = upper_values[offset] + fraction * (upper_values[offset + U32_ONE] - upper_values[offset])
    return a + incident_mix * (b - a)


@cache
def _scaled_pair(interval_lut=False):
    """Device pair interpolator with or without the exact bucket lookup."""
    body = FunctionType(
        _scaled_pair_body.__code__,
        dict(_scaled_pair_body.__globals__, _INTERVAL_LUT=bool(interval_lut)),
    )
    return jit.rawkernel(device=True)(body)


_bremslib_scaled_pair = _scaled_pair()


def _band_cell_scalar(
    incident_energy_keV,
    photon_energy_eV,
    k_index,
    line_id,
    incident_momentum,
    bethe_heitler_prefactor,
    eedl_weight,
    eedl_lower_panel,
    eedl_panel_fraction,
    eedl_available,
    panel_probability,
    bremslib_weight,
    bremslib_lower_top,
    bremslib_upper_top,
    bremslib_energy_fraction,
    bremslib_available,
    bremslib_lower_values,
    bremslib_upper_values,
    nominal_ratio,
    n_energies,
    atomic_number,
    plasma_eV,
    dielectric_scale_squared,
    interval_lut,
):
    """``_bremslib_or_fallback_weighted_scalar`` with a per-row dielectric scale.

    The row's squared Ter--Mikaelian scale ``((1 + T/mc^2) * plasma_eV)**2`` is
    computed once before the node loop. With the scale inside the loop body,
    NVRTC may contract ``k**2 + scale*scale`` into an FMA or not, depending on
    whether it hoists the product, so exact absorption rejection (#1589)
    changed low-``k`` cells by one ulp. A precomputed square keeps one
    rounding for every launch configuration, matching the hoisted product.

    Validation: bremslib-angular-model, dielectric-suppression
    """
    if bremslib_available > F32_ZERO:
        if photon_energy_eV <= F32_ZERO or photon_energy_eV > incident_energy_keV * F32_1E3:
            return F32_ZERO
        reduced = photon_energy_eV / (incident_energy_keV * F32_1E3)
        if _SHARED_BRACKET:
            scaled = _bremslib_scaled_pair(
                reduced,
                bremslib_lower_top,
                bremslib_upper_top,
                line_id,
                bremslib_lower_values,
                bremslib_upper_values,
                nominal_ratio,
                bremslib_energy_fraction,
                interval_lut,
            )
        else:
            lower = _bremslib_scaled_scalar(
                reduced, bremslib_lower_top, line_id, bremslib_lower_values, nominal_ratio
            )
            upper = _bremslib_scaled_scalar(
                reduced, bremslib_upper_top, line_id, bremslib_upper_values, nominal_ratio
            )
            scaled = lower + bremslib_energy_fraction * (upper - lower)
        if plasma_eV > F32_ZERO:
            k2 = photon_energy_eV * photon_energy_eV
            scaled = scaled * (k2 / (k2 + dielectric_scale_squared))
        return bremslib_weight * scaled / photon_energy_eV
    return _eedl_or_bh_weighted_scalar(
        incident_energy_keV,
        photon_energy_eV,
        k_index,
        incident_momentum,
        bethe_heitler_prefactor,
        eedl_weight,
        eedl_lower_panel,
        eedl_panel_fraction,
        eedl_available,
        panel_probability,
        n_energies,
        atomic_number,
    )


def _bremslib_band_template(
    kinetic_energies_keV,
    incident_momenta,
    bethe_heitler_prefactor,
    eedl_weight,
    eedl_lower_panel,
    eedl_panel_fraction,
    eedl_available,
    path_flat,
    mu_flat,
    energies_eV,
    panel_probability,
    bremslib_weight,
    bremslib_lower_top,
    bremslib_upper_top,
    bremslib_energy_fraction,
    bremslib_available,
    bremslib_lower_values,
    bremslib_upper_values,
    nominal_ratio,
    row_sum,
    band_weights,
    band_offsets,
    n_bands,
    atomic_number,
    plasma_eV,
    n_segments,
    n_energies,
    n_layers,
    interval_lut,
):
    """Reduce the photon nodes of an escaped row into one or more bands.

    Validation: bremslib-angular-model, dielectric-suppression
    """
    line_id = jit.blockIdx.x
    thread_idx = jit.threadIdx.x
    n_threads = jit.blockDim.x
    incident_keV = kinetic_energies_keV[line_id]
    incident_eV = incident_keV * F32_1E3
    dielectric_scale_squared = F32_ZERO
    if plasma_eV > F32_ZERO:
        dielectric_scale = (F32_ONE + incident_eV / F32_MC2_EV) * plasma_eV
        dielectric_scale_squared = dielectric_scale * dielectric_scale
    row_bremslib_available = bremslib_available[line_id]
    row_bremslib_weight = bremslib_weight[line_id]
    row_bremslib_lower_top = bremslib_lower_top[line_id]
    row_bremslib_upper_top = bremslib_upper_top[line_id]
    row_bremslib_energy_fraction = bremslib_energy_fraction[line_id]
    shared = jit.shared_memory(_ACCUM_REAL, None)
    if _ALL_BANDS:
        band_count = n_bands
    else:
        band_count = U32_ONE
    for band_offset in range(band_count):
        band = jit.blockIdx.y + np.uint32(band_offset)
        spectrum_sum = _ACCUM_REAL(0.0)
        energy_index = band_offsets[band] + thread_idx
        while energy_index < band_offsets[band + 1]:
            photon_eV = energies_eV[energy_index]
            if _SORTED_NODES and row_bremslib_available > F32_ZERO:
                # Each lane owns increasing indices. Keep k == T, as in the cell scorer.
                if photon_eV > incident_eV:
                    break
            transmission = F32_ONE
            if not _UNIT_TRANSMISSION:
                transmission = _transmission_scalar(
                    path_flat, mu_flat, line_id, energy_index, n_layers, n_energies
                )
            # With a finite cross section, a zero transmission makes the cell an
            # exact signed zero, which never changes ``spectrum_sum`` (it starts at
            # +0); skip its cross section. A non-finite table value in such a cell
            # no longer poisons the row (inf * 0 = NaN) once skipped.
            if _EVALUATE_ABSORBED or transmission != F32_ZERO:
                weighted_cross_section = _band_cell_scalar(
                    incident_keV,
                    photon_eV,
                    energy_index,
                    line_id,
                    incident_momenta[line_id],
                    bethe_heitler_prefactor[line_id],
                    eedl_weight[line_id],
                    eedl_lower_panel[line_id],
                    eedl_panel_fraction[line_id],
                    eedl_available[line_id],
                    panel_probability,
                    row_bremslib_weight,
                    row_bremslib_lower_top,
                    row_bremslib_upper_top,
                    row_bremslib_energy_fraction,
                    row_bremslib_available,
                    bremslib_lower_values,
                    bremslib_upper_values,
                    nominal_ratio,
                    n_energies,
                    atomic_number,
                    plasma_eV,
                    dielectric_scale_squared,
                    interval_lut,
                )
                spectrum_sum += _ACCUM_REAL(weighted_cross_section * transmission) * _ACCUM_REAL(
                    band_weights[energy_index]
                )
            energy_index += n_threads

        shared[thread_idx] = spectrum_sum
        jit.syncthreads()
        stride = n_threads // U32_TWO
        while stride > _LAST_STRIDE:
            if thread_idx < stride:
                shared[thread_idx] += shared[thread_idx + stride]
            jit.syncthreads()
            stride //= U32_TWO
        if _WARP_TAIL:
            # After the last block barrier, the first warp alone reads
            # shared[0:32] and writes those slots again on the next band.
            # Other warps can start the next band without a trailing barrier.
            if thread_idx < _WARP_SIZE:
                value = shared[thread_idx]
                value += jit.shfl_down_sync(_WARP_MASK, value, 16)
                value += jit.shfl_down_sync(_WARP_MASK, value, 8)
                value += jit.shfl_down_sync(_WARP_MASK, value, 4)
                value += jit.shfl_down_sync(_WARP_MASK, value, 2)
                value += jit.shfl_down_sync(_WARP_MASK, value, 1)
                if thread_idx == U32_ZERO:
                    row_sum[line_id * n_bands + band] = value
        elif thread_idx == U32_ZERO:
            row_sum[line_id * n_bands + band] = shared[U32_ZERO]


@cache
def _band_kernel(
    dtype,
    evaluate_absorbed=False,
    unit_transmission=False,
    sorted_nodes=False,
    *,
    optimized=False,
    all_bands=False,
    interval_lut=False,
    warp_tail=None,
):
    warp_tail = optimized if warp_tail is None else warp_tail
    pair = _scaled_pair(interval_lut)
    cell = FunctionType(
        _band_cell_scalar.__code__,
        dict(
            _band_cell_scalar.__globals__,
            _SHARED_BRACKET=optimized,
            _bremslib_scaled_pair=pair,
        ),
    )
    namespace = dict(
        _bremslib_band_template.__globals__,
        _band_cell_scalar=jit.rawkernel(device=True)(cell),
        _WARP_TAIL=warp_tail,
        _ALL_BANDS=all_bands,
        _LAST_STRIDE=np.uint32(16) if warp_tail else U32_ZERO,
        _ACCUM_REAL=dtype,
        _EVALUATE_ABSORBED=bool(evaluate_absorbed),
        _UNIT_TRANSMISSION=bool(unit_transmission),
        _SORTED_NODES=bool(sorted_nodes),
    )
    template = FunctionType(
        _bremslib_band_template.__code__,
        namespace,
        "_bremslib_band_template",
        _bremslib_band_template.__defaults__,
        _bremslib_band_template.__closure__,
    )
    return jit.rawkernel()(template)


# Primary grouping route by vendor (#1621, qlmc jobs 17384/17385, FP32 Au
# brem_band warm medians): on an RTX 5080 FP64 atomics take 0.127 s and the
# ordered route 0.179 s; on a Radeon 8060S (gfx1151, no native global FP64
# atomic add) atomics take 2.07 s and the ordered route 0.295 s. CUDA keeps the
# atomics, so its output and timing are unchanged and its band values vary by
# FP64 summation order between reruns; ROCm sums in row order and replays
# bitwise. Private A/B override: ``"atomic"``, ``"ordered"`` or ``None``.
GROUPING = None


def grouping_route():
    """``"ordered"`` on ROCm/HIP, ``"atomic"`` on CUDA, unless :data:`GROUPING` is set."""
    if GROUPING is not None:
        return GROUPING
    return "ordered" if xp.cuda.runtime.is_hip else "atomic"


@jit.rawkernel()
def _group_rows(row_sum, row_electron, out, n_rows, n_bands):
    """Unordered FP64 atomic grouping, the CUDA route (:func:`grouping_route`)."""
    cell = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
    if cell < n_rows * n_bands:
        row = cell // n_bands
        band = cell % n_bands
        jit.atomic_add(out, row_electron[row] * n_bands + band, row_sum[cell])


def _group_rows_atomic(row_sum, row_electron, out, n_bands):
    """Add ``(row, band)`` sums into ``out[primary, band]`` with FP64 atomics."""
    n_rows = int(row_electron.size)
    # Match the atomic value type to the output (atomicAdd overload).
    values = row_sum.astype(out.dtype, copy=False)
    cells = n_rows * n_bands
    _group_rows(
        ((cells + 255) // 256,),
        (256,),
        (values, row_electron, out.reshape(-1), np.uint32(n_rows), np.uint32(n_bands)),
    )
    return out


def _group_rows_ordered(row_sum, row_electron, out, n_bands):
    """Add ``(row, band)`` sums into ``out[primary, band]`` in row order (#1621).

    :func:`.ordered_bincount` sums each (primary, band) bin's rows in input
    order from ``0.0``, so the result does not depend on scheduling and every
    rerun is bitwise identical; the per-call totals are then added to ``out``
    once.
    """
    from ._ordered_bincount import ordered_bincount

    n_rows = int(row_electron.size)
    bins = int(out.size)
    index = row_electron.astype(xp.int64, copy=False)[:, None] * n_bands + xp.arange(
        n_bands, dtype=xp.int64
    )
    totals = ordered_bincount(index.reshape(-1), row_sum[: n_rows * n_bands], minlength=bins)
    flat = out.reshape(-1)
    flat += totals[:bins].astype(out.dtype, copy=False)
    return out


def _group_primary_rows(row_sum, row_electron, out, n_bands):
    """Group ``(row, band)`` sums into ``out[primary, band]`` by :func:`grouping_route`."""
    group = _group_rows_ordered if grouping_route() == "ordered" else _group_rows_atomic
    return group(row_sum, row_electron, out, n_bands)


def _source_launch_eligible(n_threads, unit_transmission, sorted_nodes):
    """Device conditions for the shared bracket and warp reduction."""
    return (
        n_threads == 256
        and (HIP_SOURCE or not xp.cuda.runtime.is_hip)
        and ROW_ACCUMULATION_DTYPE == np.float32
        and not _EVALUATE_ABSORBED
        and unit_transmission
        and sorted_nodes
    )


# Staged grids are case constants, so one array per table per case. Bound the
# cache so finished cases' device arrays are released (#2054).
_LUT_CACHE: OrderedDict[int, tuple] = OrderedDict()
_LUT_CACHE_SIZE = 8


def _interval_lut(nominal_ratio):
    """Exact bucket -> left knot map for the FP32 staged grid, or ``None``.

    Bucket ``b`` covers ``[b/256, (b+1)/256)``; the last also holds 1. Every
    bucket may contain at most one interior knot (index 1..last inner), so one
    comparison with the search's own ``>=`` recovers its exact bracket. The
    staged library grid has 0.5 on an edge, which is admitted.
    """
    key = int(nominal_ratio.data.ptr)
    hit = _LUT_CACHE.get(key)
    if hit is not None and hit[0] is nominal_ratio:
        _LUT_CACHE.move_to_end(key)
        return hit[1]
    knots = xp.asnumpy(nominal_ratio).astype(np.float32)
    last = int(U32_LAST_INNER_NODE)
    interior = knots[1 : last + 1]
    lut = None
    if knots[0] == 0 and np.all(np.diff(knots) > 0) and knots.size == last + 2:
        edges = np.arange(_LUT_BUCKETS + 1, dtype=np.float64) / _LUT_BUCKETS
        counts = np.histogram(interior.astype(np.float64), bins=edges)[0]
        # A knot on a bucket's left edge is already in that bucket's index.
        if counts.max(initial=0) <= 1:
            left = edges[:-1].astype(np.float32)
            lower = np.searchsorted(interior, left, side="right")
            lut = xp.asarray(lower.astype(np.uint8))
    # Holding the array keeps its pointer from being reused while cached.
    _LUT_CACHE[key] = (nominal_ratio, lut)
    _LUT_CACHE.move_to_end(key)
    while len(_LUT_CACHE) > _LUT_CACHE_SIZE:
        _LUT_CACHE.popitem(last=False)
    return lut


_NO_LUT = None
# Trial observation: launches that used the bucket lookup.
LUT_LAUNCHES = [0]


def _lut_argument(nominal_ratio, enabled):
    global _NO_LUT
    if enabled:
        lut = _interval_lut(nominal_ratio)
        if lut is not None:
            return lut, True
    if _NO_LUT is None:
        _NO_LUT = xp.zeros(1, dtype=np.uint8)
    return _NO_LUT, False


def run_bremslib_band_kernel(arguments, band_weights, row_electron, out, n_threads):
    """Reduce rows to original primary IDs, including histories with no rows.

    ``arguments`` has the spectrum kernel's array/scalar layout. Production
    photon quadrature is FP32 and original-ID primary sums are FP64, grouped
    by the vendor's route (:func:`grouping_route`).
    Private benchmark overrides select other scoring buffers; trajectory
    fields and CXR never change.
    """
    n_rows = int(row_electron.size)
    sorted_nodes = optimized = False
    prefix = 0
    if isinstance(band_weights, tuple):
        band_weights, offsets, *flags = band_weights
        sorted_nodes = bool(flags and flags[0])
        if len(flags) == 3:
            _, optimized, prefix = flags
    else:
        offsets = xp.asarray([0, band_weights.size], dtype=np.uint32)
    n_bands = int(offsets.size) - 1
    row_sum = xp.empty(n_rows * n_bands, dtype=ROW_ACCUMULATION_DTYPE)
    before_rows = arguments[:19]
    after_offsets = (np.uint32(n_bands), *arguments[20:])
    args = (*before_rows, row_sum, band_weights, offsets, *after_offsets)
    unit_transmission = args[-1] == 0
    itemsize = np.dtype(ROW_ACCUMULATION_DTYPE).itemsize
    launch_bands = n_bands
    optimized = optimized and _source_launch_eligible(n_threads, unit_transmission, sorted_nodes)
    # All-short grids need only one launch even on a tail. For mixed
    # grids, amortize the second launch only on full tiles.
    lut, use_lut = _lut_argument(arguments[18], INTERVAL_LUT and optimized)
    LUT_LAUNCHES[0] += use_lut
    args = (*args, lut)
    route = "standard" if optimized else "fallback"
    if optimized and not prefix and n_bands > 1:
        # The first band already needs a full block. Use the same 256 lanes
        # for every band and reuse the row setup across their reductions.
        launch_bands = 1
        route = "all_bands"
    elif optimized and prefix == n_bands:
        n_threads = 32
        route = "warp"
    elif optimized and prefix and n_rows >= DEFAULT_BAND_ROWS:
        route = "split"
    kernel = _band_kernel(
        ROW_ACCUMULATION_DTYPE,
        _EVALUATE_ABSORBED,
        unit_transmission=unit_transmission,
        sorted_nodes=sorted_nodes,
        optimized=optimized,
        all_bands=route == "all_bands",
        interval_lut=use_lut,
        warp_tail=optimized and (HIP_WARP_TAIL or not xp.cuda.runtime.is_hip),
    )
    if route == "split":
        # All lanes above 31 contribute zero in each short band. Retain
        # the original row stride for the remaining bands via device views.
        kernel((n_rows, prefix), (32,), args, shared_mem=32 * itemsize)
        args = (
            *before_rows, row_sum[prefix:], band_weights, offsets[prefix:], *after_offsets, lut
        )  # fmt: skip
        launch_bands -= prefix
    kernel((n_rows, launch_bands), (n_threads,), args, shared_mem=n_threads * itemsize)
    _record_band_tile(route)
    return _group_primary_rows(row_sum, row_electron, out, n_bands)
