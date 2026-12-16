"""Host-side launchers for the CUDA transport kernels.

Flattening, dtype narrowing, and scalar typing happen here rather than inside
the kernels in :mod:`pyrite.montecarlo.transport._jit_kernel`, so the launcher
signatures can track their CPU reference cores positionally.

Like its siblings, this module imports ``cupy`` at module scope, so it must
stay out of the package ``__init__``; ``api.py`` and ``batching.py`` reach it
only through deferred, function-local imports.

Validation: sbethe-corrected-stopping
Validation: shell-secondary-transport
Validation: shell-soft-hard-transport
"""

from collections import OrderedDict
from dataclasses import dataclass

import cupy as xp
import numpy as np

from . import _jit_cutoff_bound as _cutoff
from ._continuation_statistics import SMOOTH_PATH_WIDTH
from ._jit_device import _stage_urban_levels
from ._jit_kernel import _transport_kernel
from ._jit_kernel_variants import (
    TransportKernelSwitches,
    monolithic_grooved_transport_kernel,
    monolithic_transport_kernel,
    transport_kernel_variant,
)
from ._jit_lut_kernel import _transport_lut_kernel
from ._jit_precision import MIXED_COMPLEMENT_TABLES, MIXED_TABLES


@dataclass(frozen=True)
class TransportKernelConfig:
    """Launch geometry. Does not affect results -- output slots are addressed by
    electron index, not by thread or block index."""

    nthreads: int = 32


DEFAULT_TRANSPORT_KERNEL_CONFIG = TransportKernelConfig()

# Launch the exact kernel compiled for the case's feature switches (#827). Off,
# every launch uses the runtime-switched monolithic kernel; results are bitwise
# identical either way, so this is a bisection and benchmarking switch only.
_SPECIALIZE_TRANSPORT_KERNEL = True

_KERNEL_PARAMETERS = _transport_kernel.__code__.co_varnames[
    : _transport_kernel.__code__.co_argcount
]
_MIXED_TABLE_INDICES = tuple(_KERNEL_PARAMETERS.index(name) for name in MIXED_TABLES)
_MIXED_COMPLEMENT_INDICES = frozenset(
    _KERNEL_PARAMETERS.index(name) for name in MIXED_COMPLEMENT_TABLES
)
# float32 copies of the mixed build's tables (#838), keyed by the source's
# device pointer, size, dtype and complement flag. Each entry holds its
# source, so a cached pointer cannot be freed and reused by another array
# while it is a key.
_FLOAT32_TABLES: OrderedDict = OrderedDict()
_FLOAT32_TABLE_SLOTS = 64


def _float32_table(table, complement=False):
    """``table`` (``1 - table`` if ``complement``) as float32, converted once while cached.

    The complement is formed in the table's FP64 before rounding (#1013).

    Validation: gpu-mixed-precision-tables
    """
    key = (int(table.data.ptr), int(table.size), table.dtype.str, bool(complement))
    entry = _FLOAT32_TABLES.get(key)
    if entry is None:
        entry = (table, ((1.0 - table) if complement else table).astype(xp.float32))
        _FLOAT32_TABLES[key] = entry
        if len(_FLOAT32_TABLES) > _FLOAT32_TABLE_SLOTS:
            _FLOAT32_TABLES.popitem(last=False)
    else:
        _FLOAT32_TABLES.move_to_end(key)
    return entry[1]


# Lazy midpoint cutoff bounds (#2123), keyed like the float32 tables by their
# sources' device pointers; each entry holds its sources.
_CUTOFF_BOUNDS: OrderedDict = OrderedDict()
_CUTOFF_BOUND_SLOTS = 16


def _cutoff_bound_args(
    enabled, sbethe_on, L_sbethe_n, L_sbethe_logS, radiative_args, E_cut, mixed_logE
):
    """Cache launch bounds by source arrays. Mixed builds also key on the SBETHE grid."""
    sources = (L_sbethe_n, L_sbethe_logS, E_cut)
    if mixed_logE is not None:
        sources += (mixed_logE,)
    if radiative_args is not None:
        sources += (radiative_args[2], radiative_args[10])
    if not (enabled and sbethe_on):
        return np.int32(0), xp.zeros(L_sbethe_n.size, dtype=xp.float64)
    key = tuple((int(a.data.ptr), int(a.size), a.dtype.str) for a in sources)
    entry = _CUTOFF_BOUNDS.get(key)
    if entry is None:
        n_layers = int(L_sbethe_n.size)
        if mixed_logE is not None:
            packed = None
            if radiative_args is not None:
                packed = xp.asnumpy(_float32_table(radiative_args[10]))
            bound = _cutoff.mixed_cutoff_bound(
                xp.asnumpy(L_sbethe_n),
                xp.asnumpy(_float32_table(mixed_logE.reshape(-1))).reshape(n_layers, -1),
                xp.asnumpy(_float32_table(L_sbethe_logS.reshape(-1))).reshape(n_layers, -1),
                packed,
                np.float32(float(E_cut.min()) * 1e3),
            )
            entry = (
                sources,
                np.int32(2 if bound is not None else 0),
                xp.zeros(n_layers) if bound is None else xp.asarray(bound),
            )
        else:
            bound = np.zeros(n_layers)
            log_stopping = xp.asnumpy(L_sbethe_logS).reshape(n_layers, -1)
            ok = _cutoff.sbethe_cutoff_bound(
                bound, True, xp.asnumpy(L_sbethe_n).astype(np.int64), log_stopping
            )
            if radiative_args is not None:
                ok = _cutoff.add_soft_moment_bound(
                    ok, bound, xp.asnumpy(radiative_args[2]), xp.asnumpy(radiative_args[10]),
                    np.array([float(E_cut.min())]),
                )  # fmt: skip
            ok = _cutoff.widen_cutoff_bound(ok, bound)
            entry = (sources, np.int32(1 if ok else 0), xp.asarray(bound))
        _CUTOFF_BOUNDS[key] = entry
        if len(_CUTOFF_BOUNDS) > _CUTOFF_BOUND_SLOTS:
            _CUTOFF_BOUNDS.popitem(last=False)
    else:
        _CUTOFF_BOUNDS.move_to_end(key)
    return entry[1], entry[2]


def _precision_args(args, precision):
    """Kernel arguments with the mixed build's tables as float32 copies."""
    if precision == "fp64":
        return args
    args = list(args)
    for index in _MIXED_TABLE_INDICES:
        args[index] = _float32_table(args[index], index in _MIXED_COMPLEMENT_INDICES)
    return tuple(args)


def _urban_level_table(Z, J, enabled):
    if not enabled:
        return Z.reshape(-1)
    size = int(Z.size)
    levels = xp.empty(size * 3, dtype=xp.float64)
    _stage_urban_levels(
        ((size + 127) // 128,),
        (128,),
        (
            Z.reshape(-1),
            J.reshape(-1),
            levels,
            np.int32(size),
        ),
    )
    return levels


def run_transport_lut_kernel(
    run,
    control,
    geometry,
    lut,
    materials,
    state,
    segments,
    pe_out,
    straggling,
    config=DEFAULT_TRANSPORT_KERNEL_CONFIG,
):
    """Launch the energy-LUT transport kernel.

    Signature matches the CPU ``_transport_core_ungrooved_perelectron_lut``
    positionally. ``materials`` is the padded per-element
    ``(L_Js, L_Zs, L_ks, L_coeffs, L_E_cross)`` tables plus the SBETHE group the
    Urban sampler reads; without straggling they are one-row dummies the kernel
    never touches. ``straggling`` is ``(straggle_on, stragg_dE)``.
    """
    (e_start, e_count, cap, stream_key) = run
    (max_steps, _max_segments, elastic_model_code, energy_model_code, max_dE_frac) = control
    (
        n_layers,
        internal_bounds,
        z_total,
        finite_footprint,
        width_ang,
        height_ang,
        L_nel,
        L_top,
        L_bot,
    ) = geometry
    (
        lut_log_E_min,
        lut_inv_dlogE,
        lut_n_energy,
        lut_total_rate,
        lut_dEds,
        lut_inv_beta,
        lut_cdf,
        lut_alpha,
    ) = lut
    (L_Js, L_Zs, L_ks, L_coeffs, L_E_cross) = materials[:5]
    sbethe_on = bool(materials[5])
    (alive, clock, pos, dirs, E_keV, E_cut_by_electrons) = state
    (
        seg_dir,
        seg_mid,
        seg_len,
        seg_E,
        seg_t0,
        seg_id,
        seg_lay,
        seg_E_end,
        seg_t_end,
        seg_flight,
        seg_substep,
        seg_event,
    ) = segments
    (seg_count, exit_code) = pe_out
    (straggle_on, stragg_dE) = straggling
    n_threads = int(config.nthreads)
    if n_threads not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("nthreads must be one of 32, 64, 128, 256, 512, 1024")
    e_count = int(e_count)
    if e_count == 0:
        return

    max_el = int(lut_cdf.shape[1])
    n_blocks = (e_count + n_threads - 1) // n_threads
    _transport_lut_kernel(
        (n_blocks,),
        (n_threads,),
        (
            np.int32(e_start),
            np.int32(e_count),
            np.int32(cap),
            stream_key,
            alive.astype(xp.uint8, copy=False),
            np.int32(max_steps),
            np.int32(n_layers),
            internal_bounds,
            np.int32(elastic_model_code),
            np.int32(energy_model_code),
            np.float64(max_dE_frac),
            np.float64(z_total),
            np.int32(1 if finite_footprint else 0),
            np.float64(width_ang),
            np.float64(height_ang),
            clock,
            pos.reshape(-1),
            dirs.reshape(-1),
            E_cut_by_electrons,
            L_nel.astype(xp.int32, copy=False),
            np.int32(max_el),
            L_top,
            L_bot,
            np.float64(lut_log_E_min),
            np.float64(lut_inv_dlogE),
            np.int32(lut_n_energy),
            lut_total_rate.reshape(-1),
            lut_dEds.reshape(-1),
            lut_inv_beta,
            lut_cdf.reshape(-1),
            lut_alpha.reshape(-1),
            E_keV,
            seg_dir.reshape(-1),
            seg_mid.reshape(-1),
            seg_len,
            seg_E,
            seg_t0,
            seg_id,
            seg_lay,
            seg_E_end,
            seg_t_end,
            seg_flight,
            seg_substep,
            seg_event,
            seg_count,
            exit_code,
            np.int32(1 if straggle_on else 0),
            stragg_dE,
            L_Js.reshape(-1),
            _urban_level_table(L_Zs, L_Js, straggle_on),
            L_ks.reshape(-1),
            L_coeffs.reshape(-1),
            L_E_cross.reshape(-1),
            np.int32(L_Zs.shape[1]),
            np.int32(1 if sbethe_on else 0),
        ),
    )


def make_cuda_transport_lut_core(config=DEFAULT_TRANSPORT_KERNEL_CONFIG):
    """Return the LUT CUDA core and CuPy array module for the shared driver."""

    def core(*args):
        run_transport_lut_kernel(*args, config=config)

    return core, xp


def run_transport_kernel(
    run,
    control,
    geometry,
    materials,
    mott,
    state,
    segments,
    pe_out,
    straggling,
    inelastic_args=None,
    radiative_args=None,
    mixed_args=None,
    config=DEFAULT_TRANSPORT_KERNEL_CONFIG,
    *,
    continuation=None,
    precision="fp64",
    cone_args=None,
    groove_args=None,
    photon_rows=None,
    path_statistics=None,
):
    """Launch one thread per electron over ``[e_start, e_start + e_count)``.

    Signature matches :func:`_transport_core_ungrooved_perelectron` positionally
    so ``_run_per_electron_transport`` can drive either. Flattening, dtype
    narrowing, and scalar typing happen here rather than in the kernel.

    ``straggle_on``/``stragg_dE`` are the straggling gate and Ne-sized
    per-electron accumulator (see the reference core's docstring). As of slice F
    the sampled loss is *applied* here, not merely accumulated, under slice E's
    crossing rule. CUDA parity is not bit-for-bit: ``_urban_poisson_scalar``'s
    host counterpart branches on a ``log``/``exp`` comparison that a last-bit
    libm difference can move across a Poisson CDF boundary, so the claim is
    few-ulp per flight, per slice C's own recommendation. Applying the loss
    makes that a *divergence* claim rather than a per-row one: a flipped
    Poisson count changes the electron's energy and the trajectory diverges
    from there, so only the first row of each electron is comparable to the
    host, exactly as ``test_cuda_first_step_agrees_with_the_cpu_reference``
    already asserts for the deterministic path.

    Hardware re-validation passed 5/5 straggling tests on an NVIDIA GeForce RTX
    5080 (driver 610.47, CuPy 14.1.1). Those tests cover disabled-path identity,
    replay, energy bookkeeping, first-row entering state, and ensemble
    agreement. Direct parity of the first applied loss remains an anchor gap:
    the current first-row test compares row-start ``E_keV``, not ``E_end_keV``.

    ``inelastic_args`` is the shell soft/hard ``ShellInelasticTables.core_args``
    tuple the CPU inelastic cores unpack; ``segments`` then carries the three
    hard row columns (the last, secondary directions, empty when off) after
    its twelve midpoint fields. An empty tuple, which
    the batch driver passes ahead of ``radiative_args``, also means off.

    ``radiative_args`` is the coupled radiative ``(keys, cutoff_eV, *packed)``
    tuple the CPU radiative cores unpack, ``packed`` being
    :func:`.hard_radiative.pack_radiative_layer_tables`; its two photon row
    columns follow any hard-inelastic ones in ``segments``.

    ``continuation`` (#789) is ``(slots, state_i32, state_u64, state_f64)``
    from :mod:`.continuation`; ``None`` keeps run-to-completion. Thread ``i``
    then owns history ``slots[i]``, not ``e_start + i``, and ``cap`` is this
    launch's row quantum, not a track capacity. After ``cap`` rows a running
    history yields at the top of its step loop, where its only loop-carried
    values are ``(step, flight_id, substep_id)`` (int32), the elastic, hard
    and radiative stream counters (uint64) and open optical depths (float64),
    three per history each; position, direction, energy, clock and the
    straggling accumulator are already global. It stores them and reports
    ``I8_SUSPENDED``. A history with nonzero ``step`` resumes from them, so its
    arithmetic, draws and rows are those of one uninterrupted run. Rows land
    at ``i * cap`` plus their index within the launch, and ``seg_count``
    counts this launch's rows only.

    ``mixed_args`` (#894) is :func:`.mixed_elastic.mixed_device_args`, which
    selects mixed elastic transport. Its per-history state is written by the
    kernel and persists across launches, so continuation adds nothing for it.

    The trailing ``path_*`` kernel arguments matter only with ``path_statistics``;
    ``path_sum`` and ``path_rows`` are indexed by block-wide history, so they
    carry across continuation rounds, unlike the launch-local ``seg_count``.

    ``precision`` (#838) is ``"fp64"`` or ``"mixed"``; see
    :mod:`._jit_precision`. ``"mixed"`` needs the specialized kernel and passes
    the :data:`~._jit_precision.MIXED_TABLES` as float32 copies.

    Validation: gpu-transport-core
    Validation: gpu-mixed-precision-tables
    """
    (e_start, e_count, cap, stream_key) = run
    (max_steps, _max_segments, elastic_model_code, energy_model_code, max_dE_frac) = control
    (
        n_layers,
        internal_bounds,
        z_total,
        finite_footprint,
        width_ang,
        height_ang,
        L_nel,
        L_top,
        L_bot,
    ) = geometry
    (
        L_Js,
        L_Zs,
        L_ks,
        L_coeffs,
        L_E_cross,
        L_ncm3,
        L_sr_rate_numer,
        L_mott_numer,
        L_mott_denom1,
        L_mott_denom2,
        L_sr_joy_numer,
        sbethe_on,
        L_sbethe_n,
        L_sbethe_logE,
        L_sbethe_logS,
    ) = materials
    (mott_has_table, mott_start, mott_len, mott_logE_flat, mott_logA_flat) = mott[:5]
    (_, el_start, el_len, el_logE, el_log_rate, el_cdf, el_pdf, el_mu, el_guide) = mott[5:]
    (alive, clock, pos, dirs, E_keV, E_cut_by_electrons) = state
    (
        seg_dir,
        seg_mid,
        seg_len,
        seg_E,
        seg_t0,
        seg_id,
        seg_lay,
        seg_E_end,
        seg_t_end,
        seg_flight,
        seg_substep,
        seg_event,
    ) = segments[:12]
    (seg_count, exit_code) = pe_out
    (straggle_on, stragg_dE) = straggling
    inelastic_on = bool(inelastic_args)
    shell_arguments = _shell_kernel_args(inelastic_args if inelastic_on else None, segments[12:15])
    radiative_segments = segments[15:17] if inelastic_on else segments[12:14]
    radiative_arguments = _radiative_kernel_args(radiative_args, radiative_segments, n_layers)
    n_threads = int(config.nthreads)
    if n_threads not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("nthreads must be one of 32, 64, 128, 256, 512, 1024")
    e_count = int(e_count)
    if e_count == 0:
        return

    max_el = int(L_Zs.shape[1])
    sr_rate_over_joy = L_sr_rate_numer
    if elastic_model_code == 0:
        # Padding has zero Joy screening and is never read by the kernel.
        sr_rate_over_joy = L_sr_rate_numer / xp.where(L_sr_joy_numer > 0, L_sr_joy_numer, 1.0)
    sbethe_width = int(L_sbethe_logE.shape[1])
    n_blocks = (e_count + n_threads - 1) // n_threads
    kernel = _select_transport_kernel(
        TransportKernelSwitches.normalized(
            elastic_model_code=elastic_model_code,
            energy_model_code=energy_model_code,
            finite_footprint=bool(finite_footprint),
            sbethe_on=bool(sbethe_on),
            straggle_on=bool(straggle_on),
            inelastic_on=inelastic_on,
            rad_on=radiative_arguments[0],
            cont_on=continuation is not None,
            mixed_on=mixed_args is not None,
            cone_on=cone_args is not None,
            grooved_on=groove_args is not None,
        ),
        precision,
        photon_rows=photon_rows is not None,
        path_statistics=path_statistics is not None,
    )
    kernel(
        (n_blocks,),
        (n_threads,),
        _precision_args(
            (
                np.int32(e_start),
                np.int32(e_count),
                np.int32(cap),
                stream_key,
                alive.astype(xp.uint8, copy=False),
                np.int32(max_steps),
                np.int32(n_layers),
                internal_bounds,
                np.int32(elastic_model_code),
                np.int32(energy_model_code),
                np.float64(max_dE_frac),
                np.float64(z_total),
                np.int32(1 if finite_footprint else 0),
                np.float64(width_ang),
                np.float64(height_ang),
                clock,
                pos.reshape(-1),
                dirs.reshape(-1),
                E_cut_by_electrons,
                L_Js.reshape(-1),
                _urban_level_table(L_Zs, L_Js, straggle_on),
                L_ks.reshape(-1),
                L_coeffs.reshape(-1),
                L_E_cross.reshape(-1),
                L_ncm3.reshape(-1),
                sr_rate_over_joy.reshape(-1),
                L_mott_numer.reshape(-1),
                L_mott_denom1.reshape(-1),
                L_mott_denom2.reshape(-1),
                L_sr_joy_numer.reshape(-1),
                np.int32(1 if sbethe_on else 0),
                L_sbethe_n.astype(xp.int32, copy=False),
                L_sbethe_logE.reshape(-1),
                L_sbethe_logS.reshape(-1),
                np.int32(sbethe_width),
                L_nel.astype(xp.int32, copy=False),
                np.int32(max_el),
                L_top,
                L_bot,
                mott_has_table.reshape(-1).astype(xp.uint8, copy=False),
                mott_start.reshape(-1).astype(xp.int32, copy=False),
                mott_len.reshape(-1).astype(xp.int32, copy=False),
                mott_logE_flat,
                mott_logA_flat,
                el_start.reshape(-1).astype(xp.int32, copy=False),
                el_len.reshape(-1).astype(xp.int32, copy=False),
                el_logE,
                el_log_rate,
                el_cdf.reshape(-1),
                el_pdf.reshape(-1),
                el_mu,
                np.int32(el_mu.size),
                el_guide.reshape(-1).astype(xp.int32, copy=False),
                np.int32(el_guide.shape[1] - 1),
                E_keV,
                seg_dir.reshape(-1),
                seg_mid.reshape(-1),
                seg_len,
                seg_E,
                seg_t0,
                seg_id,
                seg_lay,
                seg_E_end,
                seg_t_end,
                seg_flight,
                seg_substep,
                seg_event,
                seg_count,
                exit_code,
                np.int32(1 if straggle_on else 0),
                stragg_dE,
                *shell_arguments,
                *radiative_arguments,
                *_continuation_kernel_args(continuation),
                *_mixed_kernel_args(mixed_args),
                *_cone_kernel_args(cone_args, E_keV),
                *_groove_kernel_args(groove_args, E_keV, seg_count),
                *_photon_row_kernel_args(photon_rows, seg_count),
                *_path_statistics_kernel_args(path_statistics, E_keV, seg_count),
                *_cutoff_bound_args(
                    energy_model_code == 1 and not straggle_on,
                    sbethe_on,
                    L_sbethe_n,
                    L_sbethe_logS,
                    radiative_args,
                    E_cut_by_electrons,
                    L_sbethe_logE if precision == "mixed" else None,
                ),
            ),
            precision,
        ),
    )


def _select_transport_kernel(switches, precision, *, photon_rows, path_statistics):
    if switches.cone_on and (
        not _SPECIALIZE_TRANSPORT_KERNEL
        or precision != "fp64"
        or switches.mixed_on
        or switches.elastic_model_code != 2
    ):
        raise ValueError("detector-cone splitting needs specialized FP64 ELSEPA transport")
    if _SPECIALIZE_TRANSPORT_KERNEL:
        return transport_kernel_variant(
            switches, precision, photon_rows=photon_rows, path_statistics=path_statistics
        )
    if precision != "fp64":
        raise ValueError(f"transport precision {precision!r} needs the specialized kernel")
    if photon_rows:
        raise ValueError("direct photon rows need the specialized CUDA kernel")
    if path_statistics:
        raise ValueError("path statistics need the specialized CUDA kernel")
    return (
        monolithic_grooved_transport_kernel if switches.grooved_on else monolithic_transport_kernel
    )


def _photon_row_kernel_args(photon_rows, seg_count):
    if photon_rows is None:
        return np.float64(0), np.int32(0), seg_count
    floor, capacity, counts = photon_rows
    return np.float64(floor), np.int32(capacity), counts


def _path_statistics_kernel_args(path_statistics, placeholder, seg_count):
    if path_statistics is None:
        return (np.float64(0),) * 4 + (placeholder, seg_count)
    direction, output = path_statistics
    return (*map(np.float64, direction), np.float64(SMOOTH_PATH_WIDTH), *output)


def _cone_kernel_args(cone_args, placeholder):
    """Disabled variants never dereference their placeholders."""
    if cone_args is None:
        return (np.int32(0), placeholder, placeholder, placeholder, placeholder, placeholder)
    return cone_args


def _groove_kernel_args(groove_args, rows_placeholder, counts_placeholder):
    if groove_args is None:
        return (
            *(np.float64(0.0),) * 4,
            rows_placeholder.reshape(-1, 1),
            counts_placeholder,
            counts_placeholder.reshape(-1, 1),
        )
    geometry, vacuum_rows, vacuum_count, state = groove_args
    return (*map(np.float64, geometry), vacuum_rows, vacuum_count, state)


def _mixed_kernel_args(mixed_args):
    """Mixed elastic kernel arguments, or inert placeholders."""
    if mixed_args is None:
        dummy = xp.zeros(1, dtype=xp.float64)
        return (np.int32(0), np.float64(0.0), *([dummy] * 5))
    c2, limits, tables, state = mixed_args
    return (np.int32(1), np.float64(c2), limits, *tables, state.reshape(-1))


def _continuation_kernel_args(continuation):
    """Continuation slot/state arrays, or inert placeholders."""
    if continuation is None:
        return (
            np.int32(0),
            xp.zeros(1, dtype=xp.int32),
            xp.zeros(1, dtype=xp.int32),
            xp.zeros(1, dtype=xp.uint64),
            xp.zeros(1, dtype=xp.float64),
        )
    slots, state_i32, state_u64, state_f64 = continuation
    return (
        np.int32(1),
        slots.astype(xp.int32, copy=False),
        state_i32.reshape(-1),
        state_u64.reshape(-1),
        state_f64.reshape(-1),
    )


def _shell_kernel_args(inelastic_args, hard_segments):
    """Flattened shell soft/hard kernel arguments, or inert placeholders."""
    if inelastic_args is None:
        dummy_float64 = xp.zeros(1, dtype=xp.float64)
        dummy_int32 = xp.zeros(1, dtype=xp.int32)
        return (
            np.int32(0),
            xp.zeros(1, dtype=xp.uint64),
            np.float64(0.0),
            dummy_int32,
            dummy_float64,
            dummy_float64,
            dummy_float64,
            np.int32(1),
            dummy_int32,
            np.int32(1),
            dummy_float64,
            dummy_float64,
            dummy_float64,
            dummy_int32,
            xp.zeros(1, dtype=xp.int16),
            dummy_float64,
            xp.zeros(1, dtype=xp.int16),
            np.int32(0),
            dummy_float64,
        )
    (
        keys,
        cutoff_eV,
        energy_counts,
        log_e,
        rate,
        omega2,
        channel_counts,
        ch_rate,
        ch_u,
        ch_w,
        ch_branch,
        ch_code,
    ) = inelastic_args
    seg_hard_W, seg_hard_ch, seg_hard_dir = hard_segments
    # Secondary launch directions (#94): an empty column means off.
    sec_on = seg_hard_dir.shape[0] > 0
    return (
        np.int32(1),
        keys,
        np.float64(cutoff_eV),
        energy_counts.astype(xp.int32, copy=False),
        log_e.reshape(-1),
        rate.reshape(-1),
        omega2.reshape(-1),
        np.int32(log_e.shape[1]),
        channel_counts.astype(xp.int32, copy=False),
        np.int32(ch_rate.shape[1]),
        ch_rate.reshape(-1),
        ch_u.reshape(-1),
        ch_w.reshape(-1),
        ch_branch.reshape(-1).astype(xp.int32, copy=False),
        ch_code.reshape(-1).astype(xp.int16, copy=False),
        seg_hard_W,
        seg_hard_ch,
        np.int32(1 if sec_on else 0),
        seg_hard_dir.reshape(-1) if sec_on else xp.zeros(1, dtype=xp.float64),
    )


def _radiative_kernel_args(radiative_args, photon_segments, n_layers):
    """Flattened coupled radiative kernel arguments, or inert placeholders."""
    if radiative_args is None:
        dummy_float64 = xp.zeros(1, dtype=xp.float64)
        dummy_int32 = xp.zeros(1, dtype=xp.int32)
        return (
            np.int32(0),
            xp.zeros(1, dtype=xp.uint64),
            np.float64(0.0),
            dummy_int32,
            dummy_int32,
            dummy_int32,
            dummy_float64,
            dummy_float64,
            dummy_float64,
            dummy_float64,
            dummy_float64,
            dummy_float64,  # inert plasma-energy array for uncoupled kernels
            np.int32(1),
            np.int32(1),
            np.int32(1),
            dummy_float64,
            xp.zeros(1, dtype=xp.int16),
        )
    (
        keys,
        cutoff_eV,
        element_counts,
        incident_energy_counts,
        z,
        ncm3,
        incident,
        nominal,
        top,
        chi,
        plasma_by_layer,
    ) = radiative_args
    seg_rad_k, seg_rad_Z = photon_segments
    return (
        np.int32(2 if element_counts.size == 2 * n_layers else 1),
        keys,
        np.float64(cutoff_eV),
        element_counts.astype(xp.int32, copy=False),
        incident_energy_counts.reshape(-1).astype(xp.int32, copy=False),
        z.reshape(-1).astype(xp.int32, copy=False),
        ncm3.reshape(-1),
        incident.reshape(-1),
        nominal.reshape(-1),
        top.reshape(-1),
        chi.reshape(-1),
        plasma_by_layer.reshape(-1),
        np.int32(z.shape[1]),
        np.int32(incident.shape[2]),
        np.int32(nominal.shape[2]),
        seg_rad_k,
        seg_rad_Z,
    )


def make_cuda_transport_core(
    config=DEFAULT_TRANSPORT_KERNEL_CONFIG, precision="fp64", *, cone=False
):
    """Return ``(core, array_module)`` for ``_run_per_electron_transport``."""

    if cone:

        def split_core(*args, **kwargs):
            run_transport_kernel(
                *args[:-1], config=config, precision=precision, cone_args=args[-1], **kwargs
            )

        return split_core, xp

    def core(*args, **kwargs):
        run_transport_kernel(*args, config=config, precision=precision, **kwargs)

    return core, xp
