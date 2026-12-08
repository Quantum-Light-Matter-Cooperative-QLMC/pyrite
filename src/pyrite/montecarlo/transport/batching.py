"""Batch sizing, layer-table packing, and the two per-electron transport
run loops (LUT and exact-stopping variants)."""

import logging
from dataclasses import dataclass
from functools import cache

import numpy as np

from ..._device_access import cpu_transport_worker_active
from ..._util.arrays import host_array
from ..._util.env import env_value
from ._host_array_claims import (
    active_transport_reservation,
    host_array_claims,
    transport_reservation_active,
)
from ._host_reservations import ReservationInvariantError
from .continuation import (
    TransportContinuationConfig,
    _drive_continuation_rounds,
    check_schedule,
    schedule_from_env,
)
from .cores import (
    EXIT_BACKSCATTERED,
    EXIT_CUTOFF_STOPPED,
    EXIT_SIDE,
    EXIT_STEP_LIMITED,
    EXIT_TRANSMITTED,
)
from .host_memory import admit_batch_download, admit_host_allocation, reserve_or_raise
from .kinematics import _beta_array, stream_keys
from .scattering import _elsepa_rate_scalar, _sigma_browning_cm2
from .stopping import _dEds_spliced_compound

logger = logging.getLogger(__name__)


def pack_layer_tables(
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
):
    """Pad the per-layer element lists into ``(n_layers, max_elements)`` rows.

    The lockstep core indexes a Python list of ragged arrays, which neither the
    per-electron core nor CUDA can do. Padding is zero-filled and never read:
    ``L_nel`` bounds every element loop.
    """
    n_layers = len(L_Zs)
    max_el = max(arr.size for arr in L_Zs)
    size = n_layers * (11 * max_el * np.dtype(float).itemsize + np.dtype(np.int32).itemsize)
    with host_array_claims(size, "packed transport layer tables") as track:
        (
            Js,
            Zs,
            ks,
            coeffs,
            E_cross,
            ncm3,
            sr_rate_numers,
            mott_numers,
            mott_denom1s,
            mott_denom2s,
            sr_joy_numers,
        ) = (track(np.zeros((n_layers, max_el))) for _ in range(11))
        nel = track(np.zeros(n_layers, dtype=np.int32))
    for L in range(n_layers):
        n = L_Zs[L].size
        nel[L] = n
        Js[L, :n] = L_Js[L]
        Zs[L, :n] = L_Zs[L]
        ks[L, :n] = L_ks[L]
        sr_rate_numers[L, :n] = L_sr_rate_numer[L]
        mott_numers[L, :n] = L_mott_numer[L]
        mott_denom1s[L, :n] = L_mott_denom1[L]
        mott_denom2s[L, :n] = L_mott_denom2[L]
        sr_joy_numers[L, :n] = L_sr_joy_numer[L]
        coeffs[L, :n] = L_coeffs[L]
        E_cross[L, :n] = L_E_cross[L]
        ncm3[L, :n] = L_ncm3[L]

    packed_tables = (
        Js,
        Zs,
        ks,
        coeffs,
        E_cross,
        ncm3,
        sr_rate_numers,
        mott_numers,
        mott_denom1s,
        mott_denom2s,
        sr_joy_numers,
        nel,
    )

    return packed_tables


def _percentile_summary(values):
    """Compact, JSON-safe summary of one non-negative per-flight diagnostic."""
    if values.size == 0:
        return {"p50": None, "p90": None, "p99": None, "max": None}
    p50, p90, p99 = np.percentile(values, (50.0, 90.0, 99.0))
    return {
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "max": float(np.max(values)),
    }


def _flight_diagnostic_summary(
    E_start_keV,
    L_ang,
    elec_id,
    layer,
    E_cut_by_electrons,
    L_Js,
    L_Zs,
    L_ks,
    L_coeffs,
    L_E_cross,
    L_ncm3,
    elastic_model,
    elsepa_group=None,
):
    """Estimate frozen-state transport error per physical flight, then reduce it.

    The current segment is one physical flight. Diagnostics recompute its
    left-endpoint stopping and elastic hazard at the stored start energy and at
    the predicted end energy. They do not feed values back into propagation and
    retain only fixed-size percentile summaries.
    """

    E_start = host_array(E_start_keV).astype(float, copy=False)
    length = host_array(L_ang).astype(float, copy=False)
    electron = host_array(elec_id).astype(np.int64, copy=False)
    layer_index = host_array(layer).astype(np.int64, copy=False)
    n_flights = E_start.size

    stopping = np.zeros(n_flights, dtype=float)
    for L, (J_arr, k_arr, coeff_arr, E_cross_arr) in enumerate(
        zip(L_Js, L_ks, L_coeffs, L_E_cross, strict=True)
    ):
        mask = layer_index == L
        E = E_start[mask]
        if E.size == 0:
            continue
        stopping[mask] = _dEds_spliced_compound(J_arr, k_arr, coeff_arr, E_cross_arr, 0.0, E.copy())

    E_end = E_start + stopping * length
    hazard_start = np.zeros(n_flights, dtype=float)
    hazard_end = np.zeros(n_flights, dtype=float)
    for L, (Z_arr, ncm3_arr) in enumerate(zip(L_Zs, L_ncm3, strict=True)):
        mask = layer_index == L
        start = E_start[mask]
        end = E_end[mask]
        if start.size == 0:
            continue
        start_total = np.zeros(start.size, dtype=float)
        end_total = np.zeros(end.size, dtype=float)
        for i_el, (Z, ncm3) in enumerate(zip(Z_arr, ncm3_arr, strict=True)):
            if elastic_model == "elsepa":
                assert elsepa_group is not None
                _, el_start, el_len, el_logE, el_log_rate = elsepa_group[:5]
                for values, total in ((start, start_total), (end, end_total)):
                    for j, E in enumerate(values):
                        total[j] += _elsepa_rate_scalar(
                            E, el_logE, el_log_rate, el_start[L, i_el], el_len[L, i_el]
                        )
            elif elastic_model == "mott":
                start_total += _sigma_browning_cm2(Z, start) * ncm3
                end_total += _sigma_browning_cm2(Z, end) * ncm3
            else:
                alpha_start = 3.4e-3 * Z**0.67 / start
                alpha_end = 3.4e-3 * Z**0.67 / end
                start_rel = (start + 511.0) / (start + 1024.0)
                end_rel = (end + 511.0) / (end + 1024.0)
                start_total += (
                    ncm3
                    * 5.21e-21
                    * Z**2
                    / start**2
                    * 4.0
                    * np.pi
                    / (alpha_start * (1.0 + alpha_start))
                    * start_rel**2
                )
                end_total += (
                    ncm3
                    * 5.21e-21
                    * Z**2
                    / end**2
                    * 4.0
                    * np.pi
                    / (alpha_end * (1.0 + alpha_end))
                    * end_rel**2
                )
        hazard_start[mask] = start_total
        hazard_end[mask] = end_total

    midpoint = 0.5 * (E_start + E_end)
    left_clock = length / _beta_array(E_start)
    midpoint_clock = length / _beta_array(midpoint)
    fractional_loss = np.maximum(0.0, (E_start - E_end) / E_start)
    relative_hazard_change = np.abs(hazard_end - hazard_start) / hazard_start
    relative_clock_error = np.abs(midpoint_clock - left_clock) / midpoint_clock
    cutoff = np.asarray(E_cut_by_electrons, dtype=float)[electron]
    cutoff_overshoot = np.maximum(0.0, cutoff - E_end)

    return {
        "n_flights": int(n_flights),
        "fractional_energy_loss": _percentile_summary(fractional_loss),
        "relative_hazard_change": _percentile_summary(relative_hazard_change),
        "relative_clock_error_estimate": _percentile_summary(relative_clock_error),
        "cutoff_overshoot_keV": _percentile_summary(cutoff_overshoot),
    }


#: Electrons per full-history launch when ``max_batch`` is unset.
FULL_HISTORY_MAX_BATCH = 65536

#: CUDA transport launch sizes accepted by ``TransportKernelConfig``.
KERNEL_THREADS = (32, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class PerElectronTransportConfig:
    """Host-side batching policy for the per-electron cores.

    No field changes results: ``seg_capacity`` only sets how many segment slots
    each electron is given before an overflow forces a replay, and
    ``scratch_budget_bytes`` only sets how many electrons share one launch.
    Both exist because the CUDA path materializes a dense ``(batch, capacity)``
    scratch grid, and that grid must fit in VRAM alongside the case's tables.
    The budget counts every column the enabled schema allocates
    (:func:`_scratch_row_bytes`); a history whose capacity alone exceeds it runs
    in a single-history batch with a logged warning.

    ``seg_capacity`` is only the *initial* guess, and the driver stops trusting it
    as soon as it has a measurement. The cores report the true segment count even
    for electrons that overflowed, so every batch -- including one that overflowed
    and has to be replayed -- says exactly what the material needs, and ``cap`` is
    reset to that running maximum times ``capacity_headroom``. Capacity trades
    against batch size out of a fixed byte budget, so an over-provisioned ``cap``
    costs launches just as an under-provisioned one costs replays.

    ``probe_electrons`` shortens the first batch, which is otherwise most of the
    run and is the one batch sized by the guess. Its segments are kept -- output
    slots are addressed by electron index, so a short first batch is just a short
    batch -- and it bounds what a wrong ``seg_capacity`` can cost to a probe rather
    than a full batch. Set it to 0 to let the first batch run full width, which is
    what a GPU run wants: there a batch costs about one electron lifetime whatever
    its width, so a discarded batch and a probe cost the same launch.

    ``max_batch`` caps the electrons per launch. ``None`` (the default
    unless ``PYRITE_MC_ELECTRON_BATCH_MAX`` is set) caps full-history batches
    at ``FULL_HISTORY_MAX_BATCH`` and leaves continuation lanes bounded only by
    ``scratch_budget_bytes`` (#1396): a short-track scene's small automatic
    row quantum then fits more than 65,536 lanes in the same budget.

    ``continuation`` opts the exact CUDA core into bounded continuation rounds
    (:class:`.continuation.TransportContinuationConfig`, #789) under the same
    ``scratch_budget_bytes`` and ``max_batch``; ``seg_capacity`` and
    ``probe_electrons`` then do not apply. Unsupported cores and modes raise.

    ``schedule`` (#799) selects ``"full-history"``, ``"continuation"`` or
    ``"auto"``; ``None`` means continuation exactly when ``continuation`` is
    set. ``auto`` continues only where it is supported and pays off, and logs
    the reason when it keeps full-history; see
    :func:`.continuation.resolve_schedule`. Explicit ``"continuation"`` takes
    ``continuation`` or the default :class:`.continuation.TransportContinuationConfig`.
    The process default is ``auto``; ``PYRITE_MC_TRANSPORT_SCHEDULE`` overrides it.
    Separately constructed configs retain the ``None`` compatibility rule above.

    ``kernel_threads`` is the CUDA transport launch's threads per block (#825).
    Output slots and RNG streams are addressed by electron index, so it changes
    launch geometry only; CPU cores ignore it. The default is 32 (#875): faster
    than 128 on the exact kernel at both precisions with bitwise-identical
    results; see ``docs/repo-design/compute/gpu-transport-rawkernel.md``.
    """

    seg_capacity: int = 512
    scratch_budget_bytes: int = 512 * 1024 * 1024
    capacity_headroom: float = 1.25
    max_batch: int | None = None
    probe_electrons: int = 1024
    continuation: TransportContinuationConfig | None = None
    schedule: str | None = None
    kernel_threads: int = 32

    def __post_init__(self):
        check_schedule(self.schedule)
        if self.kernel_threads not in KERNEL_THREADS:
            raise ValueError(f"kernel_threads must be one of {KERNEL_THREADS}")
        if self.max_batch is not None and int(self.max_batch) < 1:
            raise ValueError("max_batch must be a positive integer or None")


def _default_batch_limit_from_env() -> int | None:
    """Optional per-process max electrons per transport launch for CUDA tuning.

    Fresh subprocesses are required when sweeping this value because the API
    and JIT driver capture DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG at import time.
    This does not change separately constructed PerElectronTransportConfig's
    defaults. Absent, it is None: full-history batches keep the
    ``FULL_HISTORY_MAX_BATCH`` cap and continuation lanes follow the scratch
    budget (#1396).
    """
    raw = env_value("PYRITE_MC_ELECTRON_BATCH_MAX", "").strip()
    if not raw:
        return None
    try:
        size = int(raw)
    except ValueError as exc:
        raise ValueError("PYRITE_MC_ELECTRON_BATCH_MAX must be a positive integer") from exc
    if size < 1:
        raise ValueError("PYRITE_MC_ELECTRON_BATCH_MAX must be a positive integer")
    return size


DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG = PerElectronTransportConfig(
    max_batch=_default_batch_limit_from_env(), schedule=schedule_from_env()
)

TRANSPORT_CORES = ("auto", "lockstep", "per-electron", "cuda")

# Electron count above which "auto" transports on the device. Measured crossover
# is Ne ~ 500-1000 for both a light (hopg) and a heavy (MoSe2) material on an
# RTX 5080: below it the launch and staging overhead outweighs the kernel, above
# it the CUDA core pulls away monotonically (4.1x at Ne=4000, 4.9-15.9x at
# Ne=16000). 1000 is the conservative end of that band, so no run that would
# have been faster on the CPU core is moved off it. See
# `docs/repo-design/compute/gpu-transport-rawkernel.md`.
CUDA_TRANSPORT_MIN_ELECTRONS = 1000


@cache
def _cuda_transport_available():
    """Whether this process can transport on the device.

    Requires the resolved spectrum backend to be a CuPy device -- CUDA, or ROCm,
    where CuPy's HIP build compiles the same `cupyx.jit` kernel (#888); SYCL has
    no such kernel and a CPU backend has nowhere to run one -- and the kernel
    module to import. Cached: the backend is fixed at
    import and a failed import will not start succeeding.
    """

    from ..._backend import BACKEND, CUPY_BACKENDS

    if BACKEND.name not in CUPY_BACKENDS:
        return False
    try:
        from ._jit_launch import make_cuda_transport_core  # noqa: F401
    except Exception as error:  # pragma: no cover - needs a broken CuPy install
        logger.warning("CUDA transport kernel unavailable, using the CPU core: %s", error)
        return False
    return True


def resolve_transport_core(requested, Ne, groove=None):
    """Resolve ``transport_core`` for a run of ``Ne`` electrons.

    ``"auto"`` is the default and the only value that resolves: it takes the CUDA
    core when this process has a CUDA device, the run is ungrooved, and
    ``Ne > CUDA_TRANSPORT_MIN_ELECTRONS``; otherwise the lockstep CPU core. Every
    explicit value is returned unchanged so a caller that names a core still gets
    that core or an error, never a silent substitution.

    ``PYRITE_MC_TRANSPORT_CORE`` overrides the *requested* value for the whole
    process, which is how a run pins the historical CPU core (``=lockstep``)
    without touching call sites -- reproducing a pre-existing result, or
    bisecting a device/host difference.

    Validation: gpu-transport-core
    """

    from ..realization import effective_core_pin, required_core

    required = required_core(requested)
    if required is not None:
        return required
    pinned = effective_core_pin()
    if pinned:
        if pinned not in TRANSPORT_CORES:
            raise ValueError(
                f"PYRITE_MC_TRANSPORT_CORE must be one of {', '.join(TRANSPORT_CORES)}; got {pinned!r}"
            )
        requested = pinned
    if requested not in TRANSPORT_CORES:
        raise ValueError(f"transport_core must be one of {', '.join(TRANSPORT_CORES)}")
    if requested != "auto":
        return requested
    if groove is not None or int(Ne) <= CUDA_TRANSPORT_MIN_ELECTRONS:
        return "lockstep"
    return "cuda" if _cuda_transport_available() else "lockstep"


def split_transport_core(requested: str = "auto", n_histories: int = 0) -> str:
    """Resolve the exact GPU or per-electron CPU core for the copy estimator."""
    from ..realization import effective_core_pin, required_core

    required = required_core(requested)
    selection = required or effective_core_pin() or requested
    if selection == "auto":
        return "cuda" if resolve_transport_core("auto", n_histories) == "cuda" else "per-electron"
    if selection in ("per-electron", "cuda"):
        return selection
    raise ValueError(
        f"detector-cone splitting has no split port for transport_core={selection!r}; "
        "use per-electron or cuda with exact ELSEPA transport"
    )


# Frozen schema only: float64 mid(3) + dir(3) + len + E + t0 = 9, int64 id,
# int16 layer. Wider schemas are costed by :func:`_scratch_row_bytes`.
_SEG_SCRATCH_BYTES = 9 * 8 + 8 + 2
# Per-electron int64 segment count and int8 exit code allocated with each batch.
_ELECTRON_STATUS_BYTES = 8 + 1


# Midpoint flight end state: float64 E_end, t_end; int64 flight, substep; int8 event.
_MIDPOINT_END_BYTES = 8 + 8 + 8 + 8 + 1
# One hard-event pair (float64 value, int16 code); secondary directions are float64(3).
_HARD_PAIR_BYTES = 8 + 2
_SECONDARY_DIR_BYTES = 3 * 8


def _scratch_row_bytes(midpoint=False, inelastic=False, radiative=False, secondaries=None):
    """Bytes of one scratch slot across the enabled schema's columns (#611).

    Mirrors :func:`_alloc_batch_scratch` column for column (tests compare it
    with allocated ``nbytes``): 82 bytes frozen, 125 midpoint with coupled
    photons, plus hard-inelastic and secondary-direction columns when enabled.
    """
    row = _SEG_SCRATCH_BYTES + (_MIDPOINT_END_BYTES if midpoint else 0)
    if inelastic:
        row += _HARD_PAIR_BYTES + (_SECONDARY_DIR_BYTES if secondaries else 0)
    if radiative:
        row += _HARD_PAIR_BYTES
    return row


def _batch_size(cap, config, row_bytes=_SEG_SCRATCH_BYTES):
    """Electrons whose ``(batch, cap)`` scratch grid fits ``scratch_budget_bytes``.

    Always at least one: a single history must run whatever its capacity, so
    the caller reports when even one exceeds the budget (:func:`_warn_over_budget`).
    """
    per_electron = cap * int(row_bytes) + _ELECTRON_STATUS_BYTES
    n = int(config.scratch_budget_bytes // per_electron)
    limit = FULL_HISTORY_MAX_BATCH if config.max_batch is None else int(config.max_batch)
    return max(1, min(n, limit))


def _warn_over_budget(cap, config, row_bytes, warned):
    """Log once per request when one history's scratch exceeds the budget."""
    need = cap * int(row_bytes) + _ELECTRON_STATUS_BYTES
    if warned or need <= int(config.scratch_budget_bytes):
        return warned
    logger.warning(
        "one transport history needs %d scratch bytes (%d slots of %d bytes), above "
        "scratch_budget_bytes=%d; running single-history batches over budget",
        need,
        cap,
        int(row_bytes),
        int(config.scratch_budget_bytes),
    )
    return True


def _capacity_for(seen_max, config):
    """Slots per electron given the largest segment count seen so far.

    Never below ``seen_max`` whatever the headroom, so a replay is always given a
    capacity that fits and the retry loop cannot fail to make progress.
    """
    return max(1, seen_max, int(np.ceil(seen_max * config.capacity_headroom)))


def _batch_electrons(e, cap, Ne, config, row_bytes=_SEG_SCRATCH_BYTES):
    """How many electrons the batch starting at ``e`` covers.

    Non-increasing in ``cap``, which a capacity replay relies on: the retry must
    never need more electrons than the snapshot it restores.
    """
    n = min(_batch_size(cap, config, row_bytes), Ne - e)
    if e == 0 and config.probe_electrons > 0:
        n = min(n, int(config.probe_electrons))
    return n


def _drive_per_electron_batches(
    core,
    core_args,
    xp,
    Ne,
    max_segments,
    energy_model_code,
    d_keys,
    d_pos,
    d_dirs,
    d_E,
    d_clock,
    d_stragg,
    straggling_args,
    out_bufs,
    to_host,
    config,
    keep_on_device,
    inelastic_args=None,
    radiative_args=None,
    secondaries=False,
    on_batch=None,
    split_args=None,
):
    """Run capacity-replayed batches for either exact or LUT transport.

    ``inelastic_args`` (shell soft/hard mode only) is appended to every core
    call, and each batch then also carries the two hard-event row columns.
    ``radiative_args`` (coupled radiative mode, exact cores only) follows it,
    with ``()`` standing in for an absent shell mode, and adds the two
    hard-photon row columns after any hard-inelastic ones. ``secondaries``
    gives the shell mode's secondary-direction column rows (#94); off, that
    column is allocated empty and the core never writes it.

    ``on_batch`` (optional) is called as ``on_batch(electrons_done, Ne)`` once
    per *completed* batch, after its segments are compacted -- a capacity replay
    re-runs a batch without reporting it twice, so ``electrons_done`` strictly
    increases and ends at ``Ne``. It receives host integers the driver already
    holds (no extra device read) and must not touch transport state; its return
    value is ignored. ``None`` reports nothing.
    """
    from ..runner import _nsys_pop, _nsys_push

    midpoint = energy_model_code == 1
    inelastic = inelastic_args is not None
    radiative = radiative_args is not None
    extra_args = _optional_core_args(inelastic_args, radiative_args, split_args)
    owned_columns = getattr(core, "_ferrite_owned_columns", False) is True
    batches = []
    row_bytes = _scratch_row_bytes(midpoint, inelastic, radiative, secondaries)
    warned = False
    cap = max(1, int(config.seg_capacity))
    seen_max = 0
    nseg = 0
    n_back = n_trans = n_side = n_cutoff = n_step_limited = 0
    e = 0
    while e < Ne:
        m = _batch_electrons(e, cap, Ne, config, row_bytes)
        warned = _warn_over_budget(cap, config, row_bytes, warned)
        sl = slice(e, e + m)
        # The core mutates these arrays in place. Counter-addressed streams make
        # restoring this snapshot sufficient for an exact capacity replay.
        snap = _batch_replay_snapshot(xp, d_pos[sl], d_dirs[sl], d_E[sl], d_clock[sl])

        while True:
            _nsys_push("pyrite.transport.scratch")
            scratch = (
                None
                if owned_columns
                else _alloc_batch_scratch(xp, m, cap, midpoint, inelastic, radiative, secondaries)
            )
            seg_count, exit_code = _batch_status_vectors(xp, m)
            _nsys_pop()
            _nsys_push("pyrite.transport.launch")
            compact_columns = core(
                (e, m, cap, d_keys),
                *core_args,
                scratch,
                (seg_count, exit_code),
                straggling_args,
                *extra_args,
            )
            _nsys_pop()

            # CUDA launches asynchronously; this scalar read is the device sync.
            _nsys_push("pyrite.transport.capsync")
            needed = int(seg_count.max())
            _nsys_pop()
            seen_max = max(seen_max, needed)
            if needed <= cap:
                break
            compact_columns = None
            cap = _capacity_for(seen_max, config)
            d_pos[sl], d_dirs[sl], d_E[sl], d_clock[sl] = snap
            m = _batch_electrons(e, cap, Ne, config, row_bytes)
            warned = _warn_over_budget(cap, config, row_bytes, warned)
            sl = slice(e, e + m)
            snap = tuple(a[:m] for a in snap)

        total = int(seg_count.sum())
        if nseg + total > max_segments:
            raise RuntimeError("segment buffer exhausted")
        _nsys_push("pyrite.transport.compact")
        if owned_columns:
            batches.append(compact_columns)
        else:
            _finish_batch_rows(
                xp,
                cap,
                seg_count,
                scratch,
                midpoint,
                batches if keep_on_device else None,
                out_bufs,
                nseg,
                total,
                to_host,
            )
        nseg += total
        _nsys_pop()

        _nsys_push("pyrite.transport.exitcodes")
        back, transmitted, side, cutoff, step_limited = _batch_exit_counts(xp, exit_code)
        n_back += back
        n_trans += transmitted
        n_side += side
        n_cutoff += cutoff
        n_step_limited += step_limited
        _nsys_pop()
        e += m
        if seen_max > 0:
            cap = _capacity_for(seen_max, config)
        if on_batch is not None:
            on_batch(e, Ne)

    joined = None
    if owned_columns or keep_on_device:
        _nsys_push("pyrite.transport.join")
        if owned_columns and batches:
            joined = _join_owned_host_columns(batches)
        else:
            empty = _alloc_batch_scratch(xp, 0, 1, midpoint, inelastic, radiative, secondaries)
            joined = tuple(
                xp.concatenate([b[i] for b in batches]) if batches else empty[i]
                for i in range(len(out_bufs))
            )
        _nsys_pop()

    return nseg, n_back, n_trans, n_side, n_cutoff, n_step_limited, joined, to_host(d_stragg)


def _finish_batch_rows(
    xp, cap, seg_count, scratch, midpoint, batches, out_bufs, nseg, total, to_host
):
    """Compact dense scratch into retained device batches or host output."""
    keep = _batch_compaction_mask(xp, cap, seg_count)
    m = seg_count.size
    s_dir, s_mid, s_len, s_E, s_t0, s_id, s_lay = scratch[:7]
    slots = (
        s_dir.reshape(m, cap, 3),
        s_mid.reshape(m, cap, 3),
        s_len.reshape(m, cap),
        s_E.reshape(m, cap),
        s_t0.reshape(m, cap),
        s_id.reshape(m, cap),
        s_lay.reshape(m, cap),
    )
    if midpoint:
        # An empty column (secondary directions when off) stays empty.
        slots += tuple(
            a.reshape((m, cap) + a.shape[1:]) if a.shape[0] else None for a in scratch[7:]
        )
    if batches is not None:
        batches.append(
            tuple(a[keep] if a is not None else b for a, b in zip(slots, scratch, strict=False))
        )
    else:
        _download_compacted_batch(xp, out_bufs, slots, keep, nseg, total, to_host)


def _join_owned_host_columns(batches):
    """Adopt one complete batch or assemble multiple batches in history order."""
    if len(batches) == 1:
        return batches[0]
    size = sum(column.nbytes for batch in batches for column in batch)
    phase = "join Ferrite owned transport columns"
    admit_host_allocation(size, phase)
    with reserve_or_raise(phase), host_array_claims(size, phase) as track:
        return tuple(track(np.concatenate(columns)) for columns in zip(*batches, strict=True))


def _check_continuation_support(xp):
    """Reject continuation outside its tested exact-CUDA contract (#789, #797)."""
    if xp is np:
        raise NotImplementedError("transport continuation requires the exact CUDA core")


def _run_per_electron_transport_lut(
    core,
    xp,
    Ne,
    seed,
    max_steps,
    max_segments,
    n_layers,
    internal_bounds,
    elastic_model_code,
    energy_model_code,
    max_dE_frac,
    z_total,
    finite_footprint,
    width_ang,
    height_ang,
    alive,
    clock,
    pos,
    dirs,
    E_cut_by_electrons,
    L_nel,
    L_top,
    L_bot,
    lut,
    E_keV,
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
    stragg_layer_tables,
    straggle_on,
    stragg_dE,
    config=DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG,
    keep_on_device=False,
    inelastic=None,
    keys=None,
    on_batch=None,
):
    """Drive the CPU/CUDA LUT per-electron core with capacity replay.

    ``stragg_layer_tables`` is the ``(L_Js, L_Zs, L_ks, L_coeffs, L_E_cross)``
    padded per-element tables (slice D straggling; see
    :func:`_transport_core_ungrooved_perelectron_lut`), ``straggle_on`` gates
    it, and ``stragg_dE`` is the Ne-sized per-electron accumulator the core
    writes into -- downloaded once at the end like the compacted segments,
    since it lives outside the capacity-replay scratch/compaction path.
    """
    if config.continuation is not None:
        raise NotImplementedError("transport continuation does not support the transport LUT")
    on_device = xp is not np
    to_dev = xp.asarray if on_device else (lambda a: a)
    to_host = xp.asnumpy if on_device else (lambda a: a)

    from ..runner import _nsys_pop, _nsys_push

    _nsys_push("pyrite.transport.upload")
    d_keys = to_dev(stream_keys(seed, Ne) if keys is None else keys)
    d_alive = to_dev(alive)
    d_clock = to_dev(clock)
    d_pos = to_dev(pos)
    d_dirs = to_dev(dirs)
    d_E = to_dev(E_keV)
    d_E_cut = to_dev(E_cut_by_electrons)
    d_bounds = to_dev(internal_bounds)
    d_nel = to_dev(L_nel)
    d_top = to_dev(L_top)
    d_bot = to_dev(L_bot)
    d_total_rate = to_dev(lut.total_rate)
    d_dEds = to_dev(lut.dEds)
    d_inv_beta = to_dev(lut.inv_beta)
    d_cdf = to_dev(lut.cdf)
    d_alpha = to_dev(lut.alpha)
    d_stragg_layers = tuple(to_dev(a) for a in stragg_layer_tables)
    d_stragg = to_dev(stragg_dE)
    _nsys_pop()

    # Grouped kernel argument tuples (issue #66), built once and passed through;
    # the core never constructs them. ``scratch`` IS the segments tuple.
    control = (max_steps, max_segments, elastic_model_code, energy_model_code, max_dE_frac)
    geometry = (
        n_layers,
        d_bounds,
        z_total,
        finite_footprint,
        width_ang,
        height_ang,
        d_nel,
        d_top,
        d_bot,
    )
    lut_args = (
        lut.log_E_min,
        lut.inv_dlogE,
        lut.n_energy,
        d_total_rate,
        d_dEds,
        d_inv_beta,
        d_cdf,
        d_alpha,
    )
    state = (d_alive, d_clock, d_pos, d_dirs, d_E, d_E_cut)
    straggling_args = (straggle_on, d_stragg)

    out_bufs = (seg_dir, seg_mid, seg_len, seg_E, seg_t0, seg_id, seg_lay)
    if energy_model_code == 1:
        out_bufs += (seg_E_end, seg_t_end, seg_flight, seg_substep, seg_event)
    inelastic_args = None
    if inelastic is not None:
        # ``inelastic`` is ``(core_args, seg_hard_W, seg_hard_channel,
        # seg_hard_secondary_dir, secondaries_on)``.
        inelastic_args = tuple(to_dev(a) if isinstance(a, np.ndarray) else a for a in inelastic[0])
        out_bufs += inelastic[1:4]
    core_args = (control, geometry, lut_args, d_stragg_layers, state)
    return _drive_per_electron_batches(
        core,
        core_args,
        xp,
        Ne,
        max_segments,
        energy_model_code,
        d_keys,
        d_pos,
        d_dirs,
        d_E,
        d_clock,
        d_stragg,
        straggling_args,
        out_bufs,
        to_host,
        config,
        keep_on_device,
        inelastic_args,
        secondaries=None if inelastic is None else bool(inelastic[4]),
        on_batch=on_batch,
    )


def _run_per_electron_transport(
    core,
    xp,
    Ne,
    seed,
    max_steps,
    max_segments,
    n_layers,
    internal_bounds,
    elastic_model_code,
    energy_model_code,
    max_dE_frac,
    z_total,
    finite_footprint,
    width_ang,
    height_ang,
    alive,
    clock,
    pos,
    dirs,
    E_cut_by_electrons,
    layer_tables,
    L_top,
    L_bot,
    mott,
    E_keV,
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
    straggle_on,
    stragg_dE,
    config=DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG,
    keep_on_device=False,
    inelastic=None,
    radiative=None,
    keys=None,
    on_batch=None,
    split_args=None,
):
    """Drive ``core`` over electron batches and compact the result.

    ``straggle_on``/``stragg_dE`` are slice D's straggling gate and Ne-sized
    per-electron accumulator; see the LUT driver's docstring
    (:func:`_run_per_electron_transport_lut`) for why it is downloaded
    separately from the compacted segments.

    ``core`` is either :func:`_transport_core_ungrooved_perelectron` or the CUDA
    kernel launcher; ``xp`` is the matching array module. The two share this
    driver so batching, capacity growth, and compaction cannot drift apart.

    Output is electron-major and step-minor, which is a pure function of the
    electron index rather than of execution order, so a run is reproducible
    across batch sizes and (on CUDA) launch geometries. That addressing is also
    what lets the first batch be a short capacity probe: its segments land in the
    same slots they would have anyway, so measuring costs only the electrons it
    transports.

    Per-electron state and the material tables are moved to the device once and
    stay there; only the compacted segments of each batch cross the bus.

    ``keep_on_device`` removes even that crossing. The compacted batches are
    held in ``xp``'s own memory and joined with one ``concatenate``, which is
    returned as an eighth value for the caller to hand out in place of its
    ``seg_*`` buffers (those are then not allocated at all). Joining is what
    sizes the output, because the segment total is not known until the last
    batch has run; it costs one device-to-device pass over the payload -- against
    the pageable host copy it replaces, that is roughly two orders of magnitude
    of bandwidth -- and holds both copies of the payload while it runs.

    Returns ``(nseg, n_back, n_trans, n_side, n_cutoff, n_step_limited, joined,
    stragg_dE)``, where ``joined`` is ``None`` unless ``keep_on_device`` and
    ``stragg_dE`` is all-zero unless ``straggle_on``.

    ``on_batch``: optional per-completed-batch progress hook; see
    :func:`_drive_per_electron_batches`.
    """
    on_device = xp is not np
    to_dev = xp.asarray if on_device else (lambda a: a)
    to_host = xp.asnumpy if on_device else (lambda a: a)

    # NVTX sub-ranges splitting this driver into upload / per-batch launch /
    # capacity sync / compaction / join, so a capture attributes the transport
    # phase instead of leaving it in the unlabelled host remainder. Lazy import:
    # runner imports this module, so a top-level import would be circular.
    from ..runner import _nsys_pop, _nsys_push

    _nsys_push("pyrite.transport.upload")
    d_keys = to_dev(stream_keys(seed, Ne) if keys is None else keys)
    d_alive = to_dev(alive)
    d_clock = to_dev(clock)
    d_pos = to_dev(pos)
    d_dirs = to_dev(dirs)
    d_E = to_dev(E_keV)
    d_E_cut = to_dev(E_cut_by_electrons)
    d_bounds = to_dev(internal_bounds)
    d_top = to_dev(L_top)
    d_bot = to_dev(L_bot)
    d_layers = tuple(to_dev(a) if isinstance(a, np.ndarray) else a for a in layer_tables)
    d_mott = tuple(to_dev(a) for a in mott)
    d_stragg = to_dev(stragg_dE)
    _nsys_pop()

    # Grouped kernel argument tuples (issue #66), built once and passed through;
    # the core never constructs them. ``scratch`` IS the segments tuple.
    control = (max_steps, max_segments, elastic_model_code, energy_model_code, max_dE_frac)
    geometry = (
        n_layers,
        d_bounds,
        z_total,
        finite_footprint,
        width_ang,
        height_ang,
        d_layers[11],
        d_top,
        d_bot,
    )
    d_materials = d_layers[:11] + d_layers[12:]
    state = (d_alive, d_clock, d_pos, d_dirs, d_E, d_E_cut)
    straggling_args = (straggle_on, d_stragg)

    out_bufs = (seg_dir, seg_mid, seg_len, seg_E, seg_t0, seg_id, seg_lay)
    if energy_model_code == 1:
        out_bufs += (seg_E_end, seg_t_end, seg_flight, seg_substep, seg_event)
    inelastic_args = None
    if inelastic is not None:
        # ``inelastic`` is ``(core_args, seg_hard_W, seg_hard_channel,
        # seg_hard_secondary_dir, secondaries_on)``.
        inelastic_args = tuple(to_dev(a) if isinstance(a, np.ndarray) else a for a in inelastic[0])
        out_bufs += inelastic[1:4]
    radiative_args = None
    if radiative is not None:
        # ``radiative`` is ``(core_args, seg_rad_k_eV, seg_rad_Z)``.
        radiative_args = tuple(to_dev(a) if isinstance(a, np.ndarray) else a for a in radiative[0])
        out_bufs += radiative[1:]
    core_args = (control, geometry, d_materials, d_mott, state)
    core = _accounted_thread_core(
        core, core_args, inelastic_args, radiative_args, split_args, on_device, config.continuation
    )
    if config.continuation is not None:
        _check_continuation_support(xp)
        midpoint = energy_model_code == 1
        secondaries = None if inelastic is None else bool(inelastic[4])

        def alloc_rows(rows):
            return _alloc_batch_scratch(
                xp,
                rows,
                1,
                midpoint,
                inelastic is not None,
                radiative_args is not None,
                secondaries,
            )

        extra = _optional_core_args(inelastic_args, radiative_args, split_args)
        return _drive_continuation_rounds(
            core,
            core_args,
            xp,
            Ne,
            max_segments,
            d_keys,
            d_stragg,
            straggling_args,
            extra,
            alloc_rows,
            out_bufs,
            to_host,
            config,
            keep_on_device,
            on_batch=on_batch,
        )
    return _drive_per_electron_batches(
        core,
        core_args,
        xp,
        Ne,
        max_segments,
        energy_model_code,
        d_keys,
        d_pos,
        d_dirs,
        d_E,
        d_clock,
        d_stragg,
        straggling_args,
        out_bufs,
        to_host,
        config,
        keep_on_device,
        inelastic_args,
        radiative_args,
        secondaries=None if inelastic is None else bool(inelastic[4]),
        on_batch=on_batch,
        split_args=split_args,
    )


def _accounted_thread_core(
    core, core_args, inelastic_args, radiative_args, split_args, on_device, continuation
):
    if not cpu_transport_worker_active():
        return core
    reservation = active_transport_reservation()
    if reservation is None:
        raise ReservationInvariantError("native transport launch needs a task reservation")
    if (
        on_device
        or split_args is not None
        or continuation is not None
        or not inelastic_args
        or not radiative_args
    ):
        raise ReservationInvariantError("thread transport requires the accounted native core")
    if getattr(core, "_ferrite_owned_columns", False) is True:
        # The owned binding charges its native scratch and its retained columns.
        return core
    _, geometry, _, mott, _ = core_args
    mott_has_table, rad_Z = mott[0], radiative_args[4]
    fixed = 8 * (geometry[0] + mott_has_table.shape[1] + 2 * rad_Z.shape[1])

    def launch(run, *args):
        # The exact shell + radiative core sizes its per-electron vectors to the
        # launch, ``run[1]``. Charge its array data on every launch and replay.
        with reservation.temporary(76 * run[1] + fixed, "native transport launch"):
            return core(run, *args)

    return launch


def _optional_core_args(inelastic_args, radiative_args, split_args):
    """Trailing core arguments, with ``()`` for a shell mode absent before another.

    ``split_args`` is the third: detector-cone splitting (#203), whose buffers are
    indexed by global electron and reset per electron, so a capacity replay
    rewrites them, or mixed elastic transport (#894).
    """
    inelastic = () if inelastic_args is None else inelastic_args
    if split_args is not None:
        return (inelastic, radiative_args, split_args)
    if radiative_args is not None:
        return (inelastic, radiative_args)
    return () if inelastic_args is None else (inelastic_args,)


def _batch_replay_snapshot(xp, *arrays):
    """Preclaim the complete replay state; sliced snapshots retain their bases."""
    if xp is not np or not transport_reservation_active():
        return tuple(a.copy() for a in arrays)
    size = sum(int(a.nbytes) for a in arrays)
    with host_array_claims(size, "transport batch replay snapshot") as track:
        return tuple(track(a.copy()) for a in arrays)


def _batch_status_vectors(xp, m):
    """Charge the count and exit vectors, including overlapping capacity retries."""
    if xp is not np or not transport_reservation_active():
        return xp.zeros(m, dtype=xp.int64), xp.zeros(m, dtype=xp.int8)
    with host_array_claims(9 * m, "transport batch status") as track:
        return track(np.zeros(m, dtype=np.int64)), track(np.zeros(m, dtype=np.int8))


def _batch_compaction_mask(xp, cap, seg_count):
    """Account for the broadcast axis and the owning boolean mask separately."""
    if xp is not np or not transport_reservation_active():
        return xp.arange(cap)[None, :] < seg_count[:, None]
    with host_array_claims(cap * np.dtype(np.intp).itemsize, "transport compaction axis") as track:
        axis = track(np.arange(cap, dtype=np.intp))
    with host_array_claims(cap * int(seg_count.size), "transport compaction mask") as track:
        return track(axis[None, :] < seg_count[:, None])


def _batch_exit_counts(xp, exit_code):
    """Reuse one admitted host comparison mask for the batch's exit classes."""
    codes = (
        EXIT_BACKSCATTERED,
        EXIT_TRANSMITTED,
        EXIT_SIDE,
        EXIT_CUTOFF_STOPPED,
        EXIT_STEP_LIMITED,
    )
    if xp is not np or not transport_reservation_active():
        return tuple(int((exit_code == code).sum()) for code in codes)

    with host_array_claims(int(exit_code.size), "transport exit count mask") as track:
        mask = track(np.empty(exit_code.shape, dtype=bool))
        counts = []
        for code in codes:
            np.equal(exit_code, code, out=mask)
            counts.append(int(mask.sum()))
        return tuple(counts)


def _download_compacted_batch(xp, out_bufs, slots, keep, nseg, total, to_host):
    """Admit the destination and copy enabled compacted columns to host."""
    admit_batch_download(out_bufs, slots, nseg, total)
    dst = slice(nseg, nseg + total)
    if xp is np and transport_reservation_active():
        _copy_compacted_host_columns(out_bufs, dst, slots, keep, total)
        return
    for buf, a in zip(out_bufs, slots, strict=True):
        if a is not None:
            buf[dst] = to_host(a[keep])


def _copy_compacted_host_columns(out_bufs, dst, slots, keep, total):
    """Preclaim all enabled compacted columns with one fresh ledger sample.

    Copies remain sequential. The full byte sum is a conservative commitment
    for this short group, even if a failed write retains an earlier column.
    Register each owning gather before the destination write can raise.
    """
    size = sum(
        total * rows.dtype.itemsize * int(np.prod(rows.shape[2:]))
        for rows in slots
        if rows is not None
    )
    with host_array_claims(size, "transport compacted host columns") as track:
        for buf, rows in zip(out_bufs, slots, strict=True):
            if rows is not None:
                buf[dst] = track(rows[keep])


def _alloc_batch_scratch(xp, m, cap, midpoint, inelastic, radiative, secondaries=None):
    """Every scratch column of the enabled schema, in core argument order."""
    if xp is not np or not transport_reservation_active():
        return _scratch_columns(xp, m, cap, midpoint, inelastic, radiative, secondaries)
    size = m * cap * _scratch_row_bytes(midpoint, inelastic, radiative, secondaries)
    with host_array_claims(size, "per-electron host batch scratch") as track:

        def empty(shape, dtype):
            return track(np.empty(shape, dtype=dtype))

        return _scratch_columns(xp, m, cap, midpoint, inelastic, radiative, secondaries, empty)


def _scratch_columns(xp, m, cap, midpoint, inelastic, radiative, secondaries, empty=None):
    scratch = _alloc_scratch(xp, m, cap, midpoint, empty=empty)
    if inelastic:
        scratch += _alloc_hard_scratch(xp, m, cap, secondaries, empty=empty)
    if radiative:
        scratch += _alloc_hard_scratch(xp, m, cap, empty=empty)
    return scratch


def _alloc_hard_scratch(xp, m, cap, secondaries=None, *, empty=None):
    """Hard-event row columns (float64 value, int16 code) for one batch.

    The shell soft/hard and coupled radiative modes each append one pair. Both
    modes require the midpoint schema, so these are full-width slot buffers
    after :func:`_alloc_scratch`'s twelve. The shell mode (``secondaries`` not
    None) adds the ``(n, 3)`` secondary-direction column, with zero rows unless
    secondaries are transported.
    """
    if empty is None:
        empty = xp.empty
    n = m * cap
    out = (empty(n, dtype=xp.float64), empty(n, dtype=xp.int16))
    if secondaries is not None:
        out += (empty((n if secondaries else 0, 3), dtype=xp.float64),)
    return out


def _alloc_scratch(xp, m, cap, midpoint=False, *, empty=None):
    """Slot buffers for one batch, in the segment field order.

    The five flight end-state/identity/event buffers exist only under the
    midpoint rule; frozen runs allocate them at length zero so the core
    signature stays fixed while the frozen row schema stays exactly seven fields
    wide.
    """
    if empty is None:
        empty = xp.empty
    n = m * cap
    n_end = n if midpoint else 0
    return (
        empty((n, 3), dtype=xp.float64),
        empty((n, 3), dtype=xp.float64),
        empty(n, dtype=xp.float64),
        empty(n, dtype=xp.float64),
        empty(n, dtype=xp.float64),
        empty(n, dtype=xp.int64),
        empty(n, dtype=xp.int16),
        empty(n_end, dtype=xp.float64),
        empty(n_end, dtype=xp.float64),
        empty(n_end, dtype=xp.int64),
        empty(n_end, dtype=xp.int64),
        empty(n_end, dtype=xp.int8),
    )
