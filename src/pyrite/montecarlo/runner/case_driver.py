"""Per-case orchestration: transport phase, spectrum phase, and reline mirrors.

``run_case`` and ``run_case_directions`` drive one case through ``_transport_case`` (CPU/CUDA
trajectories) and ``_spectrum_case`` (lines, characteristic, bremsstrahlung).
``runner/__init__.py`` re-exports every name here and keeps ``__module__`` on the package so
pickled references stay ``pyrite.montecarlo.runner.<name>``.

Patch seam: a test that replaces a name this module imports or defines
(``simulate_trajectories``, ``_spectrum_case_impl``, ...) patches
``pyrite.montecarlo.runner.case_driver``. The names ``_TIMING``, ``_is_gpu_oom``,
``_nsys_range``, ``_case_transport_core`` and ``_transport_case`` are also read through the
package by sibling runner modules and external callers, so this module reads them late as
``_pkg.<name>`` and their patch target stays ``pyrite.montecarlo.runner``.

Validation: blazed-groove-geometry
Validation: surface-hkl-orientation
"""

import sys
from collections.abc import Mapping
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from ..._backend import BACKEND
from ..._device_access import guard_runner_entry, guard_scoring_entry
from ..._math_mode import with_case_math_mode
from ..._physics_fallback import collect_physics_fallbacks
from ..case import (
    AxialAdmissionError as AxialAdmissionError,
)
from ..case import (
    Case,
    admit_axial_channeling,
    refuse_axial_directions,
)
from ..progress_spans import tracked
from ..realization import with_realization
from ..spectrum import _segments_in_layer, _segments_on_device, mc_cxr_spectrum
from ..spectrum.coherent_population import physical_bunch_electrons
from ..spectrum.cxr import _setup as _cxr_setup
from ..spectrum.cxr._coverage import collect_line_data_coverage
from ..spectrum.cxr._temporal import case_temporal_profiles, temporal_outputs
from ..trajectories import TrajectoryCapture
from ..transport import TransportLUTConfig
from ..transport import _simulate_trajectories as simulate_trajectories
from . import _TRANSPORT_PROGRESS
from . import adaptive as _adaptive
from ._case_geometry import _case_geometry
from .bandwidth_fallback import spectrum_with_bandwidth_fallback
from .block_transport import guard_transport_phase, transport_case_blocks
from .case_tables import (
    _case_elastic_kwargs,
    _case_inelastic_kwargs,
    _case_radiative_kwargs,
    _case_stopping_tables,
)
from .chunking import _RESOURCE_POLICY
from .cutoffs import electron_cutoffs
from .cxr_grid import check_cxr_truncation, cxr_truncation_audit, resolve_cxr_grid
from .cxr_grid import coherent_flat_omission_limit as _coherent_flat_omission_limit
from .cxr_grid import longitudinal_rms_fs as _longitudinal_rms_fs
from .directions import directional_outputs, validated_directions
from .electron_blocks import (
    MAX_ELECTRON_BLOCKS,
    device_headroom_bytes,
    electron_block_count,
    iter_electron_blocks,
    restore_audit,
    snapshot_audit,
)
from .emission import optional_line_components
from .fallbacks import spectrum_fallbacks
from .oom import _maybe_free_pool, _SpectrumPhaseOOM
from .planar_zone_lines import planar_zone_line_parts
from .recovery import RECOVERY_KEYS, _spectrum_with_recovery, transport_with_recovery
from .shard_scoring import route_shard_sum
from .stage_chunks import _resolve_spec_chunk, _stage_counters
from .step_budget import retry_step_budget
from .timing import _TimingMode, allocator_pool_metrics, phase_clock
from .transport_options import (
    _beam_kwargs,
    _check_opt_in_transport,
    _resident_transport,
    _spectrum_stage_done,
    _spectrum_stage_start,
    _zone_transport,
    report_transport_finished,
    tuned_transport_kwargs,
)

# Late-bound owner of process-wide state shared with sibling runner modules.
from .. import runner as _pkg  # isort: skip


@guard_runner_entry
@with_case_math_mode
@with_realization
@route_shard_sum
def run_case(
    case: Case | Mapping[str, Any],
    record_timing: bool | _TimingMode = False,
    keep_segments_on_device: bool = False,
    transport_core: str = "auto",
    trajectory_capture: TrajectoryCapture | None = None,
    observation_directions=None,
) -> dict[str, Any]:
    """Run transport, line emission, and bremsstrahlung for one case.

    :class:`~pyrite.montecarlo.case.Case` owns schema and units; mappings retain compatibility.

    Automatic cores follow electron count and backend; marked realizations pin
    CPU transport and scoring. Resident CUDA segments avoid host transfers for
    same-process spectra; allocation failures download to admitted host memory.
    Spectrum failures retry smaller chunks on the same trajectories; only
    automatic backend selection may fall back to CPU scoring.

    Parameters
    ----------
    case
        Validated typed case; a mapping remains accepted for compatibility.
    record_timing
        Include internal transport and spectrum timing metrics.
    keep_segments_on_device
        Keep CUDA transport segments on-device for same-process spectra.
    transport_core
        ``"auto"``, ``"lockstep"``, ``"per-electron"``, or ``"cuda"``.
    trajectory_capture
        Opt-in writer of this case's transport result; ``None`` (default)
        writes nothing. Capture never changes transport draws or spectra.
    observation_directions
        Optional ``(N, 3)`` sample-frame unit vectors of a physical detector.
        When given, the output also carries ``"directional"``: spectra at every
        direction from the same transport (see :func:`run_case_directions`).
        The scalar arrays are unchanged by it.

    Returns
    -------
    dict
        Line and bremsstrahlung arrays and grids, transport fractions, segment
        count, resolved crystal, incident energy, and optional timing metrics.
    """
    if case.get("cxr_stokes"):
        from .emission_adapters import cxr_stokes_requested

        cxr_stokes_requested(case)
    _adaptive.validate_directions(case, observation_directions)
    if observation_directions is not None:
        refuse_axial_directions(case)
    transport = _pkg._transport_case(
        case,
        record_timing,
        transport_core=transport_core,
        keep_segments_on_device=keep_segments_on_device,
        trajectory_capture=trajectory_capture,
    )
    out = _spectrum_with_recovery(case, transport, record_timing)
    if case.get("channeling") is not None:  # zone diagnostics (#506), not persisted
        out["channeling"] = transport["segs"]["channeling"]
    if observation_directions is not None:
        out["directional"] = _directional_outputs(case, transport, observation_directions)
    return out


def _directional_outputs(case, transport, n_hats, spectrum=None) -> dict[str, Any]:
    """Evaluate observation directions on one transport; see :mod:`.directions`."""
    return directional_outputs(
        case, transport, n_hats, _spectrum_with_recovery if spectrum is None else spectrum
    )


@guard_runner_entry
@with_case_math_mode
@with_realization
def run_case_directions(
    case: Case | Mapping[str, Any],
    n_hats,
    *,
    transport_core: str = "auto",
) -> dict[str, Any]:
    """Evaluate spectra at multiple sample-frame directions after one transport.

    Returned ``spec_by_direction`` and ``brem_wide_by_direction`` have leading
    direction dimension. ``spec_coherent_by_direction`` is present when the
    case requests coherent emission. Every direction consumes the same
    transported electron segments; this function never places downstream
    photon geometry in the electron navigator.
    """
    _adaptive.validate_directions(case, n_hats)
    refuse_axial_directions(case)
    directions = validated_directions(n_hats)
    transport = _pkg._transport_case(
        case,
        transport_core=transport_core,
        keep_segments_on_device=True,
    )
    return _directional_outputs(case, transport, directions)


@guard_transport_phase
@with_case_math_mode
@with_realization
def _transport_case(
    case,
    record_timing=False,
    transport_core="auto",
    keep_segments_on_device=False,
    trajectory_capture=None,
    block_electrons=None,
    block_monitor=None,
    block_consumer=None,
    engine_options=None,
):
    """Transport phase of run_case: the line + brem trajectories. Returns the
    segments + geometry + grids the spectrum phase consumes.

    Runs on the CPU (pure numpy/numba) unless the case resolves to the CUDA core
    -- see :func:`_case_transport_core`. run_cases farms the CPU core out to a
    worker pool so the transport of upcoming cases overlaps the GPU work on the
    current one; it pins ``transport_core="lockstep"`` when it does, because a
    pool of worker processes must not each open a CUDA context on the one device
    this process is already driving.

    keep_segments_on_device: see :func:`run_case`. Requested only where transport
    and spectrum share a process.

    trajectory_capture: optional ``TrajectoryCapture``; writes the result here,
    in whichever process transported it, before the spectrum phase sees it.

    block_electrons: internal (#361). Transport ``[0, max(Ne, Ne_brem))`` in
    blocks up to this size. Lockstep boundaries align to its canonical RNG
    blocks. The joined segments equal the single-call run bit for bit (see
    :mod:`.block_transport`). ``None`` keeps the single call.

    block_monitor: internal (#361, #366), with ``block_electrons`` and equal
    requested maxima ``Ne == Ne_brem``. Hooks may stop transport early and
    freeze brem at a prefix (:mod:`.independent`); the case then continues as
    the fixed-count case at the realized pair, including cutoffs and grids.

    block_consumer: internal (#611), with ``block_electrons``. Each globalized
    block goes to ``block_consumer(block)`` and is released; ``segs`` then
    holds only the additive transport counts. Used by
    :func:`.streamed_scoring.run_case_streamed`. With a monitor (or an
    adaptive case, which owns its blocks) the run is measure-only (#1280).

    engine_options: internal (#1162). Read-only engine keywords that consume no
    random draws (``collect_diagnostics``), forwarded to every transport call.

    Validation: grazing-beam-projection
    """
    from .emission_adapters import select_emission

    # Resolve data-only selectors in this process before transport/capture. A
    # worker reconstructs adapters locally; no callable or device state travels
    # in the case payload.
    split_kw = _check_opt_in_transport(
        case,
        trajectory_capture,
        block_electrons,
        transport_core=transport_core,
        block_monitor=block_monitor,
        block_consumer=block_consumer,
    )
    select_emission(case)
    if case.get("adaptive_precision") is not None:
        # Precision probes score intermediate batches before the final spectrum.
        # Enforce admission there too; final rows are measured independently.
        with collect_physics_fallbacks(allow=case.get("allow_physics_fallback", False)):
            return _adaptive.transport_requested_precision(
                case,
                record_timing,
                transport_core=transport_core,
                keep_segments_on_device=keep_segments_on_device,
                trajectory_capture=trajectory_capture,
                block_electrons=block_electrons,
                block_monitor=block_monitor,
                block_consumer=block_consumer,
            )
    timed = _pkg._TIMING or record_timing
    t0 = perf_counter() if timed else 0.0
    _, _, beam, n_hat, groove = _case_geometry(case)
    tilt_polar_rad = np.deg2rad(case.get("tilt_deg", 0.0))
    tilt_azim_rad = np.deg2rad(case.get("tilt_azim_deg", 0.0))
    # film-on-substrate stack drives multilayer transport too (substrate
    # backscatter / substrate brem); None -> single-material slab (unchanged).
    layers = case.get("abs_layers")
    beam_kw = _beam_kwargs(case)

    Ne = case["Ne"]
    Ne_brem = case["Ne_brem"]
    Ne_transport = max(Ne, Ne_brem)

    E_cut_lines = case.get("E_cut_lines_keV", 5.0)
    # Blocked transport (adaptive cases sized by max_histories #1452, history
    # shards #1961) slices per block: keep the cutoffs as runs, not N doubles.
    E_cut_by_electrons = electron_cutoffs(case, piecewise=block_electrons is not None)

    core = _pkg._case_transport_core(case, transport_core)
    core, zone_transport = _zone_transport(case, core)
    if core == "cuda":
        # Cap the pool before transport allocates (#1303), at a ceiling above
        # the spectrum budget so the resident join fits (#1315).
        _pkg._ensure_transport_pool_limit()
    from .block_transport import block_transport_core

    channeling = zone_transport is not None
    core = block_transport_core(case, transport_core, core, block_electrons, block_monitor)
    resident = keep_segments_on_device and _resident_transport(case, core, channeling)
    straggling = bool(case.get("straggling", False))
    # The CUDA LUT kernel has no shell soft/hard mode, so production shell runs
    # select the exact CUDA kernel rather than failing. Direct
    # simulate_trajectories calls retain the fail-closed CUDA-LUT guard as a
    # lower-level contract.
    exact_only = case.get("inelastic_model") is not None
    transport_lut_config = (
        TransportLUTConfig(enabled=False) if core == "cuda" and exact_only else None
    )
    stopping_tables = _case_stopping_tables(case)

    def _transport(keep):
        return retry_step_budget(_simulate, keep)

    # Passed only when a caller asked, so progress-free calls keep their shape.
    transport_progress = _TRANSPORT_PROGRESS.get()
    progress_kw = {} if transport_progress is None else {"transport_progress": transport_progress}
    schedule_kw = {**tuned_transport_kwargs(), **split_kw}  # KernelTuning (#776), split

    if block_electrons is not None and "gdf_source" in case:
        raise ValueError("electron blocks do not support GDF beams")
    if block_monitor is not None and (block_electrons is None or Ne != Ne_brem):
        raise ValueError("a block monitor needs electron blocks and Ne == Ne_brem")

    def _simulate(keep, max_steps, start=0, stop=Ne_transport, block_kw=None, cut=None):
        # A block overrides progress and withholds the bunch (see below).
        call_kw = {
            **beam_kw,
            **progress_kw,
            **schedule_kw,
            **(engine_options or {}),
            **({} if block_kw is None else block_kw),
        }
        if block_monitor is not None:
            brem_stop = getattr(block_monitor, "brem_count", None)
            if brem_stop is not None and start >= brem_stop:
                cut = np.full(stop - start, E_cut_lines, dtype=np.float64)
        return simulate_trajectories(
            case["E0_keV"],
            stop - start,
            case["thickness_ang"],
            E_cut_by_electrons=E_cut_by_electrons[start:stop] if cut is None else cut,
            composition=case["composition"],
            seed=case["seed"],
            beam_dir=beam,
            layers=layers,
            crystal_width_mm=case.get("crystal_width_mm"),
            crystal_height_mm=case.get("crystal_height_mm"),
            tilt_polar_rad=tilt_polar_rad,
            tilt_azim_rad=tilt_azim_rad,
            groove=groove,
            transport_core=core,
            keep_segments_on_device=keep,
            max_steps=max_steps,
            energy_model=case.get("energy_model", "frozen"),
            max_dE_frac=case.get("max_dE_frac", 0.0),
            straggling=straggling,
            stopping_tables=stopping_tables,
            **_case_inelastic_kwargs(case),
            **_case_elastic_kwargs(case),
            **_case_radiative_kwargs(case),
            **(
                {"transport_lut_config": transport_lut_config}
                if transport_lut_config is not None
                else {}
            ),
            **call_kw,
        )

    transport = _transport
    if channeling:
        transport = partial(
            zone_transport,
            case,
            simulate=_simulate,
            E_cut_by_electrons=E_cut_by_electrons,
            beam_dir=beam,
            beam_kw=beam_kw,
            tilt_polar_rad=tilt_polar_rad,
            tilt_azim_rad=tilt_azim_rad,
            stopping_tables=stopping_tables,
        )
    if block_electrons is not None:
        transport = partial(
            transport_case_blocks,
            simulate=_simulate,
            case=case,
            E_cut_by_electrons=E_cut_by_electrons,
            block_electrons=block_electrons,
            lockstep=core == "lockstep",
            beam_kw=beam_kw,
            progress=transport_progress,
            monitor=block_monitor,
            consume=block_consumer,
        )

    segs_all, transport_recovery = transport_with_recovery(
        transport, resident, blockwise=block_consumer is not None
    )
    if block_monitor is not None:
        # From here on this is the fixed-count case at the realized pair.
        Ne = Ne_transport = int(segs_all["Ne"])
        Ne_brem = getattr(block_monitor, "brem_count", None) or Ne
        case = {**case, "Ne": Ne, "Ne_brem": Ne_brem}
        # Line cutoffs past the brem prefix: the realized pair's own runs.
        E_cut_by_electrons = electron_cutoffs(case, piecewise=True)

    report_transport_finished(transport_progress, Ne_transport)

    # Line resolution needs the transport distribution, so it is chosen after
    # the case's own trajectories exist and before the spectrum phase. No second
    # Monte Carlo job is started for either path; see runner/line_grid.py.
    # A block consumer keeps the rows, so live streaming resolves its own grid
    # (runner/streamed_line_grid.py).
    spectrum_inputs = case_spectrum_inputs(
        case, segs_all, Ne, Ne_brem, resolve_grid=block_consumer is None
    )
    if trajectory_capture is not None:
        from ..._physics_provenance import resolved_physics_view
        from .case_tables import case_table_markers

        # Read-only snapshot of exactly what the spectrum phase consumes, so a
        # later spectrum_from_artifact replays it without re-transporting.
        _spectrum_stage_start("trajectory checkpoint")
        trajectory_capture.write(
            case,
            segs_all,
            settings={
                "transport_core": core,
                "segments_on_device": not isinstance(segs_all["L_ang"], np.ndarray),
                "Ne_transport": Ne_transport,
                "E_cut_by_electrons": np.asarray(E_cut_by_electrons),
                "beam_dir": beam,
                "n_hat": n_hat,
                "stopping_tables": stopping_tables is not None,
                "resolved_physics": resolved_physics_view(
                    case, table_markers=case_table_markers(case)
                ).to_json(),
            },
            spectrum_inputs=spectrum_inputs,
        )

    tp: dict[str, Any] = dict(spectrum_inputs, segs=segs_all, **transport_recovery)
    if channeling:
        tp["channeling_beam_dir"] = beam
    if timed:
        tp["_t_transport"] = perf_counter() - t0
        tp["_t_worker_return"] = perf_counter()

    return tp


def case_spectrum_inputs(case, segs, Ne, Ne_brem, *, resolve_grid=True) -> dict[str, Any]:
    """Spectrum-phase inputs of ``case`` on its transported ``segs`` (#1162).

    The case determines the grids, observation direction and groove; the
    automatic line grid, when the case requests one, is resolved from these
    segments. :func:`_transport_case` and :func:`pyrite.score_spectra` share
    this derivation, so scoring a kept transport reproduces the live run.
    """
    _spectrum_stage_start("grid preparation")
    E_grid, E_brem, _beam, n_hat, groove = _case_geometry(case)
    diagnostic_grid_result = None
    if resolve_grid:
        E_grid, diagnostic_grid_result = resolve_cxr_grid(
            case, segs, n_hat, Ne, E_grid, case.get("abs_layers"), groove
        )
    return dict(
        E_grid=E_grid,
        E_brem=E_brem,
        n_hat=n_hat,
        Ne_lines=Ne,
        Ne_brem=Ne_brem,
        groove=groove,
        diagnostic_grid=diagnostic_grid_result,
    )


def _cxr_for_segments(
    segs,
    E_grid,
    case,
    n_hat,
    abs_layers,
    groove,
    *,
    coherent=None,
    Ne=None,
    table_cache=None,
    truncation_audit=None,
    temporal=None,
    coefficient_capture=None,
    stokes=False,
):
    """:func:`_cxr_for_segments_once` in electron-aligned device blocks (#192).

    On a GPU, an incoherent sum whose segments exceed the pool headroom runs in
    disjoint electron blocks whose spectra, audit sums and collected lines add
    (``iter_electron_blocks``). A block OOM restores the audit and doubles the block
    count up to ``MAX_ELECTRON_BLOCKS``, then re-raises to the spectrum phase's
    chunk-halving retry. A case that fits runs as one unchanged call; coherent
    sums, which may couple electrons, are never split. Mixed-transport cases
    refuse here, the one entry every CXR route shares (#990), an axial
    fibre case drops zone rows only for transverse-potential reflections
    (#1148), and a planar channeling case
    scores its own reciprocal row and the zone-source reflections only on
    rows outside the zone (#1055, #1166,
    :func:`.planar_zone_lines.planar_zone_line_parts`).

    Validation: cr-axial-zone-row-native-lines, cr-planar-zone-row-ownership
    """
    from ..._mixed_elastic_policy import refuse_mixed_cxr

    refuse_mixed_cxr(case)
    stokes_kw = {"stokes": True} if stokes else {}
    extras = (coherent, truncation_audit, temporal, coefficient_capture, table_cache)
    if whole := _whole_case_lines(segs, E_grid, case, n_hat, abs_layers, groove, Ne, extras):
        return whole[0]
    from .axial import axial_zone_line_parts

    parts = axial_zone_line_parts(case, segs)
    if parts is None:
        parts = planar_zone_line_parts(case, segs, n_hat)
    if parts is not None:  # source-owned transverse reflections exclude zone rows
        return _score_line_parts(
            parts,
            E_grid,
            n_hat,
            abs_layers,
            groove,
            coherent=coherent,
            Ne=Ne,
            table_cache=table_cache,
            truncation_audit=truncation_audit,
            temporal=temporal,
            coefficient_capture=coefficient_capture,
            **stokes_kw,
        )
    once = partial(
        _cxr_for_segments_once,
        E_grid=E_grid,
        case=case,
        n_hat=n_hat,
        abs_layers=abs_layers,
        groove=groove,
        coherent=coherent,
        Ne=Ne,
        table_cache=table_cache,
        truncation_audit=truncation_audit,
        temporal=temporal,
        coefficient_capture=coefficient_capture,
        **stokes_kw,
    )
    wants_coherent = case.get("coherent_emission", False) if coherent is None else coherent
    # An in-place temporal profile (#292) cannot be split and retried.
    if bool(wants_coherent) or temporal is not None or not _RESOURCE_POLICY.gpu:
        return once(segs)
    n_segments = int(segs["L_ang"].shape[0])
    n_blocks = max(
        electron_block_count(n_segments, device_headroom_bytes()),
        int(case.get("_min_line_electron_blocks", 1)),
    )
    while True:
        saved = snapshot_audit(truncation_audit)
        if case.get("_profile_line_grid_stages"):
            print(
                f"line-grid profile: electron_blocks={n_blocks} segments={n_segments}",
                file=sys.stderr,
                flush=True,
            )
        try:
            with collect_line_data_coverage():
                if n_blocks == 1:
                    return once(segs)
                spec = None
                score = tracked(once, n_blocks, "electron blocks")
                for part in map(score, iter_electron_blocks(segs, n_blocks)):
                    spec = part if spec is None else spec + part
                return spec
        except Exception as error:
            if not _pkg._is_gpu_oom(error) or n_blocks >= MAX_ELECTRON_BLOCKS:
                raise
            restore_audit(truncation_audit, saved)
            BACKEND.release_memory()
            n_blocks = min(MAX_ELECTRON_BLOCKS, 2 * n_blocks)


def _whole_case_lines(segs, E_grid, case, n_hat, abs_layers, groove, Ne, extras):
    """``(spectrum,)`` of a route that owns every line of ``case``, else ``()``.

    The full-fiber domain (#1483) and two-beam CXR replace the reflection sum.
    ``extras[4]`` is the caller's table cache, which fiber tables share (#1509).
    """
    coherent, _, temporal, capture, tables = extras
    if case.get("cxr_fiber") is not None:
        from .fiber_emission import fiber_lines

        return (fiber_lines(segs, E_grid, case, n_hat, abs_layers, groove, Ne, extras[:4], tables),)
    if (case.get("transition_radiation") or {}).get("model") != "two-beam":
        return ()
    from .dtr_emission import case_dtr_spectrum

    if capture is not None or temporal is not None:
        raise ValueError("two-beam scoring does not support coefficient capture or temporal output")
    coherent = bool(case.get("coherent_emission", False) if coherent is None else coherent)
    return (case_dtr_spectrum(case, segs, E_grid, n_hat, coherent=coherent, count=Ne),)


def _score_line_parts(parts, E_grid, n_hat, abs_layers, groove, **options):
    """Sum :func:`_cxr_for_segments` over incoherent ``(case, rows)`` parts.

    Reflections never interfere, so splitting them between row sets adds.
    Audits, temporal profiles and coefficient collectors accumulate.

    Validation: cr-planar-zone-row-ownership, cr-axial-zone-row-native-lines
    """
    spec = None
    score = tracked(_cxr_for_segments, len(parts), "row sets")
    for part_case, part_segs in parts:
        part = score(part_segs, E_grid, part_case, n_hat, abs_layers, groove, **options)
        spec = part if spec is None else spec + part
    return spec


def _cxr_for_segments_once(
    segs,
    E_grid,
    case,
    n_hat,
    abs_layers,
    groove,
    *,
    coherent=None,
    Ne=None,
    table_cache=None,
    truncation_audit=None,
    temporal=None,
    coefficient_capture=None,
    stokes=False,
):
    """Coherent CXR spectrum on ``E_grid`` from already-transported line
    segments ``segs``. Single slab (``layer_radiators`` absent) radiates from
    all segments via the case's scalar crystal keys; a multilayer stack sums
    each CRYSTALLINE layer's lines incoherently, every line self-absorbing
    through the whole stack. Pure move of _spectrum_case's line block, shared
    with :func:`_cxr_for_case` so a line-only reline reproduces the SAME
    spectrum as a live sweep.

    ``coherent`` overrides the coherence of the interference kernel: ``None``
    (default) derives it from ``case["coherent_emission"]`` (back-compat);
    ``False`` forces the incoherent line sum, ``True`` the coherent one. The
    dual-spectra runner passes both flags in turn over the SAME ``segs`` so one
    transport yields both the incoherent ``spec`` and the ``spec_coherent``.

    Line kinematics always run on the crystal's bulk in-medium dispersion
    ``k = Re n(omega) omega``; there is no vacuum switch.

    ``truncation_audit`` is forwarded to every ``mc_cxr_spectrum`` call (#192), and
    so is the opt-in ``temporal`` profile, which every layer adds into (#292)."""
    radiators = case.get("layer_radiators")
    mosaic_kw = dict(
        mosaic_fwhm_rad=case.get("mosaic_mc_fwhm_rad"),
        mosaic_nodes=case.get("mosaic_mc_nodes", 1),
    )
    if stokes:
        mosaic_kw["stokes"] = True
    if case.get("mosaic_mc_sampling") == "history":
        # One crystallite per history from the run seed's own child stream;
        # transport draws are untouched. Validation: mosaic-mc-sampled
        mosaic_kw.update(mosaic_sampling="history", mosaic_seed=int(case["seed"]))
    if "_fiber_history_rolls" in case:
        # Only the frozen check constructs this transient, non-persisted key.
        if radiators is not None:
            raise ValueError("history fiber rolls require a single slab")
        mosaic_kw["_fiber_history_rolls"] = case["_fiber_history_rolls"]
    coherent = bool(case.get("coherent_emission", False) if coherent is None else coherent)
    spec_chunk = _resolve_spec_chunk(case, E_grid.size, coherent=coherent)
    # Divergence-only case key (#116); mc_cxr_spectrum refuses it on coherent calls.
    line_quadrature = case.get("line_quadrature", "node")
    longitudinal_rms_fs = _longitudinal_rms_fs(case)
    # A coefficient capture (full-axis audit, window seeding) reads the full
    # blend, so its call never omits the all-electron term.
    flat_omission_limit = (
        0.0 if coefficient_capture is not None else _coherent_flat_omission_limit(case)
    )
    if radiators is None:
        return mc_cxr_spectrum(
            segs,
            E_grid,
            crystal=case["crystal"],
            hkl_list=case["hkl_list"],
            n_hat=n_hat,
            B_ang2=case["B_ang2"],
            composition=case["composition"],
            beam_uvw=case.get("beam_uvw"),
            surface_hkl=case.get("surface_hkl"),
            azimuth_rad=case.get("azimuth_rad", 0.0),
            recip_miscut_rad=case.get("recip_miscut_rad"),
            sinc_cutoff=case.get("sinc_cutoff"),
            node_support_cutoff=case.get("node_support_cutoff", "auto"),
            chunk=spec_chunk,
            layers=abs_layers,
            groove=groove,
            coherent=coherent,
            longitudinal_rms_fs=longitudinal_rms_fs,
            physical_electrons=physical_bunch_electrons(case) if coherent else None,
            coherent_flat_omission_limit=flat_omission_limit,
            electron_limit=Ne,
            E_cut_keV=case.get("E_cut_lines_keV", 5.0),
            _table_cache=table_cache,
            line_quadrature=line_quadrature,
            truncation_audit=truncation_audit,
            temporal=temporal,
            coefficient_capture=coefficient_capture,
            **mosaic_kw,
        )
    if coefficient_capture is not None:
        raise ValueError("coefficient_capture supports single-radiator cases only")
    assert case.get("groove_spacing_ang") is None
    spec = np.zeros((E_grid.size, 4) if stokes else E_grid.shape, dtype=float)
    layer_lines = tracked(mc_cxr_spectrum, sum(r is not None for r in radiators), "layers")
    for L, rad in enumerate(radiators):
        if rad is None:
            continue
        sL = _segments_in_layer(segs, L)
        if sL["L_ang"].size == 0:
            continue
        spec = spec + layer_lines(
            sL,
            E_grid,
            crystal=rad["crystal"],
            hkl_list=rad["hkl_list"],
            n_hat=n_hat,
            B_ang2=rad["B_ang2"],
            composition=abs_layers[L][2],
            beam_uvw=rad.get("beam_uvw"),
            surface_hkl=rad.get("surface_hkl"),
            azimuth_rad=rad.get("azimuth_rad", case.get("azimuth_rad", 0.0)),
            recip_miscut_rad=rad.get("recip_miscut_rad", case.get("recip_miscut_rad")),
            sinc_cutoff=case.get("sinc_cutoff"),
            node_support_cutoff=case.get("node_support_cutoff", "auto"),
            chunk=spec_chunk,
            layers=abs_layers,
            coherent=coherent,
            longitudinal_rms_fs=longitudinal_rms_fs,
            physical_electrons=physical_bunch_electrons(case) if coherent else None,
            coherent_flat_omission_limit=flat_omission_limit,
            electron_limit=Ne,
            E_cut_keV=case.get("E_cut_lines_keV", 5.0),
            _table_cache=table_cache,
            line_quadrature=line_quadrature,
            truncation_audit=truncation_audit,
            temporal=temporal,
            **mosaic_kw,
        )
    return spec


def _transport_cxr_for_case(case, E_grid=None):
    """Re-run the exact live transport population used by all line emitters.

    Characteristic radiation uses the lower-cutoff bremsstrahlung population,
    while PXR/CBS uses the line population. Delegating to
    :func:`_transport_case` preserves both electron counts, per-electron
    cutoffs, the seed, geometry, and transport-core selection so ``reline``
    cannot regenerate a different characteristic yield from a live run.
    """
    transport_case = case
    if "E_grid" not in case and "E_grid_line" not in case:
        if E_grid is None:
            raise ValueError("E_grid is required when the case has no encoded line grid")
        transport_case = {**case, "E_grid": E_grid}
    transport = _pkg._transport_case(transport_case)
    return (
        transport["segs"],
        transport["E_brem"],
        transport["n_hat"],
        case.get("abs_layers"),
        transport.get("groove"),
    )


@guard_runner_entry
def _cxr_for_case(case, E_grid, *, coherent=None):
    """Regenerate a case's CXR spectrum on ``E_grid`` from scratch (re-transport
    + per-layer line kernel via :func:`_cxr_for_segments`). Returns one
    PXR/CBS ``spec``, without characteristic emission. ``coherent`` overrides
    the kernel coherence (``None`` = derive from ``case["coherent_emission"]``). The line half of run_case's transport +
    spectrum phases factored out so :func:`pyrite.runs.run.repair_cxr_spec`
    (``pyrite reline``) reuses the EXACT live-sweep line path rather than
    re-deriving it by hand."""
    from .emission_adapters import EmissionBatch, select_emission
    from .line_roulette import line_screen_for

    emission = select_emission(case)
    segs, _E_brem, n_hat, abs_layers, groove = _transport_cxr_for_case(case, E_grid)
    segs = _segments_on_device(segs)
    coherent = bool(case.get("coherent_emission")) if coherent is None else coherent
    return emission.cxr.evaluate(
        EmissionBatch(
            segs,
            E_grid,
            case,
            n_hat,
            abs_layers,
            groove,
            coherent=coherent,
            electron_limit=case["Ne"],
            line_screen=line_screen_for(case, case["Ne"]),
        ),
        "spec_coherent" if coherent else "spec",
    ).values


@guard_runner_entry
@with_case_math_mode
@with_realization
def _cxr_pair_for_case(
    case,
    E_grid,
    *,
    want_coherent,
    return_characteristic=False,
    return_transition=False,
    return_stokes=False,
):
    """Reline mirror of the runner's one-transport / dual-kernel invariant: one
    re-transport of ``case`` yields the incoherent ``spec`` and (when
    ``want_coherent``) a ``spec_coherent`` from the SAME segments, so a
    ``pyrite reline`` that moves a ``coherent``/``both`` checkpoint onto a new grid
    keeps both arrays on that grid instead of leaving ``spec_coherent`` stale.
    Returns ``(spec, spec_coherent_or_None)``, both PXR/CBS only. With
    ``return_characteristic=True``, append the separate characteristic
    component as a third item; ``return_transition=True`` then also appends
    ``spec_transition`` from the same transport. With both
    ``return_characteristic`` and ``return_stokes``, an opted-in case appends
    the Stokes record after those components."""
    from dataclasses import replace

    from .emission_adapters import EmissionBatch, cxr_stokes_requested, select_emission
    from .line_roulette import line_screen_for

    emission = select_emission(case)
    stokes = return_stokes and cxr_stokes_requested(case)
    segs, _E_brem, n_hat, abs_layers, groove = _transport_cxr_for_case(case, E_grid)
    # Both kernels read the same segments; stage one device copy as the live
    # sweep does rather than uploading the pair separately.
    host_segs = segs
    segs = _segments_on_device(segs)
    Ne_lines = case["Ne"]
    table_cache = {}
    batch = EmissionBatch(
        segs,
        E_grid,
        case,
        n_hat,
        abs_layers,
        groove,
        electron_limit=Ne_lines,
        table_cache=table_cache,
        line_screen=line_screen_for(case, Ne_lines),
        stokes=stokes,
    )
    incoherent = emission.cxr.evaluate(batch, "spec")
    coherent = (
        emission.cxr.evaluate(replace(batch, coherent=True), "spec_coherent")
        if want_coherent
        else None
    )
    specs = (incoherent.values, None if coherent is None else coherent.values)
    if not return_characteristic:
        return specs
    characteristic = emission.characteristic.evaluate(
        replace(batch, electron_limit=case["Ne_brem"]), "spec_characteristic"
    ).values
    specs += (characteristic,)
    if return_transition:
        from .transition_emission import case_transition_spectrum

        # TR scores boundary crossings against z = 0 at ~1e-5 Ang; score the
        # transport's own rows, not the REAL-cast device copy (float32 rounds ~1e-3 Ang).
        transport = dict(segs=host_segs, E_grid=E_grid, n_hat=n_hat, Ne_brem=case["Ne_brem"])
        specs += (case_transition_spectrum(case, transport),)
    if stokes:
        specs += (_stokes_record(incoherent, coherent),)
    return specs


def _stokes_record(incoherent, coherent):
    output = {"spec_stokes": incoherent.stokes}
    if coherent is not None:
        output["spec_coherent_stokes"] = coherent.stokes
    return output


@guard_scoring_entry
@with_case_math_mode
@with_realization
def _spectrum_case(case, tp, record_timing=False):
    """GPU phase of run_case: CXR spectrum + brem from the already-transported
    segments ``tp`` (from _transport_case). Runs in the main process, so only one
    CUDA context ever touches the device."""
    admit_axial_channeling(case)
    case = _adaptive.realized_case(case, tp)
    diagnostics = _pkg._TIMING or record_timing is True
    if diagnostics:
        _cxr_setup.SETUP_STATS.clear()
    with (
        spectrum_fallbacks(case, tp) as fallbacks,
        _pkg._nsys_range(f"pyrite.spectrum_case:{case.get('name', 'case')}"),
    ):
        out, case, tp = spectrum_with_bandwidth_fallback(
            lambda case, tp: _spectrum_case_impl(case, tp, record_timing), case, tp
        )
    if events := fallbacks.events():
        out["physics_fallbacks"] = events
    if diagnostics:
        out.update(_stage_counters(tp))
    _adaptive.attach_sampling(case, tp, out)
    if case.get("photon_transport") is not None:
        from .photon_aperture import cached_photon_aperture

        out["photon_aperture"] = cached_photon_aperture(case, tp)
    out.update({key: tp[key] for key in RECOVERY_KEYS if key in tp})
    return out


def _finished_or_run(phase_cache, phase, run):
    """Return a phase kept from an earlier allocation attempt, else run and keep it."""
    if phase_cache is None:
        return run()
    if phase not in phase_cache:
        phase_cache[phase] = run()
    return phase_cache[phase]


def _line_phase(
    case,
    emission,
    batch,
    E_grid,
    Ne_lines,
    want_coherent,
    temporal_profiles,
    truncation_audit,
    coherent_audit,
    Ne_brem=None,
    pruning=None,
):
    """Score the line spectra and run their audits; tag an allocator OOM by phase.

    A case with ``reflection_selection`` scores its incoherent lines shell by
    shell on ``E_grid`` and returns the selection record. Its net metric
    scores the continuum share on the ``Ne_brem`` continuum electrons, as the
    corrected continuum removes it.

    An absorption-pruning record with ``lines`` (#1600) prunes only the final
    incoherent evaluation and merges its diagnostics into ``pruning``.

    Validation: reflection-yield-tolerance-selector
    """
    from dataclasses import replace as batch_replace

    from .absorption_pruning import final_lines, line_pruning_session

    temporal, temporal_coherent = temporal_profiles
    spec_coherent = selection = pruned_case = None
    stokes = {}
    coherent = None
    if case.get("reflection_selection") is not None:
        if want_coherent or temporal is not None:
            raise ValueError(
                "reflection_selection scores incoherent lines only; it refuses coherent "
                "emission and temporal profiles"
            )
        from .reflection_cutoff import selected_batch_spectrum
    with (
        _pkg._nsys_range("pyrite.lines"),
        collect_line_data_coverage() as line_coverage,
        line_pruning_session(case, pruning),
    ):
        evaluate = tracked(emission.cxr.evaluate, 1 + want_coherent, "line spectra")
        try:
            if case.get("reflection_selection") is None:
                with final_lines():
                    incoherent = evaluate(batch, "spec")
                    spec = incoherent.values
            else:
                spec, selection, pruned_case = selected_batch_spectrum(emission, batch, Ne_brem)

            if want_coherent:
                coherent = evaluate(
                    batch_replace(
                        batch,
                        coherent=True,
                        temporal=temporal_coherent,
                        coefficient_capture=None
                        if coherent_audit is None
                        else coherent_audit.capture,
                    ),
                    "spec_coherent",
                )
                spec_coherent = coherent.values
            if batch.stokes:
                stokes = _stokes_record(incoherent, coherent)
        except Exception as error:
            if not _pkg._is_gpu_oom(error):
                raise
            raise _SpectrumPhaseOOM("line", error) from error
    # Refuse a truncating measured bandwidth before the other components run.
    truncation_record = (
        None if truncation_audit is None else check_cxr_truncation(case, truncation_audit)
    )
    coherent_yield_record = (
        None if coherent_audit is None else coherent_audit.check(E_grid, spec_coherent, Ne_lines)
    )
    return (
        spec,
        spec_coherent,
        line_coverage,
        truncation_record,
        coherent_yield_record,
        temporal,
        temporal_coherent,
        selection,
        pruned_case,
        stokes,
    )


def _characteristic_phase(emission, batch, Ne_brem):
    """Score the characteristic component; tag an allocator OOM by phase."""
    from dataclasses import replace as batch_replace

    with _pkg._nsys_range("pyrite.characteristic"):
        try:
            return emission.characteristic.evaluate(
                batch_replace(batch, electron_limit=Ne_brem), "spec_characteristic"
            ).values
        except Exception as error:
            if not _pkg._is_gpu_oom(error):
                raise
            raise _SpectrumPhaseOOM("characteristic", error) from error


def _spectrum_case_impl(case, tp, record_timing=False):
    """Implement :func:`_spectrum_case` inside its optional Nsight range.

    Validation: temporal-intensity-profile, diffracted-bremsstrahlung,
    diffracted-characteristic-radiation
    """
    from dataclasses import replace as batch_replace

    from .emission_adapters import EmissionBatch, cxr_stokes_requested, select_emission
    from .line_roulette import line_screen_for

    timed = _pkg._TIMING or record_timing
    clock = phase_clock(timed)
    t0 = clock()
    E_grid, E_brem, n_hat = tp["E_grid"], tp["E_brem"], tp["n_hat"]
    emission = select_emission(case)
    segs = tp["segs"]
    # Every kernel below runs over the SAME segments, and each would otherwise
    # upload its own slice of them: a case pushes ~116 B/segment across the bus
    # where the union of what it reads is ~48. Stage one device copy for the
    # whole case and they all read it in place. `segs` itself stays host-side --
    # the run summary at the bottom counts segments and backscatter on it.
    _spectrum_stage_start("setup")
    segs_dev = _segments_on_device(segs)
    Ne_lines = tp["Ne_lines"]
    Ne_brem = tp["Ne_brem"]
    abs_layers = case.get("abs_layers")

    # LINES: each CRYSTALLINE layer radiates its own PXR/CBS lines, summed
    # INCOHERENTLY (separate crystals -> no cross-layer coherence); every line
    # self-absorbs through the WHOLE stack (layers=abs_layers). `layer_radiators`
    # is a per-layer list aligned with the stack -- a dict of crystal params for a
    # crystalline layer (film or crystalline substrate), None for an amorphous one
    # (no coherent lines). layer_radiators absent -> single slab: the film radiates
    # from ALL its segments via the case's scalar crystal keys (bit-for-bit the
    # pre-multilayer path). See docs/physics/materials/multilayer-materials.md (per-layer radiation).
    # DUAL-SPECTRA: `spec` is ALWAYS the incoherent line sum (kept for every
    # emission mode so no `record["spec"]` consumer KeyErrors); when the profile
    # emission includes coherent (`case["coherent_emission"]` true for
    # emission="coherent"|"both") a SECOND line sum on the SAME `segs` yields
    # `spec_coherent`. One transport, two kernels -- both honor `case["spec_chunk"]`
    # so the OOM retry (_SpectrumPhaseOOM -> _halve_case_spec_chunk) covers the 2x
    # complex coherent grid too.
    want_coherent = bool(case.get("coherent_emission", False))
    coherent_audit = None
    if case.get("_coherent_yield_audit") is not None:
        from .coherent_audit import CoherentGridAudit

        coherent_audit = CoherentGridAudit(case)
    cxr_table_cache = {}
    # Opt-in temporal profile (#292): one accumulator per emission policy.
    temporal, temporal_coherent = case_temporal_profiles(case, tp, want_coherent)
    truncation_audit = cxr_truncation_audit(case, E_grid, n_electrons=Ne_lines)
    # An allocation retry keeps phases that already finished (#278): repeating a
    # 600k-node line sum cost about ten minutes per characteristic retry.
    phase_cache = case.get("_spectrum_phase_cache")
    line_screen = line_screen_for(case, Ne_lines)
    if phase_cache is not None and line_screen is not None:
        line_screen = phase_cache.setdefault("line_screen", line_screen)
    from .absorption_pruning import copy_sink, final_continuum_pruning, new_sink, pruning_output

    batch = EmissionBatch(
        segs_dev,
        E_grid,
        case,
        n_hat,
        abs_layers,
        tp.get("groove"),
        electron_limit=Ne_lines,
        table_cache=cxr_table_cache,
        truncation_audit=truncation_audit,
        temporal=temporal,
        line_screen=line_screen,
        stokes=cxr_stokes_requested(case),
    )
    line_args = (case, emission, batch, E_grid, Ne_lines, want_coherent)
    line_audits = ((temporal, temporal_coherent), truncation_audit, coherent_audit, Ne_brem)

    def line_attempt():
        # Each attempt scores into a fresh sink, kept with the finished phase, so
        # an allocation retry neither drops nor repeats the line diagnostics.
        sink = new_sink()
        return _line_phase(*line_args, *line_audits, sink), sink

    setup_elapsed = clock() - t0
    _spectrum_stage_start("lines")
    (
        (
            spec,
            spec_coherent,
            line_coverage,
            truncation_record,
            coherent_yield_record,
            temporal,
            temporal_coherent,
            reflection_selection,
            pruned_case,
            stokes,
        ),
        line_pruning,
    ) = _finished_or_run(phase_cache, "lines", line_attempt)
    # The uncached continuum reruns on a retry: it merges into this attempt's copy.
    pruning = copy_sink(line_pruning)
    _spectrum_stage_done("lines")

    # CHARACTERISTIC: EEDL shell-ionization track-length estimator on the
    # lower-cutoff bremsstrahlung electron population. Atomic relaxation is
    # incoherent, so one component serves both the PXR/CBS spectrum and its
    # coherent companion. It stays a separate array; consumers combine
    # components through pyrite._spectral_components (issue #123).
    _spectrum_stage_start("characteristic")
    spec_characteristic = _finished_or_run(
        phase_cache, "characteristic", lambda: _characteristic_phase(emission, batch, Ne_brem)
    )
    # KOSSEL LINES (#1176): two-beam diffracted gain and direct-beam depletion
    # of characteristic lines near a Laue Bragg energy toward n_hat.
    from .diffracted_brem import case_diffracted_characteristic

    spec_characteristic = spec_characteristic + _finished_or_run(
        phase_cache,
        "diffracted_characteristic",
        lambda: case_diffracted_characteristic(case, segs_dev, E_grid, n_hat, Ne_brem),
    )
    _spectrum_stage_done("characteristic")

    # BREM: EVERY layer radiates with its OWN composition (each Z^2 cross
    # section); each layer's brem self-absorbs through the whole stack, summed
    # over layers (a single layer is exactly the old single-material brem).
    # Factored into _brem_wide_from_segments so run.repair_brem_wide reuses this
    # SAME path (via _brem_for_case) and can't drift back to single-slab brem.
    # A measured selection scored a set the case does not list; the continuum
    # removes the lattice share of exactly that set (brem-lattice-coherent-fraction).
    from .lattice_share import continuum_case, lattice_share_outputs

    _spectrum_stage_start("brem")
    brem_case = continuum_case(case, reflection_selection, pruned_case=pruned_case)
    with _pkg._nsys_range("pyrite.brem"):
        try:
            with final_continuum_pruning(case, pruning):
                brem_wide = emission.continuum.evaluate(
                    batch_replace(batch, case=brem_case, energy_eV=E_brem, electron_limit=Ne_brem),
                    "brem_wide",
                ).values
        except Exception as error:
            if not _pkg._is_gpu_oom(error):
                raise
            raise _SpectrumPhaseOOM("brem", error) from error
    _spectrum_stage_done("brem")
    # DIFFRACTED BREM (#1166): forward brem Bragg-diffracted into n_hat, an
    # incoherent line added to both CXR line spectra.
    from .diffracted_brem import case_diffracted_brem

    _spectrum_stage_start("diffracted brem")
    spec_dbr = _finished_or_run(
        phase_cache,
        "diffracted_brem",
        lambda: case_diffracted_brem(case, segs_dev, E_grid, n_hat, Ne_brem),
    )
    _spectrum_stage_start("reduction")
    reduction_started = clock()
    spec = spec + spec_dbr
    if spec_coherent is not None:
        spec_coherent = spec_coherent + spec_dbr
    with _pkg._nsys_range("pyrite.interpolate"):
        brem = np.interp(E_grid, E_brem, brem_wide)  # brem under the lines (line grid)
    reduction_elapsed = clock() - reduction_started
    # Return this case's GPU scratch on the A2 cadence so the CuPy memory pool
    # can't accumulate (and fragment) across a long sweep until it fills the card.
    out_pool = {}
    if _RESOURCE_POLICY.gpu:
        _maybe_free_pool()
        if timed is True:
            out_pool = allocator_pool_metrics(BACKEND)
    out = dict(
        line_data_coverage=line_coverage,
        E_grid=E_grid,
        spec=spec,
        spec_characteristic=spec_characteristic,
        brem=brem,
        E_grid_brem=E_brem,
        brem_wide=brem_wide,
        eta=segs["n_backscattered"] / segs["Ne"],
        # Finite-crystal footprint-hit fraction: launched electrons whose
        # projected entry landed ON the transverse footprint / all launched.
        # 1.0 for the laterally infinite slab (n_missed==0 -> nothing can miss);
        # < 1 only when a finite crystal_width/height clips the beam spot. Drives
        # the analysis_app "electron hit fraction" heatmap (bright=all hit).
        hit_frac=1.0 - segs["n_missed"] / segs["Ne"],
        n_segments=int(segs["L_ang"].size),
        crystal=case["crystal"],
        E0_keV=case["E0_keV"],
    )
    if tp.get("diagnostic_grid") is not None:
        # Same record either way; two names because the consumers differ.
        # ``energy_grid.derive`` reads the diagnostic key; run/checkpoint
        # provenance reads the resolved key for automatic case-local grids.
        out["line_grid_diagnostic"] = tp["diagnostic_grid"]
        if case.get("line_grid_policy") is not None:
            out["line_grid_resolved"] = tp["diagnostic_grid"]
            if truncation_record is not None:
                out["line_grid_resolved"] = {
                    **tp["diagnostic_grid"],
                    "truncation_audit": truncation_record,
                }
    if spec_coherent is not None:
        out["spec_coherent"] = spec_coherent
    out.update(stokes)
    if line_screen is not None:
        out["line_roulette"] = line_screen.record()
    if reflection_selection is not None:
        out["reflection_selection"] = reflection_selection
    out.update(lattice_share_outputs(brem_case, int(segs.get("n_layers", 1))))
    out.update(pruning_output(case, pruning))
    out.update(optional_line_components(case, tp))
    if coherent_yield_record is not None:
        out["line_grid_coherent_yield_audit"] = coherent_yield_record
    out.update(temporal_outputs(temporal, temporal_coherent))
    if timed:
        # Ride the phase deltas back to the driver on the result dict; run_cases'
        # _TimingAgg.collect strips both keys before the result is stored. Carry
        # _t_transport through so the CPU-pool path (where transport time only
        # exists inside this worker) can report the split too.
        out["_t_spectrum"] = perf_counter() - t0
        out["_t_spectrum_setup"] = setup_elapsed
        out["_t_reduction"] = reduction_elapsed
        if "_t_transport" in tp:
            out["_t_transport"] = tp["_t_transport"]
            out["_transport_histories"] = segs["Ne"]
        out.update(out_pool)
    return out
