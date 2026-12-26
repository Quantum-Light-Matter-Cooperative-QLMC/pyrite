"""Transport option forwarding and opt-in capability checks."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

from ..._cone_splitting import ConeSplitting, warn_low_gain
from ..._entry_sampling import EntrySampling
from ..case import (
    AxialAdmissionError,
    admit_axial_channeling,
    refuse_channeling,
    refuse_transition_radiation,
)

# Public KernelTuning.transport override (#776): a ``PerElectronTransportConfig``
# set by in-process callers around ``run_case`` and read by ``_transport_case``.
# Like the progress sink, it keeps case payloads and call shapes unchanged, so
# these controls stay out of case identity; it never reaches pool workers.
_TRANSPORT_TUNING: ContextVar[Any] = ContextVar("pyrite_transport_tuning", default=None)
# KernelTuning CXR launch override (#825): ``SpectrumKernelConfig`` field overrides
# read by the batched line reduction; same scope and identity rules as the
# transport override.
_SPECTRUM_LAUNCH: ContextVar[Any] = ContextVar("pyrite_spectrum_launch", default=None)
# KernelTuning.transport.precision (#838): the exact CUDA kernel's arithmetic.
# Same scope as the transport override; recorded in run provenance, not identity.
_TRANSPORT_PRECISION: ContextVar[str | None] = ContextVar(
    "pyrite_transport_precision", default=None
)


def transport_precision_override() -> str | None:
    """Active ``KernelTuning.transport.precision``, or None (process default)."""
    return _TRANSPORT_PRECISION.get()


def spectrum_launch_overrides() -> dict[str, int]:
    """Active ``SpectrumKernelConfig`` field overrides (empty: built-in launch)."""
    return dict(_SPECTRUM_LAUNCH.get() or {})


def tuned_transport_kwargs():
    """``simulate_trajectories`` kwargs of the active override, if any."""
    config = _TRANSPORT_TUNING.get()
    precision = _TRANSPORT_PRECISION.get()
    return {
        **({} if config is None else {"per_electron_config": config}),
        **({} if precision is None else {"transport_precision": precision}),
    }


def transport_kernel_tuning(numerics):
    """``numerics``' ``TransportKernelTuning``, or None for a duck-typed stand-in."""
    execution = getattr(numerics, "execution", None)
    return None if execution is None else execution.transport


def per_electron_config(tuning):
    """The process default ``PerElectronTransportConfig`` with ``tuning`` applied."""
    from ..transport import DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
    from ..transport.continuation import TransportContinuationConfig

    config = DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
    if tuning.electron_batch is not None:
        config = replace(config, max_batch=tuning.electron_batch)
    if tuning.scratch_mib is not None:
        config = replace(config, scratch_budget_bytes=tuning.scratch_mib * 1024**2)
    if tuning.kernel_threads is not None:
        config = replace(config, kernel_threads=tuning.kernel_threads)
    if tuning.schedule is not None:
        rows = tuning.continuation_rows
        config = replace(
            config,
            schedule=tuning.schedule,
            continuation=None if rows is None else TransportContinuationConfig(rows_per_round=rows),
        )
    return config


def stream_block_electrons(numerics) -> int | None:
    """``numerics``' ``KernelTuning.stream_block_electrons`` (#865), or None."""
    execution = getattr(numerics, "execution", None)
    return None if execution is None else execution.stream_block_electrons


def stream_memory_mib(numerics) -> int | None:
    """``numerics``' ``KernelTuning.stream_memory_mib`` (#868), or None."""
    execution = getattr(numerics, "execution", None)
    return None if execution is None else execution.stream_memory_mib


def stream_spill_policy(numerics):
    """``numerics``' streamed line-grid :class:`.line_grid_spill.GridSpillPolicy` (#1283).

    ``None`` when neither ``KernelTuning.stream_spill_dir`` nor
    ``stream_spill_mib`` is set, so the grid pass keeps its default policy.
    """
    execution = getattr(numerics, "execution", None)
    if execution is None or (
        execution.stream_spill_dir is None and execution.stream_spill_mib is None
    ):
        return None
    from .line_grid_spill import GridSpillPolicy, default_spill_threshold_bytes

    mib = execution.stream_spill_mib
    threshold = default_spill_threshold_bytes() if mib is None else mib * 1024**2
    return GridSpillPolicy(threshold_bytes=threshold, directory=execution.stream_spill_dir)


STREAMING_ENTRY_ERROR = (
    "KernelTuning streamed scoring is supported only by pyrite.simulate "
    "with a scalar detector and no executor"
)


@contextmanager
def transport_tuning(numerics, *, streaming=False):
    """Apply ``KernelTuning.transport`` to in-process runs.

    ``numerics`` is a ``Numerics``; internal stand-ins carrying only
    ``transport_core``, and unset fields, keep the process defaults
    (``PYRITE_MC_TRANSPORT_SCHEDULE``, ``PYRITE_MC_ELECTRON_BATCH_MAX``).
    Callers that do not run live streamed scoring leave ``streaming`` False,
    so a requested streaming control fails before transport (#865).
    """
    if not streaming and (
        stream_block_electrons(numerics) is not None or stream_memory_mib(numerics) is not None
    ):
        raise ValueError(STREAMING_ENTRY_ERROR)
    tuning = transport_kernel_tuning(numerics)
    launch = _spectrum_launch(getattr(numerics, "execution", None))
    precision = None if tuning is None else tuning.precision
    batching = None if tuning is None else replace(tuning, precision=None)
    transport = (
        None if batching is None or batching == type(batching)() else per_electron_config(batching)
    )
    overrides = (
        (_TRANSPORT_TUNING, transport),
        (_SPECTRUM_LAUNCH, launch),
        (_TRANSPORT_PRECISION, precision),
    )
    if all(value is None for _, value in overrides):
        yield
        return
    tokens = [(var, var.set(value)) for var, value in overrides if value is not None]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def captured_transport_tuning() -> tuple[Any, str | None]:
    """The active transport override, picklable for a spawned shard worker (#1961).

    Context variables do not cross a process boundary; the worker re-enters
    them with :func:`restored_transport_tuning` so it transports exactly as
    the submitting call would.
    """
    return _TRANSPORT_TUNING.get(), _TRANSPORT_PRECISION.get()


@contextmanager
def restored_transport_tuning(captured: tuple[Any, str | None]):
    """Re-enter a :func:`captured_transport_tuning` value around worker transport."""
    config, precision = captured
    tokens = (_TRANSPORT_TUNING.set(config), _TRANSPORT_PRECISION.set(precision))
    try:
        yield
    finally:
        _TRANSPORT_PRECISION.reset(tokens[1])
        _TRANSPORT_TUNING.reset(tokens[0])


@contextmanager
def override_transport_tuning(tuning):
    """Run the enclosed transport under ``tuning`` (a ``TransportKernelTuning``)."""
    token = _TRANSPORT_TUNING.set(per_electron_config(replace(tuning, precision=None)))
    try:
        yield
    finally:
        _TRANSPORT_TUNING.reset(token)


@contextmanager
def spectrum_launch(execution):
    """Apply ``execution``'s CXR launch controls alone (spectrum-only rescoring)."""
    launch = _spectrum_launch(execution)
    if launch is None:
        yield
        return
    token = _SPECTRUM_LAUNCH.set(launch)
    try:
        yield
    finally:
        _SPECTRUM_LAUNCH.reset(token)


def _spectrum_launch(execution):
    """``SpectrumKernelConfig`` overrides for ``execution``'s CXR launch, if any."""
    if execution is None or execution.spectrum_launch_default():
        return None
    fields = (
        ("nthreads", execution.cxr_threads),
        ("energies_per_block", execution.cxr_energies_per_block),
    )
    return {name: value for name, value in fields if value is not None}


def _beam_kwargs(case):
    """Beam phase-space kwargs a case dict forwards to ``simulate_trajectories``:
    the transverse spot (elliptical ``beam_fwhm_mm`` / ``beam_fwhm_y_mm``) and
    the legacy longitudinal bunch (``bunch_length_fs`` / ``long_shape`` /
    ``long_offsets_fs``) or resolved ``longitudinal_distribution`` policy, the
    resolved ``transverse_distribution`` (Twiss) policy that replaces the spot,
    and ``energy_spread_frac``.
    Absent keys default to the point-bunch isotropic beam, bit-for-bit with the
    pre-BeamSpec case dict."""
    return dict(
        beam_fwhm_mm=case.get("beam_fwhm_mm"),
        beam_fwhm_y_mm=case.get("beam_fwhm_y_mm"),
        bunch_length_fs=case.get("bunch_length_fs"),
        long_shape=case.get("long_shape", "gaussian"),
        long_offsets_fs=case.get("long_offsets_fs"),
        longitudinal_distribution=case.get("longitudinal_distribution"),
        transverse_distribution=case.get("transverse_distribution"),
        energy_spread_frac=case.get("energy_spread_frac"),
        bunch_front_tilt=case.get("bunch_front_tilt"),
        **({"gdf_source": case["gdf_source"]} if "gdf_source" in case else {}),
    )


def entry_transport_kwargs(case) -> dict[str, Any]:
    """``{"_entry_design": sequence}`` for a scrambled Sobol entrance, else none (#1898).

    The sequence is seeded by the case seed; the transport streams after entry
    are the case's ordinary counter-addressed streams.

    Validation: beam-phase-space-injection
    """
    record = case.get("entry_sampling")
    if record is None:
        return {}
    from ..transport.entry_design import ScrambledEntrySequence

    policy = EntrySampling.from_dict(record)
    return {"_entry_design": ScrambledEntrySequence(int(case["seed"]), policy.scramble_size)}


def split_transport_kwargs(case) -> dict[str, Any]:
    """Opt-in transport keywords: ``_cone_split`` (#379) and ``_entry_design`` (#1898).

    Options off add no keyword, so analog transport keeps its call shape.

    Validation: detector-cone-variance-reduction
    """
    entry = entry_transport_kwargs(case)
    record = case.get("cone_split")
    if record is None:
        return entry
    from ..transport.cone_split import ConeSplit
    from ._case_geometry import cone_geometry

    n_hat, angle = cone_geometry(case)
    warn_low_gain(case, angle)
    policy = ConeSplitting.from_dict(record).resolved(case["E0_keV"], angle)
    return {"_cone_split": ConeSplit(tuple(n_hat), **policy.transport_parameters(case["E0_keV"]))}


def validate_orientation_reduction(case) -> None:
    """Apply the same fiber and combined policy checks to runner mappings as to Case.

    Check before splitting the work into blocks or resolving an automatic
    grid. Those steps can remove the keys that made the request unsupported.
    """
    split, roulette = case.get("cone_split"), case.get("line_roulette")
    if split is None and roulette is None:
        return
    if case.get("cxr_fiber") is not None:
        from .fiber_emission import validate_fiber_case

        validate_fiber_case(case)
    elif split is None or roulette is None:
        return
    if split is not None:
        # ConeSplitting also checks the combined split-primary roulette policy.
        ConeSplitting.from_dict(split).validate_case(case)
    else:
        from ..._line_roulette import LineRoulette

        LineRoulette.from_dict(roulette).validate_case(case)


def _check_opt_in_transport(
    case,
    trajectory_capture,
    block_electrons,
    *,
    transport_core="auto",
    block_monitor=None,
    block_consumer=None,
):
    """Refuse transport options an opt-in component lacks, before any work (ADR-0017 tier 3).

    Returns the opt-in transport keywords: ``{"_cone_split": request}`` for a
    detector-cone split case (#379), else none, so analog calls keep their shape.
    """
    if case.get("cherenkov") is not None:
        from .cherenkov_emission import validate_optical_execution

        validate_optical_execution(case)
        if block_consumer is not None or block_monitor is not None:
            raise ValueError("cherenkov needs complete joined histories")
    if case.get("photon_transport") is not None:
        from .photon_aperture import prepare_photon_case

        if block_electrons is not None or block_monitor is not None:
            raise ValueError("photon transport does not support block/adaptive transport")
        prepare_photon_case(case, transport_core)

    validate_orientation_reduction(case)
    admit_axial_channeling(case)
    if case.get("cone_split") is not None and trajectory_capture is not None:
        raise ValueError("trajectory capture does not record detector-cone split copies (#379)")
    if trajectory_capture is not None:
        refuse_channeling(case, "trajectory capture")
    if block_electrons is not None:
        refuse_channeling(case, "electron-block transport")
        refuse_transition_radiation(case, "electron-block transport")
    # An adaptive case owns its chunking; with a consumer it is measure-only (#1280).
    adaptive = case.get("adaptive_precision") is not None
    if block_consumer is not None and block_electrons is None and not adaptive:
        raise ValueError("a block consumer needs electron blocks")
    return split_transport_kwargs(case)


@contextmanager
def run_progress(progress):
    """Route in-process transport batches and spectrum stages to ``progress``.

    ``progress`` receives :class:`pyrite.phases.SimulationProgress` events:
    transport batches, spectrum stage completions, and in-stage fractions
    from a :class:`~pyrite.montecarlo.progress_spans.StageProgress` root
    (#1955). ``None`` installs nothing, so progress-free runs keep their call
    shapes. Pool and executor workers never see the sink.
    """
    if progress is None:
        yield
        return
    from ..._simulation_progress import SimulationProgress, stages_completed_before
    from ..progress_spans import StageProgress, install
    from . import _SPECTRUM_PROGRESS, _TRANSPORT_PROGRESS, SPECTRUM_STAGES

    def transport(done, total):
        progress(SimulationProgress("transport", "electrons", int(done), int(total)))

    def spectrum(stage, done, total):
        progress(SimulationProgress("spectrum", stage, int(done), int(total)))

    def within(stage, fraction, detail):
        progress(
            SimulationProgress(
                "spectrum",
                stage,
                stages_completed_before(stage, SPECTRUM_STAGES),
                len(SPECTRUM_STAGES),
                float(fraction),
                detail,
            )
        )

    tokens = _TRANSPORT_PROGRESS.set(transport), _SPECTRUM_PROGRESS.set(spectrum)
    try:
        with install(StageProgress(within)):
            yield
    finally:
        _SPECTRUM_PROGRESS.reset(tokens[1])
        _TRANSPORT_PROGRESS.reset(tokens[0])


def _spectrum_stage_start(stage):
    from ..progress_spans import active_root
    from . import _SPECTRUM_PROGRESS

    root = active_root()
    if root is not None:
        root.begin(stage)
    start = getattr(_SPECTRUM_PROGRESS.get(), "start", None)
    if start is not None:
        start(stage)


def _spectrum_work(stage, completed, unit):
    """Report committed host-side work whose eventual total may be unknown."""
    from . import _SPECTRUM_PROGRESS

    work = getattr(_SPECTRUM_PROGRESS.get(), "work", None)
    if work is not None:
        work(stage, completed, unit)


def _spectrum_stage_done(stage):
    from ..progress_spans import active_root
    from . import _SPECTRUM_PROGRESS, SPECTRUM_STAGES

    root = active_root()
    if root is not None:
        root.end()
    sink = _SPECTRUM_PROGRESS.get()
    if sink is not None:
        sink(stage, SPECTRUM_STAGES.index(stage) + 1, len(SPECTRUM_STAGES))


def report_transport_finished(progress, realized):
    """Flush realized transport progress before population-wide spectrum preparation."""
    if progress is not None:
        getattr(progress, "finish_transport", progress)(realized, realized)


def _zone_transport(case, core):
    """Transport core and entrance-zone driver of a channeling case (None when off).

    Zone launches need counter-addressed streams, so a planar case runs on the
    per-electron CPU core unless CUDA was selected; an axial fibre case is CPU
    only (#994) and refuses CUDA before any work.
    """
    record = case.get("channeling")
    if record is None:
        return core, None
    if record.get("model") == "axial":
        if core == "cuda":
            raise AxialAdmissionError("axial fibre cases run on the CPU transport core only (#994)")
        from .axial import transport_axial_case

        return "per-electron", transport_axial_case
    from .channeling import transport_channeling_case

    return (core if core == "cuda" else "per-electron"), transport_channeling_case


def _resident_transport(case, core, channeling):
    """Whether CUDA rows may stay on the device (#905): not for the channeling
    zone/native join or coupled radiative cascades, which read rows on the host."""
    cascade_keys = ("secondary_threshold_eV", "pair_production_model", "positron_transport")
    cascade = any((v := case.get(key)) is not None and v is not False for key in cascade_keys)
    return core == "cuda" and not channeling and not ("radiative_model" in case and cascade)


def attach_primary_visits(case, segments):
    """Complete opt-in aperture transport before the trajectory snapshot."""
    record = case.get("photon_transport")
    if not record or not record["selection"].get("primary_reentry"):
        return
    from .photon_aperture import prepare_photon_case
    from .photon_primary import continue_primaries

    scene = prepare_photon_case(case)["stage"]
    segments["primary_visits"] = continue_primaries(segments, scene, int(case["seed"]))
