"""Public Python simulation entry points."""

import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import cache, partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from . import __version__
from ._backend import BACKEND
from ._mixed_elastic_policy import refuse_mixed_cxr
from ._numerics import Physics
from .campaign.kinematic_validity import case_kinematic_validity
from .campaign.lowering import build_case, build_sweep_cases, lower_simulation
from .campaign.lowering import scene_physics as scene_physics
from .campaign.model import (
    Numerics,
    Scene,
)
from .campaign.profiles import (
    case_bremsstrahlung_marker,
    case_characteristic_marker,
    case_content_key,
)
from .campaign.resolution import UNSET, ResolvedSimulation, _Unset, resolve_simulation
from .detectors import Detector
from .execution._host_run import check_host_resources, host_record, host_scope, run_parallel_case
from .instrument import (
    Acquisition,
    Filter,
    FilterPlate,
    NativeAcquisition,
    PixelScorer,
    PlanarDetector,
    ResolvedObservation,
)
from .instrument.observation import _aperture_payload, _array_identity, _emission_source_payload
from .instrument.slit_source import SlitSampling
from .materials import CATALOG, MediumSpec
from .materials._composition import resolve_composition
from .materials.photon_cross_sections import ATTENUATION_MODEL
from .montecarlo import Case, run_case
from .montecarlo.runner import cached_case_table_markers, case_table_markers, run_case_directions
from .montecarlo.runner.transport_options import (
    run_progress,
    stream_block_electrons,
    stream_memory_mib,
    stream_spill_policy,
    transport_tuning,
)
from .montecarlo.spectrum import (
    BREM_ENDF_PARSERPY_VERSION,
)
from .montecarlo.transport import STOPPING_MODEL
from .observations.plan import ObservationPlan, PixelSampling
from .observations.spec import Observation
from .quantum import Channeling
from .results.model import CxrSpectra, Result, SpectralDensity
from .results.temporal import TemporalIntensity

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._simulation_progress import SimulationProgress
    from .execution.host import HostResources
    from .execution.protocol import Executor


def _canonical_value(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _canonical_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {
            key: _canonical_value(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    raise TypeError(f"cannot canonicalize observation value {type(value).__name__}")


def _resolved_composition(material: str | MediumSpec) -> tuple[tuple[str, float], ...]:
    return resolve_composition(material, catalog=CATALOG)


def _observation_provenance(
    source_digest: str,
    scene: Scene,
    scorer: PixelScorer,
    coefficients: tuple[np.ndarray, ...],
) -> tuple[str, dict[str, Any]]:
    detector = scene.detector
    assert isinstance(detector, PlanarDetector)
    detector_payload = {
        "pose": _canonical_value(detector.pose),
        "size_mm": list(detector.size_mm or ()),
        "pixels": None if detector.pixels is None else _canonical_value(detector.pixels),
        "response": (
            None
            if detector.response is None
            else {
                "type": f"{type(detector.response).__module__}.{type(detector.response).__qualname__}",
                "config": _canonical_value(detector.response),
            }
        ),
    }
    from .instrument.geometry import _BooleanPlate, _CylinderPlate

    filters_payload = [
        {
            "composition": _canonical_value(_resolved_composition(plate.material)),
            "thickness_mm": plate.thickness_mm,
            "size_mm": list(plate.size_mm),
            **_aperture_payload(plate),
            **({"shape": "cylinder"} if isinstance(plate, _CylinderPlate) else {}),
            **({"solid": plate.solid} if isinstance(plate, _BooleanPlate) else {}),
            "pose": _canonical_value(plate.pose),
        }
        for plate in scene._photon_plates()
    ]
    payload = {
        "schema": "pyrite.observation.v1",
        "source_identity_digest": source_digest,
        "detector": detector_payload,
        "filters": filters_payload,
        "angular_shape": list(scorer.angular_shape),
        "attenuation_arrays": [_array_identity(array) for array in coefficients],
        "approximations": {
            "emission_source": _emission_source_payload(scorer),
            "pixel_sampling": "centre-ray",
            "filter_interactions": "primary-attenuation-only",
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), payload


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@cache
def source_git_state() -> tuple[str | None, bool | None]:
    """Return ``(git_sha, git_dirty)`` of the source checkout, or ``(None, None)``.

    Only a checkout whose top level is this package's own repository counts, so
    an installed wheel sitting inside some unrelated project's git tree reports
    nulls instead of that project's revision. Cached per process: the code does
    not change under a running interpreter.
    """
    root = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != root:
        return None, None
    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    if sha is None or status is None:
        return None, None
    return sha, bool(status)


def _lattice_share_provenance(case) -> dict[str, str]:
    from .montecarlo.runner.lattice_share import lattice_share_applies
    from .montecarlo.spectrum.brem_lattice_share import lattice_share_model

    return (
        {"brem_lattice_share_model": lattice_share_model(case.get("bremsstrahlung_model"))}
        if lattice_share_applies(case)
        else {}
    )


def run_provenance(
    case: Case | Mapping[str, Any],
    xsgen_tables: Mapping[str, str] | None,
    numerics: Numerics | None = None,
):
    """Software, backend, and physics-model provenance of one transport case.

    Shared by :func:`simulate` results and persisted observations, so every
    producer records the same keys. ``git_sha``/``git_dirty`` identify the
    source checkout and are ``None`` outside one (for example an installed wheel).
    ``transport_precision`` (#838) records the CUDA kernel precision policy,
    from ``numerics``' ``KernelTuning.transport.precision`` when given.
    ``math`` (#1468) records the case's math mode and the stack that shapes
    its floating-point results: Numba version, SVML state, host CPU and its
    vector features, and the GPU model (``None`` on the CPU). It also records
    the producer process's initialized Numba threading layer, if any.
    ``continuum_scoring`` (#1574) records the requested FP64 BremsLib fusion
    mode and exact-zero share switch; they change reduction order, not identity.
    """
    import numba

    from ._math_mode import case_math_mode, math_provenance
    from .campaign.physics_view import resolved_physics_view
    from .montecarlo._lockstep import LOCKSTEP_BLOCK_MODEL
    from .montecarlo.runner.transport_options import transport_kernel_tuning
    from .montecarlo.spectrum._brem_fp64_fused import continuum_scoring_provenance
    from .montecarlo.transport.precision import precision_provenance

    try:
        threading_layer = numba.threading_layer()
    except ValueError:
        threading_layer = None

    git_sha, git_dirty = source_git_state()
    precision = getattr(transport_kernel_tuning(numerics), "precision", None)
    if case.get("cone_split") is not None:
        precision = "fp64"
    return {
        "resolved_physics": json.loads(
            resolved_physics_view(case, table_markers=xsgen_tables or {}).to_json()
        ),
        "kinematic_validity": case_kinematic_validity(case),
        "xsgen_tables": xsgen_tables,
        "stopping_model": STOPPING_MODEL,
        "characteristic_model": case_characteristic_marker(case),
        "attenuation_model": ATTENUATION_MODEL,
        "bremsstrahlung_model": case_bremsstrahlung_marker(case),
        **_lattice_share_provenance(case),
        "backend": BACKEND.name,
        "device": BACKEND.device,
        "lockstep_block_model": LOCKSTEP_BLOCK_MODEL,
        "transport_precision": precision_provenance(BACKEND.name, precision),
        "math": {
            **math_provenance(
                case_math_mode(case),
                gpu_model=None if BACKEND.name == "cpu" else BACKEND.device.name,
            ),
            "numba_threading_layer": threading_layer,
        },
        "continuum_scoring": continuum_scoring_provenance(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "versions": {
            "pyrite": __version__,
            "numpy": np.__version__,
            "xraydb": _package_version("xraydb"),
            "endf-parserpy": BREM_ENDF_PARSERPY_VERSION,
        },
    }


def build_configured_cases(
    old_sweep: Any, settings: Any, *, check_kinematic_validity: bool = True
) -> list[Case]:
    """Lower a configured `campaign.sweep.Sweep`/`Settings` pair to cases.

    This is the production path `pyrite scan` and `pyrite material blaze` take,
    not a compatibility shim: `runs.scan` and `runs.blaze` both default their
    `build_cases` hook to it. The pair it accepts is the config-driven campaign
    description assembled from the `data/catalog/` material catalog, which is why the lowering
    lives behind one named function rather than in each runner.
    """
    from .campaign.legacy import adapt_configured_sweep

    return build_sweep_cases(
        adapt_configured_sweep(old_sweep, settings),
        check_kinematic_validity=check_kinematic_validity,
    )


def simulate(
    beam: Any,
    target: Any = None,
    detector: Detector | PlanarDetector | None = None,
    *,
    physics: Physics | None = None,
    numerics: Numerics | None = None,
    filters: tuple[FilterPlate | Filter, ...] | None = None,
    acquisition: Acquisition | NativeAcquisition | None = None,
    channeling: Channeling | _Unset | None = UNSET,
    observation: Observation | None = None,
    executor: "Executor | None" = None,
    progress: "Callable[[SimulationProgress], None] | None" = None,
    resources: "HostResources | None" = None,
    finite_screen: Mapping[str, Any] | None = None,
) -> Result:
    """Simulate one scene without reading or writing a checkpoint.

    A scalar :class:`Detector` returns response-free source photon densities
    per incident electron per eV per sr. With a :class:`PlanarDetector`, the
    scalar arrays are filter-attenuated, solid-angle-weighted observation
    averages in the same per-sr units. Selected spatial spectra include pixel
    solid angle and are accepted flux per incident electron per eV. Detector
    response remains an explicit read-time operation.

    Parameters
    ----------
    beam
        Scalar :class:`~pyrite.Beam` description, or a complete
        :class:`~pyrite.Scene`. With a scene, omit target, detector, filters
        and acquisition; physics, numerics and channeling may override its settings.
    target
        Scalar :class:`~pyrite.Target`, :class:`~pyrite.geometry.Slab` or :class:`~pyrite.geometry.Stack`.
    detector
        Scalar detector model or physical :class:`~pyrite.detectors.PlanarDetector`.
    physics
        Emission and interaction models. ``None`` uses the scene's settings,
        or :class:`~pyrite.Physics` for a component call.
    numerics
        Sampling and execution controls. ``None`` uses the scene's settings,
        or :class:`~pyrite.Numerics` for a component call.
    filters
        Ordered ``Filter``, ``FilterPlate`` or :class:`~pyrite.geometry.Slit` values
        before a physical planar detector.
    acquisition
        Concrete reporting edges or an ``Acquisition.native(...)`` request;
        requires a physical pixel detector with native response scoring.
    channeling
        Opt-in :class:`~pyrite.quantum.Channeling` zone. Omit to inherit
        ``Scene.channeling``; explicit ``None`` disables the scene's zone.
        Unsupported model combinations refuse before transport. Component
        calls default to no channeling.
    observation
        Independent response, acquisition and numerical sampling request.
        References the scene's detector or supplies a virtual angular detector.
        Conflicting embedded legacy settings raise before transport.
    executor
        Optional existing :class:`~pyrite.execution.Executor` scheduler. Omit
        for the historical in-process path. Requires automatic transport-core
        selection; distributed executors may write their configured worker
        artifacts, but never simulation checkpoints. Scheduler selection is
        recorded separately from scientific identity. An executor that pins an
        admitted numerical realization adds its versioned case marker before
        computing identity; ordinary executors leave case identity unchanged.
    progress
        Optional experimental callback receiving
        :class:`~pyrite.phases.SimulationProgress` after each transport batch
        and spectrum stage of an in-process run, plus rate-limited in-stage
        updates (``stage_fraction``, ``detail``) during spectral scoring;
        executor workers send none. It never changes results.
    resources
        Optional experimental :class:`~pyrite.execution.HostResources`: CPU
        transport workers, native thread cap and host-memory limits of this
        in-process run. Multiple workers support fixed-count lockstep and
        per-electron CPU transport. The resolved settings are recorded in
        ``provenance["host_execution"]`` and stay out of case identity.
        Use without ``executor``.
    finite_screen
        Experimental, optional Green collection options for a separate
        ideal conducting disc or upstream aperture. Supply a realized bunch,
        energy nodes in eV, screen and detector geometry, and relative
        pitch and energy tolerances. Set ``auto_grid=True`` in the mapping
        to select the spatial grid and resolve the band from its endpoints,
        or supply ``nx``, ``ny``, ``dx_m`` and ``dy_m`` for square pixels. Optional
        ``max_retries`` permits further refinement (default zero). Requires
        a scalar detector and joined in-process midpoint histories without
        planar TR. Returns photons per eV per pulse and convergence checks
        in ``Result.finite_screen``. Failed checks raise ValueError.

    Returns
    -------
    Result
        In-memory spectra, resolved case, provenance, and optional spatial data.

    Raises
    ------
    TypeError
        If components or numerics have incompatible types.
    ValueError
        If scene geometry or requested backend is inconsistent.

    Notes
    -----
    This function performs no checkpoint I/O.
    """
    request = resolve_simulation(
        beam,
        target,
        detector,
        physics=physics,
        numerics=numerics,
        filters=filters,
        acquisition=acquisition,
        channeling=channeling,
        observation=observation,
        executor=executor,
        require_detector=True,
    )
    scene, resolved_numerics = request.scene, request.numerics
    streaming = (
        stream_block_electrons(resolved_numerics) is not None
        or stream_memory_mib(resolved_numerics) is not None
    )
    check_host_resources(
        resources,
        executor=request.executor,
        planar=isinstance(scene.detector, PlanarDetector),
        transport_core=resolved_numerics.execution.transport_core,
        streaming=streaming,
    )
    if finite_screen is not None and (
        isinstance(scene.detector, PlanarDetector)
        or request.executor is not None
        or streaming
        or (resources is not None and resources.cpu_workers > 1)
    ):
        raise ValueError(
            "finite_screen requires a scalar detector and joined in-process histories "
            "without an executor, streaming or parallel workers"
        )
    with host_scope(resources):
        return _simulate_resolved(request, progress, resources, finite_screen)


def _simulate_resolved(request: ResolvedSimulation, progress, resources, finite_screen) -> Result:
    """:func:`simulate` after resolution, inside its host-resource scope."""
    scene, resolved_numerics = request.scene, request.numerics
    case, xsgen_tables = _source_case(request)
    refuse_mixed_cxr(case)  # before transport; the line scorer refuses it too
    if isinstance(scene.detector, PlanarDetector):
        if resolved_numerics.radiation.cxr_stokes:
            raise ValueError("cxr_stokes requires a scalar observation direction")
        if resolved_numerics.radiation.temporal_profile:
            raise ValueError("temporal_profile currently requires a scalar Detector")
        with run_progress(progress):
            if resources is None:
                return _simulate_planar(request, case, xsgen_tables)
            return _simulate_planar(
                request, case, xsgen_tables, host_execution=host_record(resources)
            )
    if resources is not None and resources.cpu_workers > 1:
        with transport_tuning(resolved_numerics, streaming=True), run_progress(progress):
            output = run_parallel_case(
                resources, case, transport_core=resolved_numerics.execution.transport_core
            )
    elif request.executor is None:
        block = stream_block_electrons(resolved_numerics)
        memory = stream_memory_mib(resolved_numerics)
        spill = stream_spill_policy(resolved_numerics)
        if spill is not None:
            spill.check_writable()
        with transport_tuning(resolved_numerics, streaming=True), run_progress(progress):
            if block is None and memory is None:
                core = resolved_numerics.execution.transport_core
                options: dict[str, Any] = dict(_resident_rows(case, core))
                if finite_screen is not None:
                    options["finite_screen"] = finite_screen
                output = run_case(case, transport_core=core, **options)
            else:
                from .montecarlo.runner.stream_sizing import MemoryBlockSizer
                from .montecarlo.runner.streamed_scoring import run_case_streamed

                sizing = (
                    block
                    if memory is None
                    else MemoryBlockSizer(memory, resolved_numerics.execution.transport)
                )
                output = run_case_streamed(
                    case,
                    sizing,
                    segment_target=resolved_numerics.execution.stream_block_segments,
                    transport_core=resolved_numerics.execution.transport_core,
                    spill=spill,
                )
    else:
        from .execution._simulation import execute_simulation

        output = execute_simulation(request.executor, case, xsgen_tables)
    if resources is not None and "host_execution" not in output:
        output = {**output, "host_execution": host_record(resources)}
    return _scalar_result(request, case, xsgen_tables, output)


def _resident_rows(case: Case, transport_core: str) -> dict[str, bool]:
    """``run_case`` keywords keeping a CUDA-core case's rows on the device (#1704).

    Mirrors ``run_cases`` (``run.serial(keep_segments_on_device=True)`` for a
    CUDA run): transport and scoring share this process, so CUDA rows feed the
    spectrum kernels in place instead of a host join and re-stage. Other cores
    pass nothing (``host_pass`` refuses residency off CUDA), as does a non-CuPy
    spectrum backend, which cannot read device rows. Transport and spectrum
    allocation failures still fall back to host rows; the line-grid resolution
    between them does not, as in ``run_cases``.
    """
    from ._backend import CUPY_BACKENDS
    from .montecarlo import runner

    if not (runner._RESOURCE_POLICY.gpu and runner.BACKEND.name in CUPY_BACKENDS):
        return {}
    if runner._case_transport_core(case, transport_core) != "cuda":
        return {}
    return {"keep_segments_on_device": True}


def _line_sampling(case: Case, energy_eV: object) -> tuple[dict[str, Any], dict[str, Any]]:
    """Declared sampling of the incoherent CXR and characteristic producers.

    The characteristic kernel always writes bin means, and incoherent PXR/CBS
    does under ``line_quadrature="bin-mean"``, both on the 0 eV-clamped
    midpoint edges of ``characteristic._energy_bin_edges_and_widths``. Other
    families are node samples. Producers declare this; it is never inferred.
    """
    from .results.spectral_support import _declared_line_sampling

    return _declared_line_sampling(case.get("line_quadrature"), energy_eV)


def _scalar_result(
    request: ResolvedSimulation,
    case: Case,
    xsgen_tables: dict[str, str],
    output: Mapping[str, Any],
    numerics: Numerics | None = None,
) -> Result:
    """``Result`` of one scalar-detector ``run_case`` output; shared with :mod:`pyrite.scoring`."""
    scene = request.scene
    resolved_numerics = request.numerics if numerics is None else numerics
    return _case_result(
        case,
        xsgen_tables,
        output,
        brem_source=cast(str, scene.physics.brem_source),
        numerics=resolved_numerics,
        provenance={**request.composition_provenance, "scene": scene},
    )


def _case_result(
    case: Case,
    xsgen_tables: Mapping[str, str],
    output: Mapping[str, Any],
    *,
    brem_source: str,
    numerics: Numerics | None,
    provenance: Mapping[str, Any],
) -> Result:
    """Scalar ``Result`` of one spectrum-phase output; ``provenance`` leads the record."""
    resolved_numerics = numerics
    background_energy = output.get("E_grid_brem", output["E_grid"])
    background = output.get("brem_wide", output["brem"])
    if brem_source != "mc":
        background = np.zeros_like(background)
    coherent = output.get("spec_coherent")
    characteristic = output.get("spec_characteristic")
    channeling = output.get("spec_channeling")
    transition = output.get("spec_transition")
    cxr_sampling, line_sampling = _line_sampling(case, output["E_grid"])
    return Result(
        optical=output.get("optical"),
        cxr=CxrSpectra(
            SpectralDensity(output["E_grid"], output["spec"], **cxr_sampling),
            None if coherent is None else SpectralDensity(output["E_grid"], coherent),
            incoherent_stokes=output.get("spec_stokes"),
            coherent_stokes=output.get("spec_coherent_stokes"),
        ),
        brem=SpectralDensity(background_energy, background),
        characteristic=(
            None
            if characteristic is None
            else SpectralDensity(output["E_grid"], characteristic, **line_sampling)
        ),
        channeling=(None if channeling is None else SpectralDensity(output["E_grid"], channeling)),
        transition=(None if transition is None else SpectralDensity(output["E_grid"], transition)),
        finite_screen=output.get("finite_screen"),
        temporal=(
            None
            if "temporal_t_fs" not in output
            else TemporalIntensity(
                time_fs=output["temporal_t_fs"],
                incoherent=output["temporal_intensity"],
                coherent=output.get("temporal_intensity_coherent"),
            )
        ),
        case=case,
        provenance={
            **provenance,
            "numerics": resolved_numerics,
            "identity_digest": case_content_key(case, xsgen_tables=xsgen_tables),
            # Automatic case-local line grids (issue #101): the policy is what
            # identity hashes, the resolved record is what the run actually
            # sampled. Both absent for an explicit or stored grid.
            **_cxr_grid_provenance(case, output),
            **{key: output[key] for key in _SAMPLING_RECORDS if key in output},
            # Allocation retries ran smaller chunks than requested; absent when none.
            **(
                {"spectrum_recovery": {k: output[k] for k in _RECOVERY_KEYS if k in output}}
                if output.get("_gpu_oom_retries")
                or ("_recovery_path" in output and output["_recovery_path"] != "device_spectrum")
                else {}
            ),
            **({"host_execution": output["host_execution"]} if "host_execution" in output else {}),
            # Channeling-zone fates and angles (#506); absent when off.
            **({"channeling": output["channeling"]} if "channeling" in output else {}),
            **run_provenance(case, xsgen_tables, resolved_numerics),
            **_photon_isolation_provenance(case, output),
        },
    )


#: Optional sampling records passed through to provenance, in record order.
_SAMPLING_RECORDS = (
    "adaptive_sampling",
    "line_roulette",
    "cone_split",
    "entry_sampling",
    "absorption_pruning",
    "reflection_selection",
    "brem_lattice_share",
)

_RECOVERY_KEYS = (
    "_gpu_oom_retries",
    "_recovery_path",
    "_attempted_spec_chunk",
    "_effective_spec_chunk",
    "_attempted_brem_chunk",
    "_effective_brem_chunk",
    "_attempted_characteristic_chunk",
    "_effective_characteristic_chunk",
    "_brem_photon_block",
)


def _source_case(request: ResolvedSimulation) -> tuple[Case, dict[str, str]]:
    """Lower a resolved request and prepare its cross-section table markers."""
    case = lower_simulation(request)
    from .campaign.realization import prepare_executor_case

    case = prepare_executor_case(request.executor, case)
    return case, case_table_markers(case)


def source_content_key_fn():
    """Per-case source content key for a batch of cases, e.g. a sweep.

    The key :func:`simulate` records as ``identity_digest`` for the same case:
    both hash the tables the case itself reads (:func:`case_table_markers`),
    never a dataset's union of table markers (#191). Table resolution is
    memoized per call, so take one per run.
    """
    table_markers = cached_case_table_markers()

    def content_key(case: Case | Mapping[str, Any]) -> str:
        return case_content_key(case, xsgen_tables=table_markers(case))

    return content_key


def observation_plan(
    scene: Scene,
    numerics: Numerics,
    *,
    physics: Physics | None = None,
    channeling: Channeling | _Unset | None = UNSET,
    observation: Observation | None = None,
) -> ObservationPlan:
    """Plan ``scene``'s counting observation without running transport.

    The plan carries the same source content key, sample-frame directions,
    and identity inputs :func:`simulate` uses, so a stored observation it
    recognises is exactly one ``simulate`` would produce.

    Raises
    ------
    ValueError
        If ``scene`` lacks a pixelated detector or an acquisition.
    """
    request = resolve_simulation(
        scene, numerics=numerics, physics=physics, channeling=channeling, observation=observation
    )
    scene = request.scene
    detector = scene.detector
    if not isinstance(detector, PlanarDetector) or scene.acquisition is None:
        raise ValueError("observation production requires a pixelated detector and acquisition")
    case, xsgen_tables = _source_case(request)
    return ObservationPlan(
        ResolvedObservation(
            detector=detector,
            scorer=_detector_scorer(detector, case),
            filters=scene.filter_plates,
            acquisition=scene.acquisition,
        ),
        source_identity_digest=case_content_key(case, xsgen_tables=xsgen_tables),
        tilt_deg=float(case.get("tilt_deg", 0.0)),
        tilt_azim_deg=float(case.get("tilt_azim_deg", 0.0)),
        rep_rate_hz=scene.beam.rep_rate_hz,
        bunch_charge_pc=scene.beam.bunch_charge_pc,
        emission=request.physics.emission_policy,
        brem_source=cast(str, request.physics.brem_source),
        line_quadrature=case.get("line_quadrature"),
    )


def _detector_scorer(detector: PlanarDetector, case: Case) -> PixelScorer:
    """The detector's scorer; a pixel-free detector scores one whole-face tile."""
    scorer = detector.scorer
    if isinstance(scorer, SlitSampling):
        scorer._check_case(case)
    return PixelScorer() if scorer is None else scorer


def _cxr_grid_provenance(case, output) -> dict[str, object]:
    """Line-data coverage and any automatically resolved grid provenance.

    Records the policy, the per-observable tolerances, the configuration source
    of each, and the resolved coordinate set -- the provenance half of #101's
    "record resolved policy, tolerance, coordinate set, and configuration
    source". The identity half is that the policy sits in the case payload, so
    ``case_content_key`` already moves when any of it moves.
    """
    provenance: dict[str, object] = {}
    if "line_data_coverage" in output:
        provenance["line_data_coverage"] = output["line_data_coverage"]
    policy = case.get("line_grid_policy")
    if policy is None:
        return provenance
    provenance["line_grid_policy"] = policy
    resolved = output.get("line_grid_resolved")
    if resolved is not None:
        provenance["line_grid_resolved"] = resolved
    return provenance


def _simulate_planar(
    request: ResolvedSimulation,
    case: Case,
    xsgen_tables: Mapping[str, str],
    directional: "Callable[[np.ndarray], dict[str, Any]] | None" = None,
    host_execution: dict[str, Any] | None = None,
) -> Result:
    """Planar-detector ``Result``; ``directional(directions)`` scores a kept transport.

    ``None`` transports here; :func:`pyrite.score_spectra` supplies its own.
    """
    scene, numerics = request.scene, request.numerics
    if directional is None:
        directional = partial(_execute_planar, request, case, xsgen_tables)
    detector = scene.detector
    assert isinstance(detector, PlanarDetector)
    scorer = _detector_scorer(detector, case)
    source_digest = case_content_key(case, xsgen_tables=xsgen_tables)
    tilt_deg = float(case.get("tilt_deg", 0.0))
    tilt_azim_deg = float(case.get("tilt_azim_deg", 0.0))
    identity_provenance: dict[str, Any] = {}
    if scene.acquisition is None or case.get("photon_transport") is not None:
        if isinstance(scorer, SlitSampling):
            scorer._check_plates(scene._photon_plates())
        sampling = PixelSampling.for_scorer(detector, scorer)
        directions = sampling.directions_sample(tilt_deg=tilt_deg, tilt_azim_deg=tilt_azim_deg)
        output = directional(directions)
        spatial = sampling.spatial(
            output,
            detector=detector,
            filters=scene._photon_plates(),
            brem_source=cast(str, scene.physics.brem_source),
            reconstruction=scorer.reconstruction,
            line_quadrature=case.get("line_quadrature"),
        )
        observation_digest, observation = _observation_provenance(
            source_digest,
            scene,
            scorer,
            (spatial.cxr.mu_by_filter_inv_mm, spatial.brem.mu_by_filter_inv_mm),
        )
    else:
        plan = ObservationPlan(
            ResolvedObservation(
                detector=detector,
                scorer=scorer,
                filters=scene.filter_plates,
                acquisition=scene.acquisition,
            ),
            source_identity_digest=source_digest,
            tilt_deg=tilt_deg,
            tilt_azim_deg=tilt_azim_deg,
            rep_rate_hz=scene.beam.rep_rate_hz,
            bunch_charge_pc=scene.beam.bunch_charge_pc,
            emission=scene.physics.emission_policy,
            brem_source=cast(str, scene.physics.brem_source),
            line_quadrature=case.get("line_quadrature"),
        )
        output = directional(plan.directions_sample)
        stored = plan.assemble(output, provenance={})
        spatial = stored.spatial
        observation_digest = stored.digest
        observation = dict(stored.identity.payload)
        identity_provenance = {
            **stored.provenance,
            "true_spatial_digest": stored.identity.true_spatial_digest,
            "response_digest": stored.identity.response_digest,
            "acquisition_digest": stored.identity.acquisition_digest,
        }
    energy = spatial.cxr.energy_eV
    background_energy = spatial.brem.energy_eV
    coherent = spatial.coherent_cxr
    coherent_average = None if coherent is None else spatial.average_density("coherent")
    characteristic_average = spatial.average_density("characteristic")
    channeling_average = (
        None if spatial.channeling is None else spatial.average_density("channeling")
    )
    transition_average = (
        None if spatial.transition is None else spatial.average_density("transition")
    )
    cxr_sampling, line_sampling = _line_sampling(case, energy)
    return Result(
        optical=output.get("optical"),
        cxr=CxrSpectra(
            SpectralDensity(
                energy, spatial.average_density("cxr"), "observation-average", **cxr_sampling
            ),
            None
            if coherent_average is None
            else SpectralDensity(energy, coherent_average, "observation-average"),
        ),
        brem=SpectralDensity(
            background_energy, spatial.average_density("brem"), "observation-average"
        ),
        characteristic=SpectralDensity(
            energy, characteristic_average, "observation-average", **line_sampling
        ),
        channeling=(
            None
            if channeling_average is None
            else SpectralDensity(energy, channeling_average, "observation-average")
        ),
        transition=(
            None
            if transition_average is None
            else SpectralDensity(energy, transition_average, "observation-average")
        ),
        case=case,
        provenance={
            **request.composition_provenance,
            "scene": scene,
            "numerics": numerics,
            "identity_digest": source_digest,
            **_cxr_grid_provenance(case, output),
            **({} if host_execution is None else {"host_execution": host_execution}),
            "observation_identity_digest": observation_digest,
            "observation": observation,
            **identity_provenance,
            **(
                {
                    "photon_aperture_identity_digest": output["photon_aperture"]["metadata"][
                        "observation_identity_digest"
                    ]
                }
                if "photon_aperture" in output
                else {}
            ),
            **run_provenance(case, xsgen_tables, request.numerics),
            **_photon_isolation_provenance(case, output),
        },
        spatial=(
            spatial
            if detector.pixels is not None
            or scene.acquisition is not None
            or spatial.optical is not None
            else None
        ),
        aperture=_aperture_result(output),
    )


def _photon_isolation_provenance(case, output):
    if (
        decision := output.get(
            "photon_reflection_isolation", case.get("photon_reflection_isolation")
        )
    ) is None:
        return {}
    return {"photon_reflection_isolation": decision}


def _aperture_result(output):
    from .results.aperture import aperture_from_payload

    return aperture_from_payload(output.get("photon_aperture"))


def _execute_planar(
    request: ResolvedSimulation, case: Case, xsgen_tables: Mapping[str, str], directions: np.ndarray
) -> dict[str, Any]:
    if request.executor is None:
        with transport_tuning(request.numerics):
            return run_case_directions(
                case, directions, transport_core=request.numerics.execution.transport_core
            )
    from .execution._simulation import execute_simulation

    return execute_simulation(request.executor, case, xsgen_tables, directions=directions)


__all__ = ["build_case", "build_configured_cases", "build_sweep_cases", "simulate"]
