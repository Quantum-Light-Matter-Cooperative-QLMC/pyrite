from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._energy_bins import EnergyBins
from .._math_mode import resolve_math_mode
from .._mixed_elastic_policy import refuse_mixed_cxr
from .._numerics import Numerics, Physics
from .._precision import DEFAULT_JOINT_HISTORY_PRECISION, covers_default_spectral_range
from .._sampling import FixedSampling, case_budget
from .._spectral_precision import supports_spectral_precision
from ..instrument import PlanarDetector
from ..montecarlo import Case
from ..observations.plan import PixelSampling
from ..observations.spec import Observation
from ..quantum import Channeling
from .channeling_cases import resolve_channeling
from .cherenkov_cases import optical_record
from .reflection_selection import reflection_controls
from .resolution import UNSET, ResolvedSimulation, _Unset, resolve_models, resolve_simulation
from .transition_cases import (
    resolve_dynamical_diffraction,
    resolve_shell_ionization,
    resolve_transition_radiation,
    resolve_transport_mode,
)

if TYPE_CHECKING:
    from .model import Scene, Sweep
from .sweep import SourceDirection, build_cases
from .sweep import Sweep as LegacySweep


def scene_physics(scene: Scene, numerics: Numerics) -> Physics:
    """Compatibility accessor for the shared model-resolution boundary."""
    return resolve_models(scene, numerics)[0]


def build_case(
    scene: Scene,
    numerics: Numerics | None = None,
    *,
    physics: Physics | None = None,
    channeling: Channeling | _Unset | None = UNSET,
    observation: Observation | None = None,
) -> Case:
    """Resolve and lower one scene to the existing typed transport input.

    Explicit physics/numerics override legacy scene settings. Omitted channeling
    inherits ``Scene.channeling``; explicit ``None`` disables the channeling setup.
    """
    return lower_simulation(
        resolve_simulation(
            scene,
            numerics=numerics,
            physics=physics,
            channeling=channeling,
            observation=observation,
        )
    )


def lower_simulation(request: ResolvedSimulation) -> Case:
    """Lower effective settings without repeating defaults or model validation."""
    scene, physics, numerics = request.scene, request.physics, request.numerics
    convergence = reflection_controls(numerics, physics, scene.channeling)
    scalar_detector = (
        scene.detector.scalar_detector()
        if isinstance(scene.detector, PlanarDetector)
        else (SourceDirection() if scene.detector is None else scene.detector)
    )
    target = scene.target_spec
    legacy = LegacySweep(
        material=target.material,
        beam=(
            replace(scene.beam, state=None).to_spec()
            if scene.beam.state is not None
            else scene.beam.to_spec()
        ),
        target=target,
        mosaic_grade=target.mosaic_grade,
        mosaic_fwhm_deg=target.mosaic_fwhm_deg,
        detector=scalar_detector,
        energy_bins=numerics.radiation.energy_bins or EnergyBins(),
        cxr_grid_policy=_with_line_resolution(None, numerics),
        n_families=convergence.n_families,
        max_reflections=convergence.max_reflections,
        line_yield_tolerance=convergence.line_yield_tolerance,
        cxr_fiber=numerics.radiation.cxr_reflections.fiber,
        spec_chunk=numerics.execution.cxr_chunk,
        brem_chunk=numerics.execution.brem_chunk,
        mosaic_route=convergence.mosaic_route,
        mosaic_nodes=convergence.mosaic_nodes,
    )
    n_electrons, n_electrons_brem, precision = case_budget(numerics.sampling)
    cases = build_cases(
        legacy,
        n_electrons=n_electrons,
        n_electrons_brem=n_electrons_brem,
        coherent_emission=physics.coherent_emission,
        temporal_profile=numerics.radiation.temporal_profile,
        straggling=physics.straggling,
        energy_model=numerics.transport.energy_model,
        max_dE_frac=numerics.transport.max_dE_frac,
        inelastic_model=physics.inelastic_model,
        inelastic_cutoff_eV=physics.inelastic_cutoff_eV,
        secondary_threshold_eV=physics.secondary_threshold_eV,
        elastic_model=physics.elastic_model,
        bremsstrahlung_model=physics.bremsstrahlung_model,
        radiative_model=physics.radiative_model,
        radiative_cutoff_eV=physics.radiative_cutoff_eV,
        pair_production_model=physics.pair_production_model,
        positron_transport=physics.positron_transport,
        atomic_electron_deflection=physics.atomic_electron_deflection,
        precision=precision,
        check_kinematic_validity=False,
        cxr_source=cast(str, physics.cxr_source),
        cherenkov=optical_record(request.scene, physics),
    )
    if len(cases) != 1:  # Scene rejects every implicit multi-value field.
        raise RuntimeError(f"one Scene lowered to {len(cases)} cases")
    # Opt-in channeling zone (#506) and TR component (#103): "off" is unchanged.
    cases = resolve_shell_ionization(resolve_transition_radiation(cases, physics), physics)
    cases = resolve_transport_mode(cases, physics)
    case = resolve_channeling(
        cases, scene.channeling, directional=isinstance(scene.detector, PlanarDetector)
    )[0]
    if scene.beam.state is not None:
        from ..montecarlo.channeling.planar_injection import source_record

        case = replace(case, channeling_source=source_record(scene.beam.state))
    case = _with_run_options([case], numerics)[0]
    from .photon_cases import resolve_photon_transport

    case = resolve_photon_transport(scene, case, numerics)
    case = resolve_dynamical_diffraction(
        case, lambda: _observation_directions(scene.detector, case)
    )
    if _uses_default_spectral_precision(request, case):
        policy = DEFAULT_JOINT_HISTORY_PRECISION
        return replace(
            case,
            Ne=policy.max_histories,
            Ne_brem=policy.max_histories,
            adaptive_precision=policy.to_dict(),
        )
    return case


def _observation_directions(detector, case):
    """Actual detector tile rays, in the same sample frame as the Maxwell solve."""
    if not isinstance(detector, PlanarDetector):
        return None
    shape = (1, 1) if detector.scorer is None else detector.scorer.angular_shape
    return PixelSampling.of(detector, shape).directions_sample(
        tilt_deg=case["tilt_deg"], tilt_azim_deg=case["tilt_azim_deg"]
    )


def _uses_default_spectral_precision(request: ResolvedSimulation, case: Case) -> bool:
    sampling = request.numerics.sampling
    if (
        not isinstance(sampling, FixedSampling)
        or not sampling._implicit
        or request.scene.detector is None
        or isinstance(request.scene.detector, PlanarDetector)
        or request.numerics.execution.transport_core == "lockstep"
        or not supports_spectral_precision(case)
    ):
        return False
    if any(
        case.get(key)
        for key in (
            "coherent_emission",
            "channeling",
            "transition_radiation",
            "temporal_profile",
            "gdf_source",
            "groove_spacing_ang",
            "photon_transport",
        )
    ):
        return False
    bandwidth = (case.get("line_grid_policy") or {}).get("bandwidth")
    return bool(
        bandwidth and covers_default_spectral_range(bandwidth["start_eV"], bandwidth["stop_eV"])
    )


def _with_line_resolution(
    policy: dict[str, Any] | None, numerics: Numerics
) -> dict[str, Any] | None:
    """``policy`` with ``Numerics.radiation.line_resolution`` as its per-call resolution (#1214).

    ``None`` leaves the policy untouched, so the default adds no identity key.
    """
    if numerics.radiation.line_resolution is None:
        return policy
    return {**(policy or {}), "resolution": numerics.radiation.line_resolution}


def _with_run_options(cases: list[Case], numerics: Numerics) -> list[Case]:
    """Apply the seed stream, opt-in estimators, absorption pruning, chunk and math mode.

    Replacing re-runs case validation, which refuses non-additive line routes.
    """
    if numerics.seed is not None:
        cases = [replace(case, seed=numerics.seed + index) for index, case in enumerate(cases)]
    estimators = numerics.variance_reduction
    if estimators.line_roulette is not None and estimators.cone_split is not None:
        # Both policies validate their joint case; never construct a half-enabled case.
        roulette = estimators.line_roulette.to_dict()
        splitting = estimators.cone_split.to_dict()
        cases = [replace(case, line_roulette=roulette, cone_split=splitting) for case in cases]
    elif estimators.line_roulette is not None:
        record = estimators.line_roulette.to_dict()
        cases = [replace(case, line_roulette=record) for case in cases]
    elif estimators.cone_split is not None:
        record = estimators.cone_split.to_dict()
        cases = [replace(case, cone_split=record) for case in cases]
    if estimators.absorption_pruning is not None:  # #1568, scoring-only approximation
        pruning = estimators.absorption_pruning.to_dict()
        cases = [replace(case, absorption_pruning=pruning) for case in cases]
    if estimators.entry_sampling is not None:  # #1898, scrambled Sobol entrance
        entry = estimators.entry_sampling.to_dict()
        cases = [replace(case, entry_sampling=entry) for case in cases]
    # Execution-only (#1455): a case key, never in content or dataset identity.
    execution = numerics.execution
    chunk = execution.characteristic_chunk
    if chunk is not None:
        cases = [replace(case, characteristic_chunk=chunk) for case in cases]
    # Math mode (#1468): the one resolution point. "fast" enters identity;
    # "reproducible" stays absent so existing keys are unchanged.
    if resolve_math_mode(execution.math).mode == "fast":
        cases = [replace(case, math="fast") for case in cases]
    if numerics.radiation.cxr_stokes:
        cases = [replace(case, cxr_stokes=True) for case in cases]
    return cases


def _kept_brem_band(old_sweep: LegacySweep, energy_bins: EnergyBins) -> bool:
    """True while the replacement bins still carry the catalog's own brem band."""
    new, old = energy_bins.brem, old_sweep.energy_bins.brem
    if not old_sweep.brem_band or new is None or old is None:
        return old_sweep.brem_band and new is old
    return bool(np.array_equal(new, old))


def build_sweep_cases(
    sweep: Sweep,
    numerics: Numerics | None = None,
    *,
    physics: Physics | None = None,
    channeling: Channeling | _Unset | None = UNSET,
    observation: Observation | None = None,
    check_kinematic_validity: bool = True,
) -> list[Case]:
    """Lower a public sweep; preserve exact D7 expansion for converted sweeps."""
    if sweep._legacy_source is not None:
        old_sweep, settings = sweep._legacy_source
        request = resolve_simulation(
            sweep.base,
            numerics=numerics,
            physics=physics,
            channeling=channeling,
            observation=observation,
        )
        physics, resolved_numerics = request.physics, request.numerics
        refuse_mixed_cxr({"transport_mode": physics.transport_mode})  # one physics, every case
        if physics.photon_transport is not None:
            raise ValueError(
                "photon transport currently requires a scalar Scene; sweeps are unsupported"
            )
        if observation is not None:
            for _, point in sweep.expand():
                resolve_simulation(
                    point,
                    numerics=request.scene.numerics,
                    physics=request.scene.physics,
                    channeling=request.scene.channeling,
                    observation=observation,
                )
            detector = request.scene.detector
            old_sweep = replace(
                old_sweep,
                detector=(
                    detector.scalar_detector() if isinstance(detector, PlanarDetector) else detector
                ),
            )
        convergence = reflection_controls(resolved_numerics, physics, request.scene.channeling)
        changes: dict[str, Any] = {"n_families": convergence.n_families}
        if numerics is not None:
            energy_bins = resolved_numerics.radiation.energy_bins or EnergyBins()
            changes.update(
                energy_bins=energy_bins,
                # A replacement brem grid is explicit; only the catalog's own
                # band keeps stopping at each case's beam energy (#815).
                brem_band=_kept_brem_band(old_sweep, energy_bins),
                max_reflections=convergence.max_reflections,
                line_yield_tolerance=convergence.line_yield_tolerance,
                cxr_fiber=resolved_numerics.radiation.cxr_reflections.fiber,
                mosaic_nodes=convergence.mosaic_nodes,
                mosaic_route=convergence.mosaic_route,
                spec_chunk=resolved_numerics.execution.cxr_chunk,
                brem_chunk=resolved_numerics.execution.brem_chunk,
            )
        # One replace: Sweep checks the family count against the fiber domain.
        old_sweep = replace(old_sweep, **changes)
        old_sweep = replace(
            old_sweep,
            cxr_grid_policy=_with_line_resolution(old_sweep.cxr_grid_policy, resolved_numerics),
        )
        n_electrons, n_electrons_brem, precision = case_budget(resolved_numerics.sampling)
        cases = build_cases(
            old_sweep,
            n_electrons=n_electrons,
            n_electrons_brem=n_electrons_brem,
            coherent_emission=physics.coherent_emission,
            straggling=physics.straggling,
            energy_model=resolved_numerics.transport.energy_model,
            max_dE_frac=resolved_numerics.transport.max_dE_frac,
            inelastic_model=physics.inelastic_model,
            inelastic_cutoff_eV=physics.inelastic_cutoff_eV,
            secondary_threshold_eV=physics.secondary_threshold_eV,
            elastic_model=physics.elastic_model,
            bremsstrahlung_model=physics.bremsstrahlung_model,
            radiative_model=physics.radiative_model,
            radiative_cutoff_eV=physics.radiative_cutoff_eV,
            temporal_profile=getattr(settings, "temporal_profile", False),
            pair_production_model=physics.pair_production_model,
            positron_transport=physics.positron_transport,
            atomic_electron_deflection=physics.atomic_electron_deflection,
            precision=precision,
            check_kinematic_validity=False,
            cxr_source=cast(str, physics.cxr_source),
            cherenkov=optical_record(request.scene, physics),
        )
        cases = resolve_shell_ionization(resolve_transition_radiation(cases, physics), physics)
        cases = resolve_transport_mode(cases, physics)
        cases = resolve_channeling(
            cases,
            request.scene.channeling,
            directional=isinstance(request.scene.detector, PlanarDetector),
        )
        cases = _with_run_options(cases, resolved_numerics)
        if check_kinematic_validity:
            return [
                resolve_dynamical_diffraction(
                    case, lambda case=case: _observation_directions(request.scene.detector, case)
                )
                for case in cases
            ]
        return cases
    if not check_kinematic_validity:
        raise ValueError("check_kinematic_validity=False requires a configured legacy sweep")
    overrides = {}
    seed_start = numerics.seed if numerics is not None else sweep.base.numerics.seed
    if numerics is not None:
        overrides["numerics"] = numerics
    if physics is not None:
        overrides["physics"] = physics
    if channeling is not UNSET:
        overrides["channeling"] = channeling
    if overrides:
        sweep = replace(sweep, base=replace(sweep.base, **overrides))
    cases = []
    for index, (label, scene) in enumerate(sweep.expand()):
        if scene.physics.photon_transport is not None:
            raise ValueError(
                "photon transport currently requires a scalar Scene; sweeps are unsupported"
            )
        case = build_case(scene, observation=observation)
        refuse_mixed_cxr(case)
        if label:
            case = replace(case, name=f"{case.name} {label}")
        cases.append(replace(case, seed=index + 1 if seed_start is None else seed_start + index))
    return cases
