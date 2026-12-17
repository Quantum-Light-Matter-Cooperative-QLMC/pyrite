"""Internal simulation composition shared by API and case/observation lowering.

Scene's embedded run fields remain compatibility inputs during the migration.
Resolve them once, before material preparation, and keep requested settings
separate from effective settings. This is not a public RunSpec.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .._numerics import Numerics, Physics, resolve_physics
from .._sampling import AdaptiveSampling
from .._util.spec_defaults import UNSET, _Unset
from ..instrument import Acquisition, Filter, FilterPlate, NativeAcquisition, PlanarDetector
from ..observations.spec import Observation, bind_observation
from ..quantum import Channeling
from ..quantum._channeling import validate_channeling_run

if TYPE_CHECKING:
    from ..detectors import Detector
    from ..execution.protocol import Executor
    from .model import Scene


@dataclass(frozen=True)
class ResolvedSimulation:
    """Requested compatibility scene plus effective model/numerical controls."""

    scene: Scene
    physics: Physics
    numerics: Numerics
    input_scene: Scene
    observation: Observation | None = None
    executor: Executor | None = None

    @property
    def composition_provenance(self) -> dict[str, Any]:
        """Keep physical inputs and independent effective configuration available."""
        provenance: dict[str, Any] = {
            "input_scene": self.input_scene,
            "physics": self.physics,
            "channeling": self.scene.channeling,
            "acquisition": self.scene.acquisition,
        }
        if self.executor is not None:
            from .._executor_contract import execution_provenance

            provenance["execution"] = execution_provenance(self.executor)
        if self.observation is None:
            return provenance
        return {**provenance, "observation_spec": self.observation}


def resolve_models(scene: Scene, numerics: Numerics) -> tuple[Physics, Numerics]:
    """Validate the channeling section and source/model applicability once."""
    physics = resolve_physics(scene.physics, numerics)
    channeling = scene.channeling
    validate_channeling_run(channeling, physics, numerics.transport.energy_model)
    if channeling is not None:
        from ..quantum._admission import refuse_unverified_axial_settings

        refuse_unverified_axial_settings(channeling.model, channeling.axial)
    # Version 2 can be lowered to a strictly validated Case record. The runner
    # still refuses every axial case until the #994 production adapter lands.
    if scene.beam.state is not None:
        from ..montecarlo.channeling.planar_injection import source_record
        from ..montecarlo.transverse import TransverseDistribution

        if channeling is None or channeling.model != "planar":
            raise ValueError("Beam.state production requires planar channeling")
        if isinstance(scene.beam.transverse, TransverseDistribution):
            raise ValueError("Beam.state cannot combine with classical Twiss slopes")
        if scene.beam.energy_spread_frac not in (None, 0.0):
            raise ValueError("Beam.state requires a monoenergetic source")
        source_record(scene.beam.state)
    if isinstance(numerics.sampling, AdaptiveSampling) and isinstance(
        scene.detector, PlanarDetector
    ):
        raise ValueError("adaptive precision does not support physical detectors; use fixed counts")
    if physics.cxr_source == "none":
        _validate_cxr_off(numerics, channeling)
    if numerics.variance_reduction.line_roulette is not None and isinstance(
        scene.detector, PlanarDetector
    ):
        raise ValueError("line_roulette currently requires a scalar Detector")
    if numerics.variance_reduction.cone_split is not None and isinstance(
        scene.detector, PlanarDetector
    ):
        # One transport is biased toward one detector direction (#379).
        raise ValueError("cone_split requires a scalar Detector (one detector direction)")
    if numerics.variance_reduction.entry_sampling is not None and isinstance(
        scene.detector, PlanarDetector
    ):
        # Whole-scramble errors are recorded for one detector direction (#1898).
        raise ValueError("entry_sampling requires a scalar Detector (one detector direction)")
    return physics, numerics


def _validate_cxr_off(numerics: Numerics, channeling: Channeling | None) -> None:
    """Refuse run settings that need the lines ``Physics(cxr_source="none")`` skips (#1327)."""
    if channeling is not None:
        raise ValueError("cxr_source='none' scores no lines; it refuses channeling")
    if numerics.radiation.temporal_profile or numerics.variance_reduction.line_roulette is not None:
        raise ValueError(
            "cxr_source='none' scores no lines; it refuses temporal_profile/line_roulette"
        )
    sampling = numerics.sampling
    if isinstance(sampling, AdaptiveSampling) and set(sampling.observables) - {
        "brem",
        "characteristic",
    }:
        raise ValueError(
            "cxr_source='none' admits only brem and characteristic adaptive-precision observables"
        )


def _bind_scene_observation(
    scene: Scene, observation: Observation | None
) -> tuple[Scene, Observation | None]:
    """Create the legacy execution view without changing the supplied scene."""
    if observation is None:
        return scene, None
    if not isinstance(observation, Observation):
        raise TypeError("observation must be an Observation or None")
    detector, acquisition, normalized = bind_observation(
        observation, scene.detector, scene.acquisition
    )
    if (scene.filters or scene.assembly is not None) and not isinstance(detector, PlanarDetector):
        raise ValueError("virtual angular observations do not support Scene.filters")
    return replace(scene, detector=detector, acquisition=acquisition), normalized


def resolve_simulation(
    beam: Any,
    target: Any = None,
    detector: Detector | PlanarDetector | None = None,
    *,
    physics: Physics | None = None,
    numerics: Numerics | None = None,
    channeling: Channeling | _Unset | None = UNSET,
    filters: tuple[FilterPlate | Filter, ...] | None = None,
    acquisition: Acquisition | NativeAcquisition | None = None,
    observation: Observation | None = None,
    executor: Executor | None = None,
    require_detector: bool = False,
) -> ResolvedSimulation:
    """Resolve Scene/component compatibility and explicit run overrides.

    Physics/numerics retain their historical ``None``-means-inherit behavior.
    Omitted channeling inherits Scene.channeling; explicit ``None`` disables it.
    No transport, table loading, response generation or output writes occur.
    """
    from .model import Scene

    if isinstance(beam, Scene):
        if any(value is not None for value in (target, detector, filters, acquisition)):
            raise TypeError("with a Scene, omit target, detector, filters and acquisition")
        scene = beam
        numerics = scene.numerics if numerics is None else numerics
        physics = scene.physics if physics is None else physics
        channeling = scene.channeling if channeling is UNSET else channeling
    else:
        if target is None:
            raise TypeError("simulate requires a target")
        numerics = Numerics() if numerics is None else numerics
        channeling = None if channeling is UNSET else channeling
        scene = None
    if not isinstance(numerics, Numerics):
        raise TypeError("numerics must be a Numerics")
    if executor is not None:
        from .._executor_contract import validate_executor

        validate_executor(executor, numerics)
    physics = resolve_physics(physics, numerics)
    if channeling is not None and not isinstance(channeling, Channeling):
        raise TypeError("channeling must be a Channeling or None")
    input_scene = scene
    if scene is None:
        scene = Scene(
            beam,
            target,
            detector,
            filters=() if filters is None else filters,
            acquisition=acquisition,
            physics=physics,
            numerics=numerics,
            channeling=channeling,
        )
    else:
        scene = replace(scene, physics=physics, numerics=numerics, channeling=channeling)
    input_scene = scene if input_scene is None else input_scene
    scene, observation = _bind_scene_observation(scene, observation)
    if require_detector and scene.detector is None:
        raise TypeError("simulate requires a detector; use directional_source for source maps")
    effective_physics, effective_numerics = resolve_models(scene, numerics)
    return ResolvedSimulation(
        scene, effective_physics, effective_numerics, input_scene, observation, executor
    )
