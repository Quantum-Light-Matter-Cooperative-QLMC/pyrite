"""Resolve a singleton catalog pixel scene without checkpoint or cache I/O."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .._energy_grid_encoding import encode_energy_grid
from .._numerics import (
    CONVERGENCE_KEYS,
    KernelTuning,
    VarianceReduction,
    _emission_selection,
    default_inelastic_cutoff,
    default_radiative_cutoff,
    numerics_from_flat,
)
from .._photon_config import PhotonTransport
from .._sampling import FixedSampling, SamplingPolicy, adaptive_sampling
from ..quantum._channeling import channeling_from_fields
from .observation import filter_from_config, physical_detector_from_config
from .target_presets import material_target

if TYPE_CHECKING:
    from .._numerics import Numerics, Physics
    from ..observations.spec import Observation
    from .model import Scene


def _one(values, label, command_name):
    values = np.asarray(values)
    if values.size != 1:
        raise ValueError(
            f"{command_name} requires profile {label!r} to resolve one value; "
            "use a profile with singleton thickness, energy, polar, and azimuth grids"
        )
    return float(values.item())


def _band_at_energy(grid, energy_keV):
    """Stop a uniform catalog band one step past the beam energy (#256).

    The public ``EnergyBins.brem`` this scene carries is exact (#815), so the
    catalog band is resolved against its single beam energy here.
    """
    encoded = encode_energy_grid(grid)
    if not isinstance(encoded, tuple):
        return grid
    start, _, step = encoded
    return np.arange(start, float(energy_keV) * 1e3 + step, step)


def _profile_sampling(
    catalog: Any, scan: Any, profile_name: str, command_name: str
) -> SamplingPolicy:
    """Return one scene's policy: the profile's adaptive rule or its single counts."""
    precision = catalog.profile_precision(profile_name)
    if precision is not None:
        return adaptive_sampling(precision)
    default = FixedSampling()
    return FixedSampling(
        default.cxr_histories
        if scan.n_electrons is None
        else int(_one(scan.n_electrons, profile_name, command_name)),
        default.brem_histories
        if scan.n_electrons_brem is None
        else int(_one(scan.n_electrons_brem, profile_name, command_name)),
    )


def resolve_pixel_scene(
    catalog,
    material,
    profile_name,
    detector_id=None,
    *,
    command_name="run --ephemeral",
    photon_transport: PhotonTransport | None = None,
):
    """Resolve one singleton profile into the shared scene settings."""
    from pyrite._cxr_reflections import reflection_controls_from_values
    from pyrite.campaign.longitudinal import LongitudinalDistribution
    from pyrite.campaign.model import Beam, Physics
    from pyrite.campaign.sweep import BeamSpec, beam_replace, target_from_flat, target_replace
    from pyrite.detectors import EnergyBins
    from pyrite.montecarlo.transverse import TransverseDistribution

    spec = catalog.material(material)
    membership = catalog.profile_materials(profile_name)
    if membership is not None and material not in membership:
        raise ValueError(f"material {material!r} is not a member of profile {profile_name!r}")
    scan = spec.scan
    if photon_transport is not None:
        _check_aperture_profile(catalog, profile_name)
    energy = _one(scan.energy_keV, profile_name, command_name)
    beam = BeamSpec(energy_keV=energy)
    fields = catalog.profile_beam(profile_name)
    if fields:
        changes = dict(fields)
        if (longitudinal := changes.get("longitudinal")) is not None:
            if not isinstance(longitudinal, Mapping):
                raise TypeError("profile longitudinal policy must be a mapping")
            changes["longitudinal"] = LongitudinalDistribution(
                **cast(dict[str, Any], dict(longitudinal))
            )
        if (transverse := changes.get("transverse")) is not None:
            if not isinstance(transverse, Mapping):
                raise TypeError("profile transverse policy must be a mapping")
            changes["transverse"] = TransverseDistribution(**cast(dict[str, Any], dict(transverse)))
            changes.setdefault("transverse_fwhm_x_mm", None)
            changes.setdefault("transverse_fwhm_y_mm", None)
        if changes.get("source") == "gpt_gdf":
            changes.setdefault("transverse_fwhm_x_mm", None)
            changes.setdefault("transverse_fwhm_y_mm", None)
        beam = beam_replace(beam, **changes)
    beam = Beam.from_spec(beam)
    geometry = {
        field: _one(getattr(scan, field), profile_name, command_name)
        for field in ("thickness_ang", "tilt_deg", "tilt_azim_deg")
    }
    if photon_transport is None:
        target = target_from_flat(
            spec.crystal_key, substrate=spec.substrate, stack=spec.stack or None, **geometry
        )
    else:
        grade, fwhm = catalog.profile_mosaic_selections.get(profile_name, (None, None))
        target = target_replace(material_target(spec), **geometry)
        if grade is not None or fwhm is not None:
            target = replace(target, mosaic_grade=grade, mosaic_fwhm_deg=fwhm)
    if photon_transport is None:
        detector, scorer, acquisition, detector_id = _pixel_detector(
            catalog, profile_name, detector_id, command_name
        )
    else:
        detector, detector_id = _aperture_detector(catalog, profile_name, detector_id)
        scorer = acquisition = None
    filters = tuple(
        filter_from_config(row) for row in catalog.profile_filters.get(profile_name, ())
    )
    transport = catalog.profile_numerics(profile_name) or {}
    straggling = transport.get("straggling")  # Physics validates bool | None
    energy_model = transport.get("energy_model", "frozen")
    if energy_model not in {"frozen", "midpoint"}:
        raise ValueError("profile energy_model must be 'frozen' or 'midpoint'")
    max_dE_frac = transport.get("max_dE_frac", 0.0)
    if isinstance(max_dE_frac, bool) or not isinstance(max_dE_frac, (int, float)):
        raise TypeError("profile max_dE_frac must be a number")
    return (
        beam,
        target,
        detector,
        filters,
        scorer,
        acquisition,
        numerics_from_flat(
            energy_bins=EnergyBins(
                cxr=scan.E_grid_line,
                cxr_by_energy=scan.E_grid_line_by_energy,
                brem=_declared_brem_band(scan, energy),
            ),
            sampling=_profile_sampling(catalog, scan, profile_name, command_name),
            energy_model=cast(Literal["frozen", "midpoint"], energy_model),
            max_dE_frac=float(max_dE_frac),
            # Never fall back to basal-only on a fiber profile (ADR-0024).
            cxr_reflections=reflection_controls_from_values(
                {"cxr_fiber": transport.get("cxr_fiber")}
                if photon_transport is None
                else {key: transport[key] for key in CONVERGENCE_KEYS if key in transport}
            ),
            execution=(
                None
                if photon_transport is None
                else KernelTuning(math=cast(Any, transport.get("math")))
            ),
            variance_reduction=(
                None
                if photon_transport is None
                else VarianceReduction(
                    cone_split=catalog.profile_cone_splits.get(profile_name),
                    absorption_pruning=catalog.profile_absorption_prunings.get(profile_name),
                )
            ),
        ),
        Physics(
            emission=_emission_selection(catalog.profile_emission(profile_name) or "incoherent"),
            straggling=straggling,
            inelastic_model=cast(
                Literal["auto", "continuous", "shell-soft-hard"],
                transport.get("inelastic_model", "shell-soft-hard"),
            ),
            inelastic_cutoff_eV=default_inelastic_cutoff(
                transport.get("inelastic_model", "shell-soft-hard"),
                cast(float | None, transport.get("inelastic_cutoff_eV")),
            ),
            secondary_threshold_eV=cast(float | None, transport.get("secondary_threshold_eV")),
            elastic_model=cast(Literal["mott", "elsepa"], transport.get("elastic_model", "elsepa")),
            transport_mode=cast(
                Literal["single-scattering", "mixed"],
                transport.get("transport_mode", "single-scattering"),
            ),
            mixed_c1=cast(float | None, transport.get("mixed_c1")),
            mixed_c2=cast(float | None, transport.get("mixed_c2")),
            mixed_max_step_um=cast(float | None, transport.get("mixed_max_step_um")),
            bremsstrahlung_model=cast(
                Literal["auto", "eedl", "bremslib"],
                transport.get("bremsstrahlung_model", "bremslib"),
            ),
            # The singleton adapter's historical default stays uncoupled (frozen-capable).
            radiative_model=cast(
                Literal["uncoupled", "bremslib-soft-hard"],
                transport.get("radiative_model", "uncoupled"),
            ),
            radiative_cutoff_eV=default_radiative_cutoff(
                transport.get("radiative_model", "uncoupled"),
                cast(float | None, transport.get("radiative_cutoff_eV")),
            ),
            pair_production_model=cast(
                Literal["penelope-2024"] | None, transport.get("pair_production_model")
            ),
            transition_radiation=cast(
                Literal["none", "history", "bunch", "two-beam"],
                transport.get("transition_radiation", "none"),
            ),
            transition_lattice_origin_ang=cast(
                tuple[float, float, float] | None, transport.get("transition_lattice_origin_ang")
            ),
            positron_transport=bool(transport.get("positron_transport", False)),
            atomic_electron_deflection=cast(
                Literal["kawrakow", "none"],
                transport.get("atomic_electron_deflection", "kawrakow"),
            ),
            shell_ionization_model=cast(
                Literal["eedl", "bote-salvat"],
                transport.get("shell_ionization_model", "eedl"),
            ),
            cxr_source=cast(Literal["mc", "none"], transport.get("cxr_source", "mc")),
            photon_transport=photon_transport,
        ),
        detector_id,
        channeling_from_fields(transport),
    )


def _check_aperture_profile(catalog, profile_name):
    if catalog.profile_temporal_profiles.get(profile_name):
        raise ValueError("photon transport does not support temporal_profile; disable it")


def _pixel_detector(catalog, profile_name, detector_id, command_name):
    from ..config import AngularSampling as PixelScorer

    detectors = catalog.profile_detector_set(profile_name)
    pixel_ids = [
        name for name, row in detectors.items() if "distance_mm" in row and "size_mm" not in row
    ]
    if detector_id is None and len(pixel_ids) == 1:
        detector_id = pixel_ids[0]
    if detector_id is None:
        raise ValueError(
            f"{command_name} requires one pixel detector or --detector ID; "
            f"available pixel detectors: {', '.join(pixel_ids) or 'none'}"
        )
    if detector_id not in pixel_ids:
        raise ValueError(
            f"detector {detector_id!r} is not a pixel detector in profile {profile_name!r}; "
            f"available: {', '.join(pixel_ids) or 'none'}"
        )
    physical = detectors[detector_id]
    from pyrite.campaign.observation import resolve_profile_observation

    observation = resolve_profile_observation(catalog, profile_name, detector_id=detector_id)
    detector = (
        physical_detector_from_config(physical, curves=catalog.curves)
        if observation is None
        else observation.detector
    )
    scorer_row = cast("dict[str, Any] | None", physical.get("scorer"))
    scorer = (
        observation.scorer
        if observation is not None
        else PixelScorer()
        if scorer_row is None
        else PixelScorer(
            angular_shape=tuple(scorer_row["angular_shape"]),
            reconstruction=scorer_row.get("reconstruction", "nearest_tile"),
        )
    )
    return (
        replace(detector, scorer=scorer),
        scorer,
        (None if observation is None else observation.acquisition),
        detector_id,
    )


def _aperture_detector(catalog, profile_name, detector_id):
    detectors = catalog.profile_detector_set(profile_name)
    aperture_ids = [name for name, row in detectors.items() if "size_mm" in row]
    if detector_id is None and len(aperture_ids) == 1:
        detector_id = aperture_ids[0]
    if detector_id not in aperture_ids:
        raise ValueError(
            "photon transport requires an ideal, unpixelated physical detector with size_mm; "
            f"select one with --detector ID (available: {', '.join(aperture_ids) or 'none'})"
        )
    return physical_detector_from_config(detectors[detector_id]), detector_id


@dataclass(frozen=True)
class ProfileSimulation:
    """Internal named pixel-run adapter with independent physical/observation inputs.

    Catalog tables and legacy tuple consumers remain unchanged; execution
    still passes through the shared simulation resolver.
    """

    scene: "Scene"
    physics: "Physics"
    numerics: "Numerics"
    observation: "Observation | None"
    detector_id: str


def compose_pixel_scene(components: tuple[Any, ...]) -> ProfileSimulation:
    """Split a resolved singleton profile into Scene, models, and Observation.

    Detector response, acquisition, and numerical scoring belong to Observation,
    not to the physical scene. This is value-preserving for historical profiles.
    """
    from ..instrument import PlanarDetector
    from ..observations import Observation
    from .model import Scene

    beam, target, detector, filters, scorer, acquisition, numerics, physics, detector_id = (
        components[:9]
    )
    # Injected resolvers may still return the older nine-element tuple.
    channeling = components[9] if len(components) > 9 else None
    if not isinstance(detector, PlanarDetector):
        raise TypeError("pixel profile composition requires a PlanarDetector")
    if physics.photon_transport is not None:
        return ProfileSimulation(
            scene=Scene(beam, target, detector, filters=filters, channeling=channeling),
            physics=physics,
            numerics=numerics,
            observation=None,
            detector_id=detector_id,
        )
    physical = replace(detector, response=None, scorer=None)
    return ProfileSimulation(
        scene=Scene(beam, target, physical, filters=filters, channeling=channeling),
        physics=physics,
        numerics=numerics,
        observation=Observation(
            detector="detector",
            response=detector.response,
            acquisition=acquisition,
            sampling=scorer,
            name=detector_id,
        ),
        detector_id=detector_id,
    )


def _declared_brem_band(scan: Any, energy: float) -> Any:
    """The declared continuum band at ``energy``; ``None`` resolves the automatic grid (#278)."""
    return _band_at_energy(scan.E_grid_brem, energy) if scan.E_grid_brem_declared else None
