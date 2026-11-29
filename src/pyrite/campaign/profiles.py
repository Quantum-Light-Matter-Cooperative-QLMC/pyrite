"""Built-in run numerics and reproducible dataset identities.

Profiles are policies applied after catalog material lookup.  Every resolved
run can be serialized into a deterministic identity, so differently resolved
variants never silently resume into one dataset.

Validation: inelastic-angular-deflection
"""

import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .._continuum_grid import CONTINUUM_GRID_MODEL, STACK_CONTINUUM_GRID_MODEL
from .._energy_grid_encoding import encode_energy_grid
from .._hard_loss_policy import hard_loss_markers
from .._numerics import (
    CHANNELING_KEYS,
    DEFAULT_RADIATIVE_CUTOFF_EV,
    PROFILE_NUMERICS_KEYS,
    SAMPLING_KEYS,
    TRANSPORT_KEYS,
    CxrReflections,
    Numerics,
    Physics,
    default_inelastic_cutoff,
    default_radiative_cutoff,
    default_straggling,
    history_counts,
    validate_bremsstrahlung_model,
    validate_profile_numerics,
)
from .._off_settings import OFF_VALUES
from .._precision import (
    Precision,
    _adaptive_sampling_markers,
    _brem_band_reduction_markers,
    identity_policy,
)
from ..materials.crystal import CRYSTALS, structure_factor_marker
from ..materials.photon_cross_sections import ATTENUATION_MODEL
from ..montecarlo.case import Case
from ..montecarlo.channeling.handoff import CHANNELING_MODEL
from ..montecarlo.realization import TransportRealization
from ..montecarlo.spectrum import BREMSSTRAHLUNG_MODEL, CHARACTERISTIC_MODEL, CXR_ESCAPE_MODEL
from ..montecarlo.spectrum.brem_bremslib import BREMSSTRAHLUNG_BREMSLIB_MODEL
from ..montecarlo.spectrum.brem_lattice_share import lattice_share_model
from ..montecarlo.spectrum.characteristic import IonizationModel, characteristic_model_marker
from ..montecarlo.spectrum.coherent_population import (
    COHERENT_POPULATION_MODEL,
    physical_bunch_electrons,
)
from ..montecarlo.spectrum.cxr._bin_quadrature import _bin_reduction_markers
from ..montecarlo.spectrum.diffracted_brem import DIFFRACTED_BREM_MODEL
from ..montecarlo.spectrum.transition_radiation_crossings import TRANSITION_MODEL
from ..montecarlo.transport import STOPPING_MODEL
from ..montecarlo.transport.precision import TRANSPORT_PRECISION_MODEL
from ..quantum._axial_spec import AXIAL_FIBRE_MODEL_MARKER, AXIAL_MODEL_MARKER, resolve_axial_spec
from ..quantum._channeling import CHANNELING_OFF_FIELDS
from ..results import Settings
from ..xsgen.bremslib.tables import resolve_bremsstrahlung_model
from ._continuum_case_grid import automatic_continuum_medium, automatic_continuum_stack_media
from .identity_options import (
    _CONTENT_KEY_DENYLIST,
    pop_identity_options,
    radiative_numerics_payload,
    transport_numerics_payload,
)
from .mosaic_route import project_mosaic_identity
from .numerics_resolution import NUMERICS_GROUPS as NUMERICS_GROUPS
from .numerics_resolution import NumericsResolution
from .reflection_selection import project_fiber_identity
from .sweep import (
    TIMEPIX3_DOMEGA_SR,
    TIMEPIX3_DTHETA_OBS_DEG,
    Sweep,
    beam_replace,
    build_cases,
    crystal_params,
    target_flat_fields,
)

DATASET_IDENTITY_SCHEMA = "cxr.dataset-identity.v1"
CASE_CONTENT_KEY_SCHEMA = "cxr.case-content-key.v1"
CURRENT_IDENTITY_VERSION = 1

# v2 (#1235): Pease's F² refit corrects basal B33 from 3.45 to 1.73 Å².
# Dataset crystallography omits B_ang2; invalidate h-BN films and layers in
# both cache identities while preserving every other material's generation.
# Validation: hbn-debye-waller-00l
_HBN_DEBYE_WALLER_MODEL = "hbn-basal-b33-v2"

#: Built-in fixed history counts (line spectrum, bremsstrahlung) when no
#: profile, preset or run override sets them.
DEFAULT_N_ELECTRONS = 300
DEFAULT_N_ELECTRONS_BREM = 150

#: Frozen legacy identity vocabulary. Dataset identities written before the
#: retired ``survey`` tier (#215, #1079) carry ``"fidelity": "full"`` in both
#: the hashed payload and the identity record; every current identity keeps
#: that exact key/value so parameter digests and checkpoint stems stay
#: byte-identical. It is not a setting and nothing branches on it.
LEGACY_IDENTITY_TIER = "full"
#: Tier name of checkpoints produced by the retired reduced-grid tier. They
#: still load, list, pull and slim; their identity cannot be recomputed.
RETIRED_SURVEY_TIER = "survey"


def legacy_tier(identity: Mapping[str, Any]) -> str:
    """The frozen tier recorded in a dataset identity (absent reads as current)."""
    return str(identity.get("fidelity", LEGACY_IDENTITY_TIER))


def resolve_numerics(
    explicit: Mapping[str, object] | None = None,
    *,
    overrides: Mapping[str, object] | None = None,
    named: Mapping[str, object] | None = None,
    named_sources: Mapping[str, str] | None = None,
) -> NumericsResolution:
    """Resolve run overrides over profile, presets, then built-in numerics.

    ``named`` and ``named_sources`` carry preset values/provenance beneath profile/run overrides.
    """
    convergence = CxrReflections()
    numerics = Numerics(cxr_reflections=convergence)
    physics = Physics()
    effective: dict[str, object] = {
        "n_electrons": DEFAULT_N_ELECTRONS,
        "n_electrons_brem": DEFAULT_N_ELECTRONS_BREM,
        "n_families": convergence.n_families,
        "max_reflections": None,
        "line_yield_tolerance": None,
        "cxr_fiber": None,
        "mosaic_nodes": convergence.mosaic_nodes,
        "mosaic_route": convergence.mosaic_route,
        "straggling": physics.straggling,
        "energy_model": numerics.energy_model,
        "max_dE_frac": numerics.max_dE_frac,
        "inelastic_model": physics.inelastic_model,
        "inelastic_cutoff_eV": physics.inelastic_cutoff_eV,
        "secondary_threshold_eV": physics.secondary_threshold_eV,
        "elastic_model": physics.elastic_model,
        "transport_mode": physics.transport_mode,
        "mixed_c1": physics.mixed_c1,
        "mixed_c2": physics.mixed_c2,
        "mixed_max_step_um": physics.mixed_max_step_um,
        "bremsstrahlung_model": physics.bremsstrahlung_model,
        "radiative_model": physics.radiative_model,
        "radiative_cutoff_eV": physics.radiative_cutoff_eV,
        "pair_production_model": physics.pair_production_model,
        "positron_transport": physics.positron_transport,
        "atomic_electron_deflection": physics.atomic_electron_deflection,
        "transition_radiation": physics.transition_radiation,
        "transition_lattice_origin_ang": physics.transition_lattice_origin_ang,
        "shell_ionization_model": physics.shell_ionization_model,
        "cxr_source": physics.cxr_source,
        # None defers to PYRITE_MATH, the numerics.math config key, then the default.
        "math": None,
    }
    effective.update(CHANNELING_OFF_FIELDS, channeling_model=OFF_VALUES["channeling_model"])
    sources = {
        key: "default" if key in SAMPLING_KEYS else "built-in" for key in PROFILE_NUMERICS_KEYS
    }
    effective.update(named or {})
    sources.update(named_sources or {})
    normalized: dict[str, object] = {}
    for key, value in dict(explicit or {}).items():
        if key not in PROFILE_NUMERICS_KEYS:
            continue
        if key in SAMPLING_KEYS:
            counts = history_counts(value)
            value = counts[0] if len(counts) == 1 else list(counts)
        normalized[key] = value
        effective[key] = value
        sources[key] = "profile"
    run_overrides = dict(overrides or {})
    for key, value in run_overrides.items():
        if key in PROFILE_NUMERICS_KEYS:
            effective[key] = value
            sources[key] = "run"
    effective["inelastic_cutoff_eV"] = {
        "built-in": default_inelastic_cutoff(effective["inelastic_model"], None)
    }.get(sources["inelastic_cutoff_eV"], effective["inelastic_cutoff_eV"])
    if sources["straggling"] == "built-in":
        effective["straggling"] = default_straggling(effective["inelastic_model"], None)
    effective["radiative_cutoff_eV"] = {
        "built-in": default_radiative_cutoff(effective["radiative_model"], None)
    }.get(sources["radiative_cutoff_eV"], effective["radiative_cutoff_eV"])
    validate_profile_numerics({**effective, **run_overrides})
    return NumericsResolution(
        explicit=normalized,
        effective=effective,
        sources=sources,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Precision):
        return _jsonable(value.to_dict())
    if isinstance(value, TransportRealization):
        # Its mapping, not its fields: CPU scoring stays implicit (#1387).
        return dict(value)
    if dataclasses.is_dataclass(value):
        names = {"cxr_grid_policy": "line_grid_policy"} if isinstance(value, Sweep) else {}
        return {
            names.get(f.name, f.name): _jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        # A non-object dtype's `.tolist()` is already a plain nested list of
        # int/float/bool -- never a dataclass or Mapping -- so re-walking each
        # element through `_jsonable` is pure overhead. That walk dominated
        # `pyrite prune`/`pyrite checkpoint gc` runtime (minutes) once an
        # energy-grid case field fell back to its full uncompressed array.
        if value.dtype != object:
            return value.tolist()
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _bremsstrahlung_identity_marker(model: str) -> str:
    """Return the selected continuum generation; reject unsupported run models."""
    if model == "eedl":
        return BREMSSTRAHLUNG_MODEL
    if model == "bremslib":
        return BREMSSTRAHLUNG_BREMSLIB_MODEL
    raise ValueError(f"bremsstrahlung_model must be 'eedl' or 'bremslib'; got {model!r}")


def _target_elements(target: Any) -> list[str]:
    """Element symbols of every catalog layer of a sweep target."""
    from ..xsgen.elsepa.catalog import catalog_composition

    keys = (
        [layer.material for layer in target.layers]
        if hasattr(target, "layers")
        else [target.material]
    )
    return [element for key in keys for element, _ in catalog_composition(key)]


def case_bremsstrahlung_marker(case: Case | Mapping[str, Any]) -> str:
    """Physics-generation marker of the continuum source a case selects."""
    return _bremsstrahlung_identity_marker(
        "bremslib" if case.get("bremsstrahlung_model") == "bremslib" else "eedl"
    )


def case_characteristic_marker(case: Case | Mapping[str, Any]) -> str:
    """Characteristic-model marker of the shell-ionization model a case selects (#92).

    Absent is EEDL and returns :data:`CHARACTERISTIC_MODEL` unchanged.

    Validation: bote-salvat-ionization-backend
    """
    model = case.get("shell_ionization_model")
    if model is None:
        return CHARACTERISTIC_MODEL
    return characteristic_model_marker(ionization_model=model)


def _shell_ionization_identity(model: IonizationModel) -> dict[str, str]:
    """Opt-in Bote--Salvat characteristic ionization (#92), divergence-only.

    EEDL adds nothing, so its digest is unchanged. Bote--Salvat records the
    selection and replaces the characteristic-model marker.
    """
    if model == "eedl":
        return {}
    return {
        "shell_ionization_model": model,
        "characteristic_model": characteristic_model_marker(ionization_model=model),
    }


def _crystallography_payload(sweep: Sweep, crystallography: Mapping[str, Any]) -> dict[str, Any]:
    """Catalog crystal, truncated reflections and the axis the cases resolve."""
    reflections = crystallography["hkl_list"]
    if sweep.max_reflections is not None:
        reflections = reflections[: sweep.max_reflections]
    return {
        "crystal": crystallography["crystal"],
        "hkl_list": _jsonable(reflections),
        "beam_uvw": _jsonable(
            sweep.beam_uvw if sweep.beam_uvw is not None else crystallography["beam_uvw"]
        ),
        "surface_hkl": _jsonable(
            None if sweep.beam_uvw is not None else crystallography["surface_hkl"]
        ),
    }


def _project_target_detector_and_bins(sweep_payload: dict[str, Any], sweep: Sweep) -> None:
    """Replace the nested target, detector and energy bins by their historical flat keys.

    Geometry lives on ``Sweep.target`` in code, but the hashed payload keeps the
    HISTORICAL flat keys -- ``thickness_ang``, ``tilt_deg``, the footprint pair,
    the substrate sugar -- so every pre-existing ``parameter_sha256`` (and its
    checkpoint stem) stays bit-for-bit. The detector and energy bins follow the
    same rule.
    """
    assert sweep.target is not None
    sweep_payload.pop("target", None)
    sweep_payload.update(_jsonable(target_flat_fields(sweep.target)))
    detector_payload = sweep_payload.pop("detector")
    sweep_payload["theta_obs_deg"] = detector_payload["observation_angle_deg"]
    # Explicit reference acceptance has the same historical identity as the
    # implicit Timepix3 aperture. Cases already resolve these exact values.
    acceptance = detector_payload["polar_acceptance_deg"]
    solid_angle = detector_payload["solid_angle_sr"]
    sweep_payload["dtheta_obs_deg"] = None if acceptance == TIMEPIX3_DTHETA_OBS_DEG else acceptance
    sweep_payload["domega_sr"] = None if solid_angle == TIMEPIX3_DOMEGA_SR else solid_angle
    energy_bins = sweep_payload.pop("energy_bins")
    sweep_payload["E_grid_line"] = energy_bins["cxr"]
    sweep_payload["E_grid_line_by_energy"] = energy_bins["cxr_by_energy"]
    sweep_payload["E_grid_brem"] = energy_bins["brem"]
    # A catalog band keeps its historical identity. An explicit uniform grid now
    # stays exact instead of extending to E0, so it must not share that digest (#815).
    brem_band = sweep_payload.pop("brem_band", False)
    if (
        not brem_band
        and sweep.energy_bins.brem is not None
        and isinstance(encode_energy_grid(sweep.energy_bins.brem), tuple)
    ):
        sweep_payload["brem_grid_exact"] = True
    # The automatic continuum grid replaces the band's nodes per case, so its
    # policy is part of the dataset identity (#278); sweeps with a declared grid
    # keep their historical digest.
    if automatic_continuum_medium(sweep) is not None:
        # A stack's grid spans every layer's medium (#1164); a bare slab's is
        # unchanged, so only stacks fork onto the stack model.
        sweep_payload["continuum_grid_model"] = (
            STACK_CONTINUUM_GRID_MODEL
            if automatic_continuum_stack_media(sweep)
            else CONTINUUM_GRID_MODEL
        )
    sweep_payload["e_grid_eV"] = None
    # Response is applied only to response-free source arrays at read time. It must not
    # fork transport/checkpoint identity, which is deliberately reusable by
    # several response models and is the future multi-detector seam.
    detector_payload.pop("response", None)
    # Acceptance objects describe the same historical resolved geometry.
    for key in ("acceptance", "azimuthal_acceptance_deg", "_legacy_acceptance"):
        detector_payload.pop(key, None)
    reserved_detector = {
        key: value
        for key, value in detector_payload.items()
        if key not in {"observation_angle_deg", "polar_acceptance_deg", "solid_angle_sr"}
        and value is not None
    }
    if reserved_detector:
        sweep_payload["detector"] = reserved_detector


def _longitudinal_resolutions(sweep: Sweep, settings: Settings) -> list[Any]:
    """Distinct resolved longitudinal records across the run's cases, in case order."""
    cases = build_cases(
        sweep,
        n_electrons=settings.n_electrons,
        n_electrons_brem=settings.n_electrons_brem,
        coherent_emission=settings.coherent_emission,
    )
    serialized: dict[str, Any] = {}
    for case in cases:
        resolution = case["longitudinal_distribution"]
        key = json.dumps(_jsonable(resolution), sort_keys=True, separators=(",", ":"))
        serialized.setdefault(key, _jsonable(resolution))
    return list(serialized.values())


def _project_beam(sweep_payload: dict[str, Any], sweep: Sweep) -> dict[str, Any]:
    """Replace the nested beam by its historical flat keys; return the popped beam.

    New beam fields join the hash only when they differ from inert defaults,
    like ``n_electrons`` and ``catalog_profile`` (decision 6).
    """
    beam_payload = sweep_payload.pop("beam")
    gdf = sweep.beam.gdf_beam()
    if gdf is not None:
        from ..montecarlo.gdf import GDF_FIELDS

        sweep_payload["gdf_source"] = {key: beam_payload[key] for key in GDF_FIELDS}
        sweep_payload["gdf_source"]["sha256"] = gdf.sha256
        if sweep.beam.gdf_normalization == "gdf_charge":
            assert gdf.absolute_charge_c is not None
            beam_payload["bunch_charge_pc"] = gdf.absolute_charge_c * 1e12
    sweep_payload["energy_keV"] = beam_payload["energy_keV"]
    fwhm_x = beam_payload["transverse_fwhm_x_mm"]
    fwhm_y = beam_payload["transverse_fwhm_y_mm"]
    sweep_payload["beam_fwhm_mm"] = fwhm_x  # legacy isotropic key == x-plane FWHM
    if fwhm_y != fwhm_x:
        sweep_payload["transverse_fwhm_y_mm"] = fwhm_y
    if beam_payload["bunch_length_fs"] is not None:
        sweep_payload["bunch_length_fs"] = beam_payload["bunch_length_fs"]
    if beam_payload["long_shape"] != "gaussian":
        sweep_payload["long_shape"] = beam_payload["long_shape"]
    if beam_payload["long_offsets_fs"] is not None:
        sweep_payload["long_offsets_fs"] = beam_payload["long_offsets_fs"]
    if beam_payload["longitudinal"] is not None:
        sweep_payload["longitudinal"] = beam_payload["longitudinal"]
    return beam_payload


def _project_beam_tail(sweep_payload: dict[str, Any], beam_payload: Mapping[str, Any]) -> None:
    """Divergence-only beam keys hashed after the longitudinal resolutions."""
    if beam_payload["transverse"] is not None:
        sweep_payload["transverse"] = beam_payload["transverse"]
    if beam_payload["rep_rate_hz"] != 5000.0:
        sweep_payload["rep_rate_hz"] = beam_payload["rep_rate_hz"]
    if beam_payload["bunch_charge_pc"] != 1.0:
        sweep_payload["bunch_charge_pc"] = beam_payload["bunch_charge_pc"]
    if beam_payload["energy_spread_frac"] is not None:
        sweep_payload["energy_spread_frac"] = beam_payload["energy_spread_frac"]
    if beam_payload["bunch_front_tilt"] is not None:
        sweep_payload["bunch_front_tilt"] = beam_payload["bunch_front_tilt"]


def _model_generation_markers(emission: str) -> dict[str, Any]:
    """Unconditional physics-generation constants carried by every digest.

    Constants separate generations so old checkpoints cannot resume with changed numbers.
    """
    # The in-medium photon dispersion is unconditional physics now, not an
    # opt-in model; digests minted before it used the retired vacuum
    # k = omega kinematics.
    from .._numerics import CXR_REFLECTION_SELECTION_MODEL

    markers: dict[str, Any] = {
        "line_kinematics": "in-medium",
        "reflection_selection_model": CXR_REFLECTION_SELECTION_MODEL,
    }
    # Production resolves one shell- and density-effect-corrected SBETHE table
    # per material; the former Joy--Luo/Berger--Seltzer splice remains
    # reference-only. ``xsgen_tables`` separates different generated inputs
    # and manifests within this model.
    markers["stopping_model"] = STOPPING_MODEL
    # Characteristic line production changes the stored line arrays, so the
    # exact EEDL/xraydb model generation separates pre-characteristic and
    # future database generations.
    markers["characteristic_model"] = CHARACTERISTIC_MODEL
    # The PXR/CBS line route's escape model (segment-mean escape since #181).
    markers["line_escape_model"] = CXR_ESCAPE_MODEL
    # Diffracted bremsstrahlung joined the line spectra in #1166.
    markers["diffracted_brem_model"] = DIFFRACTED_BREM_MODEL
    if emission != "incoherent":
        markers["coherent_population_model"] = COHERENT_POPULATION_MODEL
    else:
        # The automatic line bandwidth became resonance-population (#1243);
        # coherent runs keep kinematic-ceiling and their digests.
        from .._cxr_grid_policy import LINE_BANDWIDTH_DEFAULT_MODEL, LINE_RESOLUTION_DEFAULT_MODEL

        markers["line_bandwidth_model"] = LINE_BANDWIDTH_DEFAULT_MODEL
        # The automatic line step became sinc-oversampled (#1214).
        markers["line_resolution_model"] = LINE_RESOLUTION_DEFAULT_MODEL
    # Every photon-escape factor reads the narrow-beam mu, sourced from
    # EPDL2025 since issue #274 (was Chantler f2 + Elam).
    markers["attenuation_model"] = ATTENUATION_MODEL
    # The exact CUDA kernel's default arithmetic (#838): mixed FP32/FP64 since
    # the refinement gate; precision itself stays in run provenance.
    markers["transport_precision_model"] = TRANSPORT_PRECISION_MODEL
    return markers


def _structure_factor_identity(crystals) -> dict[str, Any]:
    """Crystal-conditional structure-factor and basal thermal-factor generations.

    Other crystals retain their historical identities.
    """
    marker = structure_factor_marker(crystals)
    payload = {} if marker is None else {"structure_factor_model": marker}
    textures = {
        key: dict(texture="fiber", axis_hkl=list(CRYSTALS[key]["texture_axis_hkl"]))
        for key in sorted(set(crystals))
        if CRYSTALS[key].get("texture") == "fiber"
    }
    if textures:
        payload["crystal_texture"] = textures
    if "hbn" in crystals:
        payload["hbn_debye_waller_model"] = _HBN_DEBYE_WALLER_MODEL
    return payload


def _target_crystals(target: Any, crystal: str) -> list[str]:
    """Crystal keys of a sweep target: its entrance crystal plus any crystal layers."""
    from ..materials import CATALOG

    keys = [crystal]
    for layer in getattr(target, "layers", ()) or ():
        material = getattr(layer, "material", None)
        if not isinstance(material, str):
            continue
        if material in CATALOG.materials:
            keys.append(CATALOG.material(material).crystal_key)
        elif material in CATALOG.crystals:
            keys.append(material)
    return keys


def _case_crystals(case: Case | Mapping[str, Any]) -> list[str]:
    """Crystal keys a case evaluates structure factors for."""
    keys = [case.get("crystal")]
    keys += [r.get("crystal") for r in case.get("layer_radiators") or () if r]
    return [str(key) for key in keys if key is not None]


def _axial_marker(spec: Mapping[str, object]) -> str:
    """Model marker of a resolved axial spec: calibrated fibre (v2) or the v1 recipe."""
    return AXIAL_FIBRE_MODEL_MARKER if spec["version"] == 2 else AXIAL_MODEL_MARKER


def _channeling_identity(settings_payload: dict[str, Any]) -> dict[str, object]:
    """Pop the channeling settings; return their hashed identity, empty when off.

    Channeling is opt-in: every inert field is stripped before hashing, and the
    admission opt-in joins only when set (divergence-only, #1105).
    """
    channeling = {key: settings_payload.pop(key, None) for key in CHANNELING_KEYS}
    if channeling["channeling_admission"] in (None, "admitted"):
        channeling.pop("channeling_admission")
    if channeling["channeling_model"] in (None, "off", "none"):
        return {}
    if channeling["channeling_model"] == "axial":
        # Expand defaults before hashing; do not alias planar or v1.
        channeling["channeling_axial"] = resolve_axial_spec(channeling["channeling_axial"])
        model_marker = _axial_marker(channeling["channeling_axial"])
    else:
        channeling.pop("channeling_axial", None)  # planar identity remains bit-for-bit
        model_marker = CHANNELING_MODEL
    return {"channeling": channeling, "channeling_model": model_marker}


def _cxr_source_identity(cxr_source: str) -> dict[str, str]:
    """Line opt-out (#1327) is divergence-only: lines on keeps every digest."""
    return {} if cxr_source == "mc" else {"cxr_source": cxr_source}


def _identity_v1(
    material: str,
    settings: Settings,
    sweep: Sweep,
    *,
    variant: str | None = None,
    catalog_profile: str = "standard",
    xsgen_tables: Mapping[str, str] | None = None,
    bremsstrahlung_model: Literal["auto", "eedl", "bremslib"] | None = None,
) -> dict[str, Any]:
    """Return profile plus exact resolved parameters and stable SHA-256 digest.

    Validation: bote-salvat-ionization-backend
    """
    assert sweep.target is not None
    crystallography = crystal_params(sweep.target.material, sweep.n_families or 4)
    resolved = {
        "material": material,
        "fidelity": LEGACY_IDENTITY_TIER,
        "variant": variant,
        "settings": _jsonable(settings),
        "sweep": _jsonable(sweep),
        "crystallography": _crystallography_payload(sweep, crystallography),
    }
    sweep_payload = resolved["sweep"]
    _project_target_detector_and_bins(sweep_payload, sweep)
    beam_payload = _project_beam(sweep_payload, sweep)
    if beam_payload["longitudinal"] is not None:
        resolved["longitudinal_resolutions"] = _longitudinal_resolutions(sweep, settings)
    _project_beam_tail(sweep_payload, beam_payload)
    # Hash compatibility: the P2.4 electron-count sweep grids join the payload
    # only when actually set, so pre-existing runs keep their historical
    # parameter_sha256 (and therefore their checkpoint identity) bit-for-bit.
    # The measured reflection selection (#1173) follows the same rule.
    for key in ("n_electrons", "n_electrons_brem", "line_grid_policy", "line_yield_tolerance"):
        if sweep_payload.get(key) is None:
            sweep_payload.pop(key, None)
    project_fiber_identity(sweep_payload, sweep)
    project_mosaic_identity(
        sweep_payload, sweep, crystallography["crystal"], settings.coherent_emission
    )
    # Same compatibility rule for catalog_profile (Phase 3 decision 2): only
    # join the hashed payload when it diverges from "standard", so every
    # pre-existing standard-profile identity keeps its historical digest.
    if catalog_profile != "standard":
        resolved["catalog_profile"] = catalog_profile
    settings_payload = resolved["settings"]
    resolved.update(_channeling_identity(settings_payload))
    # Transition radiation (#103) is opt-in on the same divergence-only rule.
    transition = settings_payload.pop("transition_radiation", "off")
    origin = settings_payload.pop("transition_lattice_origin_ang", None)
    if transition not in ("off", "none"):
        resolved["transition_radiation"] = transition
        resolved["transition_model"] = TRANSITION_MODEL
        if transition == "two-beam":
            from ..montecarlo.spectrum.dtr_history import DTR_MODEL

            resolved["transition_model"] = DTR_MODEL
            resolved["transition_lattice_origin_ang"] = origin or (0.0, 0.0, 0.0)
    resolved.update(_cxr_source_identity(settings_payload.pop("cxr_source", "mc")))
    shell_ionization = _shell_ionization_identity(
        settings_payload.pop("shell_ionization_model", "eedl")
    )
    # Fixed-N payloads retain their exact historical bytes. In adaptive mode
    # the requested policy owns the budget; the unused fixed defaults and the
    # realized count do not participate in dataset identity.
    precision_payload = settings_payload.pop("precision", None)
    if precision_payload is not None:
        resolved["adaptive_precision"] = identity_policy(precision_payload)
        settings_payload.pop("n_electrons", None)
        settings_payload.pop("n_electrons_brem", None)
    options = pop_identity_options(settings_payload)
    # emission (run-affecting) follows the divergence-only rule: an incoherent
    # run's parameter_sha256 stays bit-for-bit, while "coherent" and "both" each
    # get a distinct digest (and checkpoint stem) so the three modes never
    # collide or resume into one another. Clean rename of the old
    # coherent_emission=True key: no legacy back-compat branch, so pre-existing
    # coherent checkpoints are intentionally orphaned (rev-and-re-run).
    if options.emission != "incoherent":
        resolved["emission"] = options.emission
    # Opt-in line I(t) (#292): divergence-only, so off keeps every digest.
    if options.temporal_profile:
        resolved["temporal_profile"] = True
    # Math mode (#1468) is case identity, divergence-only: reproducible keeps
    # every digest; fast gets its own stem, so resume never mixes modes.
    if options.math != "reproducible":
        from .._math_mode import MATH_FAST_MODEL

        resolved["math"] = options.math
        resolved["math_fast_model"] = MATH_FAST_MODEL
    grooved = sweep_payload.get("groove_spacing_ang") is not None
    transport_numerics = transport_numerics_payload(
        options, sweep, crystallography["crystal"], grooved=grooved
    )
    if transport_numerics:
        resolved["transport_numerics"] = transport_numerics
    resolved.update(_model_generation_markers(options.emission))
    resolved.update(
        _structure_factor_identity(_target_crystals(sweep.target, crystallography["crystal"]))
    )
    resolved.update(_bin_reduction_markers(sweep_payload))
    resolved.update(shell_ionization)
    requested = (
        options.bremsstrahlung_model if bremsstrahlung_model is None else bremsstrahlung_model
    )
    validate_bremsstrahlung_model(requested)
    resolved_brem_model = resolve_bremsstrahlung_model(requested, _target_elements(sweep.target))
    resolved["bremsstrahlung_model"] = _bremsstrahlung_identity_marker(resolved_brem_model)
    resolved.update(_adaptive_sampling_markers(precision_payload))
    resolved.update(_brem_band_reduction_markers(precision_payload, resolved_brem_model))
    # Crystalline continua lose their lattice-coherent share (BremsLib #1250,
    # isotropic EEDL #1261); channeling runs score zone rows and stay uncorrected.
    if "channeling" not in resolved:
        resolved["brem_lattice_share_model"] = lattice_share_model(resolved_brem_model)
    radiative = radiative_numerics_payload(options, resolved_brem_model, grooved=grooved)
    if radiative:
        transport_numerics.update(radiative)
        resolved["transport_numerics"] = transport_numerics
    # Externally generated cross-section tables (issue #161), as table key ->
    # provenance-manifest digest. A *divergence-only* key, like `emission` and
    # `transport_numerics` above and unlike the model constants: a run that
    # resolves no xsgen table omits it entirely and keeps its historical digest
    # bit-for-bit. A participating table's manifest digest covers the Fortran
    # source, the compiler, the deck and the model parameters, so regenerating
    # a table under different settings re-keys the run rather than resuming
    # into checkpoints computed from the old one.
    if xsgen_tables:
        resolved["xsgen_tables"] = {str(key): str(value) for key, value in xsgen_tables.items()}
    encoded = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": DATASET_IDENTITY_SCHEMA,
        "identity_version": 1,
        "material": material,
        "fidelity": LEGACY_IDENTITY_TIER,
        "variant": variant,
        "catalog_profile": catalog_profile,
        "parameter_sha256": hashlib.sha256(encoded).hexdigest(),
        "resolved_parameters": resolved,
    }


# Version 2 is deliberately not registered: it is the deferred canonical
# full-payload/recompute boundary from RFC Change 3 step 3.
IDENTITY_MIGRATIONS = {1: _identity_v1}


def dataset_identity(
    material: str,
    settings: Settings,
    sweep: Sweep,
    *,
    variant: str | None = None,
    catalog_profile: str = "standard",
    identity_version: int = CURRENT_IDENTITY_VERSION,
    xsgen_tables: Mapping[str, str] | None = None,
    bremsstrahlung_model: Literal["auto", "eedl", "bremslib"] | None = None,
) -> dict[str, Any]:
    """Resolve a dataset identity through its explicit versioned algorithm.

    ``xsgen_tables`` maps table key to provenance-manifest digest for every
    externally generated cross-section table this run reads, from
    :func:`pyrite.xsgen.store.identity_markers`. Omitted or empty leaves the
    digest exactly as it was before issue #161.

    ``bremsstrahlung_model`` selects the physics-generation marker. The
    default preserves existing EEDL checkpoint identities.
    """
    try:
        migration = IDENTITY_MIGRATIONS[identity_version]
    except (KeyError, TypeError):
        raise ValueError(f"unsupported dataset identity version: {identity_version!r}") from None
    return migration(
        material,
        settings,
        sweep,
        variant=variant,
        catalog_profile=catalog_profile,
        xsgen_tables=xsgen_tables,
        bremsstrahlung_model=bremsstrahlung_model,
    )


def normalize_dataset_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Copy an artifact identity, treating an absent version as legacy v1."""
    version = identity.get("identity_version", 1)
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in IDENTITY_MIGRATIONS
    ):
        raise ValueError(f"unsupported dataset identity version: {version!r}")
    normalized = dict(identity)
    normalized["identity_version"] = version
    return normalized


def _with_transport_realization(identity, realization):
    """Derive a divergence-only dataset identity from its canonical payload."""
    from ..montecarlo.realization import normalize_realization, require_matching_realization

    if identity is None:
        return None
    resolved = identity.get("resolved_parameters")
    recorded = resolved.get("transport_realization") if isinstance(resolved, Mapping) else None
    if realization is None:
        require_matching_realization(None, recorded)
        return identity
    marker = normalize_realization(realization)
    if not isinstance(resolved, Mapping) or identity.get("schema") != DATASET_IDENTITY_SCHEMA:
        raise ValueError(
            "transport_realization requires a canonical dataset resolved_parameters payload"
        )
    if recorded is not None:
        require_matching_realization(marker, recorded)
    payload = {**resolved, "transport_realization": dict(marker)}
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
    return {
        **identity,
        "resolved_parameters": payload,
        "parameter_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def case_content_key(
    case: Case | Mapping[str, Any],
    *,
    xsgen_tables: Mapping[str, str] | None = None,
    bremsstrahlung_model: Literal["auto", "eedl", "bremslib"] | None = None,
) -> str:
    """Content-addressable key for one :func:`pyrite.campaign.sweep.build_cases` case.

    A canonical SHA-256 over the resolved case mapping minus
    :data:`_CONTENT_KEY_DENYLIST`. Because the case is already fully
    resolved -- every physics-relevant field baked in by ``build_cases`` -- and
    carries NO profile name, two cases requested by two differently-named
    profiles that describe the same physics hash to the same key and share one
    cached blob. That single profile-name exclusion is the whole cross-profile
    reuse feature (see :mod:`pyrite.runs.run`'s content-addressable store).

    ``seed`` deliberately stays in the key: it is derived from a case's grid
    position, so two profiles only share a key when their shared case also shares
    a seed (i.e. their grids align, e.g. one energy grid a prefix of the other) --
    exactly the case where the stored arrays are bit-identical. A shared physics
    case whose seed differs simply gets a distinct key and recomputes; the store
    never serves a mismatched-seed result.

    Model-generation markers join the case payload so cached blobs from an
    earlier physics or numerical generation cannot be served silently.

    ``xsgen_tables`` is the same thing for externally generated cross-section
    tables (issue #161), and has to be here as well as in
    :func:`dataset_identity` rather than instead of it: the two gate different
    caches. The dataset identity gates the checkpoint *stem*, while this key
    gates the content-addressable blob store, and a run whose stem moved would
    otherwise still be served a blob computed from the superseded table. Unlike
    unconditional markers, it is omitted for runs reading no xsgen tables.

    Validation: bote-salvat-ionization-backend
    """
    from .._numerics import CXR_REFLECTION_SELECTION_MODEL

    payload = {
        "schema": CASE_CONTENT_KEY_SCHEMA,
        "reflection_selection_model": CXR_REFLECTION_SELECTION_MODEL,
        "stopping_model": STOPPING_MODEL,
        "characteristic_model": case_characteristic_marker(case),
        "line_escape_model": CXR_ESCAPE_MODEL,
        "diffracted_brem_model": DIFFRACTED_BREM_MODEL,
        "attenuation_model": ATTENUATION_MODEL,
        "transport_precision_model": TRANSPORT_PRECISION_MODEL,
        "bremsstrahlung_model": (
            case_bremsstrahlung_marker(case)
            if bremsstrahlung_model is None
            else _bremsstrahlung_identity_marker(bremsstrahlung_model)
        ),
        "case": _jsonable(
            {
                key: identity_policy(value) if key == "adaptive_precision" else value
                for key, value in case.items()
                if key not in _CONTENT_KEY_DENYLIST
            }
        ),
    }
    # Preserve historical explicit-ELSEPA and omitted-Mott CAS identities.
    # Live omission now means ELSEPA; persistence readers name legacy Mott.
    if case.get("elastic_model", "elsepa") == "mott":
        payload["case"].pop("elastic_model", None)
    else:
        payload["case"]["elastic_model"] = case.get("elastic_model", "elsepa")
    payload.update(
        _adaptive_sampling_markers(case.get("adaptive_precision"), case.get("line_roulette"))
    )
    payload.update(hard_loss_markers(case.get("inelastic_model")))  # #916
    payload.update(_bin_reduction_markers(case))
    payload.update(_structure_factor_identity(_case_crystals(case)))
    payload.update(
        _brem_band_reduction_markers(
            case.get("adaptive_precision"),
            "bremslib"
            if payload["bremsstrahlung_model"] == BREMSSTRAHLUNG_BREMSLIB_MODEL
            else "eedl",
        )
    )
    from ..montecarlo.runner.lattice_share import lattice_share_applies

    if lattice_share_applies(case):
        payload["brem_lattice_share_model"] = lattice_share_model(case.get("bremsstrahlung_model"))
    if case.get("coherent_emission", False):
        payload["coherent_population_model"] = COHERENT_POPULATION_MODEL
        payload["physical_bunch_electrons"] = physical_bunch_electrons(case)
    # Planar channeling zone (#506): divergence-only, so channeling-off keys
    # are unchanged. The record itself (plane, margin, numerics) is in "case".
    if case.get("channeling") is not None:
        if case["channeling"].get("model") == "axial":
            payload["channeling_model"] = case["channeling"].get("model_marker", AXIAL_MODEL_MARKER)
        else:
            payload["channeling_model"] = CHANNELING_MODEL
    if case.get("transition_radiation") is not None:
        payload["transition_model"] = TRANSITION_MODEL
        if case["transition_radiation"]["model"] == "two-beam":
            from ..montecarlo.spectrum.dtr_history import DTR_MODEL

            payload["transition_model"] = DTR_MODEL
    if case.get("math", "reproducible") != "reproducible":  # #1469, divergence-only
        from .._math_mode import MATH_FAST_MODEL

        payload["math_fast_model"] = MATH_FAST_MODEL
    if xsgen_tables:
        payload["xsgen_tables"] = {str(key): str(value) for key, value in xsgen_tables.items()}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def variant_stem(identity: Mapping[str, Any], *, canonical_full: bool = False) -> str:
    """Map identity to active checkpoint stem.

    A canonical run retains historical ``<material>`` storage and ``--quick``
    keeps the ``<material>_quick`` stem. Every other resolved variant uses a
    readable ``<material>@<label>-<digest>`` stem (the "@-stem" scheme,
    2026-07-29): the label names the run's ``catalog_profile`` when non-standard
    (so a named-profile checkpoint finally carries its profile name), else the
    frozen identity tier (``full``; ``survey`` on retired-tier checkpoints).
    The 12-hex ``parameter_sha256`` prefix keeps two runs that share a
    label but differ in parameters -- a coherent vs incoherent run, a re-run
    after the backing profile was edited -- from ever colliding on disk.

    Older ``<material>--<tier>-<digest>`` stems written before this scheme
    are still resolved on read (dual-read; see :data:`_VARIANT_STEM_RE` and
    :func:`identity_from_stem`); only newly written stems use ``@``.
    """
    material = str(identity["material"])
    if canonical_full and identity.get("variant") is None:
        return material
    if identity.get("variant") == "quick":
        return f"{material}_quick"
    return f"{material}@{_stem_label(identity)}-{str(identity['parameter_sha256'])[:12]}"


def _stem_label(identity: Mapping[str, Any]) -> str:
    """Readable @-stem label: an explicit ``variant``, else a non-standard
    ``catalog_profile`` name, else the frozen identity tier."""
    variant = identity.get("variant")
    if variant:
        return str(variant)
    catalog_profile = identity.get("catalog_profile", "standard")
    if catalog_profile and catalog_profile != "standard":
        return str(catalog_profile)
    return legacy_tier(identity)


def detector_variant(
    catalog_profile: str, detector_id: str | None = None, *, quick: bool = False
) -> str | None:
    """Identity variant for a named detector without changing single legacy stems."""
    from ..materials import CATALOG, load_material_catalog

    catalog = (
        CATALOG if catalog_profile == "standard" else load_material_catalog(profile=catalog_profile)
    )
    detectors = catalog.profile_detector_set(catalog_profile)
    if detector_id is None:
        detector_id = next(iter(detectors))
    named = len(detectors) > 1 or (
        catalog_profile not in catalog.profile_detectors
        and catalog_profile not in catalog.profile_physical_detectors
        and bool(detectors[detector_id])
    )
    if named:
        return f"{'quick-' if quick else ''}detector-{detector_id}"
    return "quick" if quick else None


def profile_run_settings(
    settings: Settings,
    catalog_profile: str,
    catalog: Any = None,
    *,
    sweep: Sweep | None = None,
) -> Settings:
    """Apply a catalog profile's run-owned settings to default ``settings``.

    The emission policy, ``I(t)`` opt-in, transport numerics and electron-count
    policy belong to the profile. ``pyrite run`` and every stem predictor
    (:func:`named_profile_identity`, remote queue reservations, checkpoint gc)
    resolve them here so a predicted checkpoint stem names the stem the runner
    writes. A profile's ``precision`` table applies as written; without one,
    :data:`~pyrite._precision.DEFAULT_PRECISION` applies unless
    :func:`profile_precision_source` names a reason to keep fixed counts.
    ``sweep`` adds the per-material checks (count overrides, GDF beam, grooves).

    Validation: coherent-emission
    """
    if catalog is None:
        from ..materials import CATALOG as catalog
    emission = catalog.profile_emission(catalog_profile)
    if emission is not None:
        settings = replace(settings, emission=emission)
    if catalog.profile_temporal_profile(catalog_profile):  # opt-in; absent keeps the preset
        settings = replace(settings, temporal_profile=True)
    cone_split = catalog.profile_cone_split(catalog_profile)
    if cone_split is not None:  # opt-in (#1384); absent keeps the incoming value
        settings = replace(settings, cone_split=cone_split)
    numerics = resolve_numerics(catalog.profile_numerics(catalog_profile))
    settings = replace(settings, **{key: numerics.effective[key] for key in TRANSPORT_KEYS})
    if numerics.effective["math"] is not None:  # a profile or preset pin (#1468)
        settings = replace(settings, math=numerics.effective["math"])
    precision, _source = profile_precision_source(settings, catalog_profile, catalog, sweep=sweep)
    return replace(settings, precision=precision)


def profile_precision_source(
    settings: Settings, catalog_profile: str, catalog: Any = None, *, sweep: Sweep | None = None
) -> tuple[Any, str]:
    """Return ``(precision or None, source)`` for a profile-applied run.

    ``source`` is ``"profile"`` for an explicit table, ``"default"`` for
    :data:`~pyrite._precision.DEFAULT_PRECISION`, or ``"fixed: <reason>"``.
    """
    from .._precision import default_precision_fallback
    from .profile_precision import implicit_run_precision

    if catalog is None:
        from ..materials import CATALOG as catalog
    explicit = catalog.profile_precision(catalog_profile)
    if explicit is not None:
        return explicit, "profile"
    profile_numerics = catalog.profile_numerics(catalog_profile) or {}
    fixed_counts = any(key in profile_numerics for key in SAMPLING_KEYS)
    gdf_beam = grooved = False
    if sweep is not None:
        fixed_counts = fixed_counts or (
            sweep.n_electrons is not None or sweep.n_electrons_brem is not None
        )
        gdf_beam = sweep.beam.gdf_beam() is not None
        grooved = getattr(sweep.target, "entrance_face", None) is not None
    reason = default_precision_fallback(
        fixed_counts=fixed_counts,
        emission=settings.emission,
        gdf_beam=gdf_beam,
        grooved=grooved,
    )
    if reason is None:
        return implicit_run_precision(settings, catalog_profile, catalog, sweep), "default"
    return None, f"fixed: {reason}"


def canonical_settings(settings: Settings, *, resolved_bremsstrahlung: bool = True) -> bool:
    """Whether profile-applied ``settings`` keep the bare ``<material>`` stem.

    Table-free predictors pass ``resolved_bremsstrahlung=False`` to accept ``"auto"``.
    """
    bremsstrahlung = ("bremslib",) if resolved_bremsstrahlung else ("bremslib", "auto")
    return (
        settings.emission == "incoherent"
        and not (settings.temporal_profile or settings.allow_fallback)
        and settings.cone_split is None
        and settings.straggling == (settings.inelastic_model == "shell-soft-hard")
        and settings.precision is None
        and settings.energy_model == "midpoint"
        and settings.max_dE_frac == 0.0
        and (settings.inelastic_model, settings.inelastic_cutoff_eV)
        in {("auto", None), ("shell-soft-hard", 50.0)}
        and settings.elastic_model == "elsepa"
        and settings.bremsstrahlung_model in bremsstrahlung
        and (settings.radiative_model, settings.radiative_cutoff_eV)
        in {
            ("auto", None),
            ("bremslib-soft-hard", None),
            ("bremslib-soft-hard", DEFAULT_RADIATIVE_CUTOFF_EV),
        }
    )


def canonical_profile_run(catalog_profile: str, detector_id: str | None = None) -> bool:
    """Whether an unmodified profile run writes the bare ``<material>`` stem."""
    if catalog_profile != "standard":
        return False
    if detector_variant(catalog_profile, detector_id) is not None:
        return False
    from .config import default_settings

    return canonical_settings(
        profile_run_settings(default_settings(), catalog_profile),
        resolved_bremsstrahlung=False,
    )


def named_profile_identity(
    material: str,
    *,
    catalog_profile: str = "standard",
    detector_id: str | None = None,
) -> dict[str, Any]:
    """Resolve identity for an unmodified named material/profile pair."""
    # Local import avoids config -> profiles -> config import cycle.
    from .config import default_settings, material_sweep

    sweep = material_sweep(material, catalog_profile=catalog_profile, detector_id=detector_id)
    return dataset_identity(
        material,
        profile_run_settings(default_settings(), catalog_profile, sweep=sweep),
        sweep,
        catalog_profile=catalog_profile,
        variant=detector_variant(catalog_profile, detector_id),
    )


def named_profile_stem(
    material: str,
    *,
    catalog_profile: str = "standard",
    detector_id: str | None = None,
) -> str:
    """Checkpoint stem for an unmodified named material/profile pair."""
    return variant_stem(
        named_profile_identity(material, catalog_profile=catalog_profile, detector_id=detector_id),
        canonical_full=canonical_profile_run(catalog_profile, detector_id),
    )


def high_energy_floor_identity(
    material: str,
    floor_kev: float,
    *,
    catalog_profile: str = "standard",
    detector_id: str | None = None,
) -> dict[str, Any]:
    """Resolve identity for a material/profile pair with its energy_keV grid
    floored at ``floor_kev`` for compatibility with legacy remote job records.
    Mirrors ``named_profile_identity`` so remote orchestration can predict the
    same non-canonical stem the runner will write."""
    # Local import avoids config -> profiles -> config import cycle.
    from .config import default_settings, material_sweep

    sweep = material_sweep(material, catalog_profile=catalog_profile, detector_id=detector_id)
    energies = np.asarray(sweep.beam.energy_keV, dtype=float)
    kept = energies[energies >= floor_kev]
    if kept.size == 0:
        raise SystemExit(
            f"{material}: no energies >= {floor_kev} keV in its grid (high-energy "
            "floor); lower --high-energy-min-kev or drop this material"
        )
    sweep = replace(sweep, beam=beam_replace(sweep.beam, energy_keV=kept))
    return dataset_identity(
        material,
        profile_run_settings(default_settings(), catalog_profile, sweep=sweep),
        sweep,
        catalog_profile=catalog_profile,
        variant=detector_variant(catalog_profile, detector_id),
    )


def high_energy_floor_stem(
    material: str,
    floor_kev: float,
    *,
    catalog_profile: str = "standard",
    detector_id: str | None = None,
) -> str:
    """Checkpoint stem for a high-energy-floored material/profile pair."""
    return variant_stem(
        high_energy_floor_identity(
            material,
            floor_kev,
            catalog_profile=catalog_profile,
            detector_id=detector_id,
        ),
        canonical_full=False,
    )


# Matches both stem schemes so old and new checkpoints resolve side by side
# (dual-read): the legacy ``<material>--<tier>-<digest>`` form (``tier``
# group set) and the current ``<material>@<label>-<digest>`` @-stem form
# (``label`` group set). ``material`` and ``label`` are lazy so the trailing
# ``-<12 hex>`` digest anchors the split unambiguously.
_VARIANT_STEM_RE = re.compile(
    r"^(?P<material>.+?)"
    r"(?:--(?P<tier>full|survey)|@(?P<label>[^@]+?))"
    r"-(?P<digest>[0-9a-f]{12})$"
)


def _catalog_profile_candidates() -> tuple[str, ...]:
    """Catalog profiles a hashed variant stem could belong to: ``standard``
    first (the common case), then every named catalog profile.
    Local import breaks the config/profiles import cycle (same pattern as
    :func:`named_profile_identity`)."""
    from ..materials import CATALOG

    return ("standard", *CATALOG.profile_names)


def _recompute_candidates(
    groups: Mapping[str, str | None],
) -> Any:
    """Catalog profiles to try when recomputing a sidecar-less variant stem's
    identity. The digest -- not the stem text -- decides the match, so this
    only narrows the search using whatever the stem names: a legacy
    ``--full-`` stem leaves the profile unknown (try every candidate); an
    ``@full-`` stem is a standard-profile run; any other ``@<label>-`` names a
    ``catalog_profile``. Retired ``survey`` stems yield nothing: that tier's
    reduced grid no longer exists, so only their sidecar identifies them."""
    tier = groups.get("tier")
    label = groups.get("label")
    if RETIRED_SURVEY_TIER in (tier, label):
        return
    if tier is not None:
        yield from _catalog_profile_candidates()
    elif label == LEGACY_IDENTITY_TIER:
        yield "standard"
    else:
        yield label


def _sidecar_identity(stem: str, root: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Return the resolved ``dataset_identity`` recorded in a stem's
    ``meta.json`` sidecar at run time (:func:`pyrite.runs.run._manifest_save`), or
    ``None`` when no sidecar/identity is present. This is authoritative: it
    survives edits to the backing named profile after the run, which a live
    recompute against the *current* catalog would not (the digest would no
    longer match). The sidecar layout is a storage contract shared with the
    checkpoint and remote owners; resolving its path directly keeps campaign
    identity parsing below those drivers."""
    manifest = Path(root) / stem / "meta.json"
    if not manifest.is_file():
        return None
    try:
        with manifest.open() as handle:
            identity = json.load(handle).get("dataset_identity")
    except (OSError, ValueError, TypeError):
        return None
    return normalize_dataset_identity(identity) if isinstance(identity, dict) else None


def identity_from_stem(
    stem: str, root: str | os.PathLike[str] | None = None
) -> dict[str, Any] | None:
    """Reconstruct resolved identity from a checkpoint stem.

    When ``root`` is given and the stem's ``meta.json`` sidecar records a
    ``dataset_identity``, that recorded identity is authoritative and returned
    directly. Reading the sidecar (the established pattern in
    :func:`archive._dataset_identity` and ``_remote/lifecycle``) stays correct
    even after the backing named profile is edited post-run -- a live recompute
    against the current catalog would silently fail to match in that case.

    Only stems with no such sidecar fall back to recomputing: the stem's digest
    commits to a resolved parameter set but the stem text names it only
    partially, so the identity is recomputed under each plausible
    ``catalog_profile`` (see :func:`_recompute_candidates`)
    until the digests agree. A material that is not a member of a candidate
    profile raises inside ``material_sweep`` -- that candidate is simply
    skipped. A run whose digest depends on state not reconstructable from the
    catalog alone (a coherent run, an edited profile) never matches here and
    relies on its sidecar instead."""
    if root is not None:
        recorded = _sidecar_identity(stem, root)
        if recorded is not None:
            return recorded
    match = _VARIANT_STEM_RE.fullmatch(stem)
    if match is not None:
        groups = match.groupdict()
        for catalog_profile in _recompute_candidates(groups):
            try:
                identity = named_profile_identity(
                    groups["material"], catalog_profile=catalog_profile
                )
            except (KeyError, ValueError):
                continue
            if identity["parameter_sha256"].startswith(groups["digest"]):
                return identity
        return None
    try:
        identity = named_profile_identity(stem)
    except ValueError:
        return None
    return identity if named_profile_stem(stem) == stem else None
