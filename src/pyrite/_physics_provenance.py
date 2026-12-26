"""Runtime provenance support below campaign and execution drivers.

Callers supply ``case_table_markers(case)`` or its run-scoped cached equivalent,
never a dataset union. No table loading or alternative auto algorithm occurs.

Validation: bote-salvat-ionization-backend
"""

import json
from collections.abc import Mapping
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from ._cone_splitting import cone_split_mosaic_markers
from ._elsepa_sampling_policy import elsepa_sampling_markers
from ._hard_loss_policy import hard_loss_markers
from ._mixed_elastic_policy import mixed_provenance_markers
from ._physics_contract import (
    BUILTIN_DESCRIPTORS,
    ApplicabilityEvidence,
    BackendAvailability,
    ResolvedPhysicsView,
)

if TYPE_CHECKING:
    from .montecarlo.case import Case


def _path_json(value: object) -> str:
    if isinstance(value, PurePath):
        return str(value)
    raise TypeError(f"resolved physics parameters must be data-only: {type(value).__name__}")


def resolved_physics_view(
    case: "Case | Mapping",
    *,
    table_markers: Mapping[str, str],
    backend_availability: tuple[BackendAvailability, ...] = (),
) -> ResolvedPhysicsView:
    """Snapshot a resolved case and supplied consumed-table digests.

    Use existing campaign lowering first. An omitted elastic key follows the
    ELSEPA case default; persistence readers name legacy Mott before this call.
    Other compatibility omissions retain their historical meaning. Case and
    execution owners retain input validation.
    Descriptor requirements do not certify energy coverage or physical validity.
    """
    from ._numerics import Physics
    from ._precision import _adaptive_sampling_markers, _brem_band_reduction_markers
    from .materials.photon_cross_sections import ATTENUATION_MODEL
    from .montecarlo.spectrum import (
        BREMSSTRAHLUNG_MODEL,
        CHARACTERISTIC_MODEL,
        CXR_ESCAPE_MODEL,
    )
    from .montecarlo.spectrum.brem_bremslib import BREMSSTRAHLUNG_BREMSLIB_MODEL
    from .montecarlo.spectrum.characteristic import characteristic_model_marker
    from .montecarlo.spectrum.coherent_population import COHERENT_POPULATION_MODEL
    from .montecarlo.spectrum.diffracted_brem import DIFFRACTED_BREM_MODEL
    from .montecarlo.trajectories import _jsonable
    from .montecarlo.transport import STOPPING_MODEL
    from .montecarlo.transport.hard_radiative import hard_radiative_completion_markers

    resolved = dict(case)
    for key in ("elastic_model", "inelastic_model", "bremsstrahlung_model", "radiative_model"):
        if resolved.get(key) == "auto":
            raise ValueError(f"{key} must be resolved before recording physics provenance")
    selections = {
        "transport.stopping": "sbethe",
        "transport.elastic": resolved.get("elastic_model", "elsepa"),
        "transport.inelastic": resolved.get("inelastic_model", "continuous"),
        "transport.radiative": resolved.get("radiative_model", "uncoupled"),
        "transport.atomic-electron": resolved.get("atomic_electron_deflection", "none"),
        "emission.continuum": resolved.get("bremsstrahlung_model", "eedl"),
        "emission.cxr": "cxr",
        "emission.characteristic": (
            "bote-salvat" if resolved.get("shell_ionization_model") else "characteristic"
        ),
    }
    if resolved.get("pair_production_model"):
        selections["transport.pair"] = resolved["pair_production_model"]
    if resolved.get("positron_transport"):
        selections["transport.positron"] = "positron"
    channeling = resolved.get("channeling")
    if channeling is not None:
        selections["transport.channeling"] = channeling["model"]
        selections["emission.channeling"] = channeling["model"]
    transition = resolved.get("transition_radiation")
    if transition is not None:
        selections["emission.transition"] = transition["model"]
    selections.update(_observation_models(resolved))
    # Reuse facade policy with legacy defaults, without mutating Case omissions.
    Physics(
        elastic_model=selections["transport.elastic"],
        inelastic_model=selections["transport.inelastic"],
        inelastic_cutoff_eV=resolved.get("inelastic_cutoff_eV"),
        secondary_threshold_eV=resolved.get("secondary_threshold_eV"),
        bremsstrahlung_model=selections["emission.continuum"],
        radiative_model=selections["transport.radiative"],
        radiative_cutoff_eV=resolved.get("radiative_cutoff_eV"),
        pair_production_model=resolved.get("pair_production_model"),
        positron_transport=resolved.get("positron_transport", False),
        atomic_electron_deflection=selections["transport.atomic-electron"],
        straggling=resolved.get("straggling", False),
    ).validate_transport(resolved.get("energy_model", "frozen"))
    descriptors = tuple(
        BUILTIN_DESCRIPTORS.get(family, model) for family, model in selections.items()
    )
    markers = {
        "stopping_model": STOPPING_MODEL,
        "characteristic_model": (
            characteristic_model_marker(ionization_model="bote-salvat")
            if resolved.get("shell_ionization_model")
            else CHARACTERISTIC_MODEL
        ),
        "line_escape_model": CXR_ESCAPE_MODEL,
        "diffracted_brem_model": DIFFRACTED_BREM_MODEL,
        "attenuation_model": ATTENUATION_MODEL,
        "bremsstrahlung_model": (
            BREMSSTRAHLUNG_BREMSLIB_MODEL
            if selections["emission.continuum"] == "bremslib"
            else BREMSSTRAHLUNG_MODEL
        ),
    }
    from .montecarlo.spectrum.cxr._bin_quadrature import _bin_reduction_markers
    from .montecarlo.spectrum.cxr._setup import COHERENT_CXR_ESCAPE_MODEL

    markers.update(
        _adaptive_sampling_markers(
            resolved.get("adaptive_precision"), resolved.get("line_roulette")
        )
    )
    markers.update(_bin_reduction_markers(resolved))
    markers.update(cone_split_mosaic_markers(resolved))
    from .montecarlo.transport.beam_entry import beam_table_markers

    markers.update(beam_table_markers(resolved))  # #1461
    markers.update(
        _brem_band_reduction_markers(
            resolved.get("adaptive_precision"), selections["emission.continuum"]
        )
    )
    markers.update(mixed_provenance_markers(resolved))
    markers.update(hard_loss_markers(selections["transport.inelastic"]))  # #916
    markers.update(elsepa_sampling_markers(selections["transport.elastic"]))  # #1426
    markers.update(hard_radiative_completion_markers(selections["transport.radiative"]))
    markers.update(_structure_factor_markers(resolved))
    markers.update(optical_markers(resolved))
    if resolved.get("photon_transport") is not None:
        markers["photon_transport_model"] = resolved["photon_transport"]["model"]
    if resolved.get("coherent_emission", False):
        markers["line_escape_model"] = COHERENT_CXR_ESCAPE_MODEL
        markers["coherent_population_model"] = COHERENT_POPULATION_MODEL
    if channeling is not None:
        from .montecarlo.channeling.handoff import planar_model_marker

        markers["channeling_model"] = planar_model_marker(
            resolved.get("crystal"), channeling["model"]
        )
        source = resolved.get("channeling_source")
        if source is not None:
            markers["channeling_source_model"] = source["model"]
    if transition is not None:
        from .montecarlo.spectrum.transition_radiation_crossings import TRANSITION_MODEL

        markers["transition_model"] = TRANSITION_MODEL
        if transition["model"] == "two-beam":
            from .montecarlo.spectrum.dtr_history import dtr_model_marker

            markers["transition_model"] = dtr_model_marker(resolved)
    return ResolvedPhysicsView(
        descriptor_ids=tuple(descriptor.id for descriptor in descriptors),
        model_markers=tuple(markers.items()),
        table_markers=tuple(table_markers.items()),
        parameters_json=json.dumps(_jsonable(resolved), default=_path_json, allow_nan=False),
        applicability=ApplicabilityEvidence(
            checks=("resolved mapping preserved", "Physics transport compatibility"),
            pending=(
                "table/material/energy coverage",
                "native route preparation",
                "ledger-validated physical domain",
            ),
        ),
        backend_availability=backend_availability,
    )


def _observation_models(case):
    selections = {}
    if case.get("photon_transport") is not None:
        from ._photon_config import CUDA_MODEL

        selections["observation.photon"] = (
            "cuda-reference" if case["photon_transport"]["model"] == CUDA_MODEL else "cpu-reference"
        )
    if case.get("cherenkov") is not None:
        selections["emission.optical"] = case["cherenkov"]["model"]
    return selections


def optical_markers(case: Mapping[str, Any]) -> dict[str, str]:
    """Bind both optical models and calibration to captures and cache entries."""
    if (optical := case.get("cherenkov")) is None:
        return {}
    from .montecarlo.spectrum.cherenkov_tracks import CHERENKOV_TRACK_MODEL

    return {
        "cherenkov_track_model": CHERENKOV_TRACK_MODEL,
        "optical_joint_model": optical["model"],
        "optical_digest": optical["digest"],
    }


def _structure_factor_markers(resolved: Mapping[str, Any]) -> dict[str, str]:
    """Measured structure-factor marker of the case's crystals; empty when none carries data."""
    from .materials.crystal import structure_factor_marker

    radiators = resolved.get("layer_radiators") or ()
    marker = structure_factor_marker(
        [resolved.get("crystal"), *(r.get("crystal") for r in radiators if r)]
    )
    return {} if marker is None else {"structure_factor_model": marker}
