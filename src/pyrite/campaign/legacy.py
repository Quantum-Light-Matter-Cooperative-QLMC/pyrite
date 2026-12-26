"""Adapters between the configured sweep/settings pair and the public objects.

Permanent infrastructure, not a shim awaiting removal. `adapt_configured_sweep`
is what `pyrite scan` and `pyrite material blaze` run through on every
invocation, via `api.build_configured_cases`. The `*_from_legacy` helpers keep
that name because their *input* is the older representation; nothing about the
callers is legacy. The public `Sweep.from_legacy()` door was removed in 0.5.0.
"""

from dataclasses import replace
from typing import Any

import numpy as np

from .._numerics import CHANNELING_KEYS, _emission_selection, numerics_from_flat
from .._numerics_groups import KernelTuning
from .._off_settings import NONE, off_value
from .._sampling import FixedSampling, SamplingPolicy, adaptive_sampling
from ..quantum import Channeling
from ..quantum._channeling import channeling_from_fields
from .geometry import Footprint, Slab, Stack
from .model import Analysis, CxrReflections, Numerics, Physics, Scene, Sweep


def _values(value: Any) -> tuple[Any, ...]:
    array = np.atleast_1d(value)
    return tuple(item.item() if hasattr(item, "item") else item for item in array)


def _axis(axes: dict[str, tuple[Any, ...]], path: str, value: Any) -> Any:
    values = _values(value)
    if len(values) > 1:
        axes[path] = values
    return values[0]


def sweep_from_legacy(old_sweep: Any, settings: Any) -> Sweep:
    """Convert scene-valued grids while preserving their product order."""
    if not hasattr(old_sweep, "beam") or not hasattr(old_sweep, "target"):
        raise TypeError("old_sweep must be a campaign.sweep.Sweep")
    axes: dict[str, tuple[Any, ...]] = {}
    energy_values = _values(old_sweep.beam.energy_keV)
    beam = replace(old_sweep.beam, energy_keV=energy_values[0])
    target = old_sweep.target
    if isinstance(target, Slab):
        footprint = target.footprint
        footprint_values = None
        if footprint is not None:
            footprint_values = (_values(footprint.width_mm), _values(footprint.height_mm))
            footprint = Footprint(footprint_values[0][0], footprint_values[1][0])
        target = replace(
            target,
            thickness_ang=_axis(axes, "target.thickness_ang", target.thickness_ang),
            tilt_deg=_axis(axes, "target.tilt_deg", target.tilt_deg),
            tilt_azim_deg=_axis(axes, "target.tilt_azim_deg", target.tilt_azim_deg),
            footprint=footprint,
        )
        if footprint_values is not None:
            if len(footprint_values[0]) > 1:
                axes["target.footprint.width_mm"] = footprint_values[0]
            if len(footprint_values[1]) > 1:
                axes["target.footprint.height_mm"] = footprint_values[1]
    elif isinstance(target, Stack):
        layers = list(target.layers)
        layers[0] = replace(
            layers[0],
            thickness_ang=_axis(axes, "target.layers[0].thickness_ang", layers[0].thickness_ang),
        )
        footprint = target.footprint
        footprint_values = None
        if footprint is not None:
            footprint_values = (_values(footprint.width_mm), _values(footprint.height_mm))
            footprint = Footprint(footprint_values[0][0], footprint_values[1][0])
        target = replace(
            target,
            layers=tuple(layers),
            footprint=footprint,
            tilt_deg=_axis(axes, "target.tilt_deg", target.tilt_deg),
            tilt_azim_deg=_axis(axes, "target.tilt_azim_deg", target.tilt_azim_deg),
        )
        if footprint_values is not None:
            if len(footprint_values[0]) > 1:
                axes["target.footprint.width_mm"] = footprint_values[0]
            if len(footprint_values[1]) > 1:
                axes["target.footprint.height_mm"] = footprint_values[1]
    else:
        raise TypeError("old_sweep.target must be a Slab or Stack")
    if len(energy_values) > 1:
        axes["beam.energy_keV"] = energy_values
    scene = Scene(
        beam=beam,
        target=target,
        detector=old_sweep.detector,
        physics=physics_from_legacy(settings),
        numerics=numerics_from_legacy(old_sweep, settings),
        channeling=channeling_from_legacy(settings),
    )
    return Sweep(base=scene, axes=axes)


def adapt_configured_sweep(old_sweep: Any, settings: Any) -> Sweep:
    """Convert the pair, retaining the exact source expansion for its callers."""
    converted = sweep_from_legacy(old_sweep, settings)
    object.__setattr__(converted, "_legacy_source", (old_sweep, settings))
    return converted


def physics_from_legacy(settings: Any) -> Physics:
    """Resolve profile model choices to the public physics owner."""
    from .._cherenkov_config import Cherenkov

    record = getattr(settings, "cherenkov", None)
    return Physics(
        cherenkov=None if record is None else Cherenkov.from_record(record),
        emission=_emission_selection(getattr(settings, "emission", "incoherent")),
        brem_source=getattr(settings, "brem_source", "mc"),
        cxr_source=getattr(settings, "cxr_source", "mc"),
        straggling=getattr(settings, "straggling", False),
        inelastic_model=getattr(settings, "inelastic_model", "auto"),
        inelastic_cutoff_eV=getattr(settings, "inelastic_cutoff_eV", None),
        secondary_threshold_eV=getattr(settings, "secondary_threshold_eV", None),
        elastic_model=getattr(settings, "elastic_model", "elsepa"),
        transport_mode=getattr(settings, "transport_mode", "single-scattering"),
        mixed_c1=getattr(settings, "mixed_c1", None),
        mixed_c2=getattr(settings, "mixed_c2", None),
        mixed_max_step_um=getattr(settings, "mixed_max_step_um", None),
        bremsstrahlung_model=getattr(settings, "bremsstrahlung_model", "auto"),
        radiative_model=getattr(settings, "radiative_model", "uncoupled"),
        radiative_cutoff_eV=getattr(settings, "radiative_cutoff_eV", None),
        pair_production_model=getattr(settings, "pair_production_model", None),
        positron_transport=getattr(settings, "positron_transport", False),
        atomic_electron_deflection=getattr(settings, "atomic_electron_deflection", "kawrakow"),
        transition_radiation=off_value(
            "transition_radiation", getattr(settings, "transition_radiation", NONE), stored=True
        ),
        transition_lattice_origin_ang=getattr(settings, "transition_lattice_origin_ang", None),
        shell_ionization_model=getattr(settings, "shell_ionization_model", "eedl"),
    )


def channeling_from_legacy(settings: Any) -> Channeling | None:
    """Rebuild the public channeling section from flat legacy settings fields."""
    return channeling_from_fields(
        {key: getattr(settings, key) for key in CHANNELING_KEYS if hasattr(settings, key)}
    )


def numerics_from_legacy(old_sweep: Any, settings: Any) -> Numerics:
    """Resolve the first legacy sampling-budget point and all fixed controls."""
    cxr = old_sweep.n_electrons
    brem = old_sweep.n_electrons_brem
    precision = getattr(settings, "precision", None)
    sampling: SamplingPolicy = (
        FixedSampling(
            int(getattr(settings, "n_electrons", 450) if cxr is None else _values(cxr)[0]),
            int(getattr(settings, "n_electrons_brem", 100) if brem is None else _values(brem)[0]),
        )
        if precision is None
        else adaptive_sampling(precision)
    )
    math = getattr(settings, "math", None)
    chunks: dict[str, Any] = (
        {"cxr_chunk": old_sweep.spec_chunk, "brem_chunk": old_sweep.brem_chunk}
        if math is None
        else {
            "execution": KernelTuning(
                cxr_chunk=old_sweep.spec_chunk, brem_chunk=old_sweep.brem_chunk, math=math
            )
        }
    )
    return numerics_from_flat(
        sampling=sampling,
        energy_bins=old_sweep.energy_bins,
        **chunks,
        energy_model=getattr(settings, "energy_model", "frozen"),
        max_dE_frac=getattr(settings, "max_dE_frac", 0.0),
        cone_split=getattr(settings, "cone_split", None),
        absorption_pruning=getattr(settings, "absorption_pruning", None),
        cxr_reflections=CxrReflections(
            # A fiber sweep's four basal DBR/Kossel families are not a public count.
            n_families=None if old_sweep.cxr_fiber is not None else old_sweep.n_families,
            max_reflections=old_sweep.max_reflections,
            mosaic_nodes=old_sweep.mosaic_nodes,
            line_yield_tolerance=old_sweep.line_yield_tolerance,
            mosaic_route=old_sweep.mosaic_route,
            fiber=old_sweep.cxr_fiber,
        ),
    )


def analysis_from_legacy(settings: Any) -> Analysis:
    """Translate the presentation-only legacy settings fields."""
    return Analysis(
        beam_current_na=getattr(settings, "beam_current_na", 5.0),
        apply_detector_qe=getattr(settings, "apply_detector_qe", False),
        convolve_with_det=getattr(settings, "convolve_with_det", False),
    )


__all__ = [
    "adapt_configured_sweep",
    "analysis_from_legacy",
    "channeling_from_legacy",
    "numerics_from_legacy",
    "sweep_from_legacy",
]
