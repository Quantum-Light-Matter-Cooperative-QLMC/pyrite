"""Pre-submission capability and cache preparation for thread transport.

The positive predicate is a qualification target, not a declaration that the
entire supported call graph has passed remote numerical/memory gates. Keep
this separate from the lower-level worker guard and from scheduling policy.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..._device_access import require_device_access
from ..._radiative_moment_policy import RADIATIVE_MOMENT_MODEL
from ..transport._thread_table_pins import ThreadTablePins
from ._thread_transport import validate_worker_case

# Required Case fields and audited optional scalar controls. Unknown optional
# features, including future Case fields, must not enter by accident.
_BASE_FIELDS = frozenset(
    [
        "name",
        "crystal",
        "composition",
        "hkl_list",
        "B_ang2",
        "E0_keV",
        "thickness_ang",
        "crystal_width_mm",
        "crystal_height_mm",
        "beam_fwhm_mm",
        "E_grid",
        "E_grid_line",
        "E_grid_brem",
        "theta_obs_rad",
        "tilt_deg",
        "tilt_azim_deg",
        "beam_uvw",
        "surface_hkl",
        "mosaic_fwhm_rad",
        "mosaic_mc_fwhm_rad",
        "mosaic_mc_nodes",
        "abs_layers",
        "layer_radiators",
        "brem_file",
        "Ne",
        "Ne_brem",
        "seed",
        "spec_chunk",
        "brem_chunk",
        "dtheta_obs_rad",
        "domega_sr",
        "elastic_model",
    ]
)
_OPTIONAL_FIELDS = frozenset(
    [
        "energy_model",
        "max_dE_frac",
        "inelastic_model",
        "inelastic_cutoff_eV",
        "atomic_electron_deflection",
        "straggling",
        "bremsstrahlung_model",
        "radiative_model",
        "radiative_cutoff_eV",
        "radiative_moment_model",
        "E_cut_lines_keV",
        "E_cut_brem_keV",
        "cxr_source",
        "line_quadrature",
        "node_support_cutoff",
        "sinc_cutoff",
        "characteristic_chunk",
        "azimuth_rad",
        "recip_miscut_rad",
        "brem_step_eV",
        "long_shape",
        "bunch_charge_pc",
        "rep_rate_hz",
    ]
)
# Compatibility mappings may contain these neutral options explicitly.
_NEUTRAL_FIELDS = frozenset(
    [
        "beam_fwhm_y_mm",
        "energy_spread_frac",
        "bunch_length_fs",
        "long_offsets_fs",
        "transverse_distribution",
        "longitudinal_distribution",
        "bunch_front_tilt",
        "coherent_emission",
        "temporal_profile",
        "reflection_selection",
        "line_grid_policy",
        "cxr_fiber",
        "cxr_fiber_batch_size",
        "allow_physics_fallback",
        "channeling",
        "transition_radiation",
        "photon_transport",
        "cone_split",
        "adaptive_precision",
        "groove_spacing_ang",
        "secondary_threshold_eV",
        "pair_production_model",
        "positron_transport",
        "line_roulette",
        "absorption_pruning",
        "gdf_source",
    ]
)


def _validate_fields(case: Mapping[str, Any], *, extra: frozenset[str] = frozenset()) -> None:
    missing = _BASE_FIELDS - case.keys()
    if missing:
        raise ValueError(f"thread pipeline missing case fields: {', '.join(sorted(missing))}")
    unknown = case.keys() - (_BASE_FIELDS | _OPTIONAL_FIELDS | _NEUTRAL_FIELDS | extra)
    if unknown:
        raise ValueError(f"thread pipeline unqualified case fields: {', '.join(sorted(unknown))}")
    for key in sorted(_NEUTRAL_FIELDS - extra):
        value = case.get(key)
        if value is not None and value is not False:
            raise ValueError(f"thread pipeline does not support {key}")


def _validate_pipeline_geometry(case: Mapping[str, Any]) -> None:
    if len(case["composition"]) != 1:
        raise ValueError("thread pipeline initially supports single-element slabs")
    for key in (
        "abs_layers",
        "layer_radiators",
        "brem_file",
        "mosaic_mc_fwhm_rad",
    ):
        if case.get(key) is not None:
            raise ValueError(f"thread pipeline does not support {key}")
    if case.get("long_shape", "gaussian") != "gaussian":
        raise ValueError("thread pipeline requires a point bunch")
    if case["beam_fwhm_mm"] not in (None, 0.0):
        raise ValueError("thread pipeline requires a point beam")


def _validate_physics(case: Mapping[str, Any]) -> None:
    required = {
        "elastic_model": "elsepa",
        "energy_model": "midpoint",
        "inelastic_model": "shell-soft-hard",
        "bremsstrahlung_model": "bremslib",
        "radiative_model": "bremslib-soft-hard",
        "radiative_moment_model": RADIATIVE_MOMENT_MODEL,
        "atomic_electron_deflection": "kawrakow",
    }
    for name, value in required.items():
        if case.get(name) != value:
            raise ValueError(f"thread pipeline requires {name}={value!r}")
    if not isinstance(case.get("straggling", False), bool):
        raise ValueError("thread pipeline requires ordinary straggling selection")


def _validate_scoring(case: Mapping[str, Any]) -> None:
    from ..._energy_grid_encoding import decode_energy_grid

    if case.get("line_quadrature", "node") not in ("node", "bin-mean"):
        raise ValueError("thread pipeline requires an explicit supported line quadrature")
    cxr_source = case.get("cxr_source", "mc")
    if cxr_source == "none":
        if case["hkl_list"]:
            raise ValueError("thread pipeline requires an empty reflection list with CXR off")
    elif cxr_source != "mc" or not case["hkl_list"]:
        raise ValueError("thread pipeline requires CXR off or fixed crystalline reflections")
    for name in ("E_grid_line", "E_grid_brem"):
        grid = np.asarray(decode_energy_grid(case[name]))
        if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)):
            raise ValueError(f"thread pipeline requires a finite fixed {name}")
        if np.any(grid[1:] <= grid[:-1]):
            raise ValueError(f"thread pipeline requires increasing {name}")


def _table_range_keV(case: Mapping[str, Any]) -> tuple[float, float]:
    """Same whole-population range as transport_case_blocks, even on tail shards."""
    from ..transport.beam_entry import upper_beam_energy_keV
    from .cutoffs import case_cutoffs

    cuts = case_cutoffs(case)
    return cuts.prefix_min(cuts.size), upper_beam_energy_keV(
        case["E0_keV"], case.get("energy_spread_frac")
    )


def _validate_population(case: Mapping[str, Any]) -> None:
    if min(int(case["Ne"]), int(case["Ne_brem"])) <= 0:
        raise ValueError("thread pipeline requires positive fixed history counts")
    cut, upper = _table_range_keV(case)
    if not 0 < float(case.get("inelastic_cutoff_eV", 0)) <= 1e3 * cut:
        raise ValueError(
            "thread pipeline requires a positive inelastic cutoff below the electron cutoff"
        )
    if not 0 < float(case.get("radiative_cutoff_eV", 0)) <= 1e3 * cut < 1e3 * upper:
        raise ValueError("thread pipeline requires an ordered radiative/electron energy range")


def validate_thread_pipeline_case(case: Mapping[str, Any]) -> None:
    """Refuse before submission; use only the explicitly enumerated routes."""
    validate_worker_case(case)
    _validate_fields(case)
    _validate_pipeline_geometry(case)
    _validate_physics(case)
    _validate_scoring(case)
    if case["Ne"] != case["Ne_brem"]:
        raise ValueError("thread pipeline requires equal positive fixed history counts")
    if float(case.get("E_cut_lines_keV", 5.0)) != float(case.get("E_cut_brem_keV", 1.0)):
        raise ValueError("thread pipeline requires a common electron cutoff")
    _validate_population(case)


# Shards sample counter-addressed transverse/energy draws. Bunch offsets and
# spectrum controls only take effect on the coordinator after the ordered join.
_SHARD_FIELDS = frozenset(
    [
        "transport_realization",
        "math",
        "abs_layers",
        "layer_radiators",
        "beam_fwhm_mm",
        "beam_fwhm_y_mm",
        "transverse_distribution",
        "energy_spread_frac",
        "bunch_length_fs",
        "long_offsets_fs",
        "longitudinal_distribution",
        "bunch_front_tilt",
        "coherent_emission",
        "coherent_flat_omission_limit",
        "temporal_profile",
        "mosaic_mc_sampling",
        "mosaic_route_model",
        "mosaic_grade",
        "shell_ionization_model",
        "line_roulette",
        "absorption_pruning",
        "reflection_selection",
        "line_grid_policy",
        "_diagnostic_line_grid",
        "cxr_fiber",
        "cxr_fiber_batch_size",
    ]
)


class ShardThreadRefusal(ValueError):
    """A transport capability miss detected before preparing or starting shards."""


def validate_shard_thread_case(case: Mapping[str, Any]) -> None:
    """Check the single-case shard route without widening GPU pipeline admission."""
    from ..._math_mode import case_math_mode
    from ..._util.env import env_value
    from ..realization import _FERRITE_COPY_CORE, case_realization
    from ._thread_transport import refuse_unsupported_routes
    from .case_tables import case_shell_materials

    if case_math_mode(case) != "reproducible":
        raise ShardThreadRefusal("thread transport requires reproducible math")
    if env_value("PYRITE_FERRITE_TRANSPORT_OWNED") == "1":
        realization = case_realization(case)
        ferrite = (
            realization.core == _FERRITE_COPY_CORE
            if realization is not None
            else env_value("PYRITE_FERRITE_TRANSPORT") == "1"
        )
        if ferrite:
            raise ShardThreadRefusal("Ferrite owned columns require unreserved transport")
    try:
        refuse_unsupported_routes({k: v for k, v in case.items() if k not in _SHARD_FIELDS})
        _validate_fields(case, extra=_SHARD_FIELDS)
        _validate_physics(case)
        _validate_population(case)
    except ValueError as error:
        raise ShardThreadRefusal(str(error)) from error
    for index, material in enumerate(case_shell_materials(case)):
        if material is None:
            raise ShardThreadRefusal(
                f"cannot pin shell tables for layer {index} without a catalog material"
            )


def _prepare_case_tables(case: Mapping[str, Any]) -> None:
    """Prepare case tables and the host compactor before worker admission."""
    from ..case import case_layers
    from ..transport._host_compaction import warm_host_compaction
    from ..transport.hard_radiative import pack_radiative_layer_tables
    from ..transport.layer_tables import build_layer_tables
    from ..transport.radiative_moment_transport import pack_transport_moments
    from ..transport.shell_transport import cached_shell_inelastic_tables
    from .case_tables import (
        _case_bremslib_tables,
        _case_elastic_kwargs,
        _case_stopping_tables,
        case_shell_materials,
    )

    lo, hi = _table_range_keV(case)
    layers = case_layers(case)
    stopping = _case_stopping_tables(case)
    if len(stopping) != len(layers):
        raise ValueError("thread transport requires one prepared SBETHE stopping table per layer")
    cached_shell_inelastic_tables(
        case_shell_materials(case), float(case["inelastic_cutoff_eV"]), stopping, lo, hi
    )
    elastic = _case_elastic_kwargs(case)
    build_layer_tables(
        layers,
        elastic["elastic_model"],
        elastic["elastic_tables"],
        elastic["atomic_electron_deflection"],
        float(case["inelastic_cutoff_eV"]),
    )
    tables = _case_bremslib_tables(case)
    if tables is None:
        raise ValueError("thread pipeline requires BremsLib tables")
    compositions = [composition for _, _, composition in layers]
    lo_eV, hi_eV = lo * 1e3, hi * 1e3
    packed = pack_radiative_layer_tables(compositions, tables, lo_eV, hi_eV, dielectric=True)
    pack_transport_moments(
        compositions, tables, lo_eV, hi_eV, float(case["radiative_cutoff_eV"]), packed
    )
    warm_host_compaction()


def _table_signature(case: Mapping[str, Any]) -> tuple:
    return (
        case["crystal"],
        tuple(tuple(row) for row in case["composition"]),
        case["E0_keV"],
        case.get("E_cut_lines_keV", 5.0),
        case["inelastic_cutoff_eV"],
        case["radiative_cutoff_eV"],
    )


def validate_thread_table_signature(cases: Sequence[Mapping[str, Any]]) -> None:
    if len({_table_signature(case) for case in cases}) > 1:
        raise ValueError("thread pipeline requires one scientific table signature per run")


def prepare_thread_table_pins(cases: Sequence[Mapping[str, Any]]) -> ThreadTablePins:
    """Prepare one physical table signature; seal before any worker starts.

    Call inside the exclusive run lease, but before constructing the host
    ledger so pinned storage is included in the resident baseline. The caller
    must activate the returned pins while capturing submission contexts.
    Initially one signature bounds pinned memory independently of case count.
    """
    require_device_access("prepare thread transport scientific tables")
    for case in cases:
        validate_thread_pipeline_case(case)
    validate_thread_table_signature(cases)
    pins = ThreadTablePins()
    with pins.activate():
        if cases:
            _prepare_case_tables(cases[0])
        pins.seal()
    return pins
