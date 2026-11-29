# ruff: noqa: I001
"""Line and bremsstrahlung spectrum implementations.

The package preserves the former :mod:`pyrite.montecarlo.spectrum` import
surface while filing renderer-sized implementations and CUDA kernels beside
their owning radiation path.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .brem import BREM_ENDF_PARSERPY_VERSION as BREM_ENDF_PARSERPY_VERSION
    from .brem import BREMSSTRAHLUNG_EEDL_FILENAME as BREMSSTRAHLUNG_EEDL_FILENAME
    from .brem import BREMSSTRAHLUNG_EEDL_SHA256 as BREMSSTRAHLUNG_EEDL_SHA256
    from .brem import BREMSSTRAHLUNG_MODEL as BREMSSTRAHLUNG_MODEL
    from .brem import R_E_CM2 as R_E_CM2
    from .brem import BremsstrahlungCrossSectionTable as BremsstrahlungCrossSectionTable
    from .brem import EEDLBremsstrahlungDataUnavailable as EEDLBremsstrahlungDataUnavailable
    from .brem import _BREM_MC2_KEV as _BREM_MC2_KEV
    from .brem import _USE_JIT_BREM_REDUCTION as _USE_JIT_BREM_REDUCTION
    from .brem import _brem_dsigma_dk as _brem_dsigma_dk
    from .brem import _brem_dsigma_dk_core as _brem_dsigma_dk_core
    from .brem import _bremsstrahlung_dsigma_dk as _bremsstrahlung_dsigma_dk
    from .brem import _eedl_brem_dsigma_dk as _eedl_brem_dsigma_dk
    from .brem import load_bremsstrahlung_cross_sections as load_bremsstrahlung_cross_sections
    from .brem import mc_brem_spectrum as mc_brem_spectrum
    from .external_brem import load_external_brem as load_external_brem
    from .characteristic import CHARACTERISTIC_EEDL_FILENAME as CHARACTERISTIC_EEDL_FILENAME
    from .characteristic import CHARACTERISTIC_EEDL_SHA256 as CHARACTERISTIC_EEDL_SHA256
    from .characteristic import CHARACTERISTIC_MODEL as CHARACTERISTIC_MODEL
    from .characteristic import CHARACTERISTIC_XRAYDB_VERSION as CHARACTERISTIC_XRAYDB_VERSION
    from .characteristic import CharacteristicCrossSectionTable as CharacteristicCrossSectionTable
    from .characteristic import (
        load_characteristic_cross_sections as load_characteristic_cross_sections,
    )
    from .characteristic import mc_characteristic_spectrum as mc_characteristic_spectrum
    from .diagnostics import DEFAULT_BREM_QUADRATURE_WARN as DEFAULT_BREM_QUADRATURE_WARN
    from .diagnostics import DEFAULT_RESONANCE_DRIFT_WARN as DEFAULT_RESONANCE_DRIFT_WARN
    from .diagnostics import brem_endpoint_quadrature_error as brem_endpoint_quadrature_error
    from .diagnostics import cxr_endpoint_resonance_drift as cxr_endpoint_resonance_drift
    from .diagnostics import subdivide_flights as subdivide_flights
    from .cxr import CXR_ESCAPE_MODEL as CXR_ESCAPE_MODEL
    from ..._backend import REAL as REAL
    from .cxr import _INTERP_GATHER_CXR_TABLES_F32 as _INTERP_GATHER_CXR_TABLES_F32
    from .cxr import _JIT_COHERENT_PAIR_TARGET as _JIT_COHERENT_PAIR_TARGET
    from .cxr import _JIT_CXR_BATCH_TARGET as _JIT_CXR_BATCH_TARGET
    from .cxr import _PREF_C1 as _PREF_C1
    from .cxr import _SEG_ARRAYS as _SEG_ARRAYS
    from .cxr import _USE_JIT_COHERENT_REDUCTION as _USE_JIT_COHERENT_REDUCTION
    from .cxr import _USE_JIT_COHERENT_STREAM as _USE_JIT_COHERENT_STREAM
    from .cxr import _USE_JIT_CXR_REDUCTION as _USE_JIT_CXR_REDUCTION
    from .cxr import _clip_segments_to_cutoff as _clip_segments_to_cutoff
    from .cxr import _dot3_core as _dot3_core
    from .cxr import _escape_length as _escape_length
    from .cxr import _interp1 as _interp1
    from .cxr import _interp_gather1d as _interp_gather1d
    from .cxr import _interp_gather2d as _interp_gather2d
    from .cxr import _interp_gather_cxr_tables as _interp_gather_cxr_tables
    from .cxr import _interp_index as _interp_index
    from .cxr import _cxr_amp_sq_core as _cxr_amp_sq_core
    from .cxr import _cxr_kin_core as _cxr_kin_core
    from .cxr import _cxr_weight_core as _cxr_weight_core
    from .cxr import _matvec3 as _matvec3
    from .cxr import _observation_direction as _observation_direction
    from .cxr import _polarization_pair as _polarization_pair
    from .cxr import _rowdot3 as _rowdot3
    from .cxr import _segment_escape_distance as _segment_escape_distance
    from .cxr import _segments_in_layer as _segments_in_layer
    from .cxr import _segments_on_device as _segments_on_device
    from .cxr import _sincsq_lineshape as _sincsq_lineshape
    from .cxr import _validate_groove_escape_direction as _validate_groove_escape_direction
    from .cxr import mc_cxr_spectrum as mc_cxr_spectrum
    from .cxr import mc_cxr_spectrum_solid_angle as mc_cxr_spectrum_solid_angle
    from ..._backend import xp as xp
    from . import brem as brem
    from . import external_brem as external_brem
    from . import characteristic as characteristic
    from . import diagnostics as diagnostics
    from . import cxr as cxr

_EXPORT_MODULES = {
    "BREM_ENDF_PARSERPY_VERSION": ".brem",
    "BREMSSTRAHLUNG_EEDL_FILENAME": ".brem",
    "BREMSSTRAHLUNG_EEDL_SHA256": ".brem",
    "BREMSSTRAHLUNG_MODEL": ".brem",
    "R_E_CM2": ".brem",
    "BremsstrahlungCrossSectionTable": ".brem",
    "EEDLBremsstrahlungDataUnavailable": ".brem",
    "_BREM_MC2_KEV": ".brem",
    "_USE_JIT_BREM_REDUCTION": ".brem",
    "_brem_dsigma_dk": ".brem",
    "_brem_dsigma_dk_core": ".brem",
    "_bremsstrahlung_dsigma_dk": ".brem",
    "_eedl_brem_dsigma_dk": ".brem",
    "load_bremsstrahlung_cross_sections": ".brem",
    "mc_brem_spectrum": ".brem",
    "load_external_brem": ".external_brem",
    "CHARACTERISTIC_EEDL_FILENAME": ".characteristic",
    "CHARACTERISTIC_EEDL_SHA256": ".characteristic",
    "CHARACTERISTIC_MODEL": ".characteristic",
    "CHARACTERISTIC_XRAYDB_VERSION": ".characteristic",
    "CharacteristicCrossSectionTable": ".characteristic",
    "load_characteristic_cross_sections": ".characteristic",
    "mc_characteristic_spectrum": ".characteristic",
    "DEFAULT_BREM_QUADRATURE_WARN": ".diagnostics",
    "DEFAULT_RESONANCE_DRIFT_WARN": ".diagnostics",
    "brem_endpoint_quadrature_error": ".diagnostics",
    "cxr_endpoint_resonance_drift": ".diagnostics",
    "subdivide_flights": ".diagnostics",
    "CXR_ESCAPE_MODEL": ".cxr",
    "REAL": "..._backend",
    "_INTERP_GATHER_CXR_TABLES_F32": ".cxr",
    "_JIT_COHERENT_PAIR_TARGET": ".cxr",
    "_JIT_CXR_BATCH_TARGET": ".cxr",
    "_PREF_C1": ".cxr",
    "_SEG_ARRAYS": ".cxr",
    "_USE_JIT_COHERENT_REDUCTION": ".cxr",
    "_USE_JIT_COHERENT_STREAM": ".cxr",
    "_USE_JIT_CXR_REDUCTION": ".cxr",
    "_clip_segments_to_cutoff": ".cxr",
    "_dot3_core": ".cxr",
    "_escape_length": ".cxr",
    "_interp1": ".cxr",
    "_interp_gather1d": ".cxr",
    "_interp_gather2d": ".cxr",
    "_interp_gather_cxr_tables": ".cxr",
    "_interp_index": ".cxr",
    "_cxr_amp_sq_core": ".cxr",
    "_cxr_kin_core": ".cxr",
    "_cxr_weight_core": ".cxr",
    "_matvec3": ".cxr",
    "_observation_direction": ".cxr",
    "_polarization_pair": ".cxr",
    "_rowdot3": ".cxr",
    "_segment_escape_distance": ".cxr",
    "_segments_in_layer": ".cxr",
    "_segments_on_device": ".cxr",
    "_sincsq_lineshape": ".cxr",
    "_validate_groove_escape_direction": ".cxr",
    "mc_cxr_spectrum": ".cxr",
    "mc_cxr_spectrum_solid_angle": ".cxr",
    "xp": "..._backend",
}

_SUBMODULES = ("brem", "external_brem", "characteristic", "diagnostics", "cxr")

__all__ = [
    "BREM_ENDF_PARSERPY_VERSION",
    "BREMSSTRAHLUNG_EEDL_FILENAME",
    "BREMSSTRAHLUNG_EEDL_SHA256",
    "BREMSSTRAHLUNG_MODEL",
    "R_E_CM2",
    "BremsstrahlungCrossSectionTable",
    "EEDLBremsstrahlungDataUnavailable",
    "load_bremsstrahlung_cross_sections",
    "mc_brem_spectrum",
    "load_external_brem",
    "CHARACTERISTIC_EEDL_FILENAME",
    "CHARACTERISTIC_EEDL_SHA256",
    "CHARACTERISTIC_MODEL",
    "CHARACTERISTIC_XRAYDB_VERSION",
    "CharacteristicCrossSectionTable",
    "load_characteristic_cross_sections",
    "mc_characteristic_spectrum",
    "DEFAULT_BREM_QUADRATURE_WARN",
    "DEFAULT_RESONANCE_DRIFT_WARN",
    "brem_endpoint_quadrature_error",
    "cxr_endpoint_resonance_drift",
    "subdivide_flights",
    "CXR_ESCAPE_MODEL",
    "REAL",
    "mc_cxr_spectrum",
    "mc_cxr_spectrum_solid_angle",
    "xp",
    "brem",
    "external_brem",
    "characteristic",
    "diagnostics",
    "cxr",
]


def __getattr__(name: str) -> Any:
    """Resolve and cache the historical binding only when requested."""
    owner = _EXPORT_MODULES.get(name)
    if owner is None:
        if name in _SUBMODULES:
            return import_module("." + name, __name__)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(owner, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORT_MODULES) | set(_SUBMODULES))
