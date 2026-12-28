"""Public physics, numerical, and sampling configuration.

This is a lazy canonical import facade. Existing root and implementation imports
remain valid and refer to the same objects; no configuration is converted here.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyrite._absorption_pruning import AbsorptionPruning as AbsorptionPruning
    from pyrite._cherenkov_config import Cherenkov as Cherenkov
    from pyrite._cone_splitting import ConeSplitting as ConeSplitting
    from pyrite._config_presets import (
        load_numerics as load_numerics,
    )
    from pyrite._config_presets import (
        load_physics as load_physics,
    )
    from pyrite._entry_sampling import EntrySampling as EntrySampling
    from pyrite._fiber_average import FiberAverage as FiberAverage
    from pyrite._line_roulette import LineRoulette as LineRoulette
    from pyrite._numerics import (
        CxrReflections as CxrReflections,
    )
    from pyrite._numerics import (
        Physics as Physics,
    )
    from pyrite._numerics_groups import (
        ExecutionConfig as ExecutionConfig,
    )
    from pyrite._numerics_groups import (
        KernelTuning as KernelTuning,
    )
    from pyrite._numerics_groups import (
        RadiationNumerics as RadiationNumerics,
    )
    from pyrite._numerics_groups import (
        TransportKernelTuning as TransportKernelTuning,
    )
    from pyrite._numerics_groups import (
        TransportNumerics as TransportNumerics,
    )
    from pyrite._numerics_groups import (
        VarianceReduction as VarianceReduction,
    )
    from pyrite._photon_config import PhotonTransport as PhotonTransport
    from pyrite._sampling import (
        AdaptiveSampling as AdaptiveSampling,
    )
    from pyrite._sampling import (
        FixedSampling as FixedSampling,
    )
    from pyrite.campaign.model import Numerics as Numerics
    from pyrite.config.response_numerics import (
        Timepix3ResponseNumerics as Timepix3ResponseNumerics,
    )
    from pyrite.instrument.model import (
        PixelScorer as AngularSampling,
    )
    from pyrite.instrument.model import (
        PixelScorer as PixelScorer,
    )
    from pyrite.instrument.slit_source import SlitSampling as SlitSampling

_EXPORTS = {
    "AbsorptionPruning": ("pyrite._absorption_pruning", "AbsorptionPruning"),
    "AdaptiveSampling": ("pyrite._sampling", "AdaptiveSampling"),
    "Cherenkov": ("pyrite._cherenkov_config", "Cherenkov"),
    "ConeSplitting": ("pyrite._cone_splitting", "ConeSplitting"),
    "EntrySampling": ("pyrite._entry_sampling", "EntrySampling"),
    "CxrReflections": ("pyrite._numerics", "CxrReflections"),
    # Deprecated alias of KernelTuning (#1947); __getattr__ warns before this lookup.
    "ExecutionConfig": ("pyrite._numerics_groups", "ExecutionConfig"),
    "FiberAverage": ("pyrite._fiber_average", "FiberAverage"),
    "KernelTuning": ("pyrite._numerics_groups", "KernelTuning"),
    "FixedSampling": ("pyrite._sampling", "FixedSampling"),
    "Numerics": ("pyrite.campaign.model", "Numerics"),
    "PhotonTransport": ("pyrite._photon_config", "PhotonTransport"),
    "PixelScorer": ("pyrite.instrument", "PixelScorer"),
    "LineRoulette": ("pyrite._line_roulette", "LineRoulette"),
    "Physics": ("pyrite._numerics", "Physics"),
    "RadiationNumerics": ("pyrite._numerics_groups", "RadiationNumerics"),
    "SlitSampling": ("pyrite.instrument.slit_source", "SlitSampling"),
    "TransportKernelTuning": ("pyrite._numerics_groups", "TransportKernelTuning"),
    "TransportNumerics": ("pyrite._numerics_groups", "TransportNumerics"),
    "VarianceReduction": ("pyrite._numerics_groups", "VarianceReduction"),
    "load_numerics": ("pyrite._config_presets", "load_numerics"),
    "load_physics": ("pyrite._config_presets", "load_physics"),
}

# AngularSampling is package-only: avoid expanding the governed root API.
__all__ = [
    "AbsorptionPruning",
    "AdaptiveSampling",
    "AngularSampling",
    "Cherenkov",
    "ConeSplitting",
    "EntrySampling",
    "CxrReflections",
    "ExecutionConfig",
    "FiberAverage",
    "KernelTuning",
    "FixedSampling",
    "LineRoulette",
    "Numerics",
    "PhotonTransport",
    "Physics",
    "PixelScorer",
    "RadiationNumerics",
    "SlitSampling",
    "TransportKernelTuning",
    "TransportNumerics",
    "Timepix3ResponseNumerics",
    "VarianceReduction",
    "load_numerics",
    "load_physics",
]


#: Public names removed without an alias (#1007), and their replacement.
_REMOVED = {"Precision": "AdaptiveSampling"}


def __getattr__(name: str) -> Any:
    """Resolve a canonical API name without eagerly loading numerical engines."""
    if name in _REMOVED:
        # ImportError, not AttributeError: ``from pyrite.config import Precision``
        # then reports the replacement instead of a bare "cannot import name".
        raise ImportError(f"{__name__}.{name} was removed; use {__name__}.{_REMOVED[name]}")
    if name == "Timepix3ResponseNumerics":
        value = getattr(import_module("pyrite.config.response_numerics"), name)
        globals()[name] = value
        return value
    if name == "ExecutionConfig":  # deprecated alias of KernelTuning (#1947); not cached
        from pyrite._util.deprecations import warn_public_export_deprecation

        warn_public_export_deprecation(__name__, name)
        return import_module("pyrite._numerics_groups").KernelTuning
    if name == "AngularSampling":
        value = import_module("pyrite.instrument").PixelScorer
        globals()[name] = value
        return value
    try:
        module, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
