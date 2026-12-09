"""Quasi-static lattice strain and tilt ensembles; research input, not production.

Importable, documented, provisional contract (#1340). The catalog registry is
never mutated and no default output reads these interfaces.
Resolving an attribute imports the original implementation without wrapping it.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyrite.materials.strain import LatticeStrain as LatticeStrain
    from pyrite.materials.strain import LineEnsemble as LineEnsemble
    from pyrite.materials.strain import QuasiStaticDistribution as QuasiStaticDistribution
    from pyrite.materials.strain import line_energy_ensemble as line_energy_ensemble
    from pyrite.materials.strain import strained_catalog as strained_catalog
    from pyrite.materials.strain import strained_planar_profile as strained_planar_profile
    from pyrite.montecarlo.channeling.strain import PlanarEnsemble as PlanarEnsemble
    from pyrite.montecarlo.channeling.strain import (
        planar_strain_ensemble as planar_strain_ensemble,
    )

_STRAIN = "pyrite.materials.strain"
_PLANAR = "pyrite.montecarlo.channeling.strain"
_EXPORTS = {
    "LatticeStrain": (_STRAIN, "LatticeStrain"),
    "QuasiStaticDistribution": (_STRAIN, "QuasiStaticDistribution"),
    "LineEnsemble": (_STRAIN, "LineEnsemble"),
    "line_energy_ensemble": (_STRAIN, "line_energy_ensemble"),
    "strained_catalog": (_STRAIN, "strained_catalog"),
    "strained_planar_profile": (_STRAIN, "strained_planar_profile"),
    "PlanarEnsemble": (_PLANAR, "PlanarEnsemble"),
    "planar_strain_ensemble": (_PLANAR, "planar_strain_ensemble"),
}

__all__ = [
    "LatticeStrain",
    "QuasiStaticDistribution",
    "LineEnsemble",
    "line_energy_ensemble",
    "strained_catalog",
    "strained_planar_profile",
    "PlanarEnsemble",
    "planar_strain_ensemble",
]


def __getattr__(name: str) -> Any:
    try:
        module, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
