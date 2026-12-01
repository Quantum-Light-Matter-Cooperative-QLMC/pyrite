"""Opt-in absorption pruning of the final BremsLib continuum (#1568).

A case holding ``absorption_pruning`` drops escape pieces whose transmission
toward the detector is at most ``threshold`` at every photon node, in the
final continuum score only. The record is part of the case payload, so it
enters case identity; absent, scoring is unchanged bit for bit.

Experimental. Only the qualified route is pruned: FP64 CuPy BremsLib above
the workload admission floor (``montecarlo.spectrum._escape_pruning``).
Other backends, precisions, models and small calls run the analog scorer and
record why. Adaptive monitors, reflection selection, grid certification,
roulette screens and line/characteristic scoring are never pruned.

For the positive additive continuum source, the omitted yield is at most
``threshold`` times the omitted *unattenuated* source yield. That is a
conditional absolute bound, never a relative or per-energy one.

Validation: absorption-pruning-escape-bound
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

#: Versioned route contract: BremsLib final continuum, workload admission,
#: block-minimum attenuation screen of ``additive-escape-pruning-v1`` over
#: photon blocks of at most :data:`PHOTON_BLOCK` nodes.
ABSORPTION_PRUNING_MODEL = "bremslib-final-continuum-pruning-v1"

#: Photon nodes per attenuation-minimum block, as qualified (#1568). A
#: whole-grid minimum reaches the near-transparent high-energy nodes and
#: drops nothing. A smaller memory-budget block (``_brem_photon_block``)
#: tightens the minimum further; the bound holds per block either way.
PHOTON_BLOCK = 512

#: Case keys naming routes outside the qualified continuum contract.
_REFUSED_KEYS = {
    "channeling": "channeling zone rows are an unqualified continuum route",
    "channeling_source": "channeling zone rows are an unqualified continuum route",
    "photon_transport": "photon transport replaces analytic escape attenuation",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class AbsorptionPruning:
    """Drop final-continuum escape pieces transmitting at most ``threshold``.

    ``threshold`` is a dimensionless transmission in (0, 1). The omitted
    yield is bounded by ``threshold`` times the omitted unattenuated source
    yield; relative spectral error depends on the escaped signal. Retained
    qualification measured 1.75-2.03x warm FP64 GPU scoring gains on thick
    tungsten at ``1e-8`` with peak-normalized errors below 5e-9.

    Validation: absorption-pruning-escape-bound
    """

    threshold: float = 1e-8
    model: str = ABSORPTION_PRUNING_MODEL

    def __post_init__(self) -> None:
        if self.model != ABSORPTION_PRUNING_MODEL:
            raise ValueError(f"unknown absorption pruning model {self.model!r}")
        value = self.threshold
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not isfinite(value)
            or not 0.0 < value < 1.0
        ):
            raise ValueError("absorption pruning threshold must lie in (0, 1)")
        object.__setattr__(self, "threshold", float(value))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AbsorptionPruning:
        if not isinstance(payload, Mapping):
            raise TypeError("absorption_pruning must be a mapping")
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown absorption pruning field(s) {unknown}")
        return cls(**payload)

    def validate_case(self, case: Mapping[str, Any]) -> None:
        """Refuse routes outside the qualified final-continuum contract."""
        for key, reason in _REFUSED_KEYS.items():
            if case.get(key) is not None:
                raise ValueError(f"absorption pruning does not support {key}: {reason}")
