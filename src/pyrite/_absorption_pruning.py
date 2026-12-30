"""Opt-in absorption pruning of the final BremsLib continuum (#1568) and lines (#1600).

A case holding ``absorption_pruning`` drops escape pieces whose transmission
toward the detector is at most ``threshold`` at every photon node, in the
final continuum score only. The record is part of the case payload, so it
enters case identity; absent, scoring is unchanged bit for bit.

Experimental. Only the qualified route is pruned: FP64 CuPy BremsLib above
the workload admission floor (``montecarlo.spectrum._escape_pruning``).
Other backends, precisions, models and small calls run the analog scorer and
record why. Adaptive monitors, reflection selection, grid certification,
roulette screens and characteristic scoring are never pruned.

With ``lines`` (#1600) the final incoherent CXR line score also drops lines
whose piece-mean escape transmission at their resonance energy is below
``threshold`` (relative to the piece fraction), on the CuPy backend only.
Line yield audits see every line; selection metrics stay analog, and a
selection that scores the production axis in one pass keeps it analog.
Coherent, temporal and roulette line routes are refused.

For the positive additive continuum source, the omitted yield is at most
``threshold`` times the omitted *unattenuated* source yield. That is a
conditional absolute bound at each scored photon node. It gives no
relative-error guarantee for the escaping yield.

Validation: absorption-pruning-escape-bound
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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

#: Versioned line-route contract (#1600): final incoherent CXR lines whose
#: piece-mean transmission at their resonance energy is below ``threshold``
#: times the piece fraction are dropped after edge auditing, before reduction.
LINE_PRUNING_MODEL = "incoherent-line-pruning-v1"

#: Case keys naming routes outside the qualified line contract.
_LINE_REFUSED_KEYS = {
    "coherent_emission": "coherent line fields interfere; one line's transmission bounds nothing",
    "temporal_profile": "temporal profiles accumulate unweighted line boxes",
    "line_roulette": "line roulette screens and reweights lines; pruning is not qualified there",
}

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

    ``lines`` (experimental, #1600) applies the same threshold to final
    incoherent CXR lines: a dropped line's weight is linear in its escape
    transmission, so the omitted line area is at most ``threshold`` times its
    unattenuated area.

    Validation: absorption-pruning-escape-bound
    """

    threshold: float = 1e-8
    model: str = ABSORPTION_PRUNING_MODEL
    #: Also prune final incoherent CXR lines (#1600). Off adds nothing to the record.
    lines: bool = False
    #: The line-route contract; set from ``lines``, never chosen independently.
    lines_model: str | None = None

    def __post_init__(self) -> None:
        if self.model != ABSORPTION_PRUNING_MODEL:
            raise ValueError(f"unknown absorption pruning model {self.model!r}")
        if not isinstance(self.lines, bool):
            raise TypeError("absorption pruning lines must be a bool")
        if self.lines_model not in (None, LINE_PRUNING_MODEL if self.lines else None):
            raise ValueError(f"unknown absorption pruning lines_model {self.lines_model!r}")
        object.__setattr__(self, "lines_model", LINE_PRUNING_MODEL if self.lines else None)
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
        """The case record; continuum-only policies keep their #1568 keys exactly."""
        record: dict[str, Any] = {"threshold": self.threshold, "model": self.model}
        if self.lines:
            record.update(lines=True, lines_model=self.lines_model)
        return record

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AbsorptionPruning:
        if not isinstance(payload, Mapping):
            raise TypeError("absorption_pruning must be a mapping")
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown absorption pruning field(s) {unknown}")
        return cls(**payload)

    def validate_case(self, case: Mapping[str, Any]) -> None:
        """Refuse routes outside the qualified continuum (and line) contract."""
        for key, reason in _REFUSED_KEYS.items():
            if case.get(key) is not None:
                raise ValueError(f"absorption pruning does not support {key}: {reason}")
        if not self.lines:
            return
        for key, reason in _LINE_REFUSED_KEYS.items():
            if case.get(key) is not None:
                raise ValueError(f"absorption line pruning does not support {key}: {reason}")
