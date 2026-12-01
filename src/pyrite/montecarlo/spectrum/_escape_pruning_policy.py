"""Serialized *qualification* policy for absorption pruning (#1568).

Not a public Numerics option: the qualification matrix and checkpoint
semantics must be established before adding it to production case identity.
Callers explicitly identify final additive scoring; unknown routes fail
closed. A disabled policy is represented by None, not a new case field.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from ._escape_pruning import escape_pruning_override, suspend_escape_pruning

MODEL = "additive-escape-pruning-v1"
QUALIFICATION_ROUTES = frozenset({"cxr-incoherent", "bremslib", "characteristic"})


@dataclass(frozen=True, slots=True)
class EscapePruningPolicy:
    threshold: float
    photon_block: int | None = None
    characteristic_group: int | None = None
    model: str = MODEL
    #: Workload admission (FP64 CuPy BremsLib above a cell floor); see
    #: ``_escape_pruning.brem_admission_refusal``. Off reproduces raw trials.
    admission: bool = False

    def __post_init__(self):
        if self.model != MODEL:
            raise ValueError("unknown escape pruning model")
        if (
            isinstance(self.threshold, bool)
            or not isfinite(self.threshold)
            or not 0.0 < self.threshold < 1.0
        ):
            raise ValueError("escape threshold must be in (0, 1)")
        for size in (self.photon_block, self.characteristic_group):
            if size is not None and (
                isinstance(size, bool) or not isinstance(size, int) or size < 1
            ):
                raise ValueError("escape block sizes must be positive integers")
        if not isinstance(self.admission, bool):
            raise TypeError("escape pruning admission must be a bool")

    def to_dict(self):
        return {
            "model": self.model,
            "threshold": float(self.threshold),
            "photon_block": self.photon_block,
            "characteristic_group": self.characteristic_group,
            "admission": self.admission,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping):
            raise TypeError("escape pruning policy must be a mapping")
        if set(value) - {"model", "threshold", "photon_block", "characteristic_group", "admission"}:
            raise ValueError("unknown escape pruning policy field")
        if "model" not in value or "threshold" not in value:
            raise ValueError("escape pruning policy requires model and threshold")
        return cls(**value)

    def final_scope(self, *, route, purpose, affine_escape):
        """Explicit benchmark scope, never inferred from a case or environment."""
        if purpose != "final-spectrum" or route not in QUALIFICATION_ROUTES:
            raise ValueError("escape pruning requires an admitted final-spectrum route")
        if affine_escape is not True:
            raise ValueError("escape pruning requires piecewise affine escape geometry")
        return escape_pruning_override(
            self.threshold,
            photon_block=self.photon_block,
            characteristic_group=self.characteristic_group,
            route=route,
            admission=self.admission,
        )


def qualification_scope(policy, *, route, purpose, affine_escape):
    """Disabled reference arms also suspend an enclosing experimental scope."""
    if policy is None:
        return suspend_escape_pruning()
    return policy.final_scope(route=route, purpose=purpose, affine_escape=affine_escape)
