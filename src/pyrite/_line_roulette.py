"""Opt-in policy for roulette on incoherent CXR line scoring (#879).

A case holding ``line_roulette`` scores each primary history's lines either
surely or with one probability floor, reweighted by its inverse. The record is
part of the case payload, so it enters case identity; absent, nothing changes.

Validation: line-scoring-roulette
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

#: Versioned estimator: pre-screen, strata and draw stream of this policy.
LINE_ROULETTE_MODEL = "exact-line-mass-two-stratum-v1"
REFERENCE_ROULETTE_MODEL = "reference-band-two-stratum-v2"
SPLIT_ROULETTE_MODEL = "split-primary-two-stratum-v3"

#: Case keys whose line scoring is not an additive per-history incoherent sum.
_REFUSED_KEYS = {
    "coherent_emission": "coherent emission squares a sum of amplitudes",
    "temporal_profile": "temporal profiles accumulate unweighted line boxes",
    "channeling": "channeling joins zones across a history",
    "max_dE_frac": "substeps of a flight add coherently, so a row has no separate line mass",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class LineRoulette:
    """Keep low-mass histories with probability ``floor`` and weight ``1/floor``.

    ``pilot_histories`` leading primaries are always scored, and the
    ``1 - keep_fraction`` quantile of their exact line masses is the threshold
    at or above which later primaries are scored surely. The optional
    ``reference-band-two-stratum-v2`` model uses the requested ceiling band
    for the pilot and probabilities on a measured-bandwidth grid, keeping
    zero reference masses surely rather than assuming they cannot radiate.

    Validation: line-scoring-roulette
    """

    floor: float
    keep_fraction: float = 0.1
    pilot_histories: int = 128
    model: str = LINE_ROULETTE_MODEL

    def __post_init__(self) -> None:
        if self.model not in (LINE_ROULETTE_MODEL, REFERENCE_ROULETTE_MODEL, SPLIT_ROULETTE_MODEL):
            raise ValueError(f"unknown line roulette model {self.model!r}")
        for name in ("floor", "keep_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
                raise ValueError(f"line roulette {name} must lie in (0, 1]")
        pilot = self.pilot_histories
        if isinstance(pilot, bool) or not isinstance(pilot, int) or pilot < 1:
            raise ValueError("line roulette pilot_histories must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LineRoulette:
        if not isinstance(payload, Mapping):
            raise TypeError("line_roulette must be a mapping")
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown line roulette field(s) {unknown}")
        return cls(**payload)

    def validate_case(self, case: Mapping[str, Any]) -> None:
        """Refuse routes whose line tally is not a sum over primary histories."""
        for key, reason in _REFUSED_KEYS.items():
            if case.get(key):
                raise ValueError(f"line roulette does not support {key}: {reason}")
        if (case.get("transition_radiation") or {}).get("model") == "two-beam":
            raise ValueError("line roulette does not support two-beam line scoring")
        if self.model == REFERENCE_ROULETTE_MODEL:
            validate_reference_roulette_case(case)
        if self.model == SPLIT_ROULETTE_MODEL:
            validate_split_roulette_case(case)
        if case.get("cxr_fiber") is not None:
            validate_fiber_reduction(case)


def validate_fiber_reduction(case: Mapping[str, Any]) -> None:
    """Only complete additive fiber domains at fixed count and bandwidth."""
    domain = case["cxr_fiber"]
    if not isinstance(domain, Mapping) or not domain.get("model"):
        raise ValueError("variance reduction requires a resolved cxr_fiber domain")
    roll = domain.get("roll_sampling", "quadrature")
    if roll not in ("quadrature", "history"):
        raise ValueError("full-fiber variance reduction requires quadrature or history roll")
    if case.get("mosaic_mc_sampling") is not None and not (
        roll == "history" and case["mosaic_mc_sampling"] == "history"
    ):
        raise ValueError("sampled fiber mosaic requires roll_sampling='history'")
    if case.get("max_dE_frac") is not None or case.get("secondary_threshold_eV") is not None:
        raise ValueError(
            "full-fiber variance reduction requires ungrouped flights without cascades"
        )
    if case.get("adaptive_precision") is not None or case.get("line_grid_policy") is not None:
        raise ValueError("full-fiber variance reduction requires fixed counts and an explicit grid")


def validate_split_roulette_case(case: Mapping[str, Any]) -> None:
    """Native single-domain CXR on explicit or non-windowed grids."""
    if case.get("cone_split") is None:
        raise ValueError("split-primary line roulette requires cone_split")
    if case.get("line_grid_policy") is not None and not (
        _grid_policy_band(case, "kinematic-ceiling")
        or _grid_policy_band(case, "resonance-population")
    ):
        raise ValueError(
            "split-primary line roulette line_grid_policy requires a non-windowed "
            "kinematic-ceiling or resonance-population bandwidth"
        )
    for key in (
        "reflection_selection",
        "transition_radiation",
        "layer_radiators",
    ):
        if case.get(key) is not None:
            raise ValueError(f"split-primary line roulette does not support {key}")
    if case.get("mosaic_fwhm_rad"):
        raise ValueError("split-primary line roulette does not support analytic mosaic_fwhm_rad")
    sampling = case.get("mosaic_mc_sampling")
    if sampling is not None and (sampling != "history" or not case.get("mosaic_mc_fwhm_rad")):
        raise ValueError("split-primary mosaic_mc_sampling requires history and a mosaic width")
    if case.get("mosaic_mc_fwhm_rad") and (
        case.get("adaptive_precision") is not None or case.get("line_grid_policy") is not None
    ):
        raise ValueError("split-primary mosaic roulette requires fixed counts and an explicit grid")
    if case.get("cxr_source") == "none" or case.get("transport_mode") == "mixed":
        raise ValueError("split-primary line roulette requires native incoherent CXR")


ADAPTIVE_ROULETTE_MODEL = "analog-mass-roulette-pilot-variance-v2"


def _grid_policy_band(case: Mapping[str, Any], policy: str) -> tuple[float, float] | None:
    grid = case.get("line_grid_policy")
    if not isinstance(grid, Mapping) or grid.get("windows") is not None:
        return None
    band = grid.get("bandwidth")
    if not isinstance(band, Mapping) or band.get("policy") != policy:
        return None
    if not {"start_eV", "stop_eV"} <= band.keys():
        return None
    return float(band["start_eV"]), float(band["stop_eV"])


def reference_roulette_band(case: Mapping[str, Any]) -> tuple[float, float] | None:
    """Requested ceiling band for measured v2/v3 scoring, not the resolved axis."""
    if (case.get("line_roulette") or {}).get("model") not in (
        REFERENCE_ROULETTE_MODEL,
        SPLIT_ROULETTE_MODEL,
    ):
        return None
    return _grid_policy_band(case, "resonance-population")


def validate_reference_roulette_case(case: Mapping[str, Any]) -> None:
    """Admit the experimental reference model only on its qualified domain."""
    if _grid_policy_band(case, "resonance-population") is None:
        raise ValueError(
            "reference-band line roulette requires non-windowed resonance-population bandwidth"
        )
    for key in ("reflection_selection", "cxr_fiber", "mosaic_mc_sampling", "cone_split"):
        if case.get(key) is not None:
            raise ValueError(f"reference-band line roulette does not support {key}")
    if case.get("transition_radiation") is not None or case.get("transport_mode") == "mixed":
        raise ValueError("reference-band line roulette requires the native incoherent line route")


def adaptive_roulette_grid_band(case: Mapping[str, Any]) -> tuple[float, float] | None:
    """Invariant monitor band: fixed kinematic endpoints or explicit v2 reference."""
    return reference_roulette_band(case) or _grid_policy_band(case, "kinematic-ceiling")


def adaptive_roulette_policy(case: Mapping[str, Any], settings: Any) -> LineRoulette | None:
    """Admit a monitor that measures the invariant roulette decision domain.

    Validation: line-scoring-roulette
    """
    payload = case.get("line_roulette")
    if payload is None:
        return None
    policy = LineRoulette.from_dict(payload)
    if case.get("cxr_fiber") is not None:
        raise ValueError(
            "adaptive line roulette requires a fixed non-fiber reflection domain; use fixed counts"
        )
    policy.validate_case(case)
    if case.get("reflection_selection") is not None:
        raise ValueError("reflection selection with line roulette requires fixed counts")
    unsupported = (
        (
            policy.model == SPLIT_ROULETTE_MODEL and bool(case.get("mosaic_mc_fwhm_rad")),
            "no split-primary mosaic",
        ),
        (
            case.get("line_grid_policy") is not None and adaptive_roulette_grid_band(case) is None,
            "an explicit line grid, non-windowed kinematic-ceiling grid, or reference-band model",
        ),
        (settings.band_eV is not None, "the default monitor band"),
        (settings.batch_means_band_eV is not None, "no batch-means diagnostics"),
        ("cxr" not in settings.observables, "a CXR stopping observable"),
        (case.get("mosaic_mc_sampling") is not None, "deterministic orientations"),
        (
            case.get("cone_split") is not None and policy.model != SPLIT_ROULETTE_MODEL,
            "analog transport or the split-primary line roulette model",
        ),
    )
    for active, requirement in unsupported:
        if active:
            raise ValueError(f"adaptive line roulette requires {requirement}; use fixed counts")
    return policy


def adaptive_roulette_floor(case: Mapping[str, Any], settings: Any) -> float | None:
    """Compatibility helper for validation and floor-bound comparisons."""
    policy = adaptive_roulette_policy(case, settings)
    return None if policy is None else policy.floor
