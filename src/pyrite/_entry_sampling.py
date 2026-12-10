"""Opt-in scrambled Sobol sampling of the analytic beam entrance (#1898).

A case holding ``entry_sampling`` draws each incident primary's entrance
coordinates (Gaussian spot or Twiss positions, Twiss slope residuals, energy
spread and groove phase) from independently scrambled Sobol point sets of
``scramble_size`` points instead of independent pseudo-random draws. Electron
``i`` takes point ``i mod scramble_size`` of scramble ``i // scramble_size``;
transport after entry keeps its ordinary counter-addressed streams. The record
is part of the case payload, so it enters case identity; absent, the entrance
is the ordinary IID beam bit for bit.

Each scramble is an unbiased estimate of the per-incident mean, but primaries
inside one scramble are not independent. Uncertainty must therefore come from
whole scrambles, never from per-electron sample variance, so adaptive stopping
and per-history error bars are refused. Per-incident normalization is
unchanged: every incident primary still counts in the denominator.

Experimental. Fixed-budget measurements on thin films showed 2-3x lower
variance at equal draws for line-shape observables at 100-300 keV and large
gains at the bremsstrahlung endpoint with wide energy spread; integrated
yields and thick targets gained nothing measurable (#1898).

Validation: beam-phase-space-injection, beam-energy-spread-injection
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: Versioned estimator: scrambled Sobol rows (SciPy ``qmc.Sobol``, 52-bit
#: midpoints) per scramble, scramble ``k`` seeded by ``SeedSequence(seed,
#: spawn_key=(0x189800, k))``, global electron ``i`` at row ``i % size``.
ENTRY_SAMPLING_MODEL = "scrambled-sobol-entry-v1"

#: Smallest and largest admitted points per scramble.
MIN_SCRAMBLE_SIZE = 16
MAX_SCRAMBLE_SIZE = 1 << 20

#: Fewest whole scrambles per estimator, so whole-scramble errors exist.
MIN_SCRAMBLES = 2

#: Case keys whose entrance or tallies the scrambled design does not cover.
_REFUSED_KEYS = {
    "adaptive_precision": "adaptive stopping assumes independent per-electron values",
    "coherent_emission": "coherent power has cross-electron terms over correlated entry points",
    "temporal_profile": "the longitudinal bunch draw is not part of the design",
    "channeling": "channeling entrance zones draw their own states",
    "channeling_source": "channeling entrance zones draw their own states",
    "gdf_source": "imported GDF beams have no analytic entrance",
    "groove_spacing_ang": "grooved entrances are not qualified for scrambled designs",
    "secondary_threshold_eV": "particle cascades are not qualified for scrambled designs",
    "pair_production_model": "particle cascades are not qualified for scrambled designs",
    "positron_transport": "particle cascades are not qualified for scrambled designs",
    "photon_transport": "photon transport is not qualified for scrambled designs",
    "transition_radiation": "transition radiation is not a per-history incoherent sum",
    "cone_split": "detector-cone splitting has no scrambled-entry port",
    "line_roulette": "line roulette is not qualified with scrambled entry designs",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class EntrySampling:
    """Draw beam-entrance coordinates from scrambled Sobol point sets.

    ``scramble_size`` is the number of incident primaries per independent
    scramble: a power of two from 16 to 2**20. Both history budgets must be
    whole multiples of it with at least two scrambles each. The fixed-run
    result reports standard errors over whole-scramble batches.

    Validation: beam-phase-space-injection, beam-energy-spread-injection
    """

    scramble_size: int = 4096
    model: str = ENTRY_SAMPLING_MODEL

    def __post_init__(self) -> None:
        if self.model != ENTRY_SAMPLING_MODEL:
            raise ValueError(f"unknown entry sampling model {self.model!r}")
        size = self.scramble_size
        if (
            type(size) is not int
            or not MIN_SCRAMBLE_SIZE <= size <= MAX_SCRAMBLE_SIZE
            or size & (size - 1)
        ):
            raise ValueError(
                "entry sampling scramble_size must be a power of two from "
                f"{MIN_SCRAMBLE_SIZE} to {MAX_SCRAMBLE_SIZE}"
            )

    def to_dict(self) -> dict[str, Any]:
        """The case record."""
        return {"scramble_size": self.scramble_size, "model": self.model}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EntrySampling:
        if not isinstance(payload, Mapping):
            raise TypeError("entry_sampling must be a mapping")
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown entry sampling field(s) {unknown}")
        return cls(**payload)

    def validate_case(self, case: Mapping[str, Any]) -> None:
        """Refuse uncovered routes and budgets that are not whole scrambles."""
        for key, reason in _REFUSED_KEYS.items():
            value = case.get(key)
            if value is not None and value is not False:
                raise ValueError(f"entry sampling does not support {key}: {reason}")
        size = self.scramble_size
        for key in ("Ne", "Ne_brem"):
            count = case.get(key)
            if count is None:
                continue
            if count % size or count < MIN_SCRAMBLES * size:
                raise ValueError(
                    f"entry sampling needs {key} to be a multiple of scramble_size "
                    f"({size}) with at least {MIN_SCRAMBLES} scrambles; got {count}"
                )
