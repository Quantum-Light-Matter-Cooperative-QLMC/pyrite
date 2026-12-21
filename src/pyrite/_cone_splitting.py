"""Opt-in detector-cone splitting of elastic events (#203, #379).

A case holding ``cone_split`` transports its primaries with splitting plus
Russian roulette at ELSEPA elastic events toward the case's single detector
direction (:mod:`pyrite.montecarlo.transport.cone_split`). Each primary plus
its weighted copies is one statistical sample. The record is part of the case
payload, so it enters case identity; absent, transport stays analog bit for bit.

Experimental: the adaptive monitor scores weighted per-history samples, and
the spectrum phase scores each power-of-two copy-weight stratum with the
production scorers (:mod:`pyrite.montecarlo.runner.cone_split_strata`); the
line-yield audit folds copy masses per history; grid resolution sees copy lines.

Validation: detector-cone-variance-reduction
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

#: Versioned estimator: event partition, roulettes, power-of-two weight ladder
#: and copy streams.
CONE_SPLIT_MODEL = "elastic-cone-split-ladder-v1"
#: Versioned rule behind ``None`` fields; joins a record only when it is used.
CONE_SPLIT_TUNING_MODEL = "beam-lobe-angle-v1"
CONE_SPLIT_MOSAIC_MODEL = "cone-split-parent-crystallite-v1"


def sampled_cone_split(case: Mapping[str, Any]) -> bool:
    """Whether emission samples one crystallite realization per incident history."""
    return (
        case.get("cone_split") is not None
        and case.get("mosaic_mc_sampling") == "history"
        and bool(case.get("mosaic_mc_fwhm_rad"))
    )


def cone_split_mosaic_markers(case: Mapping[str, Any]) -> dict[str, str]:
    """Identify the parent-addressed sampled mosaic rule only on combined cases."""
    return {"cone_split_mosaic_model": CONE_SPLIT_MOSAIC_MODEL} if sampled_cone_split(case) else {}


#: Below this beam energy #203 measured near-unit gain (1-2 MeV h-BN).
LOW_GAIN_ENERGY_KEV = 3000.0
#: Advisory cutoff between #1533 monitor points at 2.8 and 5.4 lobe widths.
LOW_GAIN_LOBE_ANGLE = 5.0

# Automatic tuning constants, chosen on job 25283 and checked on fresh seeds (25284).
_MAX_CONE_FACTOR = 8.0
_EDGE_EMISSION_RATIO = 10.0
_WEIGHT_PER_BEAM_EMISSION = 8.0
_MAX_TARGET_WEIGHT = 0.5

_ELECTRON_REST_KEV = 510.99895

#: Case keys whose transport or tallies cannot carry per-history copy weights.
_REFUSED_KEYS = {
    "coherent_emission": "coherent emission squares a sum of amplitudes over correlated copies",
    "temporal_profile": "temporal profiles accumulate unweighted line boxes",
    "channeling": "channeling transport has no split port",
    "channeling_source": "channeling transport has no split port",
    "groove_spacing_ang": "grooved entrance faces have no split port",
    "gdf_source": "GDF beams have no split port",
    "secondary_threshold_eV": "particle cascades have no split port",
    "pair_production_model": "particle cascades have no split port",
    "positron_transport": "particle cascades have no split port",
    "photon_transport": "photon transport has no split port",
    "transition_radiation": "transition radiation is not a per-history incoherent sum",
}


class ConeSplitLowGainWarning(UserWarning):
    """Detector-cone splitting requested where #203 or #1533 measured no gain."""


def lobe_angle(E0_keV: float, detector_angle_rad: float) -> float:
    """#1533 uses ``u = gamma0 * theta`` at nominal beam energy, zero on axis.

    Validation: detector-cone-variance-reduction
    """
    return (1.0 + float(E0_keV) / _ELECTRON_REST_KEV) * float(detector_angle_rad)


def low_gain(E0_keV: float, detector_angle_rad: float) -> bool:
    """Whether splitting is not expected to beat analog at this energy and angle."""
    return (
        float(E0_keV) < LOW_GAIN_ENERGY_KEV
        or lobe_angle(E0_keV, detector_angle_rad) < LOW_GAIN_LOBE_ANGLE
    )


def automatic_cone_factor(u: float) -> float:
    """Widest useful cone, in 1/gamma0, for a detector ``u = gamma0 * theta`` off the beam.

    The #1533 tuning envelope ``B(x) = (1 + x^2)^-2`` at nominal beam energy
    requires ``B(k) >= 10 B(u)``. The cap at 8 makes this a strict inequality
    at large u. There is no positive solution on axis.

    Validation: detector-cone-variance-reduction
    """
    square = (1.0 + float(u) ** 2) / math.sqrt(_EDGE_EMISSION_RATIO) - 1.0
    if not square > 0.0:
        raise ValueError(
            f"cone split has no automatic cone at gamma0*theta = {u:.3g}. "
            "No positive radius meets the tenfold enhancement criterion. "
            "Please use analog transport or set cone_factor"
        )
    return min(_MAX_CONE_FACTOR, math.sqrt(square))


def automatic_target_weight(u: float) -> float:
    """#1533 empirical target ``8 (1 + u^2)^-2`` at nominal energy, capped at 0.5 on axis.

    Validation: detector-cone-variance-reduction
    """
    return min(_MAX_TARGET_WEIGHT, _WEIGHT_PER_BEAM_EMISSION / (1.0 + float(u) ** 2) ** 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class ConeSplitting:
    """Split elastic events toward the detector cone; roulette low-weight copies.

    The cone half-angle is ``cone_factor / gamma0`` about the case's detector
    direction; ``None`` picks the factor from beam energy and detector angle
    (:func:`automatic_cone_factor`). Elastic events below ``min_energy_fraction * E0`` stay analog.
    ``angle_scale`` (``u_ref``) applies the angle-scaled roulette; ``None``
    disables it. ``target_weight`` is the roulette target copy weight, with
    ``None`` again automatic (:func:`automatic_target_weight`), and
    ``max_copies_per_electron`` the copy buffer, which raises when full.
    A final roulette snaps each copy weight to a power of two (the weight
    ladder), so spectrum tallies can score weight strata with unchanged
    scorers. Neither choice changes expected tallies, only their variance and cost.

    Splitting is experimental and off by default. Prefer analog transport at
    5 MeV through 1 mm of h-BN with a 15 degree detector (10/100 degree sample
    tilt/azimuth). Analog won the #1533 monitor comparison. All 5, 10, 30 and
    100 MeV cases at 0.1 and 1 mm remain unqualified for full scoring at 15
    degrees. The #379 drivers default to 90 degrees.

    Validation: detector-cone-variance-reduction
    """

    cone_factor: float | None = None
    min_energy_fraction: float = 0.4
    angle_scale: float | None = 1.0
    target_weight: float | None = None
    max_copies_per_electron: int = 1024
    model: str = CONE_SPLIT_MODEL

    def __post_init__(self) -> None:
        if self.model != CONE_SPLIT_MODEL:
            raise ValueError(f"unknown cone split model {self.model!r}")
        # NumPy scalars are accepted and stored as Python numbers (JSON identity).
        for name in ("cone_factor", "min_energy_fraction", "angle_scale", "target_weight"):
            value = getattr(self, name)
            if isinstance(value, numbers.Real) and not isinstance(value, bool | float):
                object.__setattr__(self, name, float(value))
        cap = self.max_copies_per_electron
        if isinstance(cap, numbers.Integral) and not isinstance(cap, bool | int):
            object.__setattr__(self, "max_copies_per_electron", int(cap))
        for name in ("cone_factor", "target_weight", "angle_scale"):
            if getattr(self, name) is not None:
                _positive_finite(name, getattr(self, name))
        fraction = self.min_energy_fraction
        if not _is_real(fraction) or not 0.0 <= fraction < 1.0:
            raise ValueError("cone split min_energy_fraction must lie in [0, 1)")
        cap = self.max_copies_per_electron
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("cone split max_copies_per_electron must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.automatic:
            payload["tuning_model"] = CONE_SPLIT_TUNING_MODEL
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConeSplitting:
        if not isinstance(payload, Mapping):
            raise TypeError("cone_split must be a mapping")
        payload = dict(payload)
        tuning = payload.pop("tuning_model", CONE_SPLIT_TUNING_MODEL)
        if tuning != CONE_SPLIT_TUNING_MODEL:
            raise ValueError(f"cone split tuning_model must be {CONE_SPLIT_TUNING_MODEL!r}")
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown cone split field(s) {unknown}")
        return cls(**payload)

    @property
    def automatic(self) -> bool:
        """Whether any field is left to the energy and detector-angle rule."""
        return self.cone_factor is None or self.target_weight is None

    def resolved(self, E0_keV: float, detector_angle_rad: float) -> ConeSplitting:
        """Fill only omitted fields from the #1533 rule before sampling any events.

        Validation: detector-cone-variance-reduction
        """
        if not self.automatic:
            return self
        u = lobe_angle(E0_keV, detector_angle_rad)
        return replace(
            self,
            cone_factor=automatic_cone_factor(u) if self.cone_factor is None else self.cone_factor,
            target_weight=(
                automatic_target_weight(u) if self.target_weight is None else self.target_weight
            ),
        )

    def half_angle_rad(self, E0_keV: float) -> float:
        """Cone half-angle ``cone_factor / gamma0``; must lie below pi/2."""
        if self.cone_factor is None:
            raise ValueError("cone split half-angle needs a detector angle; call resolved() first")
        angle = self.cone_factor / (1.0 + float(E0_keV) / _ELECTRON_REST_KEV)
        if not 0.0 < angle < math.pi / 2:
            raise ValueError(
                f"cone split half-angle {angle:.3g} rad at {E0_keV:g} keV is not below pi/2; "
                "lower cone_factor"
            )
        return angle

    def transport_parameters(self, E0_keV: float) -> dict[str, Any]:
        """``ConeSplit`` keywords other than the detector direction, at beam energy ``E0_keV``.

        Automatic fields must be set first with :meth:`resolved`.
        """
        if self.target_weight is None:
            raise ValueError("cone split target_weight is automatic; call resolved() first")
        return {
            "half_angle_rad": self.half_angle_rad(E0_keV),
            "target_weight": float(self.target_weight),
            "max_copies_per_electron": int(self.max_copies_per_electron),
            "min_energy_keV": float(self.min_energy_fraction) * float(E0_keV),
            "angle_scale": math.inf if self.angle_scale is None else float(self.angle_scale),
            "weight_ladder": True,
        }

    def validate_case(self, case: Mapping[str, Any]) -> None:
        """Refuse configurations splitting cannot score correctly."""
        for key, reason in _REFUSED_KEYS.items():
            value = case.get(key)
            if value is not None and value is not False:
                raise ValueError(f"detector-cone splitting does not support {key}: {reason}")
        roulette = case.get("line_roulette")
        if roulette is not None and roulette is not False:
            from ._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette

            policy = LineRoulette.from_dict(roulette)
            if policy.model != SPLIT_ROULETTE_MODEL:
                raise ValueError(
                    "detector-cone splitting requires split-primary line_roulette model"
                )
            policy.validate_case(case)
        if case.get("transport_mode") == "mixed":
            raise ValueError("detector-cone splitting does not support transport_mode='mixed'")
        elastic = case.get("elastic_model", "elsepa")
        if elastic != "elsepa":
            raise ValueError(
                f"detector-cone splitting needs elastic_model='elsepa', not {elastic!r}"
            )
        if self.cone_factor is not None:
            self.half_angle_rad(case["E0_keV"])


def warn_low_gain(case: Mapping[str, Any], detector_angle_rad: float) -> None:
    """Warn when a split case sits where #203 or #1533 measured no gain."""
    E0 = float(case["E0_keV"])
    u = lobe_angle(E0, detector_angle_rad)
    if E0 < LOW_GAIN_ENERGY_KEV:
        warnings.warn(
            f"detector-cone splitting at {E0:g} keV: below {LOW_GAIN_ENERGY_KEV:g} keV the "
            "detector-cone population is not rare and #203 measured near-unit gain; "
            "the copies cost transport time without reducing variance",
            ConeSplitLowGainWarning,
            stacklevel=3,
        )
    elif u < LOW_GAIN_LOBE_ANGLE:
        warnings.warn(
            f"detector-cone splitting at {E0:g} keV with the detector "
            f"{math.degrees(detector_angle_rad):.3g} deg off the beam (gamma0*theta = {u:.3g}, "
            f"below {LOW_GAIN_LOBE_ANGLE:g}). Prefer analog transport at 5 MeV, 1 mm h-BN, "
            "15 deg based on the #1533 monitor comparison. All tested 15 deg cases "
            "remain unqualified for full scoring.",
            ConeSplitLowGainWarning,
            stacklevel=3,
        )


def _is_real(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _positive_finite(name: str, value) -> None:
    if not _is_real(value) or value <= 0.0:
        raise ValueError(f"cone split {name} must be positive and finite")


__all__ = [
    "CONE_SPLIT_MODEL",
    "CONE_SPLIT_TUNING_MODEL",
    "ConeSplitLowGainWarning",
    "ConeSplitting",
    "automatic_cone_factor",
    "automatic_target_weight",
    "lobe_angle",
    "low_gain",
    "warn_low_gain",
]
