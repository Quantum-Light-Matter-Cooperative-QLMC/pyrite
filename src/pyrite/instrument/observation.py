"""Frozen pixel-observation configuration and layered identities."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

from .._units import _is_pint_quantity, _scalar_quantity, normalize_unit
from .._units import _quantity_spelling as _spelling
from .._util.hashing import canonical_json_digest
from .._util.spec_defaults import UNSET, _Unset
from ..detectors import IdealPhotonCounter, Timepix3
from ..materials import CATALOG, MediumSpec
from ..materials._composition import resolve_composition
from .model import (
    FilterPlate,
    PixelScorer,
    PlanarDetector,
    Slit,
    validate_downstream_scene,
)
from .slit_source import SlitSampling

if TYPE_CHECKING:
    from pint import Quantity

AcquisitionMode = Literal["expected", "poisson"]
REALIZATION_RNG = "pyrite.coordinate-philox.v1"


def _finite_real(name: str, value: object, *, minimum: float, open_minimum: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    invalid_minimum = number <= minimum if open_minimum else number < minimum
    if not math.isfinite(number) or invalid_minimum:
        relation = "positive" if minimum == 0.0 and open_minimum else f">= {minimum:g}"
        raise ValueError(f"{name} must be finite and {relation}")
    return number


def _exposure_s(value: object, *, owner: str = "Acquisition") -> float:
    return _scalar_quantity(value, unit="s", field=f"{owner}.exposure", expected="time")


def _threshold_eV(value: object, *, owner: str = "Acquisition") -> float:
    return _scalar_quantity(
        value, unit="eV", field=f"{owner}.hit_threshold", expected="energy", allow_zero=True
    )


def _edges_eV(value: object) -> tuple[float, ...]:
    """Own explicit one-dimensional energy edges as numeric eV floats."""
    field = "Acquisition.measured_edges"
    if not _is_pint_quantity(value):
        raise TypeError(f"{field} requires a Pint quantity with energy units")
    original = np.asarray(cast(Any, value).magnitude)
    if original.ndim != 1 or original.dtype.kind not in "iuf":
        raise TypeError(f"{field} must be a real one-dimensional energy quantity")
    magnitude = np.asarray(normalize_unit(value, "eV", field=field, expected="energy"))
    with np.errstate(over="ignore", under="ignore"):
        stored = magnitude.astype(float)
    if not np.all(np.isfinite(stored)) or np.any((magnitude != 0) & (stored == 0)):
        raise ValueError(f"{field} must be finite and representable in numeric eV storage")
    return tuple(float(edge) for edge in stored)


@dataclass(frozen=True, init=False)
class Acquisition:
    """Exposure, reporting-axis, threshold, and realization configuration.

    Reporting bins are half-open ``[edge_i, edge_{i+1})``. Underflow,
    overflow, and events below ``hit_threshold_eV`` are separate accounting in
    the acquisition core; this record does not conflate those concepts with a
    detector response's physical discriminator or energy resolution.

    Keyword-only ``exposure`` (positive scalar time), ``measured_edges``
    (one-dimensional energy array) and ``hit_threshold`` (nonnegative scalar
    energy) require explicit Pint quantities and are mutually exclusive with
    the numeric ``exposure_s``, ``measured_edges_eV`` and ``hit_threshold_eV``
    fields. Read-back returns fresh quantities in s and eV; storage, identity
    and persistence stay numeric.
    """

    exposure_s: float
    measured_edges_eV: tuple[float, ...]
    hit_threshold_eV: float = 0.0
    mode: AcquisitionMode = "expected"
    seed: int | None = None

    def __init__(
        self,
        exposure_s: float | _Unset = UNSET,
        measured_edges_eV: Sequence[float] | _Unset = UNSET,
        hit_threshold_eV: float | _Unset = UNSET,
        mode: AcquisitionMode = "expected",
        seed: int | None = None,
        *,
        exposure: object = UNSET,
        measured_edges: object = UNSET,
        hit_threshold: object = UNSET,
    ) -> None:
        owner = "Acquisition"
        exposure_s = _spelling(owner, "exposure_s", exposure_s, "exposure", exposure, _exposure_s)
        edges = _spelling(
            owner,
            "measured_edges_eV",
            measured_edges_eV,
            "measured_edges",
            measured_edges,
            _edges_eV,
        )
        threshold = _spelling(
            owner,
            "hit_threshold_eV",
            hit_threshold_eV,
            "hit_threshold",
            hit_threshold,
            _threshold_eV,
        )
        if exposure_s is UNSET:
            raise TypeError("Acquisition requires exposure_s or exposure")
        if edges is UNSET:
            raise TypeError("Acquisition requires measured_edges_eV or measured_edges")
        values = {
            "exposure_s": exposure_s,
            "measured_edges_eV": edges,
            "hit_threshold_eV": 0.0 if threshold is UNSET else threshold,
            "mode": mode,
            "seed": seed,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    @property
    def exposure(self) -> Quantity:
        """Exposure time as a fresh scalar quantity in s."""
        from ..units import Q_

        return Q_(self.exposure_s, "s")

    @property
    def measured_edges(self) -> Quantity:
        """Reporting-bin edges as a fresh one-dimensional quantity in eV."""
        from ..units import Q_

        return Q_(np.array(self.measured_edges_eV, dtype=float), "eV")

    @property
    def hit_threshold(self) -> Quantity:
        """Hit threshold as a fresh scalar quantity in eV."""
        from ..units import Q_

        return Q_(self.hit_threshold_eV, "eV")

    def with_exposure(self, exposure: object) -> Self:
        """Return a copy with a validated exposure-time quantity."""
        return replace(self, exposure_s=_exposure_s(exposure))

    def with_measured_edges(self, measured_edges: object) -> Self:
        """Return a copy with validated measured-energy edges."""
        return replace(self, measured_edges_eV=_edges_eV(measured_edges))

    def with_hit_threshold(self, hit_threshold: object) -> Self:
        """Return a copy with a validated hit-threshold quantity."""
        return replace(self, hit_threshold_eV=_threshold_eV(hit_threshold))

    @classmethod
    def native(
        cls,
        *,
        exposure_s: float | _Unset = UNSET,
        hit_threshold_eV: float | _Unset = UNSET,
        mode: AcquisitionMode = "expected",
        seed: int | None = None,
        exposure: object = UNSET,
        hit_threshold: object = UNSET,
    ) -> NativeAcquisition:
        """Request native reporting bins, resolved over the complete observation.

        The sorted union of response output edges (source midpoint-cell edges
        for the ideal counter) must contain at most 65,536 bins. Resolution
        precedes acquisition identity, persistence, and Poisson realization.
        ``exposure`` / ``hit_threshold`` are the quantity spellings.
        """
        return NativeAcquisition(
            exposure_s,
            hit_threshold_eV,
            mode,
            seed,
            exposure=exposure,
            hit_threshold=hit_threshold,
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "exposure_s",
            normalize_unit(self.exposure_s, "s", field="Acquisition.exposure_s", expected="time"),
        )
        object.__setattr__(
            self,
            "measured_edges_eV",
            normalize_unit(
                self.measured_edges_eV,
                "eV",
                field="Acquisition.measured_edges_eV",
                expected="energy",
            ),
        )
        object.__setattr__(
            self,
            "hit_threshold_eV",
            normalize_unit(
                self.hit_threshold_eV,
                "eV",
                field="Acquisition.hit_threshold_eV",
                expected="energy",
            ),
        )
        object.__setattr__(
            self,
            "exposure_s",
            _finite_real("Acquisition.exposure_s", self.exposure_s, minimum=0.0, open_minimum=True),
        )
        try:
            raw_edges = tuple(self.measured_edges_eV)
        except TypeError as exc:
            raise TypeError("Acquisition.measured_edges_eV must be an iterable") from exc
        if len(raw_edges) < 2:
            raise ValueError("Acquisition.measured_edges_eV requires at least two edges")
        edges = tuple(
            _finite_real(
                "Acquisition.measured_edges_eV",
                edge,
                minimum=0.0,
                open_minimum=False,
            )
            for edge in raw_edges
        )
        if any(right <= left for left, right in zip(edges, edges[1:], strict=False)):
            raise ValueError("Acquisition.measured_edges_eV must be strictly increasing")
        object.__setattr__(self, "measured_edges_eV", edges)
        object.__setattr__(
            self,
            "hit_threshold_eV",
            _finite_real(
                "Acquisition.hit_threshold_eV",
                self.hit_threshold_eV,
                minimum=0.0,
                open_minimum=False,
            ),
        )
        if self.mode not in ("expected", "poisson"):
            raise ValueError("Acquisition.mode must be 'expected' or 'poisson'")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0
        ):
            raise ValueError("Acquisition.seed must be a nonnegative integer or None")
        if self.mode == "poisson" and self.seed is None:
            raise ValueError("Acquisition poisson mode requires seed")
        if self.mode == "expected" and self.seed is not None:
            raise ValueError("Acquisition expected mode does not accept seed")
        if self.seed is not None:
            object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def uniform(
        cls,
        *,
        exposure_s: float | _Unset = UNSET,
        minimum_eV: float | _Unset = UNSET,
        maximum_eV: float | _Unset = UNSET,
        bin_width_eV: float | _Unset = UNSET,
        hit_threshold_eV: float | _Unset = UNSET,
        mode: AcquisitionMode = "expected",
        seed: int | None = None,
        exposure: object = UNSET,
        minimum: object = UNSET,
        maximum: object = UNSET,
        bin_width: object = UNSET,
        hit_threshold: object = UNSET,
    ) -> Acquisition:
        """Construct explicit uniform reporting edges from bounds and width.

        ``exposure``, ``minimum``, ``maximum``, ``bin_width`` and
        ``hit_threshold`` are explicit-quantity spellings of the numeric
        keywords; supplying both spellings of one value conflicts.
        """
        owner = "Acquisition.uniform"
        exposure_s = _spelling(owner, "exposure_s", exposure_s, "exposure", exposure, _exposure_s)
        hit_threshold_eV = _spelling(
            owner,
            "hit_threshold_eV",
            hit_threshold_eV,
            "hit_threshold",
            hit_threshold,
            _threshold_eV,
        )
        bounds = {}
        for name, numeric, semantic in (
            ("minimum", minimum_eV, minimum),
            ("maximum", maximum_eV, maximum),
            ("bin_width", bin_width_eV, bin_width),
        ):
            value = _spelling(
                owner,
                f"{name}_eV",
                numeric,
                name,
                semantic,
                lambda q, name=name: _scalar_quantity(
                    q, unit="eV", field=f"{owner}.{name}", expected="energy", allow_zero=True
                ),
            )
            if value is UNSET:
                raise TypeError(f"{owner} requires {name}_eV or {name}")
            bounds[name] = value
        if exposure_s is UNSET:
            raise TypeError(f"{owner} requires exposure_s or exposure")
        minimum_eV, maximum_eV, bin_width_eV = (
            bounds["minimum"],
            bounds["maximum"],
            bounds["bin_width"],
        )
        if hit_threshold_eV is UNSET:
            hit_threshold_eV = 0.0
        exposure_s = normalize_unit(
            exposure_s, "s", field="Acquisition.exposure_s", expected="time"
        )
        minimum_eV = normalize_unit(minimum_eV, "eV", field="minimum_eV", expected="energy")
        maximum_eV = normalize_unit(maximum_eV, "eV", field="maximum_eV", expected="energy")
        bin_width_eV = normalize_unit(bin_width_eV, "eV", field="bin_width_eV", expected="energy")
        hit_threshold_eV = normalize_unit(
            hit_threshold_eV, "eV", field="Acquisition.hit_threshold_eV", expected="energy"
        )
        minimum = _finite_real("minimum_eV", minimum_eV, minimum=0.0, open_minimum=False)
        maximum = _finite_real("maximum_eV", maximum_eV, minimum=0.0, open_minimum=True)
        width = _finite_real("bin_width_eV", bin_width_eV, minimum=0.0, open_minimum=True)
        if maximum <= minimum:
            raise ValueError("maximum_eV must be greater than minimum_eV")
        quotient = (maximum - minimum) / width
        bins = round(quotient)
        if bins <= 0 or not math.isclose(quotient, bins, rel_tol=1.0e-12, abs_tol=1.0e-12):
            raise ValueError("measured energy range must be an integer multiple of bin_width_eV")
        edges = tuple(minimum + index * width for index in range(bins + 1))
        edges = (*edges[:-1], maximum)
        return cls(
            exposure_s=exposure_s,
            measured_edges_eV=edges,
            hit_threshold_eV=hit_threshold_eV,
            mode=mode,
            seed=seed,
        )


@dataclass(frozen=True, init=False)
class NativeAcquisition:
    """Unresolved native-bin request returned by :meth:`Acquisition.native`.

    This request has no measured edges and cannot enter counting or identity.
    Observation assembly replaces it with a concrete :class:`Acquisition`.
    ``exposure`` / ``hit_threshold`` follow :class:`Acquisition`'s quantity
    spellings, read-back and replacement.
    """

    exposure_s: float
    hit_threshold_eV: float = 0.0
    mode: AcquisitionMode = "expected"
    seed: int | None = None

    def __init__(
        self,
        exposure_s: float | _Unset = UNSET,
        hit_threshold_eV: float | _Unset = UNSET,
        mode: AcquisitionMode = "expected",
        seed: int | None = None,
        *,
        exposure: object = UNSET,
        hit_threshold: object = UNSET,
    ) -> None:
        owner = "NativeAcquisition"
        exposure_s = _spelling(
            owner,
            "exposure_s",
            exposure_s,
            "exposure",
            exposure,
            lambda q: _exposure_s(q, owner=owner),
        )
        threshold = _spelling(
            owner,
            "hit_threshold_eV",
            hit_threshold_eV,
            "hit_threshold",
            hit_threshold,
            lambda q: _threshold_eV(q, owner=owner),
        )
        if exposure_s is UNSET:
            raise TypeError("NativeAcquisition requires exposure_s or exposure")
        object.__setattr__(self, "exposure_s", exposure_s)
        object.__setattr__(self, "hit_threshold_eV", 0.0 if threshold is UNSET else threshold)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "seed", seed)
        self.__post_init__()

    exposure = Acquisition.exposure
    hit_threshold = Acquisition.hit_threshold

    def with_exposure(self, exposure: object) -> Self:
        """Return a copy with a validated exposure-time quantity."""
        return replace(self, exposure_s=_exposure_s(exposure, owner="NativeAcquisition"))

    def with_hit_threshold(self, hit_threshold: object) -> Self:
        """Return a copy with a validated hit-threshold quantity."""
        return replace(
            self, hit_threshold_eV=_threshold_eV(hit_threshold, owner="NativeAcquisition")
        )

    def __post_init__(self) -> None:
        validated = Acquisition(
            self.exposure_s, (0.0, 1.0), self.hit_threshold_eV, self.mode, self.seed
        )
        for name in ("exposure_s", "hit_threshold_eV", "mode", "seed"):
            object.__setattr__(self, name, getattr(validated, name))


@dataclass(frozen=True)
class ResolvedObservation:
    """Lowered pixel geometry and counting policy, separate from source transport.

    A native acquisition request awaits the complete source axes at assembly.
    """

    detector: PlanarDetector
    scorer: PixelScorer
    filters: tuple[FilterPlate, ...]
    acquisition: Acquisition | NativeAcquisition

    def __post_init__(self) -> None:
        if not isinstance(self.detector, PlanarDetector):
            raise TypeError("ResolvedObservation.detector must be a PlanarDetector")
        if self.detector.pixels is None:
            raise ValueError("ResolvedObservation requires detector pixels")
        if self.detector.response is None:
            raise ValueError("ResolvedObservation requires an explicit detector response")
        if not isinstance(self.scorer, PixelScorer):
            raise TypeError("ResolvedObservation.scorer must be a PixelScorer")
        if any(
            requested > available
            for requested, available in zip(
                self.scorer.angular_shape,
                self.detector.pixels.shape,
                strict=True,
            )
        ):
            raise ValueError("observation angular shape cannot exceed detector pixel shape")
        try:
            resolved_filters = tuple(self.filters)
        except TypeError as exc:
            raise TypeError("ResolvedObservation.filters must be an iterable") from exc
        if any(not isinstance(plate, FilterPlate) for plate in resolved_filters):
            raise TypeError("ResolvedObservation.filters must contain FilterPlate objects")
        object.__setattr__(self, "filters", resolved_filters)
        if not isinstance(self.acquisition, (Acquisition, NativeAcquisition)):
            raise TypeError(
                "ResolvedObservation.acquisition must be an Acquisition or native request"
            )
        validate_downstream_scene(resolved_filters, self.detector)

    def scalar_detector(self):
        """Return the unchanged legacy source-case detector projection."""
        return self.detector.scalar_detector()


@dataclass(frozen=True)
class ObservationIdentity:
    """Layered SHA-256 identities for one fully produced observation."""

    true_spatial_digest: str
    response_digest: str
    acquisition_digest: str
    observation_digest: str
    payload: Mapping[str, Any]


def _canonical_value(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _canonical_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"cannot canonicalize observation value {type(value).__name__}")


def _array_identity(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(contiguous.shape),
        "dtype": contiguous.dtype.str,
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }


def payload_digest(payload: Mapping[str, Any]) -> str:
    """SHA-256 of a canonical identity payload's compact sorted-key JSON."""
    return canonical_json_digest(payload, allow_nan=True)


def _resolved_composition(material: str | MediumSpec) -> tuple[tuple[str, float], ...]:
    return resolve_composition(material, catalog=CATALOG)


def _aperture_payload(plate: FilterPlate) -> dict[str, Any]:
    """Identify an opening in both counting and response-free observations."""
    if isinstance(plate, Slit):
        return {"shape": "slit", "width_mm": plate.width_mm, "length_mm": plate.length_mm}
    return {}


def _response_semantics(response: object) -> str:
    if isinstance(response, Timepix3):
        return "clustered-photon-event-at-incident-ray-pixel"
    if isinstance(response, IdealPhotonCounter):
        return "ideal-energy-preserving-photon-event"
    return "response-defined"


def _emission_source_payload(scorer: PixelScorer) -> str | dict[str, Any]:
    """Preserve the original point-source identity until explicitly opted in."""
    if not isinstance(scorer, SlitSampling):
        return "point-source-target-reference"
    return {"model": "separable-slit-source-v1", **_canonical_value(scorer)}


def true_spatial_payload(
    source_identity_digest: str,
    observation: ResolvedObservation,
    *,
    representative_directions_lab: np.ndarray,
    attenuation_arrays: tuple[np.ndarray, ...],
) -> dict[str, Any]:
    """Canonical true-spatial identity payload: source, geometry, filters, and scorer."""
    if (
        not isinstance(source_identity_digest, str)
        or len(source_identity_digest) != 64
        or any(character not in "0123456789abcdef" for character in source_identity_digest)
    ):
        raise ValueError("source_identity_digest must be a lowercase SHA-256 digest")
    detector = observation.detector
    return {
        "schema": "pyrite.true-spatial.v1",
        "source_identity_digest": source_identity_digest,
        "detector_geometry": {
            "pose": _canonical_value(detector.pose),
            "size_mm": list(detector.size_mm or ()),
            "pixels": _canonical_value(detector.pixels),
        },
        "filters": [
            {
                "composition": _canonical_value(_resolved_composition(plate.material)),
                "thickness_mm": plate.thickness_mm,
                "size_mm": list(plate.size_mm),
                **_aperture_payload(plate),
                "pose": _canonical_value(plate.pose),
            }
            for plate in observation.filters
        ],
        "scorer": _canonical_value(
            PixelScorer(observation.scorer.angular_shape, observation.scorer.reconstruction)
        ),
        "representative_directions_lab": _array_identity(representative_directions_lab),
        "attenuation_arrays": [_array_identity(array) for array in attenuation_arrays],
        "approximations": {
            "emission_source": _emission_source_payload(observation.scorer),
            "pixel_sampling": "centre-ray",
            "filter_interactions": "primary-attenuation-only",
        },
    }


def response_payload(response: object) -> dict[str, Any]:
    """Canonical read-time detector-response identity payload."""
    return {
        "schema": "pyrite.response.v1",
        "type": f"{type(response).__module__}.{type(response).__qualname__}",
        "config": _canonical_value(response),
        "event_semantics": _response_semantics(response),
        "spatial_calibration": (
            "uniform-uncalibrated" if isinstance(response, Timepix3) else "uniform-ideal"
        ),
    }


def acquisition_payload(
    acquisition: Acquisition,
    *,
    rep_rate_hz: float,
    bunch_charge_pc: float,
) -> dict[str, Any]:
    """Canonical acquisition identity payload, including beam normalization."""
    if not isinstance(acquisition, Acquisition):
        raise TypeError("resolve native reporting bins before acquisition identity")
    return {
        "schema": "pyrite.acquisition.v1",
        "config": _canonical_value(acquisition),
        "bin_semantics": "half-open",
        "event_accounting": ["underflow", "overflow", "below-cut", "registered"],
        "normalization": {
            "rep_rate_hz": _finite_real(
                "rep_rate_hz", rep_rate_hz, minimum=0.0, open_minimum=False
            ),
            "bunch_charge_pc": _finite_real(
                "bunch_charge_pc", bunch_charge_pc, minimum=0.0, open_minimum=False
            ),
        },
        "realization_rng": (REALIZATION_RNG if acquisition.mode == "poisson" else None),
    }


def link_identity(
    true_payload: Mapping[str, Any],
    response: Mapping[str, Any],
    acquisition: Mapping[str, Any],
) -> ObservationIdentity:
    """Digest three layer payloads and link them into one observation identity.

    Rescoring a stored observation reuses its ``true_payload`` unchanged, so the
    true-spatial digest, and the factors it names, survive response and
    acquisition changes.
    """
    true_digest = payload_digest(true_payload)
    response_digest = payload_digest(response)
    acquisition_digest = payload_digest(acquisition)
    links = {
        "schema": "pyrite.observation.v2",
        "true_spatial_digest": true_digest,
        "response_digest": response_digest,
        "acquisition_digest": acquisition_digest,
    }
    observation_digest = payload_digest(links)
    payload = MappingProxyType(
        {
            **links,
            "observation_identity_digest": observation_digest,
            "true_spatial": dict(true_payload),
            "response": dict(response),
            "acquisition": dict(acquisition),
        }
    )
    return ObservationIdentity(
        true_spatial_digest=true_digest,
        response_digest=response_digest,
        acquisition_digest=acquisition_digest,
        observation_digest=observation_digest,
        payload=payload,
    )


def observation_identity(
    source_identity_digest: str,
    observation: ResolvedObservation,
    *,
    rep_rate_hz: float,
    bunch_charge_pc: float,
    representative_directions_lab: np.ndarray,
    attenuation_arrays: tuple[np.ndarray, ...],
) -> ObservationIdentity:
    """Build independent true-spatial, response, acquisition, and full digests."""
    response = observation.detector.response
    assert response is not None
    if not isinstance(observation.acquisition, Acquisition):
        raise TypeError("resolve native reporting bins before acquisition identity")
    return link_identity(
        true_spatial_payload(
            source_identity_digest,
            observation,
            representative_directions_lab=representative_directions_lab,
            attenuation_arrays=attenuation_arrays,
        ),
        response_payload(response),
        acquisition_payload(
            observation.acquisition,
            rep_rate_hz=rep_rate_hz,
            bunch_charge_pc=bunch_charge_pc,
        ),
    )


__all__ = [
    "Acquisition",
    "NativeAcquisition",
    "AcquisitionMode",
    "ObservationIdentity",
    "REALIZATION_RNG",
    "ResolvedObservation",
    "acquisition_payload",
    "link_identity",
    "observation_identity",
    "payload_digest",
    "response_payload",
    "true_spatial_payload",
]
