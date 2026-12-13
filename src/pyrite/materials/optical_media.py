"""Per-medium optical bindings for staged production Cherenkov inputs (#692).

A :class:`CherenkovMedium` ties one explicit :class:`OpticalResponse` to the
amorphous charged-transport medium describing the same sample, with one
explicit closed photon band. Construction fails closed when the band crosses
unsupported data, the response is not weakly lossy inside the band, the
transport description is crystalline/unknown or its mass density disagrees
with the declared sample density. Absorption provenance is explicit:
``"tabulated-extinction"`` uses the response's own imaginary part;
``"assumed-lossless"`` is accepted only for index-only data with zero
imaginary permittivity throughout the band and is recorded as an assumption.

This is an input/provenance contract only. It enables no production scorer,
validates no source/escape physics and never infers optical data from
composition, X-ray tables or detector QE.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Any, Protocol

import numpy as np

from ._composition_density import _density
from .catalog import _get_default_catalog
from .optical import OpticalResponse, fused_silica_franta_response

__all__ = [
    "ABSORPTION_BASES",
    "DEFAULT_MAX_LOSS_TANGENT",
    "CherenkovMedium",
    "fused_silica_cherenkov_medium",
]

_RECORD_SCHEMA = "pyrite.cherenkov-medium-v1"
#: Largest accepted loss tangent ``Im epsilon / Re epsilon`` inside a band.
DEFAULT_MAX_LOSS_TANGENT = 1e-3
#: Relative tolerance between declared sample and transport mass densities.
DENSITY_RTOL = 1e-2
ABSORPTION_BASES = ("tabulated-extinction", "assumed-lossless")
#: Nominal amorphous fused-silica density [g/cm^3]; Franta states none.
_FUSED_SILICA_DENSITY = 2.20


class _CalibratedSupport(Protocol):
    """Detector with strictly increasing calibration knots in eV."""

    @property
    def energy_eV(self) -> np.ndarray: ...

    @property
    def calibration_id(self) -> str: ...


@dataclass(frozen=True)
class CherenkovMedium:
    """Explicit optical response, matching transport medium and photon band.

    ``transport_medium`` is a catalog *medium* key (amorphous, elemental
    number densities); crystal keys are refused because a crystalline
    description cannot stand in for an isotropic amorphous optical sample.
    ``density_g_cm3`` is the declared sample density with ``density_source``
    provenance; it must agree with the transport composition within
    :data:`DENSITY_RTOL`. ``band_eV`` is one closed interval [eV] inside a
    single supported response segment.
    """

    response: OpticalResponse
    transport_medium: str
    density_g_cm3: float
    density_source: str
    band_eV: tuple[float, float]
    absorption_basis: str
    max_loss_tangent: float = DEFAULT_MAX_LOSS_TANGENT

    def __post_init__(self) -> None:
        lower, upper = (float(v) for v in self.band_eV)
        object.__setattr__(self, "band_eV", (lower, upper))
        self.response.require_band(lower, upper)
        if self.absorption_basis not in ABSORPTION_BASES:
            raise ValueError(f"absorption_basis must be one of {ABSORPTION_BASES}")
        if not (isfinite(self.max_loss_tangent) and 0 < self.max_loss_tangent <= 0.1):
            raise ValueError("max_loss_tangent must be finite and in (0, 0.1]")
        if not self.density_source.strip():
            raise ValueError("density_source provenance is required")
        self._check_transport()
        eps = self._band_epsilon()
        if np.any(eps.real <= 0):
            raise ValueError(f"{self.response.medium}: Re(epsilon) <= 0 inside {self.band_eV} eV")
        tangent = float(np.max(eps.imag / eps.real))
        if tangent > self.max_loss_tangent:
            raise ValueError(
                f"{self.response.medium}: loss tangent {tangent:.3g} exceeds "
                f"{self.max_loss_tangent:.3g} inside {self.band_eV} eV; not weak-loss"
            )
        if self.absorption_basis == "assumed-lossless" and np.any(eps.imag != 0):
            raise ValueError(
                "assumed-lossless absorption requires index-only data (Im epsilon = 0 "
                "throughout the band); use tabulated-extinction"
            )

    def _check_transport(self) -> None:
        catalog = _get_default_catalog()
        key = self.transport_medium
        if key in catalog.crystals or key in catalog.materials:
            raise ValueError(
                f"transport {key!r} is crystalline; an isotropic amorphous optical "
                "response needs an amorphous catalog medium"
            )
        if key not in catalog.media:
            raise ValueError(f"unknown transport medium {key!r}; use one of {list(catalog.media)}")
        if not (isfinite(self.density_g_cm3) and self.density_g_cm3 > 0):
            raise ValueError("density_g_cm3 must be positive and finite")
        transport = _density(catalog.media[key].composition)
        if abs(transport - self.density_g_cm3) > DENSITY_RTOL * self.density_g_cm3:
            raise ValueError(
                f"transport medium {key!r} density {transport:.4g} g/cm^3 does not match "
                f"declared sample density {self.density_g_cm3:.4g} g/cm^3"
            )

    def _band_epsilon(self) -> np.ndarray:
        """Permittivity at the band endpoints and every response node inside it."""
        lower, upper = self.band_eV
        nodes = np.concatenate([e[(e > lower) & (e < upper)] for e, _ in self.response.segments])
        return np.asarray(self.response.epsilon(np.concatenate(([lower], nodes, [upper]))))

    @property
    def loss_tangent_max(self) -> float:
        """Largest ``Im epsilon / Re epsilon`` on the band's evaluation points."""
        eps = self._band_epsilon()
        return float(np.max(eps.imag / eps.real))

    @property
    def transport_composition(self) -> tuple[tuple[str, float], ...]:
        """Transport element number densities [atoms/Angstrom^3]."""
        return _get_default_catalog().media[self.transport_medium].composition

    def _identity(self) -> dict[str, Any]:
        return {
            "response_digest": self.response.digest,
            "transport_medium": self.transport_medium,
            "transport_composition": [[e, float(n)] for e, n in self.transport_composition],
            "density_g_cm3": float(self.density_g_cm3),
            "density_source": self.density_source,
            "band_eV": list(self.band_eV),
            "absorption_basis": self.absorption_basis,
            "max_loss_tangent": float(self.max_loss_tangent),
        }

    @property
    def digest(self) -> str:
        """Hash response content, transport composition, band and policies."""
        text = json.dumps(self._identity(), sort_keys=True, allow_nan=False)
        return sha256(f"{_RECORD_SCHEMA}:{text}".encode()).hexdigest()

    def require_photon_band(self, lower_eV: float, upper_eV: float) -> None:
        """Require a closed source/escape integration interval inside ``band_eV``."""
        lower, upper = self.band_eV
        if not (
            isfinite(lower_eV) and isfinite(upper_eV) and lower <= lower_eV < upper_eV <= upper
        ):
            raise ValueError(
                f"{self.response.medium}: photon interval [{lower_eV}, {upper_eV}] eV "
                f"lies outside the bound band {self.band_eV} eV"
            )

    def require_detector_support(self, detector: _CalibratedSupport) -> None:
        """Require the detector calibration to cover the whole bound band.

        Coverage of the full source band is required even where a source
        happens to vanish; no detector response is extrapolated.
        """
        knots = np.asarray(detector.energy_eV, dtype=float)
        lower, upper = self.band_eV
        if knots.size < 2 or not (knots[0] <= lower and upper <= knots[-1]):
            raise ValueError(
                f"detector {detector.calibration_id!r} calibration "
                f"[{knots[0] if knots.size else 'nan'}, {knots[-1] if knots.size else 'nan'}] eV "
                f"does not cover the {self.response.medium} band {self.band_eV} eV"
            )

    def to_record(self) -> dict[str, Any]:
        """Self-contained JSON record embedding the response record."""
        identity = self._identity()
        del identity["response_digest"]
        return {
            "schema": _RECORD_SCHEMA,
            "digest": self.digest,
            "response": self.response.to_record(),
            **identity,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> CherenkovMedium:
        """Restore a binding; schema, composition or digest drift fails closed."""
        keys = {
            "schema",
            "digest",
            "response",
            "transport_medium",
            "transport_composition",
            "density_g_cm3",
            "density_source",
            "band_eV",
            "absorption_basis",
            "max_loss_tangent",
        }
        if not isinstance(record, Mapping) or set(record) != keys:
            raise ValueError(f"cherenkov medium record requires exactly {sorted(keys)}")
        if record["schema"] != _RECORD_SCHEMA:
            raise ValueError("cherenkov medium record: unsupported schema")
        band = record["band_eV"]
        if not isinstance(band, list) or len(band) != 2:
            raise ValueError("cherenkov medium record: band_eV must be [lower, upper]")
        medium = cls(
            response=OpticalResponse.from_record(record["response"]),
            transport_medium=record["transport_medium"],
            density_g_cm3=record["density_g_cm3"],
            density_source=record["density_source"],
            band_eV=(band[0], band[1]),
            absorption_basis=record["absorption_basis"],
            max_loss_tangent=record["max_loss_tangent"],
        )
        stored = [[e, float(n)] for e, n in record["transport_composition"]]
        if stored != medium._identity()["transport_composition"]:
            raise ValueError("cherenkov medium record: transport composition changed")
        if record["digest"] != medium.digest:
            raise ValueError("cherenkov medium record: digest does not match content")
        return medium


def fused_silica_cherenkov_medium(band_eV: tuple[float, float]) -> CherenkovMedium:
    """Pinned Franta fused-silica response bound to the catalog ``sio2`` medium.

    The band is required: there is no implicit optical band. The catalog
    medium (stoichiometric SiO2, 2.20 g/cm^3) matches nominal amorphous fused
    silica; the Franta source states no density, so the nominal value is the
    declared sample density. Absorption is the source's fitted extinction,
    whose tiny/zero values are not measured bounds. Crystalline quartz is
    never substituted.
    """
    return CherenkovMedium(
        response=fused_silica_franta_response(),
        transport_medium="sio2",
        density_g_cm3=_FUSED_SILICA_DENSITY,
        density_source="nominal amorphous fused-silica density; Franta 2016 states none",
        band_eV=band_eV,
        absorption_basis="tabulated-extinction",
    )
