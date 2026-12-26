"""Portable, single-window optical observations independent of X-ray acquisition."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .._cherenkov_config import Cherenkov, optical_inputs
from .._optical_payload import OPTICAL_SPECTRA
from .._util.arrays import readonly_array
from .._util.hashing import canonical_json_digest
from ..detectors.optical_energy import CalibratedPulseEnergyDetector, OpticalPulseReading
from ..results._optical import validate_optical
from ..results.model import Result
from ..results.store import DEFAULT_BUNCH_CHARGE_PC

OPTICAL_SCHEMA = "pyrite.observation-optical.v1"
_ARRAYS = ("energy_eV", *OPTICAL_SPECTRA)
_CASE_KEYS = ("cherenkov", "Ne", "bunch_charge_pc", "rep_rate_hz")


@dataclass(frozen=True)
class StoredOpticalObservation:
    """One whole-window pulse and the spectra needed to change its calibration.

    ``optical`` retains the native grid in eV, densities in photons per eV
    per incident primary, and the producing detector's ``optical_detected``
    reading. ``cherenkov.to_record()`` includes the medium, model, aperture
    and response. The source key links to the original transport case.
    """

    digest: str
    source_identity_digest: str
    cherenkov: Cherenkov
    bunch_charge_pc: float
    rep_rate_hz: float | None
    optical: Mapping[str, Any]
    provenance: Mapping[str, Any]

    @property
    def response(self) -> CalibratedPulseEnergyDetector:
        """Original detector calibration, including the absorptance knots."""
        return optical_inputs(self.cherenkov.to_record())[1]

    def rescore(
        self, *, response: CalibratedPulseEnergyDetector | None = None
    ) -> OpticalPulseReading:
        """Predict a pulse from collected photons, with optional replacement calibration.

        The optical aperture, grid, charge and repetition rate remain fixed.
        The same band and calibration-knot restrictions apply as in simulation.
        """
        if response is None:
            response = self.response
        else:
            inputs = self.cherenkov.to_record()
            medium, _ = optical_inputs(inputs)
            Cherenkov(medium, response, distance_um=inputs["distance_um"])
        return response.predict(
            self.optical["energy_eV"],
            self.optical["collected"] * self.optical["electrons_per_pulse"],
            repetition_hz=self.rep_rate_hz,
        )


def optical_record(result: Result, provenance: dict[str, Any]) -> dict[str, Any]:
    """Bind the small optical arrays to the source without copying X-ray grids."""
    optical = result.optical
    if optical is None:
        raise ValueError("put_optical requires a result with an optical score")
    validate_optical(result.case, optical)
    case = {key: result.case[key] for key in _CASE_KEYS if key in result.case}
    identity = {
        "schema": OPTICAL_SCHEMA,
        "source_identity_digest": result.provenance.identity_digest,
        "case": case,
        "optical": {**optical, **{k: optical[k].tolist() for k in _ARRAYS}},
    }
    # As in counting observations, a new case label or software environment
    # cannot change the scientific identity of an otherwise identical score.
    return {
        **identity,
        "observation_identity_digest": canonical_json_digest(identity),
        "provenance": provenance,
        "provenance_sha256": canonical_json_digest(provenance),
    }


def decode_optical(record: Mapping[str, Any], digest: str) -> StoredOpticalObservation:
    """Rebuild and validate the score and its full portable measurement inputs."""
    identity = dict(record)
    provenance = identity.pop("provenance")
    if (
        identity.pop("observation_identity_digest") != digest
        or identity.pop("provenance_sha256") != canonical_json_digest(provenance)
        or canonical_json_digest(identity) != digest
    ):
        raise ValueError("optical observation digest mismatch")
    case = identity["case"]
    cherenkov = Cherenkov.from_record(case["cherenkov"])
    optical = dict(identity["optical"])
    for key in _ARRAYS:
        optical[key] = readonly_array(optical[key])
    validate_optical(case, optical)
    optical["optical_detected"] = MappingProxyType(optical["optical_detected"])
    return StoredOpticalObservation(
        digest=digest,
        source_identity_digest=identity["source_identity_digest"],
        cherenkov=cherenkov,
        bunch_charge_pc=case.get("bunch_charge_pc", DEFAULT_BUNCH_CHARGE_PC),
        rep_rate_hz=case.get("rep_rate_hz"),
        optical=MappingProxyType(optical),
        provenance=MappingProxyType(provenance),
    )
