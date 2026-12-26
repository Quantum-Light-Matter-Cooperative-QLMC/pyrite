"""Integrity checks for the optical score on its own photon energy axis."""

import re
from dataclasses import fields
from numbers import Real

import numpy as np

from .._optical_payload import OPTICAL_SPECTRA, optical_content_sha256
from .._util.hashing import canonical_json_digest
from ..detectors.optical_energy import OpticalPulseReading

OPTICAL_GRID_EV = np.linspace(1.5, 3.0, 33)
OPTICAL_GRID_EV.setflags(write=False)

_READING_FIELDS = {field.name for field in fields(OpticalPulseReading)}
_OPTIONAL_VALUES = {
    "average_incident_power_w",
    "average_absorbed_power_w",
    "incident_photons_per_pulse",
}


def _validate_reading(detector, reading):
    if not isinstance(reading, dict) or reading.keys() != _READING_FIELDS:
        raise ValueError("missing or incomplete optical_detected pulse reading")
    response = reading["response_sha256"]
    if (
        not isinstance(response, str)
        or not re.fullmatch("[0-9a-f]{64}", response)
        or not isinstance(detector, dict)
        or detector.get("response_sha256") != response
    ):
        raise ValueError("optical_detected detector response does not match the optical case")
    if not isinstance(reading["saturated"], bool):
        raise ValueError("invalid optical_detected saturation flag")
    for name in _READING_FIELDS - {"response_sha256", "saturated"}:
        value = reading[name]
        if value is None and name in _OPTIONAL_VALUES:
            continue
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"invalid optical_detected {name}")
    if (reading["average_incident_power_w"] is None) != (
        reading["average_absorbed_power_w"] is None
    ):
        raise ValueError("incomplete optical_detected average power")
    expected, reported = reading["expected_voltage_v"], reading["reported_voltage_v"]
    if reported > expected or reading["saturated"] != (reported < expected):
        raise ValueError("inconsistent optical_detected saturation")


def validate_optical(case, optical) -> None:
    """Require a complete, compatible score exactly when the case selects it."""
    config = case.get("cherenkov")
    if config is None and optical is None:
        return
    if not isinstance(config, dict) or not isinstance(optical, dict):
        raise ValueError("optical output and case cherenkov settings must both be present")
    try:
        digest = canonical_json_digest({k: v for k, v in config.items() if k != "digest"})
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid optical case settings") from exc
    if digest != config.get("digest") or digest != optical.get("digest"):
        raise ValueError("optical digest does not match the case settings")
    count = optical.get("n_incident")
    if type(count) is not int or count < 1 or count != case.get("Ne"):
        raise ValueError("invalid optical incident count for the case Ne")
    _validate_spectra(optical)
    _validate_reading(config.get("detector"), optical.get("optical_detected"))
    try:
        checksum = optical_content_sha256(optical)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid optical score metadata") from exc
    if checksum != optical.get("content_sha256"):
        raise ValueError("optical content checksum mismatch")


def _validate_spectra(optical):
    """All densities share the same optical axis, independent of the X-ray grid."""
    grid = optical.get("energy_eV")
    if (
        not isinstance(grid, np.ndarray)
        or grid.dtype != np.float64
        or not np.array_equal(grid, OPTICAL_GRID_EV)
    ):
        raise ValueError("invalid optical energy_eV grid")
    for key in OPTICAL_SPECTRA:
        values = optical.get(key)
        if (
            not isinstance(values, np.ndarray)
            or values.shape != grid.shape
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(f"invalid optical {key} spectrum")


def require_matching_optical_case(requested, stored) -> None:
    """Bind an optical score to its charged histories across X-ray grid repairs."""
    if requested.get("cherenkov") is None and stored.get("cherenkov") is None:
        return
    from ..montecarlo.trajectories import case_digest

    # reline and rebrem change these independently of the optical histories.
    xray_keys = {
        "E_grid",
        "E_grid_line",
        "line_grid_policy",
        "line_profile",
        "Ne_brem",
        "E_grid_brem",
        "brem_chunk",
        "brem_file",
        "brem_profile",
    }

    def source_digest(case):
        return case_digest({k: v for k, v in case.items() if k not in xray_keys})

    if source_digest(requested) != source_digest(stored):
        raise ValueError("optical checkpoint source case mismatch. Rerun the full case.")
