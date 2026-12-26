"""Integrity checks for the optical score on its own photon energy axis."""

from dataclasses import asdict
from numbers import Real

import numpy as np

from .._cherenkov_config import OPTICAL_GRID_EV, Cherenkov, optical_inputs
from .._optical_payload import JOINT_DOMAIN, OPTICAL_SPECTRA, OPTICAL_UNITS, optical_content_sha256


def _matches(actual, expected):
    if expected is None or isinstance(expected, (bool, str)):
        return type(actual) is type(expected) and actual == expected
    # FP64 pulse integration can differ in the last bits between CPU and CUDA.
    return (
        isinstance(actual, Real)
        and not isinstance(actual, bool)
        and np.isfinite(actual)
        and actual >= 0
        and np.isclose(actual, expected, rtol=1e-11, atol=0.0)
    )


def _validate_projections(case, optical, detector):
    """Check population and reapply the recorded response to accepted photons."""
    from ..montecarlo.spectrum.coherent_population import physical_bunch_electrons

    if optical.get("units") != OPTICAL_UNITS or optical.get("optical_joint_domain") != JOINT_DOMAIN:
        raise ValueError("invalid optical units or downstream scope")
    energy = optical["energy_eV"]
    total = np.trapezoid(energy * optical["optical_joint"], energy)
    population = physical_bunch_electrons(case)
    if not _matches(optical.get("downstream_eV_per_primary"), total):
        raise ValueError("optical downstream energy disagrees with the joint field")
    if not _matches(optical.get("electrons_per_pulse"), population):
        raise ValueError("optical pulse population disagrees with the beam")
    reading = optical.get("optical_detected")
    expected = asdict(
        detector.predict(
            energy, optical["collected"] * population, repetition_hz=case.get("rep_rate_hz")
        )
    )
    if (
        not isinstance(reading, dict)
        or reading.keys() != expected.keys()
        or any(not _matches(reading[key], value) for key, value in expected.items())
    ):
        raise ValueError("optical_detected disagrees with the calibrated optical response")


def validate_optical(case, optical, *, components=None, spectral_axes=None) -> None:
    """Require the selected signal and exclude competing same-passage sources.

    Validation: cherenkov-tr-component-accounting
    """
    config = case.get("cherenkov")
    if config is None and optical is None:
        return
    if not isinstance(config, dict) or not isinstance(optical, dict):
        raise ValueError("optical output and case cherenkov settings must both be present")
    from ..montecarlo.spectrum._cherenkov_accounting import require_optical_ownership

    require_optical_ownership(case, components, spectral_axes=spectral_axes)
    try:
        digest = Cherenkov.from_record(config).digest
        _, detector = optical_inputs(config)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid optical case settings") from exc
    if digest != config.get("digest") or digest != optical.get("digest"):
        raise ValueError("optical digest does not match the case settings")
    count = optical.get("n_incident")
    if type(count) is not int or count < 1 or count != case.get("Ne"):
        raise ValueError("invalid optical incident count for the case Ne")
    _validate_spectra(optical)
    _validate_projections(case, optical, detector)
    try:
        checksum = optical_content_sha256(optical)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid optical score metadata") from exc
    if checksum != optical.get("content_sha256"):
        raise ValueError("optical content checksum mismatch")


def validate_optical_spectra(case, optical, cxr, brem, extras):
    """Check a typed result against both node coordinates and declared bin edges."""
    spectra = {"incoherent": cxr.incoherent, "coherent": cxr.coherent, "brem": brem, **extras}
    validate_optical(
        case,
        optical,
        components={
            "spec_transition": extras["transition"],
            "E_grid": cxr.incoherent.photon_energy_eV,
            "E_grid_brem": brem.photon_energy_eV,
        },
        spectral_axes={
            label: spectrum.bin_edges_eV
            for label, spectrum in spectra.items()
            if spectrum is not None and spectrum.bin_edges_eV is not None
        },
    )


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
            or values.dtype != np.float64
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(f"invalid optical {key} spectrum")


def require_matching_optical_case(requested, stored, *, include_xray=False) -> None:
    """Match charged histories for component joins and the entire case for reuse."""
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
        if include_xray:
            return case_digest(case)
        return case_digest({k: v for k, v in case.items() if k not in xray_keys})

    if source_digest(requested) != source_digest(stored):
        raise ValueError("optical checkpoint source case mismatch. Rerun the full case.")
