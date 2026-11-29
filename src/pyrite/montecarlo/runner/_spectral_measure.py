"""The spectral guard shares the integrated-yield monitor's line population."""

from dataclasses import dataclass

import numpy as np

from ..._backend import array_namespace
from ..._spectral_precision import spectral_names, validate_spectral_case


@dataclass(frozen=True)
class SpectralMeasurement:
    bands: tuple | None
    measured_bands: tuple | None
    response: tuple | None

    def configure(self, audit):
        if self.bands is not None:
            audit["spectral_bands_eV"] = self.bands

    def read(self, audit, values, count):
        if self.bands is None:
            return
        masses = audit.get("electron_spectral_mass")
        if masses is None:
            masses = np.zeros((len(self.bands), count))
        for name, row in zip(spectral_names(self.bands), masses, strict=True):
            values[name] = row
        if self.response is not None:
            module = array_namespace(masses)
            names = spectral_names(self.measured_bands, measured=True)
            for name, probabilities in zip(names, self.response, strict=True):
                # Fold each primary before taking moments so that covariance
                # between its incident bands contributes to the measured SE.
                detected = module.zeros(count, dtype=module.float64)
                for probability, row in zip(probabilities, masses, strict=True):
                    if probability:
                        detected += probability * row
                values[name] = detected


def spectral_measurement(case, settings, start, stop):
    bands = settings.spectral_bands_eV
    if bands is not None:
        validate_spectral_case(case)
        if any(lo < start or hi > stop for lo, hi in bands):
            raise ValueError("spectral_bands_eV must lie within the CXR monitor band")
    return SpectralMeasurement(
        bands, settings.spectral_measured_bands_eV, settings.spectral_response
    )


def spectral_observables(settings):
    true_bands = settings.spectral_bands_eV or ()
    measured_bands = settings.spectral_measured_bands_eV or ()
    return dict(
        zip(
            (*spectral_names(true_bands), *spectral_names(measured_bands, measured=True)),
            (*true_bands, *measured_bands),
            strict=True,
        )
    )


def spectral_uncertainty(settings, statistics):
    return {
        "units": "photons / sr / primary",
        "true_energy": _uncertainty_rows(settings.spectral_bands_eV, statistics),
        **(
            {
                "measured_energy": _uncertainty_rows(
                    settings.spectral_measured_bands_eV, statistics, measured=True
                )
            }
            if settings.spectral_response is not None
            else {}
        ),
    }


def _uncertainty_rows(bands, statistics, *, measured=False):
    return {
        "observable": "response_weighted_cxr_band_mass" if measured else "exact_sinc_cxr_band_mass",
        "bands": [
            {
                key: statistics[name][key]
                for key in ("band_eV", "n_electrons", "mean", "standard_error")
            }
            for name in spectral_names(bands, measured=measured)
        ],
    }
