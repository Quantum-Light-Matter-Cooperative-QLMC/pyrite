"""The spectral guard shares the integrated-yield monitor's line population."""

from dataclasses import dataclass

import numpy as np

from ..._spectral_precision import spectral_names, validate_spectral_case


@dataclass(frozen=True)
class SpectralMeasurement:
    bands: tuple | None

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


def spectral_measurement(case, settings, start, stop):
    bands = settings.spectral_bands_eV
    if bands is not None:
        validate_spectral_case(case)
        if any(lo < start or hi > stop for lo, hi in bands):
            raise ValueError("spectral_bands_eV must lie within the CXR monitor band")
    return SpectralMeasurement(bands)
