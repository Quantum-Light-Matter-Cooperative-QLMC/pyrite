"""Seltzer–Berger electron energy spectra shared by transport and validation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SeltzerBergerTable:
    """Scaled bremsstrahlung cross sections ``chi[Z-1, kappa, T]`` in mb."""

    incident_energy_MeV: np.ndarray
    kappa: np.ndarray
    chi_mb: np.ndarray

    def chi(self, atomic_number: int, incident_energy_MeV: float) -> np.ndarray:
        """``chi`` on the table's ``kappa`` nodes, log-log in ``T`` between nodes.

        Validation: brem-source-comparison, seltzer-berger-partition
        """
        if not 1 <= atomic_number <= self.chi_mb.shape[0]:
            raise ValueError("atomic number outside the Seltzer-Berger table")
        lower, upper = self.incident_energy_MeV[[0, -1]]
        if not lower <= incident_energy_MeV <= upper:
            raise ValueError(
                f"Seltzer-Berger incident energy must be in [{lower:g}, {upper:g}] MeV"
            )
        log_T = np.log(self.incident_energy_MeV)
        panel = self.chi_mb[atomic_number - 1]
        return np.exp([np.interp(np.log(incident_energy_MeV), log_T, np.log(row)) for row in panel])
