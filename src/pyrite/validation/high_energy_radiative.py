"""Candidate upper-branch SDCS panels for the existing CPU and device cell integrators."""

import numpy as np

from ..montecarlo.transport.hard_radiative import _seltzer_berger_partition


def upper_branch_panels(anchor, source, energies_eV, plasma_eV, radiation_length_ang):
    """Pack electron-only rows on common k/T nodes, including the SB right limit at 100 MeV.

    The caller selects this bank strictly above 100 MeV. Each row includes the
    Migdal correction. The kernel applies dielectric suppression at the event
    energy. Use the native source knots plus a logarithmic grid as fine as the
    LPM refinement, retaining both endpoints. Return incident keV, reduced
    photon knots, row endpoints and scaled mb in the transport kernel layout.

    Validation: seltzer-berger-partition, lpm-suppression
    """
    energies = np.asarray(energies_eV, dtype=float)
    if (
        energies.ndim != 1
        or energies.size < 2
        or not np.all(np.diff(energies) > 0)
        or energies[0] < 1e8
        or energies[-1] > 1e10
    ):
        raise ValueError("expected increasing incident energies from 100 MeV through 10 GeV")
    if not 0 <= plasma_eV < np.inf:
        raise ValueError("plasma energy must be finite and nonnegative")
    rows = [
        _seltzer_berger_partition(source, anchor, energy, energy, plasma_eV, radiation_length_ang)
        for energy in energies
    ]
    lower = min(row.photon_grid_eV[1] / row.incident_energy_eV for row in rows)
    count = int(np.ceil(-128 * np.log10(lower))) + 1
    reduced = np.union1d(source.kappa, np.geomspace(lower, 1.0, count))
    chi = np.stack(
        [
            np.interp(reduced, row.photon_grid_eV / row.incident_energy_eV, row.scaled_sdcs_mb)
            for row in rows
        ]
    )
    return energies * 1e-3, reduced, np.ones_like(energies), chi
