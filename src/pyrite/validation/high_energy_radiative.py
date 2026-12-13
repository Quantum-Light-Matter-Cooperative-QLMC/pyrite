"""Candidate upper-branch SDCS panels for the existing CPU and device cell integrators."""

from dataclasses import dataclass

import numpy as np

from ..montecarlo.transport.hard_radiative import (
    _seltzer_berger_partition,
    pack_radiative_layer_tables,
)


def upper_branch_panels(anchor, source, energies_eV, plasma_eV, radiation_length_ang):
    """Pack electron-only rows on common k/T nodes, including the SB right limit at 100 MeV.

    The caller selects this bank strictly above 100 MeV. Each row includes the
    Migdal correction. The kernel applies dielectric suppression at the event
    energy. Use the native source knots plus a logarithmic grid as fine as the
    LPM refinement, retaining both endpoints. Return incident keV, reduced
    photon knots, row endpoints and scaled mb in the transport kernel layout.

    Validation: seltzer-berger-partition, lpm-suppression
    """
    if radiation_length_ang is None or not 0 < radiation_length_ang < np.inf:
        raise ValueError("radiation length must be finite and positive")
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


@dataclass(frozen=True)
class ElectronRadiativeLayer:
    """Two separately interpolated energy banks for one candidate transport layer."""

    lower: tuple
    upper: tuple
    minimum_eV: float
    maximum_eV: float

    def bank(self, energy_eV, *, projectile):
        """Select from pre-event kinetic energy. Kernels otherwise clamp out of range."""
        if projectile != "electron":
            raise ValueError("candidate radiative layer requires an electron")
        if not self.minimum_eV <= energy_eV <= self.maximum_eV:
            raise ValueError("electron kinetic energy outside the prepared banks")
        return self.lower if energy_eV <= 1e8 else self.upper


def prepare_electron_layer(
    composition, anchors, source, minimum_eV, upper_nodes_eV, radiation_length_ang
):
    """Stage a mixed layer with one plasma energy and radiation length for every element.

    Both banks use the existing packed transport ABI. The 100 MeV rows are
    separate so interpolation cannot smear the source switch. Densities in the
    composition are atoms per cubic angstrom. Validation: seltzer-berger-partition
    """
    composition = tuple(composition)
    nodes = np.asarray(upper_nodes_eV, dtype=float)
    if nodes.ndim != 1 or nodes.size < 2 or nodes[0] != 1e8 or not 0 < minimum_eV <= 1e8:
        raise ValueError("the two electron banks must meet at 100 MeV")
    if any(not 0 < density < np.inf for _, density in composition):
        raise ValueError("number densities must be positive and finite")
    lower = pack_radiative_layer_tables([composition], anchors, minimum_eV, 1e8, dielectric=True)
    nel, _, z, density, _, _, _, _, plasma = lower
    panels = [
        upper_branch_panels(anchors[symbol], source, nodes, plasma[0], radiation_length_ang)
        for symbol, _ in composition
    ]
    # The reduced mesh depends on the layer and the incident grid. Elements
    # may have different ordinates, but must share the rectangular ABI stride.
    incident, reduced, top, chi = (
        np.stack(field)[None, ...] for field in zip(*panels, strict=True)
    )
    upper = (
        nel,
        np.full(z.shape, nodes.size, dtype=np.int32),
        z,
        density,
        incident,
        reduced,
        top,
        chi,
        plasma,
    )
    return ElectronRadiativeLayer(lower, upper, minimum_eV, nodes[-1])
