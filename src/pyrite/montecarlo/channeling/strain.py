"""Planar channeling radiation over a quasi-static tilt/strain ensemble (#1340).

Each member is :func:`~.emission.channeling_spectrum` for a frozen local
lattice: the entrance incidence is shifted by a tilt node and the planar
profile is rebuilt on a cell strained by a strain node
(:func:`pyrite.materials.strain.strained_planar_profile`). The ensemble
spectrum is the quadrature-weighted sum of the member spectra. A thin crystal
is assumed: the tilt changes the *entry* populations; dechanneling over a
thick crystal reduces the contrast, and a tilt that varies along the path is
out of scope.

Validation: strain-quasi-static-ensemble
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...materials.crystal import CRYSTALS, reciprocal_g_vector
from ...materials.strain import LatticeStrain, QuasiStaticDistribution, strained_planar_profile
from .density import DensityMatrixSolver
from .emission import ChannelingSpectrum, channeling_spectrum
from .operators import electronic_kernel, tds_kernel

__all__ = ["PlanarEnsemble", "planar_strain_ensemble"]


@dataclass(frozen=True)
class PlanarEnsemble:
    """Member spectra of a planar tilt x strain ensemble and their weights.

    ``members[i][j]`` is the spectrum at tilt node ``tilt_rad[i]`` (added to
    the base incidence) and strain node ``strain[j]``; ``weights`` is the outer
    product of the per-variable quadrature weights and sums to one.
    """

    tilt_rad: NDArray
    tilt_weights: NDArray
    strain: NDArray
    strain_weights: NDArray
    members: tuple[tuple[ChannelingSpectrum, ...], ...]

    @property
    def weights(self) -> NDArray:
        return np.outer(self.tilt_weights, self.strain_weights)

    def average(self, quantity: Callable[[ChannelingSpectrum], Any]):
        """Weighted ensemble mean of ``quantity(member)`` (arrays broadcast)."""
        w = self.weights
        return sum(
            w[i, j] * np.asarray(quantity(member))
            for i, row in enumerate(self.members)
            for j, member in enumerate(row)
        )

    @property
    def spectrum(self) -> NDArray:
        """Ensemble ``d^2N / dE dOmega`` [photons/eV/sr/electron]."""
        return self.average(lambda member: member.spectrum)


def _default_solver(profile, kinetic_eV: float) -> DensityMatrixSolver:
    kernel = tds_kernel(profile, kinetic_eV) + electronic_kernel(profile, kinetic_eV)
    return DensityMatrixSolver(profile, kinetic_eV, kernel)


def _check_plane_normal(crystal: str, hkl, mode: LatticeStrain) -> None:
    """Refuse a biaxial mode that rotates the normal of ``hkl``.

    That rotation would shift the entry incidence by an amount that depends on
    the beam geometry, which the planar ensemble does not take.
    """
    assert mode.normal_hkl is not None
    lattice = CRYSTALS[crystal]["lattice"]
    axis, axis_mag = reciprocal_g_vector(mode.normal_hkl, lattice)
    plane, plane_mag = reciprocal_g_vector(hkl, lattice)
    cosine = abs(float(np.dot(axis, plane))) / (axis_mag * plane_mag)
    if min(cosine, 1.0 - cosine) > 1e-9:
        raise ValueError("biaxial normal_hkl must lie along or normal to the plane normal of hkl")


def planar_strain_ensemble(
    crystal: str,
    hkl,
    kinetic_eV: float,
    thickness_ang: float,
    photon_energy_eV,
    theta_rad,
    phi_rad=0.0,
    *,
    tilt: QuasiStaticDistribution | None = None,
    strain: QuasiStaticDistribution | None = None,
    strain_mode: LatticeStrain | None = None,
    n_tilt: int = 4,
    n_strain: int = 2,
    even_tilt: bool = False,
    temperature_K: float = 293.15,
    solver_factory: Callable[[Any, float], DensityMatrixSolver] | None = None,
    **spectrum_kwargs,
) -> PlanarEnsemble:
    """Return the planar CR spectrum averaged over local tilt and strain.

    Parameters
    ----------
    crystal, hkl, temperature_K
        Catalog crystal key and plane family, as
        :func:`~pyrite.materials.channeling.planar_profile`.
    kinetic_eV, thickness_ang, photon_energy_eV, theta_rad, phi_rad
        As :func:`~.emission.channeling_spectrum`.
    tilt, strain
        Distributions of local entrance tilt [rad] (added to
        ``incidence_rad``) and lattice strain; ``None`` is none.
    strain_mode
        Strain geometry (default isotropic); its own ``strain`` is ignored. With
        nonzero strain, a biaxial normal must lie along or perpendicular to the
        normal of ``hkl``; an oblique one rotates the planes and is refused.
    n_tilt, n_strain
        Quadrature evaluations per variable.
    even_tilt
        Declare the response even in tilt (symmetric well, zero base
        incidence and offset) to halve the tilt evaluations. A truncated
        Bloch basis breaks that symmetry; check ``+/-`` members when unsure.
    solver_factory
        ``(profile, kinetic_eV) -> DensityMatrixSolver``; default TDS plus
        electronic kernels.
    **spectrum_kwargs
        Passed to :func:`~.emission.channeling_spectrum`.

    Validation: strain-quasi-static-ensemble
    """
    base_incidence = float(spectrum_kwargs.pop("incidence_rad", 0.0))
    if even_tilt and base_incidence != 0.0:
        raise ValueError("even_tilt needs zero base incidence")
    factory = _default_solver if solver_factory is None else solver_factory
    mode = LatticeStrain(0.0) if strain_mode is None else strain_mode
    tilt_nodes, tilt_w = (tilt or QuasiStaticDistribution()).nodes(n_tilt, even=even_tilt)
    strain_nodes, strain_w = (strain or QuasiStaticDistribution()).nodes(n_strain)
    if mode.normal_hkl is not None and np.any(strain_nodes):
        _check_plane_normal(crystal, hkl, mode)
    columns = []
    for eps in strain_nodes:
        profile = strained_planar_profile(crystal, hkl, mode.with_strain(eps), temperature_K)
        solver = factory(profile, kinetic_eV)
        columns.append(
            [
                channeling_spectrum(
                    solver,
                    thickness_ang,
                    photon_energy_eV,
                    theta_rad,
                    phi_rad,
                    incidence_rad=base_incidence + float(t),
                    **spectrum_kwargs,
                )
                for t in tilt_nodes
            ]
        )
    members = tuple(tuple(col[i] for col in columns) for i in range(tilt_nodes.size))
    return PlanarEnsemble(tilt_nodes, tilt_w, strain_nodes, strain_w, members)
