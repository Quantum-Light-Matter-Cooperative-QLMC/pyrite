"""2D transverse Bloch states of an axially channeled electron (experimental, #508).

The paraxial transverse Hamiltonian ``-(hbar^2 / 2 gamma m) nabla_perp^2 + U(r)``
of an axial string potential (:mod:`pyrite.materials.channeling.axial`) has
Bloch solutions ``psi_k(r) = A^{-1/2} sum_G c_G exp(i (k + G) . r)``;
:func:`axial_states` diagonalizes the plane-wave matrix as
:func:`pyrite.montecarlo.channeling.bloch.transverse_states` does in 1D. The
solve depends on the beam Lorentz factor, so it lives here rather than with
the crystal-only potential (#1147).

Lengths in angstroms, energies in eV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..._util.kernel_backend import kernel_backend
from ...materials.channeling.axial import AxialProfile
from ...materials.crystal import HBAR2_2M_EV_ANG2
from ._native_density import (
    native_hermitian_eigh,
    native_hermitian_eigh_batch,
    native_hermitian_eigvalsh,
)


@dataclass(frozen=True)
class AxialStates:
    """Plane-wave eigenstates of one axial profile at one Bloch ``k``.

    Attributes
    ----------
    profile
        The string potential.
    gamma
        Lorentz factor (transverse mass ``gamma m``).
    k_inv_ang
        Bloch wavevector ``(k_x, k_y)`` [1/angstrom].
    orders
        Plane-wave orders ``(m, n)`` of the basis, shape ``(n_basis, 2)``.
    energies_eV
        Ascending transverse energies [eV].
    coefficients
        Eigenvectors as columns, shape ``(n_basis, n_basis)``.
    """

    profile: AxialProfile
    gamma: float
    k_inv_ang: tuple[float, float]
    orders: np.ndarray
    energies_eV: np.ndarray
    coefficients: np.ndarray

    def wavefunction(self, x_ang, y_ang, state: int) -> np.ndarray:
        """Return ``psi(x, y)`` of one state, normalized over one cell."""
        gx, gy = self.profile.g_inv_ang
        kx = self.k_inv_ang[0] + self.orders[:, 0] * gx
        ky = self.k_inv_ang[1] + self.orders[:, 1] * gy
        ex = np.exp(1j * np.multiply.outer(np.asarray(x_ang, float), kx))
        ey = np.exp(1j * np.multiply.outer(np.asarray(y_ang, float), ky))
        c = self.coefficients[:, state] / np.sqrt(self.profile.area_ang2)
        return np.einsum("ib,b,jb->ij", ex, c, ey)


def axial_states(
    profile: AxialProfile,
    gamma: float,
    k_inv_ang: tuple[float, float] = (0.0, 0.0),
    max_order: tuple[int, int] | int = 8,
) -> AxialStates:
    """Solve the 2D transverse Bloch eigenproblem at one ``k``.

    Parameters
    ----------
    profile
        Axial string potential.
    gamma
        Lorentz factor; the kinetic term uses mass ``gamma m``.
    k_inv_ang
        Bloch wavevector ``(k_x, k_y)`` [1/angstrom].
    max_order
        Highest plane-wave order per axis; the basis has
        ``(2 M_x + 1)(2 M_y + 1)`` waves.

    Returns
    -------
    AxialStates
        Ascending eigenstates.

    Validation: cr-axial-2d-eigenproblem
    """
    if gamma < 1.0:
        raise ValueError("gamma must be >= 1")
    orders = _axial_orders(max_order)
    hamiltonian = _axial_hamiltonian(profile, gamma, k_inv_ang, max_order)
    native = native_hermitian_eigh(hamiltonian)
    if native is None:
        energies, vectors = np.linalg.eigh(hamiltonian)
    else:
        energies, vectors = native
    return AxialStates(
        profile=profile,
        gamma=float(gamma),
        k_inv_ang=(float(k_inv_ang[0]), float(k_inv_ang[1])),
        orders=orders,
        energies_eV=energies,
        coefficients=vectors,
    )


def axial_catalog_solves(
    profile: AxialProfile,
    gamma: float,
    edges: list[tuple[float, float]],
    max_order: tuple[int, int] | int,
):
    """The ``k = 0`` eigenstates and band-edge energies of a line catalog.

    Under ``rust`` the three Hamiltonians (``k = 0`` plus every band edge in
    ``edges``) are built up front and solved by one batched native call, so
    the solves run concurrently, each bit-identical to the single-matrix
    native call. Under ``numba`` return ``None`` so the caller keeps the
    reference path.

    Returns
    -------
    tuple
        ``(states, edge_energies)``: the ``k = 0`` :class:`AxialStates` and
        the ascending band-edge eigenvalues of every ``k`` in ``edges``.

    Validation: cr-axial-2d-eigenproblem
    """
    if kernel_backend() != "rust":
        return None
    ks = [(0.0, 0.0), *edges]
    matrices = np.stack([_axial_hamiltonian(profile, gamma, k, max_order) for k in ks])
    want_vectors = np.array([True] + [False] * len(edges))
    energies, vectors = native_hermitian_eigh_batch(matrices, want_vectors)
    states = AxialStates(
        profile=profile,
        gamma=float(gamma),
        k_inv_ang=(0.0, 0.0),
        orders=_axial_orders(max_order),
        energies_eV=energies[0],
        # Copy out of the batch: its values-only blocks are zero padding that a
        # cached catalog should not keep alive.
        coefficients=vectors[0].copy(),
    )
    return states, list(energies[1:])


def _axial_orders(max_order: tuple[int, int] | int) -> np.ndarray:
    """Plane-wave orders ``(m, n)`` of the basis, shape ``(n_basis, 2)``."""
    if isinstance(max_order, int):
        mx = my = max_order
    else:
        mx, my = (int(v) for v in max_order)
    om, on = np.meshgrid(np.arange(-mx, mx + 1), np.arange(-my, my + 1), indexing="ij")
    return np.stack([om.ravel(), on.ravel()], 1)


def _axial_hamiltonian(
    profile: AxialProfile,
    gamma: float,
    k_inv_ang: tuple[float, float],
    max_order: tuple[int, int] | int,
) -> np.ndarray:
    """The plane-wave Hamiltonian of :func:`axial_states` at one Bloch ``k``."""
    orders = _axial_orders(max_order)
    gx, gy = profile.g_inv_ang
    kx = k_inv_ang[0] + orders[:, 0] * gx
    ky = k_inv_ang[1] + orders[:, 1] * gy
    pm, pn = profile.max_order
    dm = orders[:, None, 0] - orders[None, :, 0]
    dn = orders[:, None, 1] - orders[None, :, 1]
    inside = (np.abs(dm) <= pm) & (np.abs(dn) <= pn)
    u = np.where(
        inside, profile.potential_eV[np.clip(dm + pm, 0, 2 * pm), np.clip(dn + pn, 0, 2 * pn)], 0.0
    )
    return u + np.diag(HBAR2_2M_EV_ANG2 / gamma * (kx**2 + ky**2))


def _axial_energies(
    profile: AxialProfile,
    gamma: float,
    k_inv_ang: tuple[float, float],
    max_order: tuple[int, int] | int,
) -> np.ndarray:
    """Ascending band energies at one Bloch ``k``, without eigenvectors.

    Under ``numba`` this is ``np.linalg.eigh(H)[0]``, bit-identical to
    ``axial_states(...).energies_eV``; under ``rust`` the values-only native
    solve.

    Validation: cr-axial-2d-eigenproblem
    """
    hamiltonian = _axial_hamiltonian(profile, gamma, k_inv_ang, max_order)
    native = native_hermitian_eigvalsh(hamiltonian)
    if native is None:
        return np.linalg.eigh(hamiltonian)[0]
    return native


__all__ = ["AxialStates", "axial_states"]
