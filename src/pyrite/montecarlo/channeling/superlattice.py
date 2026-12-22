"""Planar channeling in a kinked strained-layer superlattice (#1342, research).

A [100]-grown diamond-structure superlattice keeps one in-plane lattice
constant ``a_p`` in every layer, while the growth constant ``a_n`` alternates.
The (1-10) planes, inclined at about 45 degrees to the growth axis, therefore
kink at each interface (Ashrafi, Saenz, Ueberall & Fusina, JOSA B 8, 2513
(1991)). Three models share the layer description:

* :func:`layer_line_strengths`: Ashrafi's coarse picture, one independent
  bound-bound line sum per layer at the layer's local incidence;
* :func:`coherent_spectrum`: the scattering-free amplitude through the whole
  stack, with the continuous wavefunction re-projected at every interface;
* :class:`SuperlatticeSolver`: the same dynamics for the density matrix with
  TDS, electronic and alloy-disorder scattering, and the two-time force
  correlation propagated across interfaces (no per-layer line model).

**Interface map.** Commensurate growth makes the component of the planar
reciprocal vector along the interface common to both layers. Matching the
wavefunction on the interface therefore keeps each transferred order: a wave
``q = kappa_j + s g_j`` (``s`` integer for Bragg orders, fractional after random
transfers) continues as ``kappa_j' + s g_j'``, where ``kappa_j = k sin(psi - axis_j)``
is the local momentum of the incident wave. On amplitudes labelled by ``s``
the map ``T e^{i p dpsi x / hbar}`` is the identity, hence unitary.

**Emission.** Forward photons, dipole limit, force form of the velocity
correlation. Not modelled: recoil, incoherent bremsstrahlung, absorption, interface
roughness, backscatter, axial effects, and PXR.

Lengths in angstroms, energies in eV, angles in radians. CPU only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import fft as sp_fft
from scipy.linalg import expm

from ...materials.atomic import Z_TABLE, cromer_mann_f0
from ...materials.channeling.potential import F0_S_MAX_INV_ANG, PlanarProfile
from ...materials.crystal import ALPHA_FS, E2_EV_ANG, HBARC_EV_ANG, M_E_EV
from ..transport.shell_oscillators import MaterialShellOscillators, build_shell_oscillators
from .bloch import entry_populations, longitudinal_kinematics, transverse_states
from .operators import (
    _GL,
    _Q_MAX_INV_ANG,
    ScatteringKernel,
    _geometric_edges,
    _kinematics,
    _panels,
    _potential,
    _transfer_bins,
    electronic_kernel,
    tds_kernel,
)

_SITES_PER_CELL = 8
MECHANISMS = ("tds", "electronic", "alloy")


@dataclass(frozen=True)
class SuperlatticeLayer:
    """One coherently strained diamond-structure layer grown along [100].

    ``composition`` holds site fractions (sum one), ``a_normal_ang`` and
    ``a_parallel_ang`` the strained lattice constants along and across the
    growth axis, ``thickness_ang`` the thickness along growth, and ``u_rms_ang``
    the one-dimensional RMS thermal displacement of each element.

    Validation: cr-planar-strained-superlattice
    """

    composition: Mapping[str, float]
    a_normal_ang: float
    a_parallel_ang: float
    thickness_ang: float
    u_rms_ang: Mapping[str, float]

    def __post_init__(self) -> None:
        fractions = np.array(list(self.composition.values()), dtype=float)
        if not fractions.size or np.any(fractions <= 0.0) or not np.isclose(fractions.sum(), 1.0):
            raise ValueError("composition must hold positive site fractions that sum to one")
        if missing := set(self.composition) - set(self.u_rms_ang):
            raise ValueError(f"u_rms_ang is missing {sorted(missing)}")
        sizes = (self.a_normal_ang, self.a_parallel_ang, self.thickness_ang)
        sizes += tuple(self.u_rms_ang[el] for el in self.composition)
        if not all(np.isfinite(v) and v > 0.0 for v in sizes):
            raise ValueError("layer lengths must be finite and positive")

    @property
    def axis_rad(self) -> float:
        """Angle of the [110] channel from the 45-degree direction, positive toward [010]."""
        return float(np.pi / 4.0 - np.arctan2(self.a_normal_ang, self.a_parallel_ang))

    def path_ang(self, incidence_rad: float) -> float:
        """Beam path through the layer, ``t / cos(pi/4 + incidence)``.

        Set by the beam, not by the channel direction: the wave is matched on
        planes of constant growth depth (:func:`_hamiltonians`).
        """
        return self.thickness_ang / float(np.cos(np.pi / 4.0 + incidence_rad))

    @property
    def site_density(self) -> float:
        """Atomic sites per angstrom^3 of the tetragonal cell."""
        return _SITES_PER_CELL / (self.a_normal_ang * self.a_parallel_ang**2)


# ---------------------------------------------------------------------------
# Virtual crystal and scattering
# ---------------------------------------------------------------------------


def virtual_crystal_profile(
    layer: SuperlatticeLayer, *, s_max_inv_ang: float = F0_S_MAX_INV_ANG
) -> PlanarProfile:
    """(1-10) planar profile of the composition-averaged (virtual) crystal.

    ``U_m = sum_e c_e U_m^e``: the site average of the Mott--Bethe potential of
    :func:`~pyrite.materials.channeling.planar_profile`, on the strained cell.
    Every site lies on a (220) plane, so the period is
    ``d = 1 / (2 sqrt(1/a_n^2 + 1/a_p^2))`` and all structure factors are one.
    Independent atoms: no bonding charge. A pure element gives its own crystal.

    Validation: cr-planar-strained-superlattice
    """
    g = 4.0 * np.pi * np.hypot(1.0 / layer.a_normal_ang, 1.0 / layer.a_parallel_ang)
    g_m = np.arange(int(4.0 * np.pi * s_max_inv_ang / g) + 1) * g
    potential, nuclear, electrons = np.zeros((3, g_m.size), dtype=complex)
    for element, fraction in layer.composition.items():
        smear = fraction * np.exp(-0.5 * (layer.u_rms_ang[element] * g_m) ** 2)
        f0 = np.concatenate([[Z_TABLE[element]], cromer_mann_f0(element, g_m[1:])])
        nuclear += smear
        electrons += smear * f0
        potential[1:] -= (
            4.0 * np.pi * E2_EV_ANG * ((Z_TABLE[element] - f0) * smear)[1:] / g_m[1:] ** 2
        )
    density = layer.site_density
    label = "+".join(f"{el}{frac:g}" for el, frac in layer.composition.items())
    return PlanarProfile(
        crystal=f"virtual:{label}",
        hkl=(1, -1, 0),
        period_ang=float(2.0 * np.pi / g),
        potential_eV=potential * density,
        nuclear_density=nuclear * density,
        electron_density=electrons * density,
        temperature_K=float("nan"),
        b_factors_ang2={el: 8.0 * np.pi**2 * layer.u_rms_ang[el] ** 2 for el in layer.composition},
    )


def alloy_disorder_kernel(
    layer: SuperlatticeLayer,
    profile: PlanarProfile,
    kinetic_energy_eV: float,
    *,
    n_cells: int,
    max_order: int,
) -> ScatteringKernel:
    """Static substitutional-disorder kernel of an uncorrelated binary alloy.

    With independent site occupations the incoherent part of the single-site
    scattering is ``<|V|^2> - |<V>|^2 = sum_e c_e |v_e|^2 (1 - e^{-u_e^2 q^2})
    + c_1 c_2 |D|^2``, with ``D(q) = v_1 e^{-u_1^2 q^2/2} - v_2 e^{-u_2^2 q^2/2}``.
    The first term is the TDS of :func:`~.operators.tds_kernel`; this kernel is
    the second (Nordheim) term in the momentum form of that module. For
    ``q`` above the screening momentum ``|D|^2 -> (4 pi e^2 / q^2)^2 (Z_1 - Z_2)^2``.

    Validation: cr-planar-strained-superlattice
    """
    if len(layer.composition) != 2:
        raise ValueError("alloy disorder needs a binary composition")
    (el1, c1), (el2, c2) = layer.composition.items()
    u1, u2 = layer.u_rms_ang[el1], layer.u_rms_ang[el2]

    def contrast(q):
        return _potential(el1, q) * np.exp(-0.5 * (u1 * q) ** 2) - _potential(el2, q) * np.exp(
            -0.5 * (u2 * q) ** 2
        )

    hbar_v = _kinematics(kinetic_energy_eV)
    g = profile.g_inv_ang
    strength = layer.site_density * c1 * c2 / (2.0 * np.pi * hbar_v) ** 2
    size = 2 * max_order + 1
    width = g / n_cells
    sub, sub_w = _GL[2]
    q_y, w_y = _panels(_geometric_edges(0.05, _Q_MAX_INV_ANG), 8)
    bins = _transfer_bins(n_cells, max_order).reshape(size, n_cells)
    p = bins[..., None] * width + 0.5 * width * sub
    amplitude = contrast(np.hypot(p[..., None], q_y))  # (order, cell, sub, q_y)
    weights = 2.0 * np.multiply.outer(0.5 * width * sub_w, w_y)
    kernel = np.einsum("irsy,sy,jrsy->rij", amplitude, weights, amplitude, optimize=True)

    radius, w_r = _panels(_geometric_edges(0.05, _Q_MAX_INV_ANG), 16)
    angle, w_a = _GL[24]
    angle, w_a = 0.5 * np.pi * (angle + 1.0), 0.5 * np.pi * w_a
    diagonal = np.empty(profile.potential_eV.size)
    for m in range(diagonal.size):
        half = 0.5 * m * g
        cross = 2.0 * radius[:, None] * half * np.cos(angle)
        base = radius[:, None] ** 2 + half**2
        product = contrast(np.sqrt(np.maximum(base + cross, 0.0))) * contrast(
            np.sqrt(np.maximum(base - cross, 0.0))
        )
        diagonal[m] = 2.0 * (radius * w_r) @ product @ w_a
    return ScatteringKernel(
        label="alloy",
        period_ang=profile.period_ang,
        n_cells=n_cells,
        orders=np.arange(-max_order, max_order + 1),
        momentum_kernel=strength * kernel.astype(complex),
        diagonal_coefficients=strength * diagonal.astype(complex),
        hbar_v_eV_ang=hbar_v,
    )


def _oscillators(layer: SuperlatticeLayer) -> MaterialShellOscillators:
    """Bragg-additive shell oscillators of the layer (``ln I`` weighted by ``c Z``)."""
    from ...materials._transport_data import TRANSPORT_ELEMENTS
    from ..transport.shell_rates import _atomic_shell_inputs

    composition = {Z_TABLE[el]: float(c) for el, c in layer.composition.items()}
    z_mean = sum(z * c for z, c in composition.items())
    log_i = sum(
        c * Z_TABLE[el] * np.log(1e3 * TRANSPORT_ELEMENTS[el]["J_keV"])
        for el, c in layer.composition.items()
    )
    plasma = np.sqrt(4.0 * np.pi * layer.site_density * z_mean * E2_EV_ANG / M_E_EV) * HBARC_EV_ANG
    return build_shell_oscillators(
        composition, float(np.exp(log_i / z_mean)), float(plasma), _atomic_shell_inputs()
    )


def layer_kernel(
    layer: SuperlatticeLayer,
    profile: PlanarProfile,
    kinetic_energy_eV: float,
    *,
    n_cells: int,
    max_order: int,
    mechanisms: Sequence[str] = MECHANISMS,
) -> ScatteringKernel:
    """Sum of the selected scattering kernels; no mechanism gives a zero kernel.

    Validation: cr-planar-strained-superlattice
    """
    if unknown := set(mechanisms) - set(MECHANISMS):
        raise ValueError(f"unknown mechanisms {sorted(unknown)}")
    grid = {"n_cells": n_cells, "max_order": max_order}
    size = 2 * max_order + 1
    total = ScatteringKernel(
        label="none",
        period_ang=profile.period_ang,
        n_cells=n_cells,
        orders=np.arange(-max_order, max_order + 1),
        momentum_kernel=np.zeros((n_cells, size, size), dtype=complex),
        diagonal_coefficients=np.zeros(1, dtype=complex),
        hbar_v_eV_ang=_kinematics(kinetic_energy_eV),
    )
    if "tds" in mechanisms:
        sites = {el: c * layer.site_density for el, c in layer.composition.items()}
        total += tds_kernel(profile, kinetic_energy_eV, on_plane_density=sites, **grid)
    if "electronic" in mechanisms:
        total += electronic_kernel(
            profile,
            kinetic_energy_eV,
            n_cells=n_cells,
            max_order=max_order,
            oscillators=_oscillators(layer),
        )
    if "alloy" in mechanisms and len(layer.composition) > 1:
        total += alloy_disorder_kernel(layer, profile, kinetic_energy_eV, **grid)
    return total


# ---------------------------------------------------------------------------
# Coarse model: independent per-layer lines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerLines:
    """Adjacent bound-bound lines ``n -> n-1`` of one layer (``n = 1..N``).

    ``strength`` is ``Pi_n |<n-1|p|n>|^2`` [1/angstrom^2], shape
    ``incidence.shape + (N,)``: Ashrafi's line-strength factor with no depletion.
    """

    energy_eV: np.ndarray
    transition_eV: np.ndarray
    strength: np.ndarray


def layer_line_strengths(
    layer: SuperlatticeLayer, kinetic_energy_eV: float, incidence_rad, *, n_lines: int = 4
) -> LayerLines:
    """Ashrafi's per-layer lines at beam angle ``incidence_rad`` from the 45-degree direction.

    Entry populations use the local angle ``incidence - axis_rad``; forward
    line energies are ``dE_perp / (1 - beta)``. The layer sum of this model is
    incoherent and carries no natural width, which requires the layer path to
    exceed the beat length ``2 pi hbar v / dE_perp``.

    Validation: cr-planar-strained-superlattice
    """
    profile = virtual_crystal_profile(layer)
    gamma, beta = longitudinal_kinematics(kinetic_energy_eV)
    states = transverse_states(profile, gamma, 0.0)
    if states.n_bound <= n_lines:
        raise ValueError(f"the layer binds {states.n_bound} states, too few for {n_lines} lines")
    level = states.energies_eV[: n_lines + 1]
    momentum = states.k_inv_ang + states.orders * profile.g_inv_ang
    c = states.coefficients[:, : n_lines + 1]
    matrix = c.conj().T @ (momentum[:, None] * c)
    dipole = np.abs(np.diagonal(matrix, 1)) ** 2
    local = np.asarray(incidence_rad, dtype=float) - layer.axis_rad
    populations = entry_populations(profile, kinetic_energy_eV, local)[..., 1 : n_lines + 1]
    return LayerLines(np.diff(level) / (1.0 - beta), np.diff(level), populations * dipole)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


def _photon_wavenumber(photon_energy_eV, beta: float) -> np.ndarray:
    """Forward phase rate ``omega (1 - beta) / v`` [1/angstrom]."""
    energy = np.atleast_1d(np.asarray(photon_energy_eV, dtype=float))
    if energy.ndim != 1 or not np.all(np.isfinite(energy)) or np.any(energy <= 0.0):
        raise ValueError("photon energies must be finite and positive")
    return energy * (1.0 - beta) / (HBARC_EV_ANG * beta)


def _photon_factor(photon_energy_eV, gamma: float, beta: float) -> np.ndarray:
    """``d^2N/dE dOmega`` per ``|int F e^{iqz} dz|^2`` [1/(eV sr eV^2)], forward.

    Jackson (3rd ed.), radiation integral in acceleration form, with ``beta'`` normal to ``n = beta/|beta|``:
    ``alpha / (4 pi^2 E) |int beta' e^{i omega (1 - beta) t} dt|^2 / (1 - beta)^2``
    and ``beta' dt = F dz / (gamma m c^2 beta)``.
    """
    energy = np.atleast_1d(np.asarray(photon_energy_eV, dtype=float))
    return ALPHA_FS / (4.0 * np.pi**2 * energy * (gamma * M_E_EV * beta * (1.0 - beta)) ** 2)


def _force(profile: PlanarProfile, orders: np.ndarray) -> np.ndarray:
    """Plane-wave matrix of ``F = -dU/dx`` [eV/angstrom]; Hermitian, Bloch-independent."""
    lag = orders[:, None] - orders[None, :]
    count = profile.potential_eV.size
    inside = np.abs(lag) < count
    value = profile.potential_eV[np.where(inside, np.abs(lag), 0)]
    value = np.where(lag >= 0, value, value.conj())
    return np.where(inside, -1j * lag * profile.g_inv_ang * value, 0.0)


def _stack(layers: Sequence[SuperlatticeLayer], repeats: int) -> list[int]:
    if not layers or int(repeats) != repeats or repeats < 1:
        raise ValueError("the stack needs at least one layer and a positive repeat count")
    return list(range(len(layers))) * int(repeats)


def _check_window(edge: float, tolerance: float) -> None:
    if edge > tolerance:
        raise ValueError(f"order window lost weight {edge:.2e}; raise max_order")


@dataclass(frozen=True)
class StackSpectrum:
    """Forward spectrum of one stack [photons/eV/sr/electron] and its survival.

    ``layer_trace`` is the in-window population after each layer; its deficit
    from one left through the edges of the order window.
    """

    photon_energy_eV: np.ndarray
    spectrum: np.ndarray
    layer_trace: np.ndarray


def coherent_spectrum(
    layers: Sequence[SuperlatticeLayer],
    kinetic_energy_eV: float,
    incidence_rad: float,
    photon_energy_eV,
    *,
    repeats: int = 1,
    max_order: int = 28,
    window_tolerance: float = 1e-4,
) -> StackSpectrum:
    """Scattering-free forward spectrum of ``layers`` repeated ``repeats`` times.

    ``S = |chi|^2`` summed over every final transverse state, with
    ``chi(z) = int_0^z dz' U(z, z') F(z') psi(z') e^{iqz'}`` integrated exactly in
    each layer's eigenbasis of :func:`_hamiltonians`. Orders are common to the stack.

    Validation: cr-planar-strained-superlattice
    """
    gamma, beta = longitudinal_kinematics(kinetic_energy_eV)
    hbar_v = HBARC_EV_ANG * beta
    q = _photon_wavenumber(photon_energy_eV, beta)
    orders = np.arange(-max_order, max_order + 1)
    built = []
    for layer in layers:
        profile = virtual_crystal_profile(layer)
        path = layer.path_ang(incidence_rad)
        energy, vectors = np.linalg.eigh(
            _hamiltonians(layer, profile, gamma, incidence_rad, orders)[0]
        )
        rate = energy / hbar_v
        force = vectors.conj().T @ _force(profile, orders) @ vectors
        detuning = q[:, None, None] + rate[None, :, None] - rate[None, None, :]
        x = 0.5 * detuning * path
        window = path * np.exp(1j * x) * np.sinc(x / np.pi)
        built.append((vectors, np.exp(-1j * rate * path), window * force))
    psi = np.zeros(orders.size, dtype=complex)
    psi[max_order] = 1.0
    chi = np.zeros((q.size, orders.size), dtype=complex)
    depth, trace = 0.0, []
    for index in _stack(layers, repeats):
        vectors, phase, transfer = built[index]
        state = vectors.conj().T @ psi
        source = (transfer @ state) * np.exp(1j * q * depth)[:, None]
        chi = ((chi @ vectors.conj() + source) * phase) @ vectors.T
        psi = vectors @ (phase * state)
        depth += layers[index].path_ang(incidence_rad)
        trace.append(float(np.vdot(psi, psi).real))
        _check_window(float(np.sum(np.abs(psi[[0, 1, -2, -1]]) ** 2)), window_tolerance)
    factor = _photon_factor(photon_energy_eV, gamma, beta)
    energies = np.atleast_1d(np.asarray(photon_energy_eV, dtype=float))
    return StackSpectrum(energies, factor * np.sum(np.abs(chi) ** 2, axis=1), np.array(trace))


class _LayerMap:
    """GKSL depth step of one layer in the plane-wave basis, no dechanneling cut.

    Block ``r`` holds ``s = h + r / n_cells`` counted from the exact incident momentum,
    so the beam needs no snapping to the grid; ``hamiltonians`` has one matrix per
    block. The
    kernel depends only on transfers and is unchanged by that offset.
    """

    def __init__(self, path_ang: float, profile, kernel, hamiltonians, dz_ang: float) -> None:
        self.steps = max(1, int(np.ceil(path_ang / dz_ang)))
        self.dz = path_ang / self.steps
        self.force = _force(profile, kernel.orders)
        orders, n_cells = kernel.orders, kernel.n_cells
        self.slots = orders  # negative orders index the FFT grid from its end
        self.n_grid = sp_fft.next_fast_len(3 * kernel.max_order + 2)
        step = profile.g_inv_ang / n_cells
        x = np.arange(self.n_grid) * profile.period_ang / self.n_grid
        lag = x[:, None] - x[None, :]
        self.carrier = np.exp(1j * step * np.arange(n_cells)[:, None, None] * lag)
        self.cell_kernel = kernel.cell_kernel(self.n_grid)
        self.has_jumps = bool(np.any(kernel.momentum_kernel))
        loss = _toeplitz(kernel.diagonal_coefficients, orders)
        rate = -1j / kernel.hbar_v_eV_ang
        self.half = np.array([expm(0.5 * self.dz * (rate * h - 0.5 * loss)) for h in hamiltonians])
        self.half_dag = np.conj(np.swapaxes(self.half, -1, -2))

    def jump(self, rho: np.ndarray) -> np.ndarray:
        """``C(x, x') rho(x, x')`` on the kept orders; linear in ``rho``."""
        grid = np.zeros((*rho.shape[:-2], self.n_grid, self.n_grid), dtype=complex)
        rows, columns = self.slots[:, None], self.slots[None, :]
        grid[..., rows, columns] = rho
        grid = sp_fft.fft(sp_fft.ifft(grid, axis=-2, overwrite_x=True), axis=-1, overwrite_x=True)
        grid *= self.carrier
        grid = sp_fft.fft(grid, axis=-3, overwrite_x=True)
        grid *= self.cell_kernel
        grid = sp_fft.ifft(grid, axis=-3, overwrite_x=True)
        grid *= self.carrier.conj()
        grid = sp_fft.ifft(sp_fft.fft(grid, axis=-2, overwrite_x=True), axis=-1, overwrite_x=True)
        return grid[..., rows, columns]

    def advance(self, rho: np.ndarray) -> np.ndarray:
        """One Strang step of the GKSL map, valid for a non-Hermitian operator."""
        rho = self.half @ rho @ self.half_dag
        if self.has_jumps:
            first = self.jump(rho)
            rho = rho + self.dz * first + 0.5 * self.dz**2 * self.jump(first)
        return self.half @ rho @ self.half_dag


def _hamiltonians(
    layer: SuperlatticeLayer,
    profile: PlanarProfile,
    gamma: float,
    incidence_rad: float,
    orders: np.ndarray,
    n_cells: int = 1,
) -> np.ndarray:
    """``H_j`` [eV] per beam path at fixed growth depth, for ``s = h + r / n_cells``.

    With ``k_y + s G_y`` conserved along the interface and ``k_{n,s} = sqrt(k^2 -
    (k_y + s G_y)^2)``, the growth-depth phase rate of order ``s`` relative to the
    incident wave is ``[(kappa + s g)^2 - kappa^2] / (k_n + s G_n + k_{n,s})``.
    Times ``hbar v cos(eta)``, ``eta = pi/4 + incidence``, it tends to the paraxial
    ``hbar^2 [(kappa + s g)^2 - kappa^2] / (2 gamma m)`` as ``s g / k -> 0``.

    Validation: cr-planar-strained-superlattice
    """
    beta = float(np.sqrt(1.0 - 1.0 / gamma**2))
    k = gamma * beta * M_E_EV / HBARC_EV_ANG
    eta = np.pi / 4.0 + float(incidence_rad)
    g = profile.g_inv_ang
    kappa = k * np.sin(float(incidence_rad) - layer.axis_rad)
    s = orders + np.arange(n_cells)[:, None] / n_cells
    k_n, k_y = k * np.cos(eta), k * np.sin(eta)
    along = k_y + 4.0 * np.pi * s / layer.a_parallel_ang
    normal = k_n - 4.0 * np.pi * s / layer.a_normal_ang + np.sqrt(k**2 - along**2)
    kinetic = HBARC_EV_ANG * beta * np.cos(eta) * s * g * (2.0 * kappa + s * g) / normal
    return _toeplitz(profile.potential_eV, orders) + kinetic[:, :, None] * np.eye(orders.size)


def _toeplitz(coefficients: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """``<h|f|h'> = f_{h-h'}`` of a real periodic ``f`` from its ``m >= 0`` coefficients."""
    lag = orders[:, None] - orders[None, :]
    padded = np.zeros(2 * orders.size, dtype=complex)
    count = min(coefficients.size, padded.size)
    padded[:count] = coefficients[:count]
    return np.where(lag >= 0, padded[np.abs(lag)], np.conj(padded[np.abs(lag)]))


class SuperlatticeSolver:
    """Density matrix and force correlation through a kinked stack.

    ``d rho / dz = -(i / hbar v)[H_j, rho] + C_j rho - {C_j(x, x), rho} / 2`` in layer
    ``j``. There is *no* dechanneling cut: a kink moves channeled electrons far
    above the next barrier and the following kink brings them back, so an
    absorbing cut would end channeling at the first interface. In the basis of
    plane-wave orders counted from the incident wave the interface map is the
    identity (module docstring). ``max_order`` covers the channeling and
    scattering spread; flux past the edge shows up as lost trace.

    Validation: cr-planar-strained-superlattice
    """

    def __init__(
        self,
        layers: Sequence[SuperlatticeLayer],
        kinetic_energy_eV: float,
        *,
        n_cells: int = 8,
        max_order: int = 32,
        mechanisms: Sequence[str] = MECHANISMS,
    ) -> None:
        _stack(layers, 1)
        self.layers = tuple(layers)
        self.gamma, self.beta = longitudinal_kinematics(kinetic_energy_eV)
        self.profiles = tuple(virtual_crystal_profile(layer) for layer in self.layers)
        self.kernels = tuple(
            layer_kernel(
                layer,
                profile,
                kinetic_energy_eV,
                n_cells=n_cells,
                max_order=max_order,
                mechanisms=mechanisms,
            )
            for layer, profile in zip(self.layers, self.profiles, strict=True)
        )

    def spectrum(
        self,
        incidence_rad: float,
        photon_energy_eV,
        *,
        repeats: int = 1,
        dz_ang: float = 15.0,
    ) -> StackSpectrum:
        """Forward spectrum from ``int int e^{iq(z-z')} <F(z') F(z)> dz dz'``.

        Quantum regression, integrated on the fly: ``sigma(z) = int_0^z dz'
        e^{iq(z-z')} Lambda(z, z')[rho(z') F(z')]`` obeys the same linear map as ``rho``,
        across interfaces too, and ``S = 2 Re int tr(F sigma) dz``. The
        trapezoid rule keeps ``S`` a non-negative quadratic form; each layer
        closes with its own force, so an interface depth is two nodes.

        Validation: cr-planar-strained-superlattice
        """
        if not np.isfinite(dz_ang) or dz_ang <= 0.0:
            raise ValueError("dz_ang must be positive")
        energies = np.atleast_1d(np.asarray(photon_energy_eV, dtype=float))
        q = _photon_wavenumber(energies, self.beta)
        sequence = _stack(self.layers, repeats)
        maps = [
            _LayerMap(
                layer.path_ang(incidence_rad),
                profile,
                kernel,
                _hamiltonians(
                    layer, profile, self.gamma, incidence_rad, kernel.orders, kernel.n_cells
                ),
                dz_ang,
            )
            for layer, profile, kernel in zip(self.layers, self.profiles, self.kernels, strict=True)
        ]
        kernel = self.kernels[0]
        size, centre = kernel.orders.size, kernel.max_order
        rho = np.zeros((kernel.n_cells, size, size), dtype=complex)
        rho[0, centre, centre] = 1.0
        sigma = np.zeros((q.size, *rho.shape), dtype=complex)
        total, trace = np.zeros(q.size), []
        for index in sequence:
            layer_map = maps[index]
            force, dz = layer_map.force, layer_map.dz
            turn = np.exp(1j * q * dz)[:, None, None, None]
            for node in range(layer_map.steps + 1):
                weight = dz if 0 < node < layer_map.steps else 0.5 * dz
                if node:
                    rho = layer_map.advance(rho)
                    sigma = turn * layer_map.advance(sigma)
                source = rho @ force
                total += weight**2 * np.einsum("ij,rji->", force, source).real
                total += 2.0 * weight * np.einsum("ij,erji->e", force, sigma).real
                sigma += weight * source
            trace.append(float(np.einsum("rnn->", rho).real))
        factor = _photon_factor(energies, self.gamma, self.beta)
        return StackSpectrum(energies, factor * total, np.array(trace))
