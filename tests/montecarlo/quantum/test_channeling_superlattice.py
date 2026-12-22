"""Kinked strained-superlattice planar channeling (#1342).

Validation: cr-planar-strained-superlattice
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling.bloch import (
    _hamiltonian,
    entry_populations,
    longitudinal_kinematics,
    transverse_states,
)
from pyrite.montecarlo.channeling.density import DensityMatrixSolver
from pyrite.montecarlo.channeling.dipole import boosted_dipole_pattern
from pyrite.montecarlo.channeling.emission import channeling_spectrum
from pyrite.montecarlo.channeling.superlattice import (
    SuperlatticeLayer,
    SuperlatticeSolver,
    alloy_disorder_kernel,
    coherent_spectrum,
    layer_kernel,
    layer_line_strengths,
    virtual_crystal_profile,
)

E_KIN = 56e6
U_RMS = {"Si": 0.076, "Ge": 0.0784}
PHOTONS = np.array([30e3, 140e3, 430e3, 870e3])
needs_xraydb = pytest.mark.skipif(
    importlib.util.find_spec("xraydb") is None, reason="material scattering stack needs xraydb"
)
pytestmark = needs_xraydb


def _si(thickness=500.0, normal=5.418, parallel=5.448):
    return SuperlatticeLayer({"Si": 1.0}, normal, parallel, thickness, U_RMS)


def _sige(thickness=500.0, x=0.15, normal=5.478, parallel=5.448):
    return SuperlatticeLayer({"Si": 1.0 - x, "Ge": x}, normal, parallel, thickness, U_RMS)


def test_channel_directions_and_levels_match_ashrafi():
    si, sige = _si(normal=5.390, parallel=5.484), _sige(x=0.5, normal=5.590, parallel=5.484)
    assert 1e3 * si.axis_rad == pytest.approx(8.644, abs=2e-3)
    assert 1e3 * sige.axis_rad == pytest.approx(-9.571, abs=2e-3)
    gamma, _ = longitudinal_kinematics(E_KIN)
    # Tight-binding spacings of Sec. 2, computed there with the relaxed constants.
    cases = (
        (_si(normal=5.4307, parallel=5.4307), (5.62, 3.84, 2.77, 2.12)),
        (_sige(x=0.5, normal=5.5441, parallel=5.5441), (7.01, 5.04, 3.61, 2.77)),
    )
    for layer, paper in cases:
        states = transverse_states(virtual_crystal_profile(layer), gamma, 0.0)
        np.testing.assert_allclose(np.diff(states.energies_eV[:5]), paper, rtol=0.045)


def test_entry_populations_match_ashrafi_figure_5():
    profile = virtual_crystal_profile(_si(normal=5.4307, parallel=5.4307))
    population = entry_populations(profile, E_KIN, np.array([0.0, 0.19e-3, 0.265e-3, 0.39e-3]))
    # (a) n=0 and (c) n=2 at zero; (c) node near 0.19; (b) n=1 and (c) n=2 maxima.
    assert population[0, 0] == pytest.approx(0.212, abs=0.01)
    assert population[0, 2] == pytest.approx(0.21, abs=0.01)
    assert population[0, 1] == pytest.approx(0.0, abs=1e-10)
    assert population[1, 2] < 0.01
    assert population[2, 1] == pytest.approx(0.168, abs=0.01)
    assert population[3, 2] == pytest.approx(0.132, abs=0.01)


def test_coarse_rocking_curve_has_two_families_at_the_channel_directions():
    theta = np.linspace(-4e-3, 4e-3, 161)
    layers = (_si(), _sige())
    total = sum(layer_line_strengths(la, E_KIN, theta).strength.sum(axis=1) for la in layers)
    for layer, side in zip(layers, (theta > 0, theta < 0), strict=True):
        centroid = np.sum(theta[side] * total[side]) / total[side].sum()
        assert centroid == pytest.approx(layer.axis_rad, abs=2e-5)
    # Fig. 6: -2.8 and +2.6 mrad, the latter from a kink rounded to 0.15 degrees.
    assert 1e3 * layers[1].axis_rad == pytest.approx(-2.8, abs=0.1)
    assert 1e3 * layers[0].axis_rad == pytest.approx(2.6, abs=0.2)
    assert total[80] < 1e-6 * total.max()


@pytest.mark.parametrize("incidence", [0.4e-3, 2.76e-3])
def test_density_matrix_reduces_to_the_coherent_amplitude(incidence):
    layers = (_si(), _sige())
    solver = SuperlatticeSolver(layers, E_KIN, n_cells=1, mechanisms=())
    exact = coherent_spectrum(layers, E_KIN, incidence, PHOTONS, repeats=2)
    error = []
    for dz in (15.0, 7.5):
        result = solver.spectrum(incidence, PHOTONS, repeats=2, dz_ang=dz)
        np.testing.assert_allclose(result.layer_trace, 1.0, atol=1e-10)
        error.append(np.abs(result.spectrum / exact.spectrum - 1.0).max())
    assert error[1] < 5e-3
    assert error[0] / error[1] == pytest.approx(4.0, rel=0.1)


def _tilted_interface_spectrum(layers, incidence, photons, repeats, dn=2.0, orders=20):
    """Split-step in growth depth ``n`` through real 45-degree interfaces.

    Lab-frame potential ``sum_m U_m exp(i m (Phi(n) + G_y y))`` with ``Phi' = G_n`` of
    the local layer, and the exact free phase ``k_{n,s}`` of each ``k_y + s G_y``.
    """
    gamma, beta = longitudinal_kinematics(E_KIN)
    k = gamma * beta * M_E_EV / HBARC_EV_ANG
    hbar_v, eta = HBARC_EV_ANG * beta, np.pi / 4 + incidence
    s = np.arange(-orders, orders + 1)
    lag = s[:, None] - s[None, :]
    k_n = np.sqrt(k**2 - (k * np.sin(eta) + 4 * np.pi * s / layers[0].a_parallel_ang) ** 2)
    q = photons * (1.0 - beta) / hbar_v
    psi, phi, depth = (s == 0).astype(complex), 0.0, 0.0
    chi = np.zeros((photons.size, s.size), dtype=complex)
    for layer in layers * repeats:
        profile = virtual_crystal_profile(layer)
        u = np.zeros(lag.shape, dtype=complex)
        inside = (np.abs(lag) < profile.potential_eV.size) & (lag != 0)
        u[inside] = profile.potential_eV.real[np.abs(lag[inside])]
        force = -1j * lag * profile.g_inv_ang * u
        steps = round(layer.thickness_ang / dn)
        step = layer.thickness_ang / steps
        ds = step / np.cos(eta)
        energy, vectors = np.linalg.eigh(u)
        kick = (vectors * np.exp(-1j * energy * ds / hbar_v)) @ vectors.conj().T
        free = np.exp(0.5j * step * (k_n - k_n[orders]))
        for _ in range(steps):
            phi -= 0.5 * step * 4 * np.pi / layer.a_normal_ang
            turn = np.exp(1j * s * phi)
            psi, chi = turn.conj() * free * psi, turn.conj() * free * chi
            source = np.exp(1j * q * (depth + 0.5 * ds))[:, None] * ds
            chi = chi + 0.5 * source * (force @ psi)
            psi, chi = kick @ psi, chi @ kick.T
            chi = chi + 0.5 * source * (force @ psi)
            psi, chi = free * turn * psi, free * turn * chi
            phi -= 0.5 * step * 4 * np.pi / layer.a_normal_ang
            depth += ds
    scale = (gamma * M_E_EV * beta * (1.0 - beta)) ** 2
    return np.sum(np.abs(chi) ** 2, axis=1) / (4 * np.pi**2 * 137.035999 * photons * scale)


@pytest.mark.parametrize("x", [0.15, 0.5])
@pytest.mark.parametrize("side", ["Si", "SiGe", "midway"])
def test_coherent_amplitude_matches_propagation_through_tilted_interfaces(x, side):
    if x == 0.15:
        layers, repeats = (_si(), _sige()), 3
    else:
        layers = (_si(200.0, 5.390, 5.484), _sige(200.0, 0.5, 5.590, 5.484))
        repeats = 3
    incidence = {"Si": layers[0].axis_rad, "SiGe": layers[1].axis_rad, "midway": 0.0}[side]
    photons = np.linspace(20e3, 1.2e6, 40)
    exact = _tilted_interface_spectrum(layers, incidence, photons, repeats)
    ours = coherent_spectrum(layers, E_KIN, incidence, photons, repeats=repeats).spectrum
    # A channel-path or paraxial-depth error of O(kink) fails this by an order of magnitude.
    np.testing.assert_allclose(ours, exact, atol=1e-3 * exact.max(), rtol=0)


def test_equal_layers_without_kink_recover_bulk():
    halves, whole = (_si(400.0), _si(600.0)), (_si(1000.0),)
    for incidence in (2.76e-3, 2.5e-3):
        split = coherent_spectrum(halves, E_KIN, incidence, PHOTONS).spectrum
        bulk = coherent_spectrum(whole, E_KIN, incidence, PHOTONS).spectrum
        np.testing.assert_allclose(split, bulk, rtol=1e-9)
    split = SuperlatticeSolver(halves, E_KIN, n_cells=2, max_order=16)
    bulk = SuperlatticeSolver(whole, E_KIN, n_cells=2, max_order=16)
    a = split.spectrum(2.76e-3, PHOTONS[:2], dz_ang=10.0)
    b = bulk.spectrum(2.76e-3, PHOTONS[:2], dz_ang=10.0)
    np.testing.assert_allclose(a.spectrum, b.spectrum, rtol=2e-3)
    assert a.layer_trace[-1] == pytest.approx(b.layer_trace[-1], abs=1e-6)


def test_depth_step_matches_the_density_matrix_solver():
    from pyrite.montecarlo.channeling.superlattice import _LayerMap

    layer = _si(600.0 / np.sqrt(2.0), 5.43, 5.43)
    solver = SuperlatticeSolver((layer,), E_KIN, n_cells=4, max_order=12)
    reference = DensityMatrixSolver(solver.profiles[0], E_KIN, solver.kernels[0], margin_eV=1e12)
    expected = reference.propagate(600.0, 15.0).band_populations[-1]
    # The reference engine's own paraxial Hamiltonian, so only the depth step is compared.
    profile, kernel = solver.profiles[0], solver.kernels[0]
    paraxial = [
        _hamiltonian(profile, solver.gamma, r * profile.g_inv_ang / 4, kernel.orders)
        for r in range(4)
    ]
    layer_map = _LayerMap(600.0, profile, kernel, paraxial, 15.0)
    rho = np.zeros((4, 25, 25), dtype=complex)
    rho[0, 12, 12] = 1.0
    for _ in range(layer_map.steps):
        rho = layer_map.advance(rho)
    v = reference.basis.vectors
    bands = np.einsum("rin,rij,rjn->n", v.conj(), rho, v).real
    np.testing.assert_allclose(bands[: expected.size], expected, atol=1e-12)


def test_thick_layer_line_yield_matches_the_golden_rule_engine():
    path = 1.6e5
    layer = _si(path / np.sqrt(2.0), 5.43, 5.43)
    profile = virtual_crystal_profile(layer)
    kernel = layer_kernel(layer, profile, E_KIN, n_cells=8, max_order=16, mechanisms=())
    solver = DensityMatrixSolver(profile, E_KIN, kernel, margin_eV=20.0)
    p = solver.gamma0 * solver.beta0 * M_E_EV / HBARC_EV_ANG
    incidence = 24 * profile.g_inv_ang / 8 / p  # on the solver's Bloch grid
    lines = channeling_spectrum(
        solver,
        path,
        np.array([1e5]),
        0.0,
        incidence_rad=incidence,
        absorption=False,
        include_capture=False,
        energy_spread_eV=1e4,
    )
    centre = lines.lines.forward_energy_eV()
    window = (centre > 128e3) & (centre < 141e3)
    expected = lines.line_yield[window].sum() * float(boosted_dipole_pattern(0, 0, solver.gamma0))
    energy = np.arange(128e3, 141e3, 10.0)
    spectrum = coherent_spectrum((layer,), E_KIN, incidence, energy).spectrum
    assert np.trapezoid(spectrum, energy) == pytest.approx(expected, rel=0.03)


def test_alloy_kernel_is_positive_and_vanishes_for_identical_species():
    layer = _sige()
    profile = virtual_crystal_profile(layer)
    grid = {"n_cells": 2, "max_order": 24}
    kernel = alloy_disorder_kernel(layer, profile, E_KIN, **grid)
    eigenvalues = np.linalg.eigvalsh(kernel.momentum_kernel)
    assert eigenvalues.min() > -1e-12 * eigenvalues.max()
    x = np.array([0.0, 0.1, 0.3])
    np.testing.assert_allclose(kernel.kept_diagonal(x), kernel.diagonal(x), rtol=1e-3)
    # Nordheim factor x(1 - x) at fixed lattice.
    other = _sige(x=0.5)
    half = alloy_disorder_kernel(other, virtual_crystal_profile(other), E_KIN, **grid)
    np.testing.assert_allclose(
        half.momentum_kernel * 0.15 * 0.85 / 0.25, kernel.momentum_kernel, rtol=1e-12
    )
    with pytest.raises(ValueError, match="binary"):
        alloy_disorder_kernel(_si(), virtual_crystal_profile(_si()), E_KIN, **grid)


def test_virtual_crystal_of_silicon_matches_the_catalog_profile():
    from pyrite.materials.channeling import planar_profile

    catalog = planar_profile("silicon", (1, 1, 0), bonding_charge=False)
    u_rms = np.sqrt(catalog.b_factors_ang2["Si"] / (8.0 * np.pi**2))
    layer = SuperlatticeLayer({"Si": 1.0}, 5.4309, 5.4309, 100.0, {"Si": float(u_rms)})
    ours = virtual_crystal_profile(layer)
    assert ours.period_ang == pytest.approx(catalog.period_ang, rel=1e-12)
    count = min(ours.potential_eV.size, catalog.potential_eV.size)
    for name in ("potential_eV", "nuclear_density", "electron_density"):
        np.testing.assert_allclose(
            getattr(ours, name)[:count], getattr(catalog, name)[:count], atol=1e-9, rtol=1e-9
        )


def test_layer_input_is_validated():
    with pytest.raises(ValueError, match="sum to one"):
        SuperlatticeLayer({"Si": 0.5}, 5.4, 5.4, 100.0, U_RMS)
    with pytest.raises(ValueError, match="missing"):
        SuperlatticeLayer({"C": 1.0}, 5.4, 5.4, 100.0, U_RMS)
    with pytest.raises(ValueError, match="unknown mechanisms"):
        SuperlatticeSolver((_si(),), E_KIN, mechanisms=("plasmon",))
    with pytest.raises(ValueError, match="max_order"):
        coherent_spectrum((_si(5000.0),), E_KIN, 2.76e-3, PHOTONS, max_order=4)
