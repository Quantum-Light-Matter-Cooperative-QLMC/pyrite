"""Bounded parity for the native channeling-radiation assembly."""

from dataclasses import replace
from unittest.mock import Mock

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite._util import kernel_backend
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission_lines,
    tds_kernel,
)
from pyrite.montecarlo.channeling.dipole import _denominator
from tests.helpers.native_parity import assert_same_bits

# Normalize each error by the peak magnitude of the corresponding reference
# array. Interference may cancel at individual lines/energies; the bounds
# cover differences in summation order and the complex profile arithmetic.
# Worst observed on arm64 macOS, in the order below: 6.655e-18, 7.202e-15,
# 2.747e-14 and 1.233e-14. The spectra include separately scaled far tails.
RTOLS = {"rates": 1e-13, "line": 1e-12, "capture": 1e-12, "free-free": 1e-12}


@pytest.fixture(scope="module", autouse=True)
def _reference_backend():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
        yield


@pytest.fixture(scope="module")
def solver():
    # At this energy a bound band crosses the barrier across the Bloch grid.
    energy = 12.5e6
    si110 = planar_profile("silicon", (1, 1, 0), 293.15)
    grid = {"n_cells": 4, "max_order": 8}
    kernel = tds_kernel(si110, energy, **grid) + electronic_kernel(si110, energy, **grid)
    return DensityMatrixSolver(si110, energy, kernel, margin_eV=300.0)


@pytest.fixture(scope="module")
def catalog(solver):
    lines = emission_lines(solver, final_states="tracked")
    assert set(lines.kind) == {0, 1, 2}
    assert any(np.unique(lines.kind[group.lines]).size > 1 for group in lines.groups)
    assert any(len(upper) > 1 for _, upper, _ in lines.members)
    return lines


@pytest.fixture(scope="module")
def densities(solver):
    keep = solver.basis.subspace
    rng = np.random.default_rng(482)
    state = (rng.normal(size=keep.shape) + 1j * rng.normal(size=keep.shape)) * keep
    state /= np.linalg.norm(state)
    diagonal = np.abs(state[:, :, None]) ** 2 * np.eye(keep.shape[1])
    coherent = state[:, :, None] * state[:, None, :].conj()
    entry, _, _ = solver.entry_state(incidence_rad=1e-3)
    return entry, diagonal, np.asfortranarray(coherent)


def _worst_relative_error(actual, reference):
    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype == np.float64
    delta = np.max(np.abs(actual - reference))
    scale = np.max(np.abs(reference))
    if scale == 0:
        assert delta == 0
        return 0.0
    return float(delta / scale)


def test_rates_bounded_parity(monkeypatch, catalog, densities):
    expected = [catalog.rates(rho) for rho in densities]
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    worst = max(
        _worst_relative_error(catalog.rates(rho), reference)
        for rho, reference in zip(densities, expected, strict=True)
    )
    print(f"rates worst relative error: {worst:.3e}")
    assert worst <= RTOLS["rates"]


def _energy_grids(catalog, theta):
    denom = _denominator(catalog.gamma, theta)
    centres = np.concatenate(
        [group.hbar_v_eV_ang * group.eigenvalues.imag / denom for group in catalog.groups]
    )
    yield np.concatenate([centres, np.linspace(3e3, 60e3, 96)])
    yield np.geomspace(1e6, 1e10, 12).reshape(3, 4).T


def test_kind_spectra_bounded_parity(monkeypatch, catalog, densities):
    names = ("line", "capture", "free-free")
    worst = dict.fromkeys(names, 0.0)
    for rho in densities:
        yields = catalog.rates(rho)
        for theta, spread in ((0.0, 0.0), (1e-3, 0.0), (1e-3, 2e-3)):
            for energies in _energy_grids(catalog, theta):
                expected = catalog.kind_spectra(energies, yields, theta, spread)
                with monkeypatch.context() as native:
                    native.setenv("PYRITE_KERNEL_BACKEND", "rust")
                    if not kernel_backend.native_rounding_verified("scipy"):
                        pytest.skip("native SciPy rounding is unavailable on this build")
                    actual = catalog.kind_spectra(energies, yields, theta, spread)
                for name, got, want in zip(names, actual, expected, strict=True):
                    worst[name] = max(worst[name], _worst_relative_error(got, want))
    for name, error in worst.items():
        print(f"{name} worst relative error: {error:.3e}")
        assert error <= RTOLS[name]


def test_selector_and_thread_invariance(monkeypatch, catalog, densities):
    rho = densities[-1]
    energies = np.linspace(1000.0, 40_000.0, 49).reshape(7, 7).T
    rates = Mock(wraps=_native.quantum_emission_rates)
    spectra = Mock(wraps=_native.quantum_emission_kind_spectra)
    monkeypatch.setattr(_native, "quantum_emission_rates", rates)
    monkeypatch.setattr(_native, "quantum_emission_kind_spectra", spectra)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    yields = catalog.rates(rho)
    expected = catalog.kind_spectra(energies, yields, 1e-3, 2e-3)
    rates.assert_not_called()
    spectra.assert_not_called()

    verified = True

    def rounding_verified(site):
        assert site == "scipy"
        return verified

    monkeypatch.setattr(kernel_backend, "native_rounding_verified", rounding_verified)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    thread_count = Mock()
    monkeypatch.setattr(numba, "get_num_threads", thread_count)
    native = []
    for threads in (1, 2, 7):
        thread_count.return_value = threads
        native.append((catalog.rates(rho), catalog.kind_spectra(energies, yields, 1e-3, 2e-3)))
        assert rates.call_args.kwargs["threads"] == spectra.call_args.kwargs["threads"] == threads
    assert rates.call_count == spectra.call_count == 3
    for call, (result, parts) in zip(rates.call_args_list[1:], native[1:], strict=True):
        assert all(
            col is cached
            for col, cached in zip(call.args[1:], rates.call_args_list[0].args[1:], strict=True)
        )
        assert_same_bits(result, native[0][0])
        assert_same_bits(parts, native[0][1])

    verified = False
    assert_same_bits(catalog.kind_spectra(energies, yields, 1e-3, 2e-3), expected)
    assert_same_bits(catalog.rates(rho), native[0][0])
    assert rates.call_count == 4
    assert spectra.call_count == 3


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_spectrum_shape_and_zero_width(monkeypatch, backend, catalog, densities):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    yields = catalog.rates(densities[-1])
    assert all(part.shape == () for part in catalog.kind_spectra(1e4, yields, 0.0))
    assert all(part.shape == (2, 0) for part in catalog.kind_spectra(np.empty((2, 0)), yields, 0.0))

    empty = replace(catalog, block=catalog.block[:0], members=(), groups=())
    assert empty.rates(densities[-1]).shape == (0,)
    assert_same_bits(empty.kind_spectra([1e4], np.empty(0), 0.0), np.zeros((3, 1)))

    first = catalog.groups[0]
    zero_width = replace(catalog, groups=(replace(first, eigenvalues=1j * first.eigenvalues.imag),))
    with pytest.raises(ValueError, match="line has zero width"):
        zero_width.kind_spectra([], yields, 0.0)


def test_native_rejects_invalid_inputs():
    index = np.array([0], dtype=np.int64)
    offsets = np.array([0, 1], dtype=np.int64)
    amplitudes = np.ones(1, dtype=np.complex128)
    rho = np.ones((1, 1, 1), dtype=np.complex128)
    rates = _native.quantum_emission_rates
    with pytest.raises(ValueError, match="square density"):
        rates(np.ones((1, 1, 2), dtype=np.complex128), index, offsets, index, index, amplitudes)
    with pytest.raises(ValueError, match="member_offsets"):
        rates(rho, index, offsets[::-1].copy(), index, index, amplitudes)
    with pytest.raises(ValueError, match="below n_cells"):
        rates(rho, index + 1, offsets, index, index, amplitudes)
    with pytest.raises(ValueError, match="below n"):
        rates(rho, index, offsets, index, index + 1, amplitudes)
    with pytest.raises(ValueError, match="threads"):
        rates(rho, index, offsets, index, index, amplitudes, threads=1 << 100)

    spectra = _native.quantum_emission_kind_spectra
    value = np.ones(1)
    weights = np.ones(3, dtype=np.complex128)
    with pytest.raises(ValueError, match="group_offsets"):
        spectra(value, offsets + 1, index + 1, value, value, value, weights)
    with pytest.raises(ValueError, match="kind_masks"):
        spectra(value, offsets, index + 8, value, value, value, weights)
    with pytest.raises(ValueError, match="three entries per mode"):
        spectra(value, offsets, index + 1, value, value, value, weights[:-1])
    with pytest.raises(ValueError, match="mode count"):
        spectra(value, offsets, index + 1, value, value, value[:0], weights)
    with pytest.raises(ValueError, match="line has zero width"):
        spectra(value, offsets, index + 1, value, value * 0, value * 0, weights)
