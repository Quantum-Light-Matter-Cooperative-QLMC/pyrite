"""Bounded parity and dispatch for the native line-group mode pack."""

from dataclasses import replace
from unittest.mock import Mock

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite._util import kernel_backend
from pyrite.montecarlo.channeling import emission_lines
from pyrite.montecarlo.channeling.dipole import _denominator
from pyrite.montecarlo.channeling.emission import LineGroup
from pyrite.montecarlo.channeling.handoff import zone_solver
from pyrite.quantum._planar_envelope import ADMITTED_PLANAR_CASES
from tests.helpers.native_parity import assert_same_bits

# Infinity norm of the difference divided by the reference's infinity norm.
# Scaling by the peak accommodates cancellation at individual modes/energies.
# The geometry columns use only a few scalar operations. The weights also
# include complex dot products, and spectra add profile evaluation and sums.
# Worst modes on arm64 macOS (centre, hwhm, sigma, weights): 0, 0, 0, 1.189e-14.
# Worst spectra (line, capture, free-free): 5.936e-16, 8.116e-15, 5.510e-16.
MODE_BOUNDS = {"centre": 2e-15, "hwhm": 2e-15, "sigma": 2e-15, "weights": 1e-13}
SPECTRUM_BOUNDS = {"line": 1e-12, "capture": 1e-12, "free-free": 1e-12}


@pytest.fixture(scope="module")
def demo_catalog():
    case = ADMITTED_PLANAR_CASES["si110-17MeV-2um"]
    # Build one common catalog quickly. The comparison starts at its group modes.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PYRITE_KERNEL_BACKEND", "rust")
        _, solver = zone_solver(
            case.crystal,
            case.plane_hkl,
            case.temperature_K,
            case.kinetic_energy_eV,
            case.numerics.basis_size,
            case.numerics.bloch_cells,
            case.margin_eV,
        )
        return emission_lines(solver, final_states="tracked")


@pytest.fixture(scope="module")
def mixed_catalog():
    # At 12.5 MeV a bound band crosses the barrier across the Bloch blocks.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PYRITE_KERNEL_BACKEND", "numba")
        _, solver = zone_solver("silicon", (1, 1, 0), 293.15, 12.5e6, 8, 4, 300.0)
        catalog = emission_lines(solver, final_states="tracked")
    assert set(catalog.kind) == {0, 1, 2}
    assert any(np.unique(catalog.kind[group.lines]).size > 1 for group in catalog.groups)
    return catalog


@pytest.fixture(params=["demo_catalog", "mixed_catalog"])
def catalog(request):
    return request.getfixturevalue(request.param)


def _yields(catalog):
    # Fixed, nonuniform yields exercise every line independently of the rate path.
    return np.random.default_rng(482).uniform(0.0, 1e-4, size=2 * catalog.size)[::2]


def _kinematics(catalog, theta):
    denom = float(_denominator(catalog.gamma, theta))
    return denom, float(np.cos(theta) / (catalog.gamma**2 * catalog.beta * denom))


def _spectrum_modes(catalog, yields, denom, kinematic, sigma_gamma_rel):
    """NumPy reference of ``quantum_emission_modes``: the lab-frame group modes
    and the weights of the emitting kinds."""
    offsets = np.empty(len(catalog.groups) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum([group.lines.size for group in catalog.groups], out=offsets[1:])
    masks = np.empty(len(catalog.groups), dtype=np.int64)
    centre = np.empty(offsets[-1])
    hwhm = np.empty_like(centre)
    sigma = np.empty_like(centre)
    weights = np.zeros((centre.size, 3), dtype=np.complex128)
    yields = np.asarray(yields)
    for i, group in enumerate(catalog.groups):
        sl = slice(offsets[i], offsets[i + 1])
        members = group.lines
        kinds = catalog.kind[members]
        group_yields = yields[members]
        mode_centre, mode_hwhm, weight = group.modes(group_yields)
        centre[sl] = mode_centre / denom
        hwhm[sl] = mode_hwhm / denom
        strength = catalog.strength_per_ang[members]
        exponent = float(np.dot(strength, catalog.gamma_exponent[members]) / strength.sum())
        sigma[sl] = np.abs(centre[sl] * (kinematic + exponent)) * float(sigma_gamma_rel)
        if np.all(kinds == kinds[0]):
            kind = int(kinds[0])
            masks[i] = 1 << kind
            weights[sl, kind] = weight
        else:
            masks[i] = 0
            for kind in np.unique(kinds):
                masks[i] |= 1 << int(kind)
                weights[sl, kind] = group.modes(group_yields, emitting=kinds == kind)[2]
    return offsets, masks, centre, hwhm, sigma, weights.ravel()


def _errors(actual, expected, bounds):
    for name, got, want in zip(bounds, actual, expected, strict=True):
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        peak = np.max(np.abs(want))
        delta = np.max(np.abs(got - want))
        error = delta / peak if peak else delta
        print(f"{name}: {error:.3e}")
        assert error <= (bounds[name] if peak else 0.0), name


@pytest.mark.parametrize(("theta", "spread"), [(0.0, 0.0), (1e-3, 2e-3)])
def test_modes_bounded_parity(catalog, theta, spread):
    yields = _yields(catalog)
    params = (*_kinematics(catalog, theta), spread)
    expected = _spectrum_modes(catalog, yields, *params)
    args = (*catalog._native_pack[1], np.ascontiguousarray(yields), *params)
    actual = _native.quantum_emission_modes(*args, threads=1)
    four = _native.quantum_emission_modes(*args, threads=4)
    for one_array, four_array in zip(actual, four, strict=True):
        assert one_array.dtype == four_array.dtype
        assert one_array.shape == four_array.shape
        assert one_array.tobytes() == four_array.tobytes()
    for got, want in zip(actual[:2], expected[:2], strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
    _errors(actual[2:], expected[2:], MODE_BOUNDS)


@pytest.mark.parametrize("spread", [0.0, 2e-3])
def test_spectra_bounded_parity(monkeypatch, catalog, spread):
    theta = 1e-3
    denom, _ = _kinematics(catalog, theta)
    centres = np.concatenate(
        [group.hbar_v_eV_ang * group.eigenvalues.imag / denom for group in catalog.groups]
    )
    indices = np.linspace(0, centres.size - 1, 48, dtype=int)
    energies = np.concatenate((centres[indices], [1e6, 1e10]))
    energies = energies.reshape(5, 10).T
    yields = _yields(catalog)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = catalog.kind_spectra(energies, yields, theta, spread)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    if not kernel_backend.native_rounding_verified("scipy"):
        pytest.skip("native SciPy rounding is unavailable on this build")
    actual = catalog.kind_spectra(energies, yields, theta, spread)
    _errors(actual, expected, SPECTRUM_BOUNDS)


def test_selector_cache_and_threads(monkeypatch, mixed_catalog):
    catalog = mixed_catalog
    energies = np.linspace(1e3, 40e3, 12).reshape(3, 4).T
    yields = _yields(catalog)
    pack_modes = Mock(wraps=_native.quantum_emission_modes)
    monkeypatch.setattr(_native, "quantum_emission_modes", pack_modes)
    gate = Mock(return_value=False)
    monkeypatch.setattr(kernel_backend, "native_rounding_verified", gate)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = catalog.kind_spectra(energies, yields, 1e-3, 2e-3)
    pack_modes.assert_not_called()
    gate.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert_same_bits(catalog.kind_spectra(energies, yields, 1e-3, 2e-3), expected)
    pack_modes.assert_not_called()
    gate.assert_called_with("scipy")

    gate.return_value = True
    python_modes = Mock(side_effect=AssertionError("Python LineGroup.modes called under Rust"))
    monkeypatch.setattr(LineGroup, "modes", python_modes)
    threads = Mock(side_effect=[1, 4])
    monkeypatch.setattr(numba, "get_num_threads", threads)
    one, four = (catalog.kind_spectra(energies, yields, 1e-3, 2e-3) for _ in range(2))
    assert_same_bits(one, four)
    first, second = pack_modes.call_args_list
    assert first.kwargs == {"threads": 1}
    assert second.kwargs == {"threads": 4}
    assert all(a is b for a, b in zip(first.args[:10], second.args[:10], strict=True))


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_zero_width_and_empty(monkeypatch, mixed_catalog, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(kernel_backend, "native_rounding_verified", lambda _: True)
    first = mixed_catalog.groups[0]
    group = replace(first, eigenvalues=1j * first.eigenvalues.imag)
    catalog = replace(mixed_catalog, groups=(group,))
    yields = _yields(catalog)
    message = "^line has zero width: supply a scattering kernel or a beam energy spread$"
    with pytest.raises(ValueError, match=message):
        catalog.kind_spectra([], yields, 0.0)
    assert all(part.shape == () for part in catalog.kind_spectra(1e4, yields, 0.0, 2e-3))

    empty = replace(catalog, block=catalog.block[:0], members=(), groups=())
    spectra = empty.kind_spectra(np.empty((2, 0)), np.empty(0), 0.0)
    assert_same_bits(spectra, tuple(np.zeros((2, 0)) for _ in range(3)))


@pytest.mark.parametrize(
    ("index", "change", "argument"),
    [
        (0, lambda a: a + 1, "group_offsets"),
        (1, lambda a: a + 1, "matrix_offsets"),
        (2, lambda a: a + 100_000, "members"),
        (3, lambda a: a + 3, "kinds"),
        (4, lambda a: a[:-1], "amplitude"),
        (5, lambda a: a.real.copy(), "eigenvalues"),
        (6, lambda a: a[::-1], "right"),
        (7, lambda a: a[:-1], "left"),
        (8, lambda a: a[:-1], "hbar_v"),
        (9, lambda a: a[:-1], "exponents"),
        (10, lambda a: a[:, None], "yields"),
        (11, lambda _: "invalid", "denom"),
        (12, lambda _: "invalid", "kinematic"),
        (13, lambda _: "invalid", "sigma_gamma_rel"),
    ],
)
def test_modes_reject_invalid_arguments(mixed_catalog, index, change, argument):
    yields = np.ascontiguousarray(_yields(mixed_catalog))
    args = [*mixed_catalog._native_pack[1], yields, 1.0, 1.0, 0.0]
    args[index] = change(args[index])
    with pytest.raises(ValueError, match=argument):
        _native.quantum_emission_modes(*args)
