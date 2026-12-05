"""Bounded CPU parity of the planar Strang step and its propagation route."""

from dataclasses import fields, is_dataclass, replace
from unittest.mock import Mock

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    density,
    electronic_kernel,
    tds_kernel,
)
from tests.helpers.native_parity import assert_same_bits

# Relative L2 bounds allow GEMM, FFT and reduction rounding. Overflow is
# a difference of rates, and reprojection flux is a difference of traces near
# unity. Balance defect likewise subtracts a unit trace plus flux.
# Observed on macOS arm64: step rel. L2 errors of 3.94e-17 (rho), 3.65e-16
# (free) and 7.27e-14 (overflow). The maxima for propagation and the
# observed plane-wave sources were 1.21e-14 and 7.96e-15 in relative L2.
# Reprojection flux and balance defect differed by 4.55e-15 and 2.47e-15
# in absolute L2, respectively.
STEP_RTOL = 2e-13
RESULT_RTOL = 2e-12
REPROJECTION_ATOL = 5e-14
EXACT_FIELDS = {
    "z_ang",
    "kinetic_energy_eV",
    "entry_flux",
    "barrier_eV",
    "cutoff_eV",
    "spatial_x_ang",
    "purity_probe_sem",
}

ENERGY_EV = 17e6
DZ = 100.0
OPERATOR_NAMES = "active rest keep to_grid from_grid rest_grid loss cell_kernel wave_gram".split()


@pytest.fixture(scope="module")
def crystal_kernel():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        profile = planar_profile("silicon", (1, -1, 0), 293.15)
        grid = {"n_cells": 4, "max_order": 8}
        kernel = tds_kernel(profile, ENERGY_EV, **grid) + electronic_kernel(
            profile, ENERGY_EV, **grid
        )
    return profile, kernel


@pytest.fixture
def solver(crystal_kernel):
    return _new_solver(crystal_kernel)


def _new_solver(crystal_kernel):
    profile, kernel = crystal_kernel
    return DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=5.0)


def _arguments(ops):
    return {name: np.array(getattr(ops, name), order="C", copy=True) for name in OPERATOR_NAMES}


def _step_inputs(solver):
    ops = solver._operators(restricted=True)
    rho, _, _ = solver.entry_state(incidence_rad=2e-4, divergence_rad=1e-3)
    half = solver._propagators(DZ, solver.hbar_v0)
    return ops, ops.restrict(half), ops.restrict(rho)


def _norm_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    return np.linalg.norm(actual[valid] - expected[valid]), np.linalg.norm(expected[valid])


def _check(name, actual, expected, rtol, atol=0.0):
    error, scale = _norm_error(actual, expected)
    print(f"{name}: abs={error:.3e}, rel={error / scale if scale else 0.0:.3e}")
    assert error <= atol + rtol * scale, name


@pytest.mark.parametrize("margin", [5.0, 1e6], ids=["rest-slots", "all-slots"])
def test_one_step(monkeypatch, crystal_kernel, margin):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    profile, kernel = crystal_kernel
    solver = DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=margin)
    ops, half, rho = _step_inputs(solver)
    assert bool(ops.rest.size) == (margin == 5.0)
    # Non-unit scale exercises the jump and loss scaling used after stopping.
    solver._scale = 1.03
    stepper = _native.QuantumDensityStepper(**_arguments(ops))
    expected_rho, _, expected_free, expected_overflow = solver._strang_step(ops, half, rho, DZ)
    if ops.rest.size:
        assert np.any(expected_free[:, ops.rest] > 0.0)
        assert np.any(expected_free[:, ops.active][~ops.keep] > 0.0)
    actual = stepper.steps(half, rho, DZ, solver._scale, 1)
    for name, got, want in zip(
        ("rho", "free", "overflow"),
        actual,
        (expected_rho, expected_free, expected_overflow),
        strict=True,
    ):
        _check(name, got, want, STEP_RTOL)


def _compare_fields(actual, expected, prefix=""):
    assert type(actual) is type(expected)
    for field in fields(expected):
        name = field.name
        got, want = getattr(actual, name), getattr(expected, name)
        label = f"{prefix}{name}"
        if is_dataclass(want):
            _compare_fields(got, want, prefix=f"{label}.")
        elif want is None or isinstance(want, (str, int)) or name in EXACT_FIELDS:
            np.testing.assert_array_equal(got, want, err_msg=label)
        elif name == "reprojection_flux":
            _check(label, got, want, 0, REPROJECTION_ATOL)
        else:
            _check(label, got, want, RESULT_RTOL)


@pytest.mark.parametrize("case", ["plain", "records", "stopping", "spatial-metrics", "initial"])
def test_propagate(monkeypatch, crystal_kernel, case):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    solver = _new_solver(crystal_kernel)
    options = {"incidence_rad": 2e-4, "divergence_rad": 1e-3}
    match case:
        case "records":
            options["record_every"] = 7
        case "stopping":
            options.update(stopping_eV_per_ang=200.0, reprojection_tolerance=1e-3, record_every=7)
        case "spatial-metrics":
            options.update(
                spatial_x_ang=np.linspace(0.0, solver.profile.period_ang, 17), record_metrics=True
            )
        case "initial":
            rho, _, _ = solver.entry_state(**options)
            options = {"initial": (0.7 * rho, 0.3)}
    entry_vectors = solver.basis.vectors
    expected = solver.propagate(3000.0, DZ, **options)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    native = _new_solver(crystal_kernel)
    if case == "initial":
        rho, entry = options["initial"]
        # Give both solvers the same physical initial state, in their own bases.
        overlap = density._adjoint(native.basis.vectors) @ entry_vectors
        options = {"initial": (density._sandwich(overlap, rho), entry)}
    actual = native.propagate(3000.0, DZ, **options)
    if case == "stopping":
        assert native.basis.gamma != native.gamma0
        assert np.count_nonzero(np.diff(expected.reprojection_flux)) > 1
    # The two eigensolvers are free to choose different phases.
    actual = replace(
        actual, final_density=density._sandwich(native.basis.vectors, actual.final_density)
    )
    expected = replace(
        expected, final_density=density._sandwich(solver.basis.vectors, expected.final_density)
    )
    _compare_fields(actual, expected)
    _check("total_flux", actual.total_flux, expected.total_flux, RESULT_RTOL)
    _check("balance_defect", actual.balance_defect, expected.balance_defect, 0, REPROJECTION_ATOL)


class _NumpyProxy:
    def __getattr__(self, name):
        return getattr(np, name)


@pytest.mark.parametrize("route", ["rust", "numba", "observer", "non-numpy", "cuda"])
def test_selector(monkeypatch, solver, route):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba" if route == "numba" else "rust")
    native = Mock(wraps=_native.QuantumDensityStepper)
    monkeypatch.setattr(_native, "QuantumDensityStepper", native)
    ref = Mock(wraps=solver._strang_step)
    monkeypatch.setattr(solver, "_strang_step", ref)
    options = {}
    if route == "observer":
        options["jump_source_observer"] = Mock()
    if route == "non-numpy":
        monkeypatch.setattr(density, "_array_namespace", lambda _: _NumpyProxy())
    if route == "cuda":
        monkeypatch.setattr(density, "_array_namespace", lambda _: np)
        options["backend"] = "cuda"
    solver.propagate(2 * DZ, DZ, **options)
    if route in {"rust", "observer"}:
        native.assert_called_once()
        ref.assert_not_called()
        solver.propagate(2 * DZ, DZ, **options)
        native.assert_called_once()  # Cached on the same basis.
        ref.assert_not_called()
    else:
        native.assert_not_called()
        assert ref.call_count == 2
    if route == "observer":
        assert options["jump_source_observer"].call_count == 4


@pytest.mark.parametrize("stopping", [0.0, 200.0])
def test_observer_parity(monkeypatch, crystal_kernel, stopping):
    options = {
        "divergence_rad": 1e-3,
        "stopping_eV_per_ang": stopping,
        "reprojection_tolerance": 1e-3,
    }
    reference_sources, native_sources = [], []
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    _new_solver(crystal_kernel).propagate(
        8 * DZ, DZ, jump_source_observer=reference_sources.append, **options
    )
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    solver = _new_solver(crystal_kernel)
    plain = solver.propagate(8 * DZ, DZ, **options)
    observed = solver.propagate(8 * DZ, DZ, jump_source_observer=native_sources.append, **options)
    for field in fields(plain):
        a, b = (np.asarray(getattr(result, field.name)) for result in (plain, observed))
        if a.dtype == object:
            assert a.item() is b.item()
        else:
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert len(native_sources) == len(reference_sources) == 8
    for actual, reference in zip(native_sources, reference_sources, strict=True):
        _check("observed source", actual, reference, RESULT_RTOL)


@pytest.mark.parametrize("n_steps", [0, 2])
def test_source_requires_single_step(solver, n_steps):
    ops, half, rho = _step_inputs(solver)
    stepper = _native.QuantumDensityStepper(**_arguments(ops))
    with pytest.raises(ValueError, match="with_source.*n_steps"):
        stepper.steps(half, rho, DZ, 1.0, n_steps, with_source=True)


def test_empty_subspace(monkeypatch, crystal_kernel):
    profile, kernel = crystal_kernel
    solver = DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=-1e6)
    assert solver._operators(restricted=True).active.size == 0
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = solver.propagate(2 * DZ, DZ, record_metrics=True)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = solver.propagate(2 * DZ, DZ, record_metrics=True)
    _compare_fields(actual, expected)


def test_thread_count_and_step_order(solver):
    ops, half, rho = _step_inputs(solver)
    stepper = _native.QuantumDensityStepper(**_arguments(ops))
    serial = stepper.steps(half, rho, DZ, 1.0, 5, threads=1)
    parallel = stepper.steps(half, rho, DZ, 1.0, 5, threads=4)
    repeated = rho, np.zeros_like(serial[1]), 0.0
    for _ in range(5):
        updated, free, overflow = stepper.steps(half, repeated[0], DZ, 1.0, 1)
        repeated = updated, repeated[1] + free, repeated[2] + overflow
    for run in (parallel, repeated):
        assert_same_bits(run[0].view(np.float64), serial[0].view(np.float64))
        assert_same_bits(run[1], serial[1])
        assert_same_bits(run[2], serial[2])


def test_inputs_are_owned(solver):
    ops, half, rho = _step_inputs(solver)
    inputs = _arguments(ops)
    stepper = _native.QuantumDensityStepper(**inputs)
    expected = stepper.steps(half, rho, DZ, 1.0, 1)
    for array in inputs.values():
        array.fill(0)
    actual = stepper.steps(half, rho, DZ, 1.0, 1)
    for got, want in zip(actual, expected, strict=True):
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes()
    unstepped, free, overflow = stepper.steps(half, rho, DZ, 1.0, 0)
    np.testing.assert_array_equal(unstepped, rho)
    assert not np.shares_memory(unstepped, rho)
    assert not np.any(free) and overflow == 0.0


@pytest.mark.parametrize(
    ("name", "invalid"),
    [
        ("active", lambda a: a.astype(np.int32)),
        ("active", lambda a: a[:-1]),
        ("rest", lambda a: np.zeros_like(a)),
        ("keep", lambda a: a[:, :-1].copy()),
        ("keep", lambda a: a.astype(np.int64)),
        ("to_grid", lambda a: a[:0]),
        ("to_grid", lambda a: a.astype(np.complex64)),
        ("from_grid", np.asfortranarray),
        ("rest_grid", lambda a: a[..., :-1].copy()),
        ("loss", lambda a: a.reshape(-1)),
        ("cell_kernel", lambda a: a.real.copy()),
        ("wave_gram", lambda a: a[:, :, :-1].copy()),
    ],
)
def test_invalid_operators(solver, name, invalid):
    inputs = _arguments(solver._operators(restricted=True))
    inputs[name] = invalid(inputs[name])
    with pytest.raises(ValueError, match=name):
        _native.QuantumDensityStepper(**inputs)


@pytest.mark.parametrize(
    ("name", "invalid"),
    [
        ("half", lambda a: a[:-1]),
        ("half", np.asfortranarray),
        ("rho", lambda a: a.astype(np.complex64)),
        ("rho", lambda a: a[..., :-1].copy()),
        ("rho", lambda a: a.astype(a.dtype.newbyteorder("S"))),
        ("n_steps", lambda _: -1),
        ("threads", lambda _: -1),
    ],
)
def test_invalid_step(solver, name, invalid):
    ops, half, rho = _step_inputs(solver)
    stepper = _native.QuantumDensityStepper(**_arguments(ops))
    inputs = {"half": half, "rho": rho, "dz": DZ, "scale": 1.0, "n_steps": 1, "threads": 1}
    inputs[name] = invalid(inputs[name])
    with pytest.raises(ValueError, match=name):
        stepper.steps(**inputs)


def test_selector_forwards_threads(monkeypatch, solver):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    stepper = Mock(
        wraps=_native.QuantumDensityStepper(**_arguments(solver._operators(restricted=True)))
    )
    monkeypatch.setattr(_native, "QuantumDensityStepper", Mock(return_value=stepper))
    solver.propagate(DZ, DZ)
    assert stepper.steps.call_args.kwargs == {"n_steps": 1, "threads": numba.get_num_threads()}
