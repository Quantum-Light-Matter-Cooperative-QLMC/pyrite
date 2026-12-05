"""Bounded spatial reconstruction and bitwise native record batching."""

from dataclasses import fields, is_dataclass
from unittest.mock import Mock

import numpy as np
import pytest
from numba import get_num_threads

from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import DensityMatrixSolver, spatial_density, tds_kernel

ENERGY_EV = 17e6
DZ = 100.0


@pytest.mark.parametrize(("shape", "n_x"), [((1, 1, 1), 1), ((1, 9, 5), 79), ((8, 65, 65), 259)])
@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_spatial_density_parity(monkeypatch, backend, shape, n_x):
    rng = np.random.default_rng(152)
    blocks, harmonics, states = shape
    vectors, _ = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    a = rng.normal(size=(blocks, states, states)) + 1j * rng.normal(size=(blocks, states, states))
    rho = a @ a.conj().swapaxes(-1, -2)
    rho /= np.trace(rho, axis1=-2, axis2=-1).real.sum()

    period = 1.9
    x = np.linspace(-period / 2, period, 2 * n_x)[::2]  # Strided input.
    orders = rng.permutation(np.arange(harmonics) - harmonics // 2)
    kappa = rng.uniform(-np.pi / period, np.pi / period, blocks)
    expected = np.zeros_like(x)
    for block, k in enumerate(kappa):
        waves = np.exp(1j * np.multiply.outer(x, k + 2 * np.pi * orders / period))
        psi = waves @ vectors[block] / np.sqrt(period)
        expected += ((psi @ rho[block]) * psi.conj()).sum(axis=1).real

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    native = Mock(wraps=_native.quantum_spatial_density)
    monkeypatch.setattr(_native, "quantum_spatial_density", native)
    actual = spatial_density(x, rho, np.asfortranarray(vectors), orders, kappa, period)
    # A peak-relative bound covers rounding in the wave synthesis and both
    # contractions, including where destructive interference makes p(x) small.
    error = np.max(np.abs(actual - expected)) / expected.max()
    print(f"{backend} {shape}, {n_x} positions: peak-relative error={error:.3e}")
    assert error <= 1e-12
    if backend == "numba":
        native.assert_not_called()
    else:
        native.assert_called_once()
        assert native.call_args.kwargs == {"threads": get_num_threads()}
        for threads in (1, 2, 4):
            parallel = native(*native.call_args.args, threads=threads)
            assert parallel.tobytes() == actual.tobytes()


@pytest.fixture
def spatial_args():
    return {
        "x_ang": np.array([0.1, 0.2]),
        "density": np.ones((1, 1, 1), dtype=complex),
        "coefficients": np.ones((1, 1, 1), dtype=complex),
        "orders": np.array([0.0]),
        "kappa_inv_ang": np.array([0.0]),
        "period_ang": 2.0,
    }


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("x_ang", [], "x_ang must be a nonempty finite one-dimensional grid"),
        ("x_ang", [np.inf], "x_ang must be a nonempty finite one-dimensional grid"),
        ("x_ang", [[0.0]], "x_ang must be a nonempty finite one-dimensional grid"),
        ("period_ang", 0.0, "period_ang must be positive and finite"),
        ("period_ang", np.nan, "period_ang must be positive and finite"),
        ("orders", [[0]], "orders and kappa_inv_ang must be one-dimensional and finite"),
        ("kappa_inv_ang", [[0]], "orders and kappa_inv_ang must be one-dimensional and finite"),
        ("kappa_inv_ang", [np.nan], "orders and kappa_inv_ang must be one-dimensional and finite"),
        ("orders", [0.5], "orders must contain distinct finite integers"),
        ("orders", [np.inf], "orders must contain distinct finite integers"),
        ("orders", [0, 0], "orders must contain distinct finite integers"),
        ("density", [[1]], "density must have shape (n_blocks, n_states, n_states)"),
        ("density", [[[1, 0]]], "density must have shape (n_blocks, n_states, n_states)"),
        ("orders", [0, 1], "coefficients, density and Bloch grid shapes do not match"),
        ("density", [[[np.inf]]], "density and coefficients must be finite"),
        ("coefficients", [[[np.nan]]], "density and coefficients must be finite"),
    ],
)
def test_spatial_validation_precedes_dispatch(
    monkeypatch, spatial_args, backend, field, value, message
):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    native = Mock()
    monkeypatch.setattr(_native, "quantum_spatial_density", native)
    spatial_args[field] = value
    with pytest.raises(ValueError) as exc:
        spatial_density(**spatial_args)
    assert str(exc.value) == message
    native.assert_not_called()


@pytest.mark.parametrize("field", ["x_ang", "kappa_inv_ang", "period_ang"])
def test_spatial_rust_rejects_quantities_before_dispatch(monkeypatch, spatial_args, field):
    from pyrite.units import ureg

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    native = Mock()
    monkeypatch.setattr(_native, "quantum_spatial_density", native)
    unit = ureg.angstrom**-1 if field == "kappa_inv_ang" else ureg.angstrom
    spatial_args[field] = spatial_args[field] * unit
    with pytest.raises(TypeError, match=f"{field} is numeric-only"):
        spatial_density(**spatial_args)
    native.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("x_ang", np.array([np.nan])),
        ("period_ang", "invalid"),
        ("period_ang", -1.0),
        ("kappa_inv_ang", np.array([np.inf])),
        ("orders", np.array([0.5])),
        ("density", np.ones((1, 1, 2), dtype=complex)),
        ("coefficients", np.ones((2, 1, 1), dtype=complex)),
        ("threads", -1),
        ("threads", "invalid"),
    ],
)
def test_native_spatial_binding_identifies_invalid_argument(spatial_args, field, value):
    spatial_args[field] = value
    with pytest.raises(ValueError, match=field):
        _native.quantum_spatial_density(**spatial_args)


@pytest.fixture(scope="module")
def crystal_kernel():
    profile = planar_profile("silicon", (1, -1, 0), 293.15)
    return profile, tds_kernel(profile, ENERGY_EV, n_cells=4, max_order=8)


def _assert_result_bits(actual, expected):
    assert type(actual) is type(expected)
    for field in fields(expected):
        got, want = getattr(actual, field.name), getattr(expected, field.name)
        if is_dataclass(want):
            _assert_result_bits(got, want)
        elif want is None or isinstance(want, str):
            assert got == want, field.name
        else:
            a, b = np.asarray(got), np.asarray(want)
            assert (a.shape, a.dtype) == (b.shape, b.dtype), field.name
            assert a.tobytes() == b.tobytes(), field.name


@pytest.mark.parametrize("record_every", [1, 3, 5])
@pytest.mark.parametrize("stopping", [0.0, 200.0])
def test_propagate_batched_matches_native_single_steps(
    monkeypatch, crystal_kernel, record_every, stopping
):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    profile, kernel = crystal_kernel
    solver = DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=5.0)
    step_count = 12
    options = {
        "record_every": record_every,
        "record_metrics": True,
        "spatial_x_ang": np.linspace(0.0, profile.period_ang, 19),
        "stopping_eV_per_ang": stopping,
        "reprojection_tolerance": 2.5e-3,
        "incidence_rad": 2e-4,
        "divergence_rad": 1e-3,
    }
    setup = solver._depth_steps
    step_sizes = []
    reproject = Mock(wraps=solver._reproject)
    monkeypatch.setattr(solver, "_reproject", reproject)

    def track_steps(*args, force_single=False):
        advance, can_batch = setup(*args)

        def track(*args, **kwargs):
            step_sizes.append(kwargs.get("n_steps", 1))
            return advance(*args, **kwargs)

        return track, can_batch and not force_single

    monkeypatch.setattr(solver, "_depth_steps", track_steps)
    actual = solver.propagate(step_count * DZ, DZ, **options)
    if stopping:
        assert reproject.call_count >= 1
        assert step_sizes == [1] * step_count
    else:
        reproject.assert_not_called()
        assert step_sizes == [
            min(record_every, step_count - start) for start in range(0, step_count, record_every)
        ]
    assert actual.free_flux[-1] > 0.0
    assert actual.overflow_flux[-1] != 0.0
    assert np.any(actual.free_flux_by_energy)

    step_sizes.clear()
    monkeypatch.setattr(solver, "_depth_steps", lambda *args: track_steps(*args, force_single=True))
    expected = solver.propagate(step_count * DZ, DZ, **options)
    assert step_sizes == [1] * step_count
    _assert_result_bits(actual, expected)


def test_numba_propagation_with_spatial_records_uses_reference(monkeypatch, crystal_kernel):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    stepper, spatial = Mock(), Mock()
    monkeypatch.setattr(_native, "QuantumDensityStepper", stepper)
    monkeypatch.setattr(_native, "quantum_spatial_density", spatial)
    profile, kernel = crystal_kernel
    solver = DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=5.0)
    reference_step = Mock(wraps=solver._strang_step)
    monkeypatch.setattr(solver, "_strang_step", reference_step)
    solver.propagate(5 * DZ, DZ, record_every=3, spatial_x_ang=np.array([0.0]))
    assert reference_step.call_count == 5
    stepper.assert_not_called()
    spatial.assert_not_called()
