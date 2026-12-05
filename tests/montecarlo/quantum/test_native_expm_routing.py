"""Bounded parity for the four channeling matrix-exponential dispatch sites."""

from unittest.mock import Mock

import numpy as np
import pytest
from scipy import linalg

from pyrite import _native
from pyrite.montecarlo.channeling import (
    axial_jump_instrument,
    axial_jump_unraveling,
    axial_projection,
    quantum_regression,
)
from pyrite.montecarlo.channeling._native_expm import expm
from pyrite.montecarlo.channeling.realspace import RealSpaceGrid
from tests.montecarlo.quantum import test_channeling_axial_projection as projection_cases
from tests.montecarlo.quantum.test_channeling_axial_jump_instrument import _scalar
from tests.montecarlo.quantum.test_channeling_axial_jump_unraveling import WINDOW, _inputs
from tests.montecarlo.quantum.test_channeling_quantum_regression import _solve

projector_type = projection_cases.projector_type


def _relative_error(actual, expected):
    # The Frobenius norm applies to all entries, including correlation tensors.
    difference = np.linalg.norm((actual - expected).ravel())
    scale = np.linalg.norm(expected.ravel())
    return difference / scale if scale else difference


def _scaled_expm_error(matrix, actual, expected):
    # Allow error to grow with the generator's 1-norm, with a unit floor for
    # small generators. This scale is a heuristic, not a condition number.
    return _relative_error(actual, expected) / max(1.0, np.linalg.norm(matrix, ord=1))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("scale", [0.005, 1.5, 40.0])
def test_expm_helper(monkeypatch, dtype, scale):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    rng = np.random.default_rng(29381)
    raw = rng.normal(size=(6, 6)).astype(dtype)
    if dtype == np.complex128:
        raw += 1j * rng.normal(size=raw.shape)
    # A strided skew-adjoint generator keeps the output norm meaningful.
    matrix = (scale * (raw - raw.conj().T))[::2, ::2]
    native_expm = _native.quantum_expm
    native = Mock(wraps=native_expm)
    monkeypatch.setattr(_native, "quantum_expm", native)
    actual = expm(matrix)
    native.assert_called_once()
    passed = native.call_args.args[0]
    assert passed.dtype == np.complex128 and passed.flags.c_contiguous
    assert actual.shape == matrix.shape and actual.dtype == dtype
    assert actual.flags.c_contiguous
    if dtype == np.float64:
        np.testing.assert_array_equal(native_expm(passed).imag, 0.0)
    error = _scaled_expm_error(matrix, actual, linalg.expm(matrix))
    print(f"helper {np.dtype(dtype)} scale={scale}: scaled Frobenius error={error:.3e}")
    assert error <= 1e-12


@pytest.mark.parametrize(
    ("backend", "matrix"),
    [
        ("numba", np.eye(2)),
        ("rust", np.ones((2, 3))),
        ("rust", np.eye(2, dtype=np.float32)),
        ("rust", np.ones((2, 2, 2))),
        ("rust", [[1.0, 0.0], [0.0, 1.0]]),
        ("rust", np.array([[np.nan, 0.0], [0.0, 1.0]])),
        ("rust", np.array([[np.inf, 0.0], [0.0, 1.0j]])),
        ("rust", np.zeros((0, 0))),
    ],
)
def test_expm_falls_back_to_scipy(monkeypatch, backend, matrix):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    native, scipy = Mock(), Mock(return_value=object())
    monkeypatch.setattr(_native, "quantum_expm", native)
    monkeypatch.setattr(linalg, "expm", scipy)
    assert expm(matrix) is scipy.return_value
    native.assert_not_called()
    scipy.assert_called_once()
    assert scipy.call_args.args[0] is matrix


def _unraveling_output(monkeypatch):
    monkeypatch.setattr(axial_jump_unraveling, "_MAX_CONDITION", 0.0)
    events = axial_jump_unraveling.unravel_absorbing_outgoing(
        **_inputs(), window=WINDOW, max_depth_ang=12.0, incident_ids=range(6)
    )
    outcomes = [(e.kind, e.retained_jumps, e.position_index, e.momentum_index) for e in events]
    return outcomes, (np.array([event.depth_ang for event in events]),)


def _projection_output(projector_type):
    grid = RealSpaceGrid((2.0, 3.0), (2, 2))
    projector = projector_type(
        np.zeros(grid.shape), grid.kx, grid.ky, (1, 1), 0.5, absorptive_eV=np.full(grid.shape, 0.7)
    )
    model = axial_projection.SpectralNoJump(projector, grid.cell_area_ang2, 2.0, 0.4)
    tilt = (0.1, -0.2)
    phi = np.array([[1, 2j], [-0.3j, 0.4]])
    coefficients = model.encode(phi, tilt)
    return None, (model.decode(model.advance(coefficients, tilt), tilt),)


def _instrument_output():
    model, _ = _scalar()
    snapshot = model.at_depth(3.0)
    return None, (
        snapshot.retained_density,
        snapshot.outgoing_density,
        snapshot.outgoing_rate_inv_ang,
        np.asarray(snapshot.unresolved_weight),
    )


def _regression_output():
    result = _solve([0.2, 0.7, 1.5, 3.0, 5.0], gamma=0.4)
    return None, (result.values, result.trace)


@pytest.mark.parametrize(
    ("site", "dimension", "rtol"),
    [
        # Depth additionally includes the bracketed waiting-time inversion.
        (axial_jump_unraveling, 3, 1e-9),
        (axial_projection, 4, 1e-12),
        (axial_jump_instrument, 2, 1e-12),
        (quantum_regression, 4, 1e-12),
    ],
)
def test_routed_expm_caller(monkeypatch, projector_type, site, dimension, rtol):
    outputs = {
        axial_jump_unraveling: lambda: _unraveling_output(monkeypatch),
        axial_projection: lambda: _projection_output(projector_type),
        axial_jump_instrument: _instrument_output,
        quantum_regression: _regression_output,
    }
    native = Mock(wraps=_native.quantum_expm)
    monkeypatch.setattr(_native, "quantum_expm", native)
    routed = site.expm
    errors = []

    def observed_expm(matrix):
        assert matrix.dtype == np.complex128 and matrix.shape == (dimension, dimension)
        actual = routed(matrix)
        errors.append(_scaled_expm_error(matrix, actual, linalg.expm(matrix)))
        return actual

    monkeypatch.setattr(site, "expm", observed_expm)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected_discrete, expected = outputs[site]()
    native.assert_not_called()
    errors.clear()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual_discrete, actual = outputs[site]()
    assert native.call_count == len(errors) > 0
    assert actual_discrete == expected_discrete
    output_error = max(_relative_error(a, b) for a, b in zip(actual, expected, strict=True))
    print(f"{site.__name__}: scaled expm error={max(errors):.3e}, output error={output_error:.3e}")
    assert max(errors) <= 1e-12
    assert output_error <= rtol
