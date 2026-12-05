"""Bounded host FFT parity for axial MCWF and planar density jumps."""

from types import SimpleNamespace
from unittest.mock import Mock

import numba
import numpy as np
import pytest
from scipy import fft

from pyrite import _native
from pyrite.montecarlo.channeling import axial_mcwf
from pyrite.montecarlo.channeling._native_fft import fft_axis0
from pyrite.montecarlo.channeling.density import DensityMatrixSolver

# The DFT norm gains are sqrt(n) and 1/sqrt(n) for forward and inverse
# with backward normalization. Remove that gain before comparing to the
# input norm. Round-off grows with FFT depth, so allow 8 epsilon per
# log2(n) for each transform, and twice that for the composition.
# Measured maxima in these units on macOS arm64 (forward, inverse, round trip)
# were (0.249, 0.249, 0.256) for fft2 and (0.293, 0.303, 0.418) for axis 0.
ERROR_PER_STAGE = 8
EPS = np.finfo(np.float64).eps


def _random_complex(shape):
    rng = np.random.default_rng(842)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (7, 11),
        (18, 24),
        (256, 256),
        (257, 129),
        (5, 17, 32),
        (4, 128, 128),
        (2, 3, 7, 11),
    ],
)
def test_fft2_parity(shape):
    n = shape[-2] * shape[-1]
    _check_transforms(_random_complex(shape), n, _native.quantum_fft2, fft.fft2, fft.ifft2)


@pytest.mark.parametrize(
    "shape",
    [(11,), (1, 5, 7), (7, 13, 11), (18, 16, 5), (17, 43, 47), (32, 64, 64), (32, 96, 96)],
)
def test_fft_axis0_parity(shape):
    _check_transforms(
        _random_complex(shape), shape[0], _native.quantum_fft_axis0, fft.fft, fft.ifft, axis=0
    )


def _check_transforms(values, n, native, scipy_forward, scipy_inverse, **kwargs):
    before = values.tobytes()
    bound = ERROR_PER_STAGE * EPS * max(1.0, np.log2(n))
    norm = np.linalg.norm(values)
    for inverse, scipy, gain in (
        (False, scipy_forward, np.sqrt(n)),
        (True, scipy_inverse, 1 / np.sqrt(n)),
    ):
        result = native(values, inverse=inverse, threads=1)
        assert result.shape == values.shape
        assert result.dtype == np.complex128
        assert result.flags.c_contiguous
        assert result.tobytes() == native(values, inverse=inverse, threads=4).tobytes()
        assert np.linalg.norm(result - scipy(values, **kwargs)) <= bound * gain * norm
    round_trip = native(native(values, threads=4), inverse=True, threads=4)
    assert np.linalg.norm(round_trip - values) <= 2 * bound * norm
    assert values.tobytes() == before


@pytest.mark.parametrize(
    "func, shape", [(_native.quantum_fft2, (0, 7, 11)), (_native.quantum_fft_axis0, (11, 0, 7))]
)
def test_empty_batches(func, shape):
    result = func(np.empty(shape, dtype=np.complex128))
    assert result.shape == shape
    assert result.dtype == np.complex128


@pytest.mark.parametrize(
    "func, shape",
    [
        (_native.quantum_fft2, (3,)),
        (_native.quantum_fft2, (3, 0)),
        (_native.quantum_fft_axis0, ()),
        (_native.quantum_fft_axis0, (0, 3)),
    ],
)
def test_invalid_transform_axes(func, shape):
    with pytest.raises(ValueError, match="ax"):
        func(np.empty(shape, dtype=np.complex128))


@pytest.mark.parametrize("backend", ["rust", "numba"])
def test_axial_mcwf_routing(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(numba, "get_num_threads", lambda: 3)
    values = _random_complex((3, 7, 11))
    native = Mock(wraps=_native.quantum_fft2)
    monkeypatch.setattr(_native, "quantum_fft2", native)
    for caller, scipy_name, inverse in (
        (axial_mcwf._fft2, "fft2", False),
        (axial_mcwf._ifft2, "ifft2", True),
    ):
        native.reset_mock()
        scipy = Mock(wraps=getattr(fft, scipy_name))
        monkeypatch.setattr(fft, scipy_name, scipy)
        caller(values)
        if backend == "rust":
            native.assert_called_once_with(values, inverse=inverse, threads=3)
            scipy.assert_not_called()
        else:
            native.assert_not_called()
            scipy.assert_called_once_with(values, axes=(-2, -1), workers=-1)


@pytest.mark.parametrize("backend", ["rust", "numba"])
def test_density_jump_routing(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(numba, "get_num_threads", lambda: 3)
    grid = _random_complex((5, 3, 3))
    kernel = _random_complex(grid.shape)[::-1].copy()
    identity = np.broadcast_to(np.eye(3), grid.shape)
    ops = SimpleNamespace(
        xp=np,
        to_grid=identity,
        from_grid=identity,
        cell_kernel=kernel,
        active=np.arange(3),
        rest=np.empty(0, dtype=int),
        keep=np.ones((5, 3), dtype=bool),
        wave_gram=identity,
    )
    solver = SimpleNamespace(_scale=1.0, n_grid=3, n_cells=5, orders=np.arange(3))
    expected = fft.ifft(fft.fft(grid, axis=0) * kernel, axis=0) / 9
    native = Mock(wraps=_native.quantum_fft_axis0)
    forward = Mock(wraps=fft.fft)
    inverse = Mock(wraps=fft.ifft)
    monkeypatch.setattr(_native, "quantum_fft_axis0", native)
    monkeypatch.setattr(fft, "fft", forward)
    monkeypatch.setattr(fft, "ifft", inverse)

    inside, free, band_trace = DensityMatrixSolver._jump(solver, ops, grid)

    np.testing.assert_allclose(inside, expected, atol=2e-15, rtol=2e-15)
    np.testing.assert_array_equal(free, 0.0)
    np.testing.assert_allclose(band_trace, np.trace(expected, axis1=1, axis2=2).sum().real)
    if backend == "rust":
        assert [call.kwargs for call in native.call_args_list] == [
            {"inverse": False, "threads": 3},
            {"inverse": True, "threads": 3},
        ]
        forward.assert_not_called()
        inverse.assert_not_called()
    else:
        native.assert_not_called()
        for scipy in (forward, inverse):
            scipy.assert_called_once()
            assert scipy.call_args.kwargs == {"axis": 0, "overwrite_x": True}


@pytest.mark.parametrize("layout", ["complex64", "sliced", "byte-swapped", "unaligned"])
def test_rust_stands_down_for_unsupported_host_storage(monkeypatch, layout):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    values = _random_complex((7, 12))
    if layout == "complex64":
        values = values.astype(np.complex64)
    elif layout == "sliced":
        values = values[:, ::2]
    elif layout == "byte-swapped":
        values = values.astype(values.dtype.newbyteorder("S"))
    else:
        buffer = bytearray(values.nbytes + 1)
        unaligned = np.ndarray(values.shape, dtype=values.dtype, buffer=buffer, offset=1)
        unaligned[:] = values
        values = unaligned
    with pytest.raises(ValueError, match="values must be"):
        _native.quantum_fft2(values)
    with pytest.raises(ValueError, match="values must be"):
        _native.quantum_fft_axis0(values)
    native_2d = Mock()
    native_axis0 = Mock()
    monkeypatch.setattr(_native, "quantum_fft2", native_2d)
    monkeypatch.setattr(_native, "quantum_fft_axis0", native_axis0)
    scipy_2d = Mock(wraps=fft.fft2)
    scipy_axis0 = Mock(wraps=fft.fft)
    monkeypatch.setattr(fft, "fft2", scipy_2d)
    monkeypatch.setattr(fft, "fft", scipy_axis0)
    axial_mcwf._fft2(values)
    fft_axis0(values)
    scipy_2d.assert_called_once_with(values, axes=(-2, -1), workers=-1)
    scipy_axis0.assert_called_once_with(values, axis=0, overwrite_x=True)
    native_2d.assert_not_called()
    native_axis0.assert_not_called()


@pytest.mark.parametrize(
    "shape, axis0, threads, use_rust",
    [
        ((64, 64), False, 11, False),
        # The route ignores the thread count, so bits never depend on it.
        ((96, 128), False, 1, True),
        ((96, 128), False, 11, True),
        ((256, 256), False, 11, True),
        ((16, 64, 64), False, 11, True),
        ((128, 64, 64), False, 11, False),
        ((4, 26, 26), True, 11, True),
        ((16, 74, 74), True, 11, False),
        ((32, 182, 182), True, 11, False),
        ((32, 194, 194), True, 1, True),
        ((32, 194, 194), True, 11, True),
        ((16, 256, 256), True, 11, True),
    ],
)
def test_rust_fft_performance_routing(monkeypatch, shape, axis0, threads, use_rust):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(numba, "get_num_threads", lambda: threads)
    values = np.empty(shape, dtype=np.complex128)
    native = Mock(return_value=values)
    monkeypatch.setattr(_native, "quantum_fft_axis0" if axis0 else "quantum_fft2", native)
    for inverse in (False, True):
        native.reset_mock()
        scipy = Mock(return_value=values)
        if axis0:
            monkeypatch.setattr(fft, "ifft" if inverse else "fft", scipy)
            result = fft_axis0(values, inverse=inverse)
            scipy_kwargs = {"axis": 0, "overwrite_x": True}
        else:
            monkeypatch.setattr(fft, "ifft2" if inverse else "fft2", scipy)
            caller = axial_mcwf._ifft2 if inverse else axial_mcwf._fft2
            result = caller(values)
            scipy_kwargs = {"axes": (-2, -1), "workers": -1}
        assert result is values
        if use_rust:
            native.assert_called_once_with(values, inverse=inverse, threads=threads)
            scipy.assert_not_called()
        else:
            scipy.assert_called_once_with(values, **scipy_kwargs)
            native.assert_not_called()
