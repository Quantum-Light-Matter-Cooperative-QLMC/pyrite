"""Qualify the installed Ferrite batched CXR polarization terms."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _batched, _polarization, _policy
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)

pytestmark = pytest.mark.skipif(
    BACKEND.name != "cpu", reason="Ferrite polarization uses CPU scoring"
)


@pytest.fixture(scope="module")
def extension():
    site = os.environ.get("PYRITE_TEST_FERRITE_POLARIZATION_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.spectrum_host_polarization_terms.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native


def _reference(vx, vy, vz, ex, ey, ez, g0, g1, g2, omega, delta):
    return vx * ex + vy * ey + vz * ez, omega * delta * (g0 * ex + g1 * ey + g2 * ez)


def _assert_same(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        want = np.asarray(want)
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        # NaN payloads and signs can differ between the two compilers.
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        assert got[~np.isnan(want)].tobytes() == want[~np.isnan(want)].tobytes()


def test_mixed_broadcast_and_strides(extension):
    column = np.linspace(-1.0, 1.0, 10)[::-2, None]
    row = np.linspace(-0.3, 0.6, 7)[None, :]
    block = np.linspace(3e3, 5e3, 35).reshape(7, 5).T[:, ::-1]
    scalar = np.asarray(-0.0)
    inputs = (
        column,
        scalar,
        -column,
        row,
        np.asfortranarray(block) * 1e-4,
        row[:, ::-1],
        scalar,
        np.broadcast_to(column, (5, 7)),
        -column,
        block,
        block * -1e-8,
    )
    _assert_same(extension.spectrum_host_polarization_terms(*inputs), _reference(*inputs))


def test_preserves_minimal_output_shapes_and_empty_axes(extension):
    scalar = np.asarray(-0.0)
    omega = np.empty((2, 0))
    inputs = (scalar,) * 9 + (omega, scalar)
    actual = extension.spectrum_host_polarization_terms(*inputs)
    assert actual[0].shape == ()
    assert actual[1].shape == (2, 0)
    _assert_same(actual, _reference(*inputs))


def test_rejects_invalid_inputs(extension):
    scalar = np.asarray(1.0)
    with pytest.raises(ValueError, match="broadcast"):
        extension.spectrum_host_polarization_terms(np.ones(2), np.ones(3), *([scalar] * 9))
    unaligned = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    with pytest.raises(ValueError, match="vx must be aligned"):
        extension.spectrum_host_polarization_terms(unaligned, *([scalar] * 10))


def test_default_never_loads_extension(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("Default polarization attempted to load Ferrite.")

    monkeypatch.setattr(_polarization, "load_native_cpu", unexpected)
    column = np.arange(2.0)[:, None]
    row = np.array([[1.0, 0.0, -1.0]])
    st = SimpleNamespace(escape_gradient=np.arange(6.0).reshape(2, 3))
    blk = SimpleNamespace(sb=slice(None), vx=column, vy=column, vz=column, omega_res=row, delta=row)
    g0, g1, g2 = (st.escape_gradient[:, i, None] for i in range(3))
    expect = _reference(column, column, column, row, row, row, g0, g1, g2, row, row)
    _assert_same(_batched._polarization_terms(st, blk, row, row, row), expect)


def test_forced_override_leaves_float32_on_default_path(monkeypatch):
    def unexpected(*args):
        pytest.fail("Float32 polarization attempted to dispatch to Ferrite.")

    candidate = SimpleNamespace(spectrum_host_polarization_terms=unexpected)
    monkeypatch.setattr(_polarization, "load_native_cpu", lambda **kwargs: candidate)
    column = np.ones((2, 1), dtype=np.float32)
    row = np.ones((1, 3), dtype=np.float32)
    st = SimpleNamespace(escape_gradient=np.ones((2, 3), dtype=np.float32))
    blk = SimpleNamespace(sb=slice(None), vx=column, vy=column, vz=column, omega_res=row, delta=row)
    expected = _batched._polarization_terms(st, blk, row, row, row)
    with _batched._ferrite_polarization_override():
        _assert_same(_batched._polarization_terms(st, blk, row, row, row), expected)


@pytest.mark.slow
def test_forced_native_batched_scoring(extension, monkeypatch):
    dispatched = []
    compiled = extension.spectrum_host_polarization_terms

    def record(*args):
        actual = compiled(*args)
        _assert_same(actual, _reference(*args))
        dispatched.append(actual[0].shape)
        return actual

    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    monkeypatch.setattr(_policy, "_BATCH_LAYERED_ESCAPE", True)
    monkeypatch.setattr(extension, "spectrum_host_polarization_terms", record)
    segments = _segments(count=128)
    grid = np.arange(500.0, 4000.0, 16.0)

    def score():
        return mc_cxr_spectrum(
            segments,
            grid,
            crystal="hopg",
            hkl_list=HKLS,
            B_ang2=0.8,
            layers=LAYERS,
            n_hat=TILTED_N_HAT,
        )

    expected = score()
    assert not dispatched
    with _batched._ferrite_polarization_override():
        actual = score()
    assert any(rows > 0 and reflections > 0 for rows, reflections in dispatched)
    assert np.any(expected > 0.0)
    _assert_same((actual,), (expected,))

    dispatched.clear()
    _assert_same((score(),), (expected,))
    assert not dispatched
