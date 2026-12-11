"""Qualify the private, installed Ferrite segment-transmission means."""

import os
from contextlib import nullcontext
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum import _escape_pruning as pruning
from pyrite.montecarlo.spectrum.cxr import _per_hkl_reduce, _policy, _row_compaction
from pyrite.montecarlo.spectrum.segment_escape import (
    _ferrite_cxr_transmission_override,
    mean_transmission,
    piece_mean_transmission,
)
from tests.montecarlo.spectrum.test_layered_batched_route import (
    GROOVE,
    GROOVE_N_HAT,
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)
from tests.montecarlo.spectrum.test_line_segment_escape import _transparent

# NumPy's vector exp/expm1 and Rust's libm may round differently.
_TOL = 8 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_SEGMENT_TRANSMISSION_SITE")
    extension = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    compiled = import_module(extension.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    assert isbuiltin(extension.spectrum_host_mean_transmission)
    assert isbuiltin(extension.spectrum_host_piece_mean_transmission)
    return extension


def test_mean_optical_depth_limits_and_series_switch(native):
    switch = 1e-4
    start = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 3.0, 40.0, 800.0]).reshape(2, 4)
    end = np.array(
        [0.0, 0.8, np.nextafter(switch, 0.0), switch, np.nextafter(switch, np.inf), 0.5, 800, 801]
    ).reshape(2, 4)
    actual = native.spectrum_host_mean_transmission(start, end)
    np.testing.assert_allclose(actual, mean_transmission(start, end), rtol=_TOL, atol=0)
    np.testing.assert_array_equal(actual, native.spectrum_host_mean_transmission(end, start))
    assert actual[0, 0] == 1.0
    assert actual[-1, -1] == 0.0
    assert np.all((actual >= 0.0) & (actual <= np.exp(-np.minimum(start, end)) + _TOL))


@pytest.mark.parametrize("layers", [1, 3, 8, 129])
def test_fractional_piece_means_with_strides(native, layers):
    rng = np.random.default_rng(1756)
    fraction = np.array([[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]])
    start = rng.uniform(0.0, 1100.0, (3, 2, layers))[::-1]
    end = rng.uniform(0.0, 1100.0, start.shape)[..., ::-1]
    mu = np.broadcast_to(rng.uniform(0.0, 0.001, (4, layers)), (3, 4, layers))
    want = piece_mean_transmission(fraction, start, end, mu)
    actual = native.spectrum_host_piece_mean_transmission(fraction, start, end, mu)
    assert actual.shape == want.shape == (3, 4)
    np.testing.assert_allclose(actual, want, rtol=_TOL, atol=0)
    np.testing.assert_array_equal(
        native.spectrum_host_piece_mean_transmission(fraction, start, end, np.zeros_like(mu)),
        np.ones_like(actual),
    )


def test_empty_and_incompatible_inputs(native):
    zeros = np.zeros((2, 0))
    assert native.spectrum_host_mean_transmission(zeros, zeros).shape == (2, 0)
    pieces = np.ones((2, 1))
    paths = np.zeros((2, 1, 3))
    assert native.spectrum_host_piece_mean_transmission(
        pieces, paths, paths, np.zeros((2, 0, 3))
    ).shape == (2, 0)
    with pytest.raises(ValueError, match="matching shapes"):
        native.spectrum_host_mean_transmission(zeros, np.zeros((0, 2)))
    with pytest.raises(ValueError, match="incompatible"):
        native.spectrum_host_piece_mean_transmission(pieces, paths, paths, np.zeros((1, 4, 3)))


def test_piece_mean_thin_layer_and_small_optical_depth_difference(native):
    fraction = np.array([[0.125, 0.875], [0.0, 0.0], [0.5, 0.5]])
    start = np.array([[[0.0, 512.0], [1e-8, 512.0]], [[0.0, 0.0]] * 2, [[0.0, 0.0]] * 2])
    end = start.copy()
    end[0, :, 1] = np.nextafter(512.0, np.inf)
    mu = np.broadcast_to([[1e-4, 1.0], [0.0, 0.0]], (3, 2, 2))
    expected = piece_mean_transmission(fraction, start, end, mu)
    actual = native.spectrum_host_piece_mean_transmission(fraction, start, end, mu)
    np.testing.assert_allclose(actual, expected, rtol=_TOL, atol=0)
    assert actual[0, 0] > 0.0
    np.testing.assert_array_equal(actual[1], [0.0, 0.0])
    np.testing.assert_array_equal(actual[[0, 2], 1], [1.0, 1.0])


def _record_rows(monkeypatch, batched):
    rows = []
    if batched:
        select = _row_compaction._surviving_rows

        def record(mask):
            keep = select(mask)
            rows.append(keep.copy())
            return keep

        monkeypatch.setattr(_row_compaction, "_surviving_rows", record)
    else:
        reduce = _per_hkl_reduce._reduce_lineshapes

        def record(st, targets, E_r, width, good):
            rows.append(E_r[good].copy())
            return reduce(st, targets, E_r, width, good)

        monkeypatch.setattr(_per_hkl_reduce, "_reduce_lineshapes", record)
    return rows


@pytest.mark.skipif(BACKEND.name != "cpu", reason="Ferrite CXR qualification uses CPU scoring")
@pytest.mark.parametrize("batched", [True, False], ids=["row-compacted", "per-hkl"])
@pytest.mark.parametrize(
    "geometry, vacuum",
    [
        pytest.param({"layers": LAYERS, "n_hat": TILTED_N_HAT}, False, id="layered"),
        pytest.param({"groove": GROOVE, "n_hat": GROOVE_N_HAT}, False, id="grooved"),
        pytest.param({"layers": LAYERS, "n_hat": TILTED_N_HAT}, True, id="vacuum"),
    ],
)
def test_forced_native_cxr_scoring_matches_numpy(native, monkeypatch, batched, geometry, vacuum):
    rows = _record_rows(monkeypatch, batched)
    calls = 0
    piece_mean = native.spectrum_host_piece_mean_transmission

    def record_mean(fraction, start, end, mu):
        nonlocal calls
        calls += 1
        actual = piece_mean(fraction, start, end, mu)
        expected = piece_mean_transmission(fraction, start, end, mu)
        np.testing.assert_allclose(actual, expected, rtol=_TOL, atol=0)
        if vacuum:
            # Absent line energies can still carry NaN attenuation in either arm.
            valid = np.isfinite(mu).all(axis=-1)
            vacuum_mean = np.broadcast_to(fraction.sum(1)[:, None], actual.shape)
            np.testing.assert_array_equal(actual[valid], vacuum_mean[valid])
        return actual

    monkeypatch.setattr(native, "spectrum_host_piece_mean_transmission", record_mean)
    monkeypatch.setattr(_policy, "_BATCH_LAYERED_ESCAPE", batched)
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    segments = _segments(count=768)
    crossing = segments["r_mid"][:96]
    if "layers" in geometry:
        crossing[:, 2] = LAYERS[1][0]
    else:
        crossing[:, 0] = crossing[:, 2] * np.tan(GROOVE.tilt_polar_rad)
    if vacuum:
        _transparent(monkeypatch)
    grid = np.arange(500.0, 4000.0, 8.0)

    def score():
        compact = _row_compaction.row_compaction_override() if batched else nullcontext()
        with pruning.escape_pruning_override(0.99, route="cxr-incoherent"), compact:
            return mc_cxr_spectrum(
                segments, grid, crystal="hopg", hkl_list=HKLS, B_ang2=0.8, **geometry
            )

    expected = score()
    expected_rows = rows.copy()
    rows.clear()
    assert calls == 0
    with _ferrite_cxr_transmission_override():
        actual = score()

    assert calls > 0
    assert expected_rows and any(row.size > 0 for row in expected_rows)
    for actual_row, expected_row in zip(rows, expected_rows, strict=True):
        np.testing.assert_array_equal(actual_row, expected_row)
    assert np.any(expected > 0.0)
    np.testing.assert_array_equal(actual == 0, expected == 0)
    # Both arms use the same route, so tolerate only accumulated roundoff.
    np.testing.assert_allclose(actual, expected, rtol=16 * _TOL, atol=0)
    dispatched = calls
    np.testing.assert_array_equal(score(), expected)
    assert calls == dispatched
