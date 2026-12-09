"""Escape-geometry specialization of the fused BremsLib kernels (#1892)."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    fp64_fused_trial,
    single_layer_paths,
)
from tests.montecarlo.spectrum.test_brem_fp64_fused_1566 import _call, _staged_table

_AUTO = {"p0_attenuation": True, "p0_depth_limit": 32.0}
#: Production ``auto`` per-element route on the #1890 stack: prepared slopes.
_ROUTES = {"fp64": {}, "auto": _AUTO, "auto_slope": {**_AUTO, "p0_coefficients": "slope"}}


def test_single_layer_paths_and_transmission_algebra_cpu():
    """Staged (min, |difference|) depths match the general form to 1e-12 (#1892)."""
    start = np.array([0.0, 3.0, 1e3, 7.0, 1e7, 2.5e-3, 5e4])[:, None]
    end = np.array([0.0, 3.0, np.nextafter(1e3, np.inf), 0.5, 9.9e6, 1e-3, 5e4 + 1e-6])[:, None]
    low, delta = single_layer_paths(np, start, end)
    np.testing.assert_array_equal(low, np.minimum(start, end))
    np.testing.assert_array_equal(delta, np.abs(end - start))
    mu = np.array([0.0, 1e-12, 1e-6, 1e-3, 2e-2, 0.5])

    def ratio(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(d > 1e-4, -np.expm1(-d) / d, 1 - 0.5 * d + d * d / 6)

    tau0, tau1 = start * mu, end * mu
    general = np.exp(-np.minimum(tau0, tau1)) * ratio(np.abs(tau1 - tau0))
    staged = np.exp(-(low * mu)) * ratio(delta * mu)
    # exp(-min) is bitwise unchanged: rounding is monotone in the path.
    np.testing.assert_array_equal(np.minimum(tau0, tau1), low * mu)
    np.testing.assert_array_equal(general == 0, staged == 0)
    np.testing.assert_allclose(staged, general, rtol=1e-12, atol=0)


def test_staged_admission_bounds_original_depths_cpu():
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _attenuation_inputs

    start = np.array([[10.0], [1.0]])
    end = np.array([[30.0], [1.0]])
    mu = np.array([[1.0, 2.0]])
    staged = single_layer_paths(np, start, end)
    with fp64_fused_trial(p0_depth_limit=32) as stats:
        active, (low, delta, _, shallow) = _attenuation_inputs(
            np, start, end, mu, mu.astype(np.float32), stats, staged
        )
    # Node depth bounds are 30 and 60 from the endpoints, not min + difference.
    assert active
    np.testing.assert_array_equal(shallow, [1, 0])
    np.testing.assert_array_equal(low, np.float32([[10.0], [1.0]]))
    np.testing.assert_array_equal(delta, np.float32([[20.0], [0.0]]))


def _fixture(cp, layers=1):
    rng = np.random.default_rng(1892)
    table = _staged_table(cp, rng)
    special = np.array([0.0, 0.0, 250.0, 250.0, 1e3, np.nextafter(1e3, np.inf), 1e7, 9.99e6])
    host_start = np.r_[special[::2], rng.uniform(0, 1000, 200)]
    host_end = np.r_[special[1::2], rng.uniform(0, 1000, 200)]
    n = host_start.size
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, n - 1)])
    start = cp.asarray(np.repeat(host_start[:, None], layers, axis=1))
    end = cp.asarray(np.repeat(host_end[:, None], layers, axis=1))
    rows = (t, cp.asarray(rng.uniform(1, 1000, n)), cp.asarray(rng.uniform(-1, 1, n)), start, end)
    host_grid = np.unique(
        np.r_[np.geomspace(10, 120000, 63), np.nextafter(1e4, 0), 1e4, np.nextafter(1e4, np.inf)]
    )
    grid = cp.asarray(host_grid)
    # Zero, tiny, shallow and deep (underflowing) attenuation nodes.
    host_mu = np.resize(np.array([0.0, 1e-12, 1e-6, 1e-3, 2e-2, 0.5]), host_grid.size)
    mu = cp.asarray(np.repeat(host_mu[None, :], layers, axis=0))
    photons = (grid, mu[0], list(mu) if layers > 1 else [])
    q = cp.where(cp.arange(grid.size) % 4 == 0, 0.0, grid)
    return table, rows, photons, q, cp.arange(n) % 2


def _score(cp, fixture, plasma, **flags):
    table, rows, photons, q, ids = fixture
    with fp64_fused_trial(min_cells=0, row_tile=128, node_split=3, **flags) as stats:
        spec = _call(cp, rows, photons, {"C": table}, plasma=plasma)
        band = _call(cp, rows, photons, {"C": table}, band=q, plasma=plasma, row_ids=lambda: ids)
    return (cp.asnumpy(spec), cp.asnumpy(band)), stats


@pytest.mark.parametrize("mode", ["auto", "fp64"])
@pytest.mark.parametrize("layers", [1, 2])
def test_gpu_production_escape_route(mode, layers, cupy_dispatch, monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused

    cp = cupy_dispatch
    table, rows, photons, q, ids = _fixture(cp, layers=layers)
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", mode)
    monkeypatch.setattr(fused, "_production_limits", lambda **_: (0, 0))
    with fused.fp64_fused_observe() as stats:
        _call(cp, rows, photons, {"C": table}, plasma=30.0)
        _call(cp, rows, photons, {"C": table}, band=q, plasma=30.0, row_ids=lambda: ids)
    geometry = "single" if layers == 1 else "general"
    assert stats["spectrum_launches"] == stats["band_launches"] == 1
    assert stats["escape_geometry"][geometry] == 2


@pytest.mark.parametrize("plasma", [0.0, 30.0])
@pytest.mark.parametrize("route", list(_ROUTES))
def test_gpu_single_layer_matches_general(plasma, route, cupy_dispatch):
    cp = cupy_dispatch
    fixture = _fixture(cp)
    base = _ROUTES[route]
    reference, _ = _score(cp, fixture, plasma, **base)
    result, stats = _score(cp, fixture, plasma, escape_specialization=True, **base)
    replay, _ = _score(cp, fixture, plasma, escape_specialization=True, **base)
    assert stats["escape_geometry"] == {"general": 0, "single": stats["launches"]}
    if route != "fp64":
        assert stats["p0_attenuation_launches"] == stats["launches"]
        assert 0 < stats["p0_attenuation_nodes"] < stats["p0_attenuation_total_nodes"]
        suffix = ":single:slope" if route == "auto_slope" else ":single"
        assert all(key.endswith(suffix) for key in stats["p0_kernel_variants"])
    # FP64: rounding of d only; auto: both inside the FP32 transmission budget.
    rtol = 1e-12 if route == "fp64" else 2e-5
    for expected, actual, again in zip(reference, result, replay, strict=True):
        np.testing.assert_array_equal(actual, again)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("zero", ["mu", "path"])
@pytest.mark.parametrize("route", list(_ROUTES))
def test_gpu_unattenuated_is_bitwise_general(zero, route, cupy_dispatch):
    cp = cupy_dispatch
    table, rows, photons, q, ids = _fixture(cp)
    if zero == "mu":
        photons = (photons[0], 0 * photons[1], [0 * m for m in photons[2]])
    else:
        rows = (*rows[:3], 0 * rows[3], 0 * rows[4])
    fixture = (table, rows, photons, q, ids)
    base = _ROUTES[route]
    reference, _ = _score(cp, fixture, 30.0, **base)
    result, stats = _score(cp, fixture, 30.0, escape_specialization=True, **base)
    assert stats["escape_geometry"] == {"general": 0, "single": stats["launches"]}
    assert stats["p0_launches"] == (stats["launches"] if route != "fp64" else 0)
    for expected, actual in zip(reference, result, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_gpu_multilayer_stays_general(cupy_dispatch):
    cp = cupy_dispatch
    fixture = _fixture(cp, layers=2)
    reference, _ = _score(cp, fixture, 30.0, **_AUTO)
    result, stats = _score(cp, fixture, 30.0, escape_specialization=True, **_AUTO)
    assert stats["escape_geometry"]["general"] == stats["launches"]
    for expected, actual in zip(reference, result, strict=True):
        np.testing.assert_array_equal(actual, expected)


def _compound_run(cp, rows, photons, q, ids, **flags):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import try_fp64_spectrum
    from tests.montecarlo.spectrum.test_brem_compound_shared_1891 import _TOPS, _staged

    rng = np.random.default_rng(18921)
    staged = {n: _staged(cp, rng, z, top) for n, z, top in zip("BN", (5, 7), _TOPS, strict=False)}

    def call(band=None, row_ids=None):
        return try_fp64_spectrum(
            [("B", 0.04), ("N", 0.05)], staged, {"B": True, "N": True}, rows=rows,
            photons=photons, options=("bremslib", 30.0, band, None, 3, None), xp=cp,
            row_ids=row_ids,
        )  # fmt: skip

    trial = {"min_cells": 0, "row_tile": 256, "node_split": 3, "compound": "shared_each"}
    with fp64_fused_trial(**trial, **flags) as stats:
        values = (cp.asnumpy(call()), cp.asnumpy(call(q, lambda: ids)))
    return values, stats


@pytest.mark.parametrize("zero_mu", [False, True])
@pytest.mark.parametrize("route", list(_ROUTES))
def test_gpu_compound_single_layer_matches_general(zero_mu, route, cupy_dispatch):
    """#1891 shared_each compound kernel on the #1892 escape geometries."""
    cp = cupy_dispatch
    rng = np.random.default_rng(1892)
    special = np.array([0.0, 0.0, 250.0, 250.0, 1e3, np.nextafter(1e3, np.inf), 1e7, 9.99e6])
    start = np.r_[special[::2], rng.uniform(0, 1000, 600)][:, None]
    end = np.r_[special[1::2], rng.uniform(0, 1000, 600)][:, None]
    n = start.shape[0]
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, n - 1)])
    rows = (t, cp.asarray(rng.uniform(1, 1000, n)), cp.asarray(rng.uniform(-1, 1, n)))
    rows = (*rows, cp.asarray(start), cp.asarray(end))
    grid = cp.asarray(np.unique(np.r_[np.geomspace(10, 120000, 61), 1e4, np.nextafter(1e4, 0)]))
    mu = cp.asarray(np.resize(np.array([0.0, 1e-12, 1e-6, 1e-3, 2e-2, 0.5]), grid.size))
    photons = (grid, 0 * mu if zero_mu else mu, [])
    q = cp.where(cp.arange(grid.size) % 4 == 0, 0.0, grid)
    ids = cp.arange(n) % 3
    base = _ROUTES[route]
    reference, general = _compound_run(cp, rows, photons, q, ids, **base)
    flags = {**base, "escape_specialization": True}
    result, stats = _compound_run(cp, rows, photons, q, ids, **flags)
    replay, _ = _compound_run(cp, rows, photons, q, ids, **flags)
    assert stats["compound_launches"] == general["compound_launches"] == stats["launches"] == 6
    assert stats["escape_geometry"]["single"] == stats["launches"]
    assert general["escape_geometry"]["general"] == general["launches"]
    if route != "fp64" and not zero_mu:
        assert stats["p0_attenuation_nodes"] == general["p0_attenuation_nodes"]
        assert 0 < stats["p0_attenuation_nodes"] < stats["p0_attenuation_total_nodes"]
    # FP64: rounding of d only; auto: inside the FP32 transmission budget (#1634).
    rtol = 1e-12 if route == "fp64" else 2e-5
    for expected, actual, again in zip(reference, result, replay, strict=True):
        np.testing.assert_array_equal(actual, again)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        if zero_mu:
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0)
