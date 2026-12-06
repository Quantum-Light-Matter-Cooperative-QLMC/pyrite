"""Qualify batched Ferrite facets against the scalar compiled transport owners."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest
from numba import config, njit

from pyrite.montecarlo.groove import _first_surface_event_scalar_numba
from pyrite.montecarlo.transport.core_geometry import _groove_reentry_scalar

GEOMETRY = (100.0, 50.0, 0.5, 0.5)
OPEN = (80.0, 0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_GROOVE_SITE")
    extension = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    for kernel in (extension.groove_first_surface_batch, extension.groove_reentry_batch):
        compiled = import_module(kernel.__module__)
        assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
        if site:
            assert not config.DISABLE_JIT
            assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return extension


@njit
def surface_numba(positions, directions, geometry, transition):
    result = np.empty(len(positions))
    spacing, depth, st, ct = geometry
    for i in range(len(positions)):
        x, _, z = positions[i]
        dx, _, dz = directions[i]
        result[i] = _first_surface_event_scalar_numba(
            x, z, dx, dz, spacing, depth, st, ct, transition
        )
    return result


@njit
def reentry_numba(positions, directions, geometry, footprint):
    distances = np.empty(len(positions))
    side_exits = np.empty(len(positions), dtype=np.bool_)
    for i in range(len(positions)):
        x, y, z = positions[i]
        dx, dy, dz = directions[i]
        distances[i], side_exits[i] = _groove_reentry_scalar(
            x, y, z, dx, dy, dz, geometry, footprint
        )
    return distances, side_exits


def sampled_rays(count, geometry=GEOMETRY):
    rng = np.random.default_rng(1771)
    spacing, depth, _, _ = geometry
    positions = rng.uniform(
        [-4 * spacing, -depth, -depth], [4 * spacing, depth, 1.5 * depth], (count, 3)
    )
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return positions, directions


def assert_distances(actual, expected):
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    # The same scalar arithmetic is expected to be exact. The allowance covers
    # compiler/libm remainder roundoff on other builds, without relaxing any masks.
    np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(float).eps, atol=0)


@pytest.mark.parametrize("transition", [0, 1, 2])
def test_surface_batch_matches_compiled_geometry(native, transition):
    positions, directions = sampled_rays(2048)
    # A crest, a valley, an exactly tangent ray, and nonzero grazing components.
    positions[:7] = [
        [0, 0, 50],
        [50, 0, 51],
        [0, 0, 0],
        [25, 0, 25],
        [np.nextafter(25.0, 0.0), 0, 25],
        [-25, 0, 25],
        [25, 0, np.nextafter(50.0, np.inf)],
    ]
    directions[:7] = [
        [0, 0, -1],
        [0, 0, -1],
        [0.5, 0, 0.5],
        [0, 1, 0],
        [0.5, 0, np.nextafter(0.5, 0.0)],
        [1, 0, 0],
        [1, 0, -4e-15],
    ]
    actual = native.groove_first_surface_batch(positions, directions, GEOMETRY, transition)
    expected = surface_numba(positions, directions, GEOMETRY, transition)
    assert_distances(actual, expected)


@pytest.mark.parametrize("footprint", [None, (80.0, 150.0, 2.0)])
def test_reentry_batch_matches_compiled_geometry(native, footprint):
    positions, directions = sampled_rays(2048)
    positions[:4] = [[25, 0, 25], [75, 0, 30], [0, 0, 1], [0, 0, -2]]
    directions[:4] = [[1, 0, 0], [1, 0, 0], [0, 1, -1], [0, 0, -1]]
    packed = OPEN if footprint is None else (footprint[0], 1.0, *footprint[1:])
    actual, side = native.groove_reentry_batch(positions, directions, GEOMETRY, footprint)
    expected, expected_side = reentry_numba(positions, directions, GEOMETRY, packed)
    assert_distances(actual, expected)
    np.testing.assert_array_equal(side, expected_side)
    # An exact facet/side tie still re-enters. A zero-time side is ignored.
    assert actual[0] == 50.0
    assert not side[:2].any()
    assert bool(side[2]) == (footprint is not None)
    assert not side[3]
    assert np.isinf(actual[2:4]).all()


def test_reentry_side_strictly_preempts_the_facet(native):
    positions = np.array([[25.0, 0.0, 25.0]])
    directions = np.array([[1.0, 0.0, 0.0]])
    entry, side = native.groove_reentry_batch(positions, directions, GEOMETRY, (80, 149, 2))
    np.testing.assert_array_equal(entry, [np.inf])
    np.testing.assert_array_equal(side, [True])


def test_groove_batches_check_shape_dtype_and_finite_geometry(native):
    rays = np.zeros((3, 3))
    first_surface = native.groove_first_surface_batch
    reentry = native.groove_reentry_batch
    assert first_surface(rays[:0], rays[:0], GEOMETRY, 0).size == 0
    assert all(x.size == 0 for x in reentry(rays[:0], rays[:0], GEOMETRY, None))
    with pytest.raises(ValueError, match="matching shapes"):
        first_surface(rays, rays[:-1], GEOMETRY, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        first_surface(rays, rays.T, GEOMETRY, 0)
    with pytest.raises(TypeError):
        first_surface(rays, rays.astype(np.float32), GEOMETRY, 0)
    with pytest.raises(ValueError, match="geometry"):
        first_surface(rays, rays, (0.0, *GEOMETRY[1:]), 0)
    with pytest.raises(ValueError, match="transition"):
        first_surface(rays, rays, GEOMETRY, -1)
    with pytest.raises(ValueError, match="footprint"):
        reentry(rays, rays, GEOMETRY, (np.inf, 1.0, 2.0))
    with pytest.raises(ValueError, match="finite"):
        reentry(rays, rays + np.nan, GEOMETRY, None)
    with pytest.raises(ValueError, match="period range"):
        first_surface(rays + 1e30 * np.array([1, 0, 0]), np.ones_like(rays), GEOMETRY, 0)
