"""Analytic scene queries share the first-flight region ordering."""

import numpy as np
import pytest

from pyrite.montecarlo.transport import photon_navigation as nav


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cpu":
        return np, np.asarray
    from pyrite._backend import BackendUnavailableError, select_cupy_backend

    try:
        cp = select_cupy_backend().xp
    except BackendUnavailableError as error:
        pytest.skip(str(error))
    return cp, cp.asnumpy


def test_transitions_and_escape(backend):
    xp, host = backend
    # Box local x points down the beam, so the box spans z = [4, 6].
    box = nav.PhotonBox((0, 0, 5), ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), (1, 2, 2), ())
    layers = [(0, 1, ()), (1, 2, ())]
    nav.validate_photon_regions(layers, [box])
    origins = xp.asarray([[0.0, 0.0, z] for z in (-1, 0, 1, 2, 4, 6, 6, 1, 3, 5)])
    directions = xp.asarray([[0.0, 0.0, 1.0]] * 6 + [[0.0, 0.0, -1.0]] * 4)
    rays = nav._scene_intervals(origins, directions, layers, [box], None, None, xp=xp)
    np.testing.assert_array_equal(host(rays.locate()), [-1, 0, 1, -1, 2, -1, 2, 0, -1, 2])
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), [1, 1, 1, 2, 2, np.inf, 2, 1, 1, 1])
    np.testing.assert_array_equal(host(following), [0, 1, -1, 2, -1, -1, -1, -1, 1, -1])
    np.testing.assert_array_equal(
        host(rays.escape_path())[[0, 6, 9]], [[1, 1, 2], [1, 1, 2], [1, 1, 1]]
    )


@pytest.mark.parametrize("count", [0, 2])
def test_empty_scene(backend, count):
    xp, host = backend
    origins = xp.zeros((count, 3))
    directions = xp.zeros_like(origins)
    directions[:, 2] = 1.0
    rays = nav._scene_intervals(origins, directions, (), (), None, None, xp=xp)
    assert rays.escape_path().shape == (count, 0)
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), np.full(count, np.inf))
    np.testing.assert_array_equal(host(following), np.full(count, -1))
    np.testing.assert_array_equal(host(rays.locate()), np.full(count, -1))


def test_grazing_and_unbounded(backend):
    xp, host = backend
    origins = xp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    directions = xp.asarray([[1.0, 0.0, 0.0]] * 2)
    rays = nav._scene_intervals(origins, directions, [(0, 1, ())], (), None, None, xp=xp)
    np.testing.assert_array_equal(host(rays.locate()), [0, -1])
    np.testing.assert_array_equal(host(rays.escape_path()), [[np.inf], [0.0]])
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), [np.inf, np.inf])
    np.testing.assert_array_equal(host(following), [-1, -1])


def test_host_cylinder_and_thin_gap():
    gap = np.spacing(1.0)
    body = nav.PhotonCylinder((0, 0, 2 + 2 * gap), 1, 1, ())
    rays = nav._scene_intervals(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[0.0, 0.0, 1.0]]),
        [(0.0, 1.0, ())],
        [body],
        None,
        None,
    )
    distance, following = rays.distance_to_boundary()
    assert distance[0] == 2 * gap
    assert following[0] == 1


def test_material_entry_skips_void_and_previous_stage(backend):
    xp, host = backend
    layers = [(0, 1, (("C", 1.0),)), (1, 2, ()), (2, 3, (("Si", 1.0),))]
    rays = nav._scene_intervals(
        xp.asarray([[0.0, 0.0, 0.0]] * 3),
        xp.asarray([[0.0, 0.0, 1.0]] * 3),
        layers,
        (),
        None,
        None,
        xp=xp,
    )
    stage, distance = rays.next_material([0, 2], [-1, 0, 1])
    np.testing.assert_array_equal(host(stage), [0, 1, 0])
    np.testing.assert_array_equal(host(distance), [0, 2, 0])
