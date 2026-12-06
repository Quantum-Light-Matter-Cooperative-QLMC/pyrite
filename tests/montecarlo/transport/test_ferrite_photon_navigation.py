"""Installed-wheel qualification through the CPU photon flight caller."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest

from pyrite import _native_cpu
from pyrite.montecarlo.transport import photon_navigation as nav
from pyrite.montecarlo.transport.photon_histories import _flight, _Photon, _Queue

_SWITCH = "PYRITE_FERRITE_PHOTON_NAVIGATION"


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_PHOTON_NAVIGATION_SITE")
    module = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    compiled = import_module(module.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    for name in ("photon_clip_axes", "photon_collision_distances"):
        assert isbuiltin(getattr(module, name))
    return module


def test_default_without_wheel_and_forced_missing_wheel(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(_native_cpu, "import_module", missing)
    monkeypatch.delenv(_SWITCH, raising=False)
    args = ([[0, 0, -1]], [[0, 0, 1]], [1e5], [[0, 0]], [(0, 1, [])])
    assert np.isinf(nav.scene_first_interactions(*args)["distance_ang"][0])
    monkeypatch.setenv(_SWITCH, "1")
    with pytest.raises(RuntimeError, match="pyrite-ferrite wheel"):
        nav.scene_first_interactions(*args)


def _compare_bits(expected, actual):
    assert expected.shape == actual.shape and expected.dtype == actual.dtype
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_host_flight_across_touching_regions_and_vacuum(native, monkeypatch):
    draws = [(0.5, 0), (0.5, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0.5, 0), (0, 0), (0, 0)]
    tau = -np.log1p(-np.asarray(draws)[:, 0])[0]

    def cross_sections(element, energy):
        values = {"C": [4, 0, 0, 0, 0], "Si": [0, 4, 0, 0, 0]}[element]
        return dict(
            zip(nav.PHOTON_CHANNEL_ORDER, (np.full_like(energy, v) for v in values), strict=True)
        )

    monkeypatch.setattr(nav, "photon_cross_sections_ang2", cross_sections)
    half = (1, 1, 1)
    c = np.sqrt(0.5)
    axes = ((c, c, 0), (-c, c, 0), (0, 0, 1))
    # A vacuum layer ends at z=2. A gap separates it from the first box.
    layers = [(0, 1, [("C", tau / 4)]), (1, 2, [])]
    boxes = (
        nav.PhotonBox((0, 0, 6), axes, half, (("C", 0), ("Si", tau / 4))),
        nav.PhotonBox((0, 0, 4), axes, half, (("C", tau / 4),)),
    )
    footprint = {"width_ang": 2, "height_ang": 2}
    origins = np.array(
        [
            [0, 0, 0],
            [0, 0, 4],
            [0, 0, 5],
            [0, 0, 5],
            [1, 0, 0.5],
            [-1, 0, 0.5],
            [0, 0, 2],
            [2, 0, 4],
            [0, 0, 3.5],
        ]
    )
    directions = np.array(
        [
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, -1],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
            [c, c, 0],
        ]
    )
    active = [
        _Photon(o, d, 1e5, i, 1, np.uint64(i), 0, 0)
        for i, (o, d) in enumerate(zip(origins, directions, strict=True))
    ]

    class FixedDraw:
        def __init__(self, pair):
            self.pair = pair

        def random(self, size):
            assert size == 2
            return self.pair

    def run():
        queue = _Queue(np.arange(len(active)), 0, 0)
        return _flight(queue, active, layers, boxes, footprint, None, map(FixedDraw, draws))

    monkeypatch.delenv(_SWITCH, raising=False)
    expected, expected_mask, expected_points = run()
    expected_intervals = nav.ray_layer_intervals(
        origins[::-1], directions[::-1], layers, **footprint
    )
    expected_boxes = nav.ray_box_intervals(origins, directions, boxes)

    monkeypatch.setenv(_SWITCH, "1")
    calls = []
    for name in ("photon_clip_axes", "photon_collision_distances"):
        builtin = getattr(native, name)

        def trace(*args, kernel=builtin, label=name):
            calls.append(label)
            return kernel(*args)

        monkeypatch.setattr(native, name, trace)
    actual, mask, points = run()
    assert calls == ["photon_clip_axes"] * 3 + ["photon_collision_distances"]

    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(mask, [True, True, True, True, False, True, False, False, True])
    np.testing.assert_array_equal(actual["layer"], [3, 2, 2, 3, -1, 0, -1, -1, 3])
    np.testing.assert_array_equal(actual["element"], [0, 1, 1, 0, -1, 0, -1, -1, 0])
    np.testing.assert_array_equal(actual["channel"], [0, 1, 1, 0, -1, 0, -1, -1, 0])
    np.testing.assert_array_equal(
        actual["distance_ang"], [3, 1, 0, 0, np.inf, 0, np.inf, np.inf, 0]
    )
    _compare_bits(expected_points, points)
    for key in actual:
        _compare_bits(expected[key], actual[key])
    for want, got in (
        (
            expected_intervals,
            nav.ray_layer_intervals(origins[::-1], directions[::-1], layers, **footprint),
        ),
        (expected_boxes, nav.ray_box_intervals(origins, directions, boxes)),
    ):
        np.testing.assert_array_equal(got[1] > got[0], want[1] > want[0])
        # A zero entry can have either sign in different NumPy SIMD loops.
        for expected_edge, actual_edge in zip(want, got, strict=True):
            _compare_bits(expected_edge + 0.0, actual_edge + 0.0)


def test_optical_depth_ulp_limits_and_stable_region_order(native, monkeypatch):
    start = np.tile([1.0, 0.0, 0.0, 2.0], (6, 1))
    end = np.tile([2.0, 1.0, 1.0, np.inf], (6, 1))
    mu = np.tile([1.0, 1.0, 1.0, 0.0], (6, 1))
    tau = np.array([0, np.nextafter(1.0, 0), 1, np.nextafter(1.0, np.inf), 2, 3])
    monkeypatch.delenv(_SWITCH, raising=False)
    expected = nav._collision_distances(start, end, mu, tau)
    monkeypatch.setenv(_SWITCH, "1")
    actual = nav._collision_distances(start, end, mu, tau)
    np.testing.assert_array_equal(actual[1], [1, 1, 2, 2, 0, -1])
    for want, got in zip(expected, actual, strict=True):
        _compare_bits(want, got)


def test_corner_graze_and_half_open_oriented_faces(native, monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    # Local x is sample +y, local y is sample -x.
    box = nav.PhotonBox((0, 0, 0), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), (1, 1, 1), ())
    c = np.sqrt(0.5)
    start, end = nav.ray_box_intervals(
        [[0, -2, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0]],
        [[-c, c, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]],
        [box],
    )
    np.testing.assert_array_equal(start[:, 0], [0, 0, 0, 0])
    np.testing.assert_array_equal(end[:, 0], [0, 0, 1, 1])

    start, end = nav.ray_box_intervals(np.empty((0, 3)), np.empty((0, 3)), [box])
    assert start.shape == end.shape == (0, 1)
    with pytest.raises(ValueError, match="shapes"):
        native.photon_collision_distances(
            np.empty((1, 2)), np.empty((1, 2)), np.empty((1, 2)), np.empty(2)
        )
