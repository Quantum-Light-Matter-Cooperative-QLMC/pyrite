"""Independent chord, identity and replay checks for assembly flights."""

import json

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    SubstanceRef,
    prepare_photon_geometry,
)
from pyrite.materials import CATALOG
from pyrite.montecarlo.transport import photon_navigation as nav
from tests.campaign.test_mesh_navigation import _ring, _snapshot
from tests.campaign.test_stl import _TETRA
from tests.montecarlo.transport.test_photon_histories import _assert_closed, _beam, _track


def _plate(z=0):
    hole = Cylinder(1, 4)
    return Placement(
        "plate",
        CSG("difference", Box((6, 6, 2)), hole),
        PlanarPose((0, 0, z)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )


def test_repeated_visits_spend_one_depth(monkeypatch):
    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    # x from -4 through [-3,-1] and [1,3] mm. One inverse mm.
    monkeypatch.setattr(
        nav, "_coefficients", lambda comp, energy: np.tile([1e-7, 0, 0, 0, 0], (len(energy), 1))
    )
    draws = np.column_stack((-np.expm1(-np.array([1.0, 3.0, 5.0])), np.zeros(3)))
    rays = _beam(3, 1e4, (-4e7, 0, 0), (1, 0, 0))
    hit = geom.first_interactions(*rays[:3], draws)
    np.testing.assert_array_equal(hit["layer"], [0, 0, -1])
    np.testing.assert_allclose(hit["distance_ang"], [2e7, 6e7, np.inf], rtol=1e-14)
    assert geom.paths == ("/plate",)


def test_mesh_and_boolean_history_replay(tmp_path):
    snapshot = _snapshot(tmp_path, _TETRA)
    assembly = Assembly((_plate(6),))
    geom = prepare_photon_geometry(assembly, catalog=CATALOG, stl=snapshot)
    assert geom.paths == ("/plate", "/part/1")
    copy = prepare_photon_geometry(
        Assembly.from_manifest(json.loads(json.dumps(assembly.to_manifest()))),
        catalog=CATALOG,
        stl=json.loads(json.dumps(snapshot)),
    )
    assert geom.digest == copy.digest
    rays = _beam(12, 5000, (0.2e7, 0.2e7, -1e7))
    rays[0][6:, 0] = 2e7
    result = _track(rays, geom)
    _assert_closed(result)
    assert set(result.interactions["layer"]) == {0, 1}
    again = _track(rays, copy)
    for name in ("ledger", "interactions", "exits", "charged"):
        for key, values in getattr(result, name).items():
            np.testing.assert_array_equal(values, getattr(again, name)[key])
    with pytest.raises(ValueError, match="CPU"):
        _track(rays, geom, backend="cuda")


def test_refuse_unsupported_geometry(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        prepare_photon_geometry(
            Assembly((_plate(),)), catalog=CATALOG, stl=_snapshot(tmp_path, _TETRA)
        )


def test_hexagonal_bore_line_escape(tmp_path):
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces, box_field_average
    from pyrite.montecarlo.spectrum.segment_escape import piece_mean_transmission

    # Two walls have constant total length sqrt(3) mm in the central band.
    geom = prepare_photon_geometry(catalog=CATALOG, stl=_snapshot(tmp_path, _ring(6)))
    field = box_field_average(
        geom,
        [[-0.25e7, -3e7, 0]],
        [[0.25e7, -3e7, 0]],
        [0, 1, 0],
        [[0]],
        [[0]],
        [[2e-7]],
        [[1e-7]],
    )
    # STL vertices were rounded to binary32.
    np.testing.assert_allclose(field, [[np.exp(-(1 + 1j) * np.sqrt(3))]], rtol=2e-7)
    _, fraction, lo, hi = box_escape_pieces(
        [[-0.25e7, -3e7, 0]], [[0.25e7, -3e7, 0]], [0, 1, 0], geom._escape_solids("CXR")
    )
    intensity = piece_mean_transmission(fraction[None], lo[None], hi[None], np.array([[[2e-7]]]))
    np.testing.assert_allclose(intensity, [[np.exp(-2 * np.sqrt(3))]], rtol=2e-7)
    visits = list(geom._volumes[0].visits_mm((0.25, -3, 0), (0, 1, 0)))
    assert len(visits) == 2
    np.testing.assert_allclose([float(b - a) for a, b in visits], np.sqrt(3) / 2, rtol=1e-7)


def test_prepared_stack_matches_legacy_and_refuses_aperture():
    from pyrite.montecarlo.transport.photon_histories import PhotonAperture

    aluminum = SubstanceRef("medium", "aluminum")
    composition = aluminum.composition(catalog=CATALOG)
    geom = prepare_photon_geometry(
        Assembly(
            tuple(
                Placement(name, Box((4, 4, 1)), PlanarPose((0, 0, z)), aluminum, "transport")
                for name, z in (("front", 0.5), ("rear", 2.5))
            )
        ),
        catalog=CATALOG,
    )
    layers = [(0.0, 1e7, composition), (2e7, 3e7, composition)]
    rays = _beam(128, 30000, (0, 0, -1e7))
    rays[0][64:, 2] = 1.5e7
    actual = _track(rays, geom, source_time_ang=np.arange(128))
    reference = _track(rays, layers, width_ang=4e7, height_ang=4e7, source_time_ang=np.arange(128))
    _assert_closed(actual)
    assert set(actual.interactions["layer"]) == {0, 1}
    for name in ("ledger", "interactions", "charged", "exits"):
        for key, values in getattr(reference, name).items():
            got = getattr(actual, name)[key]
            if values.dtype.kind == "f":
                np.testing.assert_allclose(got, values, rtol=1e-12, atol=1e-7, equal_nan=True)
            else:
                np.testing.assert_array_equal(got, values)
    inside = PhotonAperture((0, 0, 0.5e7), (1, 0, 0), (0, 1, 0), 1e7, 1e7)
    with pytest.raises(ValueError, match="scoring surface"):
        _track(rays, geom, aperture=inside)


def test_empty_beam_misses_and_stale_stl(tmp_path):
    snapshot = _snapshot(tmp_path, _TETRA)
    geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    snapshot["geometry"]["mm_per_unit"] = 2.0
    with pytest.raises(ValueError, match="stale"):
        prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    for count in (0, 3):
        rays = _beam(count, 1e4, (2e7, 2e7, 0))
        hit = geom.first_interactions(*rays[:3], np.zeros((count, 2)))
        np.testing.assert_array_equal(hit["layer"], np.full(count, -1))
        assert np.isinf(hit["distance_ang"]).all()


def test_refuse_coupled_scene_before_first_flight():
    from pyrite.montecarlo.transport.photon_coupling import track_coupled_histories
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage
    from tests.montecarlo.transport.test_photon_coupling import HalfRadiator

    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    with pytest.raises(ValueError, match="shell materials"):
        scene_feedback_stage(geom, photon_cutoff_eV=1e3)
    with pytest.raises(ValueError, match="charged"):
        track_coupled_histories(
            *_beam(1, 1e4), geom, seed=1, photon_cutoff_eV=1e3, charged_stage=HalfRadiator()
        )


def test_aperture_through_hole_keeps_original_normalization():
    from pyrite.montecarlo.runner.photon_emission import score_photon_sources
    from pyrite.montecarlo.transport.photon_histories import PhotonAperture
    from pyrite.montecarlo.transport.photon_sources import WeightedPhotonSources

    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    rays = _beam(2, 5000, (0, 0, -2e7))
    rays[3][:] = [2.0, 3.0]
    sources = WeightedPhotonSources(*rays, np.zeros(2, int), np.arange(2))
    aperture = PhotonAperture((0, 0, 2e7), (1, 0, 0), (0, 1, 0), 1e7, 1e7)
    score = score_photon_sources(
        sources,
        geom,
        aperture,
        [4000, 6000],
        n_primaries=10,
        seed=341,
        photon_cutoff_eV=1000,
        electron_cutoff_eV=1000,
    )
    _assert_closed(score.histories)
    assert score.detected_per_primary == 0.5
    np.testing.assert_allclose(score.direct_per_primary_eV, [5 / (10 * 2000)])
    np.testing.assert_array_equal(score.redistributed_per_primary_eV, [0.0])


def test_resolved_overlap_smaller_than_legacy_contact_tolerance():
    from dataclasses import replace

    # A one-ULP intrusion of the second box must not acquire two rates.
    first = replace(_plate(), item=Box((2, 2, 2)))
    second = replace(first, key="rear", pose=PlanarPose((0, 0, np.nextafter(2.0, 0.0))))
    with pytest.raises(ValueError, match="overlap"):
        prepare_photon_geometry(Assembly((first, second)), catalog=CATALOG)


def test_charged_frame_tolerance_does_not_restrict_photon_only_preparation():
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage

    pose = PlanarPose((0, 0, 0), x_axis=(1, 0, 5e-11))
    part = Placement("foil", Box((1, 2, 3)), pose, SubstanceRef("crystal", "silicon"), "transport")
    geometry = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    assert geometry.paths == ("/foil",)
    with pytest.raises(ValueError, match="orthonormal"):
        scene_feedback_stage(geometry, photon_cutoff_eV=1e3)


def test_connected_feedback_keeps_the_bore_open():

    part = Placement(
        "slotted",
        CSG("difference", Box((2, 2, 2)), Box((1, 1, 3))),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    (body,) = geom._charged_boxes((), None, None, "cpu")
    from pyrite.montecarlo.transport._cell_boundary import first_span

    cells = np.asarray(body.cells)
    assert first_span(cells, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), False)[0] == np.inf
    assert first_span(cells, (-1e7, 0.0, 1e7), (1.0, 0.0, 0.0), False)[:2] == (0, 5e6)
    assert first_span(cells, (-5e6, 0.0, 1e7), (1.0, 0.0, 0.0), True)[:2] == (1e7, 1.5e7)
    # Shared cuts in the unpierced strip never interrupt the charged flight.
    assert first_span(cells, (-1e7, 8e6, 1e7), (1.0, 0.0, 0.0), False)[:2] == (0, 2e7)


def test_only_axial_supports_give_an_exact_local_mesh_box(tmp_path):
    from tests.campaign.test_mesh_navigation import _cube

    # Off-centre local coordinates and unequal widths catch frame swaps.
    triangles = _cube() * [1, 2, 3] + [3, -1, 2]
    geometry = prepare_photon_geometry(stl=_snapshot(tmp_path, triangles), catalog=CATALOG)
    (body,) = geometry._charged_boxes((), None, None, "cpu")
    assert body.center_ang == (3e7, -1e7, 2e7)
    assert body.half_extent_ang == (1e7, 2e7, 3e7)
    # A sheared parallelepiped still has six supporting planes.
    triangles[:, :, 0] += triangles[:, :, 2]
    geometry = prepare_photon_geometry(stl=_snapshot(tmp_path, triangles), catalog=CATALOG)
    (sheared,) = geometry._charged_boxes((), None, None, "cpu")
    # In the local envelope, x = 0 crosses only the middle 2 mm.
    np.testing.assert_allclose(sheared.span(np.zeros(3), np.array([0, 0, 1])), (2e7, 4e7))


def test_crossed_slots_keep_four_separated_feedback_boxes():
    cuts = CSG("union", Box((2, 8, 4)), Box((8, 2, 4)))
    part = Placement(
        "corners",
        CSG("difference", Box((6, 6, 2)), cuts),
        PlanarPose((4, 5, 6)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    boxes, owners = geom._charged_layout((), None, None, "cpu")
    assert owners == (0, 0, 0, 0)
    assert {b.center_ang for b in boxes} == {
        (x * 1e7, y * 1e7, 6e7) for x in (2, 6) for y in (3, 7)
    }
    assert all(b.half_extent_ang == (1e7,) * 3 for b in boxes)


def test_unresolved_feedback_slot_stays_unsupported():
    part = Placement(
        "thin",
        CSG("difference", Box((2, 2, 2)), Box((2**-48, 3, 3))),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    with pytest.raises(ValueError, match="nonrectangular"):
        geom._charged_layout((), None, None, "cpu")


def test_many_transverse_slots_share_grid_cuts():
    """63 cuts leave 64 physical bars, all with the same table owner."""
    solid = Box((127, 1, 1))
    for x in range(-62, 63, 2):
        solid = CSG("difference", solid, Box((1, 2, 2)), right_pose=PlanarPose((x, 0, 0)))
    part = Placement(
        "comb", solid, PlanarPose((0, 0, 0)), SubstanceRef("medium", "aluminum"), "transport"
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    boxes, owners = geom._charged_layout((), None, None, "cpu")
    assert owners == (0,) * 64
    assert [b.center_ang[0] for b in boxes] == [x * 1e7 for x in range(-63, 64, 2)]
    assert all(b.half_extent_ang == (5e6,) * 3 for b in boxes)


def test_rotated_crossed_slots_feedback():
    cuts = CSG("union", Box((2, 8, 4)), Box((8, 2, 4)))
    pose = PlanarPose((4, 5, 6), (0.6, 0, 0.8), (0.8, 0, -0.6))
    part = Placement(
        "corners",
        CSG("difference", Box((6, 6, 2)), cuts),
        pose,
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    boxes, owners = geom._charged_layout((), None, None, "cpu")
    assert owners == (0, 0, 0, 0)
    for box, (x, y) in zip(boxes, [(-2, -2), (-2, 2), (2, -2), (2, 2)], strict=True):
        assert box.axes == (pose.x_axis, pose.y_axis, pose.normal)
        np.testing.assert_allclose(
            box.center_ang, np.array([4 + 0.8 * x, 5 + y, 6 - 0.6 * x]) * 1e7, rtol=1e-15
        )
        assert box.half_extent_ang == (1e7,) * 3


def test_many_plane_bore_keeps_direct_photon_flights(tmp_path):
    # 33 outer walls, 33 inner walls and two caps. The inner and outer
    # walls are still traversable when the line partition cannot fit.
    model = prepare_photon_geometry(stl=_snapshot(tmp_path, _ring(33)), catalog=CATALOG)
    visits = list(model._volumes[0].visits_mm((0, 0, -0.25), (0, 1, 0)))
    assert len(visits) == 1
    start, end = visits[0]
    # The inner polygon lies between its apothem and unit radius.
    assert np.cos(np.pi / 33) - np.finfo(np.float32).eps <= start <= 1
    assert end == 2 * start
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces

    solids = model._escape_solids("CXR")
    # A source inside the near wall sees its residual thickness plus the far wall.
    a, b = np.array([[0, -1.7e7, -2.5e6]]), np.array([[0, -1.3e7, -2.5e6]])
    _, weights, left, right, slopes = box_escape_pieces(a, b, (0, 1, 0), solids, emitter=0)
    np.testing.assert_allclose((weights @ (left + right) / 2), [1.5e7], rtol=1e-14)
    np.testing.assert_allclose(slopes[:, 1], -1, atol=1e-14)
    # A transverse segment crosses the inner shadow twice. Compare each
    # affine midpoint with the independent stored-coordinate ray query.
    a, b = np.array([[-2.2e7, -3e7, 0]]), np.array([[2.2e7, -3e7, 0]])
    _, weights, left, right = box_escape_pieces(a, b, (0, 1, 0), solids)
    for t, value in zip(weights.cumsum() - weights / 2, (left + right)[:, 0] / 2, strict=True):
        point = (a[0] + t * (b[0] - a[0])) / 1e7
        spans = model._volumes[0].visits_mm(point, (0, 1, 0))
        assert value == pytest.approx(sum(float(y - x) * 1e7 for x, y in spans), abs=1e-6, rel=0)


def _planar_plate():
    plate = Placement(
        "plate",
        Box((5, 4, 2)),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    return prepare_photon_geometry(Assembly((plate,)), catalog=CATALOG)


def test_device_assembly_refuses_unsupported_inputs_before_device_access():
    geom = _planar_plate()
    rays = _beam(2, 30000)
    for options, reason in (
        (dict(photon_cutoff_eV=500), "cutoff"),
        (dict(relaxation=lambda _: None), "canonical"),
        (dict(cuda_batch_size=0), "positive"),
    ):
        with pytest.raises(ValueError, match=reason):
            _track(rays, geom, backend="cuda", **options)
    rays[3][0] = 0.5
    with pytest.raises(ValueError, match="unit"):
        _track(rays, geom, backend="cuda")
    rays[3][0] = 1
    rays[4][1] = 0
    rays[5][1] = 1
    with pytest.raises(ValueError, match="one source"):
        _track(rays, geom, backend="cuda")


@pytest.mark.slow
@pytest.mark.parametrize("cap", [1, 1000])
def test_device_assembly_replay_and_source_labels(cap):
    from checks.photon_cuda.benchmark import _compare_histories
    from pyrite._backend import BackendUnavailableError, select_cupy_backend

    try:
        select_cupy_backend()
    except BackendUnavailableError as error:
        pytest.skip(str(error))
    geom = _planar_plate()
    rays = _beam(89, 30000, (0, -4e7, 0), (0, 1, 0))
    rays[4][:] = 3 * rays[4][::-1] + 9
    options = dict(
        max_generations=cap, source_kind=rays[4] % 3, stream_key=rays[4].astype(np.uint64)
    )
    expected = _track(rays, geom, **options)
    for size in (23, 128):
        actual = _track(rays, geom, backend="cuda", cuda_batch_size=size, **options)
        _compare_histories(expected, actual, stack_energy_eV=30000)


def test_device_assembly_oom_retries_original_roots(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.transport import _resident_dispatch as dispatch

    device = SimpleNamespace(total_memory_bytes=8 << 30)
    runtime = SimpleNamespace(memGetInfo=lambda: (4 << 30, 8 << 30))
    attempts, releases = [], []
    backend = SimpleNamespace(
        xp=SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)),
        device=device,
        is_oom_error=lambda exc: isinstance(exc, MemoryError),
        release_memory=lambda: releases.append(1),
    )

    def run(xp, model, compositions, source, aperture, generations):
        attempts.append(source[0].tolist())
        if source[0].size > 2:
            raise MemoryError
        return source[0].tolist()

    monkeypatch.setattr(dispatch, "resident_queue", run)
    result = list(dispatch._pieces(backend, None, (), (np.arange(5),), None, 5, 100, 1000))
    assert releases == [1]
    assert attempts == [[0, 1, 2, 3, 4], [0, 1], [2, 3], [4]]
    assert result == [(0, [0, 1]), (2, [2, 3]), (4, [4])]


def test_prepared_queue_backend_selection(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from pyrite import _backend
    from pyrite.montecarlo.transport import _resident_dispatch as dispatch

    geom = _planar_plate()
    monkeypatch.setattr(_backend, "BACKEND", SimpleNamespace(name="rocm"))
    called = []

    def run(*args, **options):
        called.append(len(args[2][2]))
        return "resident"

    monkeypatch.setattr(dispatch, "track_assembly", run)
    caplog.set_level(logging.INFO)
    n = dispatch.AUTO_MIN_PHOTONS
    assert _track(_beam(n, 30000), geom) == "resident"

    assert _track(_beam(1, 30000), geom, backend="cuda") == "resident"
    assert called == [n, 1]
    for options in ({}, {"backend": "cpu"}, {"backend": "auto"}):
        _assert_closed(_track(_beam(2, 30000), geom, **options))
    assert called == [n, 1]
    assert "on CPU" in caplog.text


def test_automatic_assembly_replays_only_supported_failures(monkeypatch):
    from types import SimpleNamespace

    from pyrite import _backend
    from pyrite.montecarlo.transport import _resident_dispatch as dispatch
    from pyrite.montecarlo.transport._assembly_intervals import UnresolvedPlaneError

    monkeypatch.setattr(_backend, "BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(dispatch, "AUTO_MIN_PHOTONS", 1)
    geom = _planar_plate()
    rays = _beam(2, 30000)
    expected = _track(rays, geom, backend="cpu")
    for error in (UnresolvedPlaneError("plane"), _backend.BackendUnavailableError("unavailable")):

        def unavailable(exc=error):
            raise exc

        monkeypatch.setattr(dispatch, "select_cupy_backend", unavailable)
        actual = _track(rays, geom)
        for key, values in expected.ledger.items():
            np.testing.assert_array_equal(actual.ledger[key], values)
        with pytest.raises(type(error)):
            _track(rays, geom, backend="cuda")

    def broken():
        raise RuntimeError("device fault")

    monkeypatch.setattr(dispatch, "select_cupy_backend", broken)
    with pytest.raises(RuntimeError, match="device fault"):
        _track(rays, geom)
    rays[3][0] = 0.25
    _assert_closed(_track(rays, geom))


@pytest.mark.slow
def test_automatic_assembly_device_boundary(monkeypatch):
    from checks.photon_cuda.benchmark import _compare_histories
    from pyrite import _backend
    from pyrite.montecarlo.transport import _resident_dispatch as dispatch

    try:
        device = _backend.select_cupy_backend()
    except _backend.BackendUnavailableError as error:
        pytest.skip(str(error))
    monkeypatch.setattr(_backend, "BACKEND", device)
    original = dispatch.resident_queue
    sizes = []

    def record(xp, model, compositions, source, *args):
        sizes.append(len(source[0]))
        return original(xp, model, compositions, source, *args)

    monkeypatch.setattr(dispatch, "resident_queue", record)
    geom = _planar_plate()
    n = dispatch.AUTO_MIN_PHOTONS
    _assert_closed(_track(_beam(n - 1, 30000), geom))
    rays = _beam(n, 30000, (0, -4e7, 0), (0, 1, 0))
    expected = _track(rays, geom, backend="cpu")
    assert not sizes
    actual = _track(rays, geom)
    assert sum(sizes) == n
    _compare_histories(expected, actual, stack_energy_eV=30000)
