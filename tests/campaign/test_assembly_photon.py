"""Match a production photon observation to an explicit filter assembly."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import pyrite as pr
from pyrite.campaign.lowering import build_case
from pyrite.checkpoints import _checkpoint_store as store
from pyrite.config import FixedSampling, RadiationNumerics
from pyrite.detectors import EnergyBins, PlanarDetector, PlanarPose
from pyrite.geometry import CSG, Assembly, Box, Placement, Slab, SubstanceRef
from pyrite.montecarlo.runner import case_tables, photon_aperture
from pyrite.results.store import store_result
from tests.montecarlo.cascades.test_coupled_radiative_runner import (
    synthetic_si_tables as synthetic_si_tables,
)
from tests.montecarlo.transport.test_photon_production import _controlled_payload


def test_scalar_box_matches_array_planes():
    from pyrite.campaign.assembly_photons import _aligned_box_interval
    from pyrite.montecarlo.transport.photon_navigation import _clip_axes

    bounds = ((0, -1.0, 0.5), (1, -2.0, 3.0), (2, 0.0, 1.0))
    rng = np.random.default_rng(2112)
    p = rng.uniform(-3, 3, (512, 3))
    d = rng.normal(size=p.shape)
    for i, lo, hi in bounds:
        for j, x in enumerate((lo, np.nextafter(lo, -np.inf), hi, np.nextafter(hi, lo))):
            k = 4 * i + j
            p[k] = (0, 0, 0.5)
            p[k, i] = x
            d[k] = 0.0
            d[k, i] = -0.0
            d[k, (i + 1) % 3] = 1.0
    expected = np.column_stack(_clip_axes(p, d, bounds, 1))
    actual = [_aligned_box_interval(bounds, x, v) for x, v in zip(p, d, strict=True)]
    np.testing.assert_array_equal(actual, expected)


def _assembly(z):
    plate = Box((1, 1, 0.01))
    silicon = SubstanceRef("crystal", "silicon")
    return Assembly(
        tuple(
            Placement(key, plate, PlanarPose((0, 0, height)), substance=silicon, role="filter")
            for key, height in (("first", 2), ("last", z))
        )
    )


def _round_filter(z):
    from pyrite.geometry import Cylinder

    first, last = _assembly(z).placements
    return Assembly((first, replace(last, item=Cylinder(0.5, 0.01))))


def _round_intersection(z):
    from pyrite.geometry import Cylinder

    first, last = _round_filter(z).placements
    shape = CSG("intersection", Cylinder(0.5, 0.02), Cylinder(1, 0.01))
    return Assembly((first, replace(last, item=shape)))


def _cropped(z):
    first, last = _assembly(z).placements
    # [-1, 0.5] intersect [-0.5, 1] along local x.
    blank = Box((1.5, 1, 0.01))
    crop = CSG(
        "intersection",
        blank,
        blank,
        left_pose=PlanarPose((-0.25, 0, 0)),
        right_pose=PlanarPose((0.25, 0, 0)),
    )
    return Assembly((replace(first, item=crop), last))


def _joined(z):
    first, last = _assembly(z).placements
    half = Box((0.5, 1, 0.01))
    plate = CSG(
        "union",
        half,
        half,
        left_pose=PlanarPose((-0.25, 0, 0)),
        right_pose=PlanarPose((0.25, 0, 0)),
    )
    return Assembly((replace(first, item=plate), last))


def _trimmed(z):
    first, last = _assembly(z).placements
    plate = CSG(
        "difference",
        Box((1.5, 1, 0.01)),
        Box((0.5, 2, 1)),
        left_pose=PlanarPose((0.25, 0, 0)),
        right_pose=PlanarPose((0.75, 0, 0)),
    )
    return Assembly((replace(first, item=plate), last))


def test_rotated_intersection_filter():
    first = _assembly(5).placements[0]
    # In the local frame the overlap is [0, 2] x [-1, 2] x [-2, 1].
    shape = CSG("intersection", Box((4, 4, 4)), Box((4, 4, 4)), right_pose=PlanarPose((2, 1, -1)))
    pose = PlanarPose((1, 2, 5), x_axis=(0, 1, 0))
    part = replace(first, item=shape, pose=pose)
    assembly = Assembly((part,))
    expected = replace(first, item=Box((2, 3, 3)), pose=PlanarPose((0.5, 3, 4.5), x_axis=(0, 1, 0)))
    assert assembly.filter_issues() == {}
    assert assembly.to_filters() == Assembly((expected,)).to_filters()
    for start, direction in [(0, 1), (9, -1)]:
        spans = assembly.trace((0.5, 3, start), (0, 0, direction))
        assert spans[-1].paths == ("/first",) and spans[-1].length_mm == 3
    for child in (PlanarPose((4, 0, 0)), PlanarPose((0, 0, 0), x_axis=(0, 1, 0))):
        invalid = Assembly((replace(part, item=replace(shape, right_pose=child)),))
        assert "/first" in invalid.filter_issues()
        with pytest.raises(ValueError, match="/first"):
            invalid.to_filters()


@pytest.fixture
def scene(monkeypatch, synthetic_si_tables):
    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: {"bremslib:Si": "0" * 64})
    monkeypatch.setattr(photon_aperture, "case_table_markers", case_tables.case_table_markers)
    return pr.Scene(
        pr.Beam(energy_keV=40, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        Slab("silicon", thickness_ang=100, tilt_deg=5, width=None, height=None),
        PlanarDetector(PlanarPose((0, 0, 10)), size_mm=(1, 1)),
        filters=_assembly(5).to_filters(),
        physics=pr.Physics(
            elastic_model="mott",
            inelastic_model="continuous",
            straggling=False,
            atomic_electron_deflection="none",
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
            photon_transport=pr.PhotonTransport((1000, 3000, 10000), n_samples=32),
        ),
        numerics=pr.Numerics(
            sampling=FixedSampling(cxr_histories=4, brem_histories=3),
            radiation=RadiationNumerics(
                energy_bins=EnergyBins(
                    cxr=np.array([1500.0, 2000.0]), brem=np.array([5000.0, 10000.0])
                )
            ),
        ),
    )


def _checkpoint_record(scene, case, monkeypatch, tmp_path):
    selected = SimpleNamespace(case=case, config=scene.physics.photon_transport)
    payload = _controlled_payload(selected, monkeypatch)
    results = {}
    output = dict(
        E_grid=np.array([1500.0, 2000.0]),
        spec=np.ones(2),
        brem=np.zeros(2),
        eta=1.0,
        photon_aperture=payload,
    )
    store_result(results, case, output)
    store.save("fixture", tmp_path, results)
    record = store.load("fixture", tmp_path)[case.name][case.E0_keV]
    return record


def test_photon_checkpoint_box_selection(scene, monkeypatch, tmp_path):
    parts = Assembly.from_manifest(_assembly(5).to_manifest())
    report = parts.inspect_photon_scene(scene)
    assert report.backend == "cpu" and not report.charged_feedback
    assert report.paths == ("/first", "/last")
    case = build_case(scene)
    record = _checkpoint_record(scene, case, monkeypatch, tmp_path)
    assert np.linalg.norm(report.saved_box("/last", record)["center_ang"]) == pytest.approx(5e7)
    assert np.linalg.norm(report.saved_box("/first", record)["center_ang"]) == pytest.approx(2e7)
    with pytest.raises(KeyError):
        report.saved_box("/missing", record)
    moved = _assembly(6)
    other = moved.inspect_photon_scene(replace(scene, filters=moved.to_filters()))
    with pytest.raises(ValueError, match="does not match"):
        other.saved_box("/last", record)


def test_refuse_mismatched_filters_and_disabled_transport(scene):
    with pytest.raises(ValueError, match="paths"):
        _assembly(6).inspect_photon_scene(scene)
    with pytest.raises(ValueError, match="enabled photon"):
        _assembly(5).inspect_photon_scene(replace(scene, physics=pr.Physics()))


def test_charged_feedback_resources_and_refusal(scene):
    enabled = replace(
        scene.physics.photon_transport, charged_feedback=True, electron_cutoff_eV=5000.0
    )
    physics = replace(scene.physics, photon_transport=enabled)
    with pytest.raises(ValueError, match="shell-soft-hard"):
        _assembly(5).inspect_photon_scene(replace(scene, physics=physics))
    physics = replace(
        physics, elastic_model="elsepa", inelastic_model="shell-soft-hard", inelastic_cutoff_eV=50.0
    )
    report = _assembly(5).inspect_photon_scene(replace(scene, physics=physics))
    assert report.backend == "cpu" and report.charged_feedback


@pytest.mark.slow
@pytest.mark.parametrize(
    "route",
    [
        "filters",
        "assembly",
        "step",
        "step-assembly",
        "crop",
        "join",
        "trim",
        "rod",
        "rim",
        "stl",
        "notch",
        "curve",
        "triangles",
    ],
    ids=[
        "False",
        "assembly",
        "True",
        "step-assembly",
        "crop",
        "join",
        "trim",
        "rod",
        "rim",
        "stl",
        "notch",
        "curve",
        "triangles",
    ],
)
def test_primary_filter_admission(scene, monkeypatch, route, tmp_path):
    from pyrite.config import KernelTuning
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from pyrite.xsgen.bremslib import tables
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(
        synthetic_bremslib_arrays(t1_MeV=np.array([0.0009, 0.005, 0.01, 0.05, 0.1])),
        atomic_number=14,
        key="bremslib/Si",
        digest="0" * 64,
    )
    monkeypatch.setattr(tables, "load_bremsstrahlung_tables", lambda *a, **kw: {"Si": table})

    selection = replace(scene.physics.photon_transport, charged_feedback=True, primary_reentry=True)
    physics = replace(
        scene.physics,
        photon_transport=selection,
        elastic_model="elsepa",
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        secondary_threshold_eV=1000.0,
    )
    numerics = replace(
        scene.numerics,
        sampling=FixedSampling(cxr_histories=4, brem_histories=4),
        execution=KernelTuning(transport_core="per-electron"),
    )
    enabled = replace(scene, physics=physics, numerics=numerics)
    builds = {"crop": _cropped, "join": _joined, "trim": _trimmed}
    if route == "stl":
        from pyrite.campaign.cad import (
            binding_template,
            freeze_inspection,
            inspect_stl_part,
            stl_filter_assembly,
        )
        from pyrite.materials import CATALOG
        from tests.campaign.test_mesh_navigation import _cube
        from tests.campaign.test_stl import _binary

        path = tmp_path / "foil.stl"
        path.write_bytes(_binary(_cube() * [100, 100, 1]))
        data = inspect_stl_part(path, mm_per_unit=0.005)
        data["nodes"]["/1"]["lab_mm"][2][3] = 2
        bindings = binding_template(data)
        bindings["assignments"]["/1"] = dict(
            path="/first", role="filter", substance=dict(kind="crystal", key="silicon")
        )
        reviewed = freeze_inspection(data, bindings, catalog=CATALOG)
        first = stl_filter_assembly(reviewed, catalog=CATALOG, as_boxes=True)
        assembly = Assembly((*first.placements, _assembly(5).placements[1]))
        assert assembly.digest() == _assembly(5).digest()
        enabled = replace(enabled, filters=(), assembly=assembly)
    if route in builds:
        enabled = replace(enabled, filters=(), assembly=builds[route](5))
    if route == "triangles":
        from pyrite.campaign.assembly import TriangleShell
        from tests.campaign.test_mesh_navigation import _cube

        first, last = _assembly(5).placements
        vertices = _cube() * [0.5, 0.5, 0.005]
        vertices[:, :, 0] += vertices[:, :, 2]
        shell = TriangleShell(vertices.tolist())
        assembly = Assembly((replace(first, item=shell), last))
        enabled = replace(
            enabled, filters=(), assembly=Assembly.from_manifest(assembly.to_manifest())
        )
    if route in ("notch", "curve"):
        from pyrite.geometry import Cylinder

        first, last = _assembly(5).placements
        shape = CSG(
            "difference",
            first.item,
            Cylinder(0.125, 1) if route == "curve" else Box((0.25, 0.25, 1)),
            right_pose=PlanarPose((0.25, 0, 0)),
        )
        enabled = replace(
            enabled, filters=(), assembly=Assembly((replace(first, item=shape), last))
        )
    if route in ("rod", "rim"):
        from pyrite.geometry import Cylinder

        first, last = _assembly(5).placements
        offset = 0.45 if route == "rim" else 0.0
        first = replace(
            first,
            item=Cylinder(0.5, 0.01),
            pose=PlanarPose((offset, offset, 2), normal=(0.6, 0, 0.8), x_axis=(0.8, 0, -0.6)),
        )
        enabled = replace(enabled, filters=(), assembly=Assembly((first, last)))
    if route == "assembly":
        enabled = replace(enabled, filters=(), assembly=_assembly(5))
    if route == "step-assembly":
        enabled = replace(enabled, filters=(), assembly=_step_assembly(tmp_path))
    if route == "step":
        enabled = replace(enabled, filters=_step_assembly(tmp_path).to_filters())
    case = build_case(enabled)
    identity = case["photon_transport"]["identity"]["charged_feedback"]
    assert identity["primary_reentry"] == "cpu-continuum-visits-v1"
    assert identity["box_materials"] == ["silicon", "silicon"]
    with pytest.raises(ValueError, match="CPU per-electron"):
        build_case(replace(scene, physics=physics))
    tp = runner._transport_case(case, transport_core="per-electron")
    rows = tp["segs"]["primary_visits"]["segments"]
    if route == "rim":
        assert 1 not in rows["layer"] and 2 in rows["layer"]
    else:
        assert 1 in rows["layer"]
    score = photon_aperture.score_photon_aperture(case, tp)
    assert score["metadata"]["n_primaries"] == 4
    if enabled.assembly is not None:
        saved = Assembly.from_manifest(score["metadata"]["provenance"]["assembly"])
        assert saved.digest() == enabled.assembly.digest()


def _step_assembly(tmp_path):
    import json
    import os
    from pathlib import Path

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_step,
        step_filter_assembly,
    )
    from pyrite.materials.catalog import load_material_catalog

    if not (converter := os.getenv("PYRITE_TEST_STEP_XDE")):
        pytest.skip("requires optional STEP converter")
    # Centre the first instance on the beam. Keep the rotated second instance.
    source = Path(__file__).parents[1] / "data/two_instances.step"
    step = tmp_path / "filters.step"
    step.write_text(
        source.read_text().replace(
            "#16 = CARTESIAN_POINT('',(0.,0.,1.));", "#16 = CARTESIAN_POINT('',(-1.,-1.5,1.));"
        )
    )
    data = inspect_step(step, converter=converter, chord_mm=0.01, angle_rad=0.1)
    catalog = load_material_catalog()
    review = binding_template(data)
    for key in review["assignments"]:
        review["assignments"][key] = dict(
            path="/fixture" + key, role="filter", substance=dict(kind="crystal", key="silicon")
        )
    prepared = step_filter_assembly(
        freeze_inspection(data, review, catalog=catalog), catalog=catalog
    )
    # The worker receives ordinary analytic geometry only.
    return Assembly.from_manifest(json.loads(json.dumps(prepared.to_manifest())))


@pytest.mark.parametrize(
    "build", [_assembly, _cropped, _joined, _trimmed, _round_filter, _round_intersection]
)
def test_scene_assembly_persists_through_photon_checkpoint(scene, monkeypatch, tmp_path, build):
    import pickle

    from pyrite.montecarlo.runner.photon_aperture import prepare_photon_case
    from pyrite.results.aperture import aperture_from_record

    parts = build(5)
    with pytest.raises(ValueError, match="filters"):
        replace(scene, assembly=parts)
    bound = replace(scene, filters=(), assembly=parts)
    assert pickle.loads(pickle.dumps(bound)).assembly == parts
    if build in (_round_filter, _round_intersection):
        with pytest.raises(ValueError, match="/last"):
            _ = bound.filter_plates
    else:
        assert bound.filter_plates == scene.filter_plates
    legacy = build_case(scene)
    case = build_case(bound)
    assert (
        legacy.photon_transport["source_identity_digest"]
        == case.photon_transport["source_identity_digest"]
    )
    assert "assembly" not in legacy.photon_transport["identity"]
    if build is not _assembly:
        plain = build_case(replace(bound, assembly=_assembly(5)))
        assert (
            plain.photon_transport["observation_identity_digest"]
            != case.photon_transport["observation_identity_digest"]
        )
    report = parts.inspect_photon_scene(bound)
    selected = SimpleNamespace(case=case, config=scene.physics.photon_transport)
    payload = _controlled_payload(selected, monkeypatch)
    results = {}
    store_result(
        results,
        case,
        dict(
            E_grid=np.array([1500.0, 2000.0]),
            spec=np.ones(2),
            brem=np.zeros(2),
            eta=1.0,
            photon_aperture=payload,
        ),
    )
    store.save("bound", tmp_path, results)
    record = store.load("bound", tmp_path)[case.name][case.E0_keV]
    tally = aperture_from_record(record)
    restored = Assembly.from_manifest(tally.provenance["assembly"])
    assert restored.digest() == parts.digest()
    assert tuple(restored.occurrences()) == report.paths
    saved = report.saved_box("/last", record)
    assert np.linalg.norm(saved["center_ang"]) == pytest.approx(5e7)
    if build in (_round_filter, _round_intersection):
        assert saved["radius_ang"] == 5e6 and saved["half_length_ang"] == 5e4
        assert "frame" in saved and "half_extent_ang" not in saved
    case.photon_transport["identity"]["assembly"] = _assembly(6).to_manifest()
    with pytest.raises(ValueError, match="identity"):
        prepare_photon_case(case)


def test_scene_assembly_identity_ignores_labels_but_pins_paths(scene):
    parts = _assembly(5)
    first, last = parts.placements

    def digest(front):
        assembly = Assembly((Placement("mount", Assembly((front, last))),))
        bound = replace(scene, filters=(), assembly=assembly)
        return build_case(bound).photon_transport["observation_identity_digest"]

    assert digest(first) == digest(replace(first, label="display"))
    assert digest(first) != digest(replace(first, key="moved"))
    with pytest.raises(ValueError, match="filter"):
        digest(replace(first, role="transport"))


def test_nested_intersection_filter_resolution():
    first = _assembly(5).placements[0]

    def lower(item):
        return Assembly((replace(first, item=item),)).to_filters()

    nested = CSG("intersection", Box((3, 1, 1)), Box((2, 1, 1)), right_pose=PlanarPose((0.5, 0, 0)))
    clipped = CSG("intersection", nested, Box((4, 4, 4)), left_pose=PlanarPose((-0.5, 0, 0)))
    assert lower(clipped) == lower(Box((2, 1, 1)))
    # A nonzero subnormal half-width can still round to the wrong face.
    tiny = Box((3 * float.fromhex("0x1p-1074"), 1, 1))
    with pytest.raises(ValueError, match="unrepresentable"):
        lower(CSG("intersection", tiny, tiny))
    big = Box((2, 1, 1))
    with pytest.raises(ValueError, match="unrepresentable"):
        lower(CSG("intersection", big, big, right_pose=PlanarPose((2.0**-55, 0, 0))))


def test_rectangular_filter_refuses_voids_and_partial_faces():
    first = _assembly(5).placements[0]
    cube = Box((1, 1, 1))
    for shape in (
        CSG("union", cube, cube, right_pose=PlanarPose((1, 0.25, 0))),
        CSG("union", cube, cube, right_pose=PlanarPose((np.nextafter(1.0, 2.0), 0, 0))),
        CSG("difference", cube, Box((0.25, 2, 2))),
        CSG("difference", cube, cube, right_pose=PlanarPose((0.25, 0.25, 0))),
        CSG("difference", cube, cube),
    ):
        with pytest.raises(ValueError, match="/first"):
            Assembly((replace(first, item=shape),)).to_filters()


def test_scene_round_filter_replay(scene):
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from pyrite.montecarlo.transport.photon_navigation import ray_box_intervals

    bound = replace(scene, filters=(), assembly=_round_filter(5))
    case = build_case(bound)
    context = photon_aperture.prepare_photon_case(case)
    rod = context["boxes"][1]
    # Transform lab rays separately. The second crosses only the bounding square.
    rotation = sample_to_lab_R(np.deg2rad(5), 0.0)
    origins = np.array([[0, 0, 0], [0.4, 0.4, 0]]) @ rotation * 1e7
    directions = np.array([[0, 0, 1]] * 2) @ rotation
    lo, hi = ray_box_intervals(origins, directions, [rod])
    np.testing.assert_allclose(np.maximum(hi - lo, 0).ravel(), [1e5, 0], atol=1e-7, rtol=0)
    case.photon_transport["identity"]["boxes"][1]["radius_ang"] *= 0.9
    with pytest.raises(ValueError, match="identity"):
        photon_aperture.prepare_photon_case(case)


def test_round_filter_simulate_pixel_chords(scene, monkeypatch):
    from pyrite import api
    from pyrite.detectors import PixelGrid

    def directional(request, case, tables, directions):
        spectrum = np.ones((len(directions), 2))
        return dict(
            E_grid=np.array([1500.0, 2000.0]),
            E_grid_brem=np.array([5000.0, 10000.0]),
            spec_by_direction=spectrum,
            spec_characteristic_by_direction=spectrum,
            brem_wide_by_direction=spectrum,
        )

    monkeypatch.setattr(api, "_execute_planar", directional)
    detector = PlanarDetector(scene.detector.pose, pixels=PixelGrid((3, 3), (0.8, 0.8)))
    bound = replace(scene, detector=detector, filters=(), assembly=_round_filter(5))
    result = pr.simulate(bound)
    assert result.provenance["observation"]["filters"][1]["shape"] == "cylinder"
    paths = result.spatial.ray_map.path_length_mm[:, :, 1]
    assert paths[1, 1] == pytest.approx(0.01)
    assert paths[0, 1] == pytest.approx(0.01 * np.hypot(1, 0.08))
    assert paths[0, 0] == 0
    square = pr.simulate(replace(bound, assembly=_assembly(5)))
    assert square.spatial.ray_map.path_length_mm[0, 0, 1] > 0
    assert (
        result.provenance["observation_identity_digest"]
        != square.provenance["observation_identity_digest"]
    )


def test_round_filter_refusals(scene, monkeypatch):
    first, last = _round_intersection(5).placements
    hollow = replace(last, item=CSG("difference", last.item.right, last.item.left))
    hollow_scene = replace(scene, filters=(), assembly=Assembly((first, hollow)))
    with pytest.raises(ValueError, match="/last"):
        replace(hollow_scene, physics=pr.Physics())
    feedback = replace(scene.physics.photon_transport, charged_feedback=True)
    with pytest.raises(ValueError, match="shell-soft-hard"):
        build_case(replace(hollow_scene, physics=replace(scene.physics, photon_transport=feedback)))
    bound = replace(scene, filters=(), assembly=_round_filter(5))
    with pytest.raises(ValueError, match="match"):
        _assembly(5).inspect_photon_scene(bound)
    with pytest.raises(ValueError, match="Cylinder"):
        replace(bound, physics=pr.Physics())
    monkeypatch.setattr(photon_aperture, "_backend_for_core", lambda core: "cuda")
    with pytest.raises(ValueError, match="CPU photon"):
        build_case(bound)
    with pytest.raises(ValueError, match="CPU photon-only continuum"):
        build_case(hollow_scene)


def test_round_filter_clips_transverse_chord_at_pixel():
    from pyrite.instrument.geometry import _CylinderPlate, filter_path_lengths, planar_detector_rays

    rays = planar_detector_rays(PlanarDetector(PlanarPose((0, 0, 12)), size_mm=(1, 1)))
    pose = PlanarPose((0, 3, 10), normal=(1, 0, 0), x_axis=(0, 1, 0))
    plate = _CylinderPlate("silicon", 1, (10, 10), pose)
    # The radius-5 chord spans z=6 to 14 mm, with the pixel inside it.
    np.testing.assert_allclose(filter_path_lengths(rays, (plate,)), [[[6.0]]], rtol=1e-14)


def test_drilled_filter_scene_replay(scene, monkeypatch, tmp_path):
    import json

    from pyrite.geometry import Cylinder
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from pyrite.montecarlo.transport import photon_navigation
    from pyrite.montecarlo.transport.photon_cuda import scene_first_interactions_cuda

    first = _assembly(5).placements[0]
    drilled = CSG("difference", first.item, Cylinder(0.2, 0.02))
    assembly = Assembly((replace(first, item=drilled),))
    enabled = replace(scene, filters=(), assembly=assembly)
    case = build_case(enabled)
    saved = json.loads(json.dumps(dict(case)))
    rotation = sample_to_lab_R(np.deg2rad(5))
    # One axial bore ray, one axial rim ray, and one lateral crossing with
    # two 0.3 mm visits. A depth of 0.4 mm stops in the second rim.
    origins = np.array([[0, 0, 1], [0.3, 0, 1], [-1, 0, 2]]) @ rotation * 1e7
    directions = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 0]]) @ rotation
    depths = np.array([0.001, 0.001, 0.4]) * 1e7
    mu = 1e-7

    def rates(composition, energy):
        return np.tile([mu, 0, 0, 0], (len(energy), 1))

    monkeypatch.setattr(photon_navigation, "_coefficients", rates)
    uniforms = np.column_stack((-np.expm1(-mu * depths), np.full(3, 0.5)))
    for record in (case, saved):
        context = photon_aperture.prepare_photon_case(record)
        flight = photon_navigation.scene_first_interactions(
            origins, directions, np.full(3, 3000), uniforms, context["layers"], context["boxes"]
        )
        np.testing.assert_array_equal(flight["layer"], [-1, 1, 1])
        np.testing.assert_allclose(flight["distance_ang"], [np.inf, 0.996e7, 1.3e7])

    for implementation in ("array", "fused"):
        with pytest.raises(ValueError, match="CPU photon"):
            scene_first_interactions_cuda(
                origins,
                directions,
                np.full(3, 3000),
                uniforms,
                (),
                boxes=context["boxes"],
                implementation=implementation,
            )
    from pyrite.montecarlo.transport._cell_grid import filter_cells

    assert filter_cells(context["boxes"][0]).visits_mm is context["boxes"][0].visits_mm

    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    report = assembly.inspect_photon_scene(enabled)
    solid = report.saved_box("/first", record)["solid"]
    assert solid["schema"] == "pyrite.boolean-filter.v1"
    assert [leaf["kind"] for leaf in solid["leaves"]] == ["box", "cylinder"]
    moved = replace(first, item=replace(drilled, right_pose=PlanarPose((0.1, 0, 0))))
    changed = Assembly((moved,))
    changed_report = changed.inspect_photon_scene(replace(enabled, assembly=changed))
    with pytest.raises(ValueError, match="does not match"):
        changed_report.saved_box("/first", record)

    saved["photon_transport"]["identity"]["boxes"][0]["solid"]["leaves"][1]["shape"][
        "radius_mm"
    ] = 0.18
    with pytest.raises(ValueError, match="identity"):
        photon_aperture.prepare_photon_case(saved)


def test_drilled_filter_pixel_chords(scene):
    from pyrite.detectors import PixelGrid
    from pyrite.geometry import Cylinder
    from pyrite.instrument.geometry import filter_path_lengths, planar_detector_rays

    first = _assembly(5).placements[0]
    drilled = CSG("difference", first.item, Cylinder(0.1, 0.02))
    detector = PlanarDetector(scene.detector.pose, pixels=PixelGrid((1, 3), (1, 1)))
    enabled = replace(
        scene, detector=detector, filters=(), assembly=Assembly((replace(first, item=drilled),))
    )
    rays = planar_detector_rays(detector)
    paths = filter_path_lengths(rays, enabled._photon_plates())
    np.testing.assert_allclose(paths.ravel(), [0.01 * np.hypot(1, 0.1), 0, 0.01 * np.hypot(1, 0.1)])


def test_stl_filter_scene_replay(scene, tmp_path, monkeypatch):
    import json

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
        trace_inspection,
    )
    from pyrite.instrument.geometry import filter_path_lengths, planar_detector_rays
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from tests.campaign.test_stl import _TETRA, _binary

    # Lab tetrahedron with apex 3 mm above its z=2 base.
    path = tmp_path / "insert.stl"
    path.write_bytes(_binary(_TETRA + [-0.25, -0.5, 2]))
    data = inspect_stl_part(path, mm_per_unit=1)
    review = binding_template(data)
    row = dict(path="/mount/insert", role="filter", substance=dict(kind="crystal", key="silicon"))
    review["assignments"]["/1"] = row
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    with pytest.raises(ValueError, match="local cuboid"):
        stl_filter_assembly(snapshot, catalog=CATALOG, as_boxes=True)
    prepared = stl_filter_assembly(snapshot, catalog=CATALOG)
    assembly = Assembly.from_manifest(json.loads(json.dumps(prepared.to_manifest())))
    assert assembly.digest() == prepared.digest()
    assert not assembly.trace((-0.25, 0, 0), (0, 0, 1))
    enabled = replace(scene, filters=(), assembly=assembly)
    saved = json.loads(json.dumps(dict(build_case(enabled))))
    context = photon_aperture.prepare_photon_case(saved)
    (box,) = context["boxes"]
    record = _checkpoint_record(enabled, build_case(enabled), monkeypatch, tmp_path)
    report = assembly.inspect_photon_scene(enabled)
    assert report.saved_box("/mount/insert", record)["solid"] == box.solid
    assert len(box.solid["leaves"]) == 4
    assert list(assembly.occurrences()) == ["/mount/insert"]
    rotation = sample_to_lab_R(np.deg2rad(5))
    # z thickness = 3 (1 - (x+1/4) - (y+1/2)/2), clipped at zero.
    for x, length in [(0, 1.5), (0.25, 0.75), (0.625, 0)]:
        origin = np.array([x, 0.0, 0.0])
        direction = np.array([0.0, 0.0, 1.0])
        spans = trace_inspection(snapshot, origin, direction, catalog=CATALOG)
        assert sum(s.length_mm for s in spans if s.paths) == pytest.approx(length)
        visits = box.visits_mm(origin @ rotation, direction @ rotation)
        assert sum(b - a for a, b in visits) == pytest.approx(length)
    rays = planar_detector_rays(scene.detector)
    np.testing.assert_allclose(filter_path_lengths(rays, enabled._photon_plates()), 1.5)
    snapshot["bindings"]["assignments"]["/1"]["role"] = "transport"
    with pytest.raises(ValueError, match="filter role"):
        stl_filter_assembly(snapshot, catalog=CATALOG)


def _subdivide(faces):
    refined = []
    for a, b, c in faces:
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
    return np.asarray(refined)


def test_placed_stl_cube_checkpoint(scene, tmp_path, monkeypatch):
    import json

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
        trace_inspection,
    )
    from pyrite.instrument.geometry import filter_path_lengths, planar_detector_rays
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from tests.campaign.test_mesh_navigation import _cube
    from tests.campaign.test_stl import _binary

    # Off-centre local box. Rotate about y and place the centre on z=4 mm.
    path = tmp_path / "panel.stl"
    path.write_bytes(_binary(_cube() * [1, 1, 0.25] + [1, 0, 0]))
    coarse = inspect_stl_part(path, mm_per_unit=1)
    faces = _cube() * [1, 1, 0.25] + [1, 0, 0]
    # Split every triangle twice without changing any supporting plane.
    for _ in range(2):
        faces = _subdivide(faces)
    assert len(faces) == 192
    path.write_bytes(_binary(faces))
    data = inspect_stl_part(path, mm_per_unit=1)
    data["nodes"]["/1"]["lab_mm"] = [[0.8, 0, 0.6, -0.8], [0, 1, 0, 0], [-0.6, 0, 0.8, 4.6]]
    review = binding_template(data)
    review["assignments"]["/1"] = dict(
        path="/panel", role="filter", substance=dict(kind="crystal", key="silicon")
    )
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    prepared = stl_filter_assembly(snapshot, catalog=CATALOG)
    coarse["nodes"]["/1"]["lab_mm"] = data["nodes"]["/1"]["lab_mm"]
    binding = binding_template(coarse)
    binding["assignments"]["/1"] = review["assignments"]["/1"]
    original = freeze_inspection(coarse, binding, catalog=CATALOG)
    assert prepared.to_manifest() == stl_filter_assembly(original, catalog=CATALOG).to_manifest()
    assembly = Assembly.from_manifest(json.loads(json.dumps(prepared.to_manifest())))
    enabled = replace(scene, filters=(), assembly=assembly)
    case = build_case(enabled)
    (box,) = photon_aperture.prepare_photon_case(json.loads(json.dumps(dict(case))))["boxes"]
    assert len(box.solid["leaves"]) == 6
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert assembly.inspect_photon_scene(enabled).saved_box("/panel", record)["solid"] == box.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    # The central ray crosses both caps. At x=0.8 it enters via the side.
    direction = np.array([0.0, 0.0, 1.0])
    tolerance = 128 * np.finfo(float).eps * 5  # mm, pose and tilt at the panel scale
    for x, length in [(0, 0.5 / 0.8), (0.8, 0.25 / 0.8), (1.1, 0)]:
        origin = np.array([x, 0.0, 0.0])
        spans = trace_inspection(snapshot, origin, direction, catalog=CATALOG)
        assert sum(s.length_mm for s in spans if s.paths) == pytest.approx(length, abs=tolerance)
        visits = box.visits_mm(origin @ tilt, direction @ tilt)
        assert sum(b - a for a, b in visits) == pytest.approx(length, abs=tolerance)
    rays = planar_detector_rays(scene.detector)
    np.testing.assert_allclose(
        filter_path_lengths(rays, enabled._photon_plates()), 0.625, rtol=0, atol=tolerance
    )


def _tiled_plate(shear, radius=1):
    from tests.campaign.test_mesh_navigation import _cube

    # Remove alternate interior squares and drop shared faces.
    indices = range(-radius, radius + 1)
    cells = {
        (x, y, 0)
        for x in indices
        for y in indices
        if (x + radius) % 2 == 0 or (y + radius) % 2 == 0
    }
    triangles = []
    for cell in sorted(cells):
        for pair in _cube().reshape(6, 2, 3, 3):
            neighbor = np.asarray(cell) + pair.mean(axis=(0, 1))
            if tuple(neighbor) not in cells:
                triangles.extend(pair / 2 + cell)
    triangles = np.asarray(triangles)
    triangles[:, :, 0] += shear * triangles[:, :, 1]
    return triangles


def _persist_plate(tmp_path, faces, *, z=0):
    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
    )
    from pyrite.materials import CATALOG
    from tests.campaign.test_stl import _binary

    path = tmp_path / "frame.stl"
    path.write_bytes(_binary(faces))
    data = inspect_stl_part(path, mm_per_unit=1)
    data["nodes"]["/1"]["lab_mm"][2][3] = z
    review = binding_template(data)
    review["assignments"]["/1"] = dict(
        path="/frame", role="filter", substance=dict(kind="crystal", key="silicon")
    )
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    return stl_filter_assembly(snapshot, catalog=CATALOG)


def test_four_bore_stl_persistence(tmp_path, scene, monkeypatch):
    from pyrite.montecarlo.geometry import sample_to_lab_R

    # 21 occupied cells would need 126 planes if stored separately.
    plate = _persist_plate(tmp_path, _tiled_plate(0, radius=2), z=4)
    restored = Assembly.from_manifest(plate.to_manifest())
    for y, lengths in [(-2.5, [5]), (-1.5, [1, 1, 1]), (-0.5, [5]), (1, [1, 1, 1]), (2.5, [])]:
        for sign in (-1, 1):
            spans = restored.trace((-3 * sign, y, 4), (sign, 0, 0))
            assert [s.length_mm for s in spans if s.paths] == lengths

    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(case)["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    visits = list(body.visits_mm((-3, 1, 4) @ tilt, (1, 0, 0) @ tilt))
    np.testing.assert_allclose(
        visits, [(0.5, 1.5), (2.5, 3.5), (4.5, 5.5)], rtol=0, atol=128 * np.finfo(float).eps * 6
    )


def test_repeated_stl_sections(tmp_path, scene, monkeypatch):
    import json

    from pyrite.montecarlo.geometry import sample_to_lab_R

    plate = _persist_plate(tmp_path, _tiled_plate(0, radius=3), z=4)
    restored = Assembly.from_manifest(json.loads(json.dumps(plate.to_manifest())))
    for y, lengths in [(-3.5, [7]), (-2.5, [1] * 4), (-1.5, [7]), (0, [1] * 4), (3.5, [])]:
        for sign in (-1, 1):
            spans = restored.trace((-4 * sign, y, 4), (sign, 0, 0))
            assert [s.length_mm for s in spans if s.paths] == lengths

    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(case)["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    for sign in (-1, 1):
        visits = list(body.visits_mm((-4 * sign, 0, 4) @ tilt, (sign, 0, 0) @ tilt))
        np.testing.assert_allclose(
            visits,
            [(0.5 + 2 * i, 1.5 + 2 * i) for i in range(4)],
            rtol=0,
            atol=128 * np.finfo(float).eps * 8,
        )


def test_tiled_plate_plane_budget():
    from pyrite.campaign._rectilinear_stl import rectilinear_solid

    # Even one row through the holes needs 66 cuts.
    with pytest.raises(ValueError, match="bounded cell budget"):
        rectilinear_solid(_tiled_plate(0, radius=32), (0, 0, 0), (66, 66, 2))


def test_refined_stl_bore_persistence(tmp_path):
    coarse = _tiled_plate(0)
    fine = _subdivide(coarse)
    assert len(fine) == 256
    frame = _persist_plate(tmp_path, fine)
    assert frame.to_manifest() == _persist_plate(tmp_path, coarse).to_manifest()
    for y, lengths in [(-0.5, [1, 1]), (0, [1, 1]), (0.5, [3])]:
        spans = frame.trace((-2, y, 0), (1, 0, 0))
        assert [s.length_mm for s in spans if s.paths] == lengths


@pytest.mark.parametrize("shear", [0.0, 0.5])
def test_rectilinear_stl_bore_scene_replay(scene, tmp_path, monkeypatch, shear):
    import json

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
        trace_inspection,
    )
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from tests.campaign.test_stl import _binary

    triangles = _tiled_plate(shear)
    path = tmp_path / "frame.stl"
    path.write_bytes(_binary(np.asarray(triangles)))
    data = inspect_stl_part(path, mm_per_unit=1)
    data["nodes"]["/1"]["lab_mm"][2][3] = 4
    review = binding_template(data)
    review["assignments"]["/1"] = dict(
        path="/frame", role="filter", substance=dict(kind="crystal", key="silicon")
    )
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    assembly = stl_filter_assembly(snapshot, catalog=CATALOG)
    # Exact local wall ownership before any round trip through sample tilt.
    for y, lengths in [(-1.5, [3]), (-0.5, [1, 1]), (0.5, [3]), (1.5, [])]:
        spans = assembly.trace((-2 + shear * y, y, 4), (1, 0, 0))
        assert [s.length_mm for s in spans if s.paths] == lengths
    enabled = replace(scene, filters=(), assembly=assembly)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(json.loads(json.dumps(dict(case))))["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert assembly.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    for start, direction, expected in [
        ((-2, 0, 4), (1, 0, 0), [(0.5, 1.5), (2.5, 3.5)]),
        ((2, 0, 4), (-1, 0, 0), [(0.5, 1.5), (2.5, 3.5)]),
        ((-2 + shear, 1, 4), (1, 0, 0), [(0.5, 3.5)]),
        ((0, 0, 0), (0, 0, 1), []),
    ]:
        spans = trace_inspection(snapshot, start, direction, catalog=CATALOG)
        assert [s.length_mm for s in spans if s.paths] == [b - a for a, b in expected]
        visits = list(body.visits_mm(start @ tilt, direction @ tilt))
        np.testing.assert_allclose(visits, expected, rtol=0, atol=128 * np.finfo(float).eps * 5)

    from pyrite.geometry import prepare_photon_geometry
    from pyrite.montecarlo.transport import photon_navigation as nav

    review["assignments"]["/1"]["role"] = "transport"
    transport = freeze_inspection(data, review, catalog=CATALOG)
    prepared = prepare_photon_geometry(stl=transport, catalog=CATALOG)
    (charged,) = prepared._charged_boxes((), None, None, "cpu")
    assert charged.span(np.array([-2e7, 0, 5e6]), np.array([1, 0, 0])) == (0.5e7, 1.5e7)
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces, box_field_average

    # Traverse the emitting arm at a fixed depth, collecting the far arm
    # only inside the bore band. The external path is 1.5 or 2.5 mm.
    a = np.array([[-1 - shear, -1, 4]]) * 1e7
    b = np.array([[-1 + shear, 1, 4]]) * 1e7
    ray = [1, 0, 0]
    _, weights, left, right, gradients = box_escape_pieces(
        a, b, ray, prepared._escape_solids("CXR"), emitter=0
    )
    mid = np.cumsum(weights) - weights / 2
    expected = np.where((mid > 0.25) & (mid < 0.75), 1.5, 2.5)
    np.testing.assert_allclose(left[:, 0], expected * 1e7, rtol=1e-14)
    np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(gradients, np.tile([-1, shear, 0], (len(weights), 1)))
    field = box_field_average(prepared, a, b, ray, [[0]], [[0]], [[4e-8]], [[7e-8]])
    np.testing.assert_allclose(
        field, np.exp((-0.2 - 0.7j) * np.array([1.5, 2.5])).mean(), rtol=0, atol=2e-14
    )
    monkeypatch.setattr(nav, "_coefficients", lambda comp, energy: np.array([[1e-7, 0, 0, 0, 0]]))
    origins = np.array([[-2e7, 0, 4e7]])
    directions = np.array([[1.0, 0.0, 0.0]])
    energies = np.array([3000.0])
    draws = np.array([[-np.expm1(-1.5), 0.5]])
    # 1.5 mm material plus 0.5 mm approach and a 1 mm gap.
    for hit in (
        prepared.first_interactions(origins, directions, energies, draws),
        nav.scene_first_interactions(
            origins @ tilt, directions @ tilt, energies, draws, (), (body,)
        ),
    ):
        assert hit["layer"].item() == 0
        assert hit["distance_ang"].item() == pytest.approx(
            3e7, rel=0, abs=128 * np.finfo(float).eps * 5e7
        )


def test_octagonal_stl_bore_scene_replay(scene, tmp_path, monkeypatch):
    import json

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
    )
    from pyrite.geometry import Assembly
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from tests.campaign.test_mesh_navigation import _join_loops
    from tests.campaign.test_stl import _binary

    xy = np.array([(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)])
    triangles = _join_loops(
        [np.column_stack((r * xy, np.full(8, z))) for r, z in ((1, -1), (2, -1), (2, 1), (1, 1))]
    )
    path = tmp_path / "octagon.stl"
    path.write_bytes(_binary(triangles))
    data = inspect_stl_part(path, mm_per_unit=1)
    data["nodes"]["/1"]["lab_mm"][2][3] = 4
    review = binding_template(data)
    review["assignments"]["/1"] = dict(
        path="/frame", role="filter", substance=dict(kind="crystal", key="silicon")
    )
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    assembly = stl_filter_assembly(snapshot, catalog=CATALOG)
    restored = Assembly.from_manifest(json.loads(json.dumps(assembly.to_manifest())))
    for y, lengths in [(-2, [3, 3]), (2, [8])]:
        spans = restored.trace((-5, y, 4), (1, 0, 0))
        assert [span.length_mm for span in spans if span.paths] == lengths
    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(json.loads(json.dumps(dict(case))))["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    for sign in (1, -1):
        for y, expected in [
            (0, [(1, 3), (7, 9)]),
            (1.5, [(1, 3.5), (6.5, 9)]),
            (2.5, [(1.5, 8.5)]),
        ]:
            start, direction = (-5 * sign, y, 4), (sign, 0, 0)
            visits = list(body.visits_mm(start @ tilt, direction @ tilt))
            np.testing.assert_allclose(
                visits, expected, rtol=0, atol=128 * np.finfo(float).eps * 10
            )

    from pyrite.montecarlo.transport import photon_navigation as nav

    # With unit optical depth per mm, depth 3 lands 1 mm inside the far arm.
    monkeypatch.setattr(nav, "_coefficients", lambda comp, energy: np.array([[1e-7, 0, 0, 0, 0]]))
    hit = nav.scene_first_interactions(
        np.array([[-5e7, 0, 4e7]]) @ tilt,
        np.array([[1.0, 0, 0]]) @ tilt,
        np.array([3000.0]),
        np.array([[-np.expm1(-3.0), 0.5]]),
        (),
        (body,),
    )
    assert hit["layer"].item() == 0
    assert hit["distance_ang"].item() == pytest.approx(
        8e7, rel=0, abs=128 * np.finfo(float).eps * 1e8
    )


def test_tiled_plate_void_sections(tmp_path, scene, monkeypatch):
    """14 by 14 holes exhaust 64 plane uses in the complement."""
    import json

    plate = _persist_plate(tmp_path, _tiled_plate(0, radius=14), z=4)
    restored = Assembly.from_manifest(json.loads(json.dumps(plate.to_manifest())))
    assert restored.placements[0].item._leaves() == 64
    for sign in (-1, 1):
        for y, expected in [
            (-14.5, [29]),
            (-13.5, [1] * 15),
            (-12.5, [29]),
            (13, [1] * 15),
            (14.5, []),
        ]:
            spans = restored.trace((-16 * sign, y, 4), (sign, 0, 0))
            assert [s.length_mm for s in spans if s.paths] == expected
    for x, lengths in [(1, []), (2, [1]), (15, [])]:
        assert [s.length_mm for s in restored.trace((x, 1, 0), (0, 0, 1)) if s.paths] == lengths

    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(case)["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid

    from pyrite.montecarlo.geometry import sample_to_lab_R
    from pyrite.montecarlo.transport import photon_navigation as nav

    tilt = sample_to_lab_R(np.deg2rad(5))
    monkeypatch.setattr(nav, "_coefficients", lambda *_: np.array([[1e-8, 0, 0, 0, 0]]))
    # 0.1 per mm. A depth of 1.45 reaches the middle of the fifteenth web.
    hit = nav.scene_first_interactions(
        np.array([[-16, 1, 4]]) @ tilt * 1e7,
        np.array([[1, 0, 0]]) @ tilt,
        np.array([3000.0]),
        np.array([[-np.expm1(-1.45), 0.5]]),
        (),
        (body,),
    )
    assert hit["layer"].item() == 0
    assert hit["distance_ang"].item() == pytest.approx(30e7, rel=128 * np.finfo(float).eps)


def test_refined_sheared_bore_persistence(tmp_path, scene, monkeypatch):
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport import photon_navigation as nav
    from tests.campaign.test_mesh_navigation import _sheared_frame, _snapshot

    faces = _subdivide(_sheared_frame())
    assert len(faces) == 128
    plate = _persist_plate(tmp_path, faces, z=4)
    restored = Assembly.from_manifest(plate.to_manifest())
    direct = prepare_photon_geometry(stl=_snapshot(tmp_path, faces), catalog=CATALOG)
    monkeypatch.setattr(nav, "_coefficients", lambda *_: np.array([[1e-7, 0, 0, 0, 0]]))
    for sign in (-1, 1):
        # The local x shift at y=0.5 is 0.25 mm for both walls.
        p = (0.25 - 5 * sign, 0.5, 0.125)
        d = (sign, 0, 0)
        visits = list(direct._volumes[0].visits_mm(p, d))
        assert visits == [(2, 4), (6, 8)]
        # Depth 3 spends 2 mm in the first wall and 1 mm in the second.
        hit = direct.first_interactions(
            np.asarray([p]) * 1e7, [d], [30000.0], [[-np.expm1(-3.0), 0.5]]
        )
        assert hit["layer"].item() == 0
        assert hit["distance_ang"].item() == pytest.approx(7e7, rel=8 * np.finfo(float).eps)
        spans = restored.trace((p[0], p[1], 4 + p[2]), d)
        assert [s.length_mm for s in spans if s.paths] == [2, 2]
    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(case)["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid


def test_refined_bore_rejects_contact_and_checks_large_shell(tmp_path):
    from tests.campaign.test_mesh_navigation import _sheared_frame

    faces = _subdivide(_sheared_frame())
    # Move one inner-wall vertex onto the outer wall. Its original
    # neighbours remain attached but this contact has no shared edge.
    point = (faces == (1.5, 1, 0)).all(axis=2)
    assert point.any()
    faces[point] = (3.5, 1, 0)
    with pytest.raises(ValueError, match="self-intersecting STL"):
        _persist_plate(tmp_path, faces)
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_mesh_navigation import _snapshot

    refined = _subdivide(_subdivide(_sheared_frame()))
    prepared = prepare_photon_geometry(stl=_snapshot(tmp_path, refined), catalog=CATALOG)
    assert list(prepared._volumes[0].visits_mm((-5, 0, 0), (1, 0, 0))) == [(2, 4), (6, 8)]
    shell = _persist_plate(tmp_path, refined)
    assert [s.length_mm for s in shell.trace((-5, 0, 0), (1, 0, 0)) if s.paths] == [2, 2]


def test_triangle_shell_checkpoint(scene, tmp_path, monkeypatch):
    import json

    from pyrite.geometry import Assembly
    from pyrite.montecarlo.geometry import sample_to_lab_R
    from tests.campaign.test_mesh_navigation import _ring

    assembly = _persist_plate(tmp_path, _ring(33), z=4)
    data = json.loads(json.dumps(assembly.to_manifest()))
    restored = Assembly.from_manifest(data)
    from pyrite.plots._assembly_mesh import assembly_meshes

    ((path, _, _, faces),) = assembly_meshes(restored)
    assert path == "/frame" and len(faces) == 264
    spans = restored.trace((0, -3, 4), (0, 1, 0))
    arms = [(s.entry_mm, s.exit_mm) for s in spans if s.paths]
    assert len(arms) == 2
    # Intersect the two binary32 vertices bracketing the positive y axis.
    angles = np.arange(8, 10) * 2 * np.pi / 33
    x, y = np.asarray([np.cos(angles), np.sin(angles)], np.float32).astype(float)
    h = y[0] - x[0] * (y[1] - y[0]) / (x[1] - x[0])
    np.testing.assert_allclose(
        arms, [(3 - 2 * h, 3 - h), (3 + h, 3 + 2 * h)], rtol=0, atol=8 * np.finfo(float).eps
    )
    enabled = replace(scene, filters=(), assembly=restored)
    case = build_case(enabled)
    (body,) = photon_aperture.prepare_photon_case(json.loads(json.dumps(dict(case))))["boxes"]
    record = _checkpoint_record(enabled, case, monkeypatch, tmp_path)
    assert restored.inspect_photon_scene(enabled).saved_box("/frame", record)["solid"] == body.solid
    tilt = sample_to_lab_R(np.deg2rad(5))
    for sign in (-1, 1):
        visits = list(body.visits_mm((0, -3 * sign, 4) @ tilt, (0, sign, 0) @ tilt))
        np.testing.assert_allclose(visits, arms, rtol=0, atol=128 * np.finfo(float).eps * 6)
    data["definitions"]["d1"]["triangles_mm"].pop()
    with pytest.raises(ValueError, match=r"closed|manifold"):
        Assembly.from_manifest(data)
