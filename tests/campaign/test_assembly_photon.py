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


def test_photon_checkpoint_box_selection(scene, monkeypatch, tmp_path):
    parts = Assembly.from_manifest(_assembly(5).to_manifest())
    report = parts.inspect_photon_scene(scene)
    assert report.backend == "cpu" and not report.charged_feedback
    assert report.paths == ("/first", "/last")
    case = build_case(scene)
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
    ["filters", "assembly", "step", "step-assembly", "crop", "join", "trim", "rod", "rim"],
    ids=["False", "assembly", "True", "step-assembly", "crop", "join", "trim", "rod", "rim"],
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
    if route in builds:
        enabled = replace(enabled, filters=(), assembly=builds[route](5))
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
    with pytest.raises(ValueError, match="CPU photon-only continuum"):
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
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage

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
    with pytest.raises(ValueError, match="charged feedback"):
        scene_feedback_stage((), boxes=context["boxes"], photon_cutoff_eV=1000)

    payload = _controlled_payload(
        SimpleNamespace(case=case, config=enabled.physics.photon_transport), monkeypatch
    )
    results = {}
    store_result(
        results,
        case,
        {
            "E_grid": np.array([1500.0, 2000.0]),
            "spec": np.ones(2),
            "brem": np.zeros(2),
            "eta": 1.0,
            "photon_aperture": payload,
        },
    )
    store.save("drilled", tmp_path, results)
    record = store.load("drilled", tmp_path)[case.name][case.E0_keV]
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
