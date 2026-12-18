"""Source-scoped CAD assignment and inspection without a solver route."""

import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from pyrite.campaign.cad import (
    binding_template,
    changed_occurrences,
    freeze_inspection,
    inspect_step,
    inspect_stl_part,
    inspection_report,
    trace_inspection,
)
from pyrite.materials.catalog import load_material_catalog
from tests.campaign.test_stl import _TETRA, _binary

_STEP = Path(__file__).parents[1] / "data/two_instances.step"


def _assignment(path="/mount/pin"):
    return dict(path=path, role="transport", substance=dict(kind="medium", key="aluminum"))


@pytest.fixture
def part(tmp_path):
    path = tmp_path / "part.stl"
    path.write_bytes(_binary(_TETRA))
    return inspect_stl_part(path, mm_per_unit=2)


def test_portable_stl_and_revised_insert(part):
    bindings = binding_template(part)
    catalog = load_material_catalog()
    with pytest.raises(ValueError, match="unassigned"):
        freeze_inspection(part, bindings, catalog=catalog)
    bindings["assignments"]["/1"] = _assignment()
    snapshot = freeze_inspection(part, bindings, catalog=catalog)
    copy = json.loads(json.dumps(snapshot))
    assert inspection_report(copy["geometry"])["occurrences"]["/1"]["volume_mm3"] == 8
    part["definitions"]["part"] = (np.asarray(part["definitions"]["part"]) * 2).tolist()
    assert changed_occurrences(copy["geometry"], part) == ["/1"]
    with pytest.raises(ValueError, match="stale"):
        freeze_inspection(part, bindings, catalog=catalog)
    assert freeze_inspection(copy["geometry"], copy["bindings"], catalog=catalog) == snapshot


def test_reject_unusable_inputs(part):
    foreign = deepcopy(part)
    foreign["nodes"]["/1"]["lab_mm"][0][0] = -1
    with pytest.raises(ValueError, match="rigid"):
        binding_template(foreign)
    broken = deepcopy(part)
    broken["definitions"]["part"].pop()
    with pytest.raises(ValueError, match=r"edge|closed"):
        inspection_report(broken)
    with pytest.raises(ValueError, match="chord"):
        inspect_step(_STEP, converter="unused", chord_mm=0, angle_rad=0.1)
    del part["mm_per_unit"]
    with pytest.raises(ValueError, match="scale"):
        binding_template(part)


@pytest.mark.skipif(os.name != "posix", reason="uses a shell converter")
def test_step_timeout_cleans_up(tmp_path):
    stub = tmp_path / "converter"
    stub.write_text('#!/bin/sh\necho partial > "$4"\necho "$$ $4" > "$0.log"\nexec sleep 10\n')
    stub.chmod(0o700)
    with pytest.raises(ValueError, match=r"STEP conversion failed: .*timed out"):
        inspect_step(_STEP, converter=stub, chord_mm=0.01, angle_rad=0.1, timeout_s=0.5)
    pid, output = stub.with_suffix(".log").read_text().strip().split(" ", 1)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)
    assert not Path(output).parent.exists()


@pytest.mark.skipif(os.name != "posix", reason="uses a shell converter")
def test_step_timeout_preserves_inspection(tmp_path, part):
    stub = tmp_path / "converter"
    payload = dict(
        source_unit="mm", occt="stub", nodes=part["nodes"], definitions=part["definitions"]
    )
    stub.write_text(f"""#!/bin/sh
cat > "$4" <<'JSON'
{json.dumps(payload)}
JSON
""")
    stub.chmod(0o700)
    options = dict(converter=stub, chord_mm=0.01, angle_rad=0.1)
    default = inspect_step(_STEP, **options)
    assert default["format"] == "step"
    assert inspect_step(_STEP, **options, timeout_s=5) == default


@pytest.mark.parametrize("limit", [0, -1, True, np.inf, np.nan])
def test_step_invalid_timeout(limit):
    with pytest.raises(ValueError, match="timeout_s"):
        inspect_step(_STEP, converter="unused", chord_mm=0.01, angle_rad=0.1, timeout_s=limit)


def test_review_each_path(part):
    part["nodes"]["/2"] = deepcopy(part["nodes"]["/1"])
    part["nodes"]["/2"]["lab_mm"][0][3] = 5
    catalog = load_material_catalog()
    bindings = binding_template(part)
    rows = bindings["assignments"]
    rows["/1"] = _assignment()
    rows["/2"] = _assignment()
    with pytest.raises(ValueError, match="duplicate"):
        freeze_inspection(part, bindings, catalog=catalog)
    rows["/2"] = {"exclude": "  "}
    with pytest.raises(ValueError, match="reason"):
        freeze_inspection(part, bindings, catalog=catalog)
    rows["/2"] = {"exclude": "clearance gauge"}
    freeze_inspection(part, bindings, catalog=catalog)
    rows["/1"]["substance"]["key"] = "missing-material"
    with pytest.raises(ValueError, match="unknown"):
        freeze_inspection(part, bindings, catalog=catalog)
    del rows["/2"]
    with pytest.raises(ValueError, match="missing"):
        freeze_inspection(part, bindings, catalog=catalog)


@pytest.fixture
def converter():
    if not (path := os.getenv("PYRITE_TEST_STEP_XDE")):
        pytest.skip("set PYRITE_TEST_STEP_XDE to the compiled optional converter")
    return path


def test_two_instances(converter, tmp_path):
    def read(path):
        return inspect_step(path, converter=converter, chord_mm=0.01, angle_rad=0.1)

    with pytest.raises(ValueError, match="unresolved"):
        inspect_step(_STEP, converter=converter, chord_mm=1e-15, angle_rad=0.1)
    data = read(_STEP)
    assert data["source_unit"] == "millimetre"
    assert len(data["definitions"]) == 1
    assert data["nodes"]["/1"]["assembly"]
    report = inspection_report(data)
    assert report["duplicate_labels"] == ["duplicate"]
    first, second = report["occurrences"].values()
    np.testing.assert_allclose(first["bounds_mm"], [[0, 0, 1], [2, 3, 5]])
    np.testing.assert_allclose(second["bounds_mm"], [[7, 0, 1], [10, 2, 5]])
    assert first["volume_mm3"] == second["volume_mm3"] == 24
    bindings = binding_template(data)
    bindings["assignments"] = {"/1/1": _assignment("/front"), "/1/2": _assignment("/back")}
    frozen = freeze_inspection(data, bindings, catalog=load_material_catalog())
    assert json.loads(json.dumps(frozen)) == frozen
    from pyrite.detectors import PlanarPose
    from pyrite.plots.plotly.assembly import cad_figure

    fig = cad_figure(
        json.loads(json.dumps(frozen)),
        catalog=load_material_catalog(),
        section=PlanarPose((0, 0, 3)),
    )
    assert [trace.name for trace in fig.data] == [
        "/front",
        "/front section",
        "/back",
        "/back section",
    ]
    assert np.nanmin(fig.data[3].x) == 7
    assert np.nanmax(fig.data[3].x) == 10
    spans = trace_inspection(
        json.loads(json.dumps(frozen)), (-1, 1, 3), (1, 0, 0), catalog=load_material_catalog()
    )
    assert [(s.paths, s.entry_mm, s.exit_mm) for s in spans] == [
        ((), 0, 1),
        (("/front",), 1, 3),
        ((), 3, 8),
        (("/back",), 8, 11),
    ]
    revised = tmp_path / "updated.stp"
    revised.write_text(_STEP.read_text().replace(".MILLI.,.METRE.", "$,.METRE."))
    scaled = read(revised)
    assert scaled["source_unit"] == "metre"
    assert changed_occurrences(data, scaled) == ["/1/1", "/1/2"]
    np.testing.assert_allclose(
        inspection_report(scaled)["occurrences"]["/1/2"]["bounds_mm"],
        np.asarray(second["bounds_mm"]) * 1000,
    )
    with pytest.raises(ValueError, match="stale"):
        freeze_inspection(scaled, bindings, catalog=load_material_catalog())
    revised.write_text(
        _STEP.read_text().replace(
            "LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.)",
            "NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.)",
        )
    )
    with pytest.raises(ValueError, match="units"):
        read(revised)


def test_step_filter_boxes(converter):
    from pyrite.campaign.cad import step_filter_assembly
    from pyrite.geometry import Assembly

    data = inspect_step(_STEP, converter=converter, chord_mm=0.01, angle_rad=0.1)
    catalog = load_material_catalog()
    review = binding_template(data)
    for key, path in (("/1/1", "/holder/front"), ("/1/2", "/holder/side")):
        review["assignments"][key] = dict(_assignment(path), role="filter")
    snapshot = freeze_inspection(data, review, catalog=catalog)
    parts = step_filter_assembly(json.loads(json.dumps(snapshot)), catalog=catalog)
    worker = Assembly.from_manifest(json.loads(json.dumps(parts.to_manifest())))
    filters = worker.to_filters()
    assert [plate.name for plate in filters] == ["/holder/front", "/holder/side"]
    np.testing.assert_allclose(filters[0].pose.center_mm, (1, 1.5, 3))
    np.testing.assert_allclose(filters[1].pose.center_mm, (8.5, 1, 3))
    spans = worker.trace((-1, 1, 3), (1, 0, 0))
    assert [(s.paths, s.entry_mm, s.exit_mm) for s in spans] == [
        ((), 0, 1),
        (("/holder/front",), 1, 3),
        ((), 3, 8),
        (("/holder/side",), 8, 11),
    ]
    snapshot["geometry"]["nodes"]["/1/1"]["lab_mm"][0][3] += 1
    with pytest.raises(ValueError, match="stale"):
        step_filter_assembly(snapshot, catalog=catalog)
    old = deepcopy(data)
    del old["box_bounds_mm"]
    assert changed_occurrences(data, old) == ["/1/1", "/1/2"]
    previous = binding_template(old)
    previous["assignments"] = review["assignments"]
    with pytest.raises(ValueError, match="analytic STEP box"):
        step_filter_assembly(freeze_inspection(old, previous, catalog=catalog), catalog=catalog)
    review["assignments"]["/1/1"]["role"] = "transport"
    with pytest.raises(ValueError, match="filter role"):
        step_filter_assembly(freeze_inspection(data, review, catalog=catalog), catalog=catalog)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("#57 = DIRECTION('',(1.,0.,-0.));", "#57 = DIRECTION('',(1.,0.1,-0.));"),
        ("#52 = DIRECTION('',(0.,0.,1.));", "#52 = DIRECTION('',(0.1,0.,1.));"),
    ],
)
def test_tilted_support_is_not_a_box(converter, tmp_path, before, after):
    # XDE may preserve the eight corners even with a tilted supporting plane.
    path = tmp_path / "tilted.step"
    path.write_text(_STEP.read_text().replace(before, after))
    data = inspect_step(path, converter=converter, chord_mm=0.1, angle_rad=0.1)
    assert not data.get("box_bounds_mm")


def test_stl_filter_refusals(part):
    from pyrite.campaign.cad import stl_filter_assembly

    catalog = load_material_catalog()

    def reviewed():
        review = binding_template(part)
        review["assignments"]["/1"] = dict(_assignment(), role="filter")
        return freeze_inspection(part, review, catalog=catalog)

    stale = reviewed()
    stale["geometry"]["nodes"]["/1"]["lab_mm"][0][3] = 1
    with pytest.raises(ValueError, match="stale"):
        stl_filter_assembly(stale, catalog=catalog)
    part["nodes"]["/1"]["lab_mm"][0][3] = 1
    assert stl_filter_assembly(reviewed(), catalog=catalog).trace((1.25, 0.25, -1), (0, 0, 1))
    part["definitions"]["part"] = (_TETRA * [1.1, 1.3, 1.7]).tolist()
    assert stl_filter_assembly(reviewed(), catalog=catalog).trace((1.25, 0.25, -1), (0, 0, 1))


def test_stl_filter_dented_panel(part):
    from pyrite.campaign.cad import stl_filter_assembly
    from tests.campaign.test_mesh_navigation import _cube

    triangles = _cube().copy()
    triangles[(triangles == [1, 1, 1]).all(axis=2)] = [0, 0, 0]
    part["definitions"]["part"] = triangles.tolist()
    catalog = load_material_catalog()
    review = binding_template(part)
    review["assignments"]["/1"] = dict(_assignment(), role="filter")
    snapshot = freeze_inspection(part, review, catalog=catalog)
    assembly = stl_filter_assembly(snapshot, catalog=catalog)
    for x, y in [(0.25, 0.5), (-0.25, 0.5), (-0.625, -0.25)]:
        for sign in (-1, 1):
            start, ray = (x, y, -2 * sign), (0, 0, sign)
            spans = trace_inspection(snapshot, start, ray, catalog=catalog)
            assert [s.length_mm for s in assembly.trace(start, ray) if s.paths] == [
                s.length_mm for s in spans if s.paths
            ]


def test_rectilinear_winding_rejects_missing_reversed_and_overlapping_tiles():
    from pyrite.campaign._rectilinear_stl import checked_grid
    from tests.campaign.test_mesh_navigation import _cube

    cube = _cube()
    # 102 distinct coordinates along each axis exceed one million knots.
    with pytest.raises(ValueError, match="grid budget"):
        checked_grid(np.concatenate([cube + 3 * i for i in range(51)]))
    with pytest.raises(ValueError, match="paired rectangular"):
        checked_grid(cube[1:])
    with pytest.raises(ValueError, match="winding"):
        checked_grid(cube[2:])
    reversed_face = cube.copy()
    reversed_face[:2] = cube[:2, ::-1]
    with pytest.raises(ValueError, match="winding"):
        checked_grid(reversed_face)
    # Different bounds but overlapping interiors on the same plane.
    with pytest.raises(ValueError, match="overlapping"):
        checked_grid(np.concatenate([cube, cube[:2] + [1, 0, 0]]))


def test_stl_filter_refuses_piercing(part):
    from pyrite.campaign.cad import stl_filter_assembly
    from tests.campaign.test_mesh_navigation import _cube

    triangles = _cube().copy()
    triangles[(triangles == [1, 1, 1]).all(axis=2)] = [0, 0, -2]
    part["definitions"]["part"] = triangles.tolist()
    catalog = load_material_catalog()
    review = binding_template(part)
    review["assignments"]["/1"] = dict(_assignment(), role="filter")
    snapshot = freeze_inspection(part, review, catalog=catalog)
    with pytest.raises(ValueError, match="self-intersecting"):
        stl_filter_assembly(snapshot, catalog=catalog)


@pytest.mark.parametrize("sides", [32, 33])
def test_convex_stl_filter_support_limit(part, sides):
    from pyrite.campaign.cad import stl_filter_assembly

    # Integer parabola vertices form a convex ring surrounding the origin.
    # Each edge supports two distinct faces of the bipyramid.
    ring = [(x, x * x - 128, 0) for x in range(-16, sides - 16)]
    faces = []
    for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
        faces.extend(((a, b, (0, 0, 1)), (b, a, (0, 0, -1))))
    part["definitions"]["part"] = np.asarray(faces).tolist()
    catalog = load_material_catalog()
    review = binding_template(part)
    review["assignments"]["/1"] = dict(_assignment(), role="filter")
    snapshot = freeze_inspection(part, review, catalog=catalog)
    assembly = stl_filter_assembly(snapshot, catalog=catalog)
    spans = assembly.trace((0, 0, -2), (0, 0, 1))
    assert sum(s.length_mm for s in spans if s.paths) == pytest.approx(2)
