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
