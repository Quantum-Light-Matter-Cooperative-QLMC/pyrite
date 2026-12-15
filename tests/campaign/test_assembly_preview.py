"""Geometry-only diagnostics distinguish contacts, gaps and overlapping paths."""

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Cylinder, Placement, Sphere, SubstanceRef
from pyrite.instrument.scene import scene_payload


def _part(key, solid, z, *, pose=None, role="transport"):
    return Placement(
        key,
        solid,
        pose or PlanarPose((0, 0, z)),
        substance=SubstanceRef("medium", "unresolved-for-preview"),
        role=role,
    )


def test_trace_reports_contacts_gaps_and_overlap_witnesses():
    box = Box((2, 2, 2))
    # [0,2], [2,4], [4+gap,6+gap], [5,7]
    gap = 2**-30
    mount = Assembly(
        tuple(_part(k, box, z) for k, z in zip("abcd", (1, 3, 5 + gap, 6), strict=True))
    )
    spans = mount.trace((0, 0, 0), (0, 0, 1))
    assert [span.paths for span in spans] == [("/a",), ("/b",), (), ("/c",), ("/c", "/d"), ("/d",)]
    assert spans[2].length_mm == gap
    assert spans[4].start_mm == (0.0, 0.0, 5.0)
    assert spans[4].end_mm == (0.0, 0.0, 6.0 + gap)
    assert sum(span.length_mm for span in spans) == 7.0
    assert mount.trace((2, 0, 0), (0, 0, 1)) == ()
    reverse = mount.trace((0, 0, 7), (0, 0, -1))
    assert [span.paths for span in reverse] == [s.paths for s in reversed(spans)]


def test_transformed_curves_and_grazing():
    axis_x = PlanarPose((0, 0, 2), normal=(1, 0, 0), x_axis=(0, 1, 0))
    mount = Assembly((_part("tube", Cylinder(1, 6), 0, pose=axis_x), _part("ball", Sphere(1), 6)))
    assert [s.length_mm for s in mount.trace((0, 0, 0), (0, 0, 1))] == [1.0, 2.0, 2.0, 2.0]
    assert mount.trace((0, 1, 0), (0, 0, 1)) == ()
    assert mount.trace((0, 0, 2), (1, 0, 0))[0].length_mm == 3.0
    chord = mount.trace((0, 0.6, 4), (0, 0, 1))[-1]
    assert chord.length_mm == pytest.approx(1.6)
    assert mount.trace((0, 0, 6), (0, 0, 1))[0].paths == ("/ball",)


def test_section_in_arbitrary_plane_matches_trace():
    mount = Assembly((_part("base", Box((2, 2, 2)), 1), _part("ball", Sphere(1), 2)))
    # local horizontal is lab x and vertical is lab z
    plane = PlanarPose((0, 0, 0), normal=(0, -1, 0))
    labels = mount.section(plane, x_mm=[-2, 0, 2], y_mm=[-1, 0.5, 1.5, 2.5])
    np.testing.assert_array_equal(labels, [[-1, -1, -1], [-1, 0, -1], [-1, -2, -1], [-1, 1, -1]])
    assert list(mount.occurrences()) == ["/base", "/ball"]
    with pytest.raises(ValueError, match="unit"):
        mount.trace((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        mount.section(plane, x_mm=[np.nan], y_mm=[0])


def test_capability_report_and_trajectory_path():
    leaf = Placement(
        "plate",
        Box((1, 1, 1)),
        PlanarPose((0, 0, 10)),
        substance=SubstanceRef("medium", "aluminum"),
        role="filter",
    )
    mount = Assembly((leaf,))
    assert mount.filter_issues() == {}
    metadata = scene_payload(tuple(f.to_plate() for f in mount.to_filters()), None)
    assert metadata["filters"][0]["name"] == "/plate"
    mixed = Assembly(
        (leaf, _part("mask", Cylinder(1, 1), 5), _part("ball", Sphere(1), 3, role="filter"))
    )
    assert set(mixed.filter_issues()) == {"/mask", "/ball"}
    assert "transport" in mixed.filter_issues()["/mask"]
    assert "Sphere" in mixed.filter_issues()["/ball"]


def test_microscopic_cylinder_in_distant_assembly():
    mount = Assembly((_part("wire", Cylinder(1e-6, 2), 0),))
    spans = mount.trace((-1000, 0, 0), (1, 0, 0))
    assert spans[-1].paths == ("/wire",)
    assert spans[-1].length_mm == pytest.approx(2e-6, abs=2 * np.spacing(1000.0))
