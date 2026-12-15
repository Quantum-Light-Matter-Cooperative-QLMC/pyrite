"""Exact knot geometry survives placement and both display backends."""

import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pytest

from pyrite.campaign.assembly import Assembly, Placement, ProfileSlab
from pyrite.detectors import PlanarPose
from pyrite.geometry import SubstanceRef
from pyrite.plots._assembly_mesh import assembly_meshes
from pyrite.plots.assembly_vtk import export_assembly_vtm
from pyrite.plots.plotly.assembly import assembly_figure


def _scene(knots):
    shape = ProfileSlab(knots_mm=knots, height_mm=4, back_mm=3)
    # local (x, y, z) maps to lab (z, x, y) before translation
    pose = PlanarPose((10, 20, 30), normal=(1, 0, 0), x_axis=(0, 1, 0))
    plate = Placement(
        "facet", shape, pose, substance=SubstanceRef("medium", "aluminum"), role="transport"
    )
    return Assembly((plate,))


_PROFILE = ((-2, 0), (-1, 1), (0, -1), (3, 2))


@pytest.mark.parametrize(("knots", "volume"), [(_PROFILE, 52), (((-2, 0), (3, 0)), 60)])
def test_closed_oriented_surface_and_volume(knots, volume):
    scene = _scene(knots)
    ((_, _, vertices, faces),) = assembly_meshes(scene, resolution=8)
    # For the corrugated case the trapezoids have areas 2.5, 3 and 7.5 mm².
    edges = Counter((i, j) for face in faces for i, j in zip(face, np.roll(face, -1), strict=True))
    assert all(count == edges[j, i] == 1 for (i, j), count in edges.items())
    assert len(vertices) - len(edges) // 2 + len(faces) == 2
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    assert (np.linalg.norm(normals, axis=1) > 0).all()
    assert np.sum(normals * (a - [10, 20, 30])) / 6 == volume
    expected = {(10 + z, 20 + x, 30 + y) for x, front in knots for z in (front, 3) for y in (-2, 2)}
    assert set(map(tuple, vertices)) == expected


def test_plotly_and_vtk_share_exact_placed_profile(tmp_path):
    assembly = _scene(_PROFILE)
    fig = assembly_figure(assembly, resolution=8)
    trace = fig.data[0]
    assert trace.name == "/facet"
    assert not fig.layout.meta["sampled_csg"]
    points = np.column_stack((trace.x, trace.y, trace.z))
    np.testing.assert_array_equal(points.min(axis=0), [9, 18, 28])
    np.testing.assert_array_equal(points.max(axis=0), [13, 23, 32])
    target = export_assembly_vtm(assembly, tmp_path / "surface.vtm", resolution=64)
    block = ET.parse(target).find(".//DataSet")
    assert block is not None and block.attrib["name"] == "/facet"
    piece = ET.parse(target.parent / block.attrib["file"])
    coords = piece.findtext(".//Points/DataArray")
    indices = piece.findtext(".//Polys/DataArray[@Name='connectivity']")
    assert coords and indices
    np.testing.assert_array_equal(np.fromstring(coords, sep=" ").reshape(-1, 3), points)
    np.testing.assert_array_equal(
        np.fromstring(indices, dtype=int, sep=" ").reshape(-1, 3),
        np.column_stack((trace.i, trace.j, trace.k)),
    )
