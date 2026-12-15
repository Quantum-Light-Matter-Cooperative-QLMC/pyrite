"""3D preview surfaces share the section probes' lab-frame placements."""

import json
from collections import Counter

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Cylinder, Placement, Sphere, SubstanceRef
from pyrite.plots._assembly_mesh import assembly_meshes
from pyrite.plots.plotly.assembly import assembly_figure


def _fixture():
    pose = PlanarPose((10, 20, 30), normal=(1, 0, 0), x_axis=(0, 1, 0))
    parts = Assembly(
        tuple(
            Placement(
                key,
                shape,
                PlanarPose((0, 0, z)),
                substance=SubstanceRef("medium", "aluminum"),
                role="transport",
            )
            for key, shape, z in (
                ("plate", Box((4, 6, 2)), 0),
                ("pin", Cylinder(2, 4), 5),
                ("ball", Sphere(1), 10),
            )
        )
    )
    return Assembly((Placement("stage", parts, pose),))


@pytest.mark.parametrize("resolution", [8, 48])
def test_meshes_are_closed_outward_and_placed_once(resolution):
    assembly = _fixture()
    meshes = list(assembly_meshes(assembly, resolution=resolution))
    assert [block[0] for block in meshes] == list(assembly.occurrences())
    for (_, part, points, faces), size in zip(
        meshes, [(2, 4, 6), (4, 4, 4), (2, 2, 2)], strict=True
    ):
        np.testing.assert_allclose(np.ptp(points, axis=0), size, atol=1e-13)
        np.testing.assert_allclose(points.mean(axis=0), part.pose.center_mm, atol=1e-12)
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        assert (np.sum(normals * (a - part.pose.center_mm), axis=1) > 0).all()
        edges = Counter(
            (i, j) for face in faces for i, j in zip(face, np.roll(face, -1), strict=True)
        )
        assert all(count == edges[j, i] == 1 for (i, j), count in edges.items())


def test_figure_probe_matches_spans_and_embeds_local_script(tmp_path):
    scene = _fixture()
    before = scene.digest()
    figure = assembly_figure(scene, probe=((7, 20, 30), (1, 0, 0)), resolution=8)
    assert [t.name for t in figure.data[:3]] == list(scene.occurrences())
    frame = figure.layout.scene
    assert frame.aspectmode == "manual"
    # Includes the probe origin, excludes the 2D distance strip. Hiding the
    # pin and ball must never refit the remaining plate to a new lab frame.
    for axis, lo, hi in zip("xyz", (7, 18, 27), (21, 22, 33), strict=True):
        spec = frame[axis + "axis"]
        assert spec.autorange is False
        margin = (hi - lo) / 32
        np.testing.assert_allclose(spec.range, [lo - margin, hi + margin])
        assert frame.aspectratio[axis] / (hi - lo) == pytest.approx(1.75 / 14)
    assert figure.layout.meta["assembly_digest"] == before
    assert "aluminum" in figure.data[0].hovertemplate
    spans = scene.trace((7, 20, 30), (1, 0, 0))
    assert len(figure.data) == len(spans) + 4
    for trace, span in zip(figure.data[3:-1], spans, strict=True):
        np.testing.assert_allclose(
            np.column_stack((trace.x, trace.y, trace.z)), [span.start_mm, span.end_mm]
        )
    strip = figure.data[-1]
    np.testing.assert_allclose(strip.base, [s.entry_mm for s in spans])
    np.testing.assert_allclose(strip.x, [s.length_mm for s in spans])
    path = tmp_path / "preview.html"
    figure.write_html(path, include_plotlyjs=True)
    html = path.read_text()
    assert "<script src=" not in html and "Plotly.newPlot" in html
    assert json.loads(figure.to_json())["layout"]["meta"]["units"] == "mm"
    assert scene.digest() == before


def test_resolution_and_probe_refusals():
    with pytest.raises(ValueError, match="resolution"):
        assembly_figure(_fixture(), resolution=7)
    with pytest.raises(ValueError, match="unit"):
        assembly_figure(_fixture(), probe=((0, 0, 0), (0, 0, 0)))


def _plate():
    from pyrite.geometry import CSG

    bore = Cylinder(1, 8)
    shape = CSG("difference", Box((8, 8, 2)), bore, right_pose=PlanarPose((1, 0, 0)))
    return Assembly(
        (
            Placement(
                "plate",
                shape,
                PlanarPose((10, 0, 0)),
                substance=SubstanceRef("medium", "aluminum"),
                role="transport",
            ),
        )
    )


def test_optional_surface_dependency_does_not_block_analytic_queries(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "skimage.measure", None)
    assert _plate().trace((11, 0, -3), (0, 0, 1)) == ()
    with pytest.raises(ImportError, match="scikit-image"):
        assembly_figure(_plate())


def test_sampled_bore_and_outer_faces_at_two_resolutions():
    pytest.importorskip("skimage.measure")
    fixture = _plate()
    assert [s.length_mm for s in fixture.trace((6, 0, 0), (1, 0, 0))] == [4, 2, 2]
    for n in (24, 48):
        ((_, _, vertices, faces),) = assembly_meshes(fixture, resolution=n)
        np.testing.assert_allclose(vertices.min(axis=0), [6, -4, -1], atol=1e-12)
        np.testing.assert_allclose(vertices.max(axis=0), [14, 4, 1], atol=1e-12)
        # Every vertex on the open tunnel is within one grid diagonal of its analytic wall.
        wall = vertices[np.abs(vertices[:, 2]) < 0.5]
        radii = np.hypot(wall[:, 0] - 11, wall[:, 1])
        inner = radii[radii < 2]
        assert inner.size and np.max(abs(inner - 1)) <= np.sqrt(2) * 8 / n
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert np.sum(np.cross(b - a, c - a) * (a - [10, 0, 0])) > 0
        edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2)
    assert "sampled" in assembly_figure(fixture).layout.title.text.lower()


@pytest.mark.parametrize("compare", [False, True])
def test_registered_stl_preview_preserves_file_origin_and_reference(tmp_path, compare):
    from pyrite.campaign.stl import inspect_stl
    from pyrite.plots.plotly.assembly import stl_figure

    # A non-centered file in centimetres, with local z mapped onto lab x.
    vertices = [(1, 0, 0), (2, 0, 0), (1, 2, 0), (1, 0, 3)]
    lines = ["solid part"]
    for face in [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]:
        lines.extend(["facet normal 0 0 0", "outer loop"])
        lines.extend("vertex {} {} {}".format(*vertices[i]) for i in face)
        lines.extend(["endloop", "endfacet"])
    path = tmp_path / "part.stl"
    path.write_text("\n".join([*lines, "endsolid part"]))
    mesh = inspect_stl(path, mm_per_unit=10)
    pose = PlanarPose((40, 0, 0), normal=(1, 0, 0), x_axis=(0, 1, 0))
    scene = _fixture() if compare else None
    view = stl_figure(mesh, pose=pose, reference=scene)
    trace = view.data[-1]
    assert "unbound" in trace.name
    assert trace.meta["digest"] == mesh.digest()
    xyz = np.column_stack((trace.x, trace.y, trace.z))
    np.testing.assert_array_equal(xyz.min(axis=0), [40, 10, 0])
    np.testing.assert_array_equal(xyz.max(axis=0), [70, 20, 20])
    assert view.layout.scene.xaxis.range[1] > 70
    if scene is not None:
        assert view.layout.meta["assembly_digest"] == scene.digest()
        assert view.layout.scene.xaxis.range[0] < 9
    else:
        assert len(view.data) == 1
        assert "assembly_digest" not in view.layout.meta
