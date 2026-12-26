"""Explicit scale, provenance and shell diagnostics on small STL fixtures."""

import hashlib
import struct

import numpy as np
import pytest

from pyrite.campaign.stl import inspect_stl

_POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
_FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
_TETRA = _POINTS[_FACES]


def _binary(triangles):
    # Legal binary headers can start with "solid". Zero stored normals
    # deliberately force the inspector to use actual vertex winding.
    return struct.pack("<80sI", b"solid tetra", len(triangles)) + b"".join(
        struct.pack("<3f9fH", 0.0, 0.0, 0.0, *tri.ravel(), 0) for tri in triangles
    )


def _ascii(triangles):
    lines = ["solid test"]
    for tri in triangles:
        lines.extend(("facet normal 0 0 0", "outer loop"))
        lines.extend("vertex " + " ".join(map(str, point)) for point in tri)
        lines.extend(("endloop", "endfacet"))
    return ("\n".join(lines) + "\nendsolid test\n").encode("ascii")


@pytest.mark.parametrize("encode", [_ascii, _binary])
def test_tetrahedron_roundtrip(tmp_path, encode):
    path = tmp_path / "part.stl"
    raw = encode(_TETRA)
    path.write_bytes(raw)
    mesh = inspect_stl(path, mm_per_unit=10)
    assert mesh.source_sha256 == hashlib.sha256(raw).hexdigest()
    assert mesh.digest() == inspect_stl(path, mm_per_unit=10.0).digest()
    assert mesh.digest() != inspect_stl(path, mm_per_unit=1.0).digest()
    assert len(mesh.vertices_mm) == 4
    np.testing.assert_array_equal(mesh.vertices_mm[mesh.faces], _TETRA * 10)
    np.testing.assert_array_equal(mesh.bounds_mm, [[0, 0, 0], [10, 20, 30]])
    for values in (mesh.vertices_mm, mesh.faces, mesh.bounds_mm):
        assert not values.flags.writeable


@pytest.mark.parametrize("scale", [True, 0, -1, float("inf"), float("nan"), "mm"])
def test_bad_scale_before_reading(tmp_path, scale):
    with pytest.raises((TypeError, ValueError), match="mm_per_unit"):
        inspect_stl(tmp_path / "missing.stl", mm_per_unit=scale)


@pytest.mark.parametrize(
    ("triangles", "reason"),
    [
        (_TETRA[1:], "closed"),
        (_TETRA[:, ::-1], "outward"),
        (np.concatenate((_TETRA[:1, ::-1], _TETRA[1:])), "winding"),
        (np.concatenate((_TETRA, _TETRA[:1])), "manifold"),
        (np.concatenate((_TETRA, _TETRA + 10)), "connected"),
        (np.concatenate((_TETRA, -_TETRA[:, ::-1])), "manifold"),
        (_TETRA * 0.0, "degenerate"),
        (_TETRA * np.nan, "finite"),
    ],
)
def test_invalid_shell(tmp_path, triangles, reason):
    path = tmp_path / "invalid.stl"
    path.write_bytes(_binary(triangles))
    with pytest.raises(ValueError, match=reason):
        inspect_stl(path, mm_per_unit=1)


@pytest.mark.parametrize(
    "bad",
    [
        _binary(_TETRA)[:-1],
        _ascii(_TETRA).replace(b"endloop", b"bogus"),
        b"solid x\nendsolid x\n",
        b"",
    ],
)
def test_bad_syntax(tmp_path, bad):
    path = tmp_path / "broken.stl"
    path.write_bytes(bad)
    with pytest.raises(ValueError, match="STL"):
        inspect_stl(path, mm_per_unit=1)


def test_ascii_far_from_origin_rejects_unwelded_gap(tmp_path):
    # Origin-based volume sums lose precision under a large common translation.
    points = _TETRA + 1e10
    path = tmp_path / "translated.stl"
    path.write_bytes(_ascii(points))
    snapshot = inspect_stl(path, mm_per_unit=1)
    np.testing.assert_array_equal(snapshot.vertices_mm[snapshot.faces], points)
    path.write_bytes(_ascii(points).replace(b"solid test", b"solid revised"))
    assert inspect_stl(path, mm_per_unit=1).digest() != snapshot.digest()
    points[0, 0, 0] = np.nextafter(points[0, 0, 0], np.inf)
    path.write_bytes(_ascii(points))
    with pytest.raises(ValueError, match="closed"):
        inspect_stl(path, mm_per_unit=1)


def test_empty_or_misdeclared_binary_count(tmp_path):
    path = tmp_path / "truncated.stl"
    for raw in (struct.pack("<80sI", b"shell", 0), _binary(_TETRA)[:-50]):
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="binary STL"):
            inspect_stl(path, mm_per_unit=1)


def test_trimesh_placed_bounds_volume_and_chord(tmp_path):
    """Compare a reviewed inspection with an independently placed tetrahedron."""
    from pyrite.campaign import cad
    from pyrite.materials.catalog import load_material_catalog

    trimesh = pytest.importorskip("trimesh")
    path = tmp_path / "part.stl"
    raw = _binary(_TETRA)
    path.write_bytes(raw)
    data = cad.inspect_stl_part(path, mm_per_unit=2)
    # Cycle the local axes onto lab y, z, x and translate the file origin.
    data["nodes"]["/1"]["lab_mm"] = [[0, 0, 1, 10], [1, 0, 0, 20], [0, 1, 0, 30]]
    reference = trimesh.Trimesh(
        vertices=[[10, 20, 30], [10, 22, 30], [10, 20, 34], [16, 20, 30]],
        faces=_FACES.copy(),
        process=False,
        validate=False,
    )
    assert reference.is_watertight and reference.is_winding_consistent
    report = cad.inspection_report(data)["occurrences"]["/1"]
    np.testing.assert_array_equal(report["bounds_mm"], reference.bounds)
    assert report["volume_mm3"] == reference.volume == 8

    bindings = cad.binding_template(data)
    bindings["assignments"]["/1"] = {
        "path": "/part",
        "role": "transport",
        "substance": {"kind": "medium", "key": "aluminum"},
    }
    catalog = load_material_catalog()
    saved = cad.freeze_inspection(data, bindings, catalog=catalog)
    origin = (9, 20.5, 31)
    vacuum, body = cad.trace_inspection(saved, origin, (1, 0, 0), catalog=catalog)
    assert (vacuum.paths, body.paths) == ((), ("/part",))

    # Two transverse plane cuts give the x-line's hits without a ray index.
    section = trimesh.intersections.mesh_plane(reference, (0, 0, 1), origin)
    hits, _ = trimesh.intersections.plane_lines(origin, (0, 1, 0), section.swapaxes(0, 1))
    # Allow roundoff in the well-conditioned binary64 section interpolation.
    np.testing.assert_allclose(
        [body.start_mm, body.end_mm], hits[hits[:, 0].argsort()], rtol=0, atol=32 * np.spacing(34.0)
    )
    assert saved["geometry"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert path.read_bytes() == raw


def test_trimesh_closed_shell_with_one_reversed_face_is_rejected(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    faces = _FACES.copy()
    faces[0] = faces[0, ::-1]
    path = tmp_path / "reversed.stl"
    raw = _binary(_POINTS[faces])
    path.write_bytes(raw)
    reference = trimesh.Trimesh(vertices=_POINTS.copy(), faces=faces, process=False, validate=False)
    assert reference.is_watertight and not reference.is_winding_consistent
    with pytest.raises(ValueError, match="winding"):
        inspect_stl(path, mm_per_unit=2)
    assert path.read_bytes() == raw
