"""Assembly VTK interchange uses lab coordinates and private relative sidecars."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Cylinder, Placement, SubstanceRef
from pyrite.plots import assembly_vtk
from pyrite.plots.assembly_vtk import export_assembly_vtm


def _assembly():
    stock = SubstanceRef("medium", "not-in-catalog")
    plate = Placement(
        "plate",
        Box((2, 4, 6)),
        PlanarPose((1, 0, 0)),
        substance=stock,
        role="filter",
        label="A & B <foil>",
    )
    peg = Placement("pin", Cylinder(1, 2), substance=stock, role="transport")
    pose = PlanarPose((10, 20, 30), x_axis=(0, 1, 0))
    return Assembly((Placement("holder", Assembly((plate, peg)), pose),))


def _fields(tree):
    return {
        element.get("Name"): bytes(map(int, element.text.split())).removesuffix(b"\0").decode()
        for element in tree.iter("Array")
    }


def test_move_export_and_read_named_blocks(tmp_path):
    scene = _assembly()
    target = tmp_path / "source" / "mount.vtm"
    assert export_assembly_vtm(scene, target, resolution=12) == target
    folder = target.parent.rename(tmp_path / "copy")
    tree = ET.parse(folder / target.name)
    assert _fields(tree)["assembly_sha256"] == scene.digest()
    plate, pin = tree.iter("DataSet")
    for block, path, role in (
        (plate, "/holder/plate", "filter"),
        (pin, "/holder/pin", "transport"),
    ):
        assert block.get("name") == path
        relative = Path(block.attrib["file"])
        assert not relative.is_absolute() and ".." not in relative.parts
        piece = ET.parse(folder / relative)
        fields = _fields(piece)
        assert fields["frame"] == "lab" and fields["units"] == "mm"
        assert fields["assembly_sha256"] == scene.digest()
        assert fields["block"] == path
        assert fields["role"] == role
        assert fields["substance_kind"] == "medium" and fields["substance_key"] == "not-in-catalog"
        points = piece.find(".//Points/DataArray")
        assert points is not None and points.text is not None
        assert points.get("type") == "Float64"
        xyz = np.fromstring(points.text, sep=" ").reshape(-1, 3)
        if block is plate:
            assert fields["label"] == "A & B <foil>"
            np.testing.assert_array_equal(xyz.min(axis=0), [8, 20, 27])
            np.testing.assert_array_equal(xyz.max(axis=0), [12, 22, 33])
        else:
            surface = piece.find(".//Piece")
            assert surface is not None and surface.get("NumberOfPolys") == "48"


def test_refuse_existing_and_invalid_output(tmp_path):
    scene = _assembly()
    with pytest.raises(ValueError, match="vtm"):
        export_assembly_vtm(scene, tmp_path / "bad.vtp")
    target = tmp_path / "existing.vtm"
    target.write_text("original")
    with pytest.raises(FileExistsError):
        export_assembly_vtm(scene, target)
    assert target.read_text() == "original"
    assert list(tmp_path.iterdir()) == [target]


def test_publication_race_preserves_concurrent_output(tmp_path, monkeypatch):
    target = tmp_path / "scene.vtm"
    write = assembly_vtk._manifest

    def concurrent(*args, **kwargs):
        write(*args, **kwargs)
        target.write_text("concurrent")

    monkeypatch.setattr(assembly_vtk, "_manifest", concurrent)
    with pytest.raises(FileExistsError):
        export_assembly_vtm(_assembly(), target)
    assert target.read_text() == "concurrent"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_export_leaves_no_manifest_or_sidecars(tmp_path, monkeypatch):
    write = assembly_vtk._polydata

    def interrupted(*args, **kwargs):
        write(*args, **kwargs)
        raise OSError("interrupted")

    monkeypatch.setattr(assembly_vtk, "_polydata", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        export_assembly_vtm(_assembly(), tmp_path / "scene.vtm")
    assert not list(tmp_path.iterdir())


@pytest.mark.filterwarnings("error:The VTK reader")
def test_vtk_reader_loads_nested_paths_and_fields(tmp_path):
    pv = pytest.importorskip("pyvista")
    assembly = _assembly()
    scene = pv.read(export_assembly_vtm(assembly, tmp_path / "scene.vtm"))
    assert scene.field_data["assembly_sha256"][0] == assembly.digest()
    assert scene["/holder/plate"].n_cells == 12
    assert scene["/holder/pin"].field_data["role"][0] == "transport"
