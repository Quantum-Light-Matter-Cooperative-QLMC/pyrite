"""Experimental occurrence binding, placement and geometry manifest contract."""

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Cylinder, Placement, Sphere, SubstanceRef
from pyrite.units import Q_

SI = SubstanceRef("crystal", "silicon")
AL = SubstanceRef("medium", "aluminum")


def test_shared_definition_with_independent_bindings_and_local_frames():
    foil = Box(Q_([5000, 1000, 10], "um"))
    items = [
        Placement("front", foil, PlanarPose((2, 0, 1)), substance=SI, role="filter", label="foil"),
        Placement(
            "rear",
            foil,
            PlanarPose((0, 1, 3), x_axis=(0, 1, 0)),
            substance=AL,
            role="filter",
            label="foil",
        ),
    ]
    stage = Assembly(items)
    items.clear()
    pose = PlanarPose(center=Q_([1, 2, 3], "cm"), x_axis=(0, 1, 0))
    assembly = Assembly((Placement("stage", stage, pose),))
    restored = Assembly.from_manifest(json.loads(json.dumps(assembly.to_manifest())))
    assert restored == assembly
    assert restored.digest() == assembly.digest()
    front, rear = restored.occurrences().values()
    assert front.item is rear.item
    assert front.item.size_mm == (5.0, 1.0, 0.01)
    assert front.pose.center_mm == (10.0, 22.0, 31.0)
    assert rear.pose.center_mm == (9.0, 20.0, 33.0)
    assert rear.pose.x_axis == (-1.0, 0.0, 0.0)
    assert front.substance == SI and rear.substance == AL
    assert restored.filter_path("/stage/rear") == "filters[1]"
    with pytest.raises(KeyError):
        restored.filter_path("/stage/foil")
    with pytest.raises(FrozenInstanceError):
        foil.size_mm = (1, 2, 3)


def test_content_digest_and_labels():
    leaf = Placement("part", Sphere(1), substance=SI, role="transport")
    original = Assembly((leaf,))
    assert Assembly((replace(leaf, label="other"),)).digest() == original.digest()
    for change in (dict(substance=AL), dict(item=Sphere(2)), dict(pose=PlanarPose((1, 0, 0)))):
        assert Assembly((replace(leaf, **change),)).digest() != original.digest()


def test_reused_subassembly_has_stable_paths():
    part = Placement("foil", Cylinder(Q_(1, "cm"), Q_(25, "um")), substance=SI, role="transport")
    stage = Assembly((part,))
    scene = Assembly((Placement("left", stage), Placement("right", stage, PlanarPose((10, 0, 0)))))
    assert list(scene.occurrences()) == ["/left/foil", "/right/foil"]
    assert part.item.radius_mm == 10
    assert part.item.length_mm == pytest.approx(0.025)
    assert Assembly.from_manifest(scene.to_manifest()) == scene
    with pytest.raises(ValueError, match="/left/foil"):
        scene.to_filters()


def test_reject_invalid_bindings_and_manifest():
    box = Box((1, 2, 3))
    leaf = Placement("part", box, substance=SI, role="filter")
    with pytest.raises(ValueError, match="duplicate"):
        Assembly((leaf, leaf))
    with pytest.raises(ValueError, match="role"):
        Placement("part", box, substance=SI)
    with pytest.raises(ValueError, match="substance"):
        Placement("part", box, role="filter")
    with pytest.raises(ValueError, match="key"):
        replace(leaf, key="a/b")
    with pytest.raises(ValueError, match="Box"):
        Assembly((replace(leaf, item=Sphere(1)),)).to_filters()
    with pytest.raises(ValueError, match="cycle"):
        Assembly.from_manifest(
            {
                "schema": "pyrite.assembly.v1",
                "definitions": {
                    "root": {"kind": "assembly", "placements": [{"key": "loop", "ref": "root"}]}
                },
            }
        )
    data = Assembly((leaf,)).to_manifest()
    with pytest.raises(ValueError, match="schema"):
        Assembly.from_manifest(dict(data, schema="unsupported"))
    with pytest.raises(ValueError, match="unknown"):
        Assembly.from_manifest(dict(data, units="cm"))


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, True, "1", [1]])
def test_invalid_lengths(value):
    with pytest.raises((TypeError, ValueError)):
        Sphere(value)
    with pytest.raises((TypeError, ValueError)):
        Box((1, 2, value))
    with pytest.raises((TypeError, ValueError)):
        Cylinder(1, value)


def test_sharing_vs_copying_definition_keeps_digest():
    part = Placement("a", Sphere(1), substance=SI, role="transport")
    shared = Assembly((part, replace(part, key="b")))
    copied = Assembly((part, replace(part, key="b", item=Sphere(1))))
    assert shared.digest() == copied.digest()


def test_manifest_rejects_dangling_unused_and_misnormalized_records():
    mount = Assembly((Placement("ball", Sphere(1), substance=SI, role="transport"),))
    data = mount.to_manifest()
    row = data["definitions"]["root"]["placements"][0]
    row["pose"]["normal"] = [0, 0, 3]
    with pytest.raises(ValueError, match="unit vector"):
        Assembly.from_manifest(data)
    row["ref"] = "missing"
    with pytest.raises(ValueError, match="unknown definition"):
        Assembly.from_manifest(data)
    data = mount.to_manifest()
    data["definitions"]["unused"] = {"kind": "sphere", "radius_mm": 42}
    with pytest.raises(ValueError, match="unused"):
        Assembly.from_manifest(data)
    assert mount.occurrences()["/ball"].pose.normal == (0.0, 0.0, 1.0)
