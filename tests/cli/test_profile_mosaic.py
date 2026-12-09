"""Grade selection through the CLI and normal named-profile case construction."""

import json

import numpy as np
import pytest
import tomlkit

from pyrite._catalog_layout import bundled_catalog, read_text
from pyrite.campaign.config import material_sweep
from pyrite.campaign.sweep import build_cases
from pyrite.cli.commands import material, profile
from tests.helpers.cli import assert_clean_result, invoke


@pytest.fixture
def catalog_path(tmp_path, monkeypatch):
    path = tmp_path / "catalog.toml"
    document = tomlkit.parse(read_text(bundled_catalog()))
    document["targets"] = {
        **document["targets"],
        "fixed": {
            "kind": "slab",
            "material": "hopg",
            "mosaic": True,
            "thickness_ang": 20000.0,
            "tilt_deg": 45.0,
            "tilt_azim_deg": 180.0,
        },
    }
    document["profiles"]["trajectory_demo"]["targets"] = {"hopg": "fixed"}
    path.write_text(tomlkit.dumps(document))
    monkeypatch.setenv("PYRITE_CATALOG", str(path))
    return path


def test_named_profile_grade_selection(catalog_path):
    original = catalog_path.read_text()
    args = ["set", "trajectory_demo", "--mosaic-grade", "ZYA"]
    preview = invoke(profile.command, [*args, "--dry-run"])
    assert_clean_result(preview)
    assert '+mosaic_grade = "ZYA"' in preview.stdout
    assert catalog_path.read_text() == original
    assert_clean_result(invoke(profile.command, args))

    summary = invoke(profile.command, ["show", "trajectory_demo", "-o", "json"])
    assert_clean_result(summary)
    mosaic = json.loads(summary.stdout)["payload"]["mosaic"]
    assert mosaic["materials"]["hopg"] == {
        "enabled": True,
        "effective_grade": "ZYA",
        "effective_fwhm_deg": 0.4,
    }
    sweep = material_sweep("hopg", catalog_profile="trajectory_demo")
    case = build_cases(sweep)[0]
    assert case["crystal"] == "hopg" and case["mosaic_grade"] == "ZYA"
    assert case["mosaic_mc_fwhm_rad"] == pytest.approx(np.deg2rad(0.4))

    for flags, message in (
        (["--mosaic-grade", "unknown"], "has no mosaic grade"),
        (["--mosaic-grade", "ZYH", "--mosaic-fwhm-deg", "0.6"], "mutually exclusive"),
    ):
        result = invoke(profile.command, ["set", "trajectory_demo", *flags, "--dry-run"])
        assert result.exit_code != 0
        assert message in result.output
    assert_clean_result(
        invoke(profile.command, ["set", "trajectory_demo", "--mosaic-fwhm-deg", "0.6"])
    )
    measured = material_sweep("hopg", catalog_profile="trajectory_demo")
    assert measured.mosaic_grade is None and measured.mosaic_fwhm_deg == 0.6
    assert_clean_result(
        invoke(profile.command, ["set", "trajectory_demo", "--mosaic-grade", "none"])
    )
    default = material_sweep("hopg", catalog_profile="trajectory_demo")
    assert default.mosaic_grade is None and default.mosaic_fwhm_deg is None


def test_material_show_reports_nominal_grades(catalog_path):
    result = invoke(material.command, ["show", "hopg", "-o", "json"])
    assert_clean_result(result)
    mosaic = json.loads(result.stdout)["payload"]["mosaic"]
    assert mosaic["default"] == "ZYB"
    assert {name: row["fwhm_deg"] for name, row in mosaic["grades"].items()} == {
        "ZYA": 0.4,
        "ZYB": 0.8,
        "ZYH": 3.5,
        "HAPG": 0.056,
    }
    assert all(row["source"] for row in mosaic["grades"].values())
