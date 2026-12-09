"""HOPG mosaic as a named commercial grade (#1497): catalog, selection, identity."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite import Scene
from pyrite import Sweep as SceneSweep
from pyrite.beams import Beam, PointBunch, TransverseSpot
from pyrite.campaign.config import default_settings, material_sweep
from pyrite.campaign.identity_options import _CONTENT_KEY_DENYLIST
from pyrite.campaign.lowering import build_case
from pyrite.campaign.profiles import dataset_identity
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.detectors import EnergyBins
from pyrite.geometry import Footprint, Slab
from pyrite.materials import CATALOG
from pyrite.montecarlo.trajectories import case_digest

E_GRID = np.linspace(1000.0, 12000.0, 64)


def _sweep(material="hopg", **kw):
    return Sweep(
        material=material,
        thickness_ang=10000.0,
        beam=BeamSpec(energy_keV=30),
        tilt_deg=30.0,
        **kw,
        energy_bins=EnergyBins(cxr=E_GRID, brem=np.arange(0.0, 1000.0, 100.0)),
    )


def _identity(**overrides):
    sweep = material_sweep("hopg", **overrides)
    return dataset_identity("hopg", default_settings(), sweep, bremsstrahlung_model="eedl")


def test_catalog_hopg_names_its_cited_default_grade():
    spec = CATALOG.crystal("hopg")
    assert spec.mosaic_grade == "ZYB" and spec.mosaic_fwhm_deg == 0.8
    nominal = {name: grade.fwhm_deg for name, grade in spec.mosaic_grades.items()}
    assert nominal == {"ZYA": 0.4, "ZYB": 0.8, "ZYH": 3.5, "HAPG": 0.056}
    assert all(grade.source.strip() for grade in spec.mosaic_grades.values())
    assert not CATALOG.crystal("hbn").mosaic_grades


def test_unknown_grade_names_the_available_ones():
    with pytest.raises(ValueError, match=r"no mosaic grade 'ZYX' \(available: HAPG, ZYA"):
        CATALOG.crystal("hopg").grade_fwhm_deg("ZYX")
    with pytest.raises(ValueError, match="available: none"):
        _sweep(
            mosaic=True, material="si" if "si" in CATALOG.crystals else "mos2", mosaic_grade="ZYA"
        )


def test_sweep_grade_is_exclusive_with_an_explicit_fwhm():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _sweep(mosaic=True, mosaic_grade="ZYA", mosaic_fwhm_deg=0.4)
    with pytest.raises(ValueError, match="no mosaic grade"):
        _sweep(mosaic=True, mosaic_grade="zya")


@pytest.mark.parametrize("route", ["analytic", "mc", "mc-sampled"])
def test_grade_resolves_to_its_fwhm_and_is_recorded_on_the_case(route):
    graded = build_cases(_sweep(mosaic=True, mosaic_grade="ZYH", mosaic_route=route))[0]
    explicit = build_cases(_sweep(mosaic=True, mosaic_fwhm_deg=3.5, mosaic_route=route))[0]
    key = "mosaic_fwhm_rad" if route == "analytic" else "mosaic_mc_fwhm_rad"
    assert graded[key] == pytest.approx(np.deg2rad(3.5))
    assert graded["mosaic_grade"] == "ZYH" and "mosaic_grade" not in explicit
    rest = {k: v for k, v in graded.items() if k != "mosaic_grade"}
    assert case_digest(rest) == case_digest(explicit)
    assert "mosaic_grade" in _CONTENT_KEY_DENYLIST


def test_default_grade_and_perfect_crystal_keep_their_historical_cases():
    default = build_cases(_sweep(mosaic=True))[0]
    assert "mosaic_grade" not in default
    assert default["mosaic_mc_fwhm_rad"] == pytest.approx(np.deg2rad(0.8))
    perfect = build_cases(_sweep(mosaic_grade="ZYH"))[0]
    assert "mosaic_grade" not in perfect and perfect["mosaic_mc_fwhm_rad"] is None


def test_identity_is_divergence_only():
    default = _identity(mosaic=True)
    assert "mosaic_grade" not in default["resolved_parameters"]["sweep"]
    zyb = _identity(mosaic=True, mosaic_grade="ZYB")
    zya = _identity(mosaic=True, mosaic_grade="ZYA")
    payload = zya["resolved_parameters"]["sweep"]
    assert payload["mosaic_grade"] == "ZYA" and payload["mosaic_grade_fwhm_deg"] == 0.4
    digests = {d["parameter_sha256"] for d in (default, zyb, zya)}
    assert len(digests) == 3


def test_grade_without_mosaic_does_not_split_identity():
    perfect = _identity()
    graded = _identity(mosaic_grade="ZYH")
    assert perfect["parameter_sha256"] == graded["parameter_sha256"]
    assert "mosaic_grade" not in graded["resolved_parameters"]["sweep"]


def test_grade_is_keyword_only():
    positional = [f for f in Sweep.__dataclass_fields__.values() if f.name == "mosaic_grade"]
    assert positional[0].kw_only


def test_public_scene_sweep_lowers_grades_at_fixed_geometry():
    beam = Beam(energy_keV=30, transverse=TransverseSpot(fwhm_x_mm=1), longitudinal=PointBunch())
    scene = Scene(beam, Slab("hopg", footprint=Footprint(5, 5), mosaic=True))
    cases = SceneSweep(scene, {"target.mosaic_grade": ["ZYA", "ZYB", "ZYH"]}).cases()
    assert [case["crystal"] for case in cases] == ["hopg"] * 3
    assert [case["mosaic_grade"] for case in cases] == ["ZYA", "ZYB", "ZYH"]
    widths = [case["mosaic_mc_fwhm_rad"] for case in cases]
    np.testing.assert_allclose(np.rad2deg(widths), [0.4, 0.8, 3.5])
    assert all(case["inelastic_model"] == cases[0]["inelastic_model"] for case in cases)


def test_public_target_measured_width_conflicts_and_mosaic_gate():
    beam = Beam(energy_keV=30, transverse=TransverseSpot(fwhm_x_mm=1), longitudinal=PointBunch())
    target = Slab("hopg", footprint=Footprint(5, 5))
    measured = build_case(Scene(beam, replace(target, mosaic=True, mosaic_fwhm_deg=0.4)))
    assert measured["mosaic_mc_fwhm_rad"] == pytest.approx(np.deg2rad(0.4))
    plain = build_case(Scene(beam, replace(target, mosaic_grade="ZYA")))
    assert "mosaic_grade" not in plain and plain["mosaic_mc_fwhm_rad"] is None
    with pytest.raises(ValueError, match="mutually exclusive"):
        replace(target, mosaic_grade="ZYA", mosaic_fwhm_deg=0.4)
    with pytest.raises(ValueError, match="no mosaic grade"):
        build_case(Scene(beam, replace(target, mosaic_grade="bad")))
