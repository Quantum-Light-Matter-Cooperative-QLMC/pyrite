"""The remaining-optimization screen must not time an unintended fallback."""

import runpy
from pathlib import Path

import numpy as np
import pytest

_CHECK = Path(__file__).resolve().parents[3] / "checks" / "brem_mixed_precision.py"


@pytest.fixture(scope="module")
def screen():
    return runpy.run_path(str(_CHECK))


@pytest.mark.parametrize(
    ("flags", "audit", "message"),
    [
        ({"p0_dielectric": True}, {}, "qualified shallow-node"),
        ({"p0_dielectric": True}, {"p0_dielectric_launches": 1}, "qualified shallow-node"),
        ({"compound_coefficients": True}, {}, "coefficient trial did not execute"),
        (
            {"compound_coefficients": True},
            {"compound_coefficient_launches": 1, "compound_coefficient_rows": 0},
            "admitted rows",
        ),
    ],
)
def test_trial_without_candidate_work_is_rejected(screen, flags, audit, message):
    with pytest.raises(RuntimeError, match=message):
        screen["_executed_route"](flags, audit)


def test_shallow_dielectric_route_retains_layered_general_escape(screen):
    key = "spectrum:1:0:1:0:general:slope:dielectric"
    flags = {
        "p0_attenuation": True,
        "p0_dielectric": True,
        "p0_coefficients": "slope",
        "escape_specialization": True,
    }
    audit = {
        "p0_kernel_variants": {key: 1},
        "p0_dielectric_launches": 1,
        "p0_attenuation_nodes": 4,
        "escape_geometry": {"general": 1, "single": 0},
    }
    assert screen["_executed_route"](flags, audit) == {key: 1}


def test_layered_auto_control_is_valid_outside_geometry_screen(screen):
    key = "band:shared_each:2:1:general"
    flags = screen["_PRODUCTION_AUTO"]
    audit = {
        "compound_launches": 1,
        "compound_kernel_variants": {key: 1},
        "escape_geometry": {"general": 1, "single": 0},
    }
    assert screen["_executed_route"](flags, audit) == {key: 1}
    with pytest.raises(RuntimeError, match="escape specialization"):
        screen["_executed_route"](flags, audit, require_geometry=True)


def test_compound_preparation_route_requires_its_preparation(screen):
    key = "band:shared_each:2:1:general:dielectric:coefficients"
    flags = {"compound_coefficients": True, "p0_dielectric": True}
    audit = {
        "compound_launches": 1,
        "compound_coefficient_launches": 1,
        "compound_coefficient_rows": 2,
        "p0_dielectric_launches": 1,
        "p0_attenuation_nodes": 2,
        "compound_kernel_variants": {key: 1},
    }
    assert screen["_executed_route"](flags, audit) == {key: 1}


def test_band_report_includes_rare_primary_and_variance_uncertainty(screen):
    # One dominant primary must remain visible even though its contribution
    # is finite and every input is nonnegative. Reordering keeps moments but
    # changes the reported primary ID.
    values = np.r_[np.ones(63), 1000.0]
    result = screen["_primary_statistics"](values)
    mean = values.mean()
    centered = values - mean
    second = np.sum(centered**2)
    assert result["histories"] == 64
    assert result["largest_primary"] == 63
    assert result["maximum_share"] == pytest.approx(1000 / values.sum())
    assert result["variance"] == pytest.approx(second / 63)
    assert result["rse"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(64) / mean)
    assert result["vov"] == pytest.approx(np.sum(centered**4) / second**2 - 1 / 64)
    assert screen["_primary_statistics"](values[::-1])["largest_primary"] == 0


def test_new_arms_compare_with_current_auto_control(screen):
    for phase in ("dielectric", "compound-preparation"):
        for arm in screen["PHASES"][phase].values():
            control = arm["_control"]
            assert control["p0_attenuation"]
            assert control["p0_depth_limit"] == 32
            assert control["p0_coefficients"] == "slope"
            assert control["compound"] == "shared_each"
            assert not control.get("p0_dielectric")
            assert not control.get("compound_coefficients")
