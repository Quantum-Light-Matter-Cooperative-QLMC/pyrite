"""Exploratory #522 sinks preserve energy references and resolve real band gaps."""

from dataclasses import replace

import numpy as np
import pytest

from checks.kephart_occupation import boundary_candidates
from pyrite.materials.channeling import planar_profile


@pytest.fixture(scope="module")
def profile():
    return planar_profile("silicon", (1, 1, 0), 293.15)


def test_angle_sink_has_barrier_limit_and_is_invariant_to_potential_zero(profile):
    base, _ = boundary_candidates(profile, 16.92e6, 16, [300.0], [1.0, 4.0], [])
    shifted = profile.potential_eV.copy()
    shifted[0] += 37.0
    moved, _ = boundary_candidates(
        replace(profile, potential_eV=shifted), 16.92e6, 16, [300.0], [1.0, 4.0], []
    )
    _, barrier = profile.extrema()
    assert base[1]["cutoff_eV"] == pytest.approx(barrier)
    for a, b in zip(base, moved, strict=True):
        assert b["margin_eV"] == pytest.approx(a["margin_eV"])
        assert b["cutoff_eV"] == pytest.approx(a["cutoff_eV"] + 37.0)
        assert b["critical_angle_rad"] == pytest.approx(a["critical_angle_rad"])
    # Relativistic limit: quadrupling energy halves the critical angle.
    high, _ = boundary_candidates(profile, 4 * 16.92e6, 16, [], [4.0], [])
    assert high[0]["critical_angle_rad"] / base[2]["critical_angle_rad"] == pytest.approx(
        0.5, rel=0.012
    )


def test_free_band_threshold_converges_in_basis_and_tightening_moves_it_up(profile):
    small, _ = boundary_candidates(profile, 16.92e6, 16, [], [], [0.1, 0.01])
    large, _ = boundary_candidates(profile, 16.92e6, 24, [], [], [0.1, 0.01])
    assert large[1]["margin_eV"] > large[0]["margin_eV"] > 0
    for a, b in zip(small, large, strict=True):
        # The onset is near the barrier; basis error must be small on the eV scale.
        assert a["cutoff_eV"] == pytest.approx(b["cutoff_eV"], abs=0.01)


def test_free_particle_spectrum_has_no_resolved_gaps(profile):
    flat = replace(profile, potential_eV=np.zeros_like(profile.potential_eV))
    boundaries, spectrum = boundary_candidates(flat, 16.92e6, 16, [], [], [0.01])
    assert spectrum is not None
    assert boundaries[0]["margin_eV"] > 0
    # Folded free parabolas touch exactly; tiny residuals are eigensolver roundoff.
    assert max(spectrum["gap_to_width"][:10]) < 1e-12


@pytest.mark.parametrize(
    "angles,gaps,message",
    [
        ([0.9], [], "critical-angle multiples must be finite"),
        ([np.nan], [], "critical-angle multiples must be finite"),
        ([], [0], "gap fractions must be finite and between 0 and 1"),
        ([], [1], "gap fractions must be finite and between 0 and 1"),
    ],
)
def test_invalid_threshold_is_rejected(profile, angles, gaps, message):
    with pytest.raises(ValueError, match=message):
        boundary_candidates(profile, 16.92e6, 16, [], angles, gaps)


def test_unresolved_threshold_requires_larger_basis(profile):
    with pytest.raises(ValueError, match="raise H"):
        boundary_candidates(profile, 16.92e6, 4, [], [], [0.01])


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "duplicate",
        "revision",
        "margin",
        "profile",
        "grid",
        "ratio",
        "nan",
        "boolean",
    ],
)
def test_production_comparison_requires_the_six_calibrated_cases(tmp_path, fault):
    import json
    from pathlib import Path

    from checks import kephart_occupation as kephart

    directory = (
        Path(__file__).parents[2] / "docs/validation/check-records/planar_fiber_runs/dm-a-scan"
    )
    paths = sorted(directory.glob("run-*-a4.125.json"))
    assert len(paths) == 4
    if fault == "missing":
        paths.pop()
    elif fault == "duplicate":
        paths.append(paths[0])
    elif fault:
        report = json.loads(paths[0].read_text())
        run = report["runs"][0]
        if fault == "revision":
            report["revision"] = "b" * 40
        elif fault == "margin":
            run["boundary"] = {"kind": "fixed_margin", "parameter": 300}
        elif fault == "profile":
            run["boundary"]["margin_eV"] = run["margin_eV"] = 300.0
        elif fault == "boolean":
            run["cases"][0]["detector_ratio"]["bound"] = True
        elif fault == "grid":
            run["dz_ang"] = 250
        else:
            run["cases"][0]["detector_ratio"]["bound"] = 1.21 if fault == "ratio" else np.nan
        paths[0] = tmp_path / "changed.json"
        paths[0].write_text(json.dumps(report))
    out = tmp_path / "comparison.json"
    status = kephart.main(["--check-production", *map(str, paths), "--out", str(out)])
    assert status == (0 if fault is None else 1)
    result = json.loads(out.read_text())
    assert result["passed"] == (fault is None)
    if fault is None:
        assert len(result["ratios"]) == 6
        assert result["ratios"]["si100_17"] == pytest.approx(0.8082, abs=5e-5)


def test_production_comparison_refuses_legacy_exception(tmp_path):
    from checks import kephart_occupation as kephart

    out = tmp_path / "verdict.json"
    with pytest.raises(SystemExit, match="2"):
        kephart.main(
            ["--check-production", "run.json", "--outlier", "si100_54:0.40", "--out", str(out)]
        )
    assert not out.exists()
