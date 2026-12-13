"""Diagnostic #585 cases distinguish missing pairs from missing optical data."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from checks.channeling_submev_width import phase_matches, response, screen
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import longitudinal_kinematics, transverse_states


def test_tabulated_complex_index_and_band_limits():
    diamond = response("diamond")
    # First central n,k values (not the adjacent error columns), Allayarov et al.
    assert diamond.epsilon(29.861337) == pytest.approx((0.64675566 + 0.34190090j) ** 2)
    silicon = response("silicon")
    assert silicon.bands_eV[0][1] == pytest.approx(40, abs=0.001)
    with pytest.raises(ValueError, match="unsupported"):
        silicon.require_band(31, 43)
    with pytest.raises(ValueError, match="unsupported"):
        diamond.require_band(142, 189)


def test_no_bound_pair_has_no_width():
    profile = planar_profile("diamond", (1, 1, 1))
    gamma, _ = longitudinal_kinematics(100_000.0)
    assert transverse_states(profile, gamma, 0.0, 8).n_bound == 1
    row = screen(profile, response("diamond"), 100, 8, 4)
    assert row["pair_blocks"] == 0
    assert row["line"] is None


def test_partial_zone_and_partial_optical_coverage():
    row = screen(planar_profile("silicon", (1, 1, 1)), response("silicon"), 200, 8, 8)
    assert 0 < row["pair_blocks"] < row["n_cells"]
    line = row["line"]
    assert line["vacuum_forward_eV"] < 40 < line["vacuum_range_eV"][1]
    assert 0 < line["blocks_in_optical_band"] < row["pair_blocks"]
    assert 0 < line["transverse_fwhm_eV"] < line["gap_eV"]


def test_available_pair_outside_optical_band():
    row = screen(planar_profile("diamond", (1, 1, 1)), response("diamond"), 1000, 8, 4)
    assert row["pair_blocks"] == 4
    assert row["line"]["blocks_in_optical_band"] == 0


def test_record_matches_optical_fixtures_and_screen_grid():
    root = Path(__file__).resolve().parents[2]
    path = root / "docs/validation/check-records/channeling-submev/planar-width.json"
    cases = json.loads(path.read_text())["cases"]
    tables = {name: response(name) for name in ("silicon", "diamond")}
    assert {(row["crystal"], row["kinetic_keV"]) for row in cases} == {
        (name, energy) for name in tables for energy in (30, 50, 100, 200, 300, 500, 750, 1000)
    }
    for row in cases:
        table = tables[row["crystal"]]
        assert row["fixture_sha256"] == table.source_sha256
        assert tuple(row["optical_band_eV"]) == table.bands_eV[0]
        assert [(g["max_order"], g["n_cells"]) for g in row["bonding_charge"]] == [
            (8, 4),
            (8, 8),
            (12, 8),
            (12, 16),
        ]


def _optics(*segments):
    return replace(
        response("diamond"),
        segments=tuple(
            (np.array(energy, dtype=float), np.array(eps, dtype=complex))
            for energy, eps in segments
        ),
    )


@pytest.mark.parametrize("energy", [1.0, 2.0, 3.0])
def test_vacuum_knots_and_endpoints(energy):
    vacuum = _optics(([1, 2, 3], [1, 1, 1]))
    assert phase_matches(vacuum, energy * 0.25, 0.75) == pytest.approx([energy])
    assert phase_matches(vacuum, energy, 0) == [energy]


def test_forward_phase_uses_real_index_and_excludes_missing_intervals():
    eps = (1.5 + 0.3j) ** 2
    medium = _optics(([1, 8], [eps, eps]))
    assert phase_matches(medium, 1, 0.5) == pytest.approx([4])
    missing = _optics(([1, 3], [eps, eps]), ([5, 8], [eps, eps]))
    assert phase_matches(missing, 1, 0.5) == []


def test_two_roots_in_one_interval_even_with_same_endpoint_signs():
    # epsilon = 5E/8 - 1/4 gives n(2)=1 and n(4)=3/2.
    medium = _optics(([1, 5], [0.375, 2.875]))
    assert phase_matches(medium, 1, 0.5) == pytest.approx([2, 4])


def test_tangent_and_evanescent_limits():
    # E*(1-sqrt(E-1)/2) reaches its maximum of 1 at E=2 on this interval.
    tangent = _optics(([1.5, 3], [0.5, 2]))
    assert phase_matches(tangent, 1, 0.5) == pytest.approx([2])
    assert phase_matches(tangent, 1.001, 0.5) == []
    # Pure extinction has zero real wave number. This is only a phase match.
    assert phase_matches(_optics(([1, 5], [-1, -1])), 3, 0.5) == [3]


@pytest.mark.parametrize(("gap", "beta"), [(0, 0.1), (1, 1), (np.nan, 0.2), (1, -0.1)])
def test_invalid_phase_inputs(gap, beta):
    with pytest.raises(ValueError, match="gap"):
        phase_matches(response("diamond"), gap, beta)


def test_diamond_record_against_independent_sign_scan():
    # The tabulated 500 keV roots are separated, unlike the tangent fixture.
    # Bracket each directly in the optical response, without polynomial reduction.
    root = Path(__file__).resolve().parents[2]
    path = root / "docs/validation/check-records/channeling-submev/planar-width.json"
    case = next(
        row
        for row in json.loads(path.read_text())["cases"]
        if row["crystal"] == "diamond" and row["kinetic_keV"] == 500
    )
    phases = case["bonding_charge"][-1]["line"]["phase_diagnostics"]
    assert len(phases) == 9
    optics = response("diamond")
    _, beta = longitudinal_kinematics(500_000.0)
    knots = optics.segments[0][0]
    energies = np.r_[np.linspace(knots[:-1], knots[1:], 32, endpoint=False).T.ravel(), knots[-1]]
    index = np.sqrt(optics.epsilon(energies))
    phase = energies * (1 - beta * index.real)
    for block in phases:
        delta = phase - block["gap_eV"]
        crossings = np.flatnonzero(delta[:-1] * delta[1:] < 0)
        roots = block["forward_phase_matches_eV"]
        assert len(crossings) == len(roots)
        for i, value in zip(crossings, roots, strict=True):
            assert energies[i] < value < energies[i + 1]
    assert any(len(block["forward_phase_matches_eV"]) > 1 for block in phases)
    assert any(not block["forward_phase_matches_eV"] for block in phases)
