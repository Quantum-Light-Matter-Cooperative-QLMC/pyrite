"""Diagnostic #585 cases distinguish missing pairs from missing optical data."""

import json
from pathlib import Path

import pytest

from checks.channeling_submev_width import response, screen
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
