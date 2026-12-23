"""Finite-current overlap and separate TR integration for #585."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from checks.channeling_submev_slab import integrate, overlap
from checks.channeling_submev_width import diamond_variants, response
from pyrite._util.hashing import file_sha256
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.channeling import longitudinal_kinematics


@pytest.mark.parametrize(
    "epsilon,expected",
    [
        (1, 0.771963294419738),
        (2 + 0.1j, 0.075520191718183),
        (0.1, 0.025130842312121),
        (complex(0.1, -0.0), 0.025130842312121),
        (0.92 + 0.03j, 0.598306687579875),
    ],
)
def test_boundary_solution(epsilon, expected):
    # Independent field integration in cr-submev-slab-overlap, absolute
    # quadrature target 1e-14 plus rounding of the published constants.
    assert overlap(25, epsilon, 0.8, 0.86, 6, 80) == pytest.approx(expected, abs=2e-14)


def test_vacuum_formation_and_matched_limit():
    energy = np.array([40.0, 80.0, 120.0])
    mu = 0.75
    phase = (energy * (1 / 0.8 - mu) - 8 / 0.8) * 500 / HBARC_EV_ANG
    expected = 0.5 * (1 + mu**2) * np.sinc(phase / (2 * np.pi)) ** 2
    np.testing.assert_allclose(overlap(energy, 1, mu, 0.8, 8, 50), expected, atol=1e-14)
    assert overlap(40, 1, 1, 0.75, 10, 100) == pytest.approx(1)


def test_thin_and_strongly_absorbing_limits():
    mu = np.array([0.3, 0.7, 1.0])
    np.testing.assert_allclose(overlap(80, 2 + 1j, mu, 0.8, 12, 0), 0.5 * (1 + mu**2), atol=1e-14)
    with np.errstate(over="raise", invalid="raise"):
        thick = overlap(80, 2 + 1j, mu, 0.8, 12, 1e5)
        doubled = overlap(80, 2 + 1j, mu, 0.8, 12, 2e5)
    # Only the exit region contributes, while normalization scales as d².
    np.testing.assert_allclose(doubled, thick / 4, rtol=1e-11)
    with pytest.raises(ValueError, match="passive"):
        overlap(80, 2 - 1j, mu, 0.8, 12, 50)


def test_cone_average_and_separate_tr_in_vacuum():
    optics = replace(
        response("diamond"), segments=((np.array([30.0, 50.0]), np.ones(2, dtype=complex)),)
    )
    result = integrate(optics, np.array([10.0]), 0.8, 0.0, 0.25, 2, 4)
    c = np.cos(0.25)
    assert result["film_mean"] == pytest.approx([0.5 * (1 + (1 + c + c**2) / 3)])
    assert result["film_over_vacuum"] == [1.0]
    assert result["tr_photons_per_electron"] == pytest.approx(0.0, abs=1e-25)


def test_inputs_and_refinement_record():
    folder = Path(__file__).resolve().parents[2] / "docs/validation/check-records/channeling-submev"
    record = json.loads((folder / "diamond-slab.json").read_text())
    assert record["source_width_sha256"] == file_sha256(folder / "planar-width.json")
    assert record["optical_sha256"] == response("diamond").source_sha256
    assert record["blocks"] == list(range(4, 13))
    for case in record["cases"]:
        assert set(case["sensitivity"]) == {"n_up", "n_down", "k_up", "k_down"}
        # Require <0.1% numerical sensitivity for the three-digit comparison.
        for field in ("film_over_vacuum", "tr_photons_per_electron"):
            values = [row[field] for row in case["quadrature"]]
            np.testing.assert_allclose(values[-2], values[-1], rtol=1e-3)
            np.testing.assert_allclose(values[1], values[2], rtol=1e-3)


def test_no_bulk_phase_match_and_replay_widest_cone():
    folder = Path(__file__).resolve().parents[2] / "docs/validation/check-records/channeling-submev"
    record = json.loads((folder / "diamond-slab.json").read_text())
    _, beta = longitudinal_kinematics(record["kinetic_keV"] * 1000)
    optics = response("diamond")
    for variant in (optics, *diamond_variants(optics).values()):
        # Componentwise upper corner bounds Re sqrt(epsilon) throughout
        # the passive piecewise-linear table, including between knots.
        eps = variant.segments[0][1]
        upper = np.sqrt(eps.real.max() + 1j * eps.imag.max()).real
        assert beta * upper < 1
    case = next(
        c for c in record["cases"] if c["thickness_nm"] == 100 and c["half_angle_rad"] == 0.25
    )
    reference = case["quadrature"][-1]
    actual = integrate(optics, record["gap_eV"], beta, 100, 0.25, 4, 12)
    # Same grid and material, allow only floating-point solver differences.
    for key in ("tr_photons_per_electron", "film_over_vacuum"):
        np.testing.assert_allclose(actual[key], reference[key], rtol=1e-10)
