"""Frozen HOPG orientation and complete-primary checks for #1535.

Validation: line-scoring-roulette
Validation: mosaic-mc
Validation: mosaic-mc-sampled
Validation: detector-cone-variance-reduction
"""

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from tests.helpers import host_backend_only
from tests.montecarlo.runner.test_cone_split_option import (
    ORIENTATION_ROUTES,
    _orientation_split,
    _sampled_mosaic_split,
)
from tests.montecarlo.runner.test_split_line_roulette import _policy
from tests.montecarlo.runner.test_split_line_roulette_streamed import _assert_parity


def _case(sampled):
    case = _sampled_mosaic_split(24)
    if not sampled:
        case.pop("mosaic_mc_sampling")
    return {**case, "line_roulette": _policy(0.5)}


@pytest.mark.parametrize("sampled", [False, True])
def test_fixed_mosaic_streamed_matches_retained(sampled):
    case = _case(sampled)
    with bin_reduction_override("pairs"):
        with pytest.warns(ConeSplitLowGainWarning):
            transport = runner._transport_case(case, transport_core="per-electron")
        retained = runner._spectrum_case(case, transport)
        with pytest.warns(ConeSplitLowGainWarning):
            streamed = run_case_streamed(case, 8, transport_core="per-electron")
        analog = runner._spectrum_case(
            {k: v for k, v in case.items() if k != "line_roulette"}, transport
        )
    _assert_parity(streamed, retained)
    assert retained["line_roulette"]["added_mass_variance"] > 0
    for key in ("E_grid", "brem", "brem_wide", "spec_characteristic"):
        np.testing.assert_array_equal(retained[key], analog[key])


def _direct_primary(case, transport, parent, tilts):
    """Score one parent and each descendant separately at explicit miscuts."""
    from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS

    grid = transport["E_grid"]
    primary = transport["segs"]
    record = primary.get("cone_split")
    members = [(primary, parent, 1.0)]
    if record is not None:
        for copy in np.flatnonzero(record["parent"] == parent):
            members.append((record["copies"], copy, record["weight"][copy]))
    spec = np.zeros_like(grid)
    mass = 0.0
    for segments, index, weight in members:
        mask = segments["electron_id"] == index
        if not mask.any():
            continue
        rows = dict(segments)
        rows.pop("cone_split", None)
        for field in _SEG_ARRAYS:
            if field in rows:
                rows[field] = rows[field][mask]
        for dx, dy in tilts:
            miscut = (np.hypot(dx, dy), np.arctan2(-dx, dy))
            audit = {"start_eV": grid[0], "stop_eV": grid[-1]}
            value = runner._cxr_for_segments(
                rows,
                grid,
                {**case, "recip_miscut_rad": miscut},
                transport["n_hat"],
                None,
                None,
                Ne=segments["Ne"],
                truncation_audit=audit,
            )
            spec += weight * segments["Ne"] * value / len(tilts)
            mass += weight * audit.get("line_mass", 0.0) / len(tilts)
    return mass, spec


def _explicit_tilts(case):
    from pyrite.montecarlo.spectrum.cxr._mosaic_sampled import history_tilts

    n = case["Ne"]
    width = case.get("mosaic_mc_fwhm_rad")
    if not width:
        return np.zeros((n, 1, 2))
    if case.get("mosaic_mc_sampling") == "history":
        tilts = history_tilts(case["seed"], np.arange(n), width, 2)
    else:
        # Two-point Gaussian quadrature has equal weights at +/- one sigma.
        sigma = width / np.sqrt(8 * np.log(2))
        tilts = [sigma * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])] * n
    return tilts


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("hkl", [(0, 0, 2), (1, 0, 0)])
@host_backend_only("explicit miscuts use host fp64 reductions")
def test_frozen_primary_reconstruction(sampled, hkl, split):
    from pyrite._line_roulette import LineRoulette
    from tests.montecarlo.spectrum.test_line_roulette import _score

    n = 12
    case = {**_case(sampled), "Ne": n, "Ne_brem": n, "hkl_list": [hkl, tuple(-i for i in hkl)]}
    if split:
        with pytest.warns(ConeSplitLowGainWarning):
            transport = runner._transport_case(case, transport_core="per-electron")
        assert transport["segs"]["cone_split"]["weight"].size
    else:
        case.pop("cone_split")
        case["line_roulette"] = LineRoulette(floor=0.5, pilot_histories=2).to_dict()
        transport = runner._transport_case(case, transport_core="per-electron")
    tilts = _explicit_tilts(case)
    direct = dict(case)
    for key in ("line_roulette", "cone_split", "mosaic_mc_sampling", "mosaic_mc_fwhm_rad"):
        direct.pop(key, None)
    screen = LineScreen(case, n)
    with bin_reduction_override("pairs"), np.errstate(over="ignore"):
        actual = _score(case, transport, screen)
        values = [_direct_primary(direct, transport, i, tilts[i]) for i in range(n)]
    mass = np.array([v[0] for v in values])
    spectra = np.array([v[1] for v in values])
    assert mass.sum() > 0
    np.testing.assert_allclose(screen.mass, mass, rtol=1e-10, atol=1e-12 * mass.max())
    expected = (screen.kept / screen.probability) @ spectra / n
    assert expected.max() > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9 * expected.max())
    _check_conditional_moments(screen, mass)


def _check_conditional_moments(screen, mass):
    """Freeze transport and crystal draws. Vary only the roulette seed."""
    from pyrite.montecarlo.runner.line_roulette import roulette_uniforms

    variance = (1 / screen.probability - 1) @ mass**2
    assert variance > 0
    assert screen.record()["added_mass_variance"] == pytest.approx(variance, rel=1e-9, abs=0)
    # At floor 1/2, the centered estimator is a sum of independent +/- masses.
    # Its fourth moment is at most 3 variance**2. Allow six standard errors.
    count = 2048
    ids = np.arange(screen.n)
    draws = np.array([roulette_uniforms(seed, ids) for seed in range(count)])
    estimates = (draws < screen.probability) @ (mass / screen.probability)
    assert abs(estimates.mean() - mass.sum()) < 6 * np.sqrt(variance / count)
    assert abs(estimates.var(ddof=1) / variance - 1) < 6 * np.sqrt(2 / (count - 1))


@pytest.mark.parametrize("sampled", [False, True])
def test_mosaic_refuses_unqualified_combinations(sampled):
    from pyrite._line_roulette import adaptive_roulette_policy
    from tests.montecarlo.runner.test_split_line_roulette_adaptive import _settings
    from tests.montecarlo.runner.test_split_line_roulette_grid import _grid_policy

    case = _case(sampled)
    with pytest.raises(ValueError, match="fixed counts"):
        LineScreen({**case, "line_grid_policy": _grid_policy("kinematic-ceiling")}, 24)
    with pytest.raises(ValueError, match="fixed counts"):
        adaptive_roulette_policy(case, _settings())
    with pytest.raises(ValueError, match="analytic"):
        LineScreen({**case, "mosaic_fwhm_rad": 0.01}, 24)


@host_backend_only("copy renumbering exercises retained NumPy segments")
@pytest.mark.parametrize("mode", ORIENTATION_ROUTES)
def test_orientation_roulette_survives_copy_renumbering(mode):
    from tests.montecarlo.spectrum.test_line_roulette import _score

    case = {**_orientation_split(24, mode), "line_roulette": _policy(0.5)}
    with pytest.warns(ConeSplitLowGainWarning):
        transport = runner._transport_case(case, transport_core="per-electron")
    segments = transport["segs"]
    record = segments["cone_split"]
    count = len(record["parent"])
    assert len(np.unique(record["parent"])) > 1
    # Reverse copy addresses without changing row order, physical parents or weights.
    copies = dict(record["copies"])
    for key in ("elec_id", "electron_id"):
        copies[key] = count - 1 - copies[key]
    remapped = {
        **record,
        "copies": copies,
        "parent": record["parent"][::-1],
        "weight": record["weight"][::-1],
    }
    before, after = (LineScreen(case, case["Ne"]) for _ in range(2))
    with bin_reduction_override("pairs"):
        reference = _score(case, transport, before)
        actual = _score(case, transport, after, {**segments, "cone_split": remapped})
    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(after.kept, before.kept)
    np.testing.assert_allclose(after.mass, before.mass, rtol=1e-14, atol=0)
