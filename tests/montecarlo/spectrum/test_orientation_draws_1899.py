"""Sampling, estimator and replay tests for the #1899 pilot."""

import numpy as np
import pytest

from checks.orientation_draws_1899 import (
    VarianceSplit,
    attribute_tail,
    bootstrap_ratio,
    coordinated_uniforms,
    parse_arm,
    scheme_draws,
    score_stats,
    shared_orientation,
)
from pyrite.montecarlo.spectrum.cxr import _mosaic_sampled as mosaic
from pyrite.montecarlo.spectrum.cxr._fiber_history import SECTOR_RAD, HistoryRollSeed
from tests.helpers.runner import interpreted_cpu, replay_reduction, replay_thickness_ang

FWHM = np.deg2rad(0.8)


@pytest.mark.parametrize("scheme", ["rollmid", "rolljit", "sobol"])
def test_one_roll_per_stratum(scheme):
    rows = coordinated_uniforms(scheme, 5, 256)
    np.testing.assert_array_equal(np.sort((rows[:, 0] * 256).astype(int)), np.arange(256))
    assert np.isnan(rows[:, 1:]).all() == (scheme != "sobol")


def test_sobol_prefix_and_joint_strata():
    full = coordinated_uniforms("sobol", 9, 1024)
    np.testing.assert_array_equal(coordinated_uniforms("sobol", 9, 256), full[:256])
    assert ((full > 0) & (full < 1)).all()
    for axes in ((0, 1), (0, 2), (1, 2)):
        cells = (full[:, axes] * 4).astype(int)
        assert (np.bincount(cells[:, 0] * 4 + cells[:, 1], minlength=16) == 64).all()


@pytest.mark.parametrize("scheme", ["rolljit", "sobol"])
def test_each_primary_is_uniform_over_scrambles(scheme):
    u = np.array([coordinated_uniforms(scheme, s, 16)[3] for s in range(600)])
    u = u[:, : 3 if scheme == "sobol" else 1]
    assert (np.abs(u.mean(axis=0) - 0.5) < 5 / np.sqrt(12 * 600)).all()
    assert (np.abs((u**2).mean(axis=0) - 1 / 3) < 5 * 0.3 / np.sqrt(600)).all()


def test_iid_and_exit_restore_production():
    ids = np.arange(40)
    before = mosaic.history_tilts(3, ids, FWHM, 4), HistoryRollSeed(3).for_ids(ids)
    with scheme_draws("iid", 40):
        np.testing.assert_array_equal(mosaic.history_tilts(3, ids, FWHM, 4), before[0])
    with scheme_draws("sobol", 40):
        assert not np.array_equal(mosaic.history_tilts(3, ids, FWHM, 4), before[0])
    np.testing.assert_array_equal(mosaic.history_tilts(3, ids, FWHM, 4), before[0])
    np.testing.assert_array_equal(HistoryRollSeed(3).for_ids(ids), before[1])


def test_injection_is_addressed_by_primary_and_keeps_the_lattice():
    wanted = np.array([61, 2, 17])
    with scheme_draws("sobol", 64):
        whole = mosaic.history_tilts(8, np.arange(64), FWHM, 16)
        np.testing.assert_array_equal(mosaic.history_tilts(8, wanted, FWHM, 16), whole[wanted])
        rolls = HistoryRollSeed(8).for_ids(wanted)
    u = coordinated_uniforms("sobol", 8, 64)
    np.testing.assert_array_equal(rolls, SECTOR_RAD * u[wanted, 0])
    from scipy.special import ndtri

    points = np.mod(mosaic.lattice_points(16) + u[17, 1:], 1.0)
    np.testing.assert_allclose(whole[17], FWHM * mosaic._FWHM_TO_SIGMA * ndtri(points), rtol=1e-12)


def test_roll_only_schemes_keep_production_tilts():
    ids = np.arange(32)
    expected = mosaic.history_tilts(4, ids, FWHM, 2)
    with scheme_draws("rolljit", 32):
        np.testing.assert_array_equal(mosaic.history_tilts(4, ids, FWHM, 2), expected)


def test_shared_orientation_is_common():
    with shared_orientation((0.25, 0.5, 0.75)):
        tilts = mosaic.history_tilts(1, np.array([5, 900]), FWHM, 1)
        rolls = HistoryRollSeed(1).for_ids(np.array([5, 900]))
    np.testing.assert_array_equal(tilts[0], tilts[1])
    np.testing.assert_array_equal(rolls, 0.25 * SECTOR_RAD)


def test_variance_split_recovers_known_effects():
    rng = np.random.default_rng(1)
    paths = rng.normal(size=(4000, 1)) * 2.0
    split = VarianceSplit()
    # X = A + B + C with var A = 4, var B = 0.25, var C = 9. A small panel makes
    # the C / p correction of the path term visible.
    b = np.array([-0.5, 0.5] * 8) * np.sqrt(15 / 16)
    for shift in b:
        split.add(paths + shift + 3.0 * rng.normal(size=(4000, 1)))
    out = split.result()
    assert out["path_effect"][0] == pytest.approx(paths.var(), rel=0.03)
    assert out["main_effect"][0] == pytest.approx(0.25, rel=0.15)
    assert out["interaction"][0] == pytest.approx(9.0, rel=0.03)
    assert out["total"][0] == pytest.approx(paths.var() + 9.25, rel=0.03)


def test_score_stats_match_direct_formulas():
    x = np.array([[0.0], [0.0], [1.0], [3.0]])
    out = score_stats(x)
    assert out["mean"][0] == 1.0
    assert out["rse"][0] == pytest.approx(x.std(ddof=1) / 2.0)
    assert out["vov"][0] == pytest.approx(18.0 / 36.0)


def test_bootstrap_ratio_and_arm_parsing():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(400, 1)) * 2, rng.normal(size=(400, 1))
    point, (low, high) = bootstrap_ratio(a, b)
    assert low[0] < 4.0 < high[0] and low[0] < point[0] < high[0]
    assert parse_arm("sobol:16:4096:3") == ("sobol", 16, 4096, 3)
    with pytest.raises(Exception, match="bad arm"):
        parse_arm("halton:1:2")


@pytest.mark.parametrize("origin", ["path", "orientation"])
def test_tail_attribution_separates_paths_from_draws(origin):
    rng = np.random.default_rng(3)
    draws = (
        rng.exponential(size=(2, 512, 200)) if origin == "orientation" else np.ones((2, 512, 200))
    )
    paths = np.ones(200) if origin == "orientation" else rng.exponential(size=200)
    single = (paths * (rng.exponential(size=200) if origin == "orientation" else 1.0))[:, None]
    order = np.argsort(single[:, 0])
    data = dict(cohort=np.arange(200), top=order[-20:], control=order[:150], single=single)
    data |= {f"dense512_{r}": draws[r] * paths for r in (0, 1)}
    out = attribute_tail(data, 20)[512]
    if origin == "path":
        assert out["top_conditional_over_single"] == pytest.approx(1.0)
        assert out["rank_overlap_with_single"] == 1.0
    else:
        assert out["top_conditional_over_single"] < 0.6
        assert out["top_conditional_over_control"] == pytest.approx(1.0, abs=0.1)


@pytest.mark.slow
@pytest.mark.parametrize("draws", [1, 3])
@replay_reduction()
def test_coordinated_orientations_survive_blocks_and_artifact_replay(tmp_path, draws):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
    from pyrite.montecarlo.trajectories import write_trajectory_artifact
    from tests.montecarlo.runner.test_fiber_history_replay_1527 import _case, _parity

    count = 8
    line_tol = 1e-10 if interpreted_cpu() else FOURIER_RESIDUAL_TOL
    thickness = replay_thickness_ang(5000.0, interpreted=1500.0)
    case = dict(_case(count, 6, joint=True, thickness_ang=thickness), mosaic_mc_nodes=draws)
    tp = runner._transport_case(case, transport_core="per-electron")
    assert tp["segs"]["L_ang"].size > 11  # Both artifact chunk sizes split the replay.
    inputs = {key: value for key, value in tp.items() if key != "segs"}
    path = write_trajectory_artifact(
        tmp_path / "fiber.h5", tp["segs"], case=case, spectrum_inputs=inputs
    )
    with scheme_draws("sobol", count):
        retained = runner._spectrum_case(case, tp)
        for block in (3, 5):
            live = run_case_streamed(case, block, transport_core="per-electron")
            _parity(retained, live, line_tol=line_tol)
        for rows in (1, 11):
            replay = runner.stream_spectrum_from_artifact(path, max_segments=rows)
            _parity(retained, replay, line_tol=line_tol)
    # Production draws on the same paths must fail even at the looser Fourier tolerance.
    iid = runner.stream_spectrum_from_artifact(path, max_segments=11)
    with pytest.raises(AssertionError):
        _parity(retained, iid, line_tol=FOURIER_RESIDUAL_TOL)
