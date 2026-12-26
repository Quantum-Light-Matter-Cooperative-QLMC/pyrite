"""Live streaming of complete weighted primaries, with commit-once scoring.

Validation: line-scoring-roulette
Validation: detector-cone-variance-reduction
Validation: adaptive-sample-size-stopping
Validation: line-grid-resonance-bandwidth
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._cxr_grid_policy import CxrYieldStatisticsWarning
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import cxr_grid, streamed_line_grid
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.runner.split_line_roulette import split_stream_transaction
from pyrite.montecarlo.runner.streamed_scoring import BlockSpectrumScorer, run_case_streamed
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from tests.montecarlo.runner.test_adaptive_stopping import _case
from tests.montecarlo.runner.test_cone_split_option import POLICY
from tests.montecarlo.runner.test_split_line_roulette import _frozen, _policy
from tests.montecarlo.runner.test_split_line_roulette_adaptive import _settings
from tests.montecarlo.runner.test_split_line_roulette_grid import BAND, _grid_policy
from tests.montecarlo.spectrum.test_line_roulette import SUM_RTOL


def _copy_only_block():
    return {
        "Ne": 1,
        "L_ang": np.empty(0),
        "elec_id": np.empty(0, dtype=int),
        "cone_split": {
            "electron_start": 2,
            "parent": np.array([0]),
            "weight": np.array([0.25]),
            "killed": np.array([True]),
            "copies": {"Ne": 1, "elec_id": np.array([0]), "L_ang": np.array([8.0])},
        },
    }


@pytest.mark.parametrize("copies", [True, False])
def test_empty_primary_block_is_not_discarded(monkeypatch, copies):
    """Exercise the scorer's real early-exit seam without a physical setup."""
    block = _copy_only_block()
    if not copies:
        block["cone_split"]["copies"] = None
    seen = []
    scorer = SimpleNamespace(split=SimpleNamespace(add=seen.append))

    def stage(segs):
        assert segs is block
        raise RuntimeError("descendant rows reach scoring")

    monkeypatch.setattr(runner, "_segments_on_device", stage)
    scorer.case = {}
    scorer._past_brem_freeze = lambda _: False
    if copies:
        with pytest.raises(RuntimeError, match="descendant rows reach scoring"):
            BlockSpectrumScorer._add(scorer, block)
        assert not seen
    else:
        BlockSpectrumScorer._add(scorer, block)
        assert seen == [block]


def test_copy_only_grid_evidence_is_weighted(monkeypatch):
    block = _copy_only_block()
    case, _ = _frozen(0.25)
    policy = _grid_policy("resonance-population")
    case["line_grid_policy"] = policy
    n_hat = np.array([0.0, 0.0, 1.0])

    def collect(segs, grid, _case, *_args, Ne, truncation_audit, **_kwargs):
        # A copy has native ID zero and is normalized only when scored, not collected.
        assert Ne == 1
        assert segs["L_ang"].size == 1
        assert tuple(grid) == BAND
        truncation_audit["collect"].append((np.array([1000.0]), np.array([5.0]), np.array([8.0])))
        return np.zeros_like(grid)

    monkeypatch.setattr(runner, "_cxr_for_segments", collect)
    monkeypatch.setattr(
        streamed_line_grid, "_block_sinc_samples", lambda *_: (np.empty(0), np.empty(0))
    )
    evidence = streamed_line_grid.BlockGridEvidence(case, policy, n_hat, 6)
    try:
        evidence.add(block)
        (population,) = evidence.populations(n_hat, *BAND, None)
        np.testing.assert_array_equal(population.weight, [2.0])
        # No division by zero in the slice's projected electron count.
        assert evidence._seen[3] == 1
    finally:
        evidence.close()


@pytest.mark.parametrize("measured", [False, True])
def test_failed_streamed_block_rolls_back_pilot_and_audit(measured):
    case, _ = _frozen(0.25)
    if measured:
        case["line_grid_policy"] = _grid_policy("resonance-population")
    screen = LineScreen(case, 6)
    screen.mass[:2] = [4.0, 8.0]
    screen.rows[:2] = 1
    screen.kept[:2] = True
    block = _copy_only_block()
    scorer = SimpleNamespace(line_screen=screen, audit={"line_mass": 12.0})
    scorer.snapshot = lambda: dict(scorer.audit)
    scorer.restore = lambda state: setattr(scorer, "audit", state)
    before = screen.record()

    def add():
        screen.mass[2] = 2.0
        screen.rows[2] = 1
        screen._select(np.array([2]))
        screen._grid = np.asarray(BAND)
        if measured:
            screen.production_mass[2] = 3.0
            screen._production_grid = np.array([BAND[0], 2000.0])
        scorer.audit["line_mass"] += 2.0

    def fail():
        with split_stream_transaction(scorer, block):
            add()
            raise RuntimeError("late scoring failure")

    with pytest.raises(RuntimeError, match="late scoring failure"):
        fail()
    assert screen.record() == before
    assert scorer.audit == {"line_mass": 12.0}
    np.testing.assert_array_equal(screen.mass, [4, 8, 0, 0, 0, 0])
    with split_stream_transaction(scorer, block):
        add()
    assert scorer.audit == {"line_mass": 14.0}
    assert screen.threshold is not None
    assert screen.record()["primaries_at_floor"] == 1


def _physical_case(bandwidth, floor):
    case = {
        **_case(n_families=2),
        "elastic_model": "elsepa",
        "cone_split": POLICY.to_dict(),
        "line_roulette": _policy(floor),
        "Ne": 32,
        "Ne_brem": 32,
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    for key in (
        "mosaic_mc_sampling",
        "mosaic_route_model",
        "reflection_selection",
        "line_grid_policy",
    ):
        case.pop(key, None)
    if bandwidth is not None:
        case["line_grid_policy"] = _grid_policy(bandwidth)
        if bandwidth == "resonance-population":
            case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.99
    return case


def _assert_parity(streamed, retained):
    for key in ("E_grid", "spec", "spec_characteristic", "brem_wide", "brem"):
        reference = retained[key]
        # Weak CXR bins can amplify relative roundoff from integrating the line
        # profile and accumulating its contributions in different groupings.
        atol = SUM_RTOL * np.max(np.abs(reference)) if key == "spec" else 0
        np.testing.assert_allclose(streamed[key], reference, rtol=SUM_RTOL, atol=atol, err_msg=key)
    assert streamed["cone_split"] == retained["cone_split"]
    assert streamed["cone_split"]["copies"] > 0
    _assert_roulette_parity(streamed, retained)


def _assert_roulette_parity(streamed, retained):
    actual, expected = streamed["line_roulette"], retained["line_roulette"]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, float):
            assert actual[key] == pytest.approx(value, rel=SUM_RTOL, abs=0), key
        else:
            assert actual[key] == value, key


@pytest.fixture
def exact_bin_means():
    # Compare weighted-history folding independently of the automatic reducer:
    # blocks and retained populations can trigger different approximation plans.
    with bin_reduction_override("pairs"):
        yield


@pytest.mark.slow
@pytest.mark.usefixtures("exact_bin_means")
@pytest.mark.parametrize("bandwidth", [None, "kinematic-ceiling", "resonance-population"])
@pytest.mark.parametrize("floor", [0.25, 1.0])
def test_live_streamed_combined_matches_retained(monkeypatch, bandwidth, floor):
    case = _physical_case(bandwidth, floor)
    # Force actual evidence collection; a retained grid cache hit is not this test.
    monkeypatch.setattr(cxr_grid, "cached_coordinates", lambda *_: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        warnings.simplefilter("ignore", CxrYieldStatisticsWarning)
        streamed = run_case_streamed(case, 7, transport_core="per-electron")
        retained = runner._spectrum_case(
            case, runner._transport_case(case, transport_core="per-electron")
        )
    _assert_parity(streamed, retained)
    if bandwidth is not None:
        assert streamed["_streamed_line_grid_pass"]["transported"]


@pytest.mark.slow
@pytest.mark.usefixtures("exact_bin_means")
@pytest.mark.parametrize("bandwidth", [None, "kinematic-ceiling", "resonance-population"])
def test_live_adaptive_combined_matches_retained(bandwidth):
    case = _physical_case(bandwidth, 0.25)
    case["adaptive_precision"] = _settings(min_histories=32, max_histories=32).to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        warnings.simplefilter("ignore", CxrYieldStatisticsWarning)
        streamed = run_case_streamed(case, 7, transport_core="per-electron")
        retained = runner._spectrum_case(
            case, runner._transport_case(case, transport_core="per-electron")
        )
    _assert_parity(streamed, retained)
    assert streamed["_adaptive_route"]["scoring"] == "measure"
    status = streamed["adaptive_sampling"]["statistics"]["cxr"]
    reference = retained["adaptive_sampling"]["statistics"]["cxr"]
    assert status["relative_se"] == pytest.approx(reference["relative_se"], rel=SUM_RTOL)
    assert status["production_relative_se"] == pytest.approx(
        reference["production_relative_se"], rel=SUM_RTOL
    )


@pytest.mark.slow
def test_live_adaptive_independent_brem_prefix():
    case = _physical_case(None, 0.25)
    settings = _settings(
        target_rse=1.0,
        min_histories=48,
        max_histories=64,
        observables=("cxr", "brem"),
        brem_target_rse=1.0,
        brem_min_histories=24,
        brem_max_histories=64,
    )
    case.update(
        Ne=64,
        Ne_brem=64,
        E_cut_lines_keV=29.0,
        E_cut_brem_keV=1.0,
        adaptive_precision=settings.to_dict(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        warnings.simplefilter("ignore", CxrYieldStatisticsWarning)
        streamed = run_case_streamed(case, 7, transport_core="per-electron")
        retained = runner._spectrum_case(
            case, runner._transport_case(case, transport_core="per-electron")
        )
    _assert_parity(streamed, retained)
    sampling = streamed["adaptive_sampling"]
    assert sampling["realized_electrons_brem"] < sampling["realized_electrons"]
    for key in ("realized_electrons", "realized_electrons_brem"):
        assert sampling[key] == retained["adaptive_sampling"][key]
    assert "adaptive_roulette_model" not in sampling["statistics"]["brem"]
