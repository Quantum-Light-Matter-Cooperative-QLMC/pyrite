"""Fixed-grid HOPG four-arm checks for #1535.

Validation: cxr-fiber-intensity-average
Validation: detector-cone-variance-reduction
Validation: line-scoring-roulette
"""

import warnings

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.case import Case
from pyrite.montecarlo.runner.fiber_emission import fiber_domain
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from tests.helpers import host_backend_only
from tests.montecarlo.runner.test_cone_split_option import POLICY
from tests.montecarlo.runner.test_fiber_streamed_1490 import GRID, _assert_parity, _case
from tests.montecarlo.runner.test_split_line_roulette import _policy


def _arm(split, floor):
    case = {**_case(GRID), "Ne": 16, "Ne_brem": 16}
    if split:
        case["cone_split"] = POLICY.to_dict()
    if floor is not None:
        case["line_roulette"] = (
            _policy(floor) if split else LineRoulette(floor=floor, pilot_histories=2).to_dict()
        )
    return Case(**case)


@pytest.mark.slow
@pytest.mark.parametrize("split", [False, True])
def test_full_fiber_roulette(split):
    case = _arm(split, 0.5)
    with warnings.catch_warnings(), bin_reduction_override("pairs"):
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        analog = runner._spectrum_case(_arm(split, None), transport)
        unthinned = runner._spectrum_case(_arm(split, 1.0), transport)
        retained = runner._spectrum_case(case, transport)
        streamed = run_case_streamed(case, 5, transport_core="per-electron")
    _assert_parity(unthinned, analog, atol_scale=1e-12)
    _assert_parity(streamed, retained, atol_scale=1e-12)
    if split:
        assert retained["cone_split"]["copies"] > 0
    record = retained["line_roulette"]
    assert record["primaries"] == case["Ne"]
    assert record["added_mass_variance"] > 0
    assert record["line_mass_analog"] == pytest.approx(
        unthinned["line_roulette"]["line_mass_analog"], rel=1e-12, abs=0
    )
    assert retained["brem_lattice_share"] == analog["brem_lattice_share"]
    assert retained["brem_lattice_share"]["layers"][0]["reflections"] == len(
        fiber_domain(case).hkls
    )
    for key in ("brem", "brem_wide", "spec_characteristic"):
        np.testing.assert_array_equal(retained[key], analog[key])


def _direct_roll_masses(case, transport):
    """Explicit sector midpoints. Fold individual copy masses outside the scorer."""
    domain = fiber_domain(case)
    grid = transport["E_grid"]
    n = case["Ne"]
    base = {
        k: v
        for k, v in case.items()
        if k not in ("cxr_fiber", "cxr_fiber_batch_size", "line_roulette", "cone_split")
    }
    base.update(B_ang2=domain._thermal_lookup().__getitem__, surface_hkl=(0, 0, 1))
    primary = dict(transport["segs"])
    record = primary.pop("cone_split", None)
    populations = [(primary, np.arange(n), np.ones(n))]
    if record is not None:
        populations.append((record["copies"], record["parent"], record["weight"]))
    total = np.zeros(n)
    for basal in (True, False):
        hkls = [h for h in domain.hkls if (h[:2] == (0, 0)) == basal]
        angles = [0] if basal else [np.pi / 12, np.pi / 4]
        subtotal = np.zeros(n)
        for angle in angles:
            for rows, parents, weights in populations:
                audit = {"start_eV": grid[0], "stop_eV": grid[-1], "n_electrons": len(parents)}
                runner._cxr_for_segments(
                    rows,
                    grid,
                    dict(base, hkl_list=hkls, azimuth_rad=angle),
                    transport["n_hat"],
                    None,
                    None,
                    Ne=len(parents),
                    truncation_audit=audit,
                )
                np.add.at(subtotal, parents, weights * audit["electron_mass"] / len(angles))
        assert subtotal.sum() > 0
        total += subtotal
    return total


@pytest.mark.parametrize("split", [False, True])
@host_backend_only("direct sector reconstruction uses host fp64 reductions")
def test_screen_fold_matches_direct_rolls(split):
    from pyrite.montecarlo.runner.line_roulette import LineScreen
    from tests.montecarlo.runner.test_split_mosaic_roulette import _check_conditional_moments
    from tests.montecarlo.spectrum.test_line_roulette import _score

    case = {**_arm(split, 0.5), "mosaic_mc_fwhm_rad": np.deg2rad(0.8), "mosaic_mc_nodes": 2}
    screen = LineScreen(case, case["Ne"])
    with warnings.catch_warnings(), bin_reduction_override("pairs"), np.errstate(over="ignore"):
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        _score(case, transport, screen)
        direct = _direct_roll_masses(case, transport)
    np.testing.assert_allclose(screen.mass, direct, rtol=1e-12, atol=0)
    _check_conditional_moments(screen, direct)


@pytest.mark.parametrize("split", [False, True])
def test_fiber_roulette_refuses_unqualified_routes(split):
    from pyrite.config import FiberAverage
    from pyrite.montecarlo.spectrum.cxr.fiber import FiberCXRModel

    case = _arm(split, 0.5)
    history = FiberCXRModel.from_numerics(FiberAverage(cutoff_invang=4, roll_sampling="history"))
    with pytest.raises(ValueError, match="deterministic roll"):
        Case(**{**case, "cxr_fiber": history.case_record()})
    with pytest.raises(ValueError, match="explicit grid"):
        Case(
            **{
                **_case(None),
                "line_roulette": case["line_roulette"],
                **({"cone_split": POLICY.to_dict()} if split else {}),
            }
        )


def test_split_fiber_refuses_external_adaptive_settings():
    from tests.montecarlo.runner.test_split_line_roulette_adaptive import _settings

    with pytest.raises(ValueError, match="fixed counts"):
        _settings().validate_case(_arm(True, None))
