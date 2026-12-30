"""Fixed-grid HOPG four-arm checks for #1535.

Validation: cxr-fiber-intensity-average
Validation: mosaic-mc-sampled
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
from tests.helpers.runner import replay_reduction
from tests.montecarlo.runner.test_cone_split_option import (
    ORIENTATION_ROUTES,
    POLICY,
    _orientation_split,
)
from tests.montecarlo.runner.test_fiber_streamed_1490 import GRID, _assert_parity, _case
from tests.montecarlo.runner.test_split_line_roulette import _policy
from tests.montecarlo.runner.test_split_line_roulette_streamed import _assert_roulette_parity


def _arm(split, floor, mode="quadrature"):
    if mode in ("quadrature", "fiber-mc"):
        case = {**_case(GRID), "Ne": 16, "Ne_brem": 16}
        if mode == "fiber-mc":
            case.update(mosaic_mc_fwhm_rad=np.deg2rad(3.5), mosaic_mc_nodes=2)
    else:
        case = _orientation_split(16, mode)
        case.pop("cone_split")
    if split:
        case["cone_split"] = POLICY.to_dict()
    if floor is not None:
        case["line_roulette"] = (
            _policy(floor) if split else LineRoulette(floor=floor, pilot_histories=2).to_dict()
        )
    return Case(**case)


@pytest.mark.slow
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("mode", ["quadrature", "fiber-mc", "roll", "roll-mc", "joint"])
def test_full_fiber_roulette(split, mode):
    case = _arm(split, 0.5, mode)
    with warnings.catch_warnings(), bin_reduction_override("pairs"):
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        analog = runner._spectrum_case(_arm(split, None, mode), transport)
        unthinned = runner._spectrum_case(_arm(split, 1.0, mode), transport)
        retained = runner._spectrum_case(case, transport)
        streamed = run_case_streamed(case, 5, transport_core="per-electron")
    _assert_parity(unthinned, analog, atol_scale=1e-12)
    _assert_parity(streamed, retained, atol_scale=1e-12)
    if split:
        assert retained["cone_split"]["copies"] > 0
        assert retained["cone_split"] == streamed["cone_split"]
    record = retained["line_roulette"]
    _assert_roulette_parity(streamed, retained)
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
@pytest.mark.parametrize("mode", ["roll", "roll-mc", "joint", "quadrature", "fiber-mc"])
@host_backend_only("scalar orientation reference uses host fp64 reductions")
def test_screen_and_spectrum_match_explicit_orientations(split, mode):
    from pyrite.montecarlo.runner.line_roulette import LineScreen
    from pyrite.montecarlo.spectrum.cxr._fiber_history import HistoryRollSeed
    from tests.montecarlo.runner.test_split_mosaic_roulette import (
        _check_conditional_moments,
        _direct_primary,
        _explicit_tilts,
    )
    from tests.montecarlo.spectrum.test_line_roulette import _score

    case = _arm(split, 0.5, mode)
    domain = fiber_domain(case)
    n = case["Ne"]
    if mode in ("quadrature", "fiber-mc"):
        angles = np.tile([np.pi / 12, np.pi / 4], (n, 1))
    else:
        angles = HistoryRollSeed(case["seed"]).for_ids(np.arange(n))[:, None]
    tilts = _explicit_tilts(case)
    base = dict(case)
    for key in (
        "line_roulette",
        "cone_split",
        "cxr_fiber",
        "cxr_fiber_batch_size",
        "mosaic_mc_sampling",
        "mosaic_mc_fwhm_rad",
    ):
        base.pop(key, None)
    base["B_ang2"] = domain._thermal_lookup().__getitem__
    screen = LineScreen(case, n)
    with warnings.catch_warnings(), bin_reduction_override("pairs"), np.errstate(over="ignore"):
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        actual = _score(case, transport, screen)
        mass = np.zeros(n)
        spectra = np.zeros((n, len(actual)))
        for basal in (True, False):
            hkls = [h for h in domain.hkls if (h[:2] == (0, 0)) == basal]
            subtotal = np.zeros(n)
            for i, rolls in enumerate(angles):
                orientations = [0.0] if basal else rolls
                for angle in orientations:
                    part = dict(base, hkl_list=hkls, azimuth_rad=angle)
                    contribution, value = _direct_primary(part, transport, i, tilts[i])
                    subtotal[i] += contribution / len(orientations)
                    spectra[i] += value / len(orientations)
            assert subtotal.sum() > 0
            mass += subtotal
    np.testing.assert_allclose(screen.mass, mass, rtol=1e-10, atol=1e-12 * mass.max())
    expected = (screen.kept / screen.probability) @ spectra / n
    assert expected.max() > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9 * expected.max())
    _check_conditional_moments(screen, mass)


@pytest.mark.parametrize("split", [False, True])
def test_fiber_roulette_refuses_unqualified_routes(split):
    case = _arm(split, 0.5)
    with pytest.raises(ValueError, match="roll_sampling"):
        Case(**{**_arm(split, 0.5, "joint"), "cxr_fiber": case["cxr_fiber"]})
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


@pytest.mark.parametrize(
    "split,grid,changes,reason",
    [
        (True, None, {}, "explicit grid"),
        (False, None, {}, "explicit grid"),
        (
            True,
            GRID,
            {"mosaic_mc_sampling": "history", "mosaic_mc_fwhm_rad": 0.02},
            "roll_sampling",
        ),
        (True, GRID, {"elastic_model": "mott"}, "elsepa"),
    ],
)
def test_mapping_refuses_unsupported_fiber_reduction_before_transport(
    monkeypatch, split, grid, changes, reason
):
    from pyrite.montecarlo.runner.streamed_scoring import streaming_refusal

    case = {**_case(grid), **changes}
    if split:
        case["cone_split"] = POLICY.to_dict()
    else:
        case["line_roulette"] = LineRoulette(floor=0.5).to_dict()

    def unexpected_transport(*args, **kwargs):
        pytest.fail("unsupported fiber mapping reached transport")

    monkeypatch.setattr(runner.case_driver, "simulate_trajectories", unexpected_transport)
    with pytest.raises(ValueError, match=reason):
        Case(**case)
    with pytest.raises(ValueError, match=reason):
        runner.run_case(case, transport_core="per-electron")
    assert reason in streaming_refusal(case, live=True)
    with pytest.raises(ValueError, match=reason):
        run_case_streamed(case, 4, transport_core="per-electron")


def test_history_reduction_refuses_grouped_flights_and_cascades():
    with pytest.raises(ValueError, match="ungrouped flights"):
        Case(**{**_arm(True, None, "roll"), "max_dE_frac": 0.01})
    with pytest.raises(ValueError, match="without cascades"):
        Case(**{**_arm(False, 0.5, "joint"), "secondary_threshold_eV": 1000.0})


@host_backend_only("artifact replay compares host fp64 line reductions")
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(mode, marks=pytest.mark.slow) if mode == "quadrature" else mode
        for mode in ORIENTATION_ROUTES
    ],
)
def test_orientation_roulette_replay_and_restart_boundaries(tmp_path, mode):
    from pyrite.montecarlo.trajectories import read_trajectory_artifact, write_trajectory_artifact

    case = _arm(False, 0.5, mode)
    transport = runner._transport_case(case, transport_core="per-electron")
    inputs = {k: v for k, v in transport.items() if k != "segs"}
    path = write_trajectory_artifact(
        tmp_path / f"{mode}.h5", transport["segs"], case=case, spectrum_inputs=inputs
    )
    artifact = read_trajectory_artifact(path)
    assert artifact.case.get("cxr_fiber") == case.get("cxr_fiber")
    assert artifact.case.get("mosaic_mc_sampling") == case.get("mosaic_mc_sampling")
    with bin_reduction_override("pairs"):
        expected = runner._spectrum_case(case, transport)
        assert expected["line_roulette"]["added_mass_variance"] > 0
        for replay in (
            runner.spectrum_from_artifact(artifact),
            runner.stream_spectrum_from_artifact(path, max_segments=1),
        ):
            if mode in ("mc", "mc-sampled"):
                np.testing.assert_array_equal(replay["E_grid"], expected["E_grid"])
                assert replay["brem_lattice_share"] == expected["brem_lattice_share"]
                for key in ("brem", "brem_wide", "spec_characteristic", "spec"):
                    scale = np.max(np.abs(expected[key]))
                    np.testing.assert_allclose(
                        replay[key], expected[key], rtol=1e-12, atol=1e-12 * scale
                    )
            else:
                _assert_parity(replay, expected, atol_scale=1e-12)
            _assert_roulette_parity(replay, expected)
    with pytest.raises(ValueError, match="without line-scoring roulette"):
        run_case_streamed(case, 5, transport_core="per-electron", checkpoint_dir=tmp_path)


@host_backend_only("public combined recipe uses CPU cone splitting")
def test_joint_public_identity_and_provenance():
    from dataclasses import replace

    import pyrite as pr
    from pyrite._cone_splitting import CONE_SPLIT_MOSAIC_MODEL
    from pyrite._line_roulette import SPLIT_ROULETTE_MODEL
    from pyrite.beams import Beam, PointBunch, Spot
    from pyrite.campaign.lowering import build_case
    from pyrite.campaign.profiles import case_content_key
    from pyrite.config import (
        CxrReflections,
        FiberAverage,
        FixedSampling,
        RadiationNumerics,
        VarianceReduction,
    )
    from pyrite.detectors import EnergyBins
    from pyrite.geometry import Slab

    scene = pr.Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab("hopg", 10000.0, tilt_deg=30.0, mosaic=True, width=None, height=None),
        pr.Detector(),
    )
    physics = pr.Physics(bremsstrahlung_model="bremslib", radiative_model="uncoupled")
    base = pr.Numerics(
        seed=1,
        sampling=FixedSampling(cxr_histories=16, brem_histories=16),
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(
                fiber=FiberAverage(cutoff_invang=4, roll_sampling="history"),
                mosaic_route="mc-sampled",
                mosaic_nodes=2,
            ),
            energy_bins=EnergyBins(cxr=np.arange(200.0, 12000.0, 10.0)),
        ),
    )

    def key(numerics):
        return case_content_key(build_case(scene, numerics, physics=physics))

    disabled = VarianceReduction(cone_split=None, line_roulette=None)
    analog = build_case(scene, base, physics=physics)
    assert "line_roulette" not in analog and "cone_split" not in analog
    assert case_content_key(analog) == key(replace(base, variance_reduction=disabled))
    split = replace(base, variance_reduction=VarianceReduction(cone_split=POLICY))
    roulette = replace(
        base,
        variance_reduction=VarianceReduction(
            line_roulette=LineRoulette(floor=0.5, pilot_histories=2)
        ),
    )
    combined = replace(
        base,
        variance_reduction=VarianceReduction(
            cone_split=POLICY,
            line_roulette=LineRoulette(model=SPLIT_ROULETTE_MODEL, floor=0.5, pilot_histories=2),
        ),
    )
    assert len({key(arm) for arm in (base, split, roulette, combined)}) == 4
    with pytest.warns(ConeSplitLowGainWarning), replay_reduction():
        record = pr.simulate(scene, numerics=combined, physics=physics).provenance
    assert record["cone_split"]["primaries"] == record.line_roulette["primaries"] == 16
    assert record["cone_split"]["copies"] > 0
    assert record.line_roulette["primaries_at_floor"] > 0
    assert record.line_roulette["model"] == SPLIT_ROULETTE_MODEL
    assert record.brem_lattice_share["layers"][0]["reflections"] == len(fiber_domain(analog).hkls)
    markers = dict(record.resolved_physics["model_markers"])
    assert markers["cone_split_mosaic_model"] == CONE_SPLIT_MOSAIC_MODEL
