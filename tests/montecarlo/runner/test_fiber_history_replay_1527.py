"""Fixed-grid history fiber live streaming, artifact replay and rollback."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import Scene
from pyrite._backend import _to_cpu
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.campaign.lowering import lower_simulation
from pyrite.campaign.resolution import resolve_simulation
from pyrite.config import (
    CxrReflections,
    FiberAverage,
    FixedSampling,
    Numerics,
    Physics,
    RadiationNumerics,
)
from pyrite.detectors import Detector, EnergyBins
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import AdaptiveSettings, _electron_rows, case_measure
from pyrite.montecarlo.runner.cxr_grid import _direction_tail, _policy_cache_key
from pyrite.montecarlo.runner.electron_blocks import iter_electron_blocks
from pyrite.montecarlo.runner.streamed_scoring import BlockSpectrumScorer, run_case_streamed
from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from pyrite.montecarlo.spectrum.cxr._fiber_history import HistoryRollSeed, history_coupling_tables
from pyrite.montecarlo.spectrum.cxr._mosaic_sampled import history_tilts, orientation_primary_ids
from pyrite.montecarlo.trajectories import (
    TrajectoryArtifactError,
    read_trajectory_artifact,
    write_trajectory_artifact,
)
from tests.helpers.runner import interpreted_cpu, replay_reduction, replay_thickness_ang

SPECTRA = ("spec", "spec_characteristic", "brem_wide", "brem")


def _case(lines, brem, mosaic=False, *, joint=False, thickness_ang=5000.0):
    scene = Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab(
            "hopg",
            thickness_ang,
            tilt_deg=15.0,
            mosaic=mosaic or joint,
            footprint=Footprint(5.0, 5.0),
        ),
        Detector(),
    )
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=lines, brem_histories=brem),
        seed=101,
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(
                fiber=FiberAverage(
                    cutoff_invang=4, reflection_batch_size=16, roll_sampling="history"
                ),
                mosaic_route="mc-sampled" if joint else "mc" if mosaic else "auto",
                mosaic_nodes=1 if joint else 2,
            ),
            energy_bins=EnergyBins(
                cxr=np.arange(200.0, 3000.0, 40.0), brem=np.arange(500.0, 30000.0, 500.0)
            ),
        ),
    )
    physics = Physics(bremsstrahlung_model="bremslib", radiative_model="uncoupled")
    return dict(lower_simulation(resolve_simulation(scene, physics=physics, numerics=numerics)))


def _parity(reference, actual, *, line_tol):
    for key in ("E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)
    assert np.max(reference["spec"]) > 0
    for key in SPECTRA:
        scale = float(np.max(np.abs(reference[key])))
        assert np.isfinite(actual[key]).all(), key
        np.testing.assert_allclose(
            actual[key],
            reference[key],
            rtol=0,
            atol=scale * (line_tol if key == "spec" else 1e-10),
            err_msg=key,
        )
    for key in ("eta", "hit_frac", "n_segments", "brem_lattice_share"):
        assert actual[key] == reference[key], key


@pytest.mark.slow
@pytest.mark.parametrize("lines,brem", [(6, 8), (8, 6)])
@pytest.mark.parametrize("joint", [False, True])
def test_history_live_streams_with_unequal_populations(lines, brem, joint):
    case = _case(lines, brem, joint=joint)
    if joint:
        assert case["mosaic_mc_sampling"] == "history"
        assert case["mosaic_mc_nodes"] == 1
    with bin_reduction_override("pairs"):
        tp = runner._transport_case(case, transport_core="per-electron")
        assert (tp["Ne_lines"], tp["Ne_brem"]) == (lines, brem)
        retained = runner._spectrum_case(case, tp)
        for block in (3, 5):
            live = run_case_streamed(case, block, transport_core="per-electron")
            _parity(retained, live, line_tol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["perfect", "quadrature", "joint"])
@replay_reduction()
def test_history_artifact_replay_and_case_identity(tmp_path, mode):
    case = _case(6, 8, mosaic=mode == "quadrature", joint=mode == "joint")
    line_tol = 1e-10 if interpreted_cpu() else FOURIER_RESIDUAL_TOL
    tp = runner._transport_case(case, transport_core="per-electron")
    retained = runner._spectrum_case(case, tp)
    inputs = {key: value for key, value in tp.items() if key != "segs"}
    path = write_trajectory_artifact(
        tmp_path / "fiber.h5", tp["segs"], case=case, spectrum_inputs=inputs
    )
    artifact = read_trajectory_artifact(path)
    assert artifact.case["cxr_fiber"] == case["cxr_fiber"]
    assert artifact.case["seed"] == case["seed"]
    _parity(retained, runner.spectrum_from_artifact(artifact), line_tol=line_tol)
    for max_rows in (1, 11):
        replay = runner.stream_spectrum_from_artifact(path, max_segments=max_rows)
        _parity(retained, replay, line_tol=line_tol)
    different = dict(case, seed=case["seed"] + 1)
    with pytest.raises(TrajectoryArtifactError, match="different case"):
        runner.stream_spectrum_from_artifact(path, case=different)


@pytest.mark.slow
def test_history_stream_scorer_rollback_does_not_double_count():
    case = _case(6, 8)
    tp = runner._transport_case(case, transport_core="per-electron")
    segs = tp["segs"]
    with bin_reduction_override("pairs"):
        retained = runner._spectrum_case(case, tp)
        scorer = BlockSpectrumScorer(case, tp)
        blocks = list(iter_electron_blocks(segs, 3))
        assert len(blocks) > 1
        state = scorer.snapshot()
        scorer.add(blocks[0])
        scorer.restore(state)
        assert scorer.n_segments == 0
        for block in blocks:
            scorer.add(block)
        result = scorer.result(
            Ne=int(segs["Ne"]),
            n_backscattered=int(segs["n_backscattered"]),
            n_missed=int(segs["n_missed"]),
            line_coverage=None,
        )
        _parity(retained, result, line_tol=1e-10)


def test_history_coupling_cache_is_keyed_by_table_content_not_orientation():
    calls = []
    cache = {}
    req = SimpleNamespace(
        crystal="hopg",
        hkl_list=[(1, 0, 2)],
        B_ang2=lambda hkl: 0.25,
        use_henke=True,
        _table_cache=cache,
        azimuth_rad=0.0,
    )
    st = SimpleNamespace(request=req, E_tab=np.array([100.0, 200.0]))

    def build(*args):
        calls.append(args)
        return tuple(np.zeros((1, 2)) for _ in range(4))

    first = history_coupling_tables(st, build)
    req.azimuth_rad = 0.2
    st.E_tab = st.E_tab.copy()
    assert history_coupling_tables(st, build) is first
    assert len(calls) == 1
    st.E_tab[1] += 1
    assert history_coupling_tables(st, build) is not first
    req.B_ang2 = lambda hkl: 0.5
    history_coupling_tables(st, build)
    req.hkl_list = [(0, 1, 2)]
    history_coupling_tables(st, build)
    req.use_henke = False
    history_coupling_tables(st, build)
    assert len(calls) == 5
    req._table_cache = None
    history_coupling_tables(st, build)
    history_coupling_tables(st, build)
    assert len(calls) == 7


def test_orientation_primary_offset_only_changes_rng_address():
    ids = np.array([0, 2, 0, 5], dtype=np.int64)
    offset = 1009
    global_ids = orientation_primary_ids(ids, {"_orientation_primary_offset": offset})
    np.testing.assert_array_equal(ids, [0, 2, 0, 5])
    np.testing.assert_array_equal(global_ids, ids + offset)
    assert orientation_primary_ids(ids, None) is ids
    seed = HistoryRollSeed(101)
    np.testing.assert_array_equal(seed.for_ids(global_ids), seed.for_ids(ids + offset))
    np.testing.assert_array_equal(
        history_tilts(101, global_ids, 0.01, 3), history_tilts(101, ids + offset, 0.01, 3)
    )


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True])
def test_adaptive_measure_block_offsets_match_global_population(joint):
    n = 12
    case = _case(n, n, joint=joint)
    tp = runner._transport_case(case, transport_core="per-electron")
    segs = tp["segs"]
    settings = AdaptiveSettings(
        target_rse=1.0, min_histories=n, max_histories=n, observables=("cxr",)
    )
    measure = case_measure(case, settings)
    expected = np.asarray(_to_cpu(measure(0, n, segs)["cxr"]))
    assert expected.sum() > 0
    for spans in (((0, 4), (4, n)), ((0, 3), (3, 7), (7, n))):
        values = []
        for start, stop in spans:
            local = _electron_rows(segs, start, stop)
            local["Ne"] = stop - start
            for key in ("electron_id", "elec_id"):
                if key in local:
                    local[key] = local[key] - start
            values.append(np.asarray(_to_cpu(measure(start, stop, local)["cxr"])))
        np.testing.assert_allclose(np.concatenate(values), expected, rtol=3e-6, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True])
def test_history_auto_grid_retained_streamed(joint, monkeypatch):
    from pyrite.montecarlo.runner import cxr_grid

    monkeypatch.setattr(cxr_grid, "cached_coordinates", lambda _key: None)
    monkeypatch.setattr(cxr_grid, "store_coordinates", lambda _key, _record: None)
    scene = Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab(
            "hopg",
            replay_thickness_ang(5000.0, interpreted=500.0),
            tilt_deg=15.0,
            mosaic=joint,
            footprint=Footprint(5.0, 5.0),
        ),
        Detector(),
    )
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=12, brem_histories=8),
        seed=101,
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(
                mosaic_route="mc-sampled" if joint else "auto",
                mosaic_nodes=1,
                fiber=FiberAverage(cutoff_invang=4, roll_sampling="history"),
            )
        ),
    )
    physics = Physics(bremsstrahlung_model="bremslib", radiative_model="uncoupled")
    case = dict(lower_simulation(resolve_simulation(scene, physics=physics, numerics=numerics)))
    payload = case["line_grid_policy"]
    key = _policy_cache_key(payload, case, (), observation=False)[0]
    if joint:
        changed = {k: v for k, v in case.items() if k != "mosaic_mc_sampling"}
        assert _policy_cache_key(payload, changed, (), observation=False)[0] != key
    tp = runner._transport_case(case, transport_core="per-electron")
    bandwidth = payload["bandwidth"]
    tail = _direction_tail(
        case,
        tp["segs"],
        tp["n_hat"],
        int(tp["Ne_lines"]),
        None,
        tp.get("groove"),
        float(bandwidth["start_eV"]),
        float(bandwidth["stop_eV"]),
    )
    assert tail is not None and tail.raw_lines > 0
    retained = runner._spectrum_case(case, tp)
    streamed = run_case_streamed(case, 5, transport_core="per-electron")
    _parity(retained, streamed, line_tol=FOURIER_RESIDUAL_TOL)
    for result in (retained, streamed):
        audit = result["line_grid_resolved"]["truncation_audit"]
        assert (
            audit["upper_fraction_bound"] <= audit["truncation_limit"] or audit["capped_at_ceiling"]
        )
