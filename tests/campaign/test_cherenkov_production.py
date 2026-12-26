"""Opt-in conventional Cherenkov selection on a bounded, amorphous target."""

import json
from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite.campaign.beam import PointBunch, PointSpot
from pyrite.campaign.geometry import Footprint, Slab
from pyrite.campaign.lowering import build_case
from pyrite.config import Cherenkov, FixedSampling
from pyrite.detectors import Detector
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector


def _configuration(distance_um=2, gain=1e8):
    detector = CalibratedPulseEnergyDetector(
        np.array([1.5, 3.0]), np.array([0.25, 0.75]), gain, "synthetic ramp, isolated pulse"
    )
    return Cherenkov.silica(detector=detector, distance_um=distance_um)


def _scene(energy=230, *, count=2, seed=11, detector=None, config=None):
    return pr.Scene(
        beam=pr.Beam(energy_keV=energy, transverse=PointSpot(), longitudinal=PointBunch()),
        target=Slab(
            "sio2", 10000, 0, allow_normal_incidence=True, footprint=Footprint(0.004, 0.004)
        ),
        detector=Detector() if detector is None else detector,
        physics=pr.Physics(
            cxr_source="none",
            radiative_model="uncoupled",
            bremsstrahlung_model="eedl",
            inelastic_model="continuous",
            straggling=False,
            atomic_electron_deflection="none",
            cherenkov=_configuration() if config is None else config,
        ),
        numerics=pr.Numerics(sampling=FixedSampling(count, count), seed=seed),
    )


def test_bound_configuration():
    config = _configuration()
    record = json.loads(json.dumps(config.to_record()))
    assert Cherenkov.from_record(record) == config
    assert _configuration(1).digest != config.digest != _configuration(gain=2e8).digest
    with pytest.raises(ValueError, match="model"):
        Cherenkov.from_record({**record, "track_model": "stale"})
    record["detector"]["efficiency"][0] = 0.5
    with pytest.raises(ValueError, match="digest"):
        Cherenkov.from_record(record)
    with pytest.raises(ValueError, match="distance"):
        _configuration(0.5)
    assert pr.Physics().cherenkov is None


def test_opt_in_case_and_ownership():
    import pickle

    scene = _scene()
    case = build_case(scene)
    assert case["cherenkov"] == _configuration().to_record()
    assert pickle.loads(pickle.dumps(case))["cherenkov"] == case["cherenkov"]
    assert case["rep_rate_hz"] == scene.beam.rep_rate_hz == 5000.0
    assert case["bunch_charge_pc"] == scene.beam.bunch_charge_pc == 1.0
    assert case["crystal"] == "sio2"
    assert case["hkl_list"] == []
    for mode in ("history", "bunch", "two-beam"):
        with pytest.raises(ValueError, match="optical_joint"):
            replace(scene.physics, transition_radiation=mode)
    with pytest.raises(ValueError, match="slab"):
        build_case(replace(scene, target=replace(scene.target, thickness_ang=20000)))


@pytest.mark.parametrize("energy", [175, 230])
def test_simulate_separates_joint_and_calibrated_light(energy):
    from pyrite.instrument import PlanarDetector, PlanarPose

    plane = PlanarDetector(PlanarPose((0.00125, 0, 0.003)), (0.002, 0.004))
    result = pr.simulate(_scene(energy, count=1, detector=plane if energy == 175 else None))
    score = result.optical
    assert score is not None
    assert score["n_incident"] == 1
    e = score["energy_eV"]
    np.testing.assert_array_equal(e, np.linspace(1.5, 3, 33))
    assert score["units"] == "photons/(incident primary eV)"
    if energy == 175:
        np.testing.assert_array_equal(score["cherenkov_internal"], 0)
    else:
        assert np.all(score["cherenkov_internal"] > 0)
    assert np.all(score["optical_joint"] > score["collected"])
    assert np.all(score["collected"] > 0)
    assert score["downstream_eV_per_primary"] == pytest.approx(
        np.trapezoid(e * score["optical_joint"], e)
    )
    # Independent integral for 1 pC and the ramp calibration. Q/e times e J/eV.
    incident = np.trapezoid(e * score["collected"], e) * 1e-12
    absorbed = np.trapezoid(e * score["collected"] * np.linspace(0.25, 0.75, 33), e) * 1e-12
    reading = score["optical_detected"]
    np.testing.assert_allclose(reading["incident_joule_per_pulse"], incident, rtol=1e-12)
    np.testing.assert_allclose(reading["expected_voltage_v"], absorbed * 1e8, rtol=1e-12)
    np.testing.assert_allclose(reading["average_absorbed_power_w"], absorbed * 5000, rtol=1e-12)
    np.testing.assert_allclose(reading["average_incident_power_w"], incident * 5000, rtol=1e-12)
    assert result.transition is None
    with pytest.raises(ValueError, match="already includes"):
        replace(result, transition=result.cxr.incoherent)
    assert e[-1] < result.brem.photon_energy_eV[0]
    edges = result.characteristic.bin_edges_eV.copy()
    edges[0] = 3.0
    with pytest.raises(ValueError, match="disjoint"):
        replace(result, characteristic=replace(result.characteristic, bin_edges_eV=edges))


def test_response_and_population_participate_in_source_identity():
    from pyrite.api import source_content_key_fn

    scene = _scene()
    key = source_content_key_fn()
    cases = [
        build_case(scene),
        build_case(_scene(config=_configuration(1))),
        build_case(_scene(config=_configuration(gain=3e8))),
        build_case(replace(scene, beam=replace(scene.beam, bunch_charge_pc=2))),
        build_case(replace(scene, beam=replace(scene.beam, rep_rate_hz=0))),
    ]
    assert len(set(map(key, cases))) == len(cases)


@pytest.mark.parametrize("backend", ["rocm", "sycl"])
def test_unqualified_backend_refused_for_transport_and_replay(monkeypatch, backend):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.runner.cherenkov_emission import OpticalScorer
    from pyrite.montecarlo.runner.transport_options import _check_opt_in_transport

    case = build_case(_scene(count=1))
    monkeypatch.setattr(BACKEND, "name", backend)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        _check_opt_in_transport(case, None, None)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        OpticalScorer(case)


def test_optical_refusal_precedes_transport(monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import case_driver

    def fail(*args, **kwargs):
        pytest.fail("transport called before optical preflight")

    monkeypatch.setattr(case_driver, "simulate_trajectories", fail)
    case = build_case(_scene())
    for settings, match in [
        (dict(transition_radiation={"model": "planar-stack"}), "already includes"),
        (dict(E_grid_brem=np.array([2.0, 3.0])), "disjoint"),
        (dict(E_grid=np.array([2.0, 3.0])), "disjoint"),
        (dict(E_grid_line=np.array([3.0, 5.0])), "disjoint"),
        (dict(E_grid_line=np.array([4.0, 8.0, 12.0])), "disjoint"),
        (dict(E_grid=np.array([30.0, 100.0, 200.0])), "disjoint"),
        (dict(radiative_model="coupled"), "uncoupled"),
        (dict(Ne_brem=1), "equal fixed"),
        (dict(_diagnostic_line_grid={"start_eV": 1.5, "stop_eV": 3.0}), "_diagnostic_line_grid"),
    ]:
        with pytest.raises(ValueError, match=match):
            runner.run_case({**case, **settings})
    with pytest.raises(ValueError, match="cherenkov"):
        runner.run_case(case, finite_screen={})


@pytest.mark.slow
def test_saved_directions_and_live_agree(tmp_path):
    from pyrite.montecarlo.runner import run_case_directions
    from pyrite.storage import load_trajectories, save_trajectories
    from pyrite.transport import simulate_trajectories

    scene = _scene(count=1)
    reference = pr.simulate(scene).optical
    t = simulate_trajectories(
        scene.beam,
        scene.target,
        physics=scene.physics,
        numerics=scene.numerics,
        detector=scene.detector,
    )
    saved = load_trajectories(save_trajectories(t, tmp_path / "sample.h5"))
    directional = run_case_directions(build_case(scene), [[1, 0, 0], [0, 1, 0]])
    for score in (
        pr.score_spectra(t).optical,
        pr.score_spectra(saved).optical,
        directional["optical"],
    ):
        assert score["content_sha256"] == reference["content_sha256"]


def test_directional_cache_requires_the_same_beam_and_measurement():
    from pyrite._cherenkov_config import optical_inputs
    from pyrite.montecarlo.runner.cherenkov_emission import cached_optical
    from tests.montecarlo.spectrum.test_cherenkov_plane import _passage

    case = build_case(_scene(count=1))
    medium, _ = optical_inputs(case["cherenkov"])
    transport = {"segs": _passage(230, medium)}
    score = cached_optical(case, transport)
    assert cached_optical(case, transport) is score
    for settings in (
        {"rep_rate_hz": 1000.0},
        {"seed": 12},
        {"E0_keV": 175.0},
        {"bunch_charge_pc": 2.0},
        {"Ne": 2, "Ne_brem": 2},
        {"cherenkov": _configuration(1).to_record()},
    ):
        with pytest.raises(ValueError, match="cached for different inputs"):
            cached_optical({**case, **settings}, transport)


def test_campaign_resumes_both_energies(tmp_path):
    from pyrite.api import source_content_key_fn
    from pyrite.campaign.lowering import build_sweep_cases
    from pyrite.runs.run import run_sweep

    cases = build_sweep_cases(pr.Sweep(_scene(count=1), {"beam.energy_keV": (230, 175)}))

    def run():
        results = {}
        completed = []
        run_sweep(
            cases,
            results,
            checkpoint_path=tmp_path / "disk.h5",
            max_workers=0,
            progress=False,
            content_key_fn=source_content_key_fn(),
            cache_read=False,
            cache_write=False,
            on_case=lambda *a, **kw: completed.append(1),
        )
        return {
            e: r["optical"]["content_sha256"] for b in results.values() for e, r in b.items()
        }, len(completed)

    first, count = run()
    assert count == len(first) == 2
    assert run() == (first, 0)


@pytest.mark.slow
def test_export_scores_whole_passages_in_one_row_blocks(tmp_path):
    from pyrite.checkpoints.trajectory_scoring import plan_scoring, score_saved
    from pyrite.storage import load_trajectories, save_trajectories
    from pyrite.transport import simulate_trajectories

    scene = _scene(230, count=2)
    t = simulate_trajectories(
        scene.beam,
        scene.target,
        physics=scene.physics,
        numerics=scene.numerics,
        detector=scene.detector,
    )
    path = save_trajectories(t, tmp_path / "sample.h5")
    reference = pr.score_spectra(t)
    streamed = pr.score_spectra(load_trajectories(path, stream=True))
    assert streamed.optical["content_sha256"] == reference.optical["content_sha256"]
    [artifact] = plan_scoring([path]).saved
    target = tmp_path / "pulse.npz"
    assert score_saved(artifact, target, max_segments=1).written
    assert not score_saved(artifact, target, max_segments=1).written
    with np.load(target, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        assert metadata["optical"]["content_sha256"] == reference.optical["content_sha256"]
        assert metadata["case"]["cherenkov"] == scene.physics.cherenkov.to_record()
        arrays = dict(data)
        for name in ("cherenkov_internal", "optical_joint", "collected"):
            np.testing.assert_array_equal(data[name], reference.optical[name])
    from pyrite.montecarlo.trajectories import TrajectoryArtifactError

    for name in ("characteristic_photon_energy_eV", "characteristic_bin_edges_eV"):
        changed = arrays[name].copy()
        changed[0] = 3.0
        np.savez(target, **{**arrays, name: changed})
        with pytest.raises(TrajectoryArtifactError, match="disjoint"):
            score_saved(artifact, target, max_segments=1)


def test_configured_sweep_and_model_identifiers():
    from pyrite._physics_provenance import resolved_physics_view
    from pyrite.campaign.legacy import adapt_configured_sweep
    from pyrite.campaign.lowering import build_sweep_cases
    from pyrite.campaign.profiles import dataset_identity
    from pyrite.campaign.sweep import Sweep
    from pyrite.montecarlo.spectrum.cherenkov_tracks import CHERENKOV_TRACK_MODEL
    from pyrite.results.store import Settings

    scene = _scene()
    sweep = Sweep(beam=scene.beam.to_spec(), target=scene.target, detector=scene.detector)
    settings = Settings(
        n_electrons=1,
        n_electrons_brem=1,
        cxr_source="none",
        cherenkov=_configuration().to_record(),
        straggling=False,
        inelastic_model="continuous",
        atomic_electron_deflection="none",
        radiative_model="uncoupled",
        bremsstrahlung_model="eedl",
    )
    [case] = build_sweep_cases(adapt_configured_sweep(sweep, settings))
    assert case["cherenkov"] == settings.cherenkov
    view = resolved_physics_view(case, table_markers={})
    assert dict(view.model_markers)["cherenkov_track_model"] == CHERENKOV_TRACK_MODEL
    assert f"emission.optical/{case['cherenkov']['model']}" in view.descriptor_ids
    context = dataset_identity("sio2", settings, sweep)
    changed = dataset_identity(
        "sio2", replace(settings, cherenkov=_configuration(1).to_record()), sweep
    )
    assert context["parameter_sha256"] != changed["parameter_sha256"]
    assert context["resolved_parameters"]["cherenkov_track_model"] == CHERENKOV_TRACK_MODEL


@pytest.mark.parametrize("energy", [230, 175])
def test_production_bulk_and_repeated_ids(energy):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.runner.cherenkov_emission import OpticalScorer
    from pyrite.montecarlo.spectrum.cherenkov_tracks import cherenkov_track_source
    from tests.montecarlo.spectrum.test_cherenkov_plane import _passage

    scene = _scene(energy)
    scorer = OpticalScorer(build_case(scene))
    rows = _passage(energy, scorer.medium)
    separate = cherenkov_track_source(rows, scorer.medium, np.linspace(1.5, 3.0, 33), n_incident=1)
    np.testing.assert_allclose(
        BACKEND.to_cpu(scorer._internal(rows)), separate.photons_per_eV, rtol=1e-11, atol=0
    )
    with pytest.raises(ValueError, match="incident"):
        scorer.add({**rows, "electron_id": rows["electron_id"] + 1})
    with pytest.raises(ValueError, match="incomplete"):
        scorer.result()


@pytest.mark.parametrize(
    "defect,match",
    [
        ("offset", "centered"),
        ("angle", "0.30"),
        ("radius", "0.20"),
        ("loss", "continuous"),
        ("energy", "declared energy"),
        ("backward", "terminal face"),
    ],
)
def test_geometry_qualification_refuses_outliers(defect, match):
    from pyrite.montecarlo.runner.cherenkov_emission import OpticalScorer
    from pyrite.montecarlo.transport.events import EVENT_ELASTIC
    from tests.montecarlo.spectrum.test_cherenkov_plane import _passage

    scorer = OpticalScorer(build_case(_scene(count=1)))
    path = _passage(230, scorer.medium)
    if defect == "offset":
        path["r_mid"][:, 0] += 1
    elif defect in {"angle", "radius"}:
        # Violate each limit in isolation, staying inside the energy screen.
        t, depth = (0.31, 5000.0) if defect == "angle" else (0.28, 2000.0)
        path["L_ang"][0] = depth
        path["r_mid"][0, 2] = depth / 2
        length = (10000 - depth) / np.sqrt(1 - t * t)
        path["v_hat"][1] = [t, 0, np.sqrt(1 - t * t)]
        path["L_ang"][1] = length
        path["r_mid"][1] = [t * length / 2, 0, (10000 + path["L_ang"][0]) / 2]
    elif defect == "loss":
        path["E_start_keV"][1] -= 0.01
    elif defect == "energy":
        path["E_start_keV"][0] += 0.01
    else:
        path["event_kind"][-1] = EVENT_ELASTIC
    with pytest.raises(ValueError, match=match):
        scorer.add(path)


def test_filter_assembly_cannot_bypass_the_vacuum_path():
    from pyrite.campaign.lowering import build_sweep_cases
    from pyrite.detectors import PlanarDetector, PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef

    plane = PlanarDetector(PlanarPose((0.00125, 0, 0.003)), (0.002, 0.004))
    foil = Placement(
        "foil",
        Box((0.005, 0.005, 0.0001)),
        PlanarPose((0, 0, 0.002)),
        substance=SubstanceRef("crystal", "silicon"),
        role="filter",
    )
    scene = replace(_scene(detector=plane), assembly=Assembly((foil,)))
    with pytest.raises(ValueError, match="assemblies"):
        build_case(scene)
    with pytest.raises(ValueError, match="assemblies"):
        build_sweep_cases(pr.Sweep(scene, {"beam.energy_keV": (230,)}))


def test_unsupported_sensor_and_slab_combinations():
    from pyrite._cherenkov_config import optical_inputs
    from pyrite.instrument import PlanarDetector, PlanarPose
    from pyrite.materials.optical_media import fused_silica_cherenkov_medium

    medium, detector = optical_inputs(_configuration().to_record())
    with pytest.raises(TypeError, match="calibrated"):
        Cherenkov.silica(detector=None, distance_um=1)
    with pytest.raises(TypeError, match="explicit"):
        Cherenkov(None, detector, distance_um=1)
    with pytest.raises(ValueError, match="constant lossless"):
        Cherenkov(fused_silica_cherenkov_medium((1.5, 3)), detector, distance_um=1)
    with pytest.raises(ValueError, match=r"band|cover"):
        Cherenkov(medium, replace(detector, energy_eV=np.array([1.5, 2.95])), distance_um=1)
    with pytest.raises(ValueError, match="breakpoints"):
        Cherenkov(
            medium,
            replace(detector, energy_eV=np.array([1.5, 2.1, 3]), efficiency=np.ones(3)),
            distance_um=2,
        )
    for pixels in (None, pr.detectors.PixelGrid((2, 2), (0.002, 0.001))):
        pose = PlanarPose((0.00125, 0, 0.002 if pixels is None else 0.003))
        with pytest.raises(ValueError, match="unpixelated"):
            build_case(_scene(detector=PlanarDetector(pose, (0.002, 0.004), pixels=pixels)))


@pytest.mark.slow
def test_same_history_twice_normalizes_once_and_dark_pulses_stay_dark():
    from pyrite.montecarlo.runner.cherenkov_emission import OpticalScorer
    from tests.montecarlo.spectrum.test_cherenkov_plane import _passage

    def score(count, *, charge=1.0, config=None):
        case = build_case(_scene(count=count, config=config))
        scorer = OpticalScorer({**case, "bunch_charge_pc": charge})
        rows = _passage(230, scorer.medium)
        for primary in range(count):
            scorer.add({**rows, "electron_id": rows["electron_id"] + primary, "Ne": count})
        return scorer.result()

    single = score(1)
    double = score(2)
    dark = CalibratedPulseEnergyDetector(np.array([1.5, 3.0]), np.zeros(2), 1e8, "zero efficiency")
    empty = score(1, charge=0.0)
    blind = score(1, config=Cherenkov.silica(detector=dark, distance_um=2))
    for other in (double, empty, blind):
        for component in ("cherenkov_internal", "optical_joint", "collected"):
            np.testing.assert_array_equal(other[component], single[component])
    assert single["optical_detected"] == double["optical_detected"]
    assert single["optical_detected"]["expected_voltage_v"] > 0
    assert empty["optical_detected"]["expected_voltage_v"] == 0
    assert blind["optical_detected"]["expected_voltage_v"] == 0
