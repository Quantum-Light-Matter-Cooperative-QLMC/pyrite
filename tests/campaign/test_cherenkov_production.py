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
    record["detector"]["efficiency"][0] = 0.5
    with pytest.raises(ValueError, match="digest"):
        Cherenkov.from_record(record)
    with pytest.raises(ValueError, match="distance"):
        _configuration(0.5)
    assert pr.Physics().cherenkov is None


def test_opt_in_case_and_ownership():
    scene = _scene()
    case = build_case(scene)
    assert case["cherenkov"] == _configuration().to_record()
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
    assert result.transition is None
    assert e[-1] < result.brem.photon_energy_eV[0]


def test_response_and_population_participate_in_source_identity():
    from pyrite.api import source_content_key_fn

    scene = _scene()
    key = source_content_key_fn()
    cases = [
        build_case(scene),
        build_case(_scene(config=_configuration(1))),
        build_case(_scene(config=_configuration(gain=3e8))),
        build_case(replace(scene, beam=replace(scene.beam, bunch_charge_pc=2))),
    ]
    assert len(set(map(key, cases))) == len(cases)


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
        (dict(radiative_model="coupled"), "uncoupled"),
        (dict(Ne_brem=1), "equal fixed"),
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
