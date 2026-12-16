"""Real CUDA production selection, source components, persistence and replay.

Run with PYRITE_TEST_BACKEND=cuda (or rocm) and --slow remotely.
Canonical physical tables are required. Public API tests never replace primary
transport or conditional samplers; one pair-feedback closure test controls only
the first-flight rate to exercise a rare branch. CPU processes skip before runs.
"""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyrite as pr
from pyrite import api, beams, detectors, geometry
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics
from pyrite.instrument import Acquisition
from pyrite.instrument.acquisition import electron_count
from pyrite.montecarlo import runner
from pyrite.results.aperture import aperture_from_payload

pytestmark = pytest.mark.slow


@pytest.fixture
def cuda(monkeypatch):
    from pyrite._backend import BACKEND, CUPY_BACKENDS

    if BACKEND.name not in CUPY_BACKENDS:
        pytest.skip("production test requires PYRITE_MC_BACKEND=cuda or rocm before import")
    # conftest isolates ordinary tests from user workspaces. This explicit
    # hardware-only run reads the synchronized canonical tables; all actual
    # checkpoint/capture writes still receive tmp_path destinations below.
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("PYRITE_HOME", str(root))
    monkeypatch.setenv("PYRITE_CATALOG", str(root / "src/pyrite/data/catalog"))
    return BACKEND.xp


def _scene(component="brem", feedback=False):
    event = component != "brem"
    physics = pr.Physics(
        elastic_model="elsepa",
        inelastic_model="shell-soft-hard" if event or feedback else "continuous",
        inelastic_cutoff_eV=50.0 if event or feedback else None,
        # Continuous stopping must choose; False is its pre-#642 meaning.
        straggling=None if event or feedback else False,
        atomic_electron_deflection="none",
        secondary_threshold_eV=1000 if event else None,
        bremsstrahlung_model="bremslib",
        radiative_model="bremslib-soft-hard",
        pair_production_model="penelope-2024" if component == "annihilation" else None,
        positron_transport=component == "annihilation",
        photon_transport=pr.PhotonTransport(
            (1000.0, 3000.0, 10000.0, 20000.0),
            source=component,
            n_samples=None if event else 32,
            source_ceiling_eV=20000,
            charged_feedback=feedback,
            seed=341,
        ),
    )
    return pr.Scene(
        pr.Beam(energy_keV=40, transverse=beams.PointSpot(), longitudinal=beams.PointBunch()),
        geometry.Slab("silicon", thickness_ang=1000, tilt_deg=5, width=None, height=None),
        detectors.PlanarDetector(detectors.PlanarPose((0, 0, 1)), size_mm=(2, 2)),
        physics=physics,
        numerics=pr.Numerics(
            sampling=FixedSampling(cxr_histories=4, brem_histories=4),
            radiation=RadiationNumerics(
                energy_bins=detectors.EnergyBins(
                    cxr=np.linspace(1500, 2000, 8), brem=np.arange(1000, 40001, 1000)
                )
            ),
            execution=KernelTuning(transport_core="cuda"),
        ),
    )


def _timed_pixel_scene(scene):
    selection = replace(scene.physics.photon_transport, time_edges_s=(0.0, 8e-12, 1e-9))
    return replace(
        scene,
        physics=replace(scene.physics, photon_transport=selection),
        detector=detectors.PlanarDetector(
            scene.detector.pose,
            pixels=detectors.PixelGrid((2, 2), (1.0, 1.0)),
            response=detectors.IdealPhotonCounter(),
        ),
        acquisition=Acquisition(exposure_s=1, measured_edges_eV=(1000.0, 3000.0, 20000.0)),
    )


@pytest.mark.parametrize("component", ["brem", "characteristic", "annihilation"])
@pytest.mark.parametrize("feedback", [False, True])
def test_public_cuda_selector_uses_one_primary_pass_and_returns_aperture(
    cuda, monkeypatch, component, feedback
):
    scene = _timed_pixel_scene(_scene(component, feedback))
    calls = []
    original = runner._transport_case

    def capture(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_transport_case", capture)
    result = api.simulate(
        scene.beam,
        scene.target,
        scene.detector,
        physics=scene.physics,
        numerics=scene.numerics,
        acquisition=scene.acquisition,
    )
    assert calls == [1]
    tally = result.aperture
    assert tally.n_primaries == 4
    assert tally.charged_feedback is feedback
    assert tally.provenance["execution"]["backend"] == "cuda"
    assert result.case["photon_transport"]["model"] == "ordinary-hit-photon-cuda.v1"
    assert (
        "observation.photon/cuda-reference"
        in result.provenance["resolved_physics"]["descriptor_ids"]
    )
    assert np.isfinite(tally.total_per_primary_eV).all()
    assert np.all(tally.total_per_primary_eV >= 0)
    assert result.aperture_dataframe().height == 3
    assert tally.pixels is not None and tally.arrival is not None
    arrival = tally.arrival.counts_per_primary
    np.testing.assert_allclose(
        arrival.sum(axis=(0, 2))[:-1],
        tally.total_per_primary_eV * np.diff(tally.edges_eV),
        rtol=1e-12,
    )
    np.testing.assert_allclose(tally.pixels.counts_per_primary.sum(), tally.detected_per_primary)
    acquired = tally.pixels.acquire([[0, 0], [0, 1], [1, 0], [1, 1]])
    scale = electron_count(
        scene.acquisition,
        rep_rate_hz=scene.beam.rep_rate_hz,
        bunch_charge_pc=scene.beam.bunch_charge_pc,
    )
    assert scale > 0
    np.testing.assert_allclose(
        acquired.expected.sum()
        + acquired.underflow_expected.sum()
        + acquired.overflow_expected.sum(),
        tally.detected_per_primary * scale,
    )
    if component == "brem":
        assert tally.n_proposals == 32
        assert tally.detected_per_primary > 0
        assert arrival[0].sum() > 0
    elif component == "annihilation":
        # The primary 40 keV beam cannot create pairs: the physical zero-source
        # limit must remain an empty, correctly normalized aperture observation.
        assert tally.n_proposals == 0
        assert tally.detected_per_primary == 0


def test_cuda_aperture_replay_checkpoint_cas_and_cpu_portability(cuda, monkeypatch, tmp_path):
    from pyrite.checkpoints import _checkpoint_store as store
    from pyrite.checkpoints.persistence import _cas_payload_from_record
    from pyrite.montecarlo.runner.artifacts import spectrum_from_artifact
    from pyrite.montecarlo.trajectories import TrajectoryCapture, read_trajectory_artifact
    from pyrite.results.store import store_result

    scene = _timed_pixel_scene(_scene())
    case = api.build_case(scene)
    capture = TrajectoryCapture(str(tmp_path))
    output = runner.run_case(case, transport_core="cuda", trajectory_capture=capture)
    tally = aperture_from_payload(output["photon_aperture"])

    def forbidden(*args, **kwargs):
        pytest.fail("artifact replay reran primary transport")

    monkeypatch.setattr(runner, "_transport_case", forbidden)
    replay = spectrum_from_artifact(read_trajectory_artifact(capture.path_for(case)))
    other = aperture_from_payload(replay["photon_aperture"])
    np.testing.assert_array_equal(other.total_per_primary_eV, tally.total_per_primary_eV)
    assert other.observation_identity_digest == tally.observation_identity_digest
    for name in (
        "pixel_index",
        "pixel_counts_per_primary",
        "pixel_acquisition_index",
        "pixel_acquisition_per_primary",
        "arrival_time_edges_s",
        "arrival_counts_per_primary",
    ):
        np.testing.assert_array_equal(
            output["photon_aperture"]["arrays"][name], replay["photon_aperture"]["arrays"][name]
        )
    records = {}
    store_result(records, case, output)
    store.save("silicon", tmp_path, records)
    assert (tmp_path / "silicon" / "photon.h5").is_file()
    loaded = store.load("silicon", tmp_path)[case.name][case.E0_keV]
    payload = _cas_payload_from_record(loaded)["photon_aperture"]
    np.testing.assert_array_equal(
        aperture_from_payload(payload).total_per_primary_eV, tally.total_per_primary_eV
    )
    portable = tmp_path / "cuda-aperture.npz"
    np.savez(portable, metadata=np.array(json.dumps(payload["metadata"])), **payload["arrays"])
    script = """
import json, sys, numpy as np
from pyrite import _backend, datasets
assert _backend.BACKEND.name == 'cpu'
def forbidden(*args, **kwargs):
    raise AssertionError('finished observation reader requested hardware/scientific tables')
_backend.select_backend = _backend.select_cupy_backend = datasets.require_dataset = forbidden
from pyrite.results.aperture import aperture_from_payload
with np.load(sys.argv[1]) as archive:
    value = aperture_from_payload(dict(metadata=json.loads(str(archive['metadata'])),
        arrays={k:archive[k] for k in archive.files if k != 'metadata'}))
assert value.provenance['execution']['backend'] == 'cuda'
assert value.arrival.counts_per_primary[0].sum() > 0
assert value.pixels.acquire([[0, 0], [0, 1], [1, 0], [1, 1]]).expected.sum() > 0
print(value.observation_identity_digest)
"""
    child = subprocess.run(
        [sys.executable, "-c", script, str(portable)],
        env={**os.environ, "PYRITE_MC_BACKEND": "cpu"},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == tally.observation_identity_digest


def test_cuda_mode_off_arrays_are_bitwise_stable_around_selected_run(cuda):
    scene = _scene()
    off = api.build_case(replace(scene, physics=replace(scene.physics, photon_transport=None)))
    before = runner.run_case(off, transport_core="cuda")
    expected = {}
    for key, value in before.items():
        if isinstance(value, (np.ndarray, cuda.ndarray)):
            host = cuda.asnumpy(value) if isinstance(value, cuda.ndarray) else value
            expected[key] = (host.dtype, host.shape, host.tobytes())
    selected = runner.run_case(api.build_case(scene), transport_core="cuda")
    assert selected["photon_aperture"]["metadata"]["provenance"]["execution"]["backend"] == "cuda"
    after = runner.run_case(off, transport_core="cuda")
    assert "photon_aperture" not in before and "photon_aperture" not in after
    for key, (dtype, shape, contents) in expected.items():
        host = cuda.asnumpy(after[key]) if isinstance(after[key], cuda.ndarray) else after[key]
        assert dtype == host.dtype and shape == host.shape
        assert contents == host.tobytes(), key


def test_cuda_pair_electron_positron_feedback_closes_rest_reservoir(cuda, monkeypatch):
    from pyrite.montecarlo.runner.photon_aperture import prepare_photon_case
    from pyrite.montecarlo.transport import photon_navigation as nav
    from pyrite.montecarlo.transport.batching import PerElectronTransportConfig
    from pyrite.montecarlo.transport.continuation import pop_continuation_stats
    from pyrite.montecarlo.transport.pair_production import PAIR_THRESHOLD_EV
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )

    scene = _scene(feedback=True)
    scene = replace(
        scene,
        target=geometry.Slab("silicon", thickness_ang=1e5, tilt_deg=5, width=None, height=None),
    )
    context = prepare_photon_case(api.build_case(scene))
    assert context["stage"].base.transport["transport_core"] == "cuda"

    def pair_once(element, energy):
        energy = np.asarray(energy)
        return {
            name: np.where(energy > PAIR_THRESHOLD_EV, 1000.0, 0.0)
            if name == "pair_nuclear"
            else np.zeros_like(energy)
            for name in nav.PHOTON_CHANNEL_ORDER
        }

    # All pair final states, charged launches, hard photons, shell/Auger feedback
    # and annihilation remain real. Below-threshold descendants escape so the
    # parent rest-energy release can be checked independently of reabsorption.
    monkeypatch.setattr(nav, "photon_cross_sections_ang2", pair_once)
    n = 2

    def run(schedule):
        stage = context["stage"]
        config = PerElectronTransportConfig(schedule=schedule)
        base = replace(stage.base, transport=dict(stage.base.transport, per_electron_config=config))
        return track_coupled_histories(
            np.tile([0, 0, 5e4], (n, 1)),
            np.tile([0, 0, 1], (n, 1)),
            np.full(n, 1.03e6),
            np.ones(n),
            np.arange(n),
            np.zeros(n, np.int64),
            context["layers"],
            charged_stage=replace(stage, base=base),
            seed=341_907,
            photon_cutoff_eV=1000,
            backend="cuda",
        )

    pop_continuation_stats()
    reference = run("full-history")
    assert pop_continuation_stats() == {}
    tracked = run("auto")
    # Both the prompt electron and positron passes must be eligible.
    assert pop_continuation_stats()["continuation_passes"] >= 2
    for name in ("exits", "charged", "interactions", "ledger"):
        before, after = getattr(reference, name), getattr(tracked, name)
        assert before.keys() == after.keys()
        for field in before:
            assert before[field].shape == after[field].shape
            assert before[field].dtype == after[field].dtype
            assert before[field].tobytes() == after[field].tobytes(), (name, field)
    assert tracked.rounds > 0
    np.testing.assert_allclose(tracked.ledger["positron_rest_eV"], 0, atol=1e-8)
    assert np.count_nonzero(tracked.exits["energy_eV"] > 4e5) >= 2 * n
    assert np.all(
        np.abs(coupled_ledger_residual_eV(tracked.ledger)) <= 1e-11 * tracked.ledger["incident_eV"]
    )


def test_assembly_filter_preflight_and_saved_cuda_box(cuda, tmp_path):
    """Match a reviewed STL cuboid pair to the authored device aperture."""
    from copy import deepcopy

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_stl_part,
        stl_filter_assembly,
    )
    from pyrite.checkpoints import _checkpoint_store as store
    from pyrite.materials import CATALOG
    from pyrite.results.store import store_result
    from tests.campaign.test_mesh_navigation import _cube
    from tests.campaign.test_stl import _binary

    plate = geometry.Box((0.5, 0.5, 0.001))
    assembly = geometry.Assembly(
        tuple(
            geometry.Placement(
                key,
                plate,
                detectors.PlanarPose((0, 0, z)),
                substance=geometry.SubstanceRef("crystal", "silicon"),
                role="filter",
            )
            for key, z in (("front", 0.25), ("rear", 0.75))
        )
    )
    scene = replace(_scene(), filters=assembly.to_filters())
    authored = api.build_case(scene)
    path = tmp_path / "plate.stl"
    path.write_bytes(_binary(_cube() * [500, 500, 1]))
    data = inspect_stl_part(path, mm_per_unit=0.0005)
    data["nodes"]["/2"] = deepcopy(data["nodes"]["/1"])
    data["nodes"]["/1"]["lab_mm"][2][3] = 0.25
    data["nodes"]["/2"]["lab_mm"][2][3] = 0.75
    review = binding_template(data)
    for key, name in (("/1", "/front"), ("/2", "/rear")):
        review["assignments"][key] = dict(
            path=name, role="filter", substance=dict(kind="crystal", key="silicon")
        )
    snapshot = freeze_inspection(data, review, catalog=CATALOG)
    imported = stl_filter_assembly(snapshot, catalog=CATALOG, as_boxes=True)
    assert imported.digest() == assembly.digest()
    scene = replace(_scene(), assembly=imported)
    report = imported.inspect_photon_scene(scene)
    assert report.backend == "cuda"
    case = api.build_case(scene)
    output = runner.run_case(case, transport_core="cuda")
    reference = runner.run_case(authored, transport_core="cuda")
    actual = output["photon_aperture"]["arrays"]
    expected = reference["photon_aperture"]["arrays"]
    assert actual.keys() == expected.keys()
    for key, values in actual.items():
        np.testing.assert_array_equal(values, expected[key], strict=True)
    records = {}
    store_result(records, case, output)
    store.save("plates", tmp_path, records)
    loaded = store.load("plates", tmp_path)[case.name][case.E0_keV]
    for key, radius in (("/front", 2.5e6), ("/rear", 7.5e6)):
        box = report.saved_box(key, loaded)
        # The 5 degree sample rotation preserves the target-to-center distance.
        np.testing.assert_allclose(np.linalg.norm(box["center_ang"]), radius, rtol=1e-14)
