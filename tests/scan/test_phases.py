"""Progress events and the two-step transport and scoring workflow."""

from dataclasses import replace

import numpy as np
import pytest

import pyrite.config as cfg
from pyrite import Scene, api, score_spectra, simulate
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.campaign.trajectories import scene_trajectories as simulate_transport
from pyrite.config import FixedSampling, Numerics
from pyrite.detectors import Detector, PlanarDetector, PlanarPose
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import progress_spans, runner
from pyrite.phases import SimulationProgress
from pyrite.transport import Trajectories, simulate_trajectories


@pytest.fixture(scope="module")
def scene():
    return Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab("hopg", 1000.0, tilt_deg=30.0, footprint=Footprint(5.0, 5.0)),
        Detector(),
        numerics=Numerics(sampling=FixedSampling(cxr_histories=8, brem_histories=4), seed=3),
    )


@pytest.fixture(scope="module")
def transported(scene):
    return simulate_transport(scene)


def _assert_same(result, expected, rtol=0.0):
    for path in ("cxr.incoherent", "brem", "characteristic"):
        actual, reference = (_family(r, path) for r in (result, expected))
        assert (actual is None) == (reference is None)
        if actual is not None:
            np.testing.assert_array_equal(actual.photon_energy_eV, reference.photon_energy_eV)
            np.testing.assert_allclose(actual.density, reference.density, rtol=rtol, atol=0)


def _family(result, path):
    for part in path.split("."):
        result = getattr(result, part)
    return result


def test_phases_reproduce_simulate(scene, transported):
    assert isinstance(transported, Trajectories)
    assert transported.segment_count > 0
    expected = simulate(scene)
    first = score_spectra(transported)
    _assert_same(first, expected)
    assert first.provenance["identity_digest"] == expected.provenance["identity_digest"]
    _assert_same(score_spectra(transported), first)  # scoring twice reuses the transport


def test_spectral_chunks_rescore_without_transport(transported, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("score_spectra transported again")

    monkeypatch.setattr(runner, "_transport_case", forbidden)
    tuning = cfg.KernelTuning(cxr_chunk=3, brem_chunk=5)
    result = score_spectra(transported, numerics=replace(transported.numerics, execution=tuning))
    assert result.provenance["numerics"].execution == tuning
    assert (
        result.provenance["identity_digest"]
        == score_spectra(transported).provenance["identity_digest"]
    )
    # Chunking changes only summation order: a few ulp of the backend precision.
    eps = np.finfo(result.cxr.incoherent.density.dtype).eps
    _assert_same(result, score_spectra(transported), rtol=100 * eps)


def test_transport_settings_are_fixed_by_the_transport(transported):
    changed = cfg.KernelTuning(transport=cfg.TransportKernelTuning(electron_batch=64))
    with pytest.raises(ValueError, match=r"execution\.transport"):
        score_spectra(transported, numerics=replace(transported.numerics, execution=changed))
    with pytest.raises(TypeError, match="Trajectories"):
        score_spectra(object())


def test_progress_reports_transport_batches_and_spectrum_stages(scene):
    events = []
    result = simulate(scene, progress=events.append)
    assert all(isinstance(event, SimulationProgress) for event in events)
    transport = [e for e in events if e.phase == "transport"]
    spectrum = [e for e in events if e.phase == "spectrum" and e.stage_fraction is None]
    assert transport and transport[-1].done == transport[-1].total == 8
    assert [e.stage for e in spectrum] == list(runner.SPECTRUM_STAGES)
    assert spectrum[-1].fraction == 1.0
    # In-stage updates (#1955) start every stage at 0 and stay in [0, 1].
    within = [e for e in events if e.stage_fraction is not None]
    assert {"setup", *runner.SPECTRUM_STAGES} <= {e.stage for e in within}
    assert all(0.0 <= e.stage_fraction <= 1.0 for e in within)
    runs = [e.run_fraction for e in events if e.run_fraction is not None]
    assert runs == sorted(runs) and runs[-1] <= 1.0
    _assert_same(result, simulate(scene))  # progress never changes results
    assert runner._TRANSPORT_PROGRESS.get() is None
    assert runner._SPECTRUM_PROGRESS.get() is None
    assert not progress_spans.active()

    def completions(log):
        return [(e.phase, e.stage) for e in log if e.stage_fraction is None]

    phased = []
    trajectories = simulate_trajectories(
        scene.beam,
        scene.target,
        detector=scene.detector,
        numerics=scene.numerics,
        progress=phased.append,
    )
    assert phased and all(event.phase == "transport" for event in phased)
    assert phased[-1].done == phased[-1].total == 8
    first_scoring_event = len(phased)
    _assert_same(score_spectra(trajectories, progress=phased.append), result)
    assert phased[first_scoring_event].stage == "grid preparation"
    assert completions(phased) == completions(events)


def test_pixel_detectors_are_refused(scene, monkeypatch):
    monkeypatch.setattr(api, "_source_case", lambda *a: pytest.fail("lowered before refusing"))
    pixel = replace(
        scene, detector=PlanarDetector(PlanarPose.from_observation(100.0, 60.0), size_mm=(2.0, 2.0))
    )
    with pytest.raises(ValueError, match="scalar detectors"):
        simulate_transport(pixel)


def test_removed_phase_names():
    import pyrite.phases as phases

    for name in ("simulate_transport", "score_spectra", "TransportedScene"):
        assert not hasattr(phases, name)
