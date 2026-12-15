"""Match a production photon observation to an explicit filter assembly."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import pyrite as pr
from pyrite.campaign.lowering import build_case
from pyrite.checkpoints import _checkpoint_store as store
from pyrite.config import FixedSampling, RadiationNumerics
from pyrite.detectors import EnergyBins, PlanarDetector, PlanarPose
from pyrite.geometry import Assembly, Box, Placement, Slab, SubstanceRef
from pyrite.montecarlo.runner import case_tables, photon_aperture
from pyrite.results.store import store_result
from tests.montecarlo.cascades.test_coupled_radiative_runner import (
    synthetic_si_tables as synthetic_si_tables,
)
from tests.montecarlo.transport.test_photon_production import _controlled_payload


def _assembly(z):
    plate = Box((1, 1, 0.01))
    silicon = SubstanceRef("crystal", "silicon")
    return Assembly(
        tuple(
            Placement(key, plate, PlanarPose((0, 0, height)), substance=silicon, role="filter")
            for key, height in (("first", 2), ("last", z))
        )
    )


@pytest.fixture
def scene(monkeypatch, synthetic_si_tables):
    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: {"bremslib:Si": "0" * 64})
    monkeypatch.setattr(photon_aperture, "case_table_markers", case_tables.case_table_markers)
    return pr.Scene(
        pr.Beam(energy_keV=40, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        Slab("silicon", thickness_ang=100, tilt_deg=5, width=None, height=None),
        PlanarDetector(PlanarPose((0, 0, 10)), size_mm=(1, 1)),
        filters=_assembly(5).to_filters(),
        physics=pr.Physics(
            elastic_model="mott",
            inelastic_model="continuous",
            straggling=False,
            atomic_electron_deflection="none",
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
            photon_transport=pr.PhotonTransport((1000, 3000, 10000), n_samples=32),
        ),
        numerics=pr.Numerics(
            sampling=FixedSampling(cxr_histories=4, brem_histories=3),
            radiation=RadiationNumerics(
                energy_bins=EnergyBins(
                    cxr=np.array([1500.0, 2000.0]), brem=np.array([5000.0, 10000.0])
                )
            ),
        ),
    )


def test_photon_checkpoint_box_selection(scene, monkeypatch, tmp_path):
    parts = Assembly.from_manifest(_assembly(5).to_manifest())
    report = parts.inspect_photon_scene(scene)
    assert report.backend == "cpu" and not report.charged_feedback
    assert report.paths == ("/first", "/last")
    case = build_case(scene)
    selected = SimpleNamespace(case=case, config=scene.physics.photon_transport)
    payload = _controlled_payload(selected, monkeypatch)
    results = {}
    output = dict(
        E_grid=np.array([1500.0, 2000.0]),
        spec=np.ones(2),
        brem=np.zeros(2),
        eta=1.0,
        photon_aperture=payload,
    )
    store_result(results, case, output)
    store.save("fixture", tmp_path, results)
    record = store.load("fixture", tmp_path)[case.name][case.E0_keV]
    assert np.linalg.norm(report.saved_box("/last", record)["center_ang"]) == pytest.approx(5e7)
    assert np.linalg.norm(report.saved_box("/first", record)["center_ang"]) == pytest.approx(2e7)
    with pytest.raises(KeyError):
        report.saved_box("/missing", record)
    moved = _assembly(6)
    other = moved.inspect_photon_scene(replace(scene, filters=moved.to_filters()))
    with pytest.raises(ValueError, match="does not match"):
        other.saved_box("/last", record)


def test_refuse_mismatched_filters_and_disabled_transport(scene):
    with pytest.raises(ValueError, match="paths"):
        _assembly(6).inspect_photon_scene(scene)
    with pytest.raises(ValueError, match="enabled photon"):
        _assembly(5).inspect_photon_scene(replace(scene, physics=pr.Physics()))


def test_charged_feedback_resources_and_refusal(scene):
    enabled = replace(
        scene.physics.photon_transport, charged_feedback=True, electron_cutoff_eV=5000.0
    )
    physics = replace(scene.physics, photon_transport=enabled)
    with pytest.raises(ValueError, match="shell-soft-hard"):
        _assembly(5).inspect_photon_scene(replace(scene, physics=physics))
    physics = replace(
        physics, elastic_model="elsepa", inelastic_model="shell-soft-hard", inelastic_cutoff_eV=50.0
    )
    report = _assembly(5).inspect_photon_scene(replace(scene, physics=physics))
    assert report.backend == "cpu" and report.charged_feedback
