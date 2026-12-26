"""A single calibrated optical window persists independently of counting acquisition."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

import pyrite as pr
from pyrite.detectors import PlanarDetector, PlanarPose
from pyrite.observations import observation_inventory
from pyrite.storage import ObservationStore, ObservationStoreError
from tests.campaign.test_cherenkov_production import _scene


@pytest.fixture(scope="module", params=["scalar", "planar"])
def result(request):
    plane = PlanarDetector(PlanarPose((0.00125, 0, 0.003)), (0.002, 0.004))
    scene = _scene(count=1, detector=plane if request.param == "planar" else None)
    if request.param == "planar":
        scene = replace(scene, beam=replace(scene.beam, bunch_charge_pc=2.0, rep_rate_hz=100.0))
    return pr.simulate(scene)


def test_optical_window_keeps_native_factors_and_calibration(tmp_path, result):
    if isinstance(result.scene.detector, PlanarDetector):
        assert result.spatial is not None
        assert result.spatial.detector.pixels is None
        assert result.spatial.optical is result.optical
        with pytest.raises(ValueError, match="already includes"):
            replace(result.spatial, transition=result.spatial.cxr)
        with pytest.raises(ValueError, match="single optical"):
            replace(result, spatial=replace(result.spatial, optical=None))
        characteristic = result.spatial.characteristic
        edges = characteristic.bin_edges_eV.copy()
        edges[0] = 2.0
        with pytest.raises(ValueError, match="disjoint"):
            replace(result.spatial, characteristic=replace(characteristic, bin_edges_eV=edges))
        with pytest.raises(ValueError, match="acquisition"):
            result.acquire(pixels=[(0, 0)])
    else:
        assert result.spatial is None
    store = ObservationStore("disk", root=tmp_path)
    digest = store.put_optical(result)
    assert store.put_optical(result) == digest
    assert store.digests(result.provenance.identity_digest) == (digest,)
    assert store.verify() == ()
    inventory = observation_inventory("disk", observation_root=tmp_path)
    assert inventory.problems == inventory.entries == ()
    assert inventory.optical_digests == (digest,)
    with pytest.raises(ObservationStoreError, match="load_optical"):
        store.load(digest)
    saved = inventory.store.load_optical(digest)
    assert saved.source_identity_digest == result.provenance.identity_digest
    assert saved.digest == digest
    assert saved.provenance["backend"] == result.provenance.backend
    assert saved.bunch_charge_pc == result.scene.beam.bunch_charge_pc
    assert saved.rep_rate_hz == result.case["rep_rate_hz"] == result.scene.beam.rep_rate_hz
    assert saved.cherenkov == result.scene.physics.cherenkov
    assert saved.response.response_sha256 == result.optical["optical_detected"]["response_sha256"]
    assert saved.optical.keys() == result.optical.keys()
    for key, original in result.optical.items():
        if isinstance(original, np.ndarray):
            np.testing.assert_array_equal(saved.optical[key], original, strict=True)
            assert not saved.optical[key].flags.writeable
        else:
            assert saved.optical[key] == original
    original = saved.rescore()
    # A stored GPU reduction can differ from a host sum over the 33 knots.
    for key, value in asdict(original).items():
        expected = result.optical["optical_detected"][key]
        if isinstance(expected, float):
            assert value == pytest.approx(expected, abs=0.0, rel=2 * 33 * np.finfo(float).eps)
        else:
            assert value == expected
    # Gain alone changes peak voltage, never incident or absorbed energy.
    doubled = replace(saved.response, pulse_gain_v_per_j=2 * saved.response.pulse_gain_v_per_j)
    reading = saved.rescore(response=doubled)
    assert reading.response_sha256 == doubled.response_sha256
    assert reading.expected_voltage_v == 2 * original.expected_voltage_v
    assert reading.absorbed_joule_per_pulse == original.absorbed_joule_per_pulse
    off_grid = replace(saved.response, energy_eV=[1.5, 2.0, 3.0], efficiency=[0.2, 0.4, 0.75])
    with pytest.raises(ValueError, match="breakpoints"):
        saved.rescore(response=off_grid)


def test_optical_damage_refused_and_repaired(tmp_path, result):
    store = ObservationStore("disk", root=tmp_path)
    digest = store.put_optical(result)
    path = store.record_path(digest)
    for mutate in (
        lambda r: r.update(schema="unknown"),
        lambda r: r["case"]["cherenkov"].update(model="obsolete"),
        lambda r: r["case"]["cherenkov"]["detector"].update(calibration_id="other"),
        lambda r: r["optical"]["collected"].reverse(),
        lambda r: r["optical"].pop("energy_eV"),
        lambda r: r["optical"]["optical_detected"].update(expected_voltage_v=1),
        lambda r: r["provenance"].update(backend="erroneous"),
    ):
        record = json.loads(path.read_text())
        mutate(record)
        path.write_text(json.dumps(record))
        with pytest.raises(ObservationStoreError):
            store.load_optical(digest)
        inventory = observation_inventory("disk", observation_root=tmp_path)
        assert inventory.problems and not inventory.optical_digests
        assert store.verify()
        assert store.put_optical(result) == digest
        assert store.verify() == ()


def test_malformed_optical_index_is_reported(tmp_path, result):
    store = ObservationStore("mixed", root=tmp_path)
    store.put_optical(result)
    index = json.loads(store.index_path.read_text())
    source = result.provenance.identity_digest
    index["sources"] = {"0" * 64: index["sources"][source]}
    store.index_path.write_text(json.dumps(index))
    assert "wrong source" in store.verify()[0]
    inventory = observation_inventory("mixed", observation_root=tmp_path)
    assert inventory.problems and not inventory.optical_digests
    index["sources"][source] = ["not a digest"]
    store.index_path.write_text(json.dumps(index))
    assert any("SHA-256" in issue for issue in store.verify())
