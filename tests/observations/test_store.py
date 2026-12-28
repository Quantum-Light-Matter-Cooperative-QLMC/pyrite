from dataclasses import replace

import h5py
import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite.config import FixedSampling
from pyrite.detectors import Timepix3
from pyrite.storage import (
    ObservationStore,
    ObservationStoreError,
    observation_from_result,
)

ENERGY = np.linspace(500.0, 3_000.0, 6)


@pytest.fixture(autouse=True)
def fake_directional(monkeypatch):
    def fake(case, n_hats, *, transport_core):
        n_tile = len(n_hats)
        # Tile-dependent spectra so a tile/pixel mix-up cannot round-trip.
        ramp = (1.0 + np.arange(n_tile))[:, None] * np.linspace(1.0, 2.0, ENERGY.size)
        return {
            "E_grid": ENERGY,
            "E_grid_brem": ENERGY,
            "spec_by_direction": ramp,
            "spec_characteristic_by_direction": 0.25 * ramp,
            "brem_wide_by_direction": 0.5 * ramp[:, ::-1],
        }

    monkeypatch.setattr(api, "run_case_directions", fake)


def _acquisition(**overrides) -> pr.observations.Acquisition:
    values = dict(exposure_s=1.0, measured_edges_eV=(0.0, 1_000.0, 2_000.0, 3_000.0))
    return pr.observations.Acquisition(**{**values, **overrides})


def _simulate(
    *, acquisition=None, angular_shape=(2, 2), response=None, reconstruction="nearest_tile"
) -> pr.Result:
    detector = pr.detectors.PlanarDetector(
        pose=pr.detectors.PlanarPose.from_observation(100.0, 60.0),
        pixels=pr.detectors.PixelGrid((4, 6), (0.5, 0.5)),
        response=pr.detectors.IdealPhotonCounter() if response is None else response,
        scorer=pr.config.PixelScorer(angular_shape, reconstruction),
    )
    plate = pr.geometry.FilterPlate(
        "silicon", 0.05, (1.5, 10.0), pr.detectors.PlanarPose.from_observation(50.0, 60.0)
    )
    return pr.simulate(
        pr.Beam(30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", 1_000.0, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)),
        detector,
        numerics=pr.Numerics(sampling=FixedSampling(cxr_histories=1, brem_histories=1)),
        filters=(plate,),
        acquisition=_acquisition() if acquisition is None else acquisition,
    )


def _true_objects(store: ObservationStore) -> list:
    return sorted((store.path / "objects" / "true").glob("*.h5"))


def _slit_request():
    from pyrite.config import SlitSampling

    beam = pr.Beam(
        30, transverse=pr.beams.TransverseSpot(0.4, 0.2), longitudinal=pr.beams.PointBunch()
    )
    target = pr.geometry.Slab(
        "hopg", 1e4, tilt_deg=60, tilt_azim_deg=180, footprint=pr.geometry.Footprint(6, 6)
    )
    slit = pr.geometry.Slit(
        "silicon",
        0.02,
        (5, 6),
        pr.detectors.PlanarPose.from_observation(30, 60, roll_deg=15),
        width_mm=0.08,
        length_mm=0.45,
    )
    detector = pr.detectors.PlanarDetector(
        pr.detectors.PlanarPose.from_observation(40, 60, roll_deg=15),
        pixels=pr.detectors.PixelGrid((3, 3), (0.15, 0.04)),
    )
    scene = pr.Scene(beam, target, detector, filters=(slit,))
    source = SlitSampling.from_beam(
        beam, target, angular_shape=(3, 2), source_shape=(2, 3), depth_nodes=2, depth_mm=None
    )
    obs = pr.observations.Observation(
        detector="detector",
        response=pr.detectors.IdealPhotonCounter(),
        sampling=source,
        acquisition=_acquisition(),
    )
    return scene, obs, pr.Numerics(sampling=FixedSampling(2, 2))


def test_slit_source_round_trip_retains_each_node_and_identity(tmp_path):
    scene, obs, numerics = _slit_request()
    result = pr.simulate(scene, observation=obs, numerics=numerics)
    stored = observation_from_result(result)
    store = ObservationStore("finite-slit", root=tmp_path)
    digest = store.put(stored)
    loaded = store.load(digest)
    assert loaded.identity == stored.identity
    source = loaded.identity.payload["true_spatial"]["approximations"]["emission_source"]
    assert source["model"] == "separable-slit-source-v1"
    assert source["fwhm_mm"] == [0.4, 0.2]
    assert source["depth_mm"] == pytest.approx(0.001)
    assert loaded.spatial.detector.scorer == obs.sampling
    assert loaded.spatial.ray_map.source_weights_sr.shape == (12, 3, 3)
    assert loaded.spatial.ray_map.source_paths_mm.shape == (12, 3, 3, 1)
    assert loaded.spatial.tile_directions_lab.shape == (72, 3)
    assert np.ptp(loaded.spatial.ray_map.source_paths_mm[:, 1, 1, 0]) > 0
    for component in ("cxr", "brem", "characteristic"):
        np.testing.assert_array_equal(
            loaded.spatial.row_spectra(component=component)[1],
            result.spatial.row_spectra(component=component)[1],
        )
    np.testing.assert_array_equal(loaded.acquisition_image(), result.acquisition_image())
    plan = api.observation_plan(scene, numerics, observation=obs)
    assert plan.find_reusable(store).digest == digest
    assert store.verify() == ()
    for alternative in [
        pr.config.AngularSampling((3, 2)),
        replace(obs.sampling, depth_mm=0.0),
        replace(obs.sampling, source_shape=(2, 4)),
    ]:
        other = api.observation_plan(
            scene, numerics, observation=replace(obs, sampling=alternative)
        )
        assert other.source_identity_digest == stored.source_identity_digest
        assert other.find_reusable(store) is None
    with h5py.File(store.true_path(stored.identity.true_spatial_digest), "r+") as file:
        assert file.attrs["schema"] == "pyrite.observation-true.v3"
        del file["ray_map/source_weights_sr"]
    with pytest.raises(ObservationStoreError, match="incomplete true-spatial"):
        store.load(digest)


def test_no_acquisition_uses_the_same_source_geometry_and_spectra():
    scene, obs, numerics = _slit_request()
    direct = replace(obs, acquisition=None)
    result = pr.simulate(scene, observation=direct, numerics=numerics)
    counted = pr.simulate(scene, observation=obs, numerics=numerics)
    reference = pr.simulate(
        scene,
        observation=replace(direct, sampling=pr.config.AngularSampling((3, 2))),
        numerics=numerics,
    )
    assert result.provenance["identity_digest"] == reference.provenance["identity_digest"]
    assert (
        result.provenance["observation_identity_digest"]
        != reference.provenance["observation_identity_digest"]
    )
    expected = counted.provenance["observation"]["true_spatial"]["approximations"]
    assert result.provenance["observation"]["approximations"] == expected
    assert (
        reference.provenance["observation"]["approximations"]["emission_source"]
        == "point-source-target-reference"
    )
    assert reference.spatial.ray_map.source_weights_sr is None
    np.testing.assert_array_equal(result.spatial.row_spectra()[1], counted.spatial.row_spectra()[1])
    np.testing.assert_array_equal(
        result.spatial.tile_directions_lab, counted.spatial.tile_directions_lab
    )


def test_split_source_reopens_with_its_quadrature(tmp_path):
    scene, obs, numerics = _slit_request()
    source = obs.sampling.with_slit_edges(scene.filters[0], scene.detector.pose.center_mm)
    assert source.x_breaks_mm
    obs = replace(obs, sampling=source)
    stored = observation_from_result(pr.simulate(scene, observation=obs, numerics=numerics))
    store = ObservationStore("split", root=tmp_path)
    loaded = store.load(store.put(stored))
    assert loaded.spatial.detector.scorer == source
    np.testing.assert_array_equal(loaded.spatial.row_spectra()[1], stored.spatial.row_spectra()[1])


def test_slit_sampling_rejects_stale_geometry_before_transport(monkeypatch):
    scene, obs, numerics = _slit_request()

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible source must fail before transport")

    monkeypatch.setattr(api, "run_case_directions", forbidden)
    for overrides, message in (
        ({"tilt_deg": 50}, "target tilt"),
        ({"fwhm_mm": (0.8, 0.3)}, "beam spot"),
        ({"depth_mm": 1}, "exceeds"),
    ):
        mismatch = replace(obs, sampling=replace(obs.sampling, **overrides))
        with pytest.raises(ValueError, match=message):
            pr.simulate(scene, observation=mismatch, numerics=numerics)
    with pytest.raises(ValueError, match="physical Slit"):
        pr.simulate(replace(scene, filters=()), observation=obs, numerics=numerics)


def test_round_trip_reopens_factors_and_counts_without_transport(tmp_path, monkeypatch) -> None:
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(result))

    def no_transport(*args, **kwargs):
        raise AssertionError("reopening an observation must not run transport")

    monkeypatch.setattr(api, "run_case_directions", no_transport)
    loaded = store.load(digest)

    assert digest == result.provenance["observation_identity_digest"]
    assert store.digests(result.provenance["identity_digest"]) == (digest,)
    assert loaded.source_identity_digest == result.provenance["identity_digest"]
    assert loaded.identity.payload == dict(result.provenance["observation"])
    assert result.spatial is not None
    for name in ("tile_index", "solid_angle_sr", "path_length_mm"):
        np.testing.assert_array_equal(
            getattr(loaded.spatial.ray_map, name), getattr(result.spatial.ray_map, name)
        )
    np.testing.assert_array_equal(
        loaded.spatial.tile_directions_lab, result.spatial.tile_directions_lab
    )
    for component in ("cxr", "brem", "characteristic"):
        for got, want in zip(
            loaded.spatial.spectra(component=component, region=(slice(None), slice(None))),
            result.spatial.spectra(component=component, region=(slice(None), slice(None))),
            strict=True,
        ):
            np.testing.assert_array_equal(got, want)
    assert loaded.spatial.detector == result.spatial.detector
    expected = result.acquire(pixels=[(0, 0), (3, 5)])
    reopened = loaded.acquire(pixels=[(0, 0), (3, 5)])
    np.testing.assert_array_equal(reopened.counts, expected.counts)
    np.testing.assert_array_equal(loaded.acquisition_image(), result.acquisition_image())
    assert loaded.provenance["backend"] == result.provenance["backend"]
    assert store.verify() == ()


def test_fresh_factors_declare_sampling_and_stored_identity_ignores_it(
    tmp_path, monkeypatch
) -> None:
    result = _simulate()
    planar = api._simulate_planar

    def bin_mean(request, case, tables):
        return planar(request, replace(case, line_quadrature="bin-mean"), tables)

    monkeypatch.setattr(api, "_simulate_planar", bin_mean)
    labeled = _simulate()
    pixel = [(0, 0)]
    assert result.spatial.cxr.sampling == "nodes"
    assert result.spatial.characteristic.sampling == "bin-mean"
    assert result.spatial.quantify_spectra(pixels=pixel, component="cxr_total").sampling == "mixed"
    view = labeled.spatial.quantify_spectra(pixels=pixel, component="cxr")
    assert view.sampling == "bin-mean"
    np.testing.assert_array_equal(
        view.photon_energy_edges.magnitude, labeled.cxr.incoherent.bin_edges_eV
    )
    # The label is metadata: values and the observation's stored bytes agree.
    np.testing.assert_array_equal(
        labeled.spatial.cxr.intrinsic_by_tile, result.spatial.cxr.intrinsic_by_tile
    )
    store = ObservationStore("hopg", root=tmp_path)
    store.put(observation_from_result(result))
    (path,) = _true_objects(store)
    with h5py.File(path) as handle:
        assert set(handle["factors/characteristic_line"]) == {
            "energy_eV",
            "intrinsic_by_tile",
            "mu_by_filter_inv_mm",
            "bin_edges_eV",
        }


def test_legacy_factors_keep_only_component_derivable_sampling(tmp_path) -> None:
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(result))
    (path,) = _true_objects(store)
    with h5py.File(path, "r+") as handle:
        handle.attrs["schema"] = "pyrite.observation-true.v1"
        for group in handle["factors"].values():
            for name in ("sampling", "bin_edges_eV"):
                if name in group.attrs:
                    del group.attrs[name]
            if "bin_edges_eV" in group:
                del group["bin_edges_eV"]
    spatial = store.load(digest).spatial
    assert result.spatial is not None
    assert spatial.characteristic is not None and result.spatial.characteristic is not None
    assert spatial.characteristic.sampling == "bin-mean"
    np.testing.assert_array_equal(
        spatial.characteristic.bin_edges_eV, result.spatial.characteristic.bin_edges_eV
    )
    # Legacy records cannot distinguish node and bin-mean CXR producers.
    assert spatial.cxr.sampling is None
    assert spatial.brem.sampling == "nodes"
    for component in ("cxr", "cxr_total"):
        with pytest.raises(ValueError, match="legacy CXR sampling is unavailable"):
            spatial.quantify_spectra(pixels=[(0, 0)], component=component)
    assert (
        spatial.quantify_spectra(pixels=[(0, 0)], component="characteristic").sampling == "bin-mean"
    )
    assert store.verify() == ()
    # A known producing result upgrades metadata atomically under the same identity.
    before = spatial.spectra(pixels=[(0, 0)])[1]
    assert store.put(observation_from_result(result)) == digest
    with h5py.File(path) as handle:
        assert handle.attrs["schema"] == "pyrite.observation-true.v2"
    upgraded = store.load(digest).spatial
    assert upgraded.cxr.sampling == "nodes"
    np.testing.assert_array_equal(upgraded.spectra(pixels=[(0, 0)])[1], before)


def test_bin_mean_sampling_round_trip_preserves_edges_values_and_identity(tmp_path, monkeypatch):
    planar = api._simulate_planar

    def bin_mean(request, case, tables):
        return planar(request, replace(case, line_quadrature="bin-mean"), tables)

    monkeypatch.setattr(api, "_simulate_planar", bin_mean)
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(result))
    loaded = store.load(digest)
    assert loaded.digest == result.provenance["observation_identity_digest"]
    for component in ("cxr", "characteristic"):
        fresh = result.spatial.quantify_spectra(pixels=[(0, 0)], component=component)
        reopened = loaded.spatial.quantify_spectra(pixels=[(0, 0)], component=component)
        assert reopened.sampling == "bin-mean"
        np.testing.assert_array_equal(
            reopened.photon_energy_edges.magnitude, fresh.photon_energy_edges.magnitude
        )
        np.testing.assert_array_equal(reopened.density.magnitude, fresh.density.magnitude)
        np.testing.assert_array_equal(
            reopened.to_energy("keV").photon_energy_edges.magnitude,
            fresh.to_energy("keV").photon_energy_edges.magnitude,
        )
    assert loaded.spatial.quantify_spectra(pixels=[(0, 0)], component="brem").sampling == "nodes"
    assert store.verify() == ()


def test_stored_sampling_metadata_is_checked(tmp_path):
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(_simulate()))
    (path,) = _true_objects(store)
    with h5py.File(path, "r+") as handle:
        handle["factors/line"].attrs["sampling"] = "mixed"
    with pytest.raises(ObservationStoreError, match="sampling checksum mismatch"):
        store.load(digest)


def test_native_edges_larger_than_hdf5_attribute_limit_round_trip(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ENERGY", np.linspace(500.0, 3_000.0, 10_000))
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    loaded = store.load(store.put(observation_from_result(result)))
    edges = loaded.spatial.characteristic.bin_edges_eV
    assert edges.nbytes > 65_536
    np.testing.assert_array_equal(edges, result.spatial.characteristic.bin_edges_eV)
    assert store.verify() == ()


def test_poisson_realization_replays_after_reopen(tmp_path) -> None:
    result = _simulate(acquisition=_acquisition(exposure_s=1.0e-3, mode="poisson", seed=7))
    store = ObservationStore("hopg", root=tmp_path)
    loaded = store.load(store.put(observation_from_result(result)))

    image = result.acquisition_image()
    assert image.dtype == np.int64
    assert 0 < image.sum()
    np.testing.assert_array_equal(loaded.acquisition_image(), image)


def test_stored_objects_are_factorized_not_a_pixel_energy_cube(tmp_path) -> None:
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    store.put(observation_from_result(result))
    ny, nx = 4, 6
    sizes = []
    with h5py.File(_true_objects(store)[0], "r") as handle:
        handle.visititems(
            lambda name, node: sizes.append(node.size) if isinstance(node, h5py.Dataset) else None
        )
    assert max(sizes) < ny * nx * ENERGY.size


def test_rescoring_reuses_true_factors_and_matches_a_fresh_run(tmp_path) -> None:
    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    stored = observation_from_result(result)
    store.put(stored)

    new_acquisition = _acquisition(exposure_s=3.0, hit_threshold_eV=600.0)
    rescored = stored.rescore(acquisition=new_acquisition, bunch_charge_pc=2.0)
    store.put(rescored)
    fresh = _simulate(acquisition=new_acquisition)
    fresh = pr.simulate(
        pr.Beam(
            30.0,
            bunch_charge_pc=2.0,
            transverse=pr.beams.Spot(),
            longitudinal=pr.beams.PointBunch(),
        ),
        fresh.provenance["scene"].target,
        fresh.provenance["scene"].detector,
        numerics=fresh.provenance["numerics"],
        filters=fresh.provenance["scene"].filters,
        acquisition=new_acquisition,
    )

    assert rescored.identity.true_spatial_digest == stored.identity.true_spatial_digest
    assert rescored.identity.response_digest == stored.identity.response_digest
    assert rescored.digest != stored.digest
    assert rescored.digest == fresh.provenance["observation_identity_digest"]
    assert len(_true_objects(store)) == 1
    assert set(store.digests(stored.source_identity_digest)) == {stored.digest, rescored.digest}
    np.testing.assert_allclose(
        store.load(rescored.digest).acquisition_image(), fresh.acquisition_image()
    )


def test_response_rescoring_keeps_true_factors(tmp_path) -> None:
    stored = observation_from_result(_simulate())
    timepix = Timepix3(n_mc=100)
    rescored = stored.rescore(response=timepix)
    store = ObservationStore("hopg", root=tmp_path)
    store.put(rescored)

    loaded = store.load(rescored.digest)
    assert rescored.identity.true_spatial_digest == stored.identity.true_spatial_digest
    assert rescored.identity.acquisition_digest == stored.identity.acquisition_digest
    assert rescored.identity.response_digest != stored.identity.response_digest
    assert loaded.spatial.detector.response == timepix
    assert rescored.digest == _simulate(response=timepix).provenance["observation_identity_digest"]


def test_angular_sampling_change_is_a_new_true_object(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    coarse = observation_from_result(_simulate(angular_shape=(1, 1)))
    fine = observation_from_result(_simulate(angular_shape=(2, 3)))
    store.put(coarse)
    store.put(fine)

    assert coarse.source_identity_digest == fine.source_identity_digest
    assert coarse.identity.true_spatial_digest != fine.identity.true_spatial_digest
    assert len(_true_objects(store)) == 2
    assert len(store.digests(coarse.source_identity_digest)) == 2


def test_reconstruction_mode_is_a_new_true_object_and_survives_reopen(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    nearest = observation_from_result(_simulate(angular_shape=(2, 3)))
    bilinear_result = _simulate(angular_shape=(2, 3), reconstruction="bilinear_tile")
    bilinear = observation_from_result(bilinear_result)
    store.put(nearest)
    digest = store.put(bilinear)

    assert nearest.identity.payload["true_spatial"]["scorer"] == {
        "angular_shape": [2, 3],
        "reconstruction": "nearest_tile",
    }
    assert nearest.identity.true_spatial_digest != bilinear.identity.true_spatial_digest
    assert len(_true_objects(store)) == 2
    loaded = store.load(digest).spatial
    assert loaded.reconstruction == "bilinear_tile"
    assert bilinear_result.spatial is not None
    region = (slice(None), slice(None))
    np.testing.assert_array_equal(
        loaded.spectra(region=region)[1], bilinear_result.spatial.spectra(region=region)[1]
    )
    assert not np.array_equal(
        loaded.spectra(region=region)[1], nearest.spatial.spectra(region=region)[1]
    )


def test_acquisition_free_simulation_keeps_the_reconstruction_mode() -> None:
    detector = pr.detectors.PlanarDetector(
        pose=pr.detectors.PlanarPose.from_observation(100.0, 60.0),
        pixels=pr.detectors.PixelGrid((4, 6), (0.5, 0.5)),
        scorer=pr.config.PixelScorer((2, 3), "bilinear_tile"),
    )
    result = pr.simulate(
        pr.Beam(30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", 1_000.0, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)),
        detector,
        numerics=pr.Numerics(sampling=FixedSampling(cxr_histories=1, brem_histories=1)),
    )

    assert result.spatial is not None
    assert result.spatial.reconstruction == "bilinear_tile"


def test_put_is_idempotent(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    stored = observation_from_result(_simulate())
    store.put(stored)
    before = {path: path.stat().st_mtime_ns for path in store.path.rglob("*") if path.is_file()}
    store.put(stored)
    after = {path: path.stat().st_mtime_ns for path in store.path.rglob("*") if path.is_file()}
    assert before == after


def test_corrupt_true_object_is_rejected_then_healed_by_put(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    stored = observation_from_result(_simulate())
    digest = store.put(stored)
    with h5py.File(_true_objects(store)[0], "r+") as handle:
        dataset = handle["factors/line/intrinsic_by_tile"]
        dataset[0, 0] = dataset[0, 0] + 1.0

    with pytest.raises(ObservationStoreError, match="checksum mismatch"):
        store.load(digest)
    assert store.verify()

    store.put(stored)
    assert store.verify() == ()
    store.load(digest)


def test_truncated_true_object_from_interrupted_write_is_rejected(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(_simulate()))
    path = _true_objects(store)[0]
    path.write_bytes(path.read_bytes()[:64])

    with pytest.raises(ObservationStoreError, match="corrupt true-spatial object"):
        store.load(digest)


def test_record_schema_and_digest_are_checked(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(_simulate()))
    record = store.record_path(digest)
    text = record.read_text()

    record.write_text(text.replace("pyrite.observation-record.v1", "pyrite.observation-record.v9"))
    with pytest.raises(ObservationStoreError, match="unknown observation record schema"):
        store.load(digest)

    record.write_text(text.replace('"exposure_s": 1.0', '"exposure_s": 2.0'))
    with pytest.raises(ObservationStoreError, match="does not reproduce digest"):
        store.load(digest)

    record.write_text(text[: len(text) // 2])
    with pytest.raises(ObservationStoreError, match="corrupt observation record"):
        store.load(digest)


def test_missing_observation_and_leftover_temporaries_are_reported(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    stored = observation_from_result(_simulate())
    store.put(stored)
    with pytest.raises(ObservationStoreError, match="missing observation record"):
        store.load("0" * 64)
    (store.path / "objects" / "true" / ".partial.h5.1.tmp").write_bytes(b"")
    store.record_path(stored.digest).unlink()

    problems = store.verify()
    assert any("missing observation record" in problem for problem in problems)
    assert any("leftover temporary file" in problem for problem in problems)


@pytest.mark.parametrize("stem", ["", ".", "..", "a/b"])
def test_store_rejects_path_escaping_stems(tmp_path, stem) -> None:
    with pytest.raises(ValueError, match="invalid observation stem"):
        ObservationStore(stem, root=tmp_path)


def test_store_rejects_non_digest_paths(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        store.load("../../etc/passwd")


def test_acquisition_free_results_are_not_persistable() -> None:
    result = _simulate()
    scene = result.provenance["scene"]
    legacy = pr.simulate(
        scene.beam,
        scene.target,
        scene.detector,
        numerics=result.provenance["numerics"],
        filters=scene.filters,
    )
    with pytest.raises(ValueError, match="layered"):
        observation_from_result(legacy)


def test_mixed_store_keeps_optical_windows_separate_from_counting(tmp_path):
    from pyrite.observations import observation_inventory
    from tests.campaign.test_cherenkov_production import _scene

    store = ObservationStore("mixed", root=tmp_path)
    result = pr.simulate(_scene(count=1))
    pulse = store.put_optical(result)
    counting = _simulate()
    pixels = store.put(observation_from_result(counting))
    with pytest.raises(ValueError, match="optical score"):
        store.put_optical(counting)
    with pytest.raises(ObservationStoreError, match="counting"):
        store.load_optical(pixels)
    assert store.load(pixels).spatial.optical is None
    with pytest.raises(ValueError, match="unpixelated"):
        replace(counting.spatial, optical=result.optical)
    inventory = observation_inventory("mixed", observation_root=tmp_path)
    assert inventory.problems == store.verify() == ()
    assert inventory.optical_digests == (pulse,)
    assert [entry.observation_digest for entry in inventory.entries] == [pixels]


def test_unsupported_response_is_rejected_at_load(tmp_path) -> None:
    store = ObservationStore("hopg", root=tmp_path)
    digest = store.put(observation_from_result(_simulate()))
    record = store.record_path(digest)
    record.write_text(record.read_text().replace("IdealPhotonCounter", "Mystery"))
    with pytest.raises(ObservationStoreError):
        store.load(digest)


def test_rescore_leaves_the_source_observation_unchanged() -> None:
    stored = observation_from_result(_simulate())
    before = stored.digest
    stored.rescore(acquisition=replace(stored.acquisition, exposure_s=9.0))
    assert stored.digest == before


def test_reopened_pixel_metadata_matches_the_scoring_geometry(tmp_path) -> None:
    from pyrite.instrument.geometry import filter_path_lengths, planar_detector_rays

    result = _simulate()
    store = ObservationStore("hopg", root=tmp_path)
    loaded = store.load(store.put(observation_from_result(result)))
    assert result.spatial is not None
    region = (slice(None), slice(None))

    metadata = loaded.spatial.pixel_metadata(region=region)

    rays = planar_detector_rays(result.spatial.detector)
    flat = rays.solid_angle_sr.reshape(-1)
    # The stored solid angles are the ones the recomputed rays produce.
    np.testing.assert_allclose(metadata.solid_angle_sr, flat, rtol=1.0e-14)
    np.testing.assert_allclose(metadata.direction_lab, rays.directions_lab.reshape(-1, 3))
    np.testing.assert_allclose(np.linalg.norm(metadata.direction_lab, axis=1), 1.0)
    plate = pr.geometry.FilterPlate(
        "silicon", 0.05, (1.5, 10.0), pr.detectors.PlanarPose.from_observation(50.0, 60.0)
    )
    np.testing.assert_allclose(
        metadata.path_length_mm, filter_path_lengths(rays, (plate,)).reshape(-1, 1)
    )
    np.testing.assert_array_equal(
        metadata.tile_direction_lab,
        loaded.spatial.tile_directions_lab[metadata.tile_index],
    )
    covered = loaded.spatial.filter_coverage()[..., 0]
    np.testing.assert_array_equal(covered, metadata.path_length_mm[:, 0].reshape(4, 6) > 0.0)
    transmission = loaded.spatial.transmission_image(2_000.0)
    np.testing.assert_array_equal(transmission[~covered], 1.0)
    assert np.all((transmission[covered] > 0.0) & (transmission[covered] < 1.0))


def test_simulate_rejects_removed_pixel_scorer_keyword() -> None:
    """The scorer belongs to PlanarDetector after the 0.14 API removal."""
    current = _simulate()
    scene = current.provenance["scene"]
    with pytest.raises(TypeError, match="unexpected keyword argument 'pixel_scorer'"):
        pr.simulate(
            scene.beam,
            scene.target,
            replace(scene.detector, scorer=None),
            numerics=current.provenance["numerics"],
            filters=scene.filters,
            pixel_scorer=scene.detector.scorer,
            acquisition=scene.acquisition,
        )


@pytest.mark.parametrize("mode,seed", [("expected", None), ("poisson", 19)])
def test_native_reporting_matches_explicit_identity_counts_and_storage(tmp_path, mode, seed):
    request = pr.observations.Acquisition.native(
        exposure_s=0.001, mode=mode, seed=seed, hit_threshold_eV=600
    )
    result = _simulate(acquisition=request)
    native = observation_from_result(result)
    assert isinstance(native.acquisition, pr.observations.Acquisition)
    assert native.acquisition.measured_edges_eV == (250, 750, 1250, 1750, 2250, 2750, 3250)
    explicit_result = _simulate(acquisition=native.acquisition)
    explicit = observation_from_result(explicit_result)
    assert native.identity == explicit.identity
    assert native.source_identity_digest == explicit.source_identity_digest
    assert native.provenance["reporting_bins"]["policy"] == "native"
    assert "reporting_bins" not in explicit.provenance
    chosen = [(3, 5), (0, 0)]
    batch = result.acquire(pixels=chosen, components=("characteristic", "brem", "cxr"))
    other = explicit_result.acquire(pixels=chosen, components=("characteristic", "brem", "cxr"))
    np.testing.assert_array_equal(batch.expected, other.expected)
    np.testing.assert_array_equal(batch.counts, other.counts)
    reverse = result.acquire(pixels=chosen[::-1], components=("cxr", "brem", "characteristic"))
    # Reordering floating additions may change a final rounding bit; Poisson
    # integers replay exactly, while expectations agree at machine precision.
    if mode == "poisson":
        np.testing.assert_array_equal(batch.counts, reverse.counts[::-1])
    else:
        np.testing.assert_allclose(batch.counts, reverse.counts[::-1], rtol=5e-16, atol=0)
    store = ObservationStore("hopg", root=tmp_path)
    loaded = store.load(store.put(native))
    assert loaded.acquisition == native.acquisition
    assert loaded.provenance["reporting_bins"] == native.provenance["reporting_bins"]
    np.testing.assert_array_equal(
        loaded.acquisition_image(), result.acquisition_image(pixel_chunk=3)
    )
    # Equal resolved requests are one immutable object; the first writer's
    # non-identity provenance remains attached to it.
    assert store.put(explicit) == native.digest
    assert store.verify() == ()
    rescored = explicit.rescore(acquisition=request)
    assert rescored.identity == native.identity
    np.testing.assert_array_equal(rescored.acquisition_image(), result.acquisition_image())


def test_native_timepix_reporting_covers_mixed_domains_and_broadened_tails(monkeypatch, tmp_path):
    from pyrite.detectors import timepix_response

    line = np.array([1000.0, 1100.0])
    continuum = np.array([500.0, 2000.0, 3500.0])
    used_axes = []

    def directional(case, n_hats, *, transport_core):
        return {
            "E_grid": line,
            "E_grid_brem": continuum,
            "spec_by_direction": np.ones((len(n_hats), line.size)),
            "spec_characteristic_by_direction": np.ones((len(n_hats), line.size)),
            "brem_wide_by_direction": np.ones((len(n_hats), continuum.size)),
        }

    class DeterministicResponse:
        def __init__(self, energy):
            self.out_edges_eV = (
                np.array([0.0, 1000.0, 2000.0])
                if energy[-1] < 2000
                else np.array([0.0, 1500.0, 3000.0, 4500.0])
            )

        def apply_native(self, density):
            # Analytic fixture puts equal event mass in each measured bin,
            # including tails outside the component's source range.
            mass = np.sum(density, axis=-1, keepdims=True)
            return np.repeat(mass, self.out_edges_eV.size - 1, axis=-1)

    def get_response(energy, **kwargs):
        used_axes.append(tuple(energy))
        return DeterministicResponse(energy)

    monkeypatch.setattr(api, "run_case_directions", directional)
    monkeypatch.setattr(timepix_response, "get_response", get_response)
    native = observation_from_result(
        _simulate(
            acquisition=pr.observations.Acquisition.native(exposure_s=0.001), response=Timepix3()
        )
    )
    assert native.acquisition.measured_edges_eV == (0, 1000, 1500, 2000, 3000, 4500)
    assert set(used_axes) == {tuple(line), tuple(continuum)}
    assert native.provenance["reporting_bins"]["source"] == "response-measured-output"
    batch = native.acquire(pixels=[(0, 0)], components=("cxr", "brem", "characteristic"))
    assert batch.expected[0, -1] > 0
    np.testing.assert_array_equal(batch.underflow_expected, [0])
    np.testing.assert_array_equal(batch.overflow_expected, [0])
    reordered = native.acquire(pixels=[(0, 0)], components=("characteristic", "brem", "cxr"))
    np.testing.assert_array_equal(batch.counts, reordered.counts)
    explicit = native.rescore(acquisition=native.acquisition)
    assert explicit.identity == native.identity
    np.testing.assert_array_equal(
        explicit.acquire(pixels=[(0, 0)]).counts, native.acquire(pixels=[(0, 0)]).counts
    )
    loaded = ObservationStore("hopg", root=tmp_path)
    np.testing.assert_array_equal(
        loaded.load(loaded.put(native)).acquisition_image(), native.acquisition_image()
    )
