"""Analytic chords and accepted spectra of a finite rectangular entrance slit."""

from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite.config import AngularSampling, FixedSampling
from pyrite.detectors import (
    AlexS,
    IdealPhotonCounter,
    PixelGrid,
    PlanarDetector,
    PlanarPose,
    SlitAcceptance,
    TabulatedEfficiency,
)
from pyrite.detectors.alexs_response import AlexsFormat
from pyrite.detectors.grating import Grating
from pyrite.detectors.grating_image import alexs_spectrometer_image
from pyrite.geometry import FilterPlate, Slit
from pyrite.instrument import primary_transmission
from pyrite.instrument.attenuation import attenuation_matrix
from pyrite.instrument.geometry import (
    filter_path_lengths,
    planar_detector_rays,
    ray_box_path_lengths,
)
from pyrite.instrument.scene import scene_payload
from pyrite.observations import Acquisition, Observation
from pyrite.storage import ObservationStore
from pyrite.units import Q_


def _slit() -> Slit:
    return Slit(
        "silicon", 2.0, (4.0, 6.0), PlanarPose((0.0, 0.0, 5.0)), width_mm=2.0, length_mm=3.0
    )


def test_slit_validates_opening_and_retains_numeric_fields():
    slit = Slit(
        "silicon",
        thickness=Q_(2000, "um"),
        size=Q_([4, 6], "mm"),
        pose=_slit().pose,
        width=Q_(2000, "um"),
        length=Q_(3, "mm"),
    )
    assert slit == _slit()
    assert slit.width == Q_(2, "mm")
    assert slit.length == Q_(3, "mm")
    assert slit.with_width(Q_(20, "um")).width_mm == pytest.approx(0.02)
    assert slit.with_length(Q_(4, "mm")).length_mm == 4
    for field, limit in (("width_mm", 4), ("length_mm", 6)):
        for value in (0.0, -1.0, np.inf, np.nan, limit, limit + 1):
            with pytest.raises(ValueError, match=field):
                replace(slit, **{field: value})
    with pytest.raises(TypeError, match="mutually exclusive"):
        replace(slit, width=Q_(0.2, "mm"))
    with pytest.raises(TypeError, match="Pint"):
        slit.with_width(0.1)
    with pytest.raises(ValueError, match="width_mm"):
        slit.with_size(Q_([1, 10], "mm"))


def _ray(x=0.0):
    detector = PlanarDetector(PlanarPose((x, 0.0, 10.0)), size_mm=(0.1, 0.1))
    return planar_detector_rays(detector)


@pytest.mark.parametrize(
    ("x", "depth"),
    [
        (0.0, 0.0),  # clear
        (10 / 6, 0.0),  # touches the opening at the downstream edge only
        (2.0, 1.0),  # x = z/5, hits the inner wall at z = 5
        (4.0, 1.0),  # x = 2z/5, exits the outer wall at z = 5
        (6.0, 0.0),  # misses the whole body
    ],
)
def test_oblique_slit_chord_and_transmission(x, depth):
    paths = filter_path_lengths(_ray(x), (_slit(),))
    chord = depth * np.hypot(1.0, x / 10)
    np.testing.assert_allclose(paths, chord, atol=1e-14, rtol=0)
    transmission = primary_transmission(paths, [[1.5, np.inf]])
    np.testing.assert_allclose(transmission[0, 0, 0], np.exp(-1.5 * chord), rtol=2e-14)
    assert transmission[0, 0, 1] == (1.0 if depth == 0 else 0.0)


def test_tilted_slit_sums_two_separate_jaw_chords():
    # At 45 degrees the on-axis ray runs through 1 mm of each jaw
    # in local z, with the full 2 mm clear width in between.
    pose = PlanarPose((0, 0, 5), normal=(1, 0, 1), x_axis=(1, 0, -1))
    slit = replace(_slit(), pose=pose, thickness_mm=4.0, size_mm=(8.0, 8.0))
    np.testing.assert_allclose(ray_box_path_lengths(_ray(), slit), 2 * np.sqrt(2), rtol=1e-14)


def test_shallow_ray_grazing_a_rolled_opening_is_clear_only_at_the_lip():
    pose = PlanarPose.from_observation(399.975, 45, roll_deg=18)
    slit = Slit("tungsten", 0.05, (4, 6), pose, width_mm=0.04, length_mm=0.8)
    # In the slit frame x reaches precisely 20 μm at z = 400 mm.
    for offset, clear in ((0, True), (1e-9, False)):
        detector_pose = PlanarPose.from_observation(
            401, 45, roll_deg=18, offset_mm=((0.02 + offset) * 401 / 400, 0)
        )
        rays = planar_detector_rays(PlanarDetector(detector_pose, size_mm=(0.1, 0.1)))
        assert (ray_box_path_lengths(rays, slit)[0, 0] == 0) == clear


@pytest.mark.parametrize(("x", "y"), [(1.2, 0), (0, 2), (1, 2)])
def test_jaw_end_and_shared_seam_match_plate(x, y):
    # The seam at x = width / 2 belongs to the closed end only once.
    slit = replace(_slit(), pose=PlanarPose((x, y, 5)), thickness_mm=0.005)
    plate = FilterPlate(slit.material, slit.thickness_mm, slit.size_mm, slit.pose)
    energy = np.array([0.0, 2_000.0, 8_000.0])

    def transmission(body):
        return primary_transmission(
            filter_path_lengths(_ray(), (body,)), attenuation_matrix((body,), energy)
        )

    assert 0 < transmission(plate)[0, 0, 1] < 1
    np.testing.assert_array_equal(transmission(slit), transmission(plate))


def _scene(detector, filters):
    return pr.Scene(
        pr.Beam(30.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", 1_000.0, tilt_deg=60.0, width=None, height=None),
        detector,
        filters=filters,
    )


def test_overlap_checks_actual_jaws_including_ends():
    slit = replace(_slit(), name="entrance")
    detector = PlanarDetector(PlanarPose((0, 0, 10)), pixels=PixelGrid((3, 3), (0.1, 0.1)))
    insert = FilterPlate("silicon", 0.1, (2, 3), slit.pose)
    _scene(detector, (slit, insert))  # touches the four sides of the opening
    for size in ((2.01, 3), (2, 3.01)):
        with pytest.raises(ValueError, match="must not overlap"):
            _scene(detector, (replace(insert, size_mm=size), slit))
    with pytest.raises(ValueError, match="must not overlap"):
        _scene(detector, (slit, _slit()))
    with pytest.raises(ValueError, match="unique"):
        _scene(detector, (slit, replace(insert, name=slit.name)))
    with pytest.raises(ValueError, match="before the detector plane"):
        _scene(detector, (replace(slit, pose=detector.pose),))


def test_grazing_pupil_uses_the_sightline_for_an_upstream_slit():
    # Plane z - 8x = 50. The near jaw crosses the parallel plane z - 8x = 0
    # through the source, but all material is safely inside 4 <= z <= 6.
    pose = PlanarPose((0, 0, 50), normal=(-8, 0, 1), x_axis=(1, 0, 8))
    pupil = PlanarDetector(pose, pixels=PixelGrid((1, 3), (1, 1)))
    slit = _slit()
    scene = _scene(pupil, (slit,))
    rays = planar_detector_rays(pupil)
    np.testing.assert_array_equal(filter_path_lengths(rays, scene.filter_plates), 0)
    # The slit may neither touch the source nor cut through the tilted pupil.
    with pytest.raises(ValueError, match="upstream of the slit"):
        _scene(pupil, (replace(slit, pose=PlanarPose((0, 0, 1))),))
    with pytest.raises(ValueError, match="before the detector plane"):
        _scene(pupil, (replace(slit, size_mm=(12, 6)),))
    with pytest.raises(ValueError, match="downstream of the source"):
        _scene(pupil, (FilterPlate("silicon", 2, (4, 6), slit.pose),))


def test_offset_plane_can_separate_the_whole_slit_along_its_normal():
    # x=z clears both lips. Only the detector normal separates the whole
    # plate from the source since one corner has x+z < 0.
    plane = PlanarDetector(PlanarPose((10, 0, 10)), pixels=PixelGrid((1, 1), (1, 1)))
    slit = replace(_slit(), pose=PlanarPose((5, 0, 5)), size_mm=(20, 6), width_mm=3)
    scene = _scene(plane, (slit,))
    np.testing.assert_array_equal(
        filter_path_lengths(planar_detector_rays(plane), scene.filter_plates), 0
    )


def test_second_aperture_clips_the_projected_entrance():
    # At 100 mm the five rays are 10 µm apart. At 200 mm they are
    # 20 µm apart, so only the central ray clears the second 30 µm gap.
    detector = PlanarDetector(PlanarPose((0, 0, 300)), pixels=PixelGrid((1, 5), (0.1, 0.03)))
    entrance = Slit("tungsten", 0.05, (4, 6), PlanarPose((0, 0, 100)), width_mm=0.03, length_mm=1.0)
    stop = replace(entrance, pose=PlanarPose((0, 0, 200)))
    scene = _scene(detector, (entrance, stop))
    paths = filter_path_lengths(planar_detector_rays(detector), scene.filter_plates)
    np.testing.assert_array_equal(paths[0, :, 0] == 0, [False, True, True, True, False])
    np.testing.assert_array_equal(paths[0, :, 1] == 0, [False, False, True, False, False])
    transmitted = primary_transmission(paths, [[np.inf], [np.inf]])
    np.testing.assert_array_equal(transmitted[0, :, 0], [0, 0, 1, 0, 0])


def test_rolled_slit_snapshot_preserves_the_opening():
    slit = replace(_slit(), pose=PlanarPose((0, 0, 5), x_axis=(0, 1, 0)))
    parts = scene_payload((slit,), None)["filters"]
    # After a quarter turn the jaws sit at ±1.5 mm in y and the ends
    # at ±2.25 mm in x. Neither pair covers the central 3 x 2 mm opening.
    centers = sorted(tuple(part["pose"]["center_mm"]) for part in parts)
    assert centers == [(-2.25, 0, 5), (0, -1.5, 5), (0, 1.5, 5), (2.25, 0, 5)]
    assert sorted(part["size_mm"] for part in parts) == [[1, 6], [1, 6], [2, 1.5], [2, 1.5]]


def test_slit_cannot_be_lowered_as_a_solid_photon_transport_box():
    detector = PlanarDetector(PlanarPose((0, 0, 10)), size_mm=(2, 3))
    scene = _scene(detector, (_slit(),))
    physics = pr.Physics(
        elastic_model="mott",
        inelastic_model="continuous",
        straggling=False,
        atomic_electron_deflection="none",
        bremsstrahlung_model="bremslib",
        radiative_model="bremslib-soft-hard",
        photon_transport=pr.PhotonTransport((1_000, 3_000), n_samples=1),
    )
    with pytest.raises(ValueError, match="Slit supports primary attenuation only"):
        api.build_case(replace(scene, physics=physics))


def test_opaque_slit_matches_opening_and_narrow_scalar_acceptance(tmp_path):
    # A 40 μm by 800 μm aperture at the exit face. Project the grid to
    # 1 mm beyond that face so pixel centres straddle both pairs of edges.
    distance = 400.0
    slit = Slit(
        "tungsten",
        0.05,
        (4, 6),
        PlanarPose.from_observation(distance - 0.025, 60.0),
        width_mm=0.04,
        length_mm=0.8,
    )
    numerics = pr.Numerics(sampling=FixedSampling(cxr_histories=1, brem_histories=1))

    def plan_for(shape, filters):
        pixels = PixelGrid(shape, (0.1 * 401 / 400, 0.01 * 401 / 400))
        detector = PlanarDetector(PlanarPose.from_observation(401, 60), pixels=pixels)
        observation = Observation(
            sampling=AngularSampling(shape),
            response=IdealPhotonCounter(),
            acquisition=Acquisition(exposure_s=1.0, measured_edges_eV=(0.0, 500.0)),
        )
        return api.observation_plan(_scene(detector, filters), numerics, observation=observation)

    def score(plan):
        n = len(plan.directions_sample)
        energy = np.array([100.0, 200.0])
        output = {
            "E_grid": energy,
            "E_grid_brem": energy,
            "spec_by_direction": np.ones((n, 2)),
            "spec_characteristic_by_direction": np.zeros((n, 2)),
            "brem_wide_by_direction": np.zeros((n, 2)),
        }
        result = plan.assemble(output, provenance={})
        _, spectra = result.spatial.spectra(region=(slice(None), slice(None)))
        return result, spectra.reshape(*result.spatial.ray_map.tile_index.shape, 2)

    plan = plan_for((10, 6), (slit,))
    result, full = score(plan)
    _, opening = score(plan_for((8, 4), ()))
    np.testing.assert_allclose(full[1:-1, 1:-1], opening, rtol=2e-14)
    np.testing.assert_allclose(full.sum(axis=(0, 1)), opening.sum(axis=(0, 1)), rtol=2e-14)
    # Midpoint solid-angle quadrature error is bounded to leading order by
    # (pitch_y² + pitch_x²) / (8 L²) ≈ 8e-9 for this paraxial rectangle.
    omega = SlitAcceptance(distance, 0.04, 0.8, roll_deg=0).resolve()[2]
    np.testing.assert_allclose(full.sum(axis=(0, 1)), omega, rtol=1e-8)
    store = ObservationStore("slit", root=tmp_path)
    digest = store.put(result)
    reopened = store.load(digest)
    assert reopened.identity.payload == result.identity.payload
    np.testing.assert_array_equal(
        reopened.spatial.ray_map.path_length_mm, result.spatial.ray_map.path_length_mm
    )
    assert plan_for((10, 6), (replace(slit, name="renamed"),)).find_reusable(store) is not None
    for changed in (replace(slit, width_mm=0.041), replace(slit, length_mm=0.81)):
        adjusted = plan_for((10, 6), (changed,))
        assert adjusted.source_identity_digest == plan.source_identity_digest
        assert adjusted.find_reusable(store) is None


def test_slit_plane_keeps_line_shifts_across_and_along_slit(monkeypatch):
    pose = PlanarPose.from_observation(400, 60)
    detector = PlanarDetector(pose, pixels=PixelGrid((3, 3), (0.1, 0.01)))
    slit = Slit(
        "tungsten",
        0.05,
        (4, 6),
        PlanarPose.from_observation(399.97, 60),
        width_mm=0.03,
        length_mm=0.3,
    )
    scene = _scene(detector, (slit,))
    numerics = pr.Numerics(sampling=FixedSampling(cxr_histories=1, brem_histories=1))

    def line_source(case, n_hats, *, transport_core):
        # A unit line shifts linearly with local x and quadratically with y.
        # The sample and detector share a 60° tilt, so reconstruct local
        # x and y directly from the sample-frame directions.
        hits = n_hats * (400 / n_hats[:, 2])[:, None]
        p = np.rint(hits[:, 0] / 0.01).astype(int)
        q = np.rint(hits[:, 1] / 0.1).astype(int)
        line = np.eye(6)[2 + p + q**2]
        energy = np.arange(100.0, 106.0)
        return {
            "E_grid": energy,
            "E_grid_brem": energy,
            "spec_by_direction": line,
            "spec_characteristic_by_direction": np.zeros_like(line),
            "brem_wide_by_direction": np.zeros_like(line),
        }

    monkeypatch.setattr(api, "run_case_directions", line_source)

    def run(body, shape):
        request = Observation(sampling=AngularSampling(shape))
        result = pr.simulate(
            replace(scene, filters=(body,)), numerics=numerics, observation=request
        )
        assert result.spatial is not None
        _, spectra = result.spatial.spectra(region=(slice(None), slice(None)))
        return result, spectra.reshape(3, 3, 6)

    fine, resolved = run(slit, (3, 3))
    _, coarse = run(slit, (3, 1))
    np.testing.assert_array_equal(resolved.argmax(axis=2), [[2, 3, 4], [1, 2, 3], [2, 3, 4]])
    np.testing.assert_array_equal(coarse.argmax(axis=2), [[3, 3, 3], [2, 2, 2], [3, 3, 3]])
    np.testing.assert_allclose(resolved.sum(axis=2), coarse.sum(axis=2), rtol=2e-14)
    changed, _ = run(replace(slit, width_mm=0.031), (3, 3))
    assert fine.provenance["identity_digest"] == changed.provenance["identity_digest"]
    assert (
        fine.provenance["observation_identity_digest"]
        != changed.provenance["observation_identity_digest"]
    )
    assert fine.provenance["observation"]["filters"][0]["shape"] == "slit"

    # Project the actual accepted spectra onto one CCD row per slit strip.
    # Unit eV spacing and zero endpoints make the node sum the line integral.
    energy, rows = fine.spatial.row_spectra()
    sensor = AlexsFormat(256, 3, 0.0135)
    grating = Grating(
        1000, np.deg2rad(86.0), efficiency_curve=TabulatedEfficiency((95, 110), (0.2, 0.2))
    )
    response = AlexS(sensor_format=(256, 3), qe=TabulatedEfficiency((95, 110), (0.5, 0.5)))
    frame = alexs_spectrometer_image(
        energy,
        rows * 1e9,
        grating,
        response,
        exposure_s=1.0,
        sensor=sensor,
        distance_mm=200,
        dark=False,
    )
    counts = frame.expected_photons.sum(axis=1)
    np.testing.assert_allclose(counts, 0.1 * 1e9 * resolved.sum(axis=(1, 2)), rtol=1e-11)
    centroids = (frame.expected_photons @ frame.column_mm) / counts
    assert centroids[0] == pytest.approx(centroids[2], abs=1e-12)
    assert centroids[0] + sensor.pitch_mm < centroids[1]
