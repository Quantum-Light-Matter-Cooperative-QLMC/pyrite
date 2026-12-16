"""Independent chord, identity and replay checks for CPU assembly flights."""

import json

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    SubstanceRef,
    prepare_photon_geometry,
)
from pyrite.materials import CATALOG
from pyrite.montecarlo.transport import photon_navigation as nav
from tests.campaign.test_mesh_navigation import _ring, _snapshot
from tests.campaign.test_stl import _TETRA
from tests.montecarlo.transport.test_photon_histories import _assert_closed, _beam, _track


def _plate(z=0):
    hole = Cylinder(1, 4)
    return Placement(
        "plate",
        CSG("difference", Box((6, 6, 2)), hole),
        PlanarPose((0, 0, z)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )


def test_repeated_visits_spend_one_depth(monkeypatch):
    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    # x from -4 through [-3,-1] and [1,3] mm. One inverse mm.
    monkeypatch.setattr(
        nav, "_coefficients", lambda comp, energy: np.tile([1e-7, 0, 0, 0, 0], (len(energy), 1))
    )
    draws = np.column_stack((-np.expm1(-np.array([1.0, 3.0, 5.0])), np.zeros(3)))
    rays = _beam(3, 1e4, (-4e7, 0, 0), (1, 0, 0))
    hit = geom.first_interactions(*rays[:3], draws)
    np.testing.assert_array_equal(hit["layer"], [0, 0, -1])
    np.testing.assert_allclose(hit["distance_ang"], [2e7, 6e7, np.inf], rtol=1e-14)
    assert geom.paths == ("/plate",)


def test_mesh_and_boolean_history_replay(tmp_path):
    snapshot = _snapshot(tmp_path, _TETRA)
    assembly = Assembly((_plate(6),))
    geom = prepare_photon_geometry(assembly, catalog=CATALOG, stl=snapshot)
    assert geom.paths == ("/plate", "/part/1")
    copy = prepare_photon_geometry(
        Assembly.from_manifest(json.loads(json.dumps(assembly.to_manifest()))),
        catalog=CATALOG,
        stl=json.loads(json.dumps(snapshot)),
    )
    assert geom.digest == copy.digest
    rays = _beam(12, 5000, (0.2e7, 0.2e7, -1e7))
    rays[0][6:, 0] = 2e7
    result = _track(rays, geom)
    _assert_closed(result)
    assert set(result.interactions["layer"]) == {0, 1}
    again = _track(rays, copy)
    for name in ("ledger", "interactions", "exits", "charged"):
        for key, values in getattr(result, name).items():
            np.testing.assert_array_equal(values, getattr(again, name)[key])
    with pytest.raises(ValueError, match="CPU"):
        _track(rays, geom, backend="cuda")


def test_refuse_unsupported_geometry(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        prepare_photon_geometry(
            Assembly((_plate(),)), catalog=CATALOG, stl=_snapshot(tmp_path, _TETRA)
        )
    with pytest.raises(ValueError, match="convex"):
        prepare_photon_geometry(catalog=CATALOG, stl=_snapshot(tmp_path, _ring(6)))


def test_prepared_stack_matches_legacy_and_refuses_aperture():
    from pyrite.montecarlo.transport.photon_histories import PhotonAperture

    aluminum = SubstanceRef("medium", "aluminum")
    composition = aluminum.composition(catalog=CATALOG)
    geom = prepare_photon_geometry(
        Assembly(
            tuple(
                Placement(name, Box((4, 4, 1)), PlanarPose((0, 0, z)), aluminum, "transport")
                for name, z in (("front", 0.5), ("rear", 2.5))
            )
        ),
        catalog=CATALOG,
    )
    layers = [(0.0, 1e7, composition), (2e7, 3e7, composition)]
    rays = _beam(128, 30000, (0, 0, -1e7))
    rays[0][64:, 2] = 1.5e7
    actual = _track(rays, geom, source_time_ang=np.arange(128))
    reference = _track(rays, layers, width_ang=4e7, height_ang=4e7, source_time_ang=np.arange(128))
    _assert_closed(actual)
    assert set(actual.interactions["layer"]) == {0, 1}
    for name in ("ledger", "interactions", "charged", "exits"):
        for key, values in getattr(reference, name).items():
            got = getattr(actual, name)[key]
            if values.dtype.kind == "f":
                np.testing.assert_allclose(got, values, rtol=1e-12, atol=1e-7, equal_nan=True)
            else:
                np.testing.assert_array_equal(got, values)
    inside = PhotonAperture((0, 0, 0.5e7), (1, 0, 0), (0, 1, 0), 1e7, 1e7)
    with pytest.raises(ValueError, match="scoring surface"):
        _track(rays, geom, aperture=inside)


def test_empty_beam_misses_and_stale_stl(tmp_path):
    snapshot = _snapshot(tmp_path, _TETRA)
    geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    snapshot["geometry"]["mm_per_unit"] = 2.0
    with pytest.raises(ValueError, match="stale"):
        prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    for count in (0, 3):
        rays = _beam(count, 1e4, (2e7, 2e7, 0))
        hit = geom.first_interactions(*rays[:3], np.zeros((count, 2)))
        np.testing.assert_array_equal(hit["layer"], np.full(count, -1))
        assert np.isinf(hit["distance_ang"]).all()


def test_refuse_coupled_scene_before_first_flight():
    from pyrite.montecarlo.transport.photon_coupling import track_coupled_histories
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage
    from tests.montecarlo.transport.test_photon_coupling import HalfRadiator

    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    with pytest.raises(ValueError, match="charged feedback requires Box"):
        scene_feedback_stage(geom, photon_cutoff_eV=1e3)
    with pytest.raises(ValueError, match="charged"):
        track_coupled_histories(
            *_beam(1, 1e4), geom, seed=1, photon_cutoff_eV=1e3, charged_stage=HalfRadiator()
        )


def test_aperture_through_hole_keeps_original_normalization():
    from pyrite.montecarlo.runner.photon_emission import score_photon_sources
    from pyrite.montecarlo.transport.photon_histories import PhotonAperture
    from pyrite.montecarlo.transport.photon_sources import WeightedPhotonSources

    geom = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    rays = _beam(2, 5000, (0, 0, -2e7))
    rays[3][:] = [2.0, 3.0]
    sources = WeightedPhotonSources(*rays, np.zeros(2, int), np.arange(2))
    aperture = PhotonAperture((0, 0, 2e7), (1, 0, 0), (0, 1, 0), 1e7, 1e7)
    score = score_photon_sources(
        sources,
        geom,
        aperture,
        [4000, 6000],
        n_primaries=10,
        seed=341,
        photon_cutoff_eV=1000,
        electron_cutoff_eV=1000,
    )
    _assert_closed(score.histories)
    assert score.detected_per_primary == 0.5
    np.testing.assert_allclose(score.direct_per_primary_eV, [5 / (10 * 2000)])
    np.testing.assert_array_equal(score.redistributed_per_primary_eV, [0.0])


def test_resolved_overlap_smaller_than_legacy_contact_tolerance():
    from dataclasses import replace

    # A one-ULP intrusion of the second box must not acquire two rates.
    first = replace(_plate(), item=Box((2, 2, 2)))
    second = replace(first, key="rear", pose=PlanarPose((0, 0, np.nextafter(2.0, 0.0))))
    with pytest.raises(ValueError, match="overlap"):
        prepare_photon_geometry(Assembly((first, second)), catalog=CATALOG)


def test_charged_frame_tolerance_does_not_restrict_photon_only_preparation():
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage

    pose = PlanarPose((0, 0, 0), x_axis=(1, 0, 5e-11))
    part = Placement("foil", Box((1, 2, 3)), pose, SubstanceRef("crystal", "silicon"), "transport")
    geometry = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    assert geometry.paths == ("/foil",)
    with pytest.raises(ValueError, match="orthonormal"):
        scene_feedback_stage(geometry, photon_cutoff_eV=1e3)


def test_unsupported_feedback_names_occurrence():
    from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage

    part = Placement(
        "slotted",
        CSG("difference", Box((2, 2, 2)), Box((1, 3, 3))),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    with pytest.raises(ValueError, match=r"/slotted: charged feedback.*nonrectangular"):
        scene_feedback_stage(geom, photon_cutoff_eV=1e3)
