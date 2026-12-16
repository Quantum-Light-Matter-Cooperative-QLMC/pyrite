"""Production admission and original-pins replay for charged filter re-entry."""

from copy import deepcopy
from dataclasses import replace

import pytest

from pyrite.montecarlo.runner import photon_aperture as photon
from pyrite.montecarlo.transport.photon_histories import PhotonAperture
from pyrite.montecarlo.transport.photon_navigation import PhotonBox
from tests.montecarlo.cascades.test_coupled_radiative_runner import (
    synthetic_si_tables as synthetic_si_tables,
)
from tests.montecarlo.transport.test_photon_coupling import silicon_stage as silicon_stage
from tests.montecarlo.transport.test_photon_production import selected as selected


@pytest.fixture
def filter_case(selected):
    base = replace(
        selected.base,
        elastic_model="elsepa",
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
    )
    config = replace(selected.config, charged_feedback=True, electron_cutoff_eV=5000.0)
    box = PhotonBox(
        (0.0, 0.0, 5e5),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1e5, 1e5, 1e4),
        base.composition,
    )
    aperture = PhotonAperture((0.0, 0.0, 1e6), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2e5, 2e5)
    return base, config, box, aperture


def _context(filter_case, material="silicon", **kw):
    base, config, box, aperture = filter_case
    return photon.prepare_source(
        base,
        config,
        aperture,
        [box],
        base.crystal_width_mm * 1e7,
        base.crystal_height_mm * 1e7,
        "per-electron",
        box_materials=[material],
        **kw,
    )


def test_production_admits_filter_reentry_and_pins_every_body(filter_case):
    context = _context(filter_case)
    stage = context["stage"]
    assert len(stage.regions) == 2
    assert stage.backend == "cpu"
    feedback = context["feedback_identity"]
    assert feedback["model"] == "cpu-charged-scene-feedback-v1"
    assert feedback["box_materials"] == ["silicon"]
    assert feedback["tables"] and feedback["positron_tables"]
    assert feedback["max_crossings"] == stage.max_crossings
    assert [r.stage.base.transport["inelastic_materials"] for r in stage.regions] == [
        ["silicon"],
        ["silicon"],
    ]


def test_reentry_record_reconstructs_materials_and_refuses_changed_pins(filter_case, monkeypatch):
    base, _, _, _ = filter_case
    context = _context(filter_case)
    record = photon.photon_case_record(base, "0" * 64, context)
    case = replace(base, photon_transport=record)
    restored = photon.prepare_photon_case(case, "per-electron")
    assert restored["feedback_identity"] == context["feedback_identity"]
    assert photon.prepare_photon_case(case)["feedback_identity"] == context["feedback_identity"]
    with pytest.raises(ValueError, match="identity or data pins changed"):
        photon.prepare_photon_case(case, "auto")
    corrupt = deepcopy(record)
    corrupt["identity"]["charged_feedback"]["tables"]["new-table"] = "1" * 64
    with pytest.raises(ValueError, match="identity or data pins changed"):
        photon.prepare_photon_case(replace(base, photon_transport=corrupt), "per-electron")


def test_filter_composition_must_match_its_charged_material_key(filter_case):
    base, config, box, aperture = filter_case
    with pytest.raises(ValueError, match="composition"):
        photon.prepare_source(
            base,
            config,
            aperture,
            [replace(box, composition=(("Cu", 0.08),))],
            base.crystal_width_mm * 1e7,
            base.crystal_height_mm * 1e7,
            "per-electron",
            box_materials=["silicon"],
        )


def test_feedback_filter_without_shell_material_refused_before_primary(filter_case):
    base, config, box, aperture = filter_case
    with pytest.raises(ValueError, match="catalog material"):
        photon.prepare_source(
            base,
            config,
            aperture,
            [box],
            base.crystal_width_mm * 1e7,
            base.crystal_height_mm * 1e7,
            "per-electron",
        )


def test_catalog_filter_without_shell_data_refuses_before_resource_loading(filter_case):
    from pyrite.materials import CATALOG
    from pyrite.materials._composition import resolve_composition

    base, config, box, aperture = filter_case
    copper = replace(box, composition=resolve_composition("copper", catalog=CATALOG))
    with pytest.raises(ValueError, match="no conduction-band shell data"):
        photon.prepare_source(
            base,
            config,
            aperture,
            [copper],
            base.crystal_width_mm * 1e7,
            base.crystal_height_mm * 1e7,
            "per-electron",
            box_materials=["copper"],
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("material", "round_filter", "slot"),
    [
        ("silicon", False, False),
        ("sio2", False, False),
        ("silicon", True, False),
        ("silicon", False, True),
        ("silicon", False, "bore"),
    ],
    ids=["silicon", "sio2", "silicon-cylinder", "slot", "bore"],
)
def test_primary_reentry_capture_and_replay(
    filter_case, tmp_path, monkeypatch, material, round_filter, slot
):
    import numpy as np

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import case_tables, photon_primary
    from pyrite.montecarlo.runner.artifacts import spectrum_from_artifact
    from pyrite.montecarlo.trajectories import TrajectoryCapture, read_trajectory_artifact

    base, config, box, aperture = filter_case
    base = replace(base, secondary_threshold_eV=5000.0, cascade_rng_model="lineage-addressed-v1")
    config = replace(config, primary_reentry=True)
    box = replace(box, center_ang=(0.0, 0.0, 1e5), half_extent_ang=(1e7, 1e7, 7e4))
    if slot:
        from pyrite.campaign.assembly_photons import _boolean_filter_recipe
        from pyrite.detectors import PlanarPose
        from pyrite.geometry import CSG, Box, Cylinder, Placement, SubstanceRef
        from pyrite.montecarlo.transport._boolean import boolean_filter_region

        shape = CSG(
            "difference",
            Box((2, 2, 0.014)),
            Cylinder(0.75, 0.002) if slot == "bore" else Box((1.5, 3, 0.002)),
            right_pose=PlanarPose((-0.5, 0, -0.00599)),
        )
        part = Placement(
            "slot", shape, PlanarPose((0, 0, 0.01)), SubstanceRef("crystal", "silicon"), "filter"
        )
        box = boolean_filter_region(box, _boolean_filter_recipe(part))
    if round_filter:
        from pyrite.montecarlo.transport.photon_navigation import _OrientedCylinder

        box = _OrientedCylinder(box.center_ang, 1e7, 7e4, box.composition, box.axes)
    if material == "sio2":
        from pyrite.materials import CATALOG
        from pyrite.materials._composition import resolve_composition

        # Keep the low edge clear of the slab across the full 2 mm width.
        angle = np.radians(0.04)
        c, s = np.cos(angle), np.sin(angle)
        box = replace(
            box,
            axes=((c, 0, -s), (0, 1, 0), (s, 0, c)),
            composition=resolve_composition(material, catalog=CATALOG),
        )
    monkeypatch.setattr(case_tables, "case_table_markers", photon.case_table_markers)
    context = _context((base, config, box, aperture), material)
    assert context["feedback_identity"]["box_materials"] == [material]
    assert set(context["tables"]) == {element for element, _ in box.composition}
    case = replace(base, photon_transport=photon.photon_case_record(base, "0" * 64, context))
    observed = []
    score = photon.score_bremslib_continuum

    def record(segments, *args, **kwargs):
        observed.append((segments, kwargs["n_primaries"]))
        return score(segments, *args, **kwargs)

    monkeypatch.setattr(photon, "score_bremslib_continuum", record)
    capture = TrajectoryCapture(str(tmp_path))
    output = runner.run_case(case, transport_core="per-electron", trajectory_capture=capture)
    artifact = read_trajectory_artifact(capture.path_for(case))
    visits = artifact.transport["primary_visits"]
    rows = visits["segments"]
    identity = artifact.case["photon_transport"]["identity"]
    assert identity["charged_feedback"]["box_materials"] == [material]
    np.testing.assert_array_equal(
        identity["boxes"][0]["frame" if round_filter else "axes"], box.axes
    )
    frame = identity["charged_feedback"]["target_crystal_frame"]
    assert frame["region"] == 0 and frame["crystal"] == base.crystal
    assert (
        output["photon_aperture"]["metadata"]["provenance"]["charged_feedback"][
            "target_crystal_frame"
        ]
        == frame
    )
    plate = rows["layer"] == 1
    local = (rows["r_mid"][plate] - box.center_ang) @ np.asarray(box.axes).T
    if slot:
        outside = (
            np.hypot(local[:, 0] + 5e6, local[:, 1]) >= 7.5e6
            if slot == "bore"
            else local[:, 0] >= 2.5e6
        )
        assert np.all((abs(local[:, 2] + 59900) >= 1e4) | outside)
        assert np.any((local[:, 2] > -49900) & (rows["visit"][plate] >= 2))
    if round_filter:
        assert np.all(np.hypot(local[:, 0], local[:, 1]) <= box.radius_ang)
    assert np.all(np.abs(local) <= np.asarray(box.half_extent_ang) + 1e-8)
    assert np.all((rows["r_mid"][~plate, 2] >= 0) & (rows["r_mid"][~plate, 2] <= 2e4))
    ((source, count),) = observed
    assert count == base.Ne_brem
    np.testing.assert_array_equal(
        source["layer"],
        np.concatenate([np.zeros_like(artifact.transport["elec_id"]), rows["layer"]]),
    )
    assert set(source["layer"]) == {0, 1}
    for name in ("r_mid", "v_hat", "L_ang", "elec_id"):
        np.testing.assert_array_equal(
            source[name], np.concatenate([artifact.transport[name], rows[name]])
        )
    # Earliest added row follows a forward exit of the same history.
    # Intersect the ray leaving the slab with the front plane of the plate.
    first = np.argmin(rows["t_start_ang"] + rows["t0_ang"])
    direction = rows["v_hat"][first]
    target = artifact.transport
    candidates = np.flatnonzero(
        (target["elec_id"] == rows["elec_id"][first])
        & np.all(np.abs(target["v_hat"] - direction) < 1e-14, axis=1)
    )
    last = candidates[np.argmax(target["t_end_ang"][candidates])]
    energy = target["E_end_keV"][last]
    beta = np.sqrt(energy * (energy + 2 * 510.99895)) / (energy + 510.99895)
    origin = target["r_mid"][last] + 0.5 * target["L_ang"][last] * direction
    normal = np.asarray(box.axes[2])
    gap = ((box.center_ang - origin) @ normal - box.half_extent_ang[2]) / (direction @ normal)
    assert gap > 0
    expected = target["t_end_ang"][last] + target["t0_ang"][last] + gap / beta
    assert rows["t_start_ang"][first] + rows["t0_ang"][first] == pytest.approx(expected, rel=1e-13)
    assert 1 in rows["layer"]
    assert 0 in rows["layer"]
    assert np.all(rows["visit"][rows["layer"] == 0] >= 2)
    np.testing.assert_allclose(
        visits["incident_eV"],
        sum(visits[k] for k in ("escaped_eV", "deposited_eV", "binding_eV", "radiated_eV")),
        rtol=2e-12,
    )
    scene = context["stage"]
    with pytest.raises(RuntimeError, match="max_crossings"):
        photon_primary.continue_primaries(
            artifact.transport, replace(scene, max_crossings=1), base.seed
        )
    # Force a storage retry on the first body without changing the random streams.
    from pyrite.montecarlo.runner import step_budget
    from pyrite.montecarlo.transport import TransportStepLimitError

    launch = photon_primary._launch_cascade
    budgets = []

    def retry_once(stage, batch, seed):
        budgets.append(stage.transport["max_steps"])
        if len(budgets) == 1:
            raise TransportStepLimitError(1, len(batch["key"]), budgets[0])
        return launch(stage, batch, seed)

    monkeypatch.setattr(step_budget, "initial_step_budget", lambda: 200_000)
    monkeypatch.setattr(photon_primary, "_launch_cascade", retry_once)
    retried = photon_primary.continue_primaries(artifact.transport, scene, base.seed)
    assert budgets[:2] == [200_000, 400_000]
    for name, values in rows.items():
        np.testing.assert_array_equal(retried["segments"][name], values)
    monkeypatch.setattr(
        photon_primary, "_launch_cascade", lambda *a, **kw: pytest.fail("retransport")
    )
    replay = spectrum_from_artifact(artifact)
    assert replay["photon_aperture"]["metadata"] == output["photon_aperture"]["metadata"]
    for key, values in output["photon_aperture"]["arrays"].items():
        np.testing.assert_array_equal(replay["photon_aperture"]["arrays"][key], values)


def test_primary_mode_and_pins(filter_case):
    base, config, box, aperture = filter_case
    assert (
        "primary_reentry"
        not in photon.photon_case_record(base, "0" * 64, _context(filter_case))["selection"]
    )
    with pytest.raises(ValueError, match="charged_feedback"):
        replace(config, primary_reentry=True, charged_feedback=False)
    enabled = replace(config, primary_reentry=True)
    with pytest.raises(ValueError, match="matching electron cutoffs"):
        _context((base, enabled, box, aperture))
    base = replace(base, secondary_threshold_eV=5000.0, cascade_rng_model="lineage-addressed-v1")
    context = _context((base, enabled, box, aperture))
    record = photon.photon_case_record(base, "0" * 64, context)
    record["selection"].pop("primary_reentry")
    with pytest.raises(ValueError, match="identity or data pins changed"):
        photon.prepare_photon_case(replace(base, photon_transport=record))


def test_primary_crystal_frame_replay(filter_case):
    base, config, box, aperture = filter_case
    base = replace(
        base,
        secondary_threshold_eV=5000.0,
        cascade_rng_model="lineage-addressed-v1",
        beam_uvw=None,
        surface_hkl=(1, 1, 0),
        azimuth_rad=0.45,
        recip_miscut_rad=(0.02, 0.3),
    )
    context = _context((base, replace(config, primary_reentry=True), box, aperture))
    record = photon.photon_case_record(base, "0" * 64, context)
    feedback = record["identity"]["charged_feedback"]
    frame = feedback["target_crystal_frame"]
    assert frame == dict(
        region=0,
        crystal=base.crystal,
        beam_uvw=None,
        surface_hkl=[1, 1, 0],
        azimuth_rad=0.45,
        recip_miscut_rad=[0.02, 0.3],
        tilt_deg=base.tilt_deg,
        tilt_azim_deg=base.tilt_azim_deg,
    )
    restored = photon.prepare_photon_case(replace(base, photon_transport=record))
    assert restored["feedback_identity"] == feedback
    frame["azimuth_rad"] *= -1
    with pytest.raises(ValueError, match="identity or data pins changed"):
        photon.prepare_photon_case(replace(base, photon_transport=record))

    # Reconstruct a pre-frame capture with its original observation digest.
    context["feedback_identity"].pop("target_crystal_frame")
    legacy = photon.photon_case_record(base, "0" * 64, context)
    restored = photon.prepare_photon_case(replace(base, photon_transport=legacy))
    assert restored["feedback_identity"] == legacy["identity"]["charged_feedback"]


@pytest.mark.slow
def test_legacy_stack_aperture_matches_prepared_geometry(selected, tmp_path, monkeypatch):
    """Replay the same emitted photons with a stack and its two sample-frame boxes."""
    import numpy as np

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import (
        Assembly,
        Box,
        Footprint,
        Layer,
        Placement,
        Stack,
        SubstanceRef,
        prepare_photon_geometry,
    )
    from pyrite.materials import CATALOG
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import case_tables, photon_emission
    from pyrite.montecarlo.trajectories import TrajectoryCapture, read_trajectory_artifact
    from tests.montecarlo.cascades.test_coupled_radiative_runner import _coupled_case

    base = _coupled_case(
        Stack((Layer("silicon", 5000.0), Layer("sio2", 20000.0)), footprint=Footprint(5, 5)),
        inelastic_model="continuous",
        straggling=False,
        atomic_electron_deflection="none",
    )
    monkeypatch.setattr(case_tables, "case_table_markers", photon.case_table_markers)
    aperture = selected.context["aperture"]
    ctx = photon.prepare_source(
        base, replace(selected.config, n_samples=256), aperture, (), 5e7, 5e7, "lockstep"
    )
    case = replace(base, photon_transport=photon.photon_case_record(base, "0" * 64, ctx))
    prepared = prepare_photon_geometry(
        Assembly(
            (
                Placement(
                    "film",
                    Box((5, 5, 0.0005)),
                    PlanarPose((0, 0, 0.00025)),
                    SubstanceRef("crystal", "silicon"),
                    "transport",
                ),
                Placement(
                    "substrate",
                    Box((5, 5, 0.002)),
                    PlanarPose((0, 0, 0.0015)),
                    SubstanceRef("medium", "sio2"),
                    "transport",
                ),
            )
        ),
        catalog=CATALOG,
    )
    captures = []
    original = photon_emission.score_photon_sources

    def compare(sources, layers, aperture, edges, **options):
        legacy = original(sources, layers, aperture, edges, **options)
        assert legacy.histories.interactions["layer"].size and legacy.detected_per_primary > 0
        options.pop("width_ang")
        options.pop("height_ang")
        actual = original(sources, prepared, aperture, edges, **options)
        np.testing.assert_array_equal(actual.total_per_primary_eV, legacy.total_per_primary_eV)
        for key in ("layer", "key", "channel"):
            np.testing.assert_array_equal(
                actual.histories.interactions[key], legacy.histories.interactions[key]
            )
        captures.append(sources.history_id.copy())
        return legacy

    monkeypatch.setattr(photon_emission, "score_photon_sources", compare)
    capture = TrajectoryCapture(str(tmp_path))
    result = runner.run_case(case, transport_core="lockstep", trajectory_capture=capture)
    artifact = read_trajectory_artifact(capture.path_for(case))
    assert set(artifact.transport["layer"]) == {0, 1}
    replay = runner.spectrum_from_artifact(artifact)
    assert len(captures) == 2 and captures[0].size
    np.testing.assert_array_equal(*captures)
    for name in ("spec", "brem", "brem_wide"):
        np.testing.assert_array_equal(result[name], replay[name])
    for key, array in result["photon_aperture"]["arrays"].items():
        np.testing.assert_array_equal(array, replay["photon_aperture"]["arrays"][key])
