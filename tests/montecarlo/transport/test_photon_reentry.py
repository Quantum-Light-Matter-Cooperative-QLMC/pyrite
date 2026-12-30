"""Analytic interface continuation and charged escape ownership (#341)."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.montecarlo.transport.photon_charged_escape import escaped_charged_rows
from pyrite.montecarlo.transport.photon_coupling import ChargedStageResult
from pyrite.montecarlo.transport.photon_feedback import FeedbackChargedStage
from pyrite.montecarlo.transport.photon_histories import ELECTRON, POSITRON
from pyrite.montecarlo.transport.photon_navigation import PhotonBox
from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage
from tests.helpers.runner import interpreted_cpu
from tests.montecarlo.transport.test_photon_coupling import silicon_stage as silicon_stage
from tests.montecarlo.transport.test_photon_feedback import REST, _closed, _rows

SI = (("Si", 0.05),)
EYE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _reference(layers, boxes=(), **kw):
    return scene_feedback_stage(
        layers,
        boxes=boxes,
        photon_cutoff_eV=1e3,
        secondary_threshold_eV=5e3,
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        radiative_model="bremslib-soft-hard",
        **kw,
    )


def test_charged_vacuum_gap_advances_clock_at_relativistic_speed():
    from pyrite.montecarlo.transport.photon_reentry import _cross_gap

    rows = _rows([510998.95, 0.0], z=1.0)
    rows["time_ang"] = np.array([7.0, 3.0])
    _cross_gap(rows, np.array([30.0, 0.0]))
    # T = mc² gives gamma = 2 and v/c = sqrt(3)/2.
    np.testing.assert_allclose(rows["time_ang"], [7 + 60 / np.sqrt(3), 3], rtol=1e-14)
    np.testing.assert_allclose(rows["position_ang"][:, 2], [31.0, 1.0], rtol=1e-14)


def test_escape_phase_space_keeps_last_track_row_owner_and_species():
    from pyrite.montecarlo.transport.events import EVENT_CUTOFF, EVENT_EXIT_BOTTOM, EVENT_EXIT_TOP

    # Stored out of order; primary positron exits down, its electron daughter up.
    result = dict(
        track_id=np.array([1, 0, 0, 2]),
        flight_id=np.array([0, 1, 0, 0]),
        substep_id=np.zeros(4, int),
        electron_id=np.array([0, 0, 0, 1]),
        event_kind=np.array([EVENT_EXIT_TOP, EVENT_EXIT_BOTTOM, 0, EVENT_CUTOFF]),
        r_mid=np.array([[0, 0, 1], [0, 0, 9], [0, 0, 5], [0, 0, 3]]),
        v_hat=np.array([[0, 0, -1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]),
        L_ang=np.full(4, 2.0),
        E_end_keV=np.array([3.0, 7.0, 8.0, 1.0]),
        secondary_tracks={"generation": np.array([0, 1, 0])},
    )
    rows = _rows([1e4, 1e4], POSITRON)
    out = escaped_charged_rows(result, rows)
    np.testing.assert_array_equal(out["kinetic_eV"], [7000.0, 3000.0])
    np.testing.assert_array_equal(out["species"], [POSITRON, ELECTRON])
    np.testing.assert_array_equal(out["position_ang"][:, 2], [10.0, 0.0])
    np.testing.assert_array_equal(out["parent"], [0, 0])
    assert len(np.unique(out["key"])) == 2
    result["event_kind"][:] = EVENT_CUTOFF
    assert escaped_charged_rows(result, rows)["position_ang"].shape == (0, 3)


@pytest.mark.parametrize("species", [ELECTRON, POSITRON])
def test_real_feedback_retains_all_escaped_kinetic_energy(silicon_stage, species):
    layers, base = silicon_stage
    stage = FeedbackChargedStage(base, 1e3, retain_exits=True)
    result = _closed(stage, _rows([3e5], species, layers[-1][1] - 1.0))
    exits = result.escaped_particles
    budget = exits["kinetic_eV"] + np.where(exits["species"] == POSITRON, REST, 0.0)
    actual = np.bincount(exits["parent"], weights=budget, minlength=1)
    np.testing.assert_allclose(actual, result.escaped_eV, rtol=2e-12, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(exits["direction"], axis=1), 1.0, atol=1e-12)
    assert exits["kinetic_eV"].size


class _Material:
    """Analytic interface oracle: deposit 10%, optionally reflect at the entry."""

    threshold_eV = 5e3

    def __init__(self, mirror=False):
        self.mirror, self.calls = mirror, []

    def __call__(self, rows, seed):
        self.calls.append((rows, seed))
        n = len(rows["kinetic_eV"])
        zero = np.zeros(n)
        photons = dict(
            position_ang=np.empty((0, 3)),
            direction=np.empty((0, 3)),
            energy_eV=np.empty(0),
            parent=np.empty(0, int),
            ordinal=np.empty(0, int),
        )
        position = rows["position_ang"].copy()
        direction = rows["direction"].copy()
        if self.mirror:
            direction = -direction
        else:
            position[:, 2] = np.where(direction[:, 2] > 0, 10.0, 0.0)
        exits = {
            **rows,
            "position_ang": position,
            "direction": direction,
            "kinetic_eV": rows["kinetic_eV"] * 0.9,
            "key": rows["key"] + np.uint64(100),
            "parent": np.arange(n),
        }
        rest = np.where(rows["species"] == POSITRON, REST, 0.0)
        return ChargedStageResult(
            rows["kinetic_eV"] * 0.9 + rest,
            rows["kinetic_eV"] * 0.1,
            zero,
            zero,
            photons,
            rest,
            exits,
        )


@pytest.mark.parametrize("species", [ELECTRON, POSITRON])
@pytest.mark.parametrize("gap", [0.0, 5.0, 1e6])
def test_target_filter_backscatter_reenters_target_once(gap, species):
    # A proper 180-degree filter rotation exercises both phase-space transforms.
    box = PhotonBox(
        (0.0, 0.0, 15.0 + gap),
        ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        (100.0, 100.0, 5.0),
        SI,
    )
    stage = _reference([(0.0, 10.0, SI)], [box], width_ang=200.0, height_ang=200.0)
    target, mirror = _Material(), _Material(mirror=True)
    stage = replace(
        stage,
        regions=(replace(stage.regions[0], stage=target), replace(stage.regions[1], stage=mirror)),
    )
    result = _closed(stage, _rows([1e4], species, z=1.0))
    assert len(target.calls) == 2 and len(mirror.calls) == 1
    np.testing.assert_array_equal(target.calls[1][0]["direction"], [[0.0, 0.0, -1.0]])
    assert target.calls[0][0]["key"][0] != target.calls[1][0]["key"][0]
    np.testing.assert_allclose(result.deposited_eV, [2710.0], atol=1e-10)
    np.testing.assert_allclose(result.escaped_eV, [7290.0 + (REST if species == POSITRON else 0.0)])
    np.testing.assert_array_equal(result.escaped_particles["position_ang"], [[0.0, 0.0, 0.0]])


def test_vacuum_miss_does_not_annihilate_a_low_energy_positron():
    stage = _reference([(0.0, 10.0, SI)], width_ang=10.0, height_ang=10.0)
    result = _closed(stage, _rows([1.0], POSITRON, z=20.0))
    np.testing.assert_allclose(result.escaped_eV, [REST + 1.0], rtol=2e-16)
    assert result.photons["energy_eV"].size == 0


def test_geometry_ownership_gaps_empty_regions_and_crossing_cap():
    layers = [(0.0, 10.0, SI), (10.0, 20.0, ()), (30.0, 40.0, SI)]
    stage = _reference(layers)
    rows = _rows([1e4, 1e4, 1e4], z=0.0)
    rows["position_ang"][:, 2] = [0.0, 10.0, 30.0]
    np.testing.assert_array_equal(stage.contains(rows), [True, False, True])
    stage.validate_geometry(layers, (), None, None)
    with pytest.raises(ValueError, match="same scene"):
        stage.validate_geometry(layers[:1], (), None, None)
    target = _Material()
    stage = replace(
        stage, regions=tuple(replace(r, stage=target) for r in stage.regions), max_crossings=1
    )
    with pytest.raises(RuntimeError, match="max_crossings"):
        stage(_rows([1e4], z=1.0), 5)


def test_timed_scene_positron_at_rest_retains_prompt_clock_without_charged_exits():
    stage = _reference([(0.0, 10.0, SI)])
    rows = _rows([1.0], POSITRON, z=5.0)
    rows["time_ang"] = np.array([42.0])
    result = _closed(stage, rows)
    np.testing.assert_array_equal(result.photons["time_ang"], [42.0, 42.0])
    assert result.escaped_particles["time_ang"].size == 0


def test_scene_factory_checks_per_region_table_ownership():
    with pytest.raises(ValueError, match="followed by boxes"):
        _reference([(0.0, 10.0, SI), (20.0, 30.0, SI)], inelastic_materials=["silicon"])
    with pytest.raises(ValueError, match="material body"):
        _reference([(0.0, 10.0, ())])
    with pytest.raises(ValueError, match="max_crossings"):
        _reference([(0.0, 10.0, SI)], max_crossings=0)


@pytest.mark.parametrize("species", [ELECTRON, POSITRON])
@pytest.mark.parametrize("top", [1.0, 2e7])
def test_real_scene_feedback_crosses_target_gap_and_filter(silicon_stage, species, top):
    _, base = silicon_stage
    transport = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    for name in ("stopping_tables", "inelastic_materials"):
        transport[name] = transport[name] * 2
    box = PhotonBox((0.0, 0.0, top + 1e7), EYE, (1e8, 1e8, 1e7), base.transport["layers"][0][2])
    stage = scene_feedback_stage(
        [(0.0, 1.0, box.composition)],
        boxes=[box],
        width_ang=2e8,
        height_ang=2e8,
        photon_cutoff_eV=1e3,
        **transport,
    )
    rows = _rows([3e5], species, z=0.5)
    result = _closed(stage, rows)
    # The one-angstrom target cannot cause this much loss: the filter is visited.
    assert result.deposited_eV[0] > 100.0
    rows["time_ang"] = np.array([20.0])
    repeated = stage(rows, 5)
    stack = scene_feedback_stage(
        [(0.0, 1.0, box.composition), (top, top + 2e7, box.composition)],
        width_ang=2e8,
        height_ang=2e8,
        photon_cutoff_eV=1e3,
        **transport,
    )
    reference = _closed(stack, rows)
    for field in ("escaped_eV", "deposited_eV", "binding_eV", "radiated_eV", "rest_energy_eV"):
        np.testing.assert_array_equal(getattr(reference, field), getattr(repeated, field))
    for field in ("photons", "escaped_particles"):
        expected = getattr(reference, field)
        actual = getattr(repeated, field)
        assert expected.keys() == actual.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert np.all(repeated.photons["time_ang"] >= 20.0)
    assert np.all(repeated.escaped_particles["time_ang"] >= 20.0)
    for name in result.photons:
        np.testing.assert_array_equal(result.photons[name], repeated.photons[name])
    for name in result.escaped_particles:
        np.testing.assert_array_equal(
            result.escaped_particles[name], repeated.escaped_particles[name]
        )


def test_real_photon_queue_launches_filter_born_electrons(silicon_stage):
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from tests.montecarlo.transport.test_photon_coupling import _beam

    _, base = silicon_stage
    transport = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    for name in ("stopping_tables", "inelastic_materials"):
        transport[name] = transport[name] * 2
    composition = base.transport["layers"][0][2]
    layers = [(0.0, 1.0, composition)]
    box = PhotonBox((0.0, 0.0, 1e9 + 1e4), EYE, (1e10, 1e10, 1e9), composition)
    stage = scene_feedback_stage(layers, boxes=[box], photon_cutoff_eV=1e3, **transport)
    out = track_coupled_histories(
        *_beam(8, 3e5), layers, boxes=[box], seed=341, photon_cutoff_eV=1e3, charged_stage=stage
    )
    filter_rows = out.charged["position_ang"][:, 2] > 1.0
    assert filter_rows.any()
    assert np.all(out.charged["fate"][filter_rows] == "launched")
    assert out.ledger["complete"].all()
    np.testing.assert_allclose(coupled_ledger_residual_eV(out.ledger), 0.0, atol=1e-7)


def test_scene_stage_refuses_conflicting_material_geometry():
    for name, value in (
        ("groove", object()),
        ("thickness_ang", 1.0),
        ("crystal_width_mm", 1.0),
    ):
        with pytest.raises(ValueError, match="owned by the charged scene geometry"):
            _reference([(0.0, 10.0, SI)], **{name: value})
    stage = _reference([(0.0, 10.0, SI)], inelastic_materials="silicon")
    assert stage.regions[0].stage.base.transport["inelastic_materials"] == ["silicon"]


def test_rotated_side_entry_preserves_launch_energy(silicon_stage):
    # Independent verifier's witness: world/local roundoff put x below -10 Å,
    # causing the charged kernel's exact footprint guard to drop the launch.
    _, base = silicon_stage
    transport = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    theta = 0.056733668341708544
    c, s = np.cos(theta), np.sin(theta)
    axes = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    center = np.array([0.0, 0.0, 30.0])
    box = PhotonBox(
        tuple(center), tuple(map(tuple, axes)), (10.0, 10.0, 5.0), base.transport["layers"][0][2]
    )
    stage = scene_feedback_stage([], boxes=[box], photon_cutoff_eV=1e3, **transport)
    rows = _rows([3e5])
    rows["position_ang"][:] = center - 30.0 * axes[0]
    rows["direction"][:] = axes[0]
    rows["key"][:] = 1
    result = _closed(stage, rows)
    assert result.deposited_eV[0] > 0.0
    np.testing.assert_allclose(
        result.escaped_particles["position_ang"], [center + 10.0 * axes[0]], atol=1e-12, rtol=0.0
    )


def test_material_stage_cannot_silently_drop_a_launch_or_escaped_state():
    stage = _reference([(0.0, 10.0, SI)])
    for fault, match in (
        ("energy", "visit failed"),
        ("missing", "did not retain"),
        ("escape", "escape phase space failed"),
    ):

        def broken(rows, seed, fault=fault):
            result = _Material()(rows, seed)
            if fault == "energy":
                return replace(result, deposited_eV=np.zeros(1))
            if fault == "missing":
                return replace(result, escaped_particles=None)
            return replace(
                result, escaped_particles={**result.escaped_particles, "kinetic_eV": np.zeros(1)}
            )

        bad = replace(stage, regions=(replace(stage.regions[0], stage=broken),))
        with pytest.raises(RuntimeError, match=match):
            bad(_rows([1e4], z=1.0), 5)


@pytest.mark.slow
@pytest.mark.parametrize("species", [ELECTRON, POSITRON], ids=["electron", "positron"])
def test_faddegon_stack_couples_charged_and_photon_histories(species):
    from pyrite.materials import CATALOG
    from pyrite.materials._composition import resolve_composition
    from pyrite.montecarlo import shell_configuration
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
    from pyrite.xsgen.sbethe.catalog import resolve_composition_table

    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")
    # Faddegon et al. (2008), Fig. 2 and Table I. Use catalog compositions
    # and a square footprint for a material-handoff check.
    stack_cm = (
        ("alpha_ti", -3.313, -3.300),
        ("air", -3.300, -2.910),
        ("silicon", -2.910, -2.900),
        ("air", -2.900, -1.6051),
        ("ss304", -1.6051, -1.600),
        ("lead", 0.0, 9.13 / 11.34),
    )
    ang_per_cm = 1e8
    keys = [key for key, _, _ in stack_cm]
    compositions = [tuple(resolve_composition(key, catalog=CATALOG)) for key in keys]
    layers = [
        (lo * ang_per_cm, hi * ang_per_cm, composition)
        for (_, lo, hi), composition in zip(stack_cm, compositions, strict=True)
    ]
    elements = sorted({element for composition in compositions for element, _ in composition})
    try:
        stopping = [
            resolve_composition_table(key, composition).arrays()
            for key, composition in zip(keys, compositions, strict=True)
        ]
        elastic = [
            [dict(element.arrays) for element in resolve_layer_tables(composition)]
            for composition in compositions
        ]
        brems = load_bremsstrahlung_tables(elements)
    except TableNotFoundError as exc:
        pytest.skip(str(exc))

    photon_cutoff_eV = 145_000.0
    width_ang = 2 * 1.583 * ang_per_cm
    stage = scene_feedback_stage(
        layers,
        width_ang=width_ang,
        height_ang=width_ang,
        elastic_tables=elastic,
        stopping_tables=stopping,
        bremslib_tables=brems,
        transport_core="per-electron",
        energy_model="midpoint",
        atomic_electron_deflection="kawrakow",
        inelastic_model="shell-soft-hard",
        inelastic_materials=keys,
        inelastic_cutoff_eV=30_000.0,
        E_cut_keV=100.0,
        secondary_threshold_eV=100_000.0,
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=100_000.0,
        photon_cutoff_eV=photon_cutoff_eV,
    )
    # Two primaries per sign exercise distinct parents in the per-history ledger.
    count = 2 if interpreted_cpu() else 4
    primary = _rows(np.full(count, 15.18e6), species, -3.314 * ang_per_cm)
    primary["key"] = np.arange(10, 10 + count, dtype=np.uint64)
    result = _closed(stage, primary, seed=1042)
    photons = result.photons
    keep = photons["energy_eV"] > photon_cutoff_eV
    assert np.unique(photons["parent"][keep]).size >= 2
    coupled = track_coupled_histories(
        photons["position_ang"][keep],
        photons["direction"][keep],
        photons["energy_eV"][keep],
        np.ones(np.count_nonzero(keep)),
        photons["parent"][keep],
        photons["ordinal"][keep],
        layers,
        seed=1043,
        photon_cutoff_eV=photon_cutoff_eV,
        charged_stage=stage,
        width_ang=width_ang,
        height_ang=width_ang,
    )
    np.testing.assert_allclose(coupled_ledger_residual_eV(coupled.ledger), 0.0, atol=1e-6)
    assert np.any(coupled.charged["fate"] == "launched")


@pytest.mark.parametrize(
    "construction", ["plain", "intersection", "union", "difference", "restored", "cylinder", "stl"]
)
def test_prepared_boxes_reproduce_coupled_queue(silicon_stage, construction, tmp_path):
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
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder
    from tests.montecarlo.transport.test_photon_coupling import _beam

    _, base = silicon_stage
    transport = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    for name in ("stopping_tables", "inelastic_materials"):
        transport[name] = transport[name] * 2
    si = SubstanceRef("crystal", "silicon")
    solid = Cylinder(75, 200) if construction == "cylinder" else Box((200, 150, 200))
    rear = Placement("rear", solid, PlanarPose((0, 0, 101)), si, "transport")
    foil = Placement("foil", Box((1, 2, 0.01)), PlanarPose((0, 0, 0)), si, "transport")
    if construction == "union":
        half = Box((0.5, 2, 0.01))
        joined = CSG(
            "union",
            half,
            half,
            left_pose=PlanarPose((-0.25, 0, 0)),
            right_pose=PlanarPose((0.25, 0, 0)),
        )
        foil = replace(foil, item=joined)
    elif construction == "difference":
        trimmed = CSG(
            "difference",
            Box((1.5, 2, 0.01)),
            Box((0.5, 3, 1)),
            left_pose=PlanarPose((0.25, 0, 0)),
            right_pose=PlanarPose((0.75, 0, 0)),
        )
        foil = replace(foil, item=trimmed)
    elif construction == "restored":
        plug = Box((0.5, 1, 0.01))
        pierced = CSG("difference", foil.item, plug)
        foil = replace(foil, item=CSG("union", pierced, plug))
    elif construction == "intersection":
        # Local [-0.25, 0.75] along x, then recenter in the tilted mount.
        blank = Box((1.5, 2, 0.01))
        crop = CSG("intersection", blank, blank, right_pose=PlanarPose((0.5, 0, 0)))
        foil = replace(foil, item=crop, pose=PlanarPose((-0.25, 0, 0)))
    pose = PlanarPose((0, 0, 0.5), (0.6, 0, 0.8), (0.8, 0, -0.6))
    assembly = Assembly((rear, Placement("mount", Assembly((foil,)), pose)))
    geometry = prepare_photon_geometry(assembly, catalog=CATALOG)
    if construction == "stl":
        from pyrite.campaign.cad import binding_template, freeze_inspection, inspect_stl_part
        from tests.campaign.test_mesh_navigation import _cube
        from tests.campaign.test_stl import _binary

        path = tmp_path / "foil.stl"
        path.write_bytes(_binary(_cube() * [100, 200, 1]))
        data = inspect_stl_part(path, mm_per_unit=0.005)
        data["nodes"]["/1"]["lab_mm"] = [[0.8, 0, 0.6, 0], [0, 1, 0, 0], [-0.6, 0, 0.8, 0.5]]
        bindings = binding_template(data)
        bindings["assignments"]["/1"] = dict(
            path="/mount/foil", role="transport", substance=dict(kind="crystal", key="silicon")
        )
        snapshot = freeze_inspection(data, bindings, catalog=CATALOG)
        geometry = prepare_photon_geometry(Assembly((rear,)), stl=snapshot, catalog=CATALOG)
    composition = base.transport["layers"][0][2]
    axes = ((0.8, 0, -0.6), (0, 1, 0), (0.6, 0, 0.8))
    boxes = (
        PhotonCylinder((0, 0, 1.01e9), 7.5e8, 1e9, composition)
        if construction == "cylinder"
        else PhotonBox((0, 0, 1.01e9), EYE, (1e9, 7.5e8, 1e9), composition),
        PhotonBox((0, 0, 5e6), axes, (5e6, 1e7, 5e4), composition),
    )
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **transport)
    assert stage.boxes == boxes
    assert geometry.paths == ("/rear", "/mount/foil")
    rays = _beam(8, 3e5)
    options = dict(seed=341, photon_cutoff_eV=1e3, charged_stage=stage)
    actual = track_coupled_histories(*rays, geometry, **options)
    explicit = scene_feedback_stage((), boxes=boxes, photon_cutoff_eV=1e3, **transport)
    ref = track_coupled_histories(*rays, (), boxes=boxes, **{**options, "charged_stage": explicit})
    with pytest.raises(ValueError, match="digest"):
        track_coupled_histories(*rays, geometry, **{**options, "charged_stage": explicit})
    assert (actual.charged["fate"] == "launched").any()
    assert actual.ledger["complete"].all()
    np.testing.assert_allclose(coupled_ledger_residual_eV(actual.ledger), 0, atol=1e-7)
    for name in ("ledger", "interactions", "charged", "exits"):
        for key, expected in getattr(ref, name).items():
            np.testing.assert_array_equal(getattr(actual, name)[key], expected)
    with pytest.raises(ValueError, match="material"):
        scene_feedback_stage(
            geometry,
            photon_cutoff_eV=1e3,
            **{**transport, "inelastic_materials": ["silicon", "sio2"]},
        )
    with pytest.raises(ValueError, match="boxes"):
        track_coupled_histories(*rays, geometry, boxes=boxes, **options)


@pytest.mark.slow
@pytest.mark.parametrize(
    "construction", ["rod", "slot", "joined", "overlap", "rotated", "connected"]
)
def test_disjoint_union_feedback_keeps_one_occurrence(silicon_stage, construction):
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
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from tests.montecarlo.transport.test_photon_coupling import _beam

    _, base = silicon_stage
    options = {
        key: value
        for key, value in base.transport.items()
        if key not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    si = SubstanceRef("crystal", "silicon")
    foil = Placement("foil", Box((20, 20, 1e-7)), PlanarPose((0, 0, 5e-8)), si, "transport")
    rod = Placement("rod", Cylinder(75, 200), PlanarPose((0, 0, 102)), si, "transport")
    solid = CSG("union", foil.item, rod.item, left_pose=foil.pose, right_pose=rod.pose)
    if construction != "rod":
        thin = 2**-23
        foil = Placement("foil", Box((20, 20, thin)), PlanarPose((0, 0, thin / 2)), si, "transport")
        rod = Placement("rod", Box((20, 20, 200)), PlanarPose((0, 0, 102)), si, "transport")
        solid = CSG(
            "difference",
            Box((20, 20, 202)),
            Box((24, 24, 2 - thin)),
            left_pose=PlanarPose((0, 0, 101)),
            right_pose=PlanarPose((0, 0, 1 + thin / 2)),
        )
        if construction == "connected":
            # Leave a bridge at x >= 9 mm around the two-mm vacuum slot.
            solid = replace(solid, right_pose=PlanarPose((-3, 0, 1 + thin / 2)))
        if construction in ("joined", "overlap"):
            # A 200 mm body with a flush join or 20 mm overlap. The
            # internal construction faces must not split a charged flight.
            depth = 100 if construction == "joined" else 110
            body = CSG(
                "union",
                Box((20, 20, depth)),
                Box((20, 20, depth)),
                left_pose=PlanarPose((0, 0, 2 + depth / 2)),
                right_pose=PlanarPose((0, 0, 202 - depth / 2)),
            )
            solid = CSG("union", foil.item, body, left_pose=foil.pose)
    mount = PlanarPose((0, 0, 0))
    if construction == "rotated":
        mount = PlanarPose((0, 0, 0), x_axis=(0.8, 0.6, 0))
        foil = replace(foil, pose=replace(foil.pose, x_axis=mount.x_axis))
        rod = replace(rod, pose=replace(rod.pose, x_axis=mount.x_axis))
    split = prepare_photon_geometry(Assembly((foil, rod)), catalog=CATALOG)
    joined = prepare_photon_geometry(
        Assembly((Placement("pair", solid, mount, si, "transport"),)),
        catalog=CATALOG,
    )
    assert joined.paths == ("/pair",)
    with pytest.raises(ValueError, match="stopping_tables"):
        scene_feedback_stage(joined, photon_cutoff_eV=1e3, **dict(options, stopping_tables=[]))
    first = scene_feedback_stage(joined, photon_cutoff_eV=1e3, **options)
    for name in ("stopping_tables", "inelastic_materials"):
        options[name] = options[name] * 2
    second = scene_feedback_stage(split, photon_cutoff_eV=1e3, **options)
    if construction == "connected":
        assert len(first.boxes) == 1
    else:
        assert first.boxes == second.boxes
    rows = _rows([3e5], ELECTRON, z=0.5)
    rows["time_ang"] = np.array([20.0])
    actual = _closed(first, rows)
    reference = _closed(second, rows)
    assert actual.deposited_eV[0] > 100.0
    for field in ("photons", "escaped_particles"):
        for key, values in getattr(reference, field).items():
            np.testing.assert_array_equal(getattr(actual, field)[key], values)
    rays = _beam(8, 1.5e6)

    def track(geometry, stage):
        return track_coupled_histories(
            *rays,
            geometry,
            seed=341,
            photon_cutoff_eV=1e3,
            charged_stage=stage,
            source_time_ang=np.arange(8, dtype=float),
        )

    pair = track(joined, first)
    separate = track(split, second)
    assert (pair.interactions["round"] > 0).any()
    assert (separate.interactions["layer"] == 1).any()
    assert (pair.charged["fate"] == "launched").any()
    assert pair.ledger["complete"].all()
    np.testing.assert_allclose(coupled_ledger_residual_eV(pair.ledger), 0, atol=1e-7)
    for table in ("ledger", "interactions", "exits", "charged"):
        for key, values in getattr(separate, table).items():
            expected = np.zeros_like(values) if key == "layer" else values
            if construction == "connected" and key in ("position_ang", "time_ang"):
                # World vs local summation through up to 500k charged steps.
                np.testing.assert_allclose(
                    getattr(pair, table)[key], expected, rtol=1e-11, atol=1e-5
                )
            else:
                np.testing.assert_array_equal(getattr(pair, table)[key], expected)
    with pytest.raises(ValueError, match="digest"):
        track(joined, second)


@pytest.mark.parametrize("gap", [0, 1e-14, 2])
@pytest.mark.parametrize("circular", [False, True])
def test_tilted_union_feedback_gap(silicon_stage, gap, circular):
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
    from pyrite.montecarlo.transport.photon_navigation import _OrientedCylinder

    # The world envelopes overlap. Along (3, 0, 4)/5 the two 20 mm
    # plates have a gap of exactly gap mm before rounding.
    axes = ((0.8, 0, -0.6), (0, 1, 0), (0.6, 0, 0.8))
    z = (20 + gap) / 0.8
    slab = Cylinder(50, 20) if circular else Box((100, 100, 20))
    pair = CSG(
        "union",
        slab,
        slab,
        left_pose=PlanarPose((0, 0, 0), axes[2], axes[0]),
        right_pose=PlanarPose((0, 0, z), axes[2], axes[0]),
    )
    si = SubstanceRef("crystal", "silicon")
    geometry = prepare_photon_geometry(
        Assembly((Placement("pair", pair, PlanarPose((0, 0, 0)), si, "transport"),)),
        catalog=CATALOG,
    )
    _, base = silicon_stage
    options = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    if gap < 1:
        with pytest.raises(ValueError, match="charged feedback"):
            scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
        return
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
    composition = base.transport["layers"][0][2]
    boxes = tuple(
        _OrientedCylinder((0, 0, height), 5e8, 1e8, composition, axes)
        if circular
        else PhotonBox((0, 0, height), axes, (5e8, 5e8, 1e8), composition)
        for height in (0, z * 1e7)
    )
    assert stage.boxes == boxes
    for key in ("stopping_tables", "inelastic_materials"):
        options[key] = options[key] * 2
    reference = scene_feedback_stage((), boxes=boxes, photon_cutoff_eV=1e3, **options)
    # Launch just inside the first exit, travelling along lab z.
    rows = _rows([3e5], ELECTRON, z=1.25e8 - 1)
    rows["time_ang"] = np.array([20.0])
    actual = _closed(stage, rows)
    expected = _closed(reference, rows)
    assert actual.deposited_eV[0] > 100
    for field in ("deposited_eV", "escaped_eV"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    for field in ("photons", "escaped_particles"):
        for key, values in getattr(expected, field).items():
            np.testing.assert_array_equal(getattr(actual, field)[key], values)


@pytest.mark.parametrize("gap", [0.0, 1e-14, 0.02])
def test_skew_union_feedback_gap(silicon_stage, gap):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    # Long edges along x and (1,1,1) have common normal (0,-1,1).
    # Both transverse half sizes are 0.1 mm. All face projections overlap.
    radius = 0.1 * np.sqrt(2) + 0.05 * (1 + np.sqrt(3))
    offset = (radius + gap) / np.sqrt(2)
    bar = Box((4, 0.2, 0.2))
    pose = PlanarPose(
        (0.7, -offset, offset),
        tuple(np.array([1, 1, -2]) / np.sqrt(6)),
        tuple(np.ones(3) / np.sqrt(3)),
    )
    pair = CSG("union", bar, bar, right_pose=pose)
    si = SubstanceRef("crystal", "silicon")
    geometry = prepare_photon_geometry(
        Assembly((Placement("pair", pair, PlanarPose((0, 0, 0)), si, "transport"),)),
        catalog=CATALOG,
    )
    _, base = silicon_stage
    options = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    if gap < 1e-10:
        with pytest.raises(ValueError, match="charged feedback"):
            scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
        return
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
    assert geometry.paths == ("/pair",)
    assert len(stage.boxes) == 2
    np.testing.assert_allclose(stage.boxes[1].center_ang, np.array(pose.center_mm) * 1e7)
    for key in ("stopping_tables", "inelastic_materials"):
        options[key] = options[key] * 2
    composition = base.transport["layers"][0][2]
    half = (2e7, 1e6, 1e6)
    boxes = (
        PhotonBox((0, 0, 0), EYE, half, composition),
        PhotonBox(
            tuple(np.array(pose.center_mm) * 1e7),
            (pose.x_axis, pose.y_axis, pose.normal),
            half,
            composition,
        ),
    )
    reference = scene_feedback_stage((), boxes=boxes, photon_cutoff_eV=1e3, **options)
    rows = _rows([3e5], ELECTRON, z=1e6 - 1)
    rows["position_ang"][0, :2] = [7e6, -9e5]
    rows["time_ang"] = np.array([20.0])
    actual = _closed(stage, rows)
    assert actual.deposited_eV[0] > 100
    expected = _closed(reference, rows)
    for field in ("deposited_eV", "escaped_eV"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    for field in ("photons", "escaped_particles"):
        for key, values in getattr(expected, field).items():
            np.testing.assert_array_equal(getattr(actual, field)[key], values)


@pytest.mark.parametrize("gap", [-0.01, 0.0, 1e-14, 0.02])
@pytest.mark.parametrize("mixed", [False, True])
def test_diagonal_rod_feedback(silicon_stage, gap, mixed):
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
    from pyrite.montecarlo.transport.photon_navigation import (
        PhotonBox,
        PhotonCylinder,
        validate_photon_regions,
    )

    # The box corner lies on the same 3:4 diagonal at a distance
    # 0.5 mm from its centre. Both square envelopes overlap.
    direction = np.array([0.6, 0.8, 0.0])
    offset = direction * ((1.5 if mixed else 2) + gap)
    rod = Cylinder(1, 4)
    partner = Box((0.6, 0.8, 4)) if mixed else rod
    pair = CSG("union", rod, partner, right_pose=PlanarPose(tuple(offset)))
    si = SubstanceRef("crystal", "silicon")
    geometry = prepare_photon_geometry(
        Assembly((Placement("pair", pair, PlanarPose((0, 0, 0)), si, "transport"),)),
        catalog=CATALOG,
    )
    _, base = silicon_stage
    options = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    composition = base.transport["layers"][0][2]
    center = tuple(offset * 1e7)
    bodies = (
        PhotonCylinder((0, 0, 0), 1e7, 2e7, composition),
        PhotonBox(center, tuple(map(tuple, np.eye(3))), (3e6, 4e6, 2e7), composition)
        if mixed
        else PhotonCylinder(center, 1e7, 2e7, composition),
    )
    if gap < 1e-10:
        with pytest.raises(ValueError, match="charged feedback"):
            scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
        for order in (bodies, bodies[::-1]):
            with pytest.raises(ValueError, match="overlap"):
                validate_photon_regions((), order)
        return
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **options)
    assert stage.boxes == bodies
    validate_photon_regions((), bodies[::-1])
    for key in ("stopping_tables", "inelastic_materials"):
        options[key] = options[key] * 2
    reference = scene_feedback_stage((), boxes=bodies, photon_cutoff_eV=1e3, **options)
    rows = _rows([3e5], ELECTRON, z=0.0)
    rows["position_ang"][0] = direction * (1e7 - 1)
    rows["direction"][0] = direction
    rows["time_ang"] = np.array([20.0])
    actual = _closed(stage, rows)
    assert actual.deposited_eV[0] > 100
    expected = _closed(reference, rows)
    for field in ("deposited_eV", "escaped_eV"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    for field in ("photons", "escaped_particles"):
        for key, values in getattr(expected, field).items():
            np.testing.assert_array_equal(getattr(actual, field)[key], values)


def test_staggered_rod_clearance():
    from pyrite.montecarlo.transport.photon_navigation import (
        PhotonCylinder,
        _OrientedCylinder,
        validate_photon_regions,
    )

    origin = PhotonCylinder((0, 0, 0), 1, 2, SI)
    shifted = PhotonCylinder((1.26, 1.68, 1), 1, 2, SI)
    # The centre line misses the 0.1 Å radial clearance because of the
    # axial stagger. The transverse projection alone proves separation.
    for pair in [(origin, shifted), (shifted, origin)]:
        validate_photon_regions((), pair)
    # Pointing the second axis toward the first puts its cap inside.
    frame = ((0, 0, 1), (0.8, -0.6, 0), (0.6, 0.8, 0))
    tilted = _OrientedCylinder(shifted.center_ang, 1, 2, SI, frame)
    with pytest.raises(ValueError, match="overlap"):
        validate_photon_regions((), (origin, tilted))


def test_shallow_cell_entry_keeps_local_face():
    from pyrite.montecarlo.transport._cell_boundary import CellBody, entry_points, first_span

    z = 1e7 * (1 + 3 * 2**-32)
    box = CellBody(
        (0, 0, 1.01e9),
        EYE,
        (1e7, 1e7, 1e7),
        SI,
        (((-1e7, -1e7, 0), (1e7, 1e7, z)), ((0, -1e7, z), (1e7, 1e7, 2e7))),
    )
    p = np.array([-5e6, 0, 1e9 + z + 123.12345]) - [0, 0, 1e9]
    d = np.array([np.sqrt(1 - 0.01**2), 0, -0.01])
    cells = np.asarray(box.cells)
    start = first_span(cells, p, d, False)[0]
    q = entry_points(box, p[None], d[None], np.array([start]), [False])[0]
    assert q[2] == z
    assert first_span(cells, q, d, False)[0] == 0


def test_rotated_sample_filter_slot_visits():
    from pyrite.campaign.assembly_photons import _boolean_filter_recipe
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Box, Placement, SubstanceRef
    from pyrite.montecarlo.transport._boolean import boolean_filter_region

    axes = ((0.8, 0.0, -0.6), (0.0, 1.0, 0.0), (0.6, 0.0, 0.8))
    axis = np.asarray(axes[2])
    box = PhotonBox(tuple(axis * 1e5), axes, (1e7, 1e7, 7e4), SI)
    shape = CSG(
        "difference", Box((2, 2, 0.014)), Box((1.5, 3, 0.002)), right_pose=PlanarPose((-0.5, 0, 0))
    )
    part = Placement(
        "slot", shape, PlanarPose((0, 0, 0.01)), SubstanceRef("crystal", "silicon"), "filter"
    )
    region = boolean_filter_region(box, _boolean_filter_recipe(part))
    stage = _reference((), boxes=(region,))
    for sign in (-1, 1):
        rows = _rows([3e5])
        rows["direction"][0] = sign * axis
        rows["position_ang"][0] = (1 - sign) * 1e5 * axis
        chosen, gap = stage._next(rows)
        assert chosen[0] == 0
        np.testing.assert_allclose(gap, [3e4], rtol=0, atol=128 * np.finfo(float).eps * 2e5)
        rows["position_ang"][0] = (1e5 - sign * 1e4) * axis
        chosen, gap = stage._next(rows, chosen)
        np.testing.assert_allclose(gap, [2e4], rtol=0, atol=128 * np.finfo(float).eps * 2e5)
        local = stage.regions[0].enter(rows, gap, np.array([True]))
        assert local["position_ang"][0, 2] == pytest.approx(7e4 + sign * 1e4, abs=1e-9)
        np.testing.assert_allclose(local["direction"], [[0, 0, sign]], atol=1e-15)


@pytest.mark.slow
@pytest.mark.parametrize("mesh", [False, True])
def test_general_charged_chord(silicon_stage, mesh, tmp_path):
    from pyrite.campaign.cad import freeze_inspection
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Placement, Sphere, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    # A sheared cube and a sphere each have a 20 Å central chord.
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    triangles = _cube().astype(float)
    triangles[:, :, 0] += 0.5 * triangles[:, :, 2]
    solid = Sphere(1e-6)
    part = Placement(
        "foil", solid, PlanarPose((0, 0, 0)), SubstanceRef("crystal", "silicon"), "transport"
    )
    if mesh:
        snapshot = _snapshot(tmp_path, triangles, mm_per_unit=1e-6)
        bindings = snapshot["bindings"]
        bindings["assignments"]["/1"]["substance"] = dict(kind="crystal", key="silicon")
        snapshot = freeze_inspection(snapshot["geometry"], bindings, catalog=CATALOG)
        geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    else:
        geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    _, base = silicon_stage
    opts = {
        k: v
        for k, v in base.transport.items()
        if k not in ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    }
    stage = scene_feedback_stage(geom, photon_cutoff_eV=1e3, **opts)
    if not mesh:
        from pyrite.montecarlo.transport._cell_boundary import entry_points, ray_exit

        body = stage.boxes[0]
        p = np.array([3.0, 0.0, -9999990.0])
        d = np.array([0.0, 0.0, 1.0])
        gap = body.span(p, d)[0]
        (q,) = entry_points(body, p[None, :], d[None, :], np.array([gap]), [False])
        chord = ray_exit(*q, *d, 0, 20, None, body, 0)[0]
        assert chord == pytest.approx(2 * np.sqrt(91), rel=1e-14)
    rows = _rows([1e6, 1e6], z=-30)
    rows["position_ang"][1, :2] = [9, 9]
    rows["time_ang"] = np.zeros(2)
    result = _closed(stage, rows, seed=341)
    exits = result.escaped_particles
    z = exits["position_ang"][np.argsort(exits["parent"]), 2]
    np.testing.assert_allclose(z, [10, 10 if mesh else -30], atol=1e-12, rtol=0)
    assert result.deposited_eV[0] > 0
