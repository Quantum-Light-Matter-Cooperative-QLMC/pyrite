"""Bounded charged flights through ordered visits. Validation: shell-visit-flight"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.montecarlo.transport._shell_flight import FlightState, advance, collide, material_visits
from pyrite.montecarlo.transport.events import SegmentEvent
from pyrite.montecarlo.transport.kinematics import beta_from_keV_scalar, stream_keys
from pyrite.montecarlo.transport.lineage import PROCESS_SHELL, daughter_keys
from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile
from pyrite.montecarlo.transport.shell_transport import HardChannel, ShellInelasticTables


@pytest.fixture
def tables():
    # Two constant stopping powers, unit and double hard rates, 100 eV delta loss.
    grid = np.log([0.01, 32.0])
    rates = np.array([[1.0, 1.0], [2.0, 2.0]])
    channel = HardChannel(0, 0, "test", "transverse", 0.0, 100.0, False)
    return ShellInelasticTables(
        50.0,
        ("a", "b"),
        tuple((grid, np.log([s, s])) for s in (0.125, 0.25)),
        np.array([2, 2]),
        np.stack([grid, grid]),
        rates,
        np.zeros_like(rates),
        np.ones(2, dtype=int),
        rates[:, None, :],
        np.zeros((2, 1)),
        np.full((2, 1), 100.0),
        np.ones((2, 1), dtype=int),
        np.ones((2, 1), dtype=int),
        ((channel,), (channel,)),
    )


def run(tables, visits, distance, state, **kwargs):
    return advance(
        state,
        visits,
        distance,
        tables,
        elastic_rate=lambda region, energy: 0.5,
        cutoff_keV=1.0,
        **kwargs,
    )


def test_periodic_gap_replay_and_energy(tables):
    profile = PeriodicProfile(((0, 0), (1, 1), (2, 0)), 3)
    lo, hi = profile.visits(np.array([[0.0, 0.0, 0.5]]), np.array([[1.0, 0.0, 0.0]]), 4)
    visits = material_visits(lo[0], hi[0], 4, regions=[0] * lo.shape[1])
    initial = FlightState(16.0, 7.0, 2.0, 1.25)
    hit = run(tables, visits, 4, initial)
    assert hit.event == SegmentEvent.HARD_INELASTIC
    assert hit.distance_ang == 2.25
    assert hit.state.energy_keV == 16 - 1.25 * 0.125
    assert hit.state.elastic_depth == 2 - 1.25 * 0.5
    partial = run(tables, [(0, 0.5, 0)], 1, initial)
    assert partial.event == SegmentEvent.SUBSTEP
    assert partial.state.hard_depth == 0.75
    resumed = run(tables, [(0.5, 1.5, 0), (2.5, 3, 0)], 3, partial.state)
    assert resumed.distance_ang + 1 == hit.distance_ang
    assert resumed.state.clock_ang == pytest.approx(hit.state.clock_ang, rel=1e-14)
    assert resumed.state.energy_keV == hit.state.energy_keV
    assert resumed.state.hard_depth == hit.state.hard_depth
    flat = run(tables, [(0, 0.5, 0), (0.5, 2, 0)], 2, initial)
    assert hit.state.clock_ang - flat.state.clock_ang == pytest.approx(
        1 / beta_from_keV_scalar(15.9375)
    )


def test_event_ties_and_region_change(tables):
    visits = [(0.0, 1.0, 0), (1.0, 2.0, 1)]
    state = FlightState(16.0, 0.0, 1.0, 1.0)
    hard = run(tables, visits, 2, state)
    assert (hard.distance_ang, hard.event, hard.region) == (1.0, SegmentEvent.HARD_INELASTIC, 0)
    elastic = run(tables, visits, 2, replace(state, elastic_depth=0.5))
    assert (elastic.distance_ang, elastic.event, elastic.region) == (1.0, SegmentEvent.ELASTIC, 0)
    later = run(tables, visits, 2, replace(state, hard_depth=1.5))
    assert (later.distance_ang, later.region) == (1.25, 1)
    assert later.state.energy_keV == 16.0 - 0.125 - 0.25 * 0.25
    assert later.state.elastic_depth == 0.375
    assert later.state.hard_depth == 0.0


def test_birth_on_exit_and_lineage(tables):
    from pyrite.montecarlo.transport.photon_navigation import _scene_intervals

    hit = run(tables, [(2.0, 3.0, 0)], 4, FlightState(16.0, 7.0, 1.0, 1.0))
    parent = stream_keys(2112, 1)[0]

    def sample(threshold):
        return collide(
            hit,
            tables,
            [0.0, 0.0, -2.0],
            [0.0, 0.0, 1.0],
            parent_key=parent,
            ordinal=3,
            hard_counter=16,
            cutoff_keV=1.0,
            threshold_keV=threshold,
            t0_ang=4.0,
        )

    collision = sample(0.05)
    birth = collision.secondary
    assert birth is not None
    np.testing.assert_array_equal(birth.r_ang, [[0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(birth.t_ang, [hit.state.clock_ang])
    np.testing.assert_array_equal(birth.t0_ang, [4.0])
    np.testing.assert_array_equal(birth.stream_keys, daughter_keys([parent], PROCESS_SHELL, [3]))
    np.testing.assert_array_equal(birth.v_hat, sample(0.05).secondary.v_hat)
    np.testing.assert_allclose(np.linalg.norm(birth.v_hat), 1.0, rtol=1e-14)
    assert birth.v_hat[0, 2] == pytest.approx(0.5)
    assert (
        collision.energy_keV + birth.E_keV[0] + collision.binding_keV + collision.deposit_keV
        == hit.state.energy_keV
    )
    # The upstream region owns the collision. The newborn travels into the downstream region.
    layers = [(0.0, 1.0, ()), (1.0, 2.0, ())]
    rays = _scene_intervals(birth.r_ang, birth.v_hat, layers, [], None, None)
    assert rays.locate()[0] == 1
    assert _scene_intervals(birth.r_ang, -birth.v_hat, layers, [], None, None).locate()[0] == 0
    stopped = sample(0.1)
    assert stopped.secondary is None
    assert stopped.deposit_keV == 0.1


def test_vacuum_and_caps(tables):
    initial = FlightState(16.0, 0.0, 1.0, 1.0)
    assert run(tables, [], 3, initial).state == initial.drift(3.0)
    partial = run(tables, [(0.0, 1.0, 0)], 1.0, initial, max_dE_frac=1 / 256)
    assert partial.event == SegmentEvent.SUBSTEP
    assert partial.distance_ang == pytest.approx(0.5)
    assert partial.state.elastic_depth == pytest.approx(0.75)
    assert partial.state.hard_depth == pytest.approx(0.5)
    cutoff = run(tables, [(0.0, 1.0, 0)], 1.0, replace(initial, energy_keV=1.03125))
    assert cutoff.event == SegmentEvent.CUTOFF
    assert cutoff.distance_ang == pytest.approx(0.25)
    assert cutoff.state.energy_keV == 1.0


@pytest.mark.parametrize(
    "visits", [[(0.0, 1.0, -1)], [(0.0, 1.0, 2)], [(0.0, 2.0, 0), (1.0, 3.0, 1)], [(0.0, 4.0, 0)]]
)
def test_invalid_visits_fail_before_first_event(tables, visits):
    with pytest.raises(ValueError, match=r"region|visits"):
        run(tables, visits, 3.0, FlightState(16.0, 0.0, 1.0, 0.2))


def test_reverse_scene_crosses_tilted_plate_then_gap(tables):
    from pyrite.montecarlo.transport.photon_navigation import PhotonBox, _scene_intervals

    # Unit z chord centered at 3.5. The slab spans z=0..1.
    c = np.sqrt(0.5)
    box = PhotonBox((0, 0, 3.5), ((c, 0, -c), (0, 1, 0), (c, 0, c)), (2, 2, c / 2), ())
    ray = _scene_intervals(
        np.array([[0.0, 0.0, 5.0]]),
        np.array([[0.0, 0.0, -1.0]]),
        [(0.0, 1.0, ())],
        [box],
        None,
        None,
    )
    visits = material_visits(ray.start[0], ray.end[0], 5.0)
    # Rotation and division each round the binary64 chord coordinates.
    np.testing.assert_allclose(visits, [(1.0, 2.0, 1), (4.0, 5.0, 0)], rtol=8 * np.finfo(float).eps)
    hit = run(tables, visits, 5.0, FlightState(16.0, 0.0, 3.0, 2.25))
    assert hit.region == 0 and hit.distance_ang == pytest.approx(4.25, rel=1e-14)
    assert hit.state.energy_keV == 16.0 - 0.25 - 0.125 * 0.25
    assert hit.state.elastic_depth == pytest.approx(3.0 - 1.25 * 0.5, rel=1e-14)


def test_visit_padding_void_and_subdivision():
    assert material_visits(
        [1.0, 0.0, 0.0, 2.0, 3.0], [2.0, 0.0, 1.0, 3.0, np.inf], 4.0, regions=[0, 0, 0, None, 0]
    ) == [(0.0, 2.0, 0), (3.0, 4.0, 0)]


def test_absorbed_parent_still_launches(tables):
    hit = run(tables, [(0.0, 1.0, 0)], 1.0, FlightState(1.1, 0.0, 1.0, 0.25))
    event = collide(
        hit,
        tables,
        [0, 0, 0],
        [1, 0, 0],
        parent_key=123,
        ordinal=0,
        hard_counter=1,
        cutoff_keV=1.0,
        threshold_keV=0.05,
    )
    assert event.energy_keV == 0
    assert event.secondary is not None
    assert event.deposit_keV + event.secondary.E_keV[0] == pytest.approx(hit.state.energy_keV)


def test_cutoff_ties_and_zero_hazards(tables):
    grid = tables.soft_stopping_tables[0][0]
    tables = replace(tables, soft_stopping_tables=((grid, np.zeros_like(grid)),) * 2)
    initial = FlightState(1.03125, 0.0, 1.0, 0.03125)
    # Coincident cutoff beats a proposed shell event.
    hit = run(tables, [(0.0, 0.03125, 0)], 1.0, initial)
    assert hit.event == SegmentEvent.CUTOFF
    # Without a collision proposal the geometric crossing owns an exact tie.
    inert = replace(tables, hard_rate_per_ang=np.zeros_like(tables.hard_rate_per_ang))
    edge = advance(
        initial, [(0.0, 0.03125, 0)], 1.0, inert, cutoff_keV=1.0, elastic_rate=lambda r, e: 0.0
    )
    assert edge.event == SegmentEvent.LAYER_BOUNDARY
    assert edge.distance_ang == 0.03125
    assert edge.state.energy_keV == 1.0
    assert edge.state.hard_depth == initial.hard_depth
    assert edge.state.elastic_depth == initial.elastic_depth


def test_inner_binding_and_launch_in_gap(tables):
    from pyrite.montecarlo.transport.photon_navigation import _scene_intervals

    inner = replace(tables.channels[0][0], inner=True, ionization_eV=60.0)
    tables = replace(
        tables,
        channels=((inner,), tables.channels[1]),
        channel_ionization_eV=np.array([[60.0], [0.0]]),
    )
    hit = run(tables, [(0.0, 1.0, 0)], 1.0, FlightState(16.0, 0.0, 1.0, 1.0))
    event = collide(
        hit,
        tables,
        [0, 0, 0],
        [0, 0, 1],
        parent_key=123,
        ordinal=0,
        hard_counter=1,
        cutoff_keV=1.0,
        threshold_keV=0.001,
    )
    assert event.binding_keV == pytest.approx(0.06)
    child = event.secondary
    assert child is not None
    assert child.E_keV[0] + event.binding_keV == pytest.approx(event.transfer_keV)
    ray = _scene_intervals(
        child.r_ang, child.v_hat, [(0.0, 1.0, ()), (2.0, 3.0, ())], [], None, None
    )
    assert ray.locate()[0] == -1
    # The transverse recoil has cosine 1/2, so two Å of vacuum precede the plate.
    visits = material_visits(ray.start[0], ray.end[0], 3.0)
    assert visits[0][0] == pytest.approx(2.0)
    state = FlightState(child.E_keV[0], child.t_ang[0], 1.0, 0.001)
    result = advance(state, visits, 3.0, tables, elastic_rate=lambda r, e: 0.5, cutoff_keV=0.01)
    assert result.region == 1 and result.event == SegmentEvent.HARD_INELASTIC
    assert result.distance_ang == pytest.approx(2.0005)
    assert result.state.energy_keV == pytest.approx(child.E_keV[0] - 0.25 * 0.0005)


def test_periodic_reference_preserves_production_refusal():
    from pyrite.montecarlo.groove import blazed_groove_spec
    from pyrite.montecarlo.transport.hard_inelastic import validate_inelastic_args

    spec = blazed_groove_spec(20000.0, np.pi / 2, np.pi / 4, np.pi)
    with pytest.raises(NotImplementedError, match="grooved transport"):
        validate_inelastic_args(
            "shell-soft-hard",
            50.0,
            ["silicon"],
            energy_model="midpoint",
            groove=spec,
            stopping_tables=None,
        )


def test_two_material_hazards_and_independent_clock(tables):
    """Two gaps consume time while leaving the residual shell depth unchanged."""
    tables = replace(
        tables,
        hard_rate_per_ang=tables.hard_rate_per_ang / 8,
        channel_rate_per_ang=tables.channel_rate_per_ang / 8,
    )
    hit = advance(
        FlightState(16, 0, 3, 0.75),
        [(1, 3, 0), (6, 10, 1)],
        10,
        tables,
        elastic_rate=lambda region, energy: (0.25, 0.5)[region],
        cutoff_keV=1.0,
    )
    assert (hit.event, hit.distance_ang, hit.region) == (SegmentEvent.HARD_INELASTIC, 8, 1)
    assert hit.state.energy_keV == 15.25
    assert hit.state.elastic_depth == 1.5
    assert hit.state.hard_depth == 0
    # Relativistic inverse beta at each drift or midpoint energy. Allow
    # rounding in the four terms and the equivalent kinetic-energy forms.
    mass = 510.99895
    expected = sum(
        length * (energy + mass) / np.sqrt(energy * (energy + 2 * mass))
        for length, energy in ((1, 16), (2, 15.875), (3, 15.75), (2, 15.5))
    )
    assert hit.state.clock_ang == pytest.approx(expected, rel=1e-14, abs=0)


def test_terminal_cutoff_precedes_shorter_numerical_cap(tables):
    # At 0.125 keV/Å the cutoff is 1 Å away. A nonterminal step
    # would hit the fractional cap at 0.5625 Å.
    hit = run(tables, [(0.0, 2.0, 0)], 2.0, FlightState(1.125, 0.0, 2.0, 2.0), max_dE_frac=1 / 16)
    assert hit.event == SegmentEvent.CUTOFF
    assert hit.distance_ang == pytest.approx(1.0)
    assert hit.state.energy_keV == 1.0


def test_shell_assembly_reentry_and_mesh_collision(tables, tmp_path):
    from pyrite.geometry import Assembly, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._shell_flight import advance_assembly
    from tests.campaign.test_geometry_photons import _plate
    from tests.campaign.test_mesh_navigation import _snapshot
    from tests.campaign.test_stl import _TETRA

    plate = replace(_plate(), substance=SubstanceRef("crystal", "silicon"))
    geometry = prepare_photon_geometry(
        Assembly((plate,)),
        catalog=CATALOG,
        stl=_snapshot(tmp_path, _TETRA + [4, -0.5, -0.75]),
    )
    # Store the prescribed per-mm rates and stopping powers in per-Å units.
    scaled = replace(
        tables,
        materials=("silicon", "aluminum"),
        hard_rate_per_ang=tables.hard_rate_per_ang / 1e7,
        channel_rate_per_ang=tables.channel_rate_per_ang / 1e7,
        soft_stopping_tables=tuple((g, s - np.log(1e7)) for g, s in tables.soft_stopping_tables),
    )
    initial = FlightState(16.0, 7.0, 4.0, 4.5)

    def shoot(state, x, length, model=scaled):
        return advance_assembly(
            state,
            geometry,
            [x * 1e7, 0, 0],
            [1, 0, 0],
            length * 1e7,
            model,
            elastic_rate=lambda region, energy: 0.5e-7,
            cutoff_keV=1.0,
        )

    # 4 mm of Si, then 0.25 mm of Al at twice the hard rate.
    hit = shoot(initial, -4, 9)
    assert hit.event == SegmentEvent.HARD_INELASTIC
    assert geometry.paths[hit.region] == "/part/1"
    assert hit.distance_ang == pytest.approx(8.25e7, rel=1e-14)
    assert hit.state.energy_keV == pytest.approx(15.4375, rel=1e-14)
    assert hit.state.elastic_depth == pytest.approx(1.875, rel=1e-14)
    # Vacuum at entry, in the bore and between bodies. Material legs
    # use midpoint energies. Sum length / beta independently in mm.
    legs = [(1, 16), (2, 15.875), (2, 15.75), (2, 15.625), (1, 15.5), (0.25, 15.46875)]
    mass = 510.99895
    elapsed = sum(d * (e + mass) / np.sqrt(e * (e + 2 * mass)) for d, e in legs)
    assert hit.state.clock_ang == pytest.approx(initial.clock_ang + elapsed * 1e7, rel=1e-14)
    gap = shoot(initial, -4, 4)
    assert gap.event == SegmentEvent.SUBSTEP
    resumed = shoot(gap.state, 0, 5)
    assert resumed.distance_ang + gap.distance_ang == pytest.approx(hit.distance_ang, rel=1e-14)
    assert resumed.state.clock_ang == pytest.approx(hit.state.clock_ang, rel=1e-14)
    with pytest.raises(ValueError, match="material"):
        shoot(initial, -4, 9, replace(scaled, materials=scaled.materials[::-1]))


def test_assembly_cascade_tracks_mesh_daughters_and_escape(tables, tmp_path):
    from pyrite.geometry import Assembly, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._shell_cascade import cascade
    from tests.campaign.test_geometry_photons import _plate
    from tests.campaign.test_mesh_navigation import _snapshot
    from tests.campaign.test_stl import _TETRA

    plate = replace(_plate(), substance=SubstanceRef("crystal", "silicon"))
    geometry = prepare_photon_geometry(
        Assembly((plate,)), catalog=CATALOG, stl=_snapshot(tmp_path, _TETRA + [4, -0.5, -0.75])
    )
    rates = tables.hard_rate_per_ang.copy() / 1e7
    rates[0] = 0
    model = replace(
        tables,
        materials=("silicon", "aluminum"),
        hard_rate_per_ang=rates,
        channel_rate_per_ang=rates[:, None, :],
        soft_stopping_tables=tuple((g, s - np.log(1e7)) for g, s in tables.soft_stopping_tables),
    )
    key = stream_keys(2112, 1)[0]

    def shoot(**kwargs):
        return cascade(
            geometry,
            model,
            [-4e7, 0, 0],
            [1, 0, 0],
            16.0,
            key,
            cutoff_keV=0.09,
            threshold_keV=0.09,
            elastic_rate=lambda r, e: 0.0,
            elastic_angles=None,
            **kwargs,
        )

    rows = shoot()
    first = rows[0]
    assert first.event == SegmentEvent.HARD_INELASTIC and first.region == 1
    assert 4e7 < first.position_ang[0] < 5e7
    assert first.deposit_keV == pytest.approx(0.5 + (first.position_ang[0] - 4e7) * 0.25e-7)
    child = daughter_keys([key], PROCESS_SHELL, [0])[0]
    daughter = next(row for row in rows if row.key == child)
    assert daughter.parent == key and daughter.clock_ang > first.clock_ang
    assert daughter.event == SegmentEvent.CUTOFF
    assert daughter.deposit_keV == pytest.approx(0.1)
    assert sum(row.deposit_keV + row.binding_keV + row.escape_keV for row in rows) == pytest.approx(
        16.0, rel=1e-14
    )
    assert shoot(max_steps=len(rows)) == rows
    with pytest.raises(RuntimeError, match="limit"):
        shoot(max_steps=len(rows) - 1)


@pytest.mark.parametrize("mesh", [False, True])
def test_assembly_cascade_backscatter_across_bore(tables, tmp_path, mesh):
    from pyrite.geometry import Assembly, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._shell_cascade import cascade
    from pyrite.montecarlo.transport.lineage import keyed_uniforms
    from tests.campaign.test_geometry_photons import _plate

    if mesh:
        from tests.campaign.test_mesh_navigation import _sheared_frame, _snapshot

        geometry = prepare_photon_geometry(
            stl=_snapshot(tmp_path, _sheared_frame()), catalog=CATALOG
        )
    else:
        geometry = prepare_photon_geometry(Assembly((_plate(),)), catalog=CATALOG)
    # At the inner wall, the upstream side still owns the event.
    incident = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    points = np.array([[-2e7, 0, 0], [-1e7, 0, 0]])
    paths = geometry._event_paths(points, incident, incident[0])
    np.testing.assert_array_equal(paths[:, 0], [3e7, 2e7])
    grid, stopping = tables.soft_stopping_tables[0]
    inert = replace(
        tables,
        materials=("aluminum",),
        hard_rate_per_ang=tables.hard_rate_per_ang * 0,
        soft_stopping_tables=((grid, stopping - np.log(1e7)),),
    )
    keys = stream_keys(2112, 1)
    depth = -np.log(keyed_uniforms(keys, 1)[0, 0])
    # Force one reversal after 3 mm of material. The return leg sees zero rate.
    hit, exit_row = cascade(
        geometry,
        inert,
        [-4e7, 0, 0],
        [1, 0, 0],
        16.0,
        keys[0],
        cutoff_keV=1.0,
        threshold_keV=1.0,
        elastic_rate=lambda r, e: depth / 3e7 if e > 15.7 else 0.0,
        elastic_angles=lambda r, e, u, v: (-1.0, 2 * np.pi * v),
    )
    assert hit.event == SegmentEvent.ELASTIC and hit.region == 0
    assert hit.position_ang[0] == pytest.approx(2e7, rel=1e-14)
    assert exit_row.event is None
    assert exit_row.position_ang[0] == pytest.approx(-3e7, rel=1e-14)
    assert exit_row.escape_keV == pytest.approx(16 - 6 * 0.125, rel=1e-14)
    # Drift uses the previous energy, material uses the midpoint energy.
    lengths = (1, 2, 2, 1, 1, 2, 2)
    energies = (16, 15.875, 15.75, 15.6875, 15.5625, 15.5, 15.375)
    clock = sum(d * 1e7 / beta_from_keV_scalar(e) for d, e in zip(lengths, energies, strict=True))
    assert exit_row.clock_ang == pytest.approx(clock, rel=1e-14)


@pytest.mark.parametrize("concave", [False, True])
def test_weighted_photon_handoff_in_boolean_and_mesh(tables, tmp_path, concave):
    from pyrite.geometry import Assembly, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._shell_cascade import AssemblyShellStage
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from tests.campaign.test_geometry_photons import _plate
    from tests.campaign.test_mesh_navigation import _sheared_frame, _snapshot
    from tests.campaign.test_stl import _TETRA
    from tests.montecarlo.transport.test_photon_histories import _beam

    triangles = _sheared_frame() - [4, 0, 0] if concave else _TETRA
    geom = prepare_photon_geometry(
        Assembly((_plate(6),)), catalog=CATALOG, stl=_snapshot(tmp_path, triangles)
    )
    model = replace(
        tables,
        materials=("aluminum", "aluminum"),
        hard_rate_per_ang=tables.hard_rate_per_ang / 1e7,
        channel_rate_per_ang=tables.channel_rate_per_ang / 1e7,
        soft_stopping_tables=tuple((g, s - np.log(1e7)) for g, s in tables.soft_stopping_tables),
    )
    stage = AssemblyShellStage(geom, model, 1000.0, lambda r, e: 0.0, None)
    rays = _beam(12, 5000, (0.2e7, 0.2e7, -1e7))
    if concave:
        rays[0][:6] = [-2e7, 0, -2e7]
    rays[0][6:, 0] = 2e7
    rays[3][:6] = 0.5
    rays[4][:] %= 6
    rays[5][6:] = 1

    def run(order, **kw):
        return track_coupled_histories(
            *(a[order] for a in rays),
            geom,
            seed=341,
            photon_cutoff_eV=1000.0,
            charged_stage=stage,
            source_time_ang=np.arange(12.0)[order],
            **kw,
        )

    result = run(slice(None))
    assert result.rounds == 1
    assert set(result.interactions["layer"]) == {0, 1}
    assert set(result.charged["fate"]) == {"launched"}
    assert result.ledger["charged_escaped_eV"].sum() > 0
    assert result.ledger["charged_deposited_eV"].sum() > 0
    np.testing.assert_array_equal(result.ledger["incident_eV"], np.full(6, 7500.0))
    np.testing.assert_allclose(coupled_ledger_residual_eV(result.ledger), 0.0, atol=7500e-12)
    replay = run(slice(None, None, -1))
    for name in ("key", "history_id", "time_ang", "kinetic_eV", "weight"):
        ordered = [
            batch.charged[name][np.argsort(batch.charged["key"])] for batch in (result, replay)
        ]
        np.testing.assert_array_equal(*ordered)
    for name, values in result.ledger.items():
        np.testing.assert_array_equal(values, replay.ledger[name])
    pending = run(slice(None), max_rounds=0)
    assert pending.ledger["charged_unresolved_eV"].sum() > 0
    with pytest.raises(ValueError, match="CPU"):
        run(slice(None), backend="cuda")
