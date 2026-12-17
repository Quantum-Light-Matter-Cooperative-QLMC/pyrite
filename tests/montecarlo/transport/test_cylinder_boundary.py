"""Beam-aligned circular cylinder in coupled charged/photon transport (#2089).

Validation: cylinder-scene-boundary
"""

import numpy as np
import pytest

from pyrite.montecarlo.geometry import X_MIN, Z_MAX, Z_MIN
from pyrite.montecarlo.transport.core_geometry import _first_cylinder_exit_scalar
from pyrite.montecarlo.transport.photon_histories import ELECTRON, POSITRON
from pyrite.montecarlo.transport.photon_navigation import (
    PhotonCylinder,
    ray_box_intervals,
    scene_first_interactions,
    validate_photon_regions,
)
from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage
from tests.montecarlo.transport.test_photon_coupling import silicon_stage as silicon_stage
from tests.montecarlo.transport.test_photon_feedback import _closed, _rows

SI = (("Si", 0.05),)
# Axis midpoint (1, -2, 30), radius 4, axial extent z in [25, 35).
CYL = PhotonCylinder((1.0, -2.0, 30.0), 4.0, 5.0, SI)


def _intervals(origins, directions, cylinder=CYL):
    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    start, end = ray_box_intervals(origins, directions, [cylinder])
    return start[:, 0], end[:, 0]


def test_axial_side_grazing_and_parallel_surface_paths():
    x0, y0 = 1.0, -2.0
    origins = [
        [x0, y0, 0.0],  # axial: both caps
        [x0 - 10.0, y0 + 2.0, 30.0],  # transverse chord at offset 2
        [x0 - 10.0, y0 + 4.0, 30.0],  # tangent to the side
        [x0 - 10.0, y0 + 4.0 * (1 - 1e-9), 30.0],  # grazing chord
        [x0 + 4.0, y0, 0.0],  # along the side surface, parallel to the axis
        [x0 + 4.0 * (1 - 1e-12), y0, 0.0],  # just inside, parallel to the axis
        [x0, y0, 40.0],  # beyond the downstream cap, moving away
    ]
    directions = [[0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]]
    start, end = _intervals(origins, directions)
    np.testing.assert_allclose(start[:2], [25.0, 10.0 - np.sqrt(12.0)], rtol=1e-15)
    np.testing.assert_allclose(end[:2], [35.0, 10.0 + np.sqrt(12.0)], rtol=1e-15)
    assert end[2] == start[2] == 0.0
    chord = 2.0 * np.sqrt(16.0 - (4.0 * (1 - 1e-9)) ** 2)
    np.testing.assert_allclose(end[3] - start[3], chord, rtol=1e-6)
    assert end[4] == start[4] == 0.0
    assert (start[5], end[5]) == (25.0, 35.0)
    assert end[6] == start[6] == 0.0


def test_oblique_side_entry_and_cap_exit_from_inside_and_outside():
    # Enter through the curved side, leave through the downstream cap.
    direction = np.array([0.6, 0.0, 0.8])
    entry = np.array([1.0 - 4.0, -2.0, 28.0])
    origin = entry - 10.0 * direction
    start, end = _intervals([origin], [direction])
    np.testing.assert_allclose(start, [10.0], rtol=1e-14)
    np.testing.assert_allclose(end, [10.0 + 7.0 / 0.8], rtol=1e-14)
    # A scattered ray restarting inside clips at zero and exits through the side.
    inside = np.array([1.0, -2.0, 30.0])
    start, end = _intervals([inside], [[1.0, 0.0, 0.0]])
    assert (start[0], end[0]) == (0.0, 4.0)


def test_intervals_match_dense_point_membership_for_random_rays():
    rng = np.random.default_rng(2089)
    n = 400
    origins = np.column_stack(
        (rng.uniform(-9, 11, n), rng.uniform(-12, 8, n), rng.uniform(15, 45, n))
    )
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    start, end = _intervals(origins, directions)
    t = np.linspace(0.0, 60.0, 600_001)
    dt = t[1] - t[0]
    for i in range(n):
        point = origins[i] + t[:, None] * directions[i]
        rho2 = (point[:, 0] - 1.0) ** 2 + (point[:, 1] + 2.0) ** 2
        inside = (rho2 < 16.0) & (point[:, 2] >= 25.0) & (point[:, 2] < 35.0)
        np.testing.assert_allclose(end[i] - start[i], inside.sum() * dt, atol=3 * dt)
        if inside.any():
            np.testing.assert_allclose(start[i], t[inside][0], atol=2 * dt)


def test_scene_navigation_sums_slab_gap_and_cylinder_depth():
    layers = [(-20.0, -10.0, SI), (-10.0, 0.0, ())]
    cylinder = PhotonCylinder((0.0, 0.0, 10.0), 3.0, 10.0, (("Pb", 0.033),))
    validate_photon_regions(layers, [cylinder])
    origins = np.array([[0.0, 0.0, -30.0], [5.0, 0.0, -30.0]])
    directions = np.tile([0.0, 0.0, 1.0], (2, 1))
    out = scene_first_interactions(
        origins, directions, np.full(2, 1e6), np.full((2, 2), [0.999999999, 0.5]), layers,
        [cylinder],
    )  # fmt: skip
    # The off-axis ray crosses the infinite slab but misses the cylinder.
    assert out["distance_ang"][1] == np.inf
    with pytest.raises(ValueError, match="overlap"):
        validate_photon_regions([(0.0, 1.0, SI)], [cylinder])


def test_cylinder_rejects_invalid_shapes():
    for kwargs in (dict(radius_ang=0.0), dict(half_length_ang=-1.0), dict(center_ang=(0, 0))):
        args = dict(center_ang=(0.0, 0.0, 0.0), radius_ang=1.0, half_length_ang=1.0, composition=SI)
        with pytest.raises(ValueError, match="cylinder"):
            PhotonCylinder(**(args | kwargs))


def test_scalar_charged_exit_conventions():
    r = 4.0
    # Inside moving outward: far root at the side.
    t, face = _first_cylinder_exit_scalar(1.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 10.0, r)
    assert (t, face) == (3.0, X_MIN)
    # On the side moving inward: the full chord, not zero.
    t, face = _first_cylinder_exit_scalar(-4.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 10.0, r)
    assert (t, face) == (8.0, X_MIN)
    # On the side moving outward or tangentially: immediate side exit.
    for dx, dy in ((1.0, 0.0), (0.0, 1.0)):
        t, face = _first_cylinder_exit_scalar(4.0, 0.0, 5.0, dx, dy, 0.0, 0.0, 10.0, r)
        assert (t, face) == (0.0, X_MIN)
    # Axial rows never reach the side.
    assert _first_cylinder_exit_scalar(0.0, 0.0, 5.0, 0.0, 0.0, 1.0, 0.0, 10.0, r) == (5.0, Z_MAX)
    assert _first_cylinder_exit_scalar(0.0, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 10.0, r) == (5.0, Z_MIN)
    # Exact rim tie: the side owns it.
    s = np.sqrt(0.5)
    t, face = _first_cylinder_exit_scalar(0.0, 0.0, 6.0, s, 0.0, s, 0.0, 10.0, r)
    assert face == X_MIN and t == pytest.approx(4.0 / s, rel=1e-15)
    # Outside rows that miss leave immediately.
    t, _ = _first_cylinder_exit_scalar(5.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 10.0, r)
    assert t == 0.0
    # Near-tangent outward rows retain the cancellation-free root.
    t, _ = _first_cylinder_exit_scalar(4.0 - 1e-9, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 10.0, r)
    assert t == pytest.approx(1e-9, rel=1e-6)


_SLAB = dict(
    E0_keV=200.0,
    Ne=48,
    thickness_ang=2e6,
    element="Si",
    n_atoms_per_ang3=0.05,
    elastic_model="sr",
    radiative_model="uncoupled",
    E_cut_keV=20.0,
    seed=3,
)


def _exit_points(result):
    """Endpoint of each electron's chronologically last row (either row order)."""
    end = np.asarray(result["r_mid"]) + 0.5 * np.asarray(result["L_ang"])[:, None] * np.asarray(
        result["v_hat"]
    )
    owner = np.asarray(result["electron_id"])
    last = np.full(owner.max() + 1, -1)
    np.maximum.at(last, owner, np.arange(owner.size))
    return end[last[last >= 0]]


@pytest.mark.parametrize("core", ["lockstep", "per-electron"])
def test_wide_cylinder_is_bitwise_wide_prism(core):
    from pyrite.montecarlo.transport.api import _simulate_trajectories

    wide = dict(_SLAB, transport_core=core, crystal_width_mm=1e3, crystal_height_mm=1e3)
    prism = _simulate_trajectories(**wide)
    cylinder = _simulate_trajectories(**wide, _crystal_shape="cylinder")
    assert cylinder["crystal_shape"] == "cylinder" and "crystal_shape" not in prism
    for name in ("r_mid", "v_hat", "L_ang", "E_end_keV", "electron_id"):
        np.testing.assert_array_equal(np.asarray(prism[name]), np.asarray(cylinder[name]))


@pytest.mark.parametrize("core", ["lockstep", "per-electron"])
def test_narrow_cylinder_exits_through_the_curved_side(core):
    from pyrite.montecarlo.transport.api import _simulate_trajectories

    diameter_mm = 0.02
    radius = diameter_mm * 1e7 / 2
    result = _simulate_trajectories(
        **_SLAB,
        transport_core=core,
        crystal_width_mm=diameter_mm,
        crystal_height_mm=diameter_mm,
        _crystal_shape="cylinder",
    )
    assert result["n_side_exited"] > 0.9 * _SLAB["Ne"]
    rho = np.hypot(*_exit_points(result)[:, :2].T)
    side = np.isclose(rho, radius, rtol=1e-12, atol=0.0)
    assert side.sum() == result["n_side_exited"]
    mid = np.hypot(*np.asarray(result["r_mid"])[:, :2].T)
    assert mid.max() <= radius


def test_cylinder_refuses_unsupported_charged_paths():
    from pyrite.montecarlo.transport.api import _simulate_trajectories

    base = dict(_SLAB, Ne=2, transport_core="per-electron")
    cases = (
        (dict(_crystal_shape="cone"), "_crystal_shape"),
        (dict(_crystal_shape="cylinder"), "diameter"),
        (dict(crystal_width_mm=1.0, crystal_height_mm=2.0, _crystal_shape="cylinder"), "equal"),
    )
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            _simulate_trajectories(**base, **kwargs)
    with pytest.raises(ValueError, match="CPU lockstep/per-electron"):
        _simulate_trajectories(
            **(base | dict(transport_core="cuda")),
            crystal_width_mm=1.0,
            crystal_height_mm=1.0,
            _crystal_shape="cylinder",
        )


def test_cylinder_refuses_cuda_scene_and_photon_navigation():
    from pyrite.montecarlo.transport.photon_cuda import scene_first_interactions_cuda

    with pytest.raises(ValueError, match="host-only"):
        scene_first_interactions_cuda(
            np.zeros((1, 3)), [[0.0, 0.0, 1.0]], [1e6], [[0.5, 0.5]], [], [CYL]
        )
    with pytest.raises(ValueError, match="CPU-only"):
        scene_feedback_stage([], boxes=[CYL], photon_cutoff_eV=1e3, backend="cuda")
    with pytest.raises(ValueError, match="owned by the charged scene geometry"):
        scene_feedback_stage([(0.0, 1.0, SI)], photon_cutoff_eV=1e3, _crystal_shape="cylinder")


def _cylinder_transport(base):
    owned = ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm")
    return {k: v for k, v in base.transport.items() if k not in owned}


@pytest.mark.parametrize("core", [{}, {"transport_core": "auto"}], ids=["omitted", "auto"])
def test_cylinder_scene_runs_with_the_default_core(silicon_stage, core):
    _, base = silicon_stage
    composition = base.transport["layers"][0][2]
    cylinder = PhotonCylinder((0.0, 0.0, 30.0), 10.0, 5.0, composition)
    transport = _cylinder_transport(base)
    transport.pop("transport_core", None)
    stage = scene_feedback_stage([], boxes=[cylinder], photon_cutoff_eV=1e3, **(transport | core))
    rows = _rows([3e5])
    rows["position_ang"][:] = [-30.0, 0.0, 30.0]
    rows["direction"][:] = [1.0, 0.0, 0.0]
    rows["key"][:] = 1
    assert _closed(stage, rows).deposited_eV[0] > 0.0


@pytest.mark.parametrize("species", [ELECTRON, POSITRON])
@pytest.mark.parametrize("distance", [30.0, 1e10])
def test_side_entry_crosses_the_chord_and_replays(silicon_stage, species, distance):
    _, base = silicon_stage
    composition = base.transport["layers"][0][2]
    cylinder = PhotonCylinder((0.0, 0.0, 30.0), 10.0, 5.0, composition)
    stage = scene_feedback_stage(
        [], boxes=[cylinder], photon_cutoff_eV=1e3, **_cylinder_transport(base)
    )
    assert stage.regions[0].stage.base.transport["_crystal_shape"] == "cylinder"
    rows = _rows([3e5], species)
    offset = 6.0  # chord half length 8 at this impact parameter
    rows["position_ang"][:] = [-distance, offset, 30.0]
    rows["direction"][:] = [1.0, 0.0, 0.0]
    rows["key"][:] = 1
    result = _closed(stage, rows)
    assert result.deposited_eV[0] > 0.0
    exits = result.escaped_particles
    np.testing.assert_allclose(exits["position_ang"], [[8.0, offset, 30.0]], atol=1e-9, rtol=0.0)
    repeated = stage(rows, 5)
    for name in exits:
        np.testing.assert_array_equal(exits[name], repeated.escaped_particles[name])


@pytest.mark.slow
@pytest.mark.parametrize("species", [ELECTRON, POSITRON], ids=["electron", "positron"])
def test_faddegon_pb_cylinder_scene_closes_coupled_ledgers(species):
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
    # Faddegon et al. (2008), Fig. 2 and Table I: laterally unbounded upstream
    # absorbers, a 1.6 cm vacuum gap and the 1.583 cm radius, 9.13 g/cm² Pb
    # cylinder. Catalog compositions; air replaced by vacuum.
    ang_per_cm = 1e8
    upstream = (("alpha_ti", -3.313, -3.300), ("silicon", -2.910, -2.900), ("ss304", -1.6051, -1.6))
    radius_cm, length_cm = 1.583, 9.13 / 11.34
    keys = [key for key, _, _ in upstream] + ["lead"]
    compositions = [tuple(resolve_composition(key, catalog=CATALOG)) for key in keys]
    layers = [
        (lo * ang_per_cm, hi * ang_per_cm, composition)
        for (_, lo, hi), composition in zip(upstream, compositions[:-1], strict=True)
    ]
    cylinder = PhotonCylinder(
        (0.0, 0.0, 0.5 * length_cm * ang_per_cm),
        radius_cm * ang_per_cm,
        0.5 * length_cm * ang_per_cm,
        compositions[-1],
    )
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
    stage = scene_feedback_stage(
        layers,
        boxes=[cylinder],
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
    primary = _rows(np.full(4, 15.18e6), species, -3.314 * ang_per_cm)
    primary["key"] = np.arange(10, 14, dtype=np.uint64)
    result = _closed(stage, primary, seed=2089)
    replay = stage(primary, 2089)
    for name in result.photons:
        np.testing.assert_array_equal(result.photons[name], replay.photons[name])
    photons = result.photons
    keep = photons["energy_eV"] > photon_cutoff_eV
    assert np.any(keep)
    coupled = track_coupled_histories(
        photons["position_ang"][keep],
        photons["direction"][keep],
        photons["energy_eV"][keep],
        np.ones(np.count_nonzero(keep)),
        photons["parent"][keep],
        photons["ordinal"][keep],
        layers,
        boxes=[cylinder],
        seed=2090,
        photon_cutoff_eV=photon_cutoff_eV,
        charged_stage=stage,
    )
    np.testing.assert_allclose(coupled_ledger_residual_eV(coupled.ledger), 0.0, atol=1e-6)
    assert np.any(coupled.charged["fate"] == "launched")
    # Every escaping photon that starts inside Pb leaves on its boundary.
    start, end = ray_box_intervals(
        coupled.exits["position_ang"], coupled.exits["direction"], [cylinder]
    )
    inside = (start[:, 0] == 0.0) & (end[:, 0] > 0.0)
    leave = coupled.exits["position_ang"] + end * coupled.exits["direction"]
    assert inside.any()
    rho = np.hypot(leave[inside, 0], leave[inside, 1])
    z = leave[inside, 2]
    side = np.isclose(rho, radius_cm * ang_per_cm, rtol=1e-12)
    cap = np.isclose(z, 0.0, atol=1e-6) | np.isclose(z, length_cm * ang_per_cm, rtol=1e-12)
    assert np.all((side | cap) & (rho <= radius_cm * ang_per_cm * (1 + 1e-12)))


@pytest.mark.parametrize(
    ("radius", "half_length", "position", "direction"),
    [
        # Verifier witnesses: rescaling left the row one ulp outside R, and the
        # kernel's mm round trip shrinks this radius below the navigator's.
        (
            10.0,
            5.0,
            [-29.99323188328515, -3.9078767889560924, 30.0],
            [0.9999984799579372, 0.0017435830393019449, 0.0],
        ),
        (
            62366291.09026564,
            1e6,
            [107102701.33737367, 63931435.33239596, 1e6],
            [-0.7785169299932757, -0.6276236051279821, 0.0],
        ),
    ],
)
def test_side_reentry_is_admitted_after_roundoff(
    silicon_stage, radius, half_length, position, direction
):
    _, base = silicon_stage
    composition = base.transport["layers"][0][2]
    center = (0.0, 0.0, 30.0) if radius == 10.0 else (0.0, 0.0, 1e6)
    cylinder = PhotonCylinder(center, radius, half_length, composition)
    stage = scene_feedback_stage(
        [], boxes=[cylinder], photon_cutoff_eV=1e3, **_cylinder_transport(base)
    )
    rows = _rows([3e5])
    rows["position_ang"][:] = position
    rows["direction"][:] = np.asarray(direction) / np.linalg.norm(direction)
    rows["key"][:] = 100
    assert _closed(stage, rows).deposited_eV[0] > 0.0


def test_isotropic_side_entries_all_close_at_a_round_trip_radius(silicon_stage):
    _, base = silicon_stage
    radius = 62366291.09026564
    cylinder = PhotonCylinder((0.0, 0.0, 1e6), radius, 1e6, base.transport["layers"][0][2])
    stage = scene_feedback_stage(
        [], boxes=[cylinder], photon_cutoff_eV=1e3, **_cylinder_transport(base)
    )
    rng = np.random.default_rng(7)
    n = 64
    phi = rng.uniform(0.0, 2 * np.pi, n)
    psi = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, n)  # inward heading relative to the normal
    normal = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(n)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(n)))
    direction = -np.cos(psi)[:, None] * normal + np.sin(psi)[:, None] * tangent
    entry = radius * normal + [0.0, 0.0, 1e6]
    rows = _rows(np.full(n, 3e5))
    rows["position_ang"] = entry - 2e7 * direction
    rows["direction"] = direction
    _closed(stage, rows)


def test_cylinder_refuses_in_stack_pair_conversion_and_standalone_cascades():
    from pyrite.montecarlo.transport.api import _simulate_trajectories
    from pyrite.montecarlo.transport.photon_coupling import cascade_charged_stage

    with pytest.raises(ValueError, match="in-stack pairs"):
        _simulate_trajectories(
            **(_SLAB | dict(Ne=2, transport_core="per-electron")),
            crystal_width_mm=0.2,
            crystal_height_mm=0.2,
            _crystal_shape="cylinder",
            pair_production_model="penelope-2024",
        )
    with pytest.raises(ValueError, match="_crystal_shape is owned"):
        cascade_charged_stage(
            [(0.0, 1.0, SI)],
            radiative_model="bremslib-soft-hard",
            secondary_threshold_eV=1e4,
            _crystal_shape="cylinder",
        )


def _decimal_chord(origin, direction, radius):
    """Independent 100-digit direct quadratic roots for the side in Å."""
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 100
        x, y = map(Decimal.from_float, origin[:2])
        u, v = map(Decimal.from_float, direction[:2])
        a = u * u + v * v
        b = x * u + y * v
        c = x * x + y * y - Decimal(radius) ** 2
        disc = b * b - a * c
        if disc <= 0:
            return (0.0, 0.0)
        lo, hi = (-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a
        return max(0.0, float(lo)), max(0.0, float(hi))


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("radius", [10.0, 100.0])
def test_distant_cylinder_matches_decimal_chords(sign, radius):
    cylinder = PhotonCylinder((0.0, 0.0, 0.0), radius, 1e7, SI)
    # Include exact tangencies, a resolvable grazing chord and a near-side restart.
    cases = [
        ((-sign * 1e10, y, 0.0), (sign, 0.0, 0.0))
        for y in (0.0, radius * 0.6, radius - 1.0e-9, radius, np.nextafter(radius, np.inf))
    ]
    cases += [
        ((-sign * 6e9, -sign * 8e9 + 2.0, 0.0), (sign * 0.6, sign * 0.8, 0.0)),
        ((sign * np.nextafter(radius, 0.0), 0.0, 0.0), (sign, 0.0, 0.0)),
        ((sign * (radius - 1e-7), 0.0, 0.0), (sign, 0.0, 0.0)),
        ((-sign * 30.0, 1.0, 0.0), (sign, 0.0, 0.0)),
    ]
    for p, d in cases:
        expected = _decimal_chord(p, d, radius)
        start, end = ray_box_intervals([p], [d], [cylinder])
        np.testing.assert_array_max_ulp([start.item(), end.item()], expected, maxulp=2)


def test_distant_cylinder_first_collision(monkeypatch):
    from pyrite.montecarlo.transport import photon_navigation as nav

    cylinder = PhotonCylinder((0.0, 0.0, 0.0), 10.0, 1e7, SI)
    monkeypatch.setattr(
        nav, "_coefficients", lambda comp, energy: np.tile([0.1, 0, 0, 0, 0], (len(energy), 1))
    )
    # A 16 Å chord at y=6. Half a unit of optical depth travels 5 Å inside.
    draws = np.column_stack((-np.expm1(-np.array([0.5, 2.0])), np.zeros(2)))
    result = scene_first_interactions(
        [[-1e10, 6.0, 0.0]] * 2,
        [[1.0, 0.0, 0.0]] * 2,
        np.full(2, 1e5),
        draws,
        [],
        [cylinder],
    )
    np.testing.assert_array_equal(result["layer"], [0, -1])
    np.testing.assert_array_equal(result["distance_ang"], [1e10 - 3, np.inf])


def test_cylinder_cap_tie_and_nearly_axial():
    cylinder = PhotonCylinder((0.0, 0.0, 0.0), 3.0, 4.0, SI)
    start, end = _intervals([[-6, 0, -8], [0, 0, -8]], [[3, 0, 4], [1e-180, 0, 1]], cylinder)
    np.testing.assert_array_max_ulp(start, [5.0, 4.0], maxulp=1)
    np.testing.assert_array_max_ulp(end, [15.0, 12.0], maxulp=1)


def test_nearly_tangent_inward_surface_ray():
    # The input floats have a tiny inward component on the 3:4:5 radius.
    cylinder = PhotonCylinder((0.0, 0.0, 0.0), 5e6, 1.0, SI)
    p, d = (3e6, 4e6, 0.0), (-0.8, 0.6, 0.0)
    expected = _decimal_chord(p, d, cylinder.radius_ang)
    start, end = ray_box_intervals([p], [d], [cylinder])
    assert expected[1] > 0
    np.testing.assert_array_max_ulp([start.item(), end.item()], expected, maxulp=2)


def _prepared_cylinder(pose, solid=None):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    rod = Placement(
        "rod",
        solid or Cylinder(10, 200),
        PlanarPose((0, 0, 100)),
        SubstanceRef("crystal", "silicon"),
        "transport",
    )
    assembly = Assembly((Placement("mount", Assembly((rod,)), pose),))
    return prepare_photon_geometry(assembly, catalog=CATALOG)


@pytest.mark.parametrize("boolean", [False, True])
def test_prepared_cylinder_matches_radiative_feedback(silicon_stage, boolean):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Cylinder
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from tests.montecarlo.transport.test_photon_coupling import _beam

    _, base = silicon_stage
    solid = CSG("intersection", Cylinder(10, 250), Cylinder(15, 200)) if boolean else None
    geometry = _prepared_cylinder(PlanarPose((1, -2, 1), x_axis=(0, 1, 0)), solid)
    transport = _cylinder_transport(base)
    cylinder = PhotonCylinder((1e7, -2e7, 1.01e9), 1e8, 1e9, base.transport["layers"][0][2])
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **transport)
    assert geometry.paths == ("/mount/rod",)
    assert stage.boxes == (cylinder,)
    explicit = scene_feedback_stage([], boxes=[cylinder], photon_cutoff_eV=1e3, **transport)
    rays = _beam(16, 1e6, (1e7, -2e7, 0.0))
    # Last four rays cross the bounding square but miss the circular side.
    rays[0][-4:, :2] += 8e7
    options = dict(seed=341, photon_cutoff_eV=1e3, source_time_ang=np.arange(16, dtype=float))
    got = track_coupled_histories(*rays, geometry, charged_stage=stage, **options)
    ref = track_coupled_histories(*rays, [], boxes=[cylinder], charged_stage=explicit, **options)
    assert got.rounds >= 1
    assert np.any(got.interactions["round"] > 0) or np.any(got.exits["round"] > 0)
    assert (got.charged["fate"] == "launched").any()
    assert got.ledger["complete"].all()
    assert set(got.interactions["history_id"]) <= set(range(12))
    np.testing.assert_allclose(coupled_ledger_residual_eV(got.ledger), 0, atol=1e-7)
    for name in ("ledger", "interactions", "charged", "exits"):
        for key, expected in getattr(ref, name).items():
            np.testing.assert_array_equal(getattr(got, name)[key], expected)
    with pytest.raises(ValueError, match="CPU"):
        scene_feedback_stage(geometry, photon_cutoff_eV=1e3, backend="cuda", **transport)


@pytest.mark.parametrize(
    "normal,x_axis",
    [
        ((0.6, 0, 0.8), (0.8, 0, -0.6)),
        ((0, 0, -1), (1, 0, 0)),
    ],
)
def test_prepared_cylinder_rotated_feedback(normal, x_axis, silicon_stage):
    from pyrite.detectors import PlanarPose
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from tests.montecarlo.transport.test_photon_coupling import _beam

    pose = PlanarPose((0, 0, 0), normal=normal, x_axis=x_axis)
    geometry = _prepared_cylinder(pose)
    _, base = silicon_stage
    stage = scene_feedback_stage(geometry, photon_cutoff_eV=1e3, **_cylinder_transport(base))
    axes = np.array([pose.x_axis, pose.y_axis, normal])
    origins = np.array([[0, 0, -1], [-20, 6, 100], [-20, 11, 100]]) * 1e7 @ axes
    directions = axes[[2, 0, 0]]
    start, end = _intervals(origins, directions, stage.boxes[0])
    np.testing.assert_allclose(start, [1e7, 12e7, 0], rtol=3e-14)
    np.testing.assert_allclose(end, [201e7, 28e7, 0], rtol=3e-14)
    rays = _beam(16, 1e6, origins[0])
    rays[1][:] = normal
    rays[0][-4:] += np.array([8e7, 8e7, 0]) @ axes
    result = track_coupled_histories(
        *rays, geometry, charged_stage=stage, seed=341, photon_cutoff_eV=1e3
    )
    assert result.ledger["complete"].all()
    assert (result.charged["fate"] == "launched").any()
    assert set(result.interactions["history_id"]) <= set(range(12))
    np.testing.assert_allclose(coupled_ledger_residual_eV(result.ledger), 0, atol=1e-7)


def test_reversed_cylinder_owns_local_lower_cap():
    from pyrite.detectors import PlanarPose

    geometry = _prepared_cylinder(PlanarPose((0, 0, 0), normal=(0, 0, -1)))
    (rod,) = geometry._charged_boxes((), None, None, "cpu")
    start, end = _intervals([[-2e8, 0, 0], [-2e8, 0, -2e9]], [[1, 0, 0]] * 2, rod)
    np.testing.assert_array_equal(start, [1e8, 0])
    np.testing.assert_array_equal(end, [3e8, 0])


def test_tilted_cylinder_parallel_rays_share_ownership():
    from pyrite.detectors import PlanarPose

    pose = PlanarPose((0, 0, 0), normal=(0.6, 0, 0.8), x_axis=(0.8, 0, -0.6))
    geometry = _prepared_cylinder(pose)
    (rod,) = geometry._charged_boxes((), None, None, "cpu")
    points = np.array([[0, 0, 0], [120, 0, 160], [68, 0, 74]], dtype=float)
    rays = np.array([pose.x_axis, pose.x_axis, pose.normal])
    start, end = _intervals(points * 1e7, rays, rod)
    np.testing.assert_array_equal(start, 0)
    np.testing.assert_array_equal(end, [1e8, 0, 0])
    visits = geometry._batch_visits(points, rays)
    assert next(visits) == [[(0, 10)], [], []]


def test_boolean_cylinder_specialization_requires_one_filled_product():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Cylinder

    pose = PlanarPose((0, 0, 0), normal=(0, 0, -1))
    rod, core = Cylinder(10, 200), Cylinder(1, 250)
    shell = CSG("difference", rod, core)
    filled = CSG("union", shell, CSG("intersection", rod, core))
    expected = _prepared_cylinder(pose)._escape_solids("line")
    assert _prepared_cylinder(pose, filled)._escape_solids("line") == expected
    for solid in (
        shell,
        CSG("union", rod, core),
        CSG("difference", rod, rod),
        CSG("intersection", rod, core, right_pose=PlanarPose((1, 0, 0))),
        CSG("union", rod, Cylinder(np.nextafter(10.0, 0.0), 201)),
    ):
        geometry = _prepared_cylinder(pose, solid)
        if solid.operation == "union":
            with pytest.raises(ValueError, match="charged feedback"):
                geometry._charged_boxes((), None, None, "cpu")
        else:
            from pyrite.montecarlo.transport._cell_boundary import RayBody

            (body,) = geometry._charged_boxes((), None, None, "cpu")
            assert isinstance(body, RayBody)
            if solid == shell:
                p = np.array([-20.0, 0.0, 100.0]) * 1e7
                d = np.array([1.0, 0.0, 0.0])
                assert body.span(p, d) == pytest.approx((1e8, 1.9e8))
                assert body.span(np.array([-1e7, 0.0, 1e9]), d, True) == pytest.approx((2e7, 1.1e8))
