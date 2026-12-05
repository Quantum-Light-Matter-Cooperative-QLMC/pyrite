"""Same-machine bit parity for host photon navigation, photoabsorption and EADL."""

from dataclasses import astuple, replace

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.crystal import M_E_EV
from pyrite.materials.photon_differential import PhotoionizationSubshell
from pyrite.montecarlo.eadl_relaxation import EADLRelaxation, EADLSubshellRelaxation
from pyrite.montecarlo.transport import photoelectric as pe
from pyrite.montecarlo.transport import photon_navigation as nav
from pyrite.montecarlo.transport import relaxation as relax
from pyrite.montecarlo.transport.photon_sampling import MAX_REJECTIONS, UniformDraws
from tests.helpers.native_parity import assert_same_bits

LAST_DRAW = np.nextafter(1.0, 0.0)
LAYERS = [(0.0, 1.0, [("Cu", 1.0), ("Al", 2.0)]), (1.0, 2.0, []), (4.0, 7.0, [("Cu", 0.5)])]
ORIGINS = np.array(
    [
        [0, 0, -2],
        [0, 0, 0.5],
        [0, 0, 1],
        [0, 0, 2],
        [0, 0, 7],
        [-2, 0, 0],
        [2, 0, 0],
        [0, -3, 1],
        [0, 3, 1],
        [3, 0, 1],
        [0, 0, -1],
        [0, 0, 4],
        [0, 0, 0],
        [0, 0, 11],
        [0, 0, 12],
    ],
    dtype=float,
)
DIRECTIONS = np.array(
    [
        [0, 0, 1],
        [0, 0, 1],
        [0, 0, -1],
        [1, 0, 0],
        [0, 0, -1],
        [-0.0, 0, 1],
        [0, 0, 1],
        [1, 0, 0],
        [1, 0, 0],
        [-1, 0, 0],
        [2 / 3, 1 / 3, 2 / 3],
        [1, 0, 0],
        [0, 0, -1],
        [0, 0, 1],
        [0, 1, 0],
    ],
    dtype=float,
)


def _box(center, axes=np.eye(3), half=(2.0, 3.0, 1.0)):
    return nav.PhotonBox(center, tuple(map(tuple, axes)), half, (("Al", 0.7),))


def _interval_bits(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert_same_bits(got, want)


def _interaction_bits(actual, expected):
    assert actual.keys() == expected.keys()
    assert_same_bits(actual["distance_ang"], expected["distance_ang"])
    for column in ("layer", "channel", "element"):
        assert actual[column].dtype == np.int64
        assert actual[column].tolist() == expected[column].tolist()


def _same_error(reference, native, *args, native_args=None, **kwargs):
    with pytest.raises(Exception) as expected:
        reference(*args, **kwargs)
    with pytest.raises(type(expected.value)) as actual:
        native(*(args if native_args is None else native_args), **kwargs)
    assert type(actual.value) is type(expected.value)


def test_layer_intervals_faces_parallel_rays_and_empty_shapes():
    for origins, directions in (
        (ORIGINS, DIRECTIONS),
        (ORIGINS[::-2], DIRECTIONS[::-2]),
        (ORIGINS[:0], DIRECTIONS[:0]),
    ):
        for layers in (LAYERS, []):
            for width, height in ((None, None), (4.0, 6.0)):
                want = nav.ray_layer_intervals(
                    origins,
                    directions,
                    layers,
                    width_ang=width,
                    height_ang=height,
                )
                got = _native.photon_ray_layer_intervals(
                    origins,
                    directions,
                    layers,
                    width_ang=width,
                    height_ang=height,
                )
                _interval_bits(got, want)
                _interval_bits(
                    _native.photon_layer_intervals(origins, directions, layers, width, height),
                    nav._layer_intervals(origins, directions, layers, width, height),
                )


def test_clip_axes_broadcast_tangency_and_nan_masks():
    origins = np.vstack([ORIGINS, [np.nan, 0.0, 0.0]])
    directions = np.vstack([DIRECTIONS, [1.0, 0.0, 0.0]])
    bounds = [
        (-1, np.array([-0.0, 1.0, 5.0]), np.array([1.0, 2.0, np.nan])),
        (0, -2.0, 2.0),
        (1, -3.0, 3.0),
    ]
    _interval_bits(
        _native.photon_clip_axes(origins, directions, bounds, 3),
        nav._clip_axes(origins, directions, bounds, 3),
    )
    _interval_bits(
        _native.photon_clip_axes(origins, directions, [], 3),
        nav._clip_axes(origins, directions, [], 3),
    )
    _same_error(nav._clip_axes, _native.photon_clip_axes, origins, directions, [(3, 0.0, 1.0)], 1)


def test_box_intervals_rotated_products_in_singleton_and_batch():
    rng = np.random.default_rng(341)
    axes = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    tilted = _box((2.5, -1.25, 5.0), axes)
    aligned = _box((0.0, 0.0, 0.0))
    random_origins = rng.uniform(-5, 5, (2048, 3)) + tilted.center_ang
    random_directions = rng.normal(size=random_origins.shape)
    random_directions /= np.linalg.norm(random_directions, axis=1)[:, None]
    for o, d in (
        (ORIGINS, DIRECTIONS),
        (random_origins, random_directions),
        (np.asfortranarray(random_origins), np.asfortranarray(random_directions)),
    ):
        for origins, directions in ((o, d), (o[:1], d[:1]), (o[:0], d[:0])):
            for boxes in ((tilted, aligned), ()):
                _interval_bits(
                    _native.photon_ray_box_intervals(origins, directions, boxes),
                    nav.ray_box_intervals(origins, directions, boxes),
                )
                _interval_bits(
                    _native.photon_box_intervals(origins, directions, boxes),
                    nav._box_intervals(origins, directions, boxes),
                )


def test_collision_distances_stable_ties_vacuum_and_exact_interfaces():
    start = np.array(
        [
            [3, 1, 1, 0],
            [4, 0, 2, 2],
            [3, 0, 2, 4],
            [0, np.nan, 3, 5],
            [0, 0, 4, 5],
        ],
        dtype=float,
    )
    end = np.array(
        [
            [4, 3, 4, 0],
            [5, 2, 3, 5],
            [4, np.inf, 4, 5],
            [np.inf, 2, 3, 5],
            [2, 2, 5, 6],
        ],
        dtype=float,
    )
    mu = np.array(
        [
            [1, 1, 2, 0],
            [1, 1, 1, 0],
            [0, 0, 0, -1],
            [1, 1, np.nan, 0],
            [0, 0, 1, 1],
        ],
        dtype=float,
    )
    tau = np.array([0.5, 2.0, 0.0, 3.3, 1.0])
    actual_distance, actual_layer = _native.photon_collision_distances(start, end, mu, tau)
    distance, layer = nav._collision_distances(start, end, mu, tau)
    assert_same_bits(actual_distance, distance)
    assert actual_layer.tolist() == layer.tolist() == [1, 2, -1, 0, 3]
    _same_error(
        nav._collision_distances,
        _native.photon_collision_distances,
        start[:, :0],
        end[:, :0],
        mu[:, :0],
        tau,
    )


@pytest.fixture
def coefficient_tables(monkeypatch):
    """Give the real coefficient builder EPDL-shaped, energy-dependent channels."""

    def cross_sections(element, energy):
        multiplier = 1.0 if element == "Cu" else 0.1
        return {
            channel: (i + 1) * multiplier * (1.0 + energy / 10000.0)
            for i, channel in enumerate(nav.PHOTON_CHANNEL_ORDER)
        }

    monkeypatch.setattr(nav, "photon_cross_sections_ang2", cross_sections)


def test_first_interactions_select_every_element_channel(coefficient_tables):
    energies = np.linspace(1.0, 1e5, 10)
    origins = np.tile([0.0, 0.0, -1.0], (len(energies), 1))
    directions = np.tile([0.0, 0.0, 1.0], (len(energies), 1))
    rates = [nav._coefficients(composition, energies) for _, _, composition in LAYERS]
    cumulative = np.cumsum(rates[0], axis=1)
    lower = np.column_stack([np.zeros(10), cumulative[:, :-1]])
    column = np.arange(10)
    choice = (lower[column, column] + 0.5 * rates[0][column, column]) / cumulative[:, -1]
    uniforms = np.stack([np.linspace(0.0, LAST_DRAW, 10), choice], axis=1)
    want = nav.photon_first_interactions(origins, directions, energies, uniforms, LAYERS)
    got = _native.photon_photon_first_interactions(
        origins, directions, energies, uniforms, LAYERS, rates
    )
    _interaction_bits(got, want)
    assert got["channel"].tolist() == [0, 1, 2, 3, 4] * 2
    assert got["element"].tolist() == [0] * 5 + [1] * 5


def test_scene_first_interactions_multiple_boxes_and_vacuum(coefficient_tables):
    boxes = (
        _box((0.0, 0.0, 12.0)),
        _box((0.0, 0.0, 25.0), np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])),
    )
    origins = np.vstack([ORIGINS, [0.0, 0.0, 20.0]])
    directions = np.vstack([DIRECTIONS, [0.0, 0.0, 1.0]])
    energies = np.linspace(1.0, 1e11, len(origins))
    uniforms = np.random.default_rng(342).random((len(origins), 2))
    for o, d, e, u in (
        (origins, directions, energies, uniforms),
        (origins[:0], directions[:0], energies[:0], uniforms[:0]),
    ):
        for layers, solids in ((LAYERS, boxes), (LAYERS, ()), ([], boxes), ([], ())):
            compositions = [layer[2] for layer in layers] + [box.composition for box in solids]
            rates = [nav._coefficients(composition, e) for composition in compositions]
            got = _native.photon_scene_first_interactions(
                o,
                d,
                e,
                u,
                layers,
                solids,
                rates,
                width_ang=4.0,
                height_ang=6.0,
            )
            want = nav.scene_first_interactions(
                o,
                d,
                e,
                u,
                layers,
                solids,
                width_ang=4.0,
                height_ang=6.0,
            )
            _interaction_bits(got, want)
            if len(o) and solids:
                assert got["layer"][-3:].tolist() == [len(layers), len(layers), len(layers) + 1]


def test_interval_first_interactions_pairwise_totals_and_log1p(monkeypatch):
    rng = np.random.default_rng(343)
    energies = np.full(4096, 1.0e5)
    uniforms = rng.random((energies.size, 2))
    uniforms[:3, 0] = [0, np.nextafter(0.0, 1.0), LAST_DRAW]
    uniforms[:2, 1] = [0, LAST_DRAW]
    start = np.zeros((energies.size, 1))
    end = np.full_like(start, np.inf)
    for width in (5, 10, 15, 125, 130):
        rates = 10.0 ** rng.uniform(-15, 1, (energies.size, width))
        rates[:, :2] = -0.0
        monkeypatch.setattr(nav, "_coefficients", lambda *_, table=rates: table)
        want = nav._interval_first_interactions(start, end, [()], energies, uniforms)
        got = _native.photon_interval_first_interactions(start, end, [rates], energies, uniforms)
        _interaction_bits(got, want)


def test_navigation_validation(coefficient_tables, monkeypatch):
    o, d = ORIGINS[:1], DIRECTIONS[:1]
    _same_error(nav.ray_box_intervals, _native.photon_ray_box_intervals, o, d[0], ())
    for origins, directions, layers, sizes in (
        (o.ravel(), d, LAYERS, {}),
        (o, np.repeat(d, 2, axis=0), LAYERS, {}),
        (o + np.nan, d, LAYERS, {}),
        (o, d * 2, LAYERS, {}),
        (o, d, [(0, 0, [])], {}),
        (o, d, [(0, np.inf, [])], {}),
        (o, d, [LAYERS[-1], LAYERS[0]], {}),
        (o, d, [(0, 1, [("Cu", -1)])], {}),
        (o, d, LAYERS, {"width_ang": 2}),
        (o, d, LAYERS, {"width_ang": 2, "height_ang": np.nan}),
    ):
        _same_error(
            nav.ray_layer_intervals,
            _native.photon_ray_layer_intervals,
            origins,
            directions,
            layers,
            **sizes,
        )
    _same_error(nav._layer_intervals, _native.photon_layer_intervals, o, d, LAYERS, 1.0, None)
    for e, u in (
        (np.array([1.0]), np.array([0.0, 0.0])),
        (np.array([1.0, 2.0]), np.zeros((1, 2))),
        (np.array([0.9]), np.zeros((1, 2))),
        (np.array([1.0e12]), np.zeros((1, 2))),
        (np.array([np.nan]), np.zeros((1, 2))),
        (np.array([1.0]), np.array([[0.0, 1.0]])),
        (np.array([1.0]), np.array([[-0.1, 0.5]])),
        (np.array([1.0]), np.array([[0.0, np.nan]])),
    ):
        _same_error(
            nav.photon_first_interactions,
            _native.photon_photon_first_interactions,
            o,
            d,
            e,
            u,
            LAYERS,
            native_args=(o, d, e, u, LAYERS, []),
        )
    e, u = np.array([100.0]), np.zeros((1, 2))
    for per_channel_rate in (-1.0, np.nan, 1e308):
        monkeypatch.setattr(
            nav,
            "photon_cross_sections_ang2",
            lambda *_, rate=per_channel_rate: dict.fromkeys(
                nav.PHOTON_CHANNEL_ORDER, np.array([rate])
            ),
        )
        rates = [np.full((1, 5), per_channel_rate)]
        layers = [(0.0, 1.0, [("Cu", 1.0)])]
        with np.errstate(over="ignore"):
            _same_error(
                nav.photon_first_interactions,
                _native.photon_photon_first_interactions,
                o,
                d,
                e,
                u,
                layers,
                native_args=(o, d, e, u, layers, rates),
            )


def _shell(designator, binding, radiative=(), auger=()):
    return EADLSubshellRelaxation(
        designator,
        binding,
        2.0,
        np.array([d for d, _, _ in radiative], dtype=np.int64),
        np.array([e for _, e, _ in radiative], dtype=float),
        np.array([p for _, _, p in radiative], dtype=float),
        np.array([a for a, _, _, _ in auger], dtype=np.int64),
        np.array([b for _, b, _, _ in auger], dtype=np.int64),
        np.array([e for _, _, e, _ in auger], dtype=float),
        np.array([p for _, _, _, p in auger], dtype=float),
    )


EADL = EADLRelaxation(
    29,
    (
        _shell(
            1,
            9000.0,
            ((2, 8500.0, 0.0), (2, 8500.2, 0.2), (3, 8959.9, 0.3)),
            ((2, 2, 7999.7, 0.4999999),),
        ),
        _shell(2, 500.0, ((3, 460.2, 0.4),), ((3, 4, 455.1, 0.6),)),
        _shell(3, 40.0, ((4, 35.01, 0.5),), ((4, 4, 0.0, 0.5),)),
        _shell(4, 5.0),
    ),
)
BINDINGS = {s.shell_designator: s.binding_energy_eV for s in EADL.subshells}


def _pack(transition):
    return (
        astuple(transition.vacancy),
        transition.kind,
        transition.transition_index,
        list(transition.daughter_designators),
        transition.energy_eV,
    )


def _transition_bits(actual, expected):
    want = _pack(expected)
    assert actual[:4] == want[:4]
    assert_same_bits(actual[4], want[4])


def _cascade_bits(actual, expected):
    transitions, terminal, budget, draws = actual
    assert draws == expected.draws_used
    assert terminal == [astuple(v) for v in expected.terminal_vacancies]
    for a, b in zip(transitions, expected.transitions, strict=True):
        _transition_bits(a, b)
    assert_same_bits(budget, astuple(expected.energy_budget))


def test_sample_transition_cdf_and_error_parity():
    vacancy = relax.RelaxationVacancy(1, -1)
    for shell in EADL.subshells[:-1]:
        cumulative = np.cumsum(np.r_[shell.radiative_probability, shell.auger_probability])
        for u in (0.0, 0.1, 0.5, LAST_DRAW, *map(float, cumulative / cumulative[-1])):
            _transition_bits(
                _native.photon_sample_transition(shell, u, astuple(vacancy)),
                relax._sample_transition(shell, u, vacancy),
            )
    for shell in (
        EADL.subshells[-1],
        replace(EADL.subshells[0], radiative_probability=np.array([-0.2, 0.4, 0.3])),
        replace(EADL.subshells[0], radiative_probability=np.array([0.0, np.nan, 0.3])),
        replace(EADL.subshells[0], radiative_probability=np.array([0.0, 0.3, 0.3])),
    ):
        _same_error(
            relax._sample_transition,
            _native.photon_sample_transition,
            shell,
            0.0,
            vacancy,
            native_args=(shell, 0.0, astuple(vacancy)),
        )


def test_sampled_energy_budget_compensates_and_preserves_error_types():
    vacancy = relax.RelaxationVacancy(1, -1)
    terminal = [relax.RelaxationVacancy(d, 0) for d in (3, 4, 4)]
    emitted = (1.0, 2.0**-53, 2.0**-55, -1.0, -0.0)
    transitions = [
        relax.RelaxationTransition(vacancy, "photon", i, (2,), e) for i, e in enumerate(emitted)
    ] + [relax.RelaxationTransition(vacancy, "electron", 0, (2, 2), 8000.123)]
    args = (BINDINGS, 1, transitions, terminal)
    got = _native.photon_sampled_energy_budget(
        BINDINGS,
        1,
        [_pack(t) for t in transitions],
        [astuple(v) for v in terminal],
    )
    assert_same_bits(got, astuple(relax._sampled_energy_budget(*args)))
    # Separately exercise fsum's final round-to-even correction.
    photons = transitions[:3]
    actual = _native.photon_sampled_energy_budget(BINDINGS, 1, [_pack(t) for t in photons], [])
    assert_same_bits(actual, astuple(relax._sampled_energy_budget(BINDINGS, 1, photons, [])))
    assert_same_bits(actual[1], np.nextafter(1.0, np.inf))
    for binding, energies in (
        ({}, []),
        (BINDINGS, [np.finfo(float).max] * 2),
        (BINDINGS, [np.inf, -np.inf]),
    ):
        events = [replace(transitions[0], energy_eV=float(e)) for e in energies]
        _same_error(
            relax._sampled_energy_budget,
            _native.photon_sampled_energy_budget,
            binding,
            1,
            events,
            [],
            native_args=(binding, 1, [_pack(t) for t in events], []),
        )


def test_relaxation_cascade_depth_first_duplicates_cutoffs_and_errors():
    rng = np.random.default_rng(344)
    doubles = np.array([LAST_DRAW] * 7 + [np.nan])
    got = _native.photon_sample_relaxation_cascade(EADL, 1, 0.1, doubles)
    want = relax.sample_relaxation_cascade(EADL, 1, 0.1, doubles)
    _cascade_bits(got, want)
    assert [t[0] for t in got[0]] == [(1, -1), (2, 0), (3, 1), (2, 0), (3, 3)]
    assert len(got[1]) == 6
    for primary in BINDINGS:
        for cutoff in (0.001, 40.0, 500.0, 1e4):
            for draws in rng.random((6, 16)):
                _cascade_bits(
                    _native.photon_sample_relaxation_cascade(EADL, primary, cutoff, draws),
                    relax.sample_relaxation_cascade(EADL, primary, cutoff, draws),
                )
    backwards = replace(
        EADL,
        subshells=(
            replace(EADL.subshells[0], auger_first=np.array([1])),
            *EADL.subshells[1:],
        ),
    )
    for model, primary, cutoff, draws in (
        (EADL, 1, np.nan, doubles),
        (EADL, 99, 1.0, doubles),
        (EADL, 1, 1.0, doubles[:1]),
        (EADL, 1, 1.0, doubles[-1:]),
        (EADL, 1, 1.0, np.array([1.0])),
        (backwards, 1, 1.0, doubles),
    ):
        _same_error(
            relax.sample_relaxation_cascade,
            _native.photon_sample_relaxation_cascade,
            model,
            primary,
            cutoff,
            draws,
        )


def _python_delta(kinetic, uniforms):
    draws = UniformDraws(uniforms)
    return pe._sauter_delta(kinetic, draws), draws.count


def test_sauter_delta_nonrelativistic_relativistic_and_rejection():
    rng = np.random.default_rng(345)
    forced_reject = np.array([0.99, LAST_DRAW, 0.34, 0.0, np.nan])
    for kinetic in (0.0, -0.0, 1e-120, 1e-5, 1.0, 1e4, M_E_EV, 2.0 * M_E_EV, 1e9, 1e11):
        for draws in (forced_reject, *rng.random((25, 64))):
            got, used = _native.photon_sauter_delta(kinetic, draws)
            want, count = _python_delta(kinetic, draws)
            assert_same_bits(got, want)
            assert used == count
            if draws is forced_reject:
                assert used == (0 if kinetic == 0.0 else 4)
    for draws in (
        np.array([0.5]),
        np.array([0.5, np.nan]),
        np.tile([0.99, LAST_DRAW], MAX_REJECTIONS),
    ):
        _same_error(_python_delta, _native.photon_sauter_delta, 100.0, draws)
    _same_error(_python_delta, _native.photon_sauter_delta, 1e300, forced_reject)


@pytest.fixture
def photoelectric_tables(monkeypatch):
    """Inject exact EPDL shapes without downloading the differential tables."""
    designators = np.array(tuple(BINDINGS))
    rates = np.array([7.5, 2.5, 0.75, 0.25])
    bindings = list(BINDINGS.items())
    shells = tuple(
        PhotoionizationSubshell(d, b, np.array([b, 1e11]), np.array([r, r]))
        for (d, b), r in zip(bindings, rates, strict=True)
    )
    monkeypatch.setattr(pe, "photoionization_subshells", lambda _: shells)
    monkeypatch.setattr(
        pe,
        "subshell_photoionization_cross_sections_ang2",
        lambda *_: (tuple(designators), rates),
    )
    return designators, rates, bindings


def test_photoelectric_products_match_draws_shells_and_cascade(photoelectric_tables):
    designators, rates, bindings = photoelectric_tables
    rng = np.random.default_rng(346)
    seen = set()
    for energy in (5.0, 40.0, 500.0, 9000.0, 9000.000001, 1e5, 3 * M_E_EV, 1e11):
        for select in (0.0, 0.7, 0.85, 0.98, LAST_DRAW):
            for direction in ((0.0, 0.0, 1.0), (1 / 3, -2 / 3, 2 / 3)):
                draws = rng.random(64)
                draws[0] = select
                event = pe.sample_photoelectric("Cu", energy, direction, EADL, 2.0, draws)
                got = _native.photon_sample_photoelectric(
                    29,
                    energy,
                    direction,
                    EADL,
                    2.0,
                    draws,
                    designators,
                    rates,
                    bindings,
                )
                assert got[0] == event.subshell_designator
                assert got[4] == event.draws_used
                assert_same_bits(got[1], event.electron_energy_eV)
                assert_same_bits(got[2], event.electron_direction)
                assert not got[2].flags.writeable
                _cascade_bits(got[3], event.relaxation)
                seen.add(got[0])
    assert seen == set(BINDINGS)


def test_photoelectric_exception_parity(photoelectric_tables, monkeypatch):
    designators, rates, bindings = photoelectric_tables
    ray = np.array([0.0, 0.0, 1.0])
    good = np.array([0.0, 0.7, 0.0, 0.5, 0.4, 0.3, 0.2, 0.1, np.nan])
    for z, energy, direction, cutoff, draws, eadl in (
        (29, np.nan, ray, 1.0, good, EADL),
        (29, 1e4, ray[:2], 1.0, good, EADL),
        (29, 1e4, ray, 0.0, good, EADL),
        (29, 1e4, ray, 1.0, good, replace(EADL, atomic_number=13)),
        (29, 1e4, ray, 1.0, good, replace(EADL, subshells=EADL.subshells[:-1])),
        (
            29,
            1e4,
            ray,
            1.0,
            good,
            replace(
                EADL,
                subshells=(
                    replace(EADL.subshells[0], binding_energy_eV=9001.0),
                    *EADL.subshells[1:],
                ),
            ),
        ),
        (29, 1e4, ray, 1.0, good[:4], EADL),
        (29, 1e4, ray, 1.0, good[-1:], EADL),
        (29, 1.0, ray, 1.0, good, EADL),
    ):
        _same_error(
            pe.sample_photoelectric,
            _native.photon_sample_photoelectric,
            "Cu",
            energy,
            direction,
            eadl,
            cutoff,
            draws,
            native_args=(z, energy, direction, eadl, cutoff, draws, designators, rates, bindings),
        )
    bad_rates = rates.copy()
    bad_rates[0] = -1.0
    monkeypatch.setattr(
        pe,
        "subshell_photoionization_cross_sections_ang2",
        lambda *_: (tuple(designators), bad_rates),
    )
    _same_error(
        pe.sample_photoelectric,
        _native.photon_sample_photoelectric,
        "Cu",
        1e4,
        ray,
        EADL,
        1.0,
        good,
        native_args=(29, 1e4, ray, EADL, 1.0, good, designators, bad_rates, bindings),
    )
