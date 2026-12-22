"""Whole-history CPU/CUDA accounting, lineage and no-host-sampler contract."""

import numpy as np
import pytest

from pyrite.montecarlo.transport import photon_histories as histories


@pytest.fixture
def cp():
    from pyrite._backend import BackendUnavailableError, select_cupy_backend

    try:
        return select_cupy_backend().xp
    except BackendUnavailableError as error:
        pytest.skip(str(error))


def _batch(n, energy):
    return (
        np.zeros((n, 3)),
        np.tile([0, 0, 1.0], (n, 1)),
        np.full(n, energy),
        np.linspace(0.5, 1.5, n),
        np.arange(n),
        np.zeros(n, dtype=np.int64),
    )


def _run(batch, layers, **options):
    return histories.track_photon_histories(
        *batch,
        layers,
        seed=341_905,
        photon_cutoff_eV=1000,
        electron_cutoff_eV=1000,
        max_generations=128,
        **options,
    )


def _compare(expected, actual):
    for group in ("exits", "charged", "interactions", "ledger"):
        left, right = getattr(expected, group), getattr(actual, group)
        assert left.keys() == right.keys()
        for key in left:
            if left[key].dtype.kind in "biu":
                np.testing.assert_array_equal(right[key], left[key], err_msg=f"{group}.{key}")
            else:
                np.testing.assert_allclose(
                    right[key], left[key], rtol=3e-11, atol=1e-5, err_msg=f"{group}.{key}"
                )
    residual = histories.ledger_residual_eV(actual.ledger)
    assert np.all(np.abs(residual) <= 1e-12 * actual.ledger["incident_eV"])


@pytest.mark.parametrize(
    "element,density,energy",
    [("C", 0.1, 5e4), ("W", 0.063, 2e4), ("W", 0.063, 5.11e5), ("W", 0.063, 6e6)],
)
def test_device_history_matches_cpu_without_host_sampler_fallback(
    cp, monkeypatch, element, density, energy
):
    batch = _batch(64, energy)
    layers = [(0, 2e7, [(element, density)]), (3e7, 4e7, [("Si", 0.05)])]
    aperture = histories.PhotonAperture((0, 0, -1e7), (1, 0, 0), (0, -1, 0), 1e8, 1e8)
    kwargs = dict(aperture=aperture, width_ang=1e8, height_ang=1e8)
    expected = _run(batch, layers, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("CUDA histories invoked a CPU flight/final-state sampler")

    for name in (
        "scene_first_interactions",
        "sample_rayleigh",
        "sample_compton",
        "_sample_photoelectric",
        "sample_relaxation_cascade",
        "sample_pair",
    ):
        monkeypatch.setattr(histories, name, forbidden)
    actual = _run(batch, layers, backend="cuda", **kwargs)
    _compare(expected, actual)


def test_device_queue_refill_and_batch_controls_preserve_histories(cp, monkeypatch):
    from pyrite.montecarlo.transport import photon_cuda_events as events

    batch = _batch(19, 2e5)
    layers = [(0, 1e8, [("W", 0.063)])]
    normal = _run(batch, layers, backend="cuda")
    monkeypatch.setattr(events, "_INITIAL_DRAW_WIDTH", 2)
    monkeypatch.setattr(events, "_INITIAL_CAPACITY", 1)
    refilled = _run(batch, layers, backend="cuda", cuda_batch_size=3)
    _compare(normal, refilled)
    order = np.random.default_rng(341_906).permutation(19)
    reordered = _run([a[order] for a in batch], layers, backend="cuda", cuda_batch_size=1)
    # History identifiers and keys own order; compare canonically sorted rows.
    for name in ("exits", "charged", "interactions"):
        left, right = getattr(normal, name), getattr(reordered, name)
        for key in left:
            lo = np.lexsort((left["key"], left["history_id"]))
            ro = np.lexsort((right["key"], right["history_id"]))
            if left[key].dtype.kind in "biu":
                np.testing.assert_array_equal(right[key][ro], left[key][lo])
            else:
                np.testing.assert_allclose(right[key][ro], left[key][lo], rtol=3e-11, atol=1e-5)
    for key in normal.ledger:
        np.testing.assert_array_equal(reordered.ledger[key], normal.ledger[key])


def test_cuda_history_backend_is_explicit_even_for_empty_batches(monkeypatch):
    from pyrite import _backend

    def unavailable():
        raise _backend.BackendUnavailableError("test: unavailable")

    monkeypatch.setattr(_backend, "select_cupy_backend", unavailable)
    with pytest.raises(_backend.BackendUnavailableError, match="unavailable"):
        _run(_batch(0, 1e5), [], backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        _run(_batch(0, 1e5), [], backend="auto")


def _canonical_histories(parts):
    """Compare whole histories independently of chunk and queue ordering."""

    def merged(name):
        tables = [getattr(part, name) for part in parts]
        key = "history_id" if name == "ledger" else "key"
        nonempty = [table for table in tables if len(table[key])]
        if not nonempty:
            return tables[0]
        order = np.argsort(np.concatenate([table[key] for table in nonempty]))
        return {
            column: np.concatenate([table[column] for table in nonempty])[order]
            for column in nonempty[0]
        }

    return histories.PhotonHistories(
        **{name: merged(name) for name in ("exits", "charged", "interactions", "ledger")}
    )


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_timed_aperture_replay_through_tilted_filter(backend, request):
    """Original primary weights, clocks and lineage survive seeded shuffling."""
    from pyrite.montecarlo.transport.photon_navigation import PhotonBox

    if backend == "cuda":
        request.getfixturevalue("cp")
    n = 64
    batch = _batch(n, 30000.0)
    batch[0][:, 0] = np.linspace(-1.5e7, 1.5e7, n)
    batch[2][::2] = 15000.0
    box = PhotonBox(
        (0, 0, 1e7), ((0.8, 0, -0.6), (0, 1, 0), (0.6, 0, 0.8)), (1e7, 1e7, 1e6), (("Al", 0.06),)
    )
    aperture = histories.PhotonAperture((0, 0, 2e7), (1, 0, 0), (0, 1, 0), 1.4e7, 2e7)
    edges = np.array([1000, 10000, 20000, 31000])

    def run(ids, route):
        return _run(
            tuple(column[ids] for column in batch),
            [(0, 1e6, [("Si", 0.05)])],
            backend=route,
            boxes=[box],
            aperture=aperture,
            source_time_ang=batch[4][ids].astype(float),
            cuda_batch_size=7,
        )

    reference = run(np.arange(n), "cpu")
    assert {0, 1} <= set(reference.interactions["layer"])
    expected = histories.detected_spectrum(reference, edges, n)
    assert np.all(expected[1:] > 0)
    order = np.random.default_rng(2111).permutation(n)
    for size in (13, 37):
        parts = [run(order[i : i + size], backend) for i in range(0, n, size)]
        _compare(_canonical_histories([reference]), _canonical_histories(parts))
        actual = sum(histories.detected_spectrum(part, edges, n) for part in parts)
        # Only the order of additions of positive binary64 weights changes.
        np.testing.assert_allclose(actual, expected, rtol=16 * np.finfo(float).eps, atol=0)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_reduced_boolean_and_stl_history_parity(tmp_path, backend, request):
    """Compare exact box reductions to direct solid visits, preserving occurrence IDs."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    if backend == "cuda":
        request.getfixturevalue("cp")
    slots = CSG("union", Box((2, 8, 4)), Box((8, 2, 4)))
    plate = Placement(
        "corners",
        CSG("difference", Box((6, 6, 2)), slots),
        PlanarPose((0, 0, 2)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    mesh = _snapshot(tmp_path, _cube() * [3, 3, 0.5] + [0, 0, 5])
    geom = prepare_photon_geometry(Assembly((plate,)), stl=mesh, catalog=CATALOG)
    boxes, owners = geom._charged_layout((), None, None, "cpu")
    assert owners == (0, 0, 0, 0, 1)
    batch = _batch(96, 30000.0)
    # Four corners, the through slot and an unobstructed miss.
    batch[0][:, :2] = 1e7 * np.tile([(-2, -2), (2, -2), (-2, 2), (2, 2), (0, 0), (4, 0)], (16, 1))
    aperture = histories.PhotonAperture((0, 0, 7e7), (1, 0, 0), (0, 1, 0), 5e7, 5e7)
    expected = _run(batch, geom, aperture=aperture)
    assert set(expected.interactions["layer"]) == {0, 1}
    edges = np.array([1000.0, 5000.0, 15000.0, 31000.0])
    tally = histories.detected_spectrum(expected, edges, 96)
    assert tally.sum() > 0
    for size in (7, 96) if backend == "cuda" else (96,):
        result = _run(
            batch, (), boxes=boxes, backend=backend, aperture=aperture, cuda_batch_size=size
        )
        layers = result.interactions["layer"]
        assert set(layers) == set(range(5))
        layers[:] = np.asarray(owners)[layers]
        _compare(expected, result)
        np.testing.assert_allclose(
            histories.detected_spectrum(result, edges, 96), tally, rtol=1e-12, atol=0
        )


def test_resident_prefix(cp):
    from pyrite.montecarlo.transport._resident_queue import _draws

    keys = np.array([0, 1, 2**63 + 1, 2**64 - 1], dtype=np.uint64)
    for skip, width in ((0, 2), (2, 32), (2, 65)):
        expected = [
            np.random.Generator(np.random.Philox(key=int(key))).random(width + skip)[skip:]
            for key in keys
        ]
        np.testing.assert_array_equal(
            cp.asnumpy(_draws(cp, cp.asarray(keys), width, skip)), expected
        )


@pytest.mark.parametrize(
    ("element", "edge"),
    [
        ("Al", 1564.0),
        ("Si", 1844.0),
        ("Cu", 8986.0),
        ("Ge", 11107.0),
        ("Ga", 10371.0),
        ("As", 11871.0),
        ("Se", 12662.0),
        ("Au", 80729.0),
        ("Pb", 88011.0),
    ],
)
def test_resident_rates_and_keys(element, edge):
    from pyrite.montecarlo.transport._resident_queue import _daughter, _rates, _tables
    from pyrite.montecarlo.transport.photon_navigation import _coefficients
    from pyrite.montecarlo.transport.photon_photoelectric_cuda import (
        _photoelectric_rates,
        host_relaxation_table,
    )

    knots, shells = _tables(np, 0, element)
    energy = np.array([1001.0, 1486.0, np.nextafter(edge, 0.0), edge, 30000.0, 100000.0])
    np.testing.assert_array_equal(
        _rates(np, knots, energy), _coefficients([(element, 1)], energy)[:, :3]
    )
    np.testing.assert_array_equal(
        _rates(np, shells, energy),
        _photoelectric_rates(element, energy, host_relaxation_table(element)),
    )
    keys = histories.photon_stream_key(2111, np.arange(3), 0)
    ordinal = np.arange(3, dtype=np.uint64)
    np.testing.assert_array_equal(
        _daughter(keys, ordinal), histories.daughter_stream_key(keys, ordinal)
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "element",
    [
        "Al",
        "Si",
        "Al-Si",
        "alloy",
        "Cu",
        "Ge",
        "GaAs",
        "GeSe",
        "Au",
        "Pb",
        "light-stack",
        "heavy-stack",
    ],
)
def test_resident_planar_queue(cp, element, monkeypatch):
    """Compare all history columns, lineage, energy closure and detector bins."""
    from checks.assembly_traversal import planar_queue

    depths = []
    emit = histories._emit_relaxation

    def record(queue, parent, cascade, *args):
        depths.append(len(cascade.transitions))
        return emit(queue, parent, cascade, *args)

    monkeypatch.setattr(histories, "_emit_relaxation", record)
    report = planar_queue(cp, cp.asnumpy, 256, 0, resident=True, element=element)
    if element in ("Au", "Pb"):
        assert report["energy_eV"] == 100000.0
        assert max(depths) > 7  # Exceed the entire Se decay tree.
    assert set(report["first_queue_s"]) == {"reference", "array", "batched_cpu", "resident"}
    assert sum(report["tally"]) > 0


def test_resident_host_replay():
    """A K Auger event hands off two electrons and leaves two terminal holes."""
    from types import SimpleNamespace

    from pyrite.montecarlo.transport._photon_cuda_relaxation import host_relaxation_table
    from pyrite.montecarlo.transport._resident_queue import _finish, _sum_terms
    from pyrite.montecarlo.transport.photon_navigation import PHOTON_CHANNEL_ORDER

    table = host_relaxation_table("Si")
    tid = np.flatnonzero((table["kind"] == 1) & (table["energy"] > 1000))[0]
    holes = np.array([[table["first"][tid], table["second"][tid]]])
    keys = histories.photon_stream_key(2111, np.arange(1), 0)
    ray = np.array([[1.0, 0.0, 0.0]])
    source = np.zeros_like(ray), ray, np.array([30000.0]), keys, np.array([2.0])
    event = dict(
        electron_energy_eV=np.array([30000.0 - table["binding"][0]]),
        electron_direction=ray,
        n_terminal=np.array([2]),
        terminal_shell_indices=holes,
        n_transitions=np.array([1]),
        transition_ids=np.array([[tid]]),
        emission_direction=-ray[:, None],
    )
    groups = [(np.array([0]), PHOTON_CHANNEL_ORDER.index("photoelectric"), "Si", event)]
    tape = [(keys, np.array([[3.0, 0.0, 0.0, 1.0, 3.0, 0.0, np.nan, np.nan, 1]]), groups)]
    result = _finish(SimpleNamespace(asnumpy=np.asarray), source, tape)
    np.testing.assert_array_equal(result.interactions["element"], [1])
    np.testing.assert_array_equal(
        result.charged["key"], histories.daughter_stream_key(keys, np.arange(2, dtype=np.uint64))
    )
    np.testing.assert_array_equal(result.charged["time_ang"], [5.0, 5.0])
    np.testing.assert_array_equal(
        result.ledger["terminal_binding_eV"], [table["binding"][holes].sum()]
    )
    np.testing.assert_allclose(histories.ledger_residual_eV(result.ledger), 0, atol=1e-12 * 30000)
    assert result.exits["direction"].shape == (0, 3)
    # Cancellation across waves must retain the small signed defect.
    parts = [(np.array([0, 1, 0]), np.array([1.0, 2.0, 1e-18])), (np.array([0]), np.array([-1.0]))]
    np.testing.assert_array_equal(_sum_terms(parts, 3), [1e-18, 2.0, 0.0])


@pytest.mark.parametrize("mixture", [False, True])
def test_resident_mixed_visits(mixture):
    """Two visits to Si flank Al. Volume order differs from traversal order."""
    from pyrite.montecarlo.transport._resident_queue import _interactions, _tables
    from pyrite.montecarlo.transport.photon_navigation import _interval_first_interactions

    comps = [(("Al", 0.06),), (("Si", 0.05),), (("Al", 0.03),)]
    if mixture:
        comps[1] = (("Si", 0.03), ("Al", 0.02))
        comps[2] = (("Al", 0.01), ("Si", 0.01), ("Al", 0.01))
    owners = [0, 1, 1, 2]
    energy = np.full(512, 30000.0)
    start = np.tile([2e7, 0.0, 4e7, 6e7], (energy.size, 1))
    end = start + 1e7
    draws = np.random.default_rng(2111).random((energy.size, 2))
    expected = _interval_first_interactions(start, end, comps, energy, draws, visit_regions=owners)
    assert set(expected["layer"]) == {-1, 0, 1, 2}
    knots = {symbol: _tables(np, 0, symbol)[0] for symbol in ("Al", "Si")}
    distance, layer, channel, element = _interactions(
        np, start, end, owners, energy, draws, comps, knots
    )
    np.testing.assert_allclose(distance, expected["distance_ang"], rtol=1e-12)
    np.testing.assert_array_equal(layer, expected["layer"])
    np.testing.assert_array_equal(channel, expected["channel"])
    np.testing.assert_array_equal(element, expected["element"])
    for index, composition in enumerate(comps):
        assert set(element[layer == index]) == set(range(len(composition)))


def test_resident_cascade(monkeypatch):
    """A Ge K fluorescence followed by an L Auger keeps both birth ordinals."""
    from pyrite.montecarlo.transport import _resident_queue as r
    from pyrite.montecarlo.transport.photon_navigation import PHOTON_CHANNEL_ORDER

    table = r.host_relaxation_table("Ge")
    k = np.flatnonzero((table["parent"] == 0) & (table["kind"] == 0) & (table["first"] == 3))[0]
    l_id = np.flatnonzero((table["parent"] == 3) & (table["kind"] == 1) & (table["energy"] > 1000))[
        0
    ]
    holes = np.array([[table["first"][l_id], table["second"][l_id]]])
    ray = np.array([[1.0, 0.0, 0.0]])
    keys = histories.photon_stream_key(2111, np.arange(1), 0)
    energy = np.array([30000.0])
    event = dict(
        electron_energy_eV=energy - table["binding"][0],
        electron_direction=ray,
        n_terminal=np.array([2]),
        terminal_shell_indices=holes,
        n_transitions=np.array([2]),
        transition_ids=np.array([[k, l_id]]),
        emission_direction=np.stack((-ray, ray), axis=1),
    )
    monkeypatch.setattr(r, "_sample", lambda *args: event)
    monkeypatch.setattr(np, "asnumpy", np.asarray, raising=False)
    code = PHOTON_CHANNEL_ORDER.index("photoelectric")
    point = np.zeros_like(ray)
    wave, groups = r._children(
        np, point, keys, energy, ray, np.array([code]), np.array([0]), {"Ge": (table, None)}
    )
    np.testing.assert_array_equal(wave[3], histories.daughter_stream_key(keys, 1))
    np.testing.assert_array_equal(wave[1], -ray)
    # Force the fluorescent daughter through vacuum to a facing aperture.
    # The Ge K line belongs in the 5–15 keV bin, below the 30 keV source.
    aperture = histories.PhotonAperture((-1e7, 0, 0), (0, 1, 0), (0, 0, -1), 1e6, 1e6)
    empty = np.zeros((1, 1))
    monkeypatch.setattr(r, "assembly_intervals", lambda *args, **kw: (empty, empty, [0]))
    monkeypatch.setattr(r, "_draws", lambda *args: np.full((1, 2), 0.5))
    knots = {"Ge": r._tables(np, 0, "Ge")[0]}
    *_, record = r._flight(np, None, wave, [(("Ge", 0.04),)], knots, aperture.region())
    tape = [
        (keys, np.zeros((1, 9)), groups),
        (wave[3], record, []),
    ]
    source = point, ray, energy, keys, np.zeros(1)
    capped = r._finish(np, source, tape[:1], generations=1)
    np.testing.assert_array_equal(capped.ledger["unresolved_eV"], [table["energy"][k]])
    assert not capped.ledger["complete"].any()
    np.testing.assert_allclose(histories.ledger_residual_eV(capped.ledger), 0, atol=3e-8)
    with pytest.raises(RuntimeError, match="missing resident"):
        r._finish(np, source, tape[:1])
    result = r._finish(np, source, tape)
    np.testing.assert_array_equal(result.exits["energy_eV"], [table["energy"][k]])
    np.testing.assert_array_equal(result.exits["time_ang"], [1e7])
    np.testing.assert_array_equal(
        histories.detected_spectrum(result, [1000, 5000, 15000, 25000, 31000], 1),
        [0, 1 / 10000, 0, 0],
    )
    np.testing.assert_array_equal(
        result.charged["key"], histories.daughter_stream_key(keys, [0, 2])
    )
    assert result.charged["channel"][1] == histories.RELAXATION_CHANNEL
    np.testing.assert_allclose(histories.ledger_residual_eV(result.ledger), 0, atol=1e-12 * 30000)


def test_resident_optical_and_constituent_ties():
    """Two one-Å visits each transmit half the beam, separated by vacuum."""
    from pyrite.montecarlo.transport._resident_queue import _interactions

    # Synthetic constant cross sections in Å². The second visit has equal
    # partial rates in distinct channels on either side of the CDF midpoint.
    grid = np.array([1000.0, 100000.0])
    zero = (grid, np.zeros(2))
    active = (grid, np.full(2, np.log(2.0)))
    knots = {"A": [active, zero, zero], "B": [zero, zero, active]}
    volumes = [(("A", 1.0),), (("A", 0.5), ("B", 0.5))]
    draws = np.array([[0, 0], [0.5, 0.25], [0.5, 0.5], [0.75, 0.25]])
    # Supply the later interval first to test owner remapping after sorting.
    lo = np.tile([5.0, 1.0], (4, 1))
    distance, layer, channel, element = _interactions(
        np, lo, lo + 1, [1, 0], np.full(4, 30000.0), draws, volumes, knots
    )
    np.testing.assert_array_equal(distance, [1, 5, 5, np.inf])
    np.testing.assert_array_equal(layer, [0, 1, 1, -1])
    np.testing.assert_array_equal(channel, [0, 0, 2, -1])
    np.testing.assert_array_equal(element, [0, 0, 1, -1])


@pytest.mark.parametrize(
    ("column", "perturbation"), [("direction", 1e-7), ("energy_eV", 1e-6), ("weight", 1e-9)]
)
def test_stack_parity_rejects_small_errors(column, perturbation):
    """A spatial absolute tolerance in Å is unsuitable for other quantities."""
    from types import SimpleNamespace

    from checks.photon_cuda.benchmark import _compare_histories

    def sample(delta):
        return SimpleNamespace(
            exits={column: np.array([1.0 + delta])}, charged={}, interactions={}, ledger={}
        )

    with pytest.raises(AssertionError, match=f"exits.{column}"):
        _compare_histories(sample(0), sample(perturbation), stack_energy_eV=30000)
