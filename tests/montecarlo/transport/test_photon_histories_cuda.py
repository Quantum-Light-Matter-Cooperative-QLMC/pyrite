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
        "sample_photoelectric",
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
