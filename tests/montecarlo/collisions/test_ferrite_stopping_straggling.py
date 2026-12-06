"""Qualification fixtures adapted from Ferrite 061da137324ce077e2d108e1075ac501777c3e58."""

from functools import partial

import numpy as np
import pytest
from numba import njit

from pyrite.montecarlo.transport import stopping, straggling
from pyrite.montecarlo.transport.kinematics import stream_keys

COMPOSITIONS = (
    [("C", 0.1133)],
    [("Si", 0.02656), ("O", 0.05312)],
    [("W", 0.06306)],
)
RATE_RTOL = 64 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("_pyrite_ferrite")


@njit
def sbethe_batch(log_energy, log_stopping, layer, count, energies):
    result = np.empty_like(energies)
    for i, energy in enumerate(energies):
        result[i] = stopping._dEds_sbethe_packed_scalar(
            log_energy, log_stopping, layer, count, energy
        )
    return result


@njit
def spliced_batch(j, k, coeff, crossover, delta, layer, count, energies):
    result = np.empty_like(energies)
    for i, energy in enumerate(energies):
        result[i] = stopping._dEds_spliced_packed_scalar(
            j, k, coeff, crossover, delta, layer, count, energy
        )
    return result


@njit
def urban_batch(z, j, k, coeff, crossover, delta, energies, steps, keys, counters, scale):
    losses = np.empty_like(energies)
    advanced = np.empty_like(counters)
    for i, energy in enumerate(energies):
        losses[i], advanced[i] = straggling._urban_sample_compound_keV(
            z, j, k, coeff, crossover, delta, energy, steps[i], keys[i], counters[i], scale
        )
    return losses, advanced


def stopping_inputs():
    grids = [np.geomspace(lo, hi, count) for lo, hi, count in [(1, 100, 17), (2, 200, 25)]]
    tables = [(np.log(grid), np.log(0.04 * grid**-0.8 * np.log(grid + 2.0))) for grid in grids]
    _, counts, log_energy, log_stopping = stopping.pack_sbethe_stopping_tables(tables, len(grids))
    return grids, log_energy, log_stopping, counts


def packed_materials():
    columns = zip(*(straggling.urban_element_table(comp)[1:] for comp in COMPOSITIONS), strict=True)
    return tuple(np.array([np.pad(row, (0, 2 - row.size)) for row in rows]) for rows in columns)


def urban_inputs(composition, count):
    table = straggling.urban_element_table(composition)
    rng = np.random.default_rng(341)
    energies = np.exp(rng.uniform(np.log(0.012), np.log(2000.0), count))
    steps = np.exp(rng.uniform(np.log(0.001), np.log(5000.0), count))
    energies[:3] = [0.012, 0.02, 30.0]
    steps[:3] = [-1.0, 0.0, 5000.0]
    keys = stream_keys(4242, count)
    counters = np.arange(count, dtype=np.uint64)
    counters[2] = np.iinfo(np.uint64).max - 1
    return (*table, 0.25, energies, steps, keys, counters, 0.8)


@pytest.mark.parametrize("layer", [0, 1])
def test_sbethe_stopping_matches_numba(native, layer):
    grids, log_energy, log_stopping, counts = stopping_inputs()
    nodes = grids[layer]
    energies = np.r_[nodes[0] / 2, nodes, np.geomspace(nodes[0], nodes[-1], 97), nodes[-1] * 2]
    args = log_energy, log_stopping, layer, counts[layer], energies
    np.testing.assert_allclose(
        native.stopping_sbethe_packed(*args), sbethe_batch(*args), rtol=RATE_RTOL, atol=0
    )


@pytest.mark.parametrize("layer", [0, 1])
def test_sbethe_history_hints_preserve_rates(native, layer):
    grids, log_energy, log_stopping, counts = stopping_inputs()
    nodes = grids[layer]
    energies = np.r_[nodes[::-1], nodes[[2, -2, 1, -3, 1]], nodes[0] / 2, nodes[-1] * 2]
    offsets = np.array([0, nodes.size, nodes.size, energies.size], dtype=np.uintp)
    args = log_energy, log_stopping, layer, counts[layer], energies
    hinted = native.stopping_sbethe_packed(*args, history_offsets=offsets)
    unhinted = native.stopping_sbethe_packed(*args)
    np.testing.assert_array_equal(hinted.view(np.uint64), unhinted.view(np.uint64))
    np.testing.assert_allclose(hinted, sbethe_batch(*args), rtol=RATE_RTOL, atol=0)


def test_sbethe_rejects_invalid_history_inputs(native):
    _, log_energy, log_stopping, counts = stopping_inputs()
    energies = np.array([3.0, 5.0])
    args = log_energy, log_stopping, 0, counts[0], energies
    for offsets in ([], [1, 2], [0, 1], [0, 2, 1, 2]):
        with pytest.raises(ValueError, match="history_offsets"):
            native.stopping_sbethe_packed(*args, history_offsets=np.array(offsets, dtype=np.uintp))

    call = partial(native.stopping_sbethe_packed, history_offsets=np.array([0], dtype=np.uintp))
    assert call(log_energy, log_stopping, 0, counts[0], np.empty(0)).size == 0
    log_energy[0, :2] = log_energy[0, :2][::-1]
    with pytest.raises(ValueError, match="ordered"):
        call(log_energy, log_stopping, 0, counts[0], np.empty(0))


@pytest.mark.parametrize("layer,count", [(0, 1), (1, 2), (2, 1)])
def test_spliced_stopping_matches_numba(native, layer, count):
    j, k, coeff, crossover = packed_materials()
    edges = crossover[layer, :count]
    energies = np.r_[np.geomspace(0.012, 2000.0, 401), np.nextafter(edges, 0.0), edges]
    args = j, k, coeff, crossover, 0.25, layer, count, energies
    np.testing.assert_allclose(
        native.stopping_spliced_packed(*args), spliced_batch(*args), rtol=RATE_RTOL, atol=0
    )


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_urban_loss_and_counter_match_numba(native, composition):
    args = urban_inputs(composition, 4096)
    loss, counter = native.urban_sample_compound_batch(*args)
    expected_loss, expected_counter = urban_batch(*args)
    np.testing.assert_allclose(loss, expected_loss, rtol=RATE_RTOL, atol=0)
    np.testing.assert_array_equal(counter, expected_counter)
    np.testing.assert_array_equal(loss == 0, expected_loss == 0)
    np.testing.assert_array_equal(counter[:2], args[-2][:2])
    replay_loss, replay_counter = native.urban_sample_compound_batch(*args)
    np.testing.assert_array_equal(replay_loss.view(np.uint64), loss.view(np.uint64))
    np.testing.assert_array_equal(replay_counter, counter)


def test_invalid_batch_inputs_are_rejected(native):
    _, log_energy, log_stopping, _ = stopping_inputs()
    call = partial(native.stopping_sbethe_packed, log_energy, log_stopping)
    empty = np.empty(0)
    for layer, count in [(2, 1), (0, 0), (0, 200)]:
        with pytest.raises(ValueError, match="count"):
            call(layer, count, empty)
    with pytest.raises(ValueError, match="contiguous"):
        call(0, 1, np.arange(6.0)[::2])

    args = list(urban_inputs(COMPOSITIONS[1], 32))
    args[-3] = args[-3][:-1]
    with pytest.raises(ValueError, match="flight columns"):
        native.urban_sample_compound_batch(*args)
