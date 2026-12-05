"""Bit-exact parity of the Rust stopping kernels on padded transport tables."""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import stopping, straggling
from pyrite.montecarlo.transport.batching import pack_layer_tables
from tests.helpers.native_parity import assert_same_bits

COMPOSITIONS = (
    [("C", 0.1133)],
    [("Si", 0.02656), ("O", 0.05312)],
    [("W", 0.06306)],
)


@pytest.fixture(scope="module")
def element_tables():
    zs, js, ks, coeffs, crossovers = zip(
        *(straggling.urban_element_table(composition) for composition in COMPOSITIONS), strict=True
    )
    unused = [np.zeros_like(z) for z in zs]
    return pack_layer_tables(
        js,
        zs,
        ks,
        coeffs,
        crossovers,
        L_ncm3=unused,
        L_sr_rate_numer=unused,
        L_mott_numer=unused,
        L_mott_denom1=unused,
        L_mott_denom2=unused,
        L_sr_joy_numer=unused,
    )


@pytest.fixture(scope="module")
def sbethe_tables():
    nodes = [np.geomspace(lo, hi, n) for lo, hi, n in [(1, 100, 17), (2, 200, 25), (3, 300, 21)]]
    tables = [
        (np.log(energy), np.log(0.04 * energy**-0.8 * np.log(energy + 2.0))) for energy in nodes
    ]
    _, counts, log_energy, log_stopping = stopping.pack_sbethe_stopping_tables(tables, len(nodes))
    return nodes, counts, log_energy, log_stopping


@pytest.mark.parametrize("layer", range(len(COMPOSITIONS)))
def test_sbethe_packed_matches(sbethe_tables, layer):
    nodes, counts, log_energy, log_stopping = sbethe_tables
    row = nodes[layer]
    energies = np.concatenate(([row[0] / 2], row, np.geomspace(row[0], row[-1], 97), [row[-1] * 2]))
    count = counts[layer]
    want = [
        stopping._dEds_sbethe_packed_scalar(log_energy, log_stopping, layer, count, e)
        for e in energies
    ]
    assert_same_bits(
        _native.stopping_sbethe_packed(log_energy, log_stopping, layer, count, energies), want
    )


@pytest.mark.parametrize("layer", np.arange(len(COMPOSITIONS), dtype=np.int64))
def test_compound_stopping_packed_matches(element_tables, layer):
    js, _, ks, coeffs, crossovers, *_, counts = element_tables
    count = counts[layer]
    edges = crossovers[layer, :count]
    energies = np.concatenate((np.geomspace(0.012, 2_000.0, 401), np.nextafter(edges, 0.0), edges))
    deltas = np.array([0.0, 0.25, 0.4])
    delta = deltas[layer]

    want_bethe = [
        stopping._dEds_bs_packed_scalar(js, coeffs, deltas, layer, count, e) for e in energies
    ]
    assert_same_bits(
        _native.stopping_bethe_packed(js, coeffs, deltas, layer, count, energies), want_bethe
    )
    want_spliced = [
        stopping._dEds_spliced_packed_scalar(js, ks, coeffs, crossovers, delta, layer, count, e)
        for e in energies
    ]
    assert_same_bits(
        _native.stopping_spliced_packed(js, ks, coeffs, crossovers, delta, layer, count, energies),
        want_spliced,
    )


@pytest.mark.parametrize("layer,count", [(-1, 1), (2**100, 1), (3, 1), (0, -1), (0, 100)])
def test_bad_row_or_count_raises_even_without_energies(element_tables, sbethe_tables, layer, count):
    energy = np.empty(0)
    js, _, ks, coeffs, crossovers, *_ = element_tables
    _, _, log_energy, log_stopping = sbethe_tables
    with pytest.raises(ValueError):
        _native.stopping_sbethe_packed(log_energy, log_stopping, layer, count, energy)
    with pytest.raises(ValueError):
        _native.stopping_bethe_packed(js, coeffs, np.zeros(3), layer, count, energy)
    with pytest.raises(ValueError):
        _native.stopping_spliced_packed(js, ks, coeffs, crossovers, 0.0, layer, count, energy)


def test_sbethe_rejects_zero_count_and_fortran_order(sbethe_tables):
    _, counts, log_energy, log_stopping = sbethe_tables
    energies = np.array([10.0])
    with pytest.raises(ValueError):
        _native.stopping_sbethe_packed(log_energy, log_stopping, 0, 0, energies)
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.stopping_sbethe_packed(
            np.asfortranarray(log_energy), log_stopping, 0, counts[0], energies
        )


def test_packed_tables_reject_fortran_order(element_tables):
    js, _, ks, coeffs, crossovers, *_, counts = element_tables
    deltas = np.zeros(3)
    energies = np.array([10.0])
    with pytest.raises(ValueError, match="j_kev.*C-contiguous"):
        _native.stopping_bethe_packed(np.asfortranarray(js), coeffs, deltas, 0, counts[0], energies)
    with pytest.raises(ValueError, match="k.*C-contiguous"):
        _native.stopping_spliced_packed(
            js, np.asfortranarray(ks), coeffs, crossovers, 0.0, 0, counts[0], energies
        )
