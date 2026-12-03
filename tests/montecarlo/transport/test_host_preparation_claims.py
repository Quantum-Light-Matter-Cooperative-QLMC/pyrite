"""Reservation accounting for point-beam input, keys and prepared layer tables."""

import gc

import numpy as np
import pytest

from pyrite.montecarlo.transport import batching, beam_entry, host_memory, kinematics, stopping
from pyrite.montecarlo.transport._host_array_claims import (
    claimed_host_array,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)


@pytest.mark.parametrize("seed,start,count", [(0, 0, 0), (3, 0, 32), (2**64 - 1, 17, 91)])
def test_reserved_stream_keys_match_legacy(seed, start, count):
    expected = kinematics.stream_keys(seed, count, start=start)
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(16 * count, "keys")
    with transport_reservation_scope(token):
        actual = kinematics.stream_keys(seed, count, start=start)
        assert np.array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        assert ledger.snapshot().claimed_bytes == 8 * count
        assert ledger.snapshot().peak_claimed_bytes == 16 * count
        del actual
    token.release()
    ledger.close()


def test_known_size_claim_refuses_before_factory():
    ledger = HostReservationLedger(64, 0, headroom=lambda: 64)
    token = ledger.reserve(8, "input")
    called = []

    def allocate():
        called.append(True)
        return np.empty(2)

    with transport_reservation_scope(token):
        with pytest.raises(host_memory.HostMemoryResourceError, match="input array"):
            claimed_host_array(2, float, "input array", allocate)
    assert not called
    token.release()
    ledger.close()


def test_point_beam_arrays_preserve_values_and_lifetimes():
    n = 8
    direction = np.array([0.5, 0.0, np.sqrt(0.75)])
    expected = beam_entry.primary_directions(direction, None, n)
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(2048, "beam")
    with transport_reservation_scope(token):
        actual = beam_entry.primary_directions(direction, None, n)
        energies = beam_entry.initial_energies_keV(30.0, n, 0, None)
        assert np.array_equal(actual, expected)
        assert np.array_equal(energies, np.full(n, 30.0))
        assert ledger.snapshot().claimed_bytes == actual.nbytes + energies.nbytes
        view = actual[:1]
        del actual, energies
        assert ledger.snapshot().claimed_bytes == expected.nbytes
        del view
    token.release()
    ledger.close()


def test_unqualified_energy_spread_refused_only_in_reservation_scope():
    assert beam_entry.initial_energies_keV(30.0, 8, 1, 0.01).shape == (8,)
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(2048, "beam")
    with transport_reservation_scope(token):
        with pytest.raises(ReservationInvariantError, match="beam energy spread"):
            beam_entry.initial_energies_keV(30.0, 8, 1, 0.01)
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_packed_layer_tables_are_owned_and_charged():
    ragged = [np.array([1.0, 2.0]), np.array([3.0])]
    args = (ragged,) * 11
    expected = batching.pack_layer_tables(*args)
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(2048, "layer tables")
    with transport_reservation_scope(token):
        actual = batching.pack_layer_tables(*args)
        for a, b in zip(actual, expected, strict=True):
            assert np.array_equal(a, b) and a.dtype == b.dtype
        report = ledger.snapshot()
        assert report.claimed_bytes == sum(a.nbytes for a in actual)
        assert report.claims_by_phase == {"packed transport layer tables": 1}
        # The loop's last array remains alive even after dropping the tuple.
        del actual, a
    gc.collect()
    token.release()
    ledger.close()


def test_packed_sbethe_refuses_over_budget_and_charges_retained_arrays(monkeypatch):
    tables = [(np.array([1.0, 2.0]), np.array([-3.0, -4.0]))]
    expected = (np.array([2], dtype=np.int32), np.array([[1.0, 2.0]]), np.array([[-3.0, -4.0]]))
    size = sum(array.nbytes for array in expected)
    ledger = HostReservationLedger(2 * size, 0, headroom=lambda: 2 * size)
    undersized = ledger.reserve(size - 1, "stopping table")

    def forbidden(*args, **kwargs):
        pytest.fail("packing allocated before admitting the complete table group")

    with monkeypatch.context() as patch:
        patch.setattr(stopping.np, "zeros", forbidden)
        patch.setattr(stopping.np, "asarray", forbidden)
        with transport_reservation_scope(undersized):
            with pytest.raises(host_memory.HostMemoryResourceError, match="packed SBETHE"):
                stopping.pack_sbethe_stopping_tables(tables, 1)
    assert ledger.snapshot().claimed_bytes == 0
    undersized.release()

    token = ledger.reserve(size, "stopping table")
    with transport_reservation_scope(token):
        enabled, *arrays = stopping.pack_sbethe_stopping_tables(tables, 1)
        assert enabled
        for actual, reference in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True)
        assert ledger.snapshot().claimed_bytes == size
        view = arrays[1][0]
        del arrays, actual
        assert ledger.snapshot().claimed_bytes == size
        del view
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()
