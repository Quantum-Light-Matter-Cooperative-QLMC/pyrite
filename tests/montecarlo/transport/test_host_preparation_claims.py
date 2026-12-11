"""Reservation accounting for analytic beam input, keys and prepared layer tables."""

import gc
import weakref
from dataclasses import asdict

import numpy as np
import pytest

from pyrite.montecarlo.bunch_front import BunchFrontTilt
from pyrite.montecarlo.transport import batching, beam_entry, host_memory, kinematics, stopping
from pyrite.montecarlo.transport._host_array_claims import (
    claimed_host_array,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger
from pyrite.montecarlo.transverse import TransverseDistribution, resolve_transverse_distribution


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


def test_reserved_energy_spread_matches_population_slice_and_admits_scratch(monkeypatch):
    expected = beam_entry.initial_energies_keV(30.0, 17, 1, 0.01)[9:]
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(2048, "beam")
    with transport_reservation_scope(token):
        actual = beam_entry.initial_energies_keV(30.0, 8, 1, 0.01, start=9)
        np.testing.assert_array_equal(actual, expected)
        assert token.claimed_bytes == actual.nbytes
        del actual
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    too_small = ledger.reserve(expected.nbytes, "output only")
    monkeypatch.setattr(beam_entry, "counter_normals", lambda *a, **kw: pytest.fail("sampled"))
    with transport_reservation_scope(too_small):
        with pytest.raises(host_memory.HostMemoryResourceError, match="beam energy spread"):
            beam_entry.initial_energies_keV(30.0, 8, 1, 0.01)
    too_small.release()
    ledger.close()


@pytest.mark.parametrize("twiss", [False, True])
def test_reserved_analytic_beam_matches_unreserved_and_charges_owners(twiss):
    beam = {"beam_fwhm_mm": 0.1, "beam_fwhm_y_mm": 0.3, "bunch_front_tilt": BunchFrontTilt(10)}
    if twiss:
        distribution = TransverseDistribution(
            normalized_emittance_x_mm_mrad=1.0, beta_twiss_x_m=0.5, alpha_twiss_x=-0.8
        )
        beam = {
            "transverse_distribution": asdict(
                resolve_transverse_distribution(distribution, energy_keV=30.0)
            )
        }

    def sample():
        return beam_entry.sample_primary_entry(
            30.0, 17, 11, tilt_polar_rad=0.3, tilt_azim_rad=0.1, **beam
        )

    expected = sample()
    ledger = HostReservationLedger(8192, 0, headroom=lambda: 8192)
    token = ledger.reserve(8192, "beam")
    with transport_reservation_scope(token):
        result = sample()
        np.testing.assert_array_equal(result[0], expected[0])
        np.testing.assert_array_equal(result[1], expected[1])
        np.testing.assert_array_equal(result[4], expected[4])
        # Positions, directions, energy and arrival times survive the sampling scratch.
        assert token.claimed_bytes == sum(result[i].nbytes for i in (0, 1, 2, 4))
        del result
    token.release()
    ledger.close()


def test_failed_spot_projection_drops_scratch_while_traceback_is_held(monkeypatch):
    draws = []

    def fail(offsets, *_):
        draws.append(weakref.ref(offsets))
        raise ValueError("projection failed")

    monkeypatch.setattr(beam_entry, "project_beam_entry", fail)
    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(2048, "beam")
    with transport_reservation_scope(token), pytest.raises(ValueError, match="projection") as error:
        beam_entry.sample_primary_entry(30.0, 8, 11, beam_fwhm_mm=0.1)
    assert draws[0]() is None
    # Only the position output survives in the traceback, still charged.
    assert token.claimed_bytes == 8 * 3 * np.dtype(float).itemsize
    del error
    gc.collect()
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
