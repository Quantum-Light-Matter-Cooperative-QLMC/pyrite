"""One host-fed upload per block, ordered before the existing lane fence (#2013)."""

from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from pyrite._backend import BACKEND, REAL, _to_cpu
from pyrite._device_constants import case_constants_scope
from pyrite.montecarlo.spectrum._brem_block_setup import prepare_brem_rows
from pyrite.montecarlo.spectrum.cxr import (
    _cutoff_clip,
    _kernels,
    _packed_rows,
    _position_twins,
    _setup,
)
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger
from pyrite.montecarlo.transport._scorer_host_claims import ScorerHostClaims
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def _rows():
    return dict(
        r_mid=np.arange(24.0).reshape(8, 3)[::2] + 1e7 + 0.125,
        t_ang=np.array([0.0, -0.0, 2.0**-149, 1.0 + 2.0**-24]),
        E_keV=np.array([5.0, 6.0, 8.0, 10.0]),
        L_ang=np.arange(1.0, 5.0),
        layer=np.zeros(4, dtype=np.int16),
        elec_id=np.array([5, 5, 6, 6], dtype=np.int64),
        flight_id=np.array([0, 0, 0, 1], dtype=np.int64),
        substep_id=np.array([0, 1, 0, 0], dtype=np.int8),
        Ne=2,
    )


def _fake(allocations, transfers):
    stream = object()

    class Storage(np.ndarray):
        def set(self, src, *, stream):
            transfers.append(stream)
            np.copyto(self, src)

    def allocate(n):
        a = np.empty(n, dtype=np.uint8)
        allocations.append(ref(a))
        return a

    return SimpleNamespace(
        cuda=SimpleNamespace(alloc_pinned_memory=allocate, get_current_stream=lambda: stream),
        empty=lambda n, dtype: np.empty(n, dtype).view(Storage),
        uint8=np.uint8,
    )


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_one_upload_preserves_cast_twin_and_credit_until_successful_drain(monkeypatch, real):
    allocations, transfers = [], []
    xp = _fake(allocations, transfers)
    monkeypatch.setattr(_kernels, "xp", xp)
    for module in (_position_twins, _kernels):
        monkeypatch.setattr(module, "REAL", real)
    # No round trip of the host substep column.
    monkeypatch.setattr(_position_twins, "_to_cpu", lambda _: pytest.fail("unneeded D2H"))
    rows = _rows()
    ledger = HostReservationLedger(4096, 2048, headroom=lambda: 4096)
    scorer = ScorerHostClaims(ledger.scorer)
    with scorer.activate(), case_constants_scope():
        actual = _kernels._segments_on_device(rows)
    assert transfers == [xp.cuda.get_current_stream()]
    assert len(allocations) == 1
    assert ledger.snapshot().claimed_bytes == allocations[0]().size
    for key in _kernels._SEG_ARRAYS:
        if key in rows:
            row = rows[key]
            expected = row.astype(real if row.dtype.kind == "f" else row.dtype)
            assert actual[key].dtype == expected.dtype
            assert actual[key].shape == expected.shape
            assert actual[key].tobytes() == expected.tobytes()
            assert actual[key].ctypes.data % 16 == 0
    if real is np.float32:
        for twin, key in _position_twins.F64_TWINS.items():
            assert actual[twin].tobytes() == rows[key].tobytes()
            assert not np.shares_memory(actual[twin], actual[key])
    else:
        assert "r_mid_f64" not in actual
    assert not _packed_rows.single_row_flights(actual)
    assert _packed_rows.keep_all(actual, 5.0, 7)
    assert not _packed_rows.keep_all(actual, 5.0, 6)
    assert not _packed_rows.keep_all(actual, 5.01, None)
    assert not _packed_rows.keep_all({**actual, "E_keV": np.zeros(4)}, 5.0, None)
    assert not _packed_rows.keep_all({**actual, "elec_id": np.arange(10, 14)}, 5.0, 7)

    def fail():
        raise RuntimeError("drain failed")

    with pytest.raises(RuntimeError, match="drain failed"):
        scorer.finish(fail)
    assert allocations[0]() is not None and ledger.snapshot().claimed_bytes
    scorer.finish(lambda: None)
    assert allocations[0]() is None
    ledger.close()


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_transport_aliases_are_packed_once_in_either_order(real):
    rows = _rows()
    rows.update(E_start_keV=rows["E_keV"], t_start_ang=rows["t_ang"], electron_id=rows["elec_id"])
    keys = ("E_start_keV", "E_keV", "t_ang", "t_start_ang", "electron_id", "elec_id")
    # Each field occupies a multiple of 16 bytes. Packing all six separately
    # would push the allocation into the next power-of-two bin.
    size = 4 * (2 * np.dtype(real).itemsize + 8)
    transfers = []
    xp = _fake([], transfers)
    ledger = HostReservationLedger(4096, 2048, headroom=lambda: 4096)
    scorer = ScorerHostClaims(ledger.scorer)
    with scorer.activate():
        assert _packed_rows.pack_rows(rows, keys, xp, real)
    assert transfers == [xp.cuda.get_current_stream()]
    assert ledger.snapshot().claimed_bytes == 1 << (size - 1).bit_length()
    assert rows["E_start_keV"] is rows["E_keV"]
    assert rows["t_start_ang"] is rows["t_ang"]
    assert rows["electron_id"] is rows["elec_id"]
    assert _packed_rows.keep_all(rows, 5.0, 7)
    scorer.finish(lambda: None)
    ledger.close()


def test_distinct_columns_and_unstaged_names_are_never_aliased():
    rows = _rows()
    rows.update(
        E_start_keV=rows["E_keV"].copy(),
        t_start_ang=rows["t_ang"][::-1],
        electron_id=rows["elec_id"],
    )
    original = rows["elec_id"]
    keys = ("E_keV", "E_start_keV", "t_ang", "t_start_ang", "electron_id")
    ledger = HostReservationLedger(4096, 2048, headroom=lambda: 4096)
    scorer = ScorerHostClaims(ledger.scorer)
    with scorer.activate():
        assert _packed_rows.pack_rows(rows, keys, _fake([], []), np.float32)
    assert not np.shares_memory(rows["E_start_keV"], rows["E_keV"])
    assert not np.shares_memory(rows["t_start_ang"], rows["t_ang"])
    np.testing.assert_array_equal(rows["t_start_ang"], rows["t_ang"][::-1])
    assert rows["elec_id"] is original
    assert not np.shares_memory(rows["electron_id"], original)
    scorer.finish(lambda: None)
    ledger.close()


def test_packed_singleton_proof_avoids_gathers_and_expires_on_reindex(monkeypatch):
    rows = _rows()
    rows["flight_id"][1] = 1
    xp = _fake([], [])
    ledger = HostReservationLedger(4096, 2048, headroom=lambda: 4096)
    scorer = ScorerHostClaims(ledger.scorer)
    with scorer.activate():
        assert _packed_rows.pack_rows(rows, _kernels._SEG_ARRAYS, xp, np.float32)
    monkeypatch.setattr(_setup, "xp", xp)
    monkeypatch.setattr(_cutoff_clip, "xp", xp)
    assert _setup._flight_groups(rows) == (False, None)
    selected = _cutoff_clip._select_cutoff_rows(rows, 5.0, 7)
    assert selected is not rows and selected["E_keV"] is rows["E_keV"]
    _, indices, lengths, energies = prepare_brem_rows(rows, 7, xp=np, real=np.float32)
    np.testing.assert_array_equal(indices, np.arange(4))
    assert np.shares_memory(lengths, rows["L_ang"])
    assert np.shares_memory(energies, rows["E_keV"])
    _, prefix, _, _ = prepare_brem_rows(rows, 6, xp=np, real=np.float32)
    np.testing.assert_array_equal(prefix, [0, 1])
    assert not _packed_rows.single_row_flights({**rows, "flight_id": np.zeros(4)})
    assert not _packed_rows.single_row_flights({**rows, "track_id": np.zeros(4)})
    scorer.finish(lambda: None)
    ledger.close()


def test_packet_is_bounded_and_charged_before_allocation(monkeypatch):
    allocations, transfers = [], []
    xp = _fake(allocations, transfers)
    ledger = HostReservationLedger(100, 20, headroom=lambda: 100)
    scorer = ScorerHostClaims(ledger.scorer)
    with scorer.activate():
        with pytest.raises(HostMemoryResourceError, match="packed segment"):
            _packed_rows.pack_rows(_rows(), _kernels._SEG_ARRAYS, xp, np.float32)
        monkeypatch.setattr(_packed_rows, "_PACK_LIMIT", 32)
        assert not _packed_rows.pack_rows(_rows(), _kernels._SEG_ARRAYS, xp, np.float32)
    scorer.finish(lambda: None)
    ledger.close()
    assert not allocations and not transfers


@pytest.mark.hardware
@pytest.mark.skipif(BACKEND.name != "cuda", reason="requires CUDA scoring")
def test_packed_upload_on_a_nonblocking_stream():
    cp = BACKEND.xp
    ledger = HostReservationLedger(2**20, 2**19, headroom=lambda: 2**20)
    scorer = ScorerHostClaims(ledger.scorer)
    stream = cp.cuda.Stream(non_blocking=True)
    rows = _rows()
    rows.update(E_start_keV=rows["E_keV"], t_start_ang=rows["t_ang"], electron_id=rows["elec_id"])
    with stream, case_constants_scope(), scorer.activate():
        actual = _kernels._segments_on_device(rows)
        assert "_packed_row_facts" in actual
        assert actual["E_keV"] is actual["E_start_keV"]
        assert actual["t_ang"] is actual["t_start_ang"]
        assert actual["elec_id"] is actual["electron_id"]
        consume = actual["E_start_keV"] + REAL(1)
    scorer.finish(stream.synchronize)
    ledger.close()
    np.testing.assert_array_equal(_to_cpu(consume), rows["E_keV"] + 1)
    for key in ("r_mid", "t_ang", "E_keV", "elec_id", "layer"):
        expected = rows[key].astype(REAL) if rows[key].dtype.kind == "f" else rows[key]
        assert _to_cpu(actual[key]).tobytes() == expected.tobytes()
