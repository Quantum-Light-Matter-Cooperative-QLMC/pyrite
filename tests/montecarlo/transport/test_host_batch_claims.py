"""Allocation claims for replay bookkeeping and final host output arrays."""

import gc
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.transport import batching, host_memory
from pyrite.montecarlo.transport._host_array_claims import (
    copy_host_array,
    gather_host_vector,
    midpoint_host_energy,
    transport_reservation_scope,
    zero_host_vector,
)
from pyrite.montecarlo.transport._host_batch import _AccountedThreadCore
from pyrite.montecarlo.transport._host_compaction import warm_host_compaction
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport.cores import EXIT_TRANSMITTED


@pytest.fixture
def ledger():
    return HostReservationLedger(100_000, 0, headroom=lambda: 100_000)


def test_replay_snapshot_tracks_all_base_storage(ledger):
    token = ledger.reserve(256, "replay")
    pos = np.arange(12, dtype=np.float64).reshape(4, 3)
    energy = np.arange(4, dtype=np.float64)
    with transport_reservation_scope(token):
        snapshot = batching._batch_replay_snapshot(np, pos, energy)
        size = pos.nbytes + energy.nbytes
        assert ledger.snapshot().claimed_bytes == size
        assert not np.shares_memory(snapshot[0], pos)
        retained = tuple(a[:1] for a in snapshot)
        del snapshot
        pos.fill(-1)
        assert np.array_equal(retained[0], [[0, 1, 2]])
        assert ledger.snapshot().claimed_bytes == size
        del retained
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_status_vectors_overlap_during_retry(ledger):
    token = ledger.reserve(100, "status")
    with transport_reservation_scope(token):
        first = batching._batch_status_vectors(np, 4)
        second = batching._batch_status_vectors(np, 2)
        assert ledger.snapshot().claimed_bytes == 54
        assert all(not a.any() for a in first + second)
        assert first[0].dtype == np.int64 and first[1].dtype == np.int8
        del first
        assert ledger.snapshot().claimed_bytes == 18
        del second
    token.release()
    ledger.close()


def test_compaction_mask_axis_peak_and_mask_lifetime(ledger):
    cap = 5
    counts = np.array([0, 2, 5], dtype=np.int64)
    token = ledger.reserve(100, "compaction")
    with transport_reservation_scope(token):
        mask = batching._batch_compaction_mask(np, cap, counts)
        assert np.array_equal(mask, np.arange(cap)[None, :] < counts[:, None])
        assert ledger.snapshot().claimed_bytes == 15
        assert ledger.snapshot().peak_claimed_bytes == 15 + cap * np.dtype(np.intp).itemsize
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        token.release()
    del mask
    token.release()
    ledger.close()


def test_mask_refuses_before_broadcast_allocation(ledger):
    cap = 5
    counts = np.array([1, 2, 5], dtype=np.int64)
    token = ledger.reserve(cap * np.dtype(np.intp).itemsize + 14, "compaction")
    with transport_reservation_scope(token):
        with pytest.raises(host_memory.HostMemoryResourceError, match="compaction mask") as error:
            batching._batch_compaction_mask(np, cap, counts)
        assert error.value.required_bytes == 15
        # The axis is still owned by the failed frame.
        assert ledger.snapshot().claimed_bytes == cap * np.dtype(np.intp).itemsize
        del error
        gc.collect()
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_exit_counts_release_mask_after_reduction(ledger):
    codes = np.array([0, 1, 1, 2, 3], dtype=np.int8)
    token = ledger.reserve(5, "exit")
    with transport_reservation_scope(token):
        counts = batching._batch_exit_counts(np, codes)
        assert ledger.snapshot().claimed_bytes == 0
    assert counts == batching._batch_exit_counts(np, codes)
    report = ledger.snapshot()
    assert report.peak_claimed_bytes == codes.size
    assert report.claims_by_phase == {"transport exit count mask": 1}
    token.release()
    ledger.close()


def test_assembly_copy_gather_and_zeros_follow_payload(ledger):
    token = ledger.reserve(200, "assembly")
    original = np.array([0.25, 1.5, -0.5], dtype=np.float64)
    with transport_reservation_scope(token):
        copied = copy_host_array(original[::-1], "snapshot")
        gathered = gather_host_vector(original, np.array([2, 0, 2, 1]), "gather")
        zeros = zero_host_vector(3, "clock")
        empty = gather_host_vector(original, np.empty(0, dtype=np.int64), "empty")
        assert ledger.snapshot().claimed_bytes == 24 + 32 + 24
        assert np.array_equal(copied, original[::-1])
        assert not np.shares_memory(copied, original)
        assert np.array_equal(gathered, [-0.5, 0.25, -0.5, 1.5])
        assert not zeros.any() and empty.size == 0
        del empty, copied, zeros
    assert ledger.snapshot().claimed_bytes == 32
    del gathered
    token.release()
    ledger.close()


def test_midpoint_arithmetic_and_temporary_peak(ledger):
    start = np.array([30.0, 1e-100, -0.0, 7.125])
    end = np.array([29.99, 2e-100, -0.0, 2.25])
    token = ledger.reserve(2 * start.nbytes, "midpoint")
    with transport_reservation_scope(token):
        out = midpoint_host_energy(start, end)
        assert out.tobytes() == (0.5 * (start + end)).tobytes()
        assert ledger.snapshot().claimed_bytes == out.nbytes
        assert ledger.snapshot().peak_claimed_bytes == 2 * out.nbytes
    del out
    token.release()
    ledger.close()


def test_midpoint_output_refusal_holds_sum_until_traceback_dies(ledger):
    start = np.ones(4)
    token = ledger.reserve(63, "midpoint")
    with transport_reservation_scope(token):
        with pytest.raises(
            host_memory.HostMemoryResourceError, match="representative-energy output"
        ) as error:
            midpoint_host_energy(start, start)
        assert ledger.snapshot().claimed_bytes == 32
        del error
        gc.collect()
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_legacy_paths_do_not_claim_or_change_values(ledger):
    vals = np.arange(5, dtype=float)
    indices = np.array([4, 0, 2])
    assert np.array_equal(copy_host_array(vals, "copy"), vals)
    assert np.array_equal(gather_host_vector(vals, indices, "gather"), vals[indices])
    assert np.array_equal(midpoint_host_energy(vals, vals), vals)
    assert np.array_equal(zero_host_vector(5, "zeros"), np.zeros(5))
    assert np.array_equal(
        batching._batch_compaction_mask(np, 5, indices), np.arange(5)[None, :] < indices[:, None]
    )
    assert ledger.snapshot().peak_claimed_bytes == 0
    ledger.close()


def test_zero_vector_refuses_before_allocation(ledger, monkeypatch):
    token = ledger.reserve(15, "clock")

    def unexpected(*args, **kwargs):
        pytest.fail("allocation happened before admission")

    with transport_reservation_scope(token):
        with monkeypatch.context() as patch:
            patch.setattr(np, "zeros", unexpected)
            with pytest.raises(host_memory.HostMemoryResourceError, match="clock"):
                zero_host_vector(2, "clock")
    token.release()
    ledger.close()


def _replay_fixture():
    """Real batch loop, deterministic core requiring two rows per electron."""
    pos = np.zeros((3, 3))
    dirs = np.zeros((3, 3))
    energy = np.full(3, 30.0)
    clock = np.zeros(3)
    calls = []
    progress = []
    specs = {
        "dir": ((3,), np.float64),
        "mid": ((3,), np.float64),
        "length": ((), np.float64),
        "energy": ((), np.float64),
        "time": ((), np.float64),
        "id": ((), np.int64),
        "layer": ((), np.int16),
    }
    owner = host_memory.GrowingHostRows(specs)
    columns = tuple(owner.column(name) for name in specs)

    def core(launch, scratch, status, straggling):
        e, m, cap, _ = launch
        calls.append((e, m, cap))
        counts, exits = status
        pos[e : e + m] += 1  # must be restored on the first capacity replay
        counts.fill(2)
        exits.fill(EXIT_TRANSMITTED)
        if cap < 2:
            return
        for electron in range(m):
            rows = slice(electron * cap, electron * cap + 2)
            for j, column in enumerate(scratch[:7]):
                column[rows] = 10 * (e + electron) + j

    config = SimpleNamespace(
        seg_capacity=1,
        scratch_budget_bytes=10_000,
        capacity_headroom=1.0,
        max_batch=2,
        probe_electrons=0,
    )
    stats = batching._drive_per_electron_batches(
        core,
        (),
        np,
        3,
        6,
        0,
        np.arange(3, dtype=np.uint64),
        pos,
        dirs,
        energy,
        clock,
        np.empty(0),
        (),
        columns,
        lambda a: a,
        config,
        False,
        on_batch=lambda done, total: progress.append((done, total)),
    )
    assert calls == [(0, 2, 1), (0, 2, 2), (2, 1, 2)]
    assert progress == [(2, 3), (3, 3)]
    assert np.all(pos == 1)
    assert stats[:6] == (6, 0, 3, 0, 0, 0)
    return tuple(col[:6] for col in columns)


def test_real_batch_loop_replay_and_retained_output_accounting(ledger, monkeypatch):
    monkeypatch.setattr(host_memory, "host_headroom_bytes", lambda: 100_000)
    warm_host_compaction()
    reference = _replay_fixture()
    token = ledger.reserve(10_000, "batch driver")
    with transport_reservation_scope(token):
        payload = _replay_fixture()
        assert all(np.array_equal(a, b) for a, b in zip(reference, payload, strict=True))
        assert ledger.snapshot().claimed_bytes == 6 * batching._scratch_row_bytes()
        assert ledger.snapshot().peak_claimed_bytes > ledger.snapshot().claimed_bytes
        assert "transport compaction mask" not in ledger.snapshot().claims_by_phase
    del payload
    token.release()
    ledger.close()


@pytest.mark.parametrize(
    "refusal",
    [
        None,
        "per-electron host batch scratch",
        "native transport launch",
        "retained transport output grow/assembly",
    ],
)
def test_guarded_post_probe_replays_stock_width_after_claim_refusal(monkeypatch, refusal):
    available = 100_000
    ledger = HostReservationLedger(available, 0, headroom=lambda: available)
    peer = ledger.reserve(2_000, "pending peer")
    peer_claim = peer.claim(300, "held rows")
    token = ledger.reserve(30_000, "batch driver")
    monkeypatch.setattr(host_memory, "host_headroom_bytes", lambda: 100_000)
    warm_host_compaction()
    config = SimpleNamespace(
        seg_capacity=8,
        scratch_budget_bytes=50_000,
        capacity_headroom=1.25,
        max_batch=None,
        probe_electrons=2,
    )
    calls = []
    pos = np.zeros((8, 3))
    row_bytes = batching._scratch_row_bytes()
    phases = {
        "per-electron host batch scratch": 6 * 13 * row_bytes,
        "native transport launch": 6 * 76,
        "retained transport output grow/assembly": 88 * row_bytes,
    }
    refused = []
    claim = token.claim

    def claim_with_pressure(size, phase):
        nonlocal available
        if phase == "per-electron host batch scratch" and size == 6 * 10 * row_bytes:
            # The old probe allocation can outlive a failed scratch claim.
            probe_bytes = 2 * 8 * row_bytes if phase == refusal else 0
            assert token.claim_bytes_by_phase()[phase] == probe_bytes
        if phase == refusal and size == phases[phase] and not refused:
            refused.append(phase)
            available = peer.capacity_bytes + token.claimed_bytes + size - 1
            try:
                return claim(size, phase)
            finally:
                available = 100_000
        return claim(size, phase)

    monkeypatch.setattr(token, "claim", claim_with_pressure)

    def kernel(run, scratch, status, _straggling):
        e, m, cap, _ = run
        calls.append((e, m, cap))
        pos[e : e + m] += 1
        count = 8 if e == 0 else 12
        counts, exits = status
        counts.fill(count)
        exits.fill(EXIT_TRANSMITTED)
        if cap >= count:
            scratch[5][: m * count] = np.repeat(np.arange(e, e + m), count)
        return m * count

    with transport_reservation_scope(token):
        specs = {
            "dir": ((3,), np.float64),
            "mid": ((3,), np.float64),
            "length": ((), np.float64),
            "energy": ((), np.float64),
            "time": ((), np.float64),
            "id": ((), np.int64),
            "layer": ((), np.int16),
        }
        owner = host_memory.GrowingHostRows(specs)
        stats = batching._drive_per_electron_batches(
            _AccountedThreadCore(kernel, token, 0),
            (),
            np,
            8,
            128,
            0,
            np.arange(8, dtype=np.uint64),
            pos,
            np.zeros_like(pos),
            np.full(8, 30.0),
            np.zeros(8),
            np.empty(0),
            (),
            tuple(owner.column(name) for name in specs),
            lambda a: a,
            config,
            False,
            guarded_owner=owner,
        )
        assert stats[:6] == (88, 0, 8, 0, 0, 0)
        assert np.array_equal(owner.arrays["id"][:88], np.repeat(np.arange(8), [8] * 2 + [12] * 6))
        assert np.all(pos == 1)
        del owner

    expected = [(0, 2, 8)]
    if refusal in (None, "retained transport output grow/assembly"):
        expected.append((2, 6, 13))
    if refusal:
        expected += [(2, 6, 10), (2, 6, 15)]
    assert calls == expected
    assert refused == ([refusal] if refusal else [])
    assert token.claimed_bytes == 0
    assert peer.claimed_bytes == 300
    token.release()
    peer_claim.release()
    peer.release()
    ledger.close()


@pytest.mark.parametrize(
    "schema",
    [
        (False, False, False, None),
        (True, False, True, None),
        (True, True, True, False),
        (True, True, True, True),
    ],
)
@pytest.mark.parametrize("dense", [False, True], ids=["ragged", "dense"])
def test_reserved_compaction_fits_only_the_output_and_preserves_bytes(ledger, schema, dense):
    """Pair a borrowed batch with exactly enough credit for its persistent output."""
    warm_host_compaction()
    cap = 5
    counts = np.array([0, 2, 5, 1, 0], dtype=np.int64)
    total = int(counts.sum())
    rows = batching._alloc_batch_scratch(np, counts.size, cap, *schema)
    if not schema[0]:
        rows = rows[:7]
    rng = np.random.default_rng(2013)
    for row in rows:
        # Include arbitrary integer, floating point and NaN payload bits.
        raw = row.view(np.uint8)
        raw[:] = rng.integers(256, size=raw.shape, dtype=np.uint8)
    keep = (np.arange(cap) < counts[:, None]).ravel()
    if dense:
        keep = np.arange(keep.size) < total
    expected = [a[keep] if a.size else a for a in rows]
    size = sum(a.nbytes for a in expected)
    token = ledger.reserve(size, "compact")
    with transport_reservation_scope(token):
        specs = {str(i): (a.shape[1:], a.dtype) for i, a in enumerate(rows) if a.size}
        owner = host_memory.GrowingHostRows(specs)
        out = tuple(owner.column(str(i)) if a.size else a for i, a in enumerate(rows))
        batching._finish_batch_rows(
            np, cap, counts, rows, schema[0], None, out, 0, total, None, total if dense else None
        )
        assert token.claimed_bytes == size
        # A zero-output batch must not grow the destination or touch prior rows.
        batching._finish_batch_rows(np, cap, counts * 0, rows, schema[0], None, out, total, 0, None)
        for column, reference in zip(out, expected, strict=True):
            assert column[:total].tobytes() == reference.tobytes()
        view = out[0][:1]
        del out, owner, column
        assert token.claimed_bytes == size
    del view
    token.release()
    ledger.close()


def test_reserved_compaction_refuses_growth_before_overwriting_existing_rows(ledger):
    count = np.array([1], dtype=np.int64)
    rows = batching._alloc_batch_scratch(np, 1, 1, False, False, False)[:7]
    size = sum(a.nbytes for a in rows)
    token = ledger.reserve(3 * size - 1, "compact")
    with transport_reservation_scope(token):
        specs = {str(i): (a.shape[1:], a.dtype) for i, a in enumerate(rows)}
        owner = host_memory.GrowingHostRows(specs)
        out = tuple(owner.column(key) for key in specs)
        owner.reserve(1)
        for array in owner.arrays.values():
            array.fill(17)
        with pytest.raises(host_memory.HostMemoryResourceError, match="output grow"):
            batching._finish_batch_rows(np, 1, count, rows, False, None, out, 1, 1, None)
        gc.collect()
        assert token.claimed_bytes == size
        assert all(np.all(a == 17) for a in owner.arrays.values())
        del out, owner, array
    token.release()
    ledger.close()


def test_ferrite_owned_column_claims_follow_last_reader(ledger):
    from pyrite.montecarlo.transport._ferrite_electron import _allocate_columns

    token = ledger.reserve(4096, "owned columns")
    with transport_reservation_scope(token):
        first = _allocate_columns(2, False)
        second = _allocate_columns(1, False)
        assert all(column.flags.owndata for column in first + second)
        first[5][:] = [0, 0]
        second[5][:] = [1]
        first_bytes = sum(column.nbytes for column in first)
        second_bytes = sum(column.nbytes for column in second)
        retained_input = first[0][:1]
        joined = batching._join_owned_host_columns([first, second])
        joined_bytes = first_bytes + second_bytes
        np.testing.assert_array_equal(joined[5], [0, 0, 1])
        assert ledger.snapshot().claimed_bytes == first_bytes + second_bytes + joined_bytes
        retained_output = joined[5][1:]
        del first, second, joined
    assert ledger.snapshot().claimed_bytes == first_bytes + joined_bytes
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        token.release()
    del retained_input
    assert ledger.snapshot().claimed_bytes == joined_bytes
    np.testing.assert_array_equal(retained_output, [0, 1])
    del retained_output
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


@pytest.mark.parametrize("short_budget", [False, True])
def test_native_launch_claim_is_launch_sized_and_retires_after_failure(ledger, short_budget):
    from pyrite._device_access import cpu_transport_worker_scope

    histories = 16
    layers = 2
    elastic_width = 3
    radiative_width = 4
    batch = 3
    size = 76 * batch + 8 * (layers + elastic_width + 2 * radiative_width)
    token = ledger.reserve(size + 16 - short_budget, "task")
    core_args = (
        (),
        (layers,),
        (),
        (np.empty((layers, elastic_width)),),
        (np.empty(histories, dtype=bool),),
    )
    radiative = (0, 0, 0, 0, np.empty((layers, radiative_width)))
    calls = []

    def kernel(launch):
        assert launch[1] == batch < histories
        assert token.claim_bytes_by_phase()["native transport launch"] == size
        calls.append(launch)
        if len(calls) == 2:
            raise MemoryError("injected native allocation failure")

    with cpu_transport_worker_scope(), transport_reservation_scope(token):
        run = batching._accounted_thread_core(kernel, core_args, (1,), radiative, None, False, None)
        with token.temporary(16, "live replay scratch"):
            if not short_budget:
                run((0, batch, 1))
                assert token.claimed_bytes == 16
            with pytest.raises(
                host_memory.HostMemoryResourceError, match="native transport launch"
            ):
                run((0, batch, 2))
            assert token.claimed_bytes == 16
    assert len(calls) == (0 if short_budget else 2)
    token.release()
    ledger.close()
    report = ledger.snapshot()
    assert report.peak_claimed_bytes_by_phase.get("native transport launch", 0) == (
        0 if short_budget else size
    )
    assert report.claims_by_phase.get("native transport launch", 0) == len(calls)
