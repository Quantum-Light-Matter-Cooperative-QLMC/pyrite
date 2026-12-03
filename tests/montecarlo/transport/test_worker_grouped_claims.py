"""Fresh grouped worker admission and lifetime accounting (#1602)."""

import gc

import numpy as np
import pytest

from pyrite.montecarlo.transport import host_memory
from pyrite.montecarlo.transport._host_array_claims import (
    copy_host_arrays,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger


def test_snapshot_group_reads_once_and_retains_aliased_storage():
    reads = []
    available = 4096

    def headroom():
        reads.append(available)
        return available

    ledger = HostReservationLedger(4096, 0, headroom=headroom)
    token = ledger.reserve(512, "task")
    source = (np.arange(12.0).reshape(4, 3)[::-1], np.arange(4.0))
    size = sum(a.nbytes for a in source)
    with transport_reservation_scope(token):
        before = len(reads)
        copied = copy_host_arrays(source, "snapshots")
        assert len(reads) - before == 1
        assert all(a.tobytes() == b.tobytes() for a, b in zip(copied, source, strict=True))
        assert all(not np.shares_memory(a, b) for a, b in zip(copied, source, strict=True))
        alias = copied[0][:1]
        del copied
        assert token.claimed_bytes == size
        # A different group must sample again, not reuse the old headroom.
        available = size
        with pytest.raises(host_memory.HostMemoryResourceError, match="snapshots"):
            copy_host_arrays(source, "snapshots")
        assert len(reads) - before == 2
        del alias
    assert token.claimed_bytes == 0
    token.release()
    ledger.close()


def test_snapshot_group_partial_failure_retains_full_commitment():
    aliases = []

    class RetainedArray(np.ndarray):
        def copy(self, *args, **kwargs):
            copied = np.asarray(self).copy(*args, **kwargs)
            aliases.append(copied[:1])
            return copied

    class FailingArray(np.ndarray):
        def copy(self, *args, **kwargs):
            raise MemoryError("injected copy failure")

    ledger = HostReservationLedger(4096, 0, headroom=lambda: 4096)
    token = ledger.reserve(512, "task")
    source = (np.arange(4.0).view(RetainedArray), np.arange(4.0).view(FailingArray))
    with transport_reservation_scope(token):
        with pytest.raises(host_memory.HostMemoryResourceError, match="snapshots") as error:
            copy_host_arrays(source, "snapshots")
        assert token.claimed_bytes == 64
        del error
        gc.collect()
        assert token.claimed_bytes == 64
        aliases.clear()
    assert token.claimed_bytes == 0
    token.release()
    ledger.close()


def test_snapshot_legacy_path_preserves_copy_semantics():
    source = (np.arange(6.0)[::2], np.empty(0))
    actual = copy_host_arrays(source, "legacy snapshots")
    assert all(a.tobytes() == b.tobytes() for a, b in zip(actual, source, strict=True))
    assert all(a.flags.owndata for a in actual)
