"""Coordinator staging credit remains charged until explicit synchronized drain."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport._scorer_host_claims import (
    ScorerHostClaims,
    charge_scorer_host_staging,
)
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def test_scope_exit_does_not_release_upload_credit():
    ledger = HostReservationLedger(100, 60, headroom=lambda: 100)
    owner = ScorerHostClaims(ledger.scorer)
    with owner.activate():
        charge_scorer_host_staging(24, "upload ring")
        charge_scorer_host_staging(12, "pageable allowance")
    assert ledger.snapshot().claimed_bytes == 36
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        ledger.close()

    def sync():
        assert ledger.snapshot().claimed_bytes == 36

    owner.finish(sync)
    assert ledger.snapshot().claimed_bytes == 0
    ledger.close()


def test_failure_keeps_claims_until_drain_succeeds():
    ledger = HostReservationLedger(100, 50, headroom=lambda: 100)
    owner = ScorerHostClaims(ledger.scorer)

    def fail():
        raise RuntimeError("injected synchronization failure")

    with owner.activate():
        charge_scorer_host_staging(40, "ring")
        with pytest.raises(HostMemoryResourceError, match="pageable"):
            charge_scorer_host_staging(11, "pageable")
    with pytest.raises(RuntimeError, match="injected synchronization failure"):
        owner.finish(fail)
    assert ledger.snapshot().claimed_bytes == 40
    owner.finish(lambda: None)
    ledger.close()


def test_copied_scorer_context_refuses_worker_charge():
    ledger = HostReservationLedger(100, 50, headroom=lambda: 100)
    owner = ScorerHostClaims(ledger.scorer)
    with owner.activate():
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(copy_context().run, charge_scorer_host_staging, 1, "worker")
            with pytest.raises(ReservationInvariantError, match="coordinator"):
                future.result(timeout=5)
    assert ledger.snapshot().claimed_bytes == 0
    owner.finish(lambda: None)
    ledger.close()


def test_scorer_allowance_is_reserved_against_transport():
    ledger = HostReservationLedger(100, 40, headroom=lambda: 100)
    with pytest.raises(HostMemoryResourceError, match="transport"):
        ledger.reserve(61, "transport")
    task = ledger.reserve(60, "transport")
    owner = ScorerHostClaims(ledger.scorer)
    with owner.activate():
        charge_scorer_host_staging(40, "ring")
    assert ledger.snapshot().reserved_bytes == 100
    owner.finish(lambda: None)
    task.release()
    ledger.close()


def test_row_stager_refuses_pinned_ring_before_allocating(monkeypatch):
    import numpy as np

    from pyrite.montecarlo.spectrum.cxr import _kernels

    monkeypatch.setattr(_kernels, "_STAGE_CHUNK_BYTES", 32)
    monkeypatch.setattr(_kernels, "_STAGE_DEPTH", 2)
    ledger = HostReservationLedger(128, 63, headroom=lambda: 128)
    owner = ScorerHostClaims(ledger.scorer)
    with owner.activate():
        stager = _kernels._RowStager()
        with pytest.raises(HostMemoryResourceError, match="pinned row upload ring"):
            stager._upload(np.empty(65, dtype=np.uint8), None, False)
    assert ledger.snapshot().claimed_bytes == 0
    owner.finish(lambda: None)
    ledger.close()


@pytest.mark.parametrize("failure", ["copy", "cast", "record"])
@pytest.mark.parametrize("drain", ["stream", "device", "unresolved"])
def test_row_stager_drains_unrecorded_upload(monkeypatch, failure, drain):
    from types import SimpleNamespace

    import numpy as np

    from pyrite.montecarlo.spectrum.cxr import _kernels

    calls = []

    def step(name, *, fail=False):
        calls.append(name)
        if fail:
            raise RuntimeError(name)

    stream = SimpleNamespace(
        ptr=0,
        record=lambda: step("record", fail=failure == "record"),
        synchronize=lambda: step("stream", fail=drain != "stream"),
    )
    runtime = SimpleNamespace(
        memcpyHostToDevice=0,
        memcpyAsync=lambda *_: step("copy", fail=failure == "copy"),
        deviceSynchronize=lambda: step("device", fail=drain == "unresolved"),
    )
    cuda = SimpleNamespace(get_current_stream=lambda: stream, runtime=runtime)
    monkeypatch.setattr(_kernels, "xp", SimpleNamespace(cuda=cuda, float64=np.float64))
    monkeypatch.setattr(_kernels, "_copy_bytes", np.copyto)
    monkeypatch.setattr(
        _kernels, "_f64_to_f32_kernel", lambda: lambda *_: step("cast", fail=failure == "cast")
    )
    stager = _kernels._RowStager()
    host = [np.empty(8, dtype=np.uint8)]
    device = np.empty(8, dtype=np.uint8)

    # Supply NumPy-backed views for the cast and a fake pointer for the DMA.
    class Scratch:
        data = SimpleNamespace(ptr=0)

        def __getitem__(self, key):
            return device[key]

    scratch = [Scratch()]
    stager._host, stager._dev = host, scratch
    output = np.empty(1, dtype=np.float32)
    expected = ["copy", "cast", "record"]
    expected = expected[: expected.index(failure) + 1] + ["stream"]
    if drain != "stream":
        expected.append("device")

    quarantined = []
    monkeypatch.setattr(_kernels, "_UNDRAINED_ROW_UPLOADS", quarantined)
    message = "unresolved row staging upload" if drain == "unresolved" else failure
    with pytest.raises(RuntimeError, match=message) as caught, stager:
        stager._upload(np.zeros(8, dtype=np.uint8), output, True)
    assert calls == expected
    if drain == "unresolved":
        assert str(caught.value.__cause__) == failure
        (buffers,) = quarantined
        assert buffers[0] is host and buffers[1] is scratch and buffers[2] is output
    else:
        assert quarantined == []


@pytest.mark.parametrize("fits", [True, False])
def test_joined_rows_reserve_as_one_group_before_upload(monkeypatch, fits):
    from types import SimpleNamespace

    import numpy as np

    from pyrite.montecarlo.spectrum.cxr import _kernels

    base = np.arange(8.0)
    rows = {"E_keV": base[::2], "elec_id": np.arange(4, dtype=np.int32)}
    size = 2 * rows["E_keV"].nbytes + rows["elec_id"].nbytes
    ledger = HostReservationLedger(256, size - int(not fits), headroom=lambda: 256)
    owner = ScorerHostClaims(ledger.scorer)
    uploads = []

    def asarray(row, **kwargs):
        assert ledger.snapshot().claimed_bytes == size
        uploads.append(row)
        return row

    monkeypatch.setattr(
        _kernels, "xp", SimpleNamespace(cuda=object(), float32=np.float32, asarray=asarray)
    )
    monkeypatch.setattr(_kernels, "REAL", np.float64)
    with owner.activate():
        if fits:
            result = _kernels._segments_on_device(rows)
            assert all(result[key] is row for key, row in rows.items())
        else:
            with pytest.raises(HostMemoryResourceError, match="segment row staging"):
                _kernels._segments_on_device(rows)
    assert len(uploads) == (len(rows) if fits else 0)
    report = ledger.snapshot()
    assert report.claimed_bytes == (size if fits else 0)
    assert report.claims_by_phase == ({"segment row staging": 1} if fits else {})
    owner.finish(lambda: None)
    ledger.close()
