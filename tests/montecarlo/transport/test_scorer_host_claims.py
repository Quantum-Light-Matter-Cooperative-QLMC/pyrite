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
