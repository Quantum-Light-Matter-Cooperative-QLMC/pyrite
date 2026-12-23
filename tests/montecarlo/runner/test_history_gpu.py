"""One CPU range feed per admitted GPU case (#1962)."""

import sys
from threading import Event, get_ident
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from pyrite._device_constants import CaseConstants
from pyrite.execution.history_gpu import HistoryGPUExecutor
from pyrite.materials import _ferrite_chantler, atomic
from pyrite.montecarlo.runner import _history_gpu as gpu
from pyrite.montecarlo.runner import _thread_run, host_parallel
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger
from tests.montecarlo.runner.test_shard_scoring import _assert_bitwise, _assert_within_reordering
from tests.montecarlo.runner.test_shard_scoring import _case as sweep_case


@pytest.fixture(scope="module")
def case():
    case = dict(sweep_case())
    case.pop("line_grid_policy", None)
    case.pop("reflection_selection", None)
    case["hkl_list"] = case["hkl_list"][:2]
    case["E_grid_line"] = case["E_grid"] = np.linspace(1000.0, 20000.0, 40)
    case["E_grid_brem"] = np.arange(1000.0, 30000.0, 1000.0)
    return case


@pytest.fixture
def device(monkeypatch):
    # Keep the real lease, worker roles, feeder and ledger. Pin logical
    # headroom so small CI cgroups can admit the entire three-slot window.
    ledgers = []

    def ledger(**kw):
        value = HostReservationLedger(
            8 << 30, kw["scorer_bytes"], headroom=lambda: 8 << 30, scorers=kw.get("scorers", 1)
        )
        ledgers.append(value)
        return value

    monkeypatch.setattr(gpu, "_pipeline_host_ledger", ledger)
    monkeypatch.setattr(gpu, "_prepare_device", lambda case: lambda: None)
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers, lanes=1, **_: "tbb")
    yield
    for value in ledgers:
        state = value.snapshot()
        assert state.closed and state.claimed_bytes == state.reserved_bytes == 0


@pytest.mark.slow
@pytest.mark.parametrize("cxr", ["none", "mc"])
def test_real_threaded_spectra_match_fixed_reductions(case, device, monkeypatch, cxr):
    """Silicon backgrounds and HOPG with a 7/13 brem prefix, both with a short tail."""
    import pyrite as pr
    from pyrite import api
    from pyrite.montecarlo import realization
    from pyrite.montecarlo.runner.shard_scoring import run_case_shard_scored
    from tests.montecarlo.runner.test_cxr_source_run import numerics, scene

    # The CPU scorer is the numerical stand-in, including for joined recovery.
    monkeypatch.setattr(realization, "require_scoring_backend", lambda case: None)
    hopg = case
    if cxr == "none":
        case = api.build_case(scene(), numerics(), physics=pr.Physics(cxr_source="none"))
    expected = run_case_shard_scored(case, 5)
    assert bool(np.any(expected["spec"])) == (cxr == "mc")
    assert np.any(expected["brem_wide"] > 0)
    if cxr == "none":
        assert np.any(expected["spec_characteristic"] > 0)
    for eager in (False, True):
        executor = HistoryGPUExecutor(block_electrons=5, eager=eager)
        # A reused pool must pick up silicon tables after a HOPG case.
        cases = [hopg, case] if cxr == "none" else [case]
        output = executor.execute(cases, progress=False)[-1]
        _assert_bitwise(output, expected)
        assert output["_shard_scoring"] == expected["_shard_scoring"]
    (joined,) = HistoryGPUExecutor().execute([case], progress=False)
    _assert_within_reordering(joined, expected)


class _HostStream:
    """A CPU stand-in for a lane's CuPy stream: a context and a fence."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def synchronize(self):
        pass


_HOST_CUDA = SimpleNamespace(
    Device=lambda: SimpleNamespace(id=0, use=lambda: None),
    Stream=lambda non_blocking: _HostStream(),
)


def _cold_materials_memos():
    """Make the next scorer reach xraydb again, as in a fresh process."""
    for memo in (
        atomic.load_henke,
        atomic._chantler_bounds,
        atomic._scalar_f0,
        _ferrite_chantler._qualified_table,
    ):
        memo.cache_clear()
    with atomic._HENKE_MEMO_LOCK:
        atomic._HENKE_MEMO.clear()


def test_two_cold_lanes_match_the_fixed_reduction(case, device, monkeypatch):
    """Two lanes start cold on real CPU scoring and keep per-lane case constants.

    King job 22650: a cold two-lane run raced xraydb's shared session, and the
    line grid silently lost its Chantler nodes. Lanes run the real opener and
    lane threads; the host stream stands in for CuPy. Under the GIL this race
    is rare here; ``tests/materials/test_xraydb_gate.py`` detects it reliably.
    """
    from pyrite.montecarlo import realization
    from pyrite.montecarlo.runner.shard_scoring import run_case_shard_scored

    monkeypatch.setattr(realization, "require_scoring_backend", lambda case: None)
    expected = run_case_shard_scored(case, 3)
    lanes = []

    class LaneConstants(CaseConstants):
        def __init__(self):
            super().__init__()
            self.thread = get_ident()
            lanes.append(self)

        def close(self):
            self.kept = (self.hits, len(self._tables))
            super().close()

    opener = gpu._lane_opener
    monkeypatch.setattr(gpu, "scorer_lanes", lambda: 2)
    monkeypatch.setattr(gpu, "CaseConstants", LaneConstants)
    monkeypatch.setattr(
        gpu,
        "_lane_opener",
        lambda backend: opener(SimpleNamespace(cp=SimpleNamespace(cuda=_HOST_CUDA))),
    )
    _cold_materials_memos()
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        (output,) = HistoryGPUExecutor(block_electrons=3, eager=True).execute(
            [case], progress=False
        )
    finally:
        sys.setswitchinterval(previous)
    _assert_bitwise(output, expected)
    assert output["_shard_scoring"] == expected["_shard_scoring"]
    assert len({scope.thread for scope in lanes}) == 2 and get_ident() not in {
        scope.thread for scope in lanes
    }
    assert all(scope.closed for scope in lanes)
    assert sum(hits + tables for hits, tables in (scope.kept for scope in lanes)) > 0


@pytest.fixture
def ranges(device, monkeypatch):
    """Real worker and feed ownership, cheap instrumented transport and scoring."""
    from pyrite._device_access import cpu_transport_worker_active
    from pyrite.montecarlo.runner import history_shards
    from pyrite.montecarlo.transport._host_array_claims import host_array_claims
    from pyrite.montecarlo.transport._scorer_host_claims import charge_scorer_host_staging
    from pyrite.montecarlo.transport._thread_table_pins import ThreadTablePins

    owner = get_ident()
    refs, drains, started, scored = [], [], [], []

    def transport(case, start, stop, **kw):
        assert get_ident() != owner and cpu_transport_worker_active()
        started.append(start)
        with host_array_claims(8, "one test row") as track:
            ids = track(np.array([start], dtype=np.int64))
            refs.append(ref(ids))
            return {"electron_id": ids, "Ne": stop - start}

    def score(case, rows, plan):
        assert get_ident() == owner
        charge_scorer_host_staging(8, "test staging")
        start = int(rows["electron_id"][0])
        scored.append(start)
        drains.append(ref(rows["electron_id"]))
        state = gpu._scorer(case, plan).partial()
        return dict(state, plan=plan.digest, counts={"Ne": rows["Ne"]}, coverage=[])

    def sync():
        assert get_ident() == owner
        assert drains.pop()() is not None  # upload source still live

    monkeypatch.setattr(gpu, "_prepare_device", lambda case: sync)
    monkeypatch.setattr(host_parallel, "_shard_table_pins", lambda case: ThreadTablePins())
    monkeypatch.setattr(history_shards, "transport_history_shard", transport)
    monkeypatch.setattr(gpu, "score_history_shard", score)
    yield started, scored
    assert not drains
    assert all(watcher() is None for watcher in refs)


def test_eager_scores_past_a_slow_first_block_but_bounds_the_window(case, ranges, monkeypatch):
    first_started = Event()
    release = Event()
    started, scored = ranges
    transport = host_parallel._thread_shard
    score = gpu.score_history_shard

    def slow(case, start, *args):
        payload = transport(case, start, *args)
        if start == 0:
            first_started.set()
            assert release.wait(5)
        return payload

    def ready(case, rows, plan):
        state = score(case, rows, plan)
        if len(scored) == 2:
            # Later ranges can finish before the first worker enters transport.
            assert first_started.wait(5)
            assert 0 not in scored
            assert sorted(started) == [0, 3, 6]
            release.set()
        return state

    monkeypatch.setattr(host_parallel, "_thread_shard", slow)
    monkeypatch.setattr(gpu, "score_history_shard", ready)
    result = HistoryGPUExecutor(block_electrons=3, eager=True).execute([case], progress=False)
    assert sorted(scored) == [0, 3, 6, 9, 12]
    assert result[0]["_shard_scoring"]["shards"] == 5


def test_a_wider_window_keeps_producers_busy_past_a_slow_first_block(case, ranges, monkeypatch):
    """Depth still bounds live slots; only the index span may exceed it (#2009)."""
    from pyrite.montecarlo.runner import _thread_feed

    release = Event()
    _, scored = ranges
    transport = host_parallel._thread_shard
    score = gpu.score_history_shard
    peak = []
    consume = _thread_feed._ThreadFeed.consume

    def slow(case, start, *args):
        payload = transport(case, start, *args)
        if start == 0:
            assert release.wait(5)
        return payload

    def ready(case, rows, plan):
        state = score(case, rows, plan)
        if sorted(scored) == [3, 6, 9, 12]:
            release.set()  # every later range ran while the first was held
        return state

    def admitted(self, slot):
        peak.append(len(self.slots))
        return consume(self, slot)

    monkeypatch.setattr(host_parallel, "_thread_shard", slow)
    monkeypatch.setattr(gpu, "score_history_shard", ready)
    monkeypatch.setattr(gpu, "PENDING_WINDOW_FACTOR", 2)
    monkeypatch.setattr(_thread_feed._ThreadFeed, "consume", admitted)
    executor = HistoryGPUExecutor(block_electrons=3, eager=True)
    result = executor.execute([case], max_workers=2, progress=False)
    assert sorted(scored) == [0, 3, 6, 9, 12] and scored[-1] == 0
    assert max(peak) <= 3  # two producers plus one
    assert result[0]["_shard_scoring"]["shards"] == 5


def test_eager_restart_discards_scores_beyond_a_gap(case, ranges, monkeypatch, tmp_path):
    monkeypatch.setenv("PYRITE_STREAM_CHECKPOINT_DIR", str(tmp_path))
    started, scored = ranges
    release = Event()
    transport = host_parallel._thread_shard
    score = gpu.score_history_shard

    def slow(case, start, *args):
        if start == 3:
            assert release.wait(5)
        return transport(case, start, *args)

    def interrupted(case, rows, plan):
        state = score(case, rows, plan)
        if 0 in scored and 6 in scored:
            release.set()
        if int(rows["electron_id"][0]) == 3:
            raise KeyboardInterrupt
        return state

    with monkeypatch.context() as patch:
        patch.setattr(host_parallel, "_thread_shard", slow)
        patch.setattr(gpu, "score_history_shard", interrupted)
        with pytest.raises(KeyboardInterrupt):
            HistoryGPUExecutor(block_electrons=3, eager=True).execute([case], progress=False)
    # The first range was committed. The score for the third had to wait.
    assert scored.index(6) < scored.index(3)
    started.clear()
    scored.clear()
    HistoryGPUExecutor(block_electrons=3).execute([case], progress=False)
    assert sorted(started) == scored == [3, 6, 9, 12]


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("interrupt", [False, True])
def test_workers_persist_only_within_the_admitted_sweep(
    case, ranges, monkeypatch, eager, interrupt
):
    from threading import current_thread

    started, scored = ranges
    pools, threads, published = [], set(), []
    factory, transport = gpu.ThreadPoolExecutor, host_parallel._thread_shard

    def pool(*args, **kwargs):
        pools.append(factory(*args, **kwargs))
        return pools[-1]

    def worker(*args):
        threads.add(current_thread())
        return transport(*args)

    def callback(i, case, result):
        assert len(pools) == 1
        assert all(t.is_alive() for t in threads)
        assert len(started) == len(scored) == (i + 1) * 5
        published.append(i)

    monkeypatch.setattr(gpu, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(host_parallel, "_thread_shard", worker)
    executor = HistoryGPUExecutor(block_electrons=3, eager=eager)

    def execute():
        executor.execute(
            [case] * 3,
            callback=callback,
            progress=False,
            should_stop=lambda: len(published) >= 2,
        )

    if interrupt:
        score = gpu.score_history_shard

        def fail(*args):
            state = score(*args)
            if published:
                raise KeyboardInterrupt
            return state

        monkeypatch.setattr(gpu, "score_history_shard", fail)
        with pytest.raises(KeyboardInterrupt):
            execute()
        assert published == [0]
    else:
        execute()
        assert published == [0, 1]
        assert len(started) == 10
    assert len(pools) == 1
    assert threads and not any(t.is_alive() for t in threads)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, MemoryError])
def test_failed_score_drains_and_resumes_committed_prefix(
    case, ranges, monkeypatch, tmp_path, failure
):
    monkeypatch.setenv("PYRITE_STREAM_CHECKPOINT_DIR", str(tmp_path))
    started, scored = ranges
    score = gpu.score_history_shard
    published = []

    def fail_second(case, rows, plan):
        state = score(case, rows, plan)
        if len(scored) == 2:
            raise failure("during upload")
        return state

    executor = HistoryGPUExecutor(block_electrons=3)
    with monkeypatch.context() as patch:
        patch.setattr(gpu, "score_history_shard", fail_second)
        with pytest.raises(failure, match="during upload"):
            executor.execute([case], progress=False, callback=lambda i, *_: published.append(i))
    assert not published
    assert scored == [0, 3]
    started.clear()
    scored.clear()
    (output,) = executor.execute([case], progress=False, callback=lambda i, *_: published.append(i))
    assert published == [0]
    assert sorted(started) == scored == [3, 6, 9, 12]
    assert output["_shard_scoring"]["shards"] == 5
    assert not list(tmp_path.rglob("state.pkl"))


def test_allocation_failure_aborts_before_publication(case, ranges, monkeypatch):
    from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError

    monkeypatch.setattr(host_parallel, "worker_budget_bytes", lambda _: 4)
    with pytest.raises(HostMemoryResourceError, match="one test row"):
        HistoryGPUExecutor(block_electrons=3, eager=True).execute(
            [case], callback=lambda *_: pytest.fail("published"), progress=False
        )


@pytest.mark.parametrize(
    "field", ["reflection_selection", "line_grid_policy", "adaptive_precision"]
)
def test_population_dependent_blocks_refused_before_admission(case, field, monkeypatch):
    monkeypatch.setattr(gpu, "_prepare_device", lambda _: pytest.fail("admitted"))
    with pytest.raises(ValueError, match="fixed"):
        HistoryGPUExecutor(block_electrons=3).execute([{**case, field: {}}], progress=False)


def test_join_drain_failure_preserves_primary_and_prohibits_reuse(case, device, monkeypatch):
    from pyrite import _device_access as access
    from pyrite.montecarlo import runner

    for name in ("_poisoned", "_lease", "_owner"):
        monkeypatch.setattr(access, name, getattr(access, name))
    monkeypatch.setattr(gpu, "_UNRESOLVED_JOIN", [])
    attempts = []

    def refuse(*args, **kwargs):
        raise MemoryError("grid allocation")

    def sync():
        attempts.append(1)
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(gpu, "_prepare_device", lambda case: sync)
    monkeypatch.setattr(host_parallel, "_ordered_shards", lambda *args: ([], None))
    monkeypatch.setattr(host_parallel, "_ThreadRoute", lambda *args: None)
    monkeypatch.setattr(runner, "_transport_case", refuse)
    with pytest.raises(MemoryError, match="grid allocation") as exc:
        HistoryGPUExecutor().execute([case], progress=False)
    assert len(attempts) == 2
    assert any("GPU drain failed" in note for note in exc.value.__notes__)
    assert gpu._UNRESOLVED_JOIN
    with pytest.raises(access.DeviceOwnershipError, match="restart process"):
        access.require_device_access("upload")


def test_lane_streams_survive_runs_but_never_cross_lanes_or_devices():
    """CuPy pools by stream. A fresh opener must reuse each drained arena."""
    device_id = 0
    cuda = SimpleNamespace(
        Device=lambda: SimpleNamespace(id=device_id, use=lambda: None),
        Stream=lambda non_blocking: _HostStream(),
    )
    backend = SimpleNamespace(cp=SimpleNamespace(cuda=cuda))

    def open_pair():
        opener = gpu._lane_opener(backend)
        pair = []
        for _ in range(2):
            task, fence, close = opener()
            with task():
                pair.append(fence.__self__)
            fence()
            close()
        assert pair[0] is not pair[1]
        return pair

    first = open_pair()
    assert open_pair() == first
    device_id = 1
    assert set(open_pair()).isdisjoint(first)
    device_id = 0
    assert open_pair() == first
