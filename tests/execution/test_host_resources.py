"""In-process host CPU workers, thread cap and memory admission for simulate (#1956)."""

import pickle
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import replace

import numba
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from pyrite import Physics, Scene, api
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.config import CxrReflections, FixedSampling, KernelTuning, Numerics, RadiationNumerics
from pyrite.detectors import Detector, EnergyBins
from pyrite.execution import HostResources, LocalExecutor
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import _host_limits, runner
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_MODEL, LOCKSTEP_BLOCK_SIZE
from pyrite.montecarlo.realization import TransportRealization, bind_realization
from pyrite.montecarlo.runner import host_parallel
from pyrite.montecarlo.runner.scheduling import _UNTIMED_OUTPUT_KEYS
from pyrite.montecarlo.transport import host_memory
from pyrite.units import ureg

GIB = 1 << 30


@pytest.fixture
def scene():
    return Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab("hopg", 1000.0, tilt_deg=30.0, footprint=Footprint(5.0, 5.0)),
        Detector(),
    )


@pytest.fixture
def per_electron():
    return Numerics(
        sampling=FixedSampling(cxr_histories=9, brem_histories=5),
        seed=11,
        execution=KernelTuning(transport_core="per-electron"),
    )


def test_host_resources_validates_and_normalizes_sizes():
    resources = HostResources(2, memory_limit="8GiB", worker_memory=1.5 * ureg.GiB)
    assert resources.memory_limit == 8 * GIB
    assert resources.worker_memory == 3 * GIB // 2
    assert HostResources().cpu_workers == 1
    for bad in (
        {"cpu_workers": 0},
        {"threads": 0},
        {"memory_limit": "8 eV"},
        {"memory_limit": 1 * ureg.m},
        {"memory_limit": -1},
        {"worker_memory": GIB},  # needs workers
    ):
        with pytest.raises((TypeError, ValueError)):
            HostResources(**bad)


def test_parallel_workers_refuse_cuda_transport(scene, per_electron, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("transport must not start")

    monkeypatch.setattr(api, "_source_case", never)
    numerics = replace(per_electron, execution=KernelTuning(transport_core="cuda"))
    with pytest.raises(ValueError, match="CPU transport"):
        api.simulate(scene, numerics=numerics, resources=HostResources(cpu_workers=2))


@pytest.mark.slow
@pytest.mark.parametrize("core", ["auto", "lockstep"])
def test_parallel_lockstep_matches_serial_with_short_tail(scene, core, monkeypatch):
    """Exact public spectra, provenance and progress for unequal history counts."""
    from threading import get_ident

    from pyrite._backend import BACKEND

    if BACKEND.name != "cpu":
        pytest.skip("compare CPU scoring on both routes")
    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    # Exercise the initial rung and at least three blocks with small test buffers.
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "512")
    n = 2 * LOCKSTEP_BLOCK_SIZE + 5
    brem = LOCKSTEP_BLOCK_SIZE + 7
    if core == "lockstep":
        scene = replace(scene, physics=Physics(cxr_source="none"))
        brem = n
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=n, brem_histories=brem),
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(n_families=2),
            energy_bins=EnergyBins(
                cxr=np.linspace(200, 20000, 120), brem=np.arange(1000, 30000, 1000)
            ),
        ),
        seed=1964,
        execution=KernelTuning(transport_core=core),
    )
    serial = api.simulate(scene, numerics=numerics, resources=HostResources(threads=1))
    events = []
    owner = get_ident()

    def on_event(event):
        assert get_ident() == owner
        if event.phase == "transport":
            events.append(event.done)

    parallel = api.simulate(
        scene,
        numerics=numerics,
        resources=HostResources(cpu_workers=2, worker_memory="128MiB", threads=1),
        progress=on_event,
    )
    np.testing.assert_array_equal(parallel.cxr.incoherent.density, serial.cxr.incoherent.density)
    np.testing.assert_array_equal(parallel.brem.density, serial.brem.density)
    assert parallel.provenance["identity_digest"] == serial.provenance["identity_digest"]
    assert parallel.provenance["lockstep_block_model"] == LOCKSTEP_BLOCK_MODEL
    record = parallel.provenance["host_execution"]
    assert record["route"] == "thread" and record["transport_core"] == "lockstep"
    assert record["cpu_workers"] == 2 and record["shards"] == 3
    assert record["shard_electrons"] == LOCKSTEP_BLOCK_SIZE
    assert 0 < record["peak_claimed_bytes"] <= record["peak_reserved_bytes"] <= 256 << 20
    assert events == sorted(events) and LOCKSTEP_BLOCK_SIZE in events and events[-1] == n


def test_resources_refuse_an_executor(scene, per_electron):
    with pytest.raises(ValueError, match="executor"):
        api.simulate(
            scene,
            numerics=per_electron,
            executor=LocalExecutor(),
            resources=HostResources(threads=1),
        )


def test_streamed_scoring_refuses_parallel_workers(scene, per_electron):
    numerics = replace(
        per_electron,
        execution=KernelTuning(transport_core="per-electron", stream_block_electrons=4),
    )
    with pytest.raises(ValueError, match="streamed"):
        api.simulate(scene, numerics=numerics, resources=HostResources(cpu_workers=2))


def test_native_threads_caps_and_restores():
    before = numba.get_num_threads()
    with _host_limits.native_threads(1):
        assert numba.get_num_threads() == 1
        assert _host_limits.thread_limit(8) == 1
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
    assert numba.get_num_threads() == before
    assert _host_limits.thread_limit(8) == 8


def test_process_limit_bounds_headroom_and_nests():
    with _host_limits.process_limit(1):
        assert host_memory.host_headroom_bytes() == 0
        with _host_limits.process_limit(10 * GIB):
            assert _host_limits.scoped_limit_bytes() == 1  # never loosened
    assert _host_limits.scoped_limit_bytes() is None


def test_memory_limit_clamps_explicit_workers_with_warning(monkeypatch):
    monkeypatch.setattr("pyrite.montecarlo.runner.pool._mem_worker_cap", lambda mb: 64)
    with pytest.warns(RuntimeWarning, match="reduced to 3"):
        assert host_parallel.admitted_workers(8, GIB, 4 * GIB) == 3  # one budget kept
    monkeypatch.setattr("pyrite.montecarlo.runner.pool._mem_worker_cap", lambda mb: 2)
    with pytest.warns(RuntimeWarning, match="available host memory"):
        assert host_parallel.admitted_workers(4, GIB, None) == 2
    assert host_parallel.admitted_workers(2, GIB, None) == 2


def test_memory_limit_below_resident_refuses_before_transport(scene, per_electron, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("transport must not start")

    monkeypatch.setattr(api, "_source_case", never)
    with pytest.raises(ValueError, match=r"memory_limit .* MiB"):
        api.simulate(scene, numerics=per_electron, resources=HostResources(memory_limit="1MiB"))


@pytest.mark.slow
def test_parallel_workers_equal_serial_per_electron_run(scene, per_electron):
    """A finite spot and unequal populations use threads and preserve identity."""
    serial = api.simulate(scene, numerics=per_electron)
    events = []
    parallel = api.simulate(
        scene,
        numerics=per_electron,
        resources=HostResources(cpu_workers=2, threads=1),
        progress=events.append,
    )
    np.testing.assert_array_equal(parallel.cxr.incoherent.density, serial.cxr.incoherent.density)
    np.testing.assert_array_equal(parallel.brem.density, serial.brem.density)
    assert parallel.provenance["identity_digest"] == serial.provenance["identity_digest"]
    record = parallel.provenance["host_execution"]
    assert record["route"] == "thread"
    assert record["cpu_workers"] == 2 and record["shards"] >= 2 and record["threads"] == 1
    assert "host_execution" not in serial.provenance
    done = [event.done for event in events if event.phase == "transport"]
    assert done == sorted(done) and done[-1] == 9


def test_host_resources_accepts_numpy_integers_and_refuses_bool():
    import numpy as np

    resources = HostResources(
        cpu_workers=np.int64(2), threads=np.int32(1), memory_limit=np.int64(1 << 30)
    )
    assert (resources.cpu_workers, resources.threads, resources.memory_limit) == (2, 1, 1 << 30)
    assert type(resources.cpu_workers) is int
    with pytest.raises(ValueError, match="cpu_workers"):
        HostResources(cpu_workers=True)


class _InlinePool:
    """A synchronous stand-in for the spawned shard pool; records submitted ranges."""

    def __init__(self):
        self.ranges = []

    def submit(self, fn, case, start, stop, core, tuning):
        self.ranges.append((start, stop))
        future = Future()
        try:
            future.set_result(fn(case, start, stop, core, tuning))
        except BaseException as error:  # noqa: BLE001 - delivered through the future
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def _spread_reference(**options):
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0,
        n_electrons=13,
        n_electrons_brem=7,
        **options,
    )
    case = bind_realization(build_cases(sweep)[0], TransportRealization())
    reference = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        reference.pop(key, None)
    return case, reference


@pytest.fixture(scope="module")
def shard_case():
    return _spread_reference()


@pytest.fixture(scope="module")
def routing_case():
    """Keep both spectra in the routing tests without scoring the full default grids."""
    return _spread_reference(
        n_families=2,
        energy_bins=EnergyBins(
            cxr=np.linspace(1000.0, 20000.0, 100), brem=np.arange(1000.0, 30000.0, 1000.0)
        ),
    )


@pytest.fixture
def inline_pool(monkeypatch):
    pool = _InlinePool()
    monkeypatch.setattr(host_parallel, "_shard_pool", lambda workers, worker_bytes: pool)
    return pool


def _assert_identical(got, ref, path=""):
    for key, value in ref.items():
        where = f"{path}.{key}"
        if isinstance(value, dict):
            _assert_identical(got[key], value, where)
        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, err_msg=where)


def test_process_lockstep_probe_and_tail_are_whole_blocks(inline_pool, monkeypatch):
    width = LOCKSTEP_BLOCK_SIZE
    route = host_parallel._ProcessRoute({}, "lockstep", 2, GIB, None)
    route.pool = inline_pool
    monkeypatch.setattr(host_parallel, "_transport_shard", lambda *args: ({}, 0))
    sizer = host_parallel.ShardSizer(2 * width + 3, 17, GIB)
    while not sizer.exhausted:
        route.submit(sizer).result()
    assert inline_pool.ranges == [(0, width), (width, 2 * width), (2 * width, 2 * width + 3)]


def test_fitted_shard_size_keeps_the_worker_reserve():
    fit = host_parallel.fitted_shard_electrons
    peak = host_parallel.SHARD_PEAK_FACTOR
    assert fit(100, GIB, GIB // 2, 0.0) == 100  # no rows: nothing to bound
    assert fit(100, GIB, GIB // 2, 1.0) == 100  # default already fits
    free = (GIB - GIB // 2) - (GIB - GIB // 2) // 10
    assert fit(10**9, GIB, GIB // 2, 1.0) == int(free / peak)
    assert fit(100, GIB, GIB, 1.0) == 0  # baseline fills the budget
    assert fit(100, GIB, 0, GIB) == 0  # one electron cannot fit


def test_small_worker_memory_streams_smaller_shards_bit_for_bit(
    shard_case, inline_pool, monkeypatch
):
    """Default 4-electron shards are cut to fitted 1-electron shards; the join is unchanged."""
    case, reference = shard_case
    budget = 64 * 1_000_000
    fitted = []

    def fit(default, worker_bytes, baseline, bytes_per_electron):
        assert worker_bytes == budget and bytes_per_electron > 0
        fitted.append(default)
        return 1

    monkeypatch.setattr(host_parallel, "fitted_shard_electrons", fit)
    monkeypatch.setattr(host_parallel, "_resident_bytes", lambda: 32 * 1_000_000)
    output, record = host_parallel.run_case_parallel(
        case, transport_core="per-electron", workers=1, worker_bytes=budget
    )
    _assert_identical(output, reference)
    default = 4  # ceil(13 / (1 worker * SHARDS_PER_WORKER))
    assert fitted and set(fitted) == {default}
    assert inline_pool.ranges[0] == (0, default)  # the probe
    assert inline_pool.ranges[1:] == [(start, start + 1) for start in range(default, 13)]
    assert record == {
        "route": "process",
        "cpu_workers": 1,
        "shards": 1 + 13 - default,
        "shard_electrons": 1,
        "probe_electrons": default,
    }


def test_measured_shard_fits_the_worker_budget(shard_case):
    case, _ = shard_case
    from pyrite.montecarlo.runner.history_shards import transport_history_shard
    from pyrite.montecarlo.runner.stream_sizing import retained_nbytes

    segments = transport_history_shard(case, 0, 4)
    rate = retained_nbytes(segments) / 4
    baseline = 100 * 1_000_000
    sizer = host_parallel.ShardSizer(
        13, 13, baseline + int(5 * host_parallel.SHARD_PEAK_FACTOR * rate)
    )
    sizer.observe(0, 4, segments, baseline + retained_nbytes(segments))
    assert sizer.baseline_bytes == baseline and sizer.bytes_per_electron == rate
    assert 1 <= sizer.fitted < 5  # default 13 would not fit; the reserve trims below 5
    assert sizer.fitted * host_parallel.SHARD_PEAK_FACTOR * rate <= sizer.worker_bytes - baseline


def test_worker_memory_below_resident_refuses_before_fan_out(shard_case, inline_pool, monkeypatch):
    case, _ = shard_case
    monkeypatch.setattr(host_parallel, "_resident_bytes", lambda: 64 * 1_000_000)
    with pytest.raises(ValueError, match="worker_memory=1000000 B cannot hold a history shard"):
        host_parallel.run_case_parallel(
            case, transport_core="per-electron", workers=2, worker_bytes=1_000_000
        )
    assert len(inline_pool.ranges) == 1  # only the probe ran


def test_probe_admission_failure_names_worker_memory(shard_case, inline_pool, monkeypatch):
    case, _ = shard_case

    def refuse(case, start, stop, core, tuning):
        raise host_memory.HostMemoryResourceError("retained transport output", 4096, 0)

    monkeypatch.setattr(host_parallel, "_transport_shard", refuse)
    with pytest.raises(ValueError, match=r"worker_memory=1000000 B cannot transport a 2-electron"):
        host_parallel.run_case_parallel(
            case, transport_core="per-electron", workers=2, worker_bytes=1_000_000
        )
    assert inline_pool.ranges == [(0, 2)]


def test_host_memory_error_survives_a_process_boundary():
    error = host_memory.HostMemoryResourceError("retained transport output", 4096, 1024)
    copy = pickle.loads(pickle.dumps(error))
    assert (copy.phase, copy.required_bytes, copy.available_bytes) == (
        "retained transport output",
        4096,
        1024,
    )
    assert str(copy) == str(error)


@pytest.fixture(scope="module")
def point_case():
    """The original single-cutoff point-beam control from #1961."""
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0),
        tilt_deg=30.0,
        n_electrons=13,
        n_electrons_brem=13,
    )
    case = build_cases(sweep)[0]
    # Use a point beam and one common cutoff.
    case = {
        **case,
        "beam_fwhm_mm": None,
        "beam_fwhm_y_mm": None,
        "E_cut_brem_keV": case.get("E_cut_lines_keV", 5.0),
    }
    case = bind_realization(case, TransportRealization())
    reference = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        reference.pop(key, None)
    return case, reference


def test_thread_route_equals_serial_per_electron_run(point_case):
    """Two pool threads join to the one-process per-electron run bit for bit (#1961)."""
    case, reference = point_case
    events = []
    token = runner._TRANSPORT_PROGRESS.set(lambda done, total: events.append((done, total)))
    try:
        output, record = host_parallel.run_case_parallel(
            case, transport_core="per-electron", workers=2, worker_bytes=GIB, route="thread"
        )
    finally:
        runner._TRANSPORT_PROGRESS.reset(token)
    _assert_identical(output, reference)
    assert record["route"] == "thread" and record["cpu_workers"] == 2 and record["shards"] >= 2
    # Envelopes are held only while shards run: at most one per worker.
    assert 0 < record["peak_claimed_bytes"] <= record["peak_reserved_bytes"] <= 2 * GIB
    done = [done for done, _ in events]
    assert done == sorted(done) and events[-1] == (13, 13)


def test_thread_route_refuses_an_unknown_route(shard_case):
    case, _ = shard_case
    with pytest.raises(ValueError, match="route must be"):
        host_parallel.run_case_parallel(
            case, transport_core="per-electron", workers=2, worker_bytes=GIB, route="dask"
        )


def test_thread_route_with_spread_fits_a_shared_memory_limit(routing_case, monkeypatch):
    """A shared budget can admit threads even when one process budget would not fit."""
    from pyrite.execution._host_run import run_parallel_case

    case, reference = routing_case
    monkeypatch.setattr(host_parallel, "_shard_pool", lambda *args: pytest.fail("spawned"))
    limit = host_parallel._resident_bytes() + GIB
    output = run_parallel_case(HostResources(2, worker_memory=2 * GIB, memory_limit=limit), case)
    record = output["host_execution"]
    assert record["route"] == "thread" and record["cpu_workers"] == 2
    assert 0 < record["peak_claimed_bytes"] <= record["peak_reserved_bytes"] <= GIB
    _assert_identical(output, reference)


def test_thread_limit_below_two_reservations_selects_serial(routing_case, monkeypatch):
    from pyrite.execution._host_run import run_parallel_case
    from pyrite.montecarlo.runner import pool
    from pyrite.montecarlo.transport._host_reservations import HostReservationLedger

    case, reference = routing_case
    ledger = HostReservationLedger(256 << 20, 0, headroom=lambda: GIB)
    monkeypatch.setattr(pool, "_pipeline_host_ledger", lambda **kwargs: ledger)
    monkeypatch.setattr(host_parallel, "_thread_pool", lambda workers: pytest.fail("started"))
    with pytest.warns(RuntimeWarning, match="reduced to 1"):
        output = run_parallel_case(HostResources(2), case)
    record = output["host_execution"]
    assert record["route"] == "serial" and record["cpu_workers"] == 1
    assert ledger.snapshot().closed
    _assert_identical(output, reference)


def test_thread_reservations_follow_probe_and_drain_before_refill(routing_case, monkeypatch):
    """Exercise pressure without allocating the logical scratch bytes."""
    from pyrite.execution._host_run import run_parallel_case
    from pyrite.montecarlo.runner import pool
    from pyrite.montecarlo.transport._host_reservations import HostReservationLedger

    case, _ = routing_case
    budget = 400 << 20
    ledger = HostReservationLedger(budget, 0, headroom=lambda: budget)
    monkeypatch.setattr(pool, "_pipeline_host_ledger", lambda **kwargs: ledger)
    probe = 120 << 20
    ranges = []

    def shard(case, start, stop, core, tuning, reservation):
        ranges.append((start, stop))
        # The two initial 192 MiB estimates fit. The measured peak plus
        # replay margin requires larger reservations, so only one fits.
        with reservation.temporary(probe, "measured scratch"):
            return {"Ne": stop - start}, 0

    monkeypatch.setattr(host_parallel, "_thread_shard", shard)
    monkeypatch.setattr(host_parallel, "run_case_from_shards", lambda *a, **k: {})
    record = run_parallel_case(HostResources(2, worker_memory=2 * GIB), case)["host_execution"]
    assert record["route"] == "thread" and record["probe_claimed_bytes"] == probe
    assert probe < record["peak_reserved_bytes"] <= budget
    assert ranges == [(i, min(i + 2, 13)) for i in range(0, 13, 2)]
    assert ledger.snapshot().closed


def test_worker_failure_drains_claims_and_never_restarts_on_processes(routing_case, monkeypatch):
    from pyrite.execution._host_run import run_parallel_case
    from pyrite.montecarlo.runner import pool
    from pyrite.montecarlo.transport._host_array_claims import claimed_zeros
    from pyrite.montecarlo.transport._host_reservations import HostReservationLedger

    case, _ = routing_case
    ledger = HostReservationLedger(GIB, 0, headroom=lambda: GIB)
    monkeypatch.setattr(pool, "_pipeline_host_ledger", lambda **kwargs: ledger)
    monkeypatch.setattr(host_parallel, "_shard_pool", lambda *args: pytest.fail("restarted"))

    def fail(*args, **kwargs):
        cycle = [claimed_zeros(16, "shard input")]
        cycle.append(cycle)
        raise ValueError("worker failed")

    monkeypatch.setattr("pyrite.montecarlo.runner.history_shards.transport_history_shard", fail)
    with pytest.raises(ValueError, match="worker failed"):
        run_parallel_case(HostResources(2), case)
    snapshot = ledger.snapshot()
    assert snapshot.peak_claimed_bytes > 0
    assert snapshot.closed and snapshot.claimed_bytes == snapshot.reserved_bytes == 0


def test_unpinned_case_refuses_threads_and_names_process_fallback(
    routing_case, inline_pool, monkeypatch
):
    from pyrite.execution._host_run import run_parallel_case

    case, reference = routing_case
    # A future option cannot silently enter the positive list of qualified fields.
    case = {**case, "unqualified_option": True}
    monkeypatch.setattr(host_parallel, "_thread_pool", lambda workers: pytest.fail("started"))
    monkeypatch.setattr("pyrite.montecarlo.runner.pool._mem_worker_cap", lambda mb: 2)
    monkeypatch.setattr(host_parallel, "_resident_bytes", lambda: 0)
    with pytest.raises(ValueError, match="unqualified_option"):
        host_parallel.run_case_parallel(
            case, transport_core="per-electron", workers=2, worker_bytes=GIB, route="thread"
        )
    output = run_parallel_case(HostResources(2), case)
    assert inline_pool.ranges
    assert output["host_execution"]["route"] == "process"
    assert "unqualified_option" in output["host_execution"]["thread_refusal"]
    _assert_identical(output, reference)


def test_thread_shard_runs_isolated_from_its_coordinator(shard_case, monkeypatch):
    """No progress sink, fallback collector or device role leaks into a shard thread."""
    from pyrite import _device_access, _physics_fallback
    from pyrite.montecarlo.runner import history_shards
    from pyrite.montecarlo.transport._host_array_claims import active_transport_reservation
    from pyrite.montecarlo.transport._host_reservations import HostReservationLedger

    case, _ = shard_case
    seen = {}

    def spy(case, start, stop, *, transport_core):
        seen["progress"] = runner._TRANSPORT_PROGRESS.get()
        seen["audit"] = _physics_fallback._AUDIT.get()
        seen["threads"] = numba.get_num_threads()
        seen["reserved"] = active_transport_reservation() is token
        with pytest.raises(_device_access.DeviceOwnershipError):
            _device_access.require_device_access("score a shard")
        return {"Ne": stop - start}

    monkeypatch.setattr(history_shards, "transport_history_shard", spy)
    monkeypatch.setattr(host_parallel, "retained_nbytes", lambda segments: 8)
    ledger = HostReservationLedger(GIB, 0, headroom=lambda: GIB)
    token = ledger.reserve(1 << 20, "history shard")
    sink = runner._TRANSPORT_PROGRESS.set(print)
    pool = host_parallel._thread_pool(1)
    try:
        args = (host_parallel._thread_shard, case, 0, 2, "per-electron", (None, None), token)
        rows, resident = pool.submit(copy_context().run, *args).result()
        assert runner._TRANSPORT_PROGRESS.get() is print  # the coordinator keeps its sink
    finally:
        pool.shutdown()
        runner._TRANSPORT_PROGRESS.reset(sink)
    token.release()
    ledger.close()
    assert seen == {"progress": None, "audit": None, "threads": 1, "reserved": True}
    assert rows == {"Ne": 2} and resident == 8


def test_process_shard_reenters_the_submitting_transport_tuning(shard_case, monkeypatch):
    """Per-call KernelTuning.transport reaches a spawned shard worker (#1961)."""
    from contextvars import Context

    from pyrite.config import TransportKernelTuning
    from pyrite.montecarlo.runner import history_shards, transport_options

    case, _ = shard_case
    seen = []
    monkeypatch.setattr(
        history_shards,
        "transport_history_shard",
        lambda *a, **k: seen.append(transport_options.tuned_transport_kwargs()) or {},
    )
    monkeypatch.setattr(host_parallel, "_resident_bytes", lambda: 0)
    with transport_options.override_transport_tuning(TransportKernelTuning(electron_batch=7)):
        captured = transport_options.captured_transport_tuning()
    # A fresh context stands in for the spawned worker's empty one.
    Context().run(host_parallel._transport_shard, case, 0, 2, "per-electron", captured)
    assert seen[0]["per_electron_config"].max_batch == 7
    assert transport_options.tuned_transport_kwargs() == {}


def test_shard_rows_are_released_before_scoring(shard_case, inline_pool, monkeypatch):
    """No shard row (future, loop name or join list) outlives the join (#1961)."""
    import gc
    import weakref

    from pyrite.montecarlo.runner import recovery

    case, reference = shard_case
    transport = host_parallel._transport_shard
    refs = []

    def tracked(*args):
        segments, resident = transport(*args)
        refs.extend(weakref.ref(v) for v in segments.values() if isinstance(v, np.ndarray))
        return segments, resident

    score = recovery._spectrum_with_recovery
    alive = []

    def checked(*args, **kwargs):
        gc.collect()
        alive.append(sum(ref() is not None for ref in refs))
        return score(*args, **kwargs)

    monkeypatch.setattr(host_parallel, "_transport_shard", tracked)
    monkeypatch.setattr(host_parallel, "_resident_bytes", lambda: 0)
    monkeypatch.setattr(recovery, "_spectrum_with_recovery", checked)
    output, _ = host_parallel.run_case_parallel(
        case, transport_core="per-electron", workers=2, worker_bytes=GIB
    )
    _assert_identical(output, reference)
    assert refs and alive == [0]
