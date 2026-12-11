"""In-process host CPU workers, thread cap and memory admission for simulate (#1956)."""

import pickle
from concurrent.futures import Future
from dataclasses import replace

import numba
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from pyrite import Scene, api
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.config import FixedSampling, KernelTuning, Numerics
from pyrite.detectors import Detector
from pyrite.execution import HostResources, LocalExecutor
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import _host_limits, runner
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
        {"shard_electrons": 0},
        {"memory_limit": "8 eV"},
        {"memory_limit": 1 * ureg.m},
        {"memory_limit": -1},
        {"worker_memory": GIB},  # needs workers
    ):
        with pytest.raises((TypeError, ValueError)):
            HostResources(**bad)


def test_parallel_workers_require_explicit_per_electron_core(scene, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("transport must not start")

    monkeypatch.setattr(api, "_source_case", never)
    numerics = Numerics(sampling=FixedSampling(cxr_histories=9, brem_histories=5))
    with pytest.raises(ValueError, match="per-electron"):
        api.simulate(scene, numerics=numerics, resources=HostResources(cpu_workers=2))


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
    """Two spawned shard workers join to the one-process per-electron run bit for bit."""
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

    def submit(self, fn, case, start, stop, core):
        self.ranges.append((start, stop))
        future = Future()
        try:
            future.set_result(fn(case, start, stop, core))
        except BaseException as error:  # noqa: BLE001 - delivered through the future
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


@pytest.fixture(scope="module")
def shard_case():
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0,
        n_electrons=13,
        n_electrons_brem=7,
    )
    case = bind_realization(build_cases(sweep)[0], TransportRealization())
    reference = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        reference.pop(key, None)
    return case, reference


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

    def refuse(case, start, stop, core):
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


@pytest.mark.slow
def test_parallel_scoring_preserves_shard_sum_identity(scene, per_electron):
    from pyrite.montecarlo.realization import case_reduction
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    with _host_limits.native_threads(1):
        joined = api.simulate(scene, numerics=per_electron)
        expected = run_case_streamed(joined.case, 4, transport_core="per-electron")
    events = []
    summed = api.simulate(
        scene,
        numerics=per_electron,
        resources=HostResources(cpu_workers=2, shard_electrons=4),
        progress=events.append,
    )
    realization = case_reduction(summed.case)
    assert realization is not None and realization.shard_electrons == 4
    assert summed.provenance["identity_digest"] != joined.provenance["identity_digest"]
    np.testing.assert_array_equal(summed.cxr.incoherent.density, expected["spec"])
    np.testing.assert_array_equal(summed.brem.density, expected["brem_wide"])
    assert summed.provenance["host_execution"]["shard_electrons"] == 4
    done = [event.done for event in events if event.phase == "transport"]
    assert done == [4, 8, 9]
