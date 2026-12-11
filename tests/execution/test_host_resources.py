"""In-process host CPU workers, thread cap and memory admission for simulate (#1956)."""

from dataclasses import replace

import numba
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from pyrite import Scene, api
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.config import FixedSampling, KernelTuning, Numerics
from pyrite.detectors import Detector
from pyrite.execution import HostResources, LocalExecutor
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import _host_limits
from pyrite.montecarlo.runner import host_parallel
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
