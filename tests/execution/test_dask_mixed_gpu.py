"""Mixed-vendor task placement and opt-in CUDA/ROCm hardware parity."""

import os
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import _backend
from pyrite.campaign.profiles import case_content_key
from pyrite.execution import CaseArtifactStore, DaskConfig
from pyrite.execution import _dask_gpu as gpu
from pyrite.execution.dask_shards import ShardedDaskExecutor
from pyrite.execution.shards import HistoryShardStore, ShardPolicy
from pyrite.montecarlo import runner
from pyrite.montecarlo.realization import TransportRealization, bind_realization
from pyrite.montecarlo.runner import shard_scoring
from pyrite.montecarlo.runner.history_shards import _unmarked_cpu_scope
from tests.execution.test_dask_history_shards import _case

_SPECTRA = ("spec", "spec_characteristic", "brem", "brem_wide")
_SHARD_SIZE = 2


def _fixed_case():
    case = dict(_case())
    case.pop("transport_realization")
    return {
        **case,
        "Ne": 5,
        "Ne_brem": 5,
        "seed": 17,
        "reflection_selection": None,
        "line_grid_policy": None,
        "line_quadrature": "bin-mean",
    }


def _executor(root, client, address, *, keep_shards=False):
    return ShardedDaskExecutor(
        CaseArtifactStore(root),
        case_content_key,
        config=DaskConfig(cluster="existing", scheduler_address=address),
        client=client,
        sharding=ShardPolicy(
            _SHARD_SIZE, keep_shards=keep_shards, reduction="shard-sum", scoring="mixed-gpu"
        ),
    )


def test_mixed_realization_has_own_key_and_refuses_single_process(tmp_path):
    case = _fixed_case()
    mixed = TransportRealization(scoring="mixed-gpu", reduction="shard-sum", shard_electrons=2)
    gpu_only = TransportRealization(scoring="gpu", reduction="shard-sum", shard_electrons=2)
    marked = bind_realization(case, mixed)
    assert case_content_key(marked) != case_content_key(bind_realization(case, gpu_only))
    assert case_content_key(marked) != case_content_key(case)
    with pytest.raises(ValueError, match="requires ShardedDaskExecutor"):
        runner.run_case(marked)
    with pytest.raises(ValueError, match="requires reduction"):
        ShardPolicy(2, scoring="mixed-gpu")
    executor = _executor(tmp_path, None, "tcp://localhost:8786")
    executor.config = DaskConfig(cluster="local")
    with pytest.raises(ValueError, match="requires cluster='existing'"):
        executor.execute([case])
    assert executor.last_run_dir is None


@pytest.mark.parametrize(
    ("actual", "real", "devices", "message"),
    [
        ("cuda", np.float64, 1, "expected rocm worker"),
        ("rocm", np.float32, 1, "requires PYRITE_FP64=1"),
        ("rocm", np.float64, 2, "exactly one GPU"),
    ],
)
def test_worker_must_match_vendor_precision_and_isolation(
    monkeypatch, actual, real, devices, message
):
    runtime = SimpleNamespace(getDeviceCount=lambda: devices)
    backend = SimpleNamespace(
        name=actual,
        xp=SimpleNamespace(float64=np.float64, cuda=SimpleNamespace(runtime=runtime)),
        device=SimpleNamespace(supports_fp64=True),
    )
    monkeypatch.setattr(_backend, "BACKEND", backend)
    monkeypatch.setattr(_backend, "REAL", real)
    with pytest.raises(RuntimeError, match=message):
        gpu.require_worker_backend("rocm")


@pytest.mark.parametrize(
    ("resources", "threads", "message"),
    [
        ({"GPU": 1}, 1, "connected workers advertising PYRITE_ROCM"),
        ({"GPU": 1, "PYRITE_CUDA": 1, "PYRITE_ROCM": 1}, 1, "exactly one"),
        ({"GPU": 1, "PYRITE_ROCM": 1}, 2, "one thread"),
    ],
)
def test_preflight_rejects_missing_or_invalid_pool(resources, threads, message):
    workers = {
        "cuda": {"resources": gpu.worker_resources("cuda"), "nthreads": 1},
        "other": {"resources": resources, "nthreads": threads},
    }
    client = SimpleNamespace(scheduler_info=lambda *, n_workers: {"workers": workers})
    with pytest.raises(ValueError, match=message):
        gpu.require_worker_pools(client)


@pytest.mark.timeout(180)
def test_mixed_dask_placement_and_resume_on_labelled_cpu_workers(tmp_path, monkeypatch):
    distributed = pytest.importorskip("distributed")
    placements = []

    def verify_worker(expected):
        worker = distributed.get_worker()
        assert worker.name == expected
        placements.append(expected)

    monkeypatch.setattr(gpu, "require_worker_backend", verify_worker)
    monkeypatch.setattr(shard_scoring, "scoring_scope", lambda case: _unmarked_cpu_scope())
    publish = HistoryShardStore.publish

    def publish_with_prepared_directory(store, material, key, payload):
        if not isinstance(payload.get("plan"), shard_scoring.ShardScoringPlan):
            assert store.path_for(material, key).parent.is_dir()
        return publish(store, material, key, payload)

    monkeypatch.setattr(HistoryShardStore, "publish", publish_with_prepared_directory)
    workers = {
        backend: {
            "cls": distributed.Worker,
            "options": {
                "nthreads": 1,
                "resources": gpu.worker_resources(backend),
                # Both workers share the pytest process and its RSS.
                "memory_limit": 0,
            },
        }
        for backend in ("cuda", "rocm")
    }
    with (
        distributed.SpecCluster(
            workers=workers,
            scheduler={"cls": distributed.Scheduler, "options": {"dashboard_address": None}},
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        executor = _executor(tmp_path, client, cluster.scheduler_address, keep_shards=True)
        case = _fixed_case()
        with monkeypatch.context() as coordinator:
            # A cached negative receipt lookup may outlive remote publication.
            coordinator.setattr(executor.store, "reference", lambda *args: None)
            [reference] = executor.execute([case])
        assert sorted(placements) == ["cuda"] * 4 + ["rocm"]
        assert executor.execute([case]) == [reference]
        assert len(placements) == 5
        output = executor.store.load(reference)
        assert output["_shard_scoring"]["shards"] == 3

        # Remove the final artifact, as if interrupted after publishing the scores.
        case_path = executor.store.path_for(case["crystal"], reference.content_key)
        case_path.with_suffix(".json").unlink()
        case_path.unlink()
        [resumed] = executor.execute([case])
        assert placements[5:] == ["cuda"]
        restored = executor.store.load(resumed)
        for field in _SPECTRA:
            np.testing.assert_array_equal(restored[field], output[field])
        _assert_cross_vendor_parity({"first": output, "resumed": restored})
        drifted = {**restored, "spec": restored["spec"] * 1.001}
        with pytest.raises(AssertionError, match="first/drifted spec"):
            _assert_cross_vendor_parity({"first": output, "drifted": drifted})


def _assert_cross_vendor_parity(results):
    for (a_name, a), (b_name, b) in combinations(results.items(), 2):
        np.testing.assert_array_equal(a["E_grid"], b["E_grid"])
        np.testing.assert_array_equal(a["E_grid_brem"], b["E_grid_brem"])
        assert a["_shard_scoring"]["plan_digest"] == b["_shard_scoring"]["plan_digest"]
        for field in _SPECTRA:
            assert a[field].shape == b[field].shape, field
            assert np.isfinite(a[field]).all() and np.isfinite(b[field]).all(), field
            scale = max(np.max(np.abs(a[field])), np.max(np.abs(b[field])))
            if field in ("spec", "brem_wide"):
                assert scale > 0, f"parity fixture must exercise {field}"
            # Two bin-mean Fourier approximations can differ by their combined
            # peak-normalized error. Keep a tighter gate on additive continua.
            tolerance = 1e-5 if field == "spec" else 1e-10
            delta = np.max(np.abs(a[field] - b[field]))
            assert delta <= tolerance * scale, f"{a_name}/{b_name} {field}: {delta=} {scale=}"


@pytest.mark.slow
def test_cuda_rocm_shard_scoring_parity():
    scheduler = os.environ.get("PYRITE_MIXED_GPU_SCHEDULER_FILE")
    shared_root = os.environ.get("PYRITE_MIXED_GPU_ARTIFACT_ROOT")
    if not scheduler and not shared_root:
        pytest.skip("requires a live CUDA/ROCm Dask cluster and shared artifact root")
    assert scheduler and shared_root, "set both PYRITE_MIXED_GPU_* settings"
    distributed = pytest.importorskip("distributed")

    # Dask serializes this local function by value. A scheduler or worker
    # launched with the Dask CLI need not be able to import our test package.
    def homogeneous_reference(case, backend):
        gpu.require_worker_backend(backend)
        realization = TransportRealization(
            scoring="gpu", reduction="shard-sum", shard_electrons=_SHARD_SIZE
        )
        return shard_scoring.run_case_shard_scored(bind_realization(case, realization))

    with (
        distributed.Client(scheduler_file=scheduler) as client,
        TemporaryDirectory(prefix="mixed-parity-", dir=Path(shared_root).resolve()) as root,
    ):
        gpu.require_worker_pools(client)
        case = _fixed_case()
        references = {
            backend: client.submit(
                homogeneous_reference, case, backend, resources=gpu.worker_resources(backend)
            )
            for backend in ("cuda", "rocm")
        }
        results = {backend: future.result(timeout=180) for backend, future in references.items()}
        executor = _executor(root, client, client.scheduler.address)
        [reference] = executor.execute([case])
        results["mixed"] = executor.store.load(reference)
        _assert_cross_vendor_parity(results)
