"""Run ownership tests use real threads but no numerical or device operations."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

import pytest

from pyrite import _device_access as access
from pyrite.montecarlo.runner import _thread_run


@access.guard_runner_entry
def public_entry():
    return "ordinary"


@access.guard_transport_entry
def transport_entry():
    return "transport"


@access.guard_scoring_entry
def scoring_entry():
    return "score"


def _attempt_lease():
    with access.exclusive_runner_scope():
        pytest.fail("unexpected lease acquisition")


def test_lease_from_outer_entry_and_worker_context():
    def transport():
        with access.cpu_transport_worker_scope():
            assert transport_entry() == "transport"
            with pytest.raises(access.DeviceOwnershipError, match="non-transport"):
                scoring_entry()
        return "done"

    with access.runner_entry_scope(), access.exclusive_runner_scope():
        assert scoring_entry() == "score"
        with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
            public_entry()
        with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
            transport_entry()
        with ThreadPoolExecutor(max_workers=2) as pool:
            ctx = copy_context()
            assert pool.submit(ctx.run, transport).result(timeout=5) == "done"
            with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
                pool.submit(transport).result(timeout=5)
            with pytest.raises(access.DeviceOwnershipError, match="exclusive GPU coordinator"):
                pool.submit(access.require_device_access, "upload").result(timeout=5)
    assert public_entry() == "ordinary"


def test_competing_ordinary_entry_blocks_lease_not_other_ordinary_calls():
    entered, release = Event(), Event()

    @access.guard_runner_entry
    def hold():
        entered.set()
        assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(hold)
        try:
            assert entered.wait(timeout=5)
            assert public_entry() == "ordinary"
            with pytest.raises(access.DeviceOwnershipError, match="idle interpreter"):
                _attempt_lease()
        finally:
            release.set()
        future.result(timeout=5)
    with access.exclusive_runner_scope():
        assert scoring_entry() == "score"


def test_nested_lease_and_reentrant_public_entry_refused():
    with access.exclusive_runner_scope():
        with pytest.raises(access.DeviceOwnershipError, match="idle interpreter"):
            _attempt_lease()
        with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
            public_entry()


def test_lease_unwinds_after_exception():
    def fail():
        with access.exclusive_runner_scope():
            raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        fail()
    assert public_entry() == "ordinary"


def test_runner_scope_preflight_failure_unwinds(monkeypatch):
    def invalid(_workers, _lanes=1, **_):
        raise ValueError("invalid native runtime")

    monkeypatch.setattr(_thread_run, "validate_thread_runtime", invalid)

    def attempt():
        with _thread_run.thread_run_scope(2):
            pytest.fail("invalid runtime admitted")

    with pytest.raises(ValueError, match="invalid native runtime"):
        attempt()
    assert public_entry() == "ordinary"


def test_environment_mutation_detected(monkeypatch):
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers, lanes=1, **_: "omp")

    def change():
        with _thread_run.thread_run_scope(2):
            monkeypatch.setenv("PYRITE_TEST_THREAD_ENV", "changed")

    with pytest.raises(access.DeviceOwnershipError, match="PYRITE_TEST_THREAD_ENV"):
        change()
    assert public_entry() == "ordinary"


def test_environment_mutation_does_not_replace_primary_error(monkeypatch):
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers, lanes=1, **_: "omp")

    def fail():
        with _thread_run.thread_run_scope(2):
            monkeypatch.setenv("PYRITE_TEST_THREAD_ENV", "changed")
            raise ValueError("original error")

    with pytest.raises(ValueError, match="original error") as caught:
        fail()
    assert any("PYRITE_TEST_THREAD_ENV" in note for note in caught.value.__notes__)
    assert public_entry() == "ordinary"


def test_environment_check_is_available_before_publication(monkeypatch):
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers, lanes=1, **_: "omp")
    with _thread_run.thread_run_scope(2) as check:
        check()
        with monkeypatch.context() as scoped:
            scoped.setenv("PYRITE_TEST_THREAD_ENV", "changed")
            with pytest.raises(access.DeviceOwnershipError, match="PYRITE_TEST_THREAD_ENV"):
                check()
        check()


def test_material_save_refused_before_catalog_writes(tmp_path):
    """A save rebinds the default catalog, which live transport workers read."""
    from pyrite.materials import save_material

    target = tmp_path / "catalog"

    def save():
        save_material(None, catalog=target)

    with access.exclusive_runner_scope():
        with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
            save()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
                pool.submit(save).result(timeout=5)
    assert not target.exists()
    with pytest.raises(TypeError, match="build_medium"):
        save()


def _lane_device_access():
    with access.scoring_lane_scope():
        access.require_device_access("score")
        assert scoring_entry() == "score"
    with pytest.raises(access.DeviceOwnershipError, match="exclusive GPU coordinator"):
        access.require_device_access("score after the lane scope")
    return "lane"


def test_scoring_lane_scores_only_inside_its_lease():
    with pytest.raises(access.DeviceOwnershipError, match="active exclusive lease"):
        with access.scoring_lane_scope():
            pytest.fail("a lane registered without a lease")
    with access.exclusive_runner_scope(), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(copy_context().run, _lane_device_access).result(timeout=5) == "lane"
        # A thread without the coordinator's context cannot become a lane.
        with pytest.raises(access.DeviceOwnershipError, match="active exclusive lease"):
            pool.submit(_lane_device_access).result(timeout=5)
        with pytest.raises(access.DeviceOwnershipError, match="coordinator"):
            with access.scoring_lane_scope():
                pytest.fail("the coordinator registered as its own lane")


def test_transport_worker_cannot_become_a_lane():
    def worker():
        with access.cpu_transport_worker_scope(), access.scoring_lane_scope():
            pytest.fail("a transport worker registered as a lane")

    with access.exclusive_runner_scope(), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(access.DeviceOwnershipError, match="CPU transport worker"):
            pool.submit(copy_context().run, worker).result(timeout=5)


def test_lanes_cannot_nest():
    def nested():
        with access.scoring_lane_scope(), access.scoring_lane_scope():
            pytest.fail("nested lane scope")

    with access.exclusive_runner_scope(), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(access.DeviceOwnershipError, match="cannot nest"):
            pool.submit(copy_context().run, nested).result(timeout=5)


def test_lease_refuses_to_exit_with_a_live_lane():
    entered, release = Event(), Event()

    def lane():
        with access.scoring_lane_scope():
            entered.set()
            assert release.wait(5)

    futures = []

    def lease_with_live_lane(pool):
        with access.exclusive_runner_scope():
            futures.append(pool.submit(copy_context().run, lane))
            assert entered.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(access.DeviceOwnershipError, match="live scoring lanes"):
            lease_with_live_lane(pool)
        release.set()
        futures[0].result(timeout=5)
    # The refused release keeps the lease held rather than racing live work.
    assert access._lease is not None
    access._owner = access._lease = None
