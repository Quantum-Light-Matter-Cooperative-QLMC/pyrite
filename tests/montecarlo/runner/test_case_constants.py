"""Per-case reuse of immutable scoring inputs across blocks and shards (#2012)."""

import threading

import numpy as np
import pytest

from pyrite import _device_constants as constants
from pyrite._device_constants import (
    CaseConstants,
    active_case_constants,
    adopt_case_constants,
    case_constant,
    case_constants_scope,
    drop_case_constants,
)


def _counting_build(calls):
    def build():
        calls.append(1)
        return np.arange(4.0)

    return build


def test_without_a_scope_every_call_builds():
    calls = []
    first = case_constant("k", (), 1, _counting_build(calls))
    second = case_constant("k", (), 1, _counting_build(calls))
    assert len(calls) == 2 and first is not second


def test_a_scope_builds_once_per_key_and_anchor_and_releases_on_exit():
    calls, anchor, other = [], object(), object()
    with case_constants_scope() as scope:
        a = case_constant("k", (anchor,), 1, _counting_build(calls))
        assert case_constant("k", (anchor,), 1, _counting_build(calls)) is a
        case_constant("k", (other,), 1, _counting_build(calls))
        case_constant("k", (anchor,), 2, _counting_build(calls))
        assert (scope.hits, scope.misses, scope.nbytes) == (1, 3, 3 * a.nbytes)
    assert len(calls) == 3
    assert scope.closed and not scope._entries and not scope._tables
    assert active_case_constants() is None


def test_scope_is_released_when_scoring_fails():
    opened = []

    def score():
        with case_constants_scope() as scope:
            opened.append(scope)
            case_constant("k", (), 1, lambda: np.ones(3))
            raise RuntimeError("scorer failed")

    with pytest.raises(RuntimeError, match="scorer failed"):
        score()
    (scope,) = opened
    assert scope.closed and not scope._entries
    assert constants._SCOPE.get() is None


def test_nested_scopes_reuse_the_case_owner():
    with case_constants_scope() as outer:
        with case_constants_scope() as inner:
            assert inner is outer
        assert not outer.closed
    assert outer.closed


def test_other_threads_bypass_a_copied_scope():
    """Transport workers run in a copy of the coordinator's context."""
    import contextvars

    calls = []
    with case_constants_scope() as scope:
        context = contextvars.copy_context()
        worker = threading.Thread(
            target=context.run,
            args=(lambda: [case_constant("k", (), 1, _counting_build(calls)) for _ in range(2)],),
        )
        worker.start()
        worker.join()
        assert len(calls) == 2 and not scope._entries


def test_a_lane_adopts_only_its_own_scope_per_block():
    """A scoring lane (#2013) keeps one scope across blocks; adopting never closes it."""
    calls, errors = [], []
    with case_constants_scope() as coordinator:

        def lane():
            try:
                own = CaseConstants()
                for _block in range(3):
                    with adopt_case_constants(own):
                        assert active_case_constants() is own
                        case_constant("k", (), 1, _counting_build(calls))
                    assert active_case_constants() is None
                assert not own.closed and own.hits == 2
                with pytest.raises(RuntimeError, match="creating thread"):
                    with adopt_case_constants(coordinator):
                        pass
                own.close()
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        import contextvars

        worker = threading.Thread(target=contextvars.copy_context().run, args=(lane,))
        worker.start()
        worker.join()
    assert errors == [] and len(calls) == 1 and not coordinator._entries


def test_drop_keeps_the_scope_and_its_table_caches():
    with case_constants_scope() as scope:
        tables = scope.table_cache("plan", dict)
        tables["x"] = 1
        case_constant("k", (), 1, lambda: np.ones(3))
        drop_case_constants()
        assert not scope._entries and scope.nbytes == 0
        assert scope.table_cache("plan", dict) is tables


def test_shards_share_tables_and_match_unscoped_scoring(monkeypatch):
    """Shard scoring inside one case scope stages each constant once, bit for bit."""
    from pyrite.montecarlo.runner import shard_scoring
    from tests.montecarlo.runner.test_shard_scoring import _replay_case, _shards

    case = _replay_case()
    shards = _shards(case, 4)
    plan = shard_scoring.resolve_shard_plan(case, lambda: iter(shards))
    plain = [shard_scoring.score_history_shard(case, rows, plan) for rows in shards]
    with case_constants_scope() as scope:
        scoped = [shard_scoring.score_history_shard(case, rows, plan) for rows in shards]
        assert scope.hits > 0
        assert len(scope._tables) == 1
    for got, ref in zip(scoped, plain, strict=True):
        for left, right in zip(got["totals"], ref["totals"], strict=True):
            np.testing.assert_array_equal(left, right)
    assert scope.closed and not scope._entries


def test_a_failed_case_leaves_no_live_device_bytes():
    """Staged device constants die with their case scope, even on failure (CUDA/ROCm)."""
    from pyrite._backend import BACKEND

    cp = getattr(BACKEND, "cp", None)
    if cp is None:
        pytest.skip("needs a CuPy device backend")
    from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_table
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    table = load_bremsstrahlung_tables(["C"])["C"]
    pool = cp.get_default_memory_pool()
    cp.cuda.runtime.deviceSynchronize()
    before = pool.used_bytes()
    opened = []

    def score():
        with case_constants_scope() as scope:
            opened.append(scope)
            first = stage_bremslib_table(table)
            assert stage_bremslib_table(table) is first
            assert pool.used_bytes() > before and scope.nbytes > 0
            del first
            raise KeyboardInterrupt  # an interruption, not only an error

    with pytest.raises(KeyboardInterrupt):
        score()
    cp.cuda.runtime.deviceSynchronize()
    assert opened[0].closed and pool.used_bytes() == before


def test_case_array_keys_copies_by_bits_without_retaining_row_parents():
    from types import SimpleNamespace
    from weakref import ref

    ns = SimpleNamespace(asarray=lambda a, dtype: np.array(a, dtype=dtype, copy=True))
    vector = np.array([0.0, 0.5, 1.0])
    with case_constants_scope():
        parent = np.tile(vector, (100, 1))
        anchor = ref(parent)
        first = constants.case_array(ns, parent[3], np.float32)
        del parent
        assert anchor() is None
        assert constants.case_array(ns, vector.copy(), np.float32) is first
        assert constants.case_array(ns, vector, np.float64).dtype == np.float64
        vector[0] = -0.0
        assert np.signbit(constants.case_array(ns, vector, np.float32)[0])
        drop_case_constants()
        assert constants.case_array(ns, vector, np.float32) is not first
