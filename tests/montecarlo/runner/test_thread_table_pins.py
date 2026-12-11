"""Prepared table identity, cold-miss refusal and real concurrent reads."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._device_access import cpu_transport_worker_scope
from pyrite.montecarlo.transport import radiative_moment_transport as moments
from pyrite.montecarlo.transport._host_reservations import ReservationInvariantError
from pyrite.montecarlo.transport._thread_table_pins import (
    ThreadTablePins,
    lookup_thread_table,
    remember_thread_table,
)


def _read(family, key):
    with cpu_transport_worker_scope():
        return lookup_thread_table(family, key)


def test_pins_require_preparation_and_seal():
    pins = ThreadTablePins()
    with pins.activate():
        assert lookup_thread_table("shell", 1) is None
        original = np.ones(2)
        remembered = remember_thread_table("shell", 1, original, lambda x: x.copy())
        with pytest.raises(ReservationInvariantError, match="unsealed"):
            _read("shell", 1)
        pins.seal()
        assert _read("shell", 1) is remembered
        with pytest.raises(ReservationInvariantError, match="unprepared"):
            _read("shell", 2)
        with pytest.raises(ReservationInvariantError, match="sealed"):
            remember_thread_table("shell", 2, original, lambda x: x)
    assert lookup_thread_table("shell", 1) is None
    with pytest.raises(ReservationInvariantError, match="missing thread transport table pins"):
        _read("shell", 1)


def test_concurrent_moments_survive_lru_eviction(monkeypatch):
    monkeypatch.setattr(moments, "_cache", moments.OrderedDict())
    prepared = SimpleNamespace(
        energy_eV=[np.array([1000.0, 2000.0])],
        log_energy=[np.log([1000.0, 2000.0])],
        moments=[np.ones((2, 3))],
    )
    calls = []

    def build(*args, **kwargs):
        calls.append(1)
        return prepared

    monkeypatch.setattr(moments, "prepare_radiative_moments", build)
    tables = {
        "C": SimpleNamespace(
            key="table",
            digest="content",
            minimum_incident_energy_keV=1.0,
            maximum_incident_energy_keV=30.0,
        )
    }
    args = ([[("C", 1.0)]], tables, 1000.0, 2000.0, 500.0, (np.array([20.0]),))
    pins = ThreadTablePins()
    with pins.activate():
        original = moments.pack_transport_moments(*args)
        pins.seal()
        moments._cache.clear()
        barrier = Barrier(2, timeout=10)

        def read():
            with cpu_transport_worker_scope():
                barrier.wait()
                return moments.pack_transport_moments(*args)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(copy_context().run, read) for _ in range(2)]
            assert all(future.result(timeout=10) is original for future in futures)
        assert not original.flags.writeable
        assert calls == [1]
        with cpu_transport_worker_scope():
            with pytest.raises(ReservationInvariantError, match="unprepared"):
                moments.pack_transport_moments(*args[:-1], (np.array([21.0]),))
    assert not moments._cache


def test_key_hash_matches_legacy_bytes():
    import hashlib

    arrays = [np.arange(9).reshape(3, 3), np.zeros((0, 3)), np.arange(8)[::2]]
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        assert (
            hashlib.sha256(memoryview(contiguous)).digest()
            == hashlib.sha256(contiguous.tobytes()).digest()
        )


def test_shell_pins_snapshot_and_cold_refusal(monkeypatch):
    from collections import OrderedDict
    from dataclasses import dataclass

    from pyrite.montecarlo.transport import shell_transport as shell

    @dataclass(frozen=True)
    class Tables:
        soft_stopping_tables: tuple
        n_grid: np.ndarray

    source = Tables(((np.ones(2), np.ones(2)),), np.array([2]))
    monkeypatch.setenv("PYRITE_PREPARED_SHELL_CACHE", "")
    monkeypatch.setattr(shell, "_table_cache", OrderedDict())
    calls = []

    def build(*args, **kwargs):
        calls.append(1)
        return source

    monkeypatch.setattr(shell, "build_shell_inelastic_tables", build)
    args = (["carbon"], 100.0, [(np.array([1.0, 2.0]), np.array([3.0, 4.0]))], 1.0, 2.0)
    pins = ThreadTablePins()
    with pins.activate():
        table = shell.cached_shell_inelastic_tables(*args)
        pins.seal()
        assert table is not source
        assert source.n_grid.flags.writeable
        assert not table.n_grid.flags.writeable
        assert not table.soft_stopping_tables[0][0].flags.writeable
        shell._table_cache.clear()
        with cpu_transport_worker_scope():
            assert shell.cached_shell_inelastic_tables(*args) is table
            with pytest.raises(ReservationInvariantError, match="unprepared"):
                shell.cached_shell_inelastic_tables(*args[:-1], 3.0)
    assert calls == [1]


def test_case_source_snapshots_survive_loader_replacement(monkeypatch):
    from pyrite._bremslib_table import BremsLibBremsstrahlungTable
    from pyrite.montecarlo.runner import case_tables
    from pyrite.montecarlo.transport import stopping

    case = {"crystal": "carbon", "composition": [("C", 0.1)], "bremsstrahlung_model": "bremslib"}
    source = np.arange(3.0)
    stopping_source = source.copy() + 1.0
    raw_stopping = {
        "stopping_energy_eV": stopping_source,
        "stopping_eV_per_angstrom": stopping_source,
    }
    expected_logs = stopping.prepare_sbethe_stopping_table(raw_stopping)
    brem = BremsLibBremsstrahlungTable(6, "key", "digest", *([source] * 6))
    readers = (
        (case_tables._case_stopping_tables, "_load_case_stopping_tables", [raw_stopping]),
        (
            case_tables._case_elastic_kwargs,
            "_load_case_elastic_kwargs",
            {"elastic_tables": [[{"energy": source}]]},
        ),
        (case_tables._case_bremslib_tables, "_load_case_bremslib_tables", {"C": brem}),
    )

    def refused(_):
        pytest.fail("an admitted worker attempted source-table resolution")

    pins = ThreadTablePins()
    with pins.activate():
        for read, loader, value in readers:
            monkeypatch.setattr(case_tables, loader, lambda _, value=value: value)
            read(case)
            monkeypatch.setattr(case_tables, loader, refused)
        pins.seal()
        monkeypatch.setattr(stopping, "prepare_sbethe_stopping_table", refused)
        source[:] = -1
        stopping_source[:] = -1

        def read_all():
            with cpu_transport_worker_scope():
                stop, elastic, radiative = (read(case) for read, _, _ in readers)
                prepared = stopping.prepare_sbethe_stopping_tables(stop, 1)
                assert prepared[0] is stop[0]
                return (
                    *prepared[0],
                    elastic["elastic_tables"][0][0]["energy"],
                    radiative["C"].incident_energy_keV,
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(copy_context().run, read_all) for _ in range(2)]
            for future in futures:
                expected = (*expected_logs, np.arange(3.0), np.arange(3.0))
                for array, reference in zip(future.result(timeout=10), expected, strict=True):
                    assert np.array_equal(array, reference)
                    assert not array.flags.writeable
        with cpu_transport_worker_scope():
            with pytest.raises(ReservationInvariantError, match=r"unprepared.*sbethe"):
                case_tables._case_stopping_tables({**case, "crystal": "different"})

            # A film alone cannot serve a stack with the same first layer.
            stack = {
                **case,
                "abs_layers": [(0, 1, case["composition"]), (1, 2, [("Si", 0.05)])],
                "layer_radiators": [None, {"crystal": "silicon"}],
            }
            for read, _, _ in readers:
                with pytest.raises(ReservationInvariantError, match="unprepared"):
                    read(stack)
