"""Continuation copy parity adapted from Ferrite 56dc57a7607b."""

import os

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.transport import _continuation_join, continuation


@pytest.fixture(scope="module")
def native():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_CONTINUATION") != "1":
        pytest.importorskip("_pyrite_ferrite")
    return load_native_cpu(force=True)


@pytest.mark.parametrize("threads", [1, 3])
def test_run_copy_preserves_gaps_and_row_bytes(native, threads):
    src = np.arange(30, dtype=np.uint8).reshape(10, 3)
    dst = np.full((8, 3), 255, dtype=np.uint8)
    want = dst.copy()
    want[6:8] = src[1:3]
    want[1:4] = src[3:6]
    native.continuation_copy_runs(
        dst.ravel(),
        src.ravel(),
        np.array([6, 1, 8], dtype=np.int64),
        np.array([1, 3, 10], dtype=np.int64),
        np.array([2, 3, 0], dtype=np.int64),
        row_bytes=3,
        threads=threads,
    )
    np.testing.assert_array_equal(dst, want)


def test_run_copy_writes_overlaps_in_original_order(native):
    dst = np.zeros(3, dtype=np.uint8)
    native.continuation_copy_runs(
        dst,
        np.array([1, 2, 3, 4], dtype=np.uint8),
        np.array([1, 0], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        np.array([2, 2], dtype=np.int64),
        threads=3,
    )
    np.testing.assert_array_equal(dst, [3, 4, 2])


@pytest.mark.parametrize(
    ("base", "starts", "counts"),
    [
        ([0, 4], [0, 0], [1, 1]),
        ([0, 0], [0, 4], [1, 1]),
        ([0, -1], [0, 0], [1, 1]),
        ([0, 0], [0, -1], [1, 1]),
        ([0, 0], [0, 0], [1, -1]),
        ([0, 0], [0, 0], [1, 2**63 - 1]),
        ([0, 0], [0, 0], [1]),
    ],
)
def test_invalid_run_leaves_target_untouched(native, base, starts, counts):
    dst = np.zeros(8, dtype=np.uint8)
    src = np.ones_like(dst)
    tables = [np.array(table, dtype=np.int64) for table in (base, starts, counts)]
    with pytest.raises(ValueError, match="run"):
        native.continuation_copy_runs(dst, src, *tables, row_bytes=2)
    np.testing.assert_array_equal(dst, 0)


@pytest.mark.parametrize("threads", [1, 3])
def test_byte_copy_including_partial_last_block(native, threads):
    src = np.random.default_rng(4219).integers(0, 256, (2 << 20) + 3, dtype=np.uint8)
    for values in (src[:0], src[:1], src):
        dst = np.zeros_like(values)
        native.continuation_copy_bytes(dst, values, threads=threads)
        np.testing.assert_array_equal(dst, values)
    with pytest.raises(ValueError, match="same size"):
        native.continuation_copy_bytes(dst, src[1:])
    with pytest.raises(ValueError, match="positive"):
        native.continuation_copy_bytes(dst, src, threads=0)


def test_byte_copy_rejects_overlapping_external_views(native):
    backing = bytearray(range(10))
    dst = np.frombuffer(memoryview(backing)[:8], dtype=np.uint8)
    src = np.frombuffer(memoryview(backing)[2:], dtype=np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        native.continuation_copy_bytes(dst, src)
    assert backing == bytearray(range(10))


@pytest.mark.parametrize("staged", [False, True])
def test_numpy_assembly_exercises_native_dispatch(native, monkeypatch, staged):
    chunks = [(np.array([2, 0]), np.array([1, 1])), (np.array([0, 2]), np.array([2, 1]))]
    rows_total = np.array([3, 0, 2], dtype=np.int64)
    bits = np.array(
        [0x8000000000000000, 0x7FF8000000001234, 1, 0x7FF0000000000000, 2], dtype=np.uint64
    )
    values = bits.view(np.float64)
    wide = np.column_stack((values, values[::-1]))
    columns = (values, wide)
    native_copy = native.continuation_copy_runs
    calls = []

    def tracked(*args, **kwargs):
        calls.append(kwargs["row_bytes"])
        return native_copy(*args, **kwargs)

    monkeypatch.setattr(native, "continuation_copy_runs", tracked)
    for enabled in ("0", "1"):
        monkeypatch.setenv("PYRITE_FERRITE_CONTINUATION", enabled)
        targets = tuple(np.empty_like(column) for column in columns)
        retained = [(values[:2], wide[:2]), (values[2:], wide[2:])]
        assert (
            continuation._assemble(
                np, chunks, rows_total, retained, columns, targets, 5, staged, False
            )
            is None
        )
        assert retained == []
        expect = [1, 2, 3, 0, 4]
        for actual, source in zip(targets, columns, strict=True):
            np.testing.assert_array_equal(actual.view(np.uint64), source[expect].view(np.uint64))
        assert calls == ([8, 8, 16, 16] if enabled == "1" else [])


def test_disabled_route_does_not_load_wheel(monkeypatch):
    monkeypatch.delenv("PYRITE_FERRITE_CONTINUATION", raising=False)
    assert _continuation_join._host_run_copy() is _continuation_join._copy_runs
    monkeypatch.setenv("PYRITE_FERRITE_CONTINUATION", "1")
    assert _continuation_join._host_run_copy(qualify_native=False) is _continuation_join._copy_runs
