"""Same-machine bit parity for the Rust host geometry and continuation kernels.

ADR-0024: each `pyrite._native` function must reproduce its Numba twin bit
for bit on the same machine. Distances go through `assert_same_bits`; face
ids and copied bytes through array equality.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.geometry import _first_prism_exit_numba
from pyrite.montecarlo.transport._continuation_join import _copy_bytes, _copy_runs
from tests.helpers.native_parity import assert_same_bits

Z_MIN, Z_MAX, WIDTH, HEIGHT = -10.0, 25.0, 4.0, 6.0


def _check_prism_exit(r, d, finite_xy):
    """Compare the native loop with `_first_prism_exit_numba` for one geometry."""
    width = WIDTH if finite_xy else 0.0
    height = HEIGHT if finite_xy else 0.0
    got_dist, got_faces = _native.geometry_first_prism_exit(
        r, d, Z_MIN, Z_MAX, finite_xy, width, height
    )
    want_dist, want_faces = _first_prism_exit_numba(r, d, Z_MIN, Z_MAX, finite_xy, width, height)
    assert_same_bits(got_dist, want_dist)
    np.testing.assert_array_equal(got_faces, want_faces)


def test_first_prism_exit_random_rays():
    rng = np.random.default_rng(4214)
    r = rng.uniform(-8.0, 30.0, (2000, 3))
    d = rng.normal(size=(2000, 3))
    for finite_xy in (True, False):
        _check_prism_exit(r, d, finite_xy)


def test_first_prism_exit_zero_direction_components():
    rng = np.random.default_rng(4215)
    n = 512
    d = rng.normal(size=(n, 3))
    d[rng.random((n, 3)) < 0.3] = 0.0  # sprinkle exact zeros over all components
    d[0] = 0.0  # a ray nominating no face at all
    d[1] = [1.0, 0.0, 0.0]
    d[2] = [0.0, -1.0, 0.0]
    d[3] = [0.0, 0.0, 1.0]
    r = rng.uniform(-8.0, 30.0, (n, 3))
    for finite_xy in (True, False):
        _check_prism_exit(r, d, finite_xy)


def test_first_prism_exit_origins_on_and_beyond_each_face():
    rng = np.random.default_rng(4216)
    x_min, x_max = -WIDTH / 2, WIDTH / 2
    y_min, y_max = -HEIGHT / 2, HEIGHT / 2
    origins = []
    for coord, value in (
        (0, x_min),
        (0, x_max),
        (1, y_min),
        (1, y_max),
        (2, Z_MIN),
        (2, Z_MAX),
        (0, x_min - 1.0),
        (0, x_max + 1.0),
        (1, y_min - 1.0),
        (1, y_max + 1.0),
        (2, Z_MIN - 1.0),
        (2, Z_MAX + 1.0),
    ):
        p = rng.uniform(-1.0, 1.0, 3)
        p[coord] = value
        origins.append(p)
    r = np.array(origins)
    d = rng.normal(size=(r.shape[0], 3))
    for finite_xy in (True, False):
        _check_prism_exit(r, d, finite_xy)


def test_first_prism_exit_rejects_fortran_order_r():
    rng = np.random.default_rng(4217)
    r = np.asfortranarray(rng.normal(size=(8, 3)))
    d = rng.normal(size=(8, 3))
    with pytest.raises(ValueError, match="r.*C-contiguous"):
        _native.geometry_first_prism_exit(r, d, Z_MIN, Z_MAX, True, WIDTH, HEIGHT)


def _random_runs(rng, dst_len, src_len, n_runs):
    """Non-overlapping destination runs, all inside `dst` and `src`."""
    length = rng.integers(0, 8, n_runs).astype(np.int64)
    dst_start = np.zeros(n_runs, dtype=np.int64)
    position = 0
    for i in range(n_runs):
        dst_start[i] = position
        position += int(length[i]) + int(rng.integers(0, 3))
    if position > dst_len:
        dst_start = dst_start[: max(0, n_runs // 2)]
        length = length[: dst_start.size]
    src_start = np.array([rng.integers(0, src_len - int(n) + 1) for n in length], dtype=np.int64)
    return dst_start, src_start, length


@pytest.mark.parametrize("threads", [1, 3])
def test_copy_runs(threads):
    rng = np.random.default_rng(4218)
    for dst_len, src_len, n_runs in ((64, 48, 16), (1, 1, 1), (7, 100, 5)):
        src = rng.integers(0, 256, src_len).astype(np.uint8)
        dst_start, src_start, length = _random_runs(rng, dst_len, src_len, n_runs)
        got = np.zeros(dst_len, dtype=np.uint8)
        want = np.zeros(dst_len, dtype=np.uint8)
        _native.continuation_copy_runs(got, src, dst_start, src_start, length, threads=threads)
        _copy_runs(want, src, dst_start, src_start, length)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("threads", [1, 3])
def test_copy_bytes(threads):
    rng = np.random.default_rng(4219)
    for n in (0, 1, 4096, (2 << 20) + 3):
        src = rng.integers(0, 256, n).astype(np.uint8)
        got = np.zeros(n, dtype=np.uint8)
        want = np.zeros(n, dtype=np.uint8)
        _native.continuation_copy_bytes(got, src, threads=threads)
        _copy_bytes(want, src)
        np.testing.assert_array_equal(got, want)


def test_native_copy_runs_keeps_serial_order_for_overlap():
    dst = np.zeros(3, dtype=np.uint8)
    src = np.array([1, 2, 3, 4], dtype=np.uint8)
    _native.continuation_copy_runs(
        dst, src, np.array([1, 0]), np.array([0, 2]), np.array([2, 2]), threads=3
    )
    np.testing.assert_array_equal(dst, [3, 4, 2])


def test_copy_runs_out_of_range_raises_value_error():
    src = np.arange(8, dtype=np.uint8)
    dst = np.zeros(8, dtype=np.uint8)
    cases = [
        (
            np.array([8], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
        ),
        (
            np.array([0], dtype=np.int64),
            np.array([7], dtype=np.int64),
            np.array([2], dtype=np.int64),
        ),
        (
            np.array([-1], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
        ),
        (
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([-1], dtype=np.int64),
        ),
    ]
    for dst_start, src_start, length in cases:
        with pytest.raises(ValueError):
            _native.continuation_copy_runs(dst, src, dst_start, src_start, length)


def test_copy_runs_mismatched_run_tables_raise_value_error():
    src = np.arange(8, dtype=np.uint8)
    dst = np.zeros(8, dtype=np.uint8)
    with pytest.raises(ValueError, match="length"):
        _native.continuation_copy_runs(
            dst,
            src,
            np.zeros(2, dtype=np.int64),
            np.zeros(2, dtype=np.int64),
            np.zeros(3, dtype=np.int64),
        )


def test_copy_bytes_size_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        _native.continuation_copy_bytes(np.zeros(4, dtype=np.uint8), np.zeros(5, dtype=np.uint8))


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
