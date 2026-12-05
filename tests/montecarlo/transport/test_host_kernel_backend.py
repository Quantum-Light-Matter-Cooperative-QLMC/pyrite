"""Backend selection for host counter draws, prism exits and continuation copies."""

from unittest.mock import Mock

import numpy as np
import pytest
from numba import get_num_threads

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.montecarlo.geometry import first_prism_exit
from pyrite.montecarlo.transport._continuation_join import _copy_bytes, _copy_runs
from pyrite.montecarlo.transport.kinematics import counter_normals, counter_uniforms


def _prism():
    # A shared direction and non-contiguous origins exercise normalization.
    return first_prism_exit(
        np.ones((4, 6))[:, ::2],
        np.array([0.25, 0.0, 1.0]),
        z_min_ang=0.0,
        z_max_ang=7.0,
        width_ang=4.0,
        height_ang=6.0,
    )


def _runs():
    dst = np.full((9, 2), -1.0, dtype=np.float32)
    src = np.arange(24, dtype=np.float32).reshape(12, 2)
    assert (
        _copy_runs(dst, src, np.array([6, 0, 3]), np.array([2, 5, 0]), np.array([2, 1, 3])) is None
    )
    return (dst,)


def _bytes():
    size = (2 << 20) + 3
    src = np.arange(size, dtype=np.uint8)
    dst = np.zeros_like(src)
    assert _copy_bytes(dst, src) is None
    return (dst,)


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("counter_uniforms", lambda: (counter_uniforms(99, 23, 5, start=2**64 - 2),)),
        ("special_counter_normals", lambda: (counter_normals(99, 23, 5, start=2**64 - 2),)),
        ("geometry_first_prism_exit", _prism),
        ("continuation_copy_runs", _runs),
        ("continuation_copy_bytes", _bytes),
    ],
)
def test_host_selector(monkeypatch, twin, call):
    spy = Mock(wraps=getattr(_native, twin))
    monkeypatch.setattr(_native, twin, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    if twin == "special_counter_normals" and not native_rounding_verified("scipy"):
        spy.assert_not_called()
    else:
        spy.assert_called_once()
    if twin.startswith("continuation_"):
        assert spy.call_args.kwargs["threads"] == get_num_threads()
    for a, e in zip(actual, expected, strict=True):
        assert (type(a), a.shape, a.dtype, a.flags.c_contiguous) == (
            type(e),
            e.shape,
            e.dtype,
            e.flags.c_contiguous,
        )
        assert a.tobytes() == e.tobytes()


def test_counter_normals_keep_the_reference_where_rounding_is_unverified(monkeypatch):
    spy = Mock(wraps=_native.special_counter_normals)
    monkeypatch.setattr(_native, "special_counter_normals", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = counter_normals(99, 23, 5)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(
        native_reference, "_verified", frozenset(native_reference.SITE_PROBES) - {"scipy"}
    )
    assert counter_normals(99, 23, 5).tobytes() == expected.tobytes()
    spy.assert_not_called()


@pytest.mark.parametrize("draw", [counter_uniforms, counter_normals])
@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_counter_validation(monkeypatch, draw, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    with pytest.raises(ValueError, match="^counter_uniforms needs a non-negative start and count$"):
        draw(99, 2, 1, start=-1)
    assert draw(99, 2, -5).shape == (2, 0)


def test_prism_float32_fallback(monkeypatch):
    spy = Mock(side_effect=AssertionError("float32 origins must stay in Numba"))
    monkeypatch.setattr(_native, "geometry_first_prism_exit", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    r = np.ones((2, 3), dtype=np.float32)
    distances, _ = first_prism_exit(r, r, z_min_ang=0.0, z_max_ang=5.0)
    assert distances.dtype == np.float32
    spy.assert_not_called()
