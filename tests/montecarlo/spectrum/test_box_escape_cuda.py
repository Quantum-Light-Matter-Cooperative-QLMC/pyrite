"""The #2013 host-fed box kernel, compiled on CPU and compared to the array path.

Validation: segment-escape-average, finite-transverse-crystal
"""

import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite._device_constants import case_constants_scope
from pyrite.montecarlo.groove import blazed_groove_spec
from pyrite.montecarlo.spectrum import _prism_exit_cuda as prism
from pyrite.montecarlo.spectrum import segment_escape as escape
from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces

_DIRECTIONS = ((1, 0, 0), (1, 0, -0.02), (1, 1, 1), (-0.5, 0.31, -0.9), (1e-13, 1, -0.51))


def _box():
    rng = np.random.default_rng(2013)
    mid = rng.uniform([-2.1, -2.1, -0.1], [2.1, 2.1, 4.1], size=(131, 3))
    velocity = rng.normal(size=mid.shape)
    length = rng.uniform(0.0, 3.0, size=mid.shape[0])
    # Coincident cuts at a corner, parallel face distances, a zero-length
    # segment, exit through a face at the start, and a grazing ray on x-max.
    mid[:5] = [[0, 0, 2], [0, 0.5, 2], [1, 0, 2], [0, 0, 0.5], [2, 0, 2]]
    velocity[:5] = [[1, 0, -1], [0, 0, 1], [1, 1, 0], [0, 0, 1], [0, 0, 1]]
    velocity /= np.linalg.norm(velocity, axis=1, keepdims=True)
    length[:5] = [1, 1, 0, 1, 1]
    return dict(
        r_mid=mid,
        v_hat=velocity,
        L_ang=length,
        crystal_width_ang=4.0,
        crystal_height_ang=4.0,
        thickness_ang=4.0,
    )


@pytest.fixture(scope="module")
def host_kernel(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    build = tmp_path_factory.mktemp("prism")
    source = build / "prism.cpp"
    library = build / "prism.so"
    source.write_text(
        """
        #include <cmath>
        using std::isnan;
        #define __global__
        #define __longlong_as_double(x) INFINITY
        struct Dim { long long x; };
        const Dim blockIdx = {0}, blockDim = {128};
        extern "C" { Dim threadIdx; }
        """
        + prism._BOX_SOURCE
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
    )
    module = ctypes.CDLL(str(library))
    thread = ctypes.c_longlong.in_dll(module, "threadIdx")
    call = module.pyrite_box_pieces
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    call.argtypes = [ptr] * 3 + [ctypes.c_longlong, ctypes.c_int] + [ctypes.c_double] * 9 + [ptr]
    call.restype = None

    def launch(grid, block, args):
        for i in range(grid[0] * block[0]):
            thread.value = i
            call(*args)

    return launch


class _HostCUDA:
    __name__ = "cupy"
    cuda = SimpleNamespace(runtime=SimpleNamespace(is_hip=False))

    def __getattr__(self, key):
        return getattr(np, key)


def _array_path(call, *args, **kwargs):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(escape, "fused_box_prism", lambda *_: False)
        return call(*args, **kwargs)


def _compare(xp, direction, index, *, resident=False):
    segments = _box()
    n = np.asarray(direction) / np.linalg.norm(direction)
    reference = _array_path(escape.segment_escape_paths, segments, index, n, xp=xp)
    if resident:
        device = {k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in segments.items()}
        actual = escape.segment_escape_paths(device, index, n, xp=xp)
    else:
        with case_constants_scope():
            actual = escape.segment_escape_paths(segments, index, n, xp=xp)
    for value, expected in zip(actual, reference, strict=True):
        assert value.dtype == expected.dtype
        assert value.shape == expected.shape
        assert value.tobytes() == expected.tobytes()


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_host_fused_box_piece_parity(monkeypatch, host_kernel, real):
    monkeypatch.setattr(escape, "REAL", real)
    monkeypatch.setattr(prism, "scorer_host_claims_active", lambda: True)
    launches = []

    def kernel(xp):
        launches.append(xp)
        return host_kernel

    monkeypatch.setattr(prism, "_box_kernel", kernel)
    xp = _HostCUDA()
    for direction in _DIRECTIONS:
        _compare(xp, direction, np.arange(130, -1, -1))
    _compare(xp, (1, 0, 1), np.array([], dtype=int))
    assert launches == [xp] * len(_DIRECTIONS)


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_resident_fused_box_piece_parity_without_scorer(monkeypatch, host_kernel, real):
    """Device-resident rows take the fused kernel outside a host-fed scorer."""
    monkeypatch.setattr(escape, "REAL", real)
    monkeypatch.setattr(prism, "scorer_host_claims_active", lambda: False)
    launches = []

    def kernel(xp):
        launches.append(xp)
        return host_kernel

    monkeypatch.setattr(prism, "_box_kernel", kernel)
    xp = _HostCUDA()
    for direction in _DIRECTIONS:
        _compare(xp, direction, np.arange(130, -1, -1), resident=True)
    assert launches == [xp] * len(_DIRECTIONS)


def test_host_rows_without_scorer_keep_array_path():
    segments = _box()
    n = np.asarray(_DIRECTIONS[2]) / np.linalg.norm(_DIRECTIONS[2])

    class _Device:
        __name__ = "cupy"
        cuda = _HostCUDA.cuda
        ndarray = type("DeviceArray", (), {})

    assert not prism.fused_box_prism(segments, n, _Device())
    assert not prism.host_fed_prism(segments, n, _HostCUDA())


@pytest.mark.parametrize("resident", [True, False])
def test_identity_box_expansion_retains_fraction_and_clock(monkeypatch, host_kernel, resident):
    xp = _HostCUDA()
    if not resident:
        xp.ndarray = type("DeviceArray", (), {})
    monkeypatch.setattr(prism, "scorer_host_claims_active", lambda: not resident)
    monkeypatch.setattr(escape, "REAL", np.float64)
    monkeypatch.setattr(prism, "_box_kernel", lambda _: host_kernel)
    # The first row crosses a face switch within the discarded sliver.
    segments = dict(
        r_mid=np.array([[0.5 - 2e-13, 0.0, 2.0], [1.0, 0.0, 2.0]]),
        v_hat=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        L_ang=np.array([1.0, 0.1]),
        E_keV=np.array([30.0, 29.0]),
        t_ang=np.array([8.0, 11.0]),
        crystal_width_ang=4.0,
        crystal_height_ang=4.0,
        thickness_ang=4.0,
    )
    original = {k: v.copy() for k, v in segments.items() if isinstance(v, np.ndarray)}
    n = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    padded = _array_path(escape.segment_escape_pieces, segments, n, xp=xp)
    assert padded[0][0, 0] < 1.0
    reference, *_ = _array_path(expand_escape_pieces, segments, n, keep_f64=True, xp=xp)
    assert reference["L_ang"].size == 2 and reference["r_mid_f64"][0, 0] != original["r_mid"][0, 0]
    monkeypatch.setattr(xp, "bincount", lambda *a, **kw: pytest.fail("identity gather"))
    with case_constants_scope():
        pieces, *_ = expand_escape_pieces(segments, n, keep_f64=True, xp=xp)
        actual = escape.segment_escape_pieces(segments, n, xp=xp)
    for value, expected in zip(actual, padded, strict=True):
        assert value.dtype == expected.dtype and value.shape == expected.shape
        assert value.tobytes() == expected.tobytes()
    for key, array in reference.items():
        if isinstance(array, np.ndarray):
            np.testing.assert_array_equal(pieces[key], array)
    for key, src in original.items():
        np.testing.assert_array_equal(segments[key], src)


@pytest.mark.parametrize("rows", [0, 131])
@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_padded_box_empty_and_split_faces(monkeypatch, host_kernel, rows, real):
    monkeypatch.setattr(escape, "REAL", real)
    monkeypatch.setattr(prism, "_box_kernel", lambda _: host_kernel)
    xp = _HostCUDA()
    segments = {k: v[:rows] if isinstance(v, np.ndarray) else v for k, v in _box().items()}
    n = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    expected = _array_path(escape.segment_escape_pieces, segments, n, xp=xp)
    actual = escape.segment_escape_pieces(segments, n, xp=xp)
    assert actual[0].shape[1] > 1 if rows else actual[0].shape == (0, 1)
    for value, ref in zip(actual, expected, strict=True):
        assert value.dtype == ref.dtype and value.shape == ref.shape
        assert value.tobytes() == ref.tobytes()


@pytest.mark.parametrize(
    "options",
    [
        {"layers": [(0.0, 1.0, None), (1.0, 4.0, None)]},
        {"groove": blazed_groove_spec(20_000.0, np.pi / 2, np.pi / 4, np.pi)},
    ],
)
def test_non_box_single_piece_keeps_general_layout(monkeypatch, options):
    xp = _HostCUDA()
    segments = {k: v[2:3] if isinstance(v, np.ndarray) else v for k, v in _box().items()}
    n = np.array([0.0, 0.0, 1.0])
    expected = escape.segment_escape_pieces(segments, n, **options)
    assert expected[0].shape == (1, 1)
    monkeypatch.setattr(escape, "fused_box_prism", lambda *_: pytest.fail("not a bare box"))
    actual = escape.segment_escape_pieces(segments, n, xp=xp, **options)
    for value, ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, ref, strict=True)


@pytest.mark.hardware
@pytest.mark.skipif(BACKEND.name != "cuda", reason="requires CUDA scoring")
def test_cuda_host_fed_box_piece_and_gradient_parity(monkeypatch):
    xp = BACKEND.xp
    monkeypatch.setattr(prism, "scorer_host_claims_active", lambda: True)
    for direction in _DIRECTIONS:
        _compare(xp, direction, xp.arange(130, -1, -1))
        segments = _box()
        n = np.asarray(direction) / np.linalg.norm(direction)
        reference = _array_path(escape.segment_escape_gradient, segments, n, xp=xp)
        with case_constants_scope():
            gradient = escape.segment_escape_gradient(segments, n, xp=xp)
        assert gradient.tobytes() == reference.tobytes()


@pytest.mark.hardware
@pytest.mark.skipif(BACKEND.name != "cuda", reason="requires CUDA scoring")
@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_cuda_resident_box_piece_and_gradient_parity(monkeypatch, real):
    xp = BACKEND.xp
    monkeypatch.setattr(escape, "REAL", real)
    monkeypatch.setattr(prism, "scorer_host_claims_active", lambda: False)
    for direction in _DIRECTIONS:
        _compare(xp, direction, xp.arange(130, -1, -1), resident=True)
        _compare(xp, direction, xp.arange(0), resident=True)
        segments = {k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in _box().items()}
        n = np.asarray(direction) / np.linalg.norm(direction)
        reference = _array_path(escape.segment_escape_gradient, segments, n, xp=xp)
        gradient = escape.segment_escape_gradient(segments, n, xp=xp)
        assert gradient.tobytes() == reference.tobytes()
