"""Compound B1 preparation: real device-source cell and GPU scorer comparisons."""

import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _brem_compound_coefficients as coefficients
from pyrite.montecarlo.spectrum import _brem_compound_shared as compound
from pyrite.montecarlo.spectrum import _brem_cuda_p0 as p0
from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    _production_stats,
    fp64_fused_trial,
    try_fp64_spectrum,
)
from tests.montecarlo.spectrum.test_brem_compound_shared_1891 import _staged


def test_coefficients_are_explicit_and_require_support_preserving_compound(monkeypatch):
    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    assert _production_stats()["compound_coefficients"] is False
    for mode in (None, "shared", "generic", "split"):
        with (
            pytest.raises(ValueError, match="compound coefficients"),
            fp64_fused_trial(compound=mode, compound_coefficients=True),
        ):
            pass
    with fp64_fused_trial(compound="shared_each", compound_coefficients=True) as stats:
        assert stats["compound_coefficients"] is True
        assert stats["compound_coefficient_launches"] == 0
    assert _production_stats()["compound_coefficients"] is False


_WRAPPERS = r"""
extern "C" void prepare(const double* lo, const double* hi, const double* blend,
    const double* inv, double* a, double* b, unsigned char* admitted, long long n, int nr) {
    blockDim.x = 1;
    threadIdx.x = 0;
    for (blockIdx.x = 0; blockIdx.x < n; ++blockIdx.x)
        prepare_compound_coefficients(lo, hi, blend, inv, a, b, admitted, n, nr);
}
extern "C" void evaluate(bool prepared, const double** a, long long n,
    int ne, int nl, int nr, double plasma, double* out) {
    for (long long r = 0; r < n; ++r) {
        for (int e = 0; e < ne; ++e) {
            const double k = a[13][e];
            int hint = -1;
            if (prepared) {
                const candidate::Row row = candidate::row_values(a[0][r], plasma);
                out[r*ne+e] = candidate::compound_cell(
                    a[1], a[2], a[3], nullptr, nullptr, nullptr, nullptr,
                    a[4], a[5], a[6], a[7], a[8],
                    reinterpret_cast<const unsigned char*>(a[14]), a[15], a[16],
                    a[9], a[10], a[11], a[12], n, ne, nl, nr, 4, plasma, r, e, k, row,
                    1.e-5, hint, a[17][e], a[18][r]);
            } else {
                const reference::Row row = reference::row_values(a[0][r], plasma);
                out[r*ne+e] = reference::compound_cell(
                    a[1], a[2], a[3], nullptr, nullptr, nullptr, nullptr,
                    a[4], a[5], a[6], a[7], a[8], nullptr, a[4], a[5],
                    a[9], a[10], a[11], a[12], n, ne, nl, nr, 4, plasma, r, e, k, row,
                    1.e-5, hint, a[17][e], a[18][r]);
            }
            out[r*ne+e] *= a[17][e];
            out[r*ne+e] *= a[18][r];
        }
    }
}
"""


@pytest.fixture(scope="module")
def host_cells(tmp_path_factory):
    """Compile the actual coefficient and cell bodies without a GPU runtime."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the host device-source test")
    directory = tmp_path_factory.mktemp("compound-coefficients")
    source, library = directory / "cells.cpp", directory / "cells.so"
    scalar = p0._SOURCE.split('extern "C" __global__ void spectrum', 1)[0]
    cells = compound._COMPOUND.split('extern "C" __global__ void compound_spectrum', 1)[0]
    prelude = (
        "#include <cmath>\n#define __device__\n#define __forceinline__ inline\n"
        "#define __global__\n#define COMPOUND_J 4\n#define COMPOUND_EACH\n"
        "struct Dim { long long x; };\nDim blockIdx, blockDim, threadIdx;\n"
    )
    source.write_text(
        prelude
        + "namespace reference {\n"
        + scalar
        + cells
        + "\n}\n"
        + "#define COMPOUND_COEFFICIENTS\nnamespace candidate {\n"
        + scalar
        + cells
        + "\n}\n"
        + coefficients._SOURCE
        + _WRAPPERS,
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    native = ctypes.CDLL(str(library))
    pointer = ctypes.POINTER(ctypes.c_double)
    native.prepare.argtypes = [pointer] * 6 + [
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    native.prepare.restype = None
    native.evaluate.argtypes = [
        ctypes.c_bool,
        ctypes.POINTER(pointer),
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        pointer,
    ]
    native.evaluate.restype = None
    return native, pointer


def _host_inputs(*, extreme=False):
    rng = np.random.default_rng(188814)
    n, nr, elements = 9, 18, 4
    nominal = np.linspace(0.0, 1.0, nr)
    knots = nominal[1:] * 1e4
    grid = np.unique(
        np.r_[
            np.geomspace(10, 120000, 39),
            knots,
            np.nextafter(knots, 0.0),
            np.nextafter(knots, np.inf),
        ]
    )
    t = np.r_[10.0, 10.0, rng.uniform(2, 100, n - 2)]
    lower = rng.uniform(0.1, 5, (elements, n, nr))
    upper = rng.uniform(0.1, 5, lower.shape)
    if extreme:
        lower[:, :, 1::2] *= 1e-18
        upper[:, :, 1::2] *= 1e-18
        lower[:, :, 5] = upper[:, :, 5] = 0.0
    fraction = rng.uniform(0, 1, (elements, n))
    fraction[:, :2] = [0.0, 1.0]
    top_lo = rng.uniform(0.98, 0.99, (elements, n))
    top_hi = rng.uniform(0.995, 0.9999, (elements, n))
    start = rng.uniform(0, 500, (n, 2))
    end = rng.uniform(0, 500, (n, 2))
    mu = rng.uniform(0, 0.002, (2, grid.size))
    scale = 4.0 * np.pi * 1e-27 * np.square(np.array([5, 7, 8, 14]))[:, None] / grid
    data = [
        t,
        start,
        end,
        mu,
        lower.swapaxes(1, 2),
        upper.swapaxes(1, 2),
        fraction,
        top_lo,
        top_hi,
        nominal,
        1.0 / np.diff(nominal),
        scale,
        np.array([0.04, 0.05, 0.02, 0.03]),
        grid,
    ]
    return [np.ascontiguousarray(a) for a in data], lower, upper


def _host_evaluate(
    host_cells,
    data,
    *,
    prepare=False,
    lower=None,
    upper=None,
    q_weight=1.0,
    track_weight=1.0,
    admitted=None,
):
    native, pointer = host_cells
    arrays = list(data)
    n, nr, ne = arrays[0].size, arrays[9].size, arrays[13].size
    mask = np.zeros((arrays[4].shape[0], n), dtype=np.uint8)
    arrays.extend(
        (
            mask,
            np.empty_like(arrays[4]),
            np.empty_like(arrays[5]),
            np.full(ne, q_weight),
            np.full(n, track_weight),
        )
    )
    if prepare:
        for j in range(arrays[4].shape[0]):
            operands = (lower[j], upper[j], arrays[6][j], arrays[10], arrays[15][j], arrays[16][j])
            native.prepare(
                *(a.ctypes.data_as(pointer) for a in operands),
                mask[j].ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                n,
                nr,
            )
        if admitted is not None:
            np.testing.assert_array_equal(mask, admitted)
        # Unequal incident tip knots require the original last two nodes.
        np.testing.assert_array_equal(arrays[15][:, -2:], data[4][:, -2:])
        np.testing.assert_array_equal(arrays[16][:, -2:], data[5][:, -2:])
    pointers = (pointer * len(arrays))(*(a.ctypes.data_as(pointer) for a in arrays))
    out = np.empty((n, ne))
    native.evaluate(prepare, pointers, n, ne, 2, nr, 30.0, out.ctypes.data_as(pointer))
    return out


@pytest.mark.parametrize("extreme", [False, True])
def test_host_device_cells_preserve_knots_tips_support_and_element_sum(host_cells, extreme):
    data, lower, upper = _host_inputs(extreme=extreme)
    reference = _host_evaluate(host_cells, data)
    actual = _host_evaluate(
        host_cells, data, prepare=True, lower=lower, upper=upper, admitted=not extreme
    )
    assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
    np.testing.assert_array_equal(actual == 0.0, reference == 0.0)
    if extreme:
        assert np.max(np.abs(actual - reference)) <= 1e-13 * np.max(reference)
    else:
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0.0)
    cutoff = data[0][:, None] * 1000.0
    np.testing.assert_array_equal(actual[data[13][None, :] > cutoff], 0.0)
    tip = (data[13][None, :] <= cutoff) & (data[13][None, :] * (1.0 / cutoff) >= data[9][-2])
    np.testing.assert_array_equal(actual[tip], reference[tip])


def test_host_compound_preserves_per_element_underflow_at_deep_escape(host_cells):
    data, lower, upper = _host_inputs()
    data[1][:, 0] = np.linspace(600.0, 760.0, data[0].size)
    data[2][:, 0] = data[1][:, 0] + 1.0
    data[1][:, 1] = data[2][:, 1] = 0.0
    data[3][0] = 1.0
    data[3][1] = 0.0
    reference = _host_evaluate(host_cells, data)
    actual = _host_evaluate(host_cells, data, prepare=True, lower=lower, upper=upper, admitted=True)
    assert np.any(reference > 0.0) and np.any(reference == 0.0)
    np.testing.assert_array_equal(actual == 0.0, reference == 0.0)
    normal = reference >= 1e-280
    np.testing.assert_allclose(actual[normal], reference[normal], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("element", range(4))
def test_host_extreme_support_without_other_elements_masking_it(host_cells, element):
    data, lower, upper = _host_inputs(extreme=True)
    data[12][:] = 0.0
    data[12][element] = 0.05
    reference = _host_evaluate(host_cells, data)
    actual = _host_evaluate(
        host_cells, data, prepare=True, lower=lower, upper=upper, admitted=False
    )
    np.testing.assert_array_equal(actual == 0.0, reference == 0.0)
    assert np.all(actual >= 0.0)
    assert np.max(np.abs(actual - reference)) <= 1e-13 * np.max(reference)


@pytest.mark.parametrize("scale", ["q_weight", "track_weight"])
def test_host_band_scales_near_underflow_keep_original_cells(host_cells, scale):
    data, lower, upper = _host_inputs()
    unscaled = _host_evaluate(host_cells, data)
    factor = np.nextafter(0.0, 1.0) / (0.75 * np.max(unscaled))
    reference = _host_evaluate(host_cells, data, **{scale: factor})
    actual = _host_evaluate(
        host_cells, data, prepare=True, lower=lower, upper=upper, admitted=True, **{scale: factor}
    )
    assert np.any(reference > 0.0) and np.any(reference == 0.0)
    np.testing.assert_array_equal(actual, reference)


def test_gpu_preparation_writes_each_elements_original_tip_nodes(cupy_dispatch):
    cp = cupy_dispatch
    data, lower, upper = _host_inputs()
    n, nr = lower.shape[1:]
    for j in range(lower.shape[0]):
        state = SimpleNamespace(
            lower_values=cp.asarray(lower[j]),
            upper_values=cp.asarray(upper[j]),
            energy_fraction=cp.asarray(data[6][j]),
        )
        a, b, admitted = cp.empty((nr, n)), cp.empty((nr, n)), cp.empty(n, dtype=cp.uint8)
        coefficients.prepare_into(cp, state, cp.asarray(data[10]), a, b, admitted)
        np.testing.assert_array_equal(cp.asnumpy(admitted), 1)
        np.testing.assert_array_equal(cp.asnumpy(a[-2:]), lower[j, :, -2:].T)
        np.testing.assert_array_equal(cp.asnumpy(b[-2:]), upper[j, :, -2:].T)


@pytest.mark.parametrize("elements", [2, 4])
@pytest.mark.parametrize(
    ("attenuation", "dielectric"), [(False, False), (True, False), (True, True)]
)
def test_gpu_compound_coefficients_match_scoring_and_replay(
    elements, attenuation, dielectric, cupy_dispatch
):
    cp = cupy_dispatch
    rng = np.random.default_rng(188814 + elements)
    names, charges = ("B", "N", "O", "Si")[:elements], (5, 7, 8, 14)[:elements]
    staged = {
        name: _staged(cp, rng, z, [0.98, 0.995, 0.999])
        for name, z in zip(names, charges, strict=True)
    }
    composition = [(name, 0.01 * z) for name, z in zip(names, charges, strict=True)]
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, 40)])
    rows = (
        t,
        cp.full(t.size, 1000.0),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
    )
    knots = np.linspace(0, 1, 18)[1:] * 1e4
    grid = cp.asarray(
        np.unique(
            np.r_[
                np.geomspace(10, 120000, 47),
                knots,
                np.nextafter(knots, 0),
                np.nextafter(knots, np.inf),
            ]
        )
    )
    mu = cp.asarray(rng.uniform(0, 0.002, (2, grid.size)))
    mu[:, ::3] = 0.1
    photons = grid, mu[0], list(mu)
    q = cp.where(cp.arange(grid.size) % 5 == 0, 0.0, grid)
    ids = cp.arange(t.size) % 3

    def run(prepared):
        flags = dict(
            compound="shared_each",
            compound_coefficients=prepared,
            p0_attenuation=attenuation,
            p0_depth_limit=32.0,
            p0_dielectric=prepared and dielectric,
        )
        with fp64_fused_trial(min_cells=0, row_tile=17, node_split=2, **flags) as stats:
            values = []
            for band in (None, q):
                value = try_fp64_spectrum(
                    composition,
                    staged,
                    dict.fromkeys(names, True),
                    rows=rows,
                    photons=photons,
                    options=("bremslib", 30.0, band, None, 3, None),
                    xp=cp,
                    row_ids=None if band is None else lambda: ids,
                )
                values.append(cp.asnumpy(value))
        return values, stats

    baseline, _ = run(False)
    actual, stats = run(True)
    replay, _ = run(True)
    assert stats["compound_coefficient_launches"] == 6 * elements
    assert stats["compound_coefficient_rows"] == stats["compound_coefficient_total_rows"]
    assert stats["compound_coefficient_rows"] == 2 * elements * t.size
    if dielectric:
        assert stats["p0_dielectric_launches"] > 0
    assert all(":coefficients" in key for key in stats["compound_kernel_variants"])
    for reference, candidate, again in zip(baseline, actual, replay, strict=True):
        np.testing.assert_array_equal(candidate, again)
        np.testing.assert_array_equal(candidate == 0.0, reference == 0.0)
        np.testing.assert_allclose(
            candidate, reference, rtol=1e-5 if dielectric else 1e-12, atol=0.0
        )
