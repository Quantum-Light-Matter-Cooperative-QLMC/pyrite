"""B9 trial: bounded shallow-cell dielectric arithmetic, independent FP64 control."""

import ctypes
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _brem_cuda_p0 as p0
from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    _production_stats,
    fp64_fused_trial,
    try_fp64_spectrum,
)
from tests.montecarlo.spectrum.test_brem_compound_shared_1891 import _staged
from tests.montecarlo.spectrum.test_brem_fp64_fused_1566 import _call, _staged_table


def test_dielectric_trial_requires_attenuation_and_keeps_defaults(monkeypatch):
    with (
        pytest.raises(ValueError, match="dielectric requires"),
        fp64_fused_trial(p0_dielectric=True),
    ):
        pass
    for mode in ("auto", "fp64"):
        monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", mode)
        assert not _production_stats()["p0_dielectric"]
    with fp64_fused_trial(p0_attenuation=True, p0_dielectric=True) as stats:
        assert stats["p0_dielectric"]
    assert stats["p0_dielectric_launches"] == 0


def test_dielectric_and_escape_share_one_error_budget():
    """The product's relative bound is exp(E_escape + E_dielectric) - 1."""
    u = 2.0**-24
    for layers in range(1, 9):
        cap = p0.depth_cap(layers, dielectric=True)
        assert 0 < cap < p0.depth_cap(layers)
        escape_log_error = (layers + 2.5) * u * cap + 8 * u
        assert np.expm1(escape_log_error + 16 * u) <= 1e-5 * (1 + 1e-14)


def test_dielectric_admission_reserves_budget_only_for_trial():
    layers = 3
    lower = p0.depth_cap(layers, dielectric=True)
    upper = p0.depth_cap(layers)
    depths = np.array([lower / 2, (lower + upper) / 2, upper * 1.1])
    mu = np.repeat((depths / layers)[None, :], layers, axis=0)
    start = end = np.ones((2, layers))
    for dielectric, expected in ((False, [1, 1, 0]), (True, [1, 0, 0])):
        with fp64_fused_trial(
            p0_attenuation=True, p0_dielectric=dielectric, p0_depth_limit=32
        ) as stats:
            active, (*_, shallow) = p0._attenuation_inputs(
                np, start, end, mu, mu.astype(np.float32), stats
            )
        assert active
        np.testing.assert_array_equal(shallow, expected)


@pytest.fixture(scope="module")
def host_dielectric(tmp_path_factory):
    """Compile the actual scalar GPU source with ordinary host FP32 arithmetic."""
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no host C++ compiler")
    build = tmp_path_factory.mktemp("brem_dielectric")
    source, library = build / "dielectric.cpp", build / "dielectric.so"
    source.write_text(
        "#define __device__\n#define __forceinline__ inline\n#define P0_DIELECTRIC\n"
        + p0._DIELECTRIC_SOURCE
        + '\nextern "C" void ratios(const double* a, const double* b, double* out, int n) {\n'
        + "    for (int i = 0; i < n; ++i) out[i] = admitted_dielectric(a[i], b[i]);\n}\n"
        + '\nextern "C" double score(double ds, double num, double den, double k2, double s2,\n'
        + "    int shallow, double q, double track) {\n"
        + "    return dielectric_cell(ds,num,den,k2,s2,shallow,q,track);\n}\n"
    )
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
         str(source), "-o", str(library)],
        check=True, capture_output=True,
    )  # fmt: skip
    compiled = ctypes.CDLL(str(library))
    entry = compiled.ratios
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    entry.argtypes = [vector, vector, vector, ctypes.c_int]
    entry.restype = None
    score = compiled.score
    score.argtypes = [ctypes.c_double] * 5 + [ctypes.c_int] + [ctypes.c_double] * 2
    score.restype = ctypes.c_double

    def evaluate(k2, s2):
        a, b = (np.ascontiguousarray(v, dtype=np.float64) for v in np.broadcast_arrays(k2, s2))
        out = np.empty_like(a)
        entry(a, b, out, a.size)
        return out

    return SimpleNamespace(ratios=evaluate, cell=score)


def test_rounded_ratio_is_normal_and_bounded(host_dielectric):
    rng = np.random.default_rng(188809)
    squares = np.r_[np.geomspace(1e-15, 1e15, 93), 10.0 ** rng.uniform(-15, 15, 71)]
    k2, s2 = np.meshgrid(squares, squares)
    actual = host_dielectric.ratios(k2, s2)
    reference = k2.astype(np.longdouble) / (k2.astype(np.longdouble) + s2)
    assert np.all(np.isfinite(actual))
    assert np.all(actual >= np.finfo(np.float32).tiny)
    assert np.all(actual <= 1)
    assert np.max(np.abs(actual / reference - 1)) < 5 * 2.0**-24
    # Exercise genuinely rounded ratios, rather than silently taking FP64 fallback.
    assert np.any(actual != np.asarray(reference, dtype=np.float64))


@pytest.mark.parametrize("swap", [False, True])
def test_extreme_ratio_operands_keep_fp64_fallback(host_dielectric, swap):
    values = np.array([0.0, -1.0, 1e-300, 1e-30, 1e30, 1e300, np.inf, -np.inf, np.nan])
    a, b = (np.ones_like(values), values) if swap else (values, np.ones_like(values))
    np.testing.assert_array_equal(host_dielectric.ratios(a, b), -np.ones_like(values))


@pytest.mark.parametrize("tiny_factor", ["ds", "q", "track", "q_then_track"])
def test_rounded_ratio_cannot_create_an_underflowed_score(host_dielectric, tiny_factor):
    """Normal ratio rounding can create a new subnormal downstream contribution."""
    ds = q = track = 1.0
    tiny = 5 * np.nextafter(0.0, 1.0)
    if tiny_factor == "ds":
        ds = tiny
    elif tiny_factor == "q":
        q = tiny
    elif tiny_factor == "track":
        track = tiny
    else:
        q = 2.0**-500
        track = tiny / q  # both factors normal; only their scored product underflows
    s2 = 9.0000003
    reference = ds * (1.0 / (1.0 + s2))
    rounded = ds * float(np.float32(1) / (np.float32(1) + np.float32(s2)))
    assert (reference * q) * track == 0.0
    assert (rounded * q) * track > 0.0  # regression reproducer for the unguarded B9 trial
    actual = host_dielectric.cell(ds, 1, 1, 1, s2, True, q, track)
    assert actual == reference
    assert (actual * q) * track == 0.0


@pytest.mark.parametrize("shallow", [False, True])
def test_full_factor_extremes_keep_original_arithmetic(host_dielectric, shallow):
    for ds, num, den, k2, s2 in (
        (0.0, 1.0, 1.0, 1.0, 9.0),
        (1e-220, 1e-100, 1.0, 1.0, 9.0),
        (3.0, 0.5, 7.0, 1.0, 9.0),
        (3.0, 1.0, 1.0, 1.0, 1e40),
        (3.0, 1.0, 1.0, 1e-40, 9.0),
    ):
        factor_num, factor_den = num * k2, den * (k2 + s2)
        expected = ds * (factor_num if factor_den == 1 else factor_num / factor_den)
        actual = host_dielectric.cell(ds, num, den, k2, s2, shallow, 1, 1)
        # The tiny-product case and extreme squares must all bypass the mixed path.
        assert actual == expected


def _fixture(cp, layers):
    rng = np.random.default_rng(188809)
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, 258)])
    n = t.size
    rows = (
        t, cp.asarray(rng.uniform(1, 1000, n)), cp.asarray(rng.uniform(-1, 1, n)),
        cp.asarray(rng.uniform(0, 1000, (n, layers))),
        cp.asarray(rng.uniform(0, 1000, (n, layers))),
    )  # fmt: skip
    grid = cp.asarray(
        np.unique(
            np.r_[
                np.geomspace(10, 120000, 59), np.nextafter(1e4, 0), 1e4, np.nextafter(1e4, np.inf)
            ]
        )
    )
    mu = cp.asarray(rng.uniform(0, 0.002, (layers, grid.size)))
    mu[:, ::3] = 0.5  # deep cells retain the all-FP64 expression
    photons = (grid, mu[0], list(mu) if layers > 1 else [])
    q = cp.where(cp.arange(grid.size) % 4 == 0, 0.0, grid)
    return rows, photons, q, cp.arange(n) % 2


@pytest.mark.parametrize("coefficients", ["", "slope"])
@pytest.mark.parametrize("layers", [1, 3])
def test_gpu_dielectric_matches_fp64_and_replays(coefficients, layers, cupy_dispatch):
    cp = cupy_dispatch
    table = _staged_table(cp, np.random.default_rng(188809))
    rows, photons, q, ids = _fixture(cp, layers)

    def score(flags):
        with fp64_fused_trial(min_cells=0, row_tile=128, node_split=3, **flags) as stats:
            spec = _call(cp, rows, photons, {"C": table}, plasma=30.0)
            band = _call(cp, rows, photons, {"C": table}, plasma=30.0, band=q, row_ids=lambda: ids)
        return (cp.asnumpy(spec), cp.asnumpy(band)), stats

    reference, _ = score({"p0_control": True})
    flags = dict(
        p0_attenuation=True, p0_dielectric=True, p0_depth_limit=32,
        p0_coefficients=coefficients,
    )  # fmt: skip
    got, stats = score(flags)
    again, _ = score(flags)
    assert stats["p0_dielectric_launches"] == stats["p0_launches"] > 0
    assert 0 < stats["p0_attenuation_nodes"] < stats["p0_attenuation_total_nodes"]
    assert all(key.endswith(":dielectric") for key in stats["p0_kernel_variants"])
    for expected, actual, replay in zip(reference, got, again, strict=True):
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0)
        np.testing.assert_array_equal(actual, replay)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("plasma", [0.0, 30.0])
def test_gpu_deep_dielectric_keeps_fp64(plasma, cupy_dispatch):
    cp = cupy_dispatch
    table = _staged_table(cp, np.random.default_rng(188809))
    t = cp.array([10.0, 20.0])
    rows = (t, cp.ones_like(t), cp.zeros_like(t), cp.ones((2, 1)), cp.ones((2, 1)))
    photons = (cp.array([100.0, 1000.0]), cp.array([100.0, 200.0]), [])
    with fp64_fused_trial(min_cells=0, p0_control=True):
        expected = _call(cp, rows, photons, {"C": table}, plasma=plasma)
    with fp64_fused_trial(min_cells=0, p0_attenuation=True, p0_dielectric=True) as stats:
        actual = _call(cp, rows, photons, {"C": table}, plasma=plasma)
    assert stats["p0_attenuation_nodes"] == 0
    assert stats["p0_dielectric_launches"] == (1 if plasma else 0)
    np.testing.assert_allclose(cp.asnumpy(actual), cp.asnumpy(expected), rtol=1e-13, atol=0)
    np.testing.assert_array_equal(cp.asnumpy(actual) == 0, cp.asnumpy(expected) == 0)


def test_gpu_shallow_extreme_square_keeps_fp64(cupy_dispatch):
    """Shallow admission alone must not admit an overflowing FP32 plasma square."""
    cp = cupy_dispatch
    table = _staged_table(cp, np.random.default_rng(188809))
    t = cp.array([10.0, 20.0])
    rows = (t, cp.ones_like(t), cp.zeros_like(t), cp.zeros((2, 1)), cp.zeros((2, 1)))
    photons = (cp.array([100.0, 1000.0]), cp.zeros(2), [])
    with fp64_fused_trial(min_cells=0, p0_control=True):
        expected = _call(cp, rows, photons, {"C": table}, plasma=1e20)
    with fp64_fused_trial(min_cells=0, p0_attenuation=True, p0_dielectric=True) as stats:
        actual = _call(cp, rows, photons, {"C": table}, plasma=1e20)
    assert stats["p0_attenuation_nodes"] == 2
    assert stats["p0_dielectric_launches"] == 1
    assert np.all(cp.asnumpy(actual) > 0)
    np.testing.assert_allclose(cp.asnumpy(actual), cp.asnumpy(expected), rtol=1e-13, atol=0)


@pytest.mark.parametrize("tiny_factor", ["ds", "q", "track", "q_then_track"])
def test_gpu_dielectric_preserves_weighted_underflow(tiny_factor, cupy_dispatch):
    """Run the actual spectrum/band kernels at a downstream underflow boundary."""
    cp = cupy_dispatch
    tiny = 5 * np.nextafter(0.0, 1.0)
    ds = tiny if tiny_factor == "ds" else 1.0
    q = tiny if tiny_factor == "q" else 1.0
    track = tiny if tiny_factor == "track" else 1.0
    if tiny_factor == "q_then_track":
        q, track = 2.0**-500, tiny / 2.0**-500
    # Number density and length remain representable even for a subnormal track.
    density = 1e-40 if tiny_factor == "track" else 1e-24
    length = track / (density * 1e24) / 1e-8
    table = _staged_table(cp, np.random.default_rng(188809))
    table = replace(table, scaled_ddcs_mb_sr=cp.full_like(table.scaled_ddcs_mb_sr, ds))
    t = cp.array([10.0])
    rows = (t, cp.array([length]), cp.zeros(1), cp.zeros((1, 1)), cp.zeros((1, 1)))
    grid, mu = cp.ones(1), cp.zeros((1, 1))
    photons = (grid, mu, cp.ones(1))  # unit node scale isolates the cell arithmetic
    plasma = np.sqrt(9.0000003) / (1 + 10.0 * (1 / 510.99895))
    band = (cp.array([q]), cp.array([0], dtype=cp.int32), True)
    if tiny_factor in ("ds", "track"):
        band = None

    def score(flags):
        out = cp.zeros(1)
        with fp64_fused_trial(min_cells=0, **flags) as stats:
            plan = p0.prepare_element(cp, table, mu, stats)
            assert p0.launch_tile(
                cp, table, rows, photons, out, density, plasma, band, 0, stats, plan
            )
        return cp.asnumpy(out)

    expected = score({"p0_control": True})
    actual = score({"p0_attenuation": True, "p0_dielectric": True})
    np.testing.assert_array_equal(expected, [0.0])
    np.testing.assert_array_equal(actual, expected)


def test_gpu_compound_dielectric_keeps_per_element_support(cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(188810)
    staged = {name: _staged(cp, rng, z, [0.99, 0.995, 0.999]) for name, z in (("B", 5), ("N", 7))}
    comp = [("B", 0.04), ("N", 0.05)]
    rows, photons, q, ids = _fixture(cp, layers=3)

    def score(flags):
        def call(band=None):
            return try_fp64_spectrum(
                comp, staged, {"B": True, "N": True}, rows=rows, photons=photons,
                options=("bremslib", 30.0, band, None, 2, None), xp=cp,
                row_ids=None if band is None else lambda: ids,
            )  # fmt: skip

        with fp64_fused_trial(min_cells=0, compound="shared_each", **flags) as stats:
            values = (cp.asnumpy(call()), cp.asnumpy(call(q)))
        return values, stats

    expected, _ = score({})
    flags = dict(p0_attenuation=True, p0_dielectric=True, p0_depth_limit=32)
    actual, stats = score(flags)
    again, _ = score(flags)
    assert stats["p0_dielectric_launches"] == stats["compound_launches"] == 2
    assert all(key.endswith(":dielectric") for key in stats["compound_kernel_variants"])
    for ref, got, replay in zip(expected, actual, again, strict=True):
        np.testing.assert_array_equal(got, replay)
        np.testing.assert_array_equal(got == 0, ref == 0)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=0)
