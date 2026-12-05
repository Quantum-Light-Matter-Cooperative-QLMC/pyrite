"""Bit parity of the SciPy splines used to stage BremsLib reduced energies."""

import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline, make_lsq_spline

from pyrite import _bremslib_reduced_energy as refinement
from pyrite import _native
from pyrite._native_bremslib import _CUBIC_BAND_SITES, _FIT_SITES
from pyrite._physics_fallback import PhysicsFallbackWarning
from pyrite._util import native_reference
from tests.helpers.native_parity import assert_same_bits

_CUBIC_SITES = (*_CUBIC_BAND_SITES, "blas_spline_dense", "blas_spline_cholesky", "scipy_ppoly")
_ALL_SITES = (*_CUBIC_SITES, *_FIT_SITES)


def _calibrate(*sites):
    missing = set(sites) - native_reference.calibrate(*sites)
    if missing:
        pytest.skip(f"installed library did not verify {sorted(missing)}")


@pytest.mark.parametrize("n", range(2, 61))
def test_native_cubic_spline_mixed_signs_on_uneven_grid(n):
    _calibrate(*_CUBIC_SITES)
    rng = np.random.default_rng(946735 + n)
    for widths in (rng.uniform(0.1, 4.5, n - 1), np.geomspace(0.002, 7.5, n - 1)):
        x = np.r_[0.0, np.cumsum(widths)]
        y = rng.uniform(-5, 5, n)
        q = np.r_[x[-1] + 0.3, x, rng.uniform(x[0] - 0.2, x[-1], 30), x[0] - 0.2]
        assert_same_bits(_native.materials_cubic_spline(x, y, q), CubicSpline(x, y)(q))


def test_native_cubic_three_symmetric_and_libm_endpoint_square():
    _calibrate(*_CUBIC_SITES)
    for x in (np.array([0.0, 1.0, 2.0]), np.r_[0.0, 0.43731148616375526, 0.7, 1.9, 2.3]):
        y = np.linspace(-3.7, 1.1, x.size) ** 3
        q = np.linspace(-0.1, x[-1] + 0.2, 99)
        assert_same_bits(_native.materials_cubic_spline(x, y, q), CubicSpline(x, y)(q))


@pytest.fixture
def staged_rows():
    # Boron from the pinned BremsLib v2.0.8 release, DOI 10.17632/6zfsc9xsz8.9.
    # Capture inputs to refine_reduced_energy during prepare_bremslib_table.
    # Select T1 = 0.02, 0.5, 3, 8, 50 MeV and angular columns 100 through 102.
    # The Born subset at 1, 2, 3, 5, 8 MeV keeps the original zero at 3 MeV.
    path = Path(__file__).parents[1] / "data" / "xsgen" / "bremslib-z5-refinement.npz"
    with np.load(path) as sample:
        born = {name: sample[name] for name in sample.files if name.startswith("born_")}
        return sample["t1_MeV"], sample["reduced"], sample["sdcs"], sample["shape"], born


def test_native_cubic_bspline_on_born_grid(staged_rows):
    _calibrate(*_FIT_SITES)
    born = staged_rows[-1]
    x = born["born_k_over_t1"]
    y = born["born_sdcs_mb"][0]
    reference = make_interp_spline(x, y)
    t, c = _native.materials_spline_interpolate(x, y)
    assert_same_bits(t, reference.t)
    assert_same_bits(c, reference.c)
    q = np.r_[0.94, x, refinement.SMALL_REDUCED_ENERGY_NODES, -0.007].reshape(3, 9)
    assert_same_bits(_native.materials_bspline_evaluate(t, c, q), reference(q))


@pytest.mark.parametrize("ratio", [False, True])
def test_native_weighted_cubic_qr(staged_rows, ratio):
    _calibrate(*_FIT_SITES)
    _, reduced, sdcs, _, born = staged_rows
    if ratio:
        x = np.ascontiguousarray(reduced[3, :10])
        y = sdcs[3, :10] / make_interp_spline(born["born_k_over_t1"], born["born_sdcs_mb"][-1])(x)
        columns = [0, 2, 4, 5, 7, 8, 9]
    else:
        x, y = reduced[1], sdcs[1]
        columns = [0, 1, 3, 5, 6, 7, 9, 11, 12]
    knots = x[columns]
    t = np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3]
    weights = 1 / np.abs(y)
    reference = make_lsq_spline(x, y, t, w=weights)
    c = _native.materials_spline_least_squares(x, y, t, weights)
    assert_same_bits(c, reference.c)
    q = np.r_[x, refinement.SMALL_REDUCED_ENERGY_NODES]
    assert_same_bits(_native.materials_bspline_evaluate(t, c, q), reference(q))


def _run_refinement(args, backend, monkeypatch):
    def refine():
        return refinement.refine_reduced_energy(*args)

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = refine()
    return result, [(w.category, str(w.message), w.filename, w.lineno) for w in captured]


@pytest.mark.parametrize("born_kind", ["repair", "warn", "missing"])
def test_native_staged_refinement_and_selector(staged_rows, born_kind, monkeypatch):
    _calibrate(*_ALL_SITES)
    t1, reduced, sdcs, shape, born = staged_rows
    assert born["born_sdcs_mb"][2, 6] == 0.0
    if born_kind == "warn":
        born["born_sdcs_mb"][-1, 6] = 0.0
    elif born_kind == "missing":
        born = None

    batch = Mock(wraps=_native.materials_bremslib_sub_nodes)
    repair = Mock(wraps=_native.materials_cubic_spline)
    monkeypatch.setattr(_native, "materials_bremslib_sub_nodes", batch)
    monkeypatch.setattr(_native, "materials_cubic_spline", repair)
    args = t1, reduced, sdcs, shape, born
    expected, reference_warnings = _run_refinement(args, "numba", monkeypatch)
    batch.assert_not_called()
    repair.assert_not_called()

    actual, native_warnings = _run_refinement(args, "rust", monkeypatch)
    batch.assert_called_once()
    assert repair.call_count == int(born is not None)
    for got, want in zip(actual, expected, strict=True):
        assert_same_bits(got, want)
    assert native_warnings == reference_warnings
    if born_kind == "warn":
        [(category, message, _, _)] = native_warnings
        assert category is PhysicsFallbackWarning
        assert "T1 = 8 MeV" in message
    else:
        assert not native_warnings


@pytest.mark.parametrize(
    ("site", "binding"),
    [
        ("scipy_spline_qr", "materials_bremslib_sub_nodes"),
        ("lapack_spline_tridiagonal", "materials_cubic_spline"),
    ],
)
def test_unverified_site_uses_reference(staged_rows, monkeypatch, site, binding):
    expected, expected_warnings = _run_refinement(staged_rows, "numba", monkeypatch)
    mask = _native.reference_mask()
    bits = dict(_native.reference_sites())
    spy = Mock(side_effect=AssertionError(f"{binding} must fall back without {site}"))
    monkeypatch.setattr(_native, binding, spy)
    monkeypatch.setattr(native_reference, "_checked", frozenset(bits))
    monkeypatch.setattr(native_reference, "_verified", frozenset(bits) - {site})
    try:
        _native.reference_set_mask(mask & ~bits[site])
        actual, actual_warnings = _run_refinement(staged_rows, "rust", monkeypatch)
    finally:
        _native.reference_set_mask(mask)
    spy.assert_not_called()
    for got, want in zip(actual, expected, strict=True):
        assert_same_bits(got, want)
    assert actual_warnings == expected_warnings


def test_native_bindings_name_invalid_inputs():
    x = np.arange(4, dtype=float)
    with pytest.raises(ValueError, match="nodes.*float64"):
        _native.materials_cubic_spline(x.astype(np.float32), x, x)
    with pytest.raises(ValueError, match="values.*length"):
        _native.materials_cubic_spline(x, x[:1], x)
    with pytest.raises(ValueError, match="knots"):
        _native.materials_bspline_evaluate(x, x, x)
    t = np.repeat([0.0, 3.0], 4)
    with pytest.raises(ValueError, match="weights.*one-dimensional"):
        _native.materials_spline_least_squares(x, x, t, x[:, None])
    with pytest.raises(ValueError, match="nodes.*shape"):
        _native.materials_bremslib_sub_nodes(x, x, x, [], [])
    with pytest.raises(ValueError, match="born_values.*float64"):
        nodes = np.linspace(0.0, 1.0, 13)[None, :]
        _native.materials_bremslib_sub_nodes(nodes, nodes, x, [False], [(x, x.astype(np.int32))])


def test_native_bspline_evaluation_at_a_repeated_knot():
    _calibrate("scipy_spline_collocation", "scipy_bspline_evaluate")
    t = np.repeat([0.0, 0.31, 1.0], [4, 3, 4])
    c = np.array([-3.7, 0.139, 4.46, -5.13, 0.187, -6.23, 3.19])
    q = np.r_[1.07, 0.0, 0.31, np.nextafter(0.31, 0.0), 0.8, -0.02]
    assert_same_bits(_native.materials_bspline_evaluate(t, c, q), BSpline(t, c, 3)(q))
