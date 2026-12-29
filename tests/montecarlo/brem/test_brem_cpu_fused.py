"""Fused float64 CPU BremsLib reducer against the portable dense path (#1429).

The fused reducer evaluates every cell with the portable expressions and only
reorders the sums (per photon bin over rows; per row over photon bins), so it
agrees with the dense NumPy/BLAS path to a few ulps of those sums.

Validation: bremslib-angular-model
"""

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite.montecarlo.runner.adaptive import band_weights
from pyrite.montecarlo.spectrum import _brem_cpu_fused, brem
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _LAYERS, _segments

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused reducer scores the float64 NumPy backend only",
)

#: Reordered float64 sums over <= 60 rows or <= 100 bins of positive terms.
_RTOL = 1.0e-12
#: Photon grid with nodes at and around the 190 keV kinematic tip of row 0.
_GRID = np.r_[np.geomspace(800.0, 150_000.0, 60), 189_999.99, 190_000.0, 190_000.01, 2.0e5]


def _table(Z):
    arrays = synthetic_bremslib_arrays()
    return prepare_bremslib_table(arrays, atomic_number=Z, key=f"k{Z}", digest=f"d{Z}")


@pytest.fixture(scope="module")
def tables():
    return {"C": _table(6), "N": _table(7)}


def _case(tables, *, layered, plasma, band, n_hat=None):
    segments = _segments(n=57, n_electrons=5, seed=1429)
    segments["E_keV"][0] = 190.0  # tip at a grid node
    segments["E_repr_keV"] = segments["E_keV"] * 0.995
    segments["E_repr_keV"][0] = 190.0
    kwargs = dict(
        composition=[("C", 0.1), ("N", 0.03)],
        cross_section_model="bremslib",
        bremslib_tables=tables,
        layers=_LAYERS if layered else None,
        dielectric_plasma_eV=plasma,
        chunk=13,
    )
    if n_hat is not None:
        kwargs["n_hat"] = np.asarray(n_hat, dtype=float)
    if band:
        weights = np.gradient(_GRID)
        weights[::5] = 0.0
        kwargs["electron_band_weights"] = weights
    return segments, kwargs


def _score(monkeypatch, segments, kwargs, *, fused):
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", fused)
    if fused:

        def dense_forbidden(*args, **kw):
            raise AssertionError("covered CPU BremsLib scoring built dense cells")

        monkeypatch.setattr(brem, "evaluate_bremslib", dense_forbidden)
    return brem.mc_brem_spectrum(segments, _GRID, **kwargs)


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
@pytest.mark.parametrize("layered,plasma", [(False, 0.0), (True, 0.0), (True, 30.0)])
@pytest.mark.parametrize("n_hat", [None, (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
def test_fused_matches_portable(monkeypatch, tables, band, layered, plasma, n_hat):
    segments, kwargs = _case(tables, layered=layered, plasma=plasma, band=band, n_hat=n_hat)
    with monkeypatch.context() as patch:
        reference = _score(patch, segments, kwargs, fused=False)
    candidate = _score(monkeypatch, segments, kwargs, fused=True)
    assert candidate.dtype == np.float64
    assert np.count_nonzero(reference) > reference.size // 2
    np.testing.assert_array_equal(candidate == 0.0, reference == 0.0)
    np.testing.assert_allclose(candidate, reference, rtol=_RTOL, atol=0.0)


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
def test_fused_is_thread_and_block_invariant(monkeypatch, tables, band):
    import numba

    segments, kwargs = _case(tables, layered=True, plasma=0.0, band=band)
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    monkeypatch.setattr(_brem_cpu_fused, "FUSED_ROW_BLOCK", 7)
    monkeypatch.setattr(_brem_cpu_fused, "_ROW_TILE", 3)
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        serial = brem.mc_brem_spectrum(segments, _GRID, **kwargs)
    finally:
        numba.set_num_threads(previous)
    monkeypatch.setattr(_brem_cpu_fused, "FUSED_ROW_BLOCK", 1 << 16)
    monkeypatch.setattr(_brem_cpu_fused, "_ROW_TILE", 256)
    threaded = brem.mc_brem_spectrum(segments, _GRID, **kwargs)
    blocked = brem.mc_brem_spectrum(segments, _GRID, photon_block=9, **kwargs)
    np.testing.assert_array_equal(serial, threaded)
    if band:
        # Per-electron band values add per-block partial sums (#819).
        np.testing.assert_allclose(blocked, threaded, rtol=_RTOL, atol=0.0)
    else:
        np.testing.assert_array_equal(blocked, threaded)


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
def test_fused_ordered_grid_matches_reverse_grid(monkeypatch, tables, band):
    segments, kwargs = _case(tables, layered=True, plasma=30.0, band=False)
    # One row makes the faintest nonzero yield at the physical tip observable.
    segments = {
        key: value[:1] if isinstance(value, np.ndarray) else value
        for key, value in segments.items()
    }
    tip = 190_000.0
    grid = np.r_[
        np.geomspace(800.0, 150_000.0, 201),
        np.nextafter(tip, 0.0),
        tip,
        tip,
        np.nextafter(tip, np.inf),
        200_000.0,
    ]
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    if band:
        weights = np.zeros(grid.size)
        weights[-5:] = [1.0, 2.0, 3.0, 4.0, 5.0]
        kwargs["electron_band_weights"] = weights
    ordered = brem.mc_brem_spectrum(segments, grid, **kwargs)
    if band:
        kwargs["electron_band_weights"] = weights[::-1]
    reversed_grid = brem.mc_brem_spectrum(segments, grid[::-1], **kwargs)
    if band:
        # Band summation follows the supplied grid, so reversing can round differently.
        assert ordered.sum() > 0.0
        np.testing.assert_allclose(ordered, reversed_grid, rtol=_RTOL, atol=0.0)
    else:
        assert np.all(ordered[-5:-2] > 0.0)
        np.testing.assert_array_equal(ordered[-2:], 0.0)
        np.testing.assert_array_equal(ordered, reversed_grid[::-1])


def test_uncovered_rows_keep_the_portable_path(monkeypatch, tables):
    segments, kwargs = _case(tables, layered=False, plasma=0.0, band=False)
    segments["E_keV"][3] = 400.0  # above the synthetic table: EEDL fallback rows
    segments["E_repr_keV"][3] = 400.0

    def fused_forbidden(*args, **kw):
        raise AssertionError("uncovered rows must use the portable path")

    monkeypatch.setattr(_brem_cpu_fused, "accumulate_bremslib_fused", fused_forbidden)
    with pytest.warns(Warning, match="outside the BremsLib range"):
        spectrum = brem.mc_brem_spectrum(segments, _GRID, **kwargs)
    assert np.all(np.isfinite(spectrum)) and spectrum.max() > 0.0


def test_band_span_keeps_interpolation_endpoints_and_falls_back_for_unordered_grids():
    grid = np.arange(-1.0, 6.0)
    q = band_weights(grid, 2.1, 2.2)
    span = _brem_cpu_fused._photon_span
    assert span(grid, q) == (True, 3, 5)  # both neighbors, no node inside the band
    assert span(grid, None) == (True, 2, 7)
    assert span(grid[::-1], q[::-1]) == (False, 0, 7)
    q[-1] = np.nan
    assert span(grid, q) == (True, 2, 7)


@pytest.mark.parametrize("support", [[], [8], [8, 9], [2, 6, 21], [0, 63]])
def test_ordered_band_only_visits_weighted_span(monkeypatch, tables, support):
    segments, kwargs = _case(tables, layered=True, plasma=30.0, band=True)
    q = np.zeros_like(_GRID)
    q[support] = np.arange(1, len(support) + 1)
    kwargs["electron_band_weights"] = q
    monkeypatch.setattr(_brem_cpu_fused, "_native_accumulator", lambda: None)
    monkeypatch.setattr(_brem_cpu_fused, "FUSED_ROW_BLOCK", 13)
    original = _brem_cpu_fused._band_rows
    spans = []

    def observe(rows, weights, band, grid, mu, table, out, ordered, first):
        spans.append(grid[first:].copy())
        expected = out.copy()
        original(rows, weights, q, _GRID, mu, table, expected, True, 0)
        original(rows, weights, band, grid, mu, table, out, ordered, first)
        np.testing.assert_array_equal(out, expected)

    monkeypatch.setattr(_brem_cpu_fused, "_band_rows", observe)
    result = _score(monkeypatch, segments, kwargs, fused=True)
    if support:
        assert len(spans) > 1
        for span in spans:
            np.testing.assert_array_equal(span, _GRID[support[0] : support[-1] + 1])
    else:
        assert not spans
        assert not np.any(result)
