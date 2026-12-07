"""Exact bracket and batched scorer parity for Ferrite's bucket index."""

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _pair_mask
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)


@pytest.fixture
def native():
    return pytest.importorskip("_pyrite_ferrite")


def _assert_same_bytes(actual, reference):
    for got, expected in zip(actual, reference, strict=True):
        assert (got.shape, got.dtype) == (expected.shape, expected.dtype)
        assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("spans", [False, True])
def test_bucket_bracket_preserves_all_five_arrays(native, spans):
    knots = np.geomspace(12.0, 45_000.0, 80)
    grid = knots.repeat(2)
    queries = np.r_[
        knots,
        np.nextafter(knots, -np.inf),
        np.nextafter(knots, np.inf),
        [-np.inf, -0.0, 0.0, np.inf, np.nan, -np.nan],
    ].reshape(6, -1)
    fallback = grid.copy()
    fallback[[32, 80]] = fallback[[80, 32]]
    nonfinite = grid.copy()
    nonfinite[72] = np.nan
    serial = native.line_bracket_spans if spans else native.line_bracket
    for energy, table in (
        (queries, grid),
        (queries, grid[:8]),
        (queries, fallback),
        (queries, nonfinite),
        (queries[0, :3], grid),
        (np.empty((2, 0)), grid),
    ):
        _assert_same_bytes(
            native.line_bracket_bucketed(energy, table, spans=spans), serial(energy, table)
        )


@pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)
@pytest.mark.parametrize("spans", [False, True])
def test_forced_bucket_search_preserves_layered_scoring(native, monkeypatch, spans):
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.setenv("PYRITE_FERRITE_CXR_SPANS", str(int(spans)))
    monkeypatch.delenv("PYRITE_FERRITE_CXR_BUCKETS", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR_MASK", raising=False)
    photon_grid = np.arange(500.0, 4000.0, 8.0)
    hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]
    segments = _segments(count=512, seed=1812)
    rows = []
    indexed_work = []
    original_gather = native.line_gather
    original_bracket = native.line_bracket_bucketed

    def observe_gather(*args):
        rows.append(args[-1].tobytes())
        return original_gather(*args)

    def observe_bracket(energy, grid, **kwargs):
        assert kwargs.get("spans", False) == spans
        indexed_work.append(grid.size >= 32 and energy.size >= grid.size // 4)
        return original_bracket(energy, grid, **kwargs)

    monkeypatch.setattr(native, "line_gather", observe_gather)
    monkeypatch.setattr(native, "line_bracket_bucketed", observe_bracket)

    def score():
        audit = {"start_eV": photon_grid[0], "stop_eV": photon_grid[-1], "n_electrons": 4}
        with np.errstate(over="ignore"):
            spectra = mc_cxr_spectrum(
                segments,
                photon_grid,
                crystal="hopg",
                hkl_list=hkls,
                n_hat=TILTED_N_HAT,
                layers=LAYERS,
                components=True,
                truncation_audit=audit,
                B_ang2=0.8,
            )
        assert "electron_mass" in audit
        return spectra, {key: np.asarray(value).tobytes() for key, value in audit.items()}

    reference, expected_audit = score()
    expected_rows = rows.copy()
    assert expected_rows and not indexed_work
    rows.clear()
    monkeypatch.setenv("PYRITE_FERRITE_CXR_BUCKETS", "1")

    actual, audit = score()
    assert any(indexed_work)
    assert rows == expected_rows
    assert audit == expected_audit
    _assert_same_bytes(actual, reference)
