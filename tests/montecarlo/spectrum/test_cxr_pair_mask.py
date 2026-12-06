"""Bitwise admission checks for the ordinary FP64 CPU node-grid scorer."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _batched, _pair_mask
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)

pytestmark = pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)


@pytest.mark.parametrize(
    ("kept", "path"), [(0, "empty"), (11, "packed"), (12, "packed"), (13, "dense"), (20, "dense")]
)
def test_admission_uses_existing_pair_mask(monkeypatch, kept, path):
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    segments = _segments(count=20)
    segments["v_hat"][:] = [0.0, 0.0, 1.0]
    segments["v_hat"][kept:, 2] = -1.0
    segments["E_keV"][:] = 25.0

    def score():
        return mc_cxr_spectrum(
            segments,
            np.linspace(10.0, 20_000.0, 400),
            crystal="hopg",
            hkl_list=[(0, 0, 2)],
            n_hat=TILTED_N_HAT,
            B_ang2=0.8,
        )

    default_limit = _pair_mask.MAX_KEEP_FRACTION
    monkeypatch.setattr(_pair_mask, "MAX_KEEP_FRACTION", None)
    dense = score()
    packed = Mock(wraps=_pair_mask.pack_pairs)
    gathered = Mock(wraps=_batched._gather_block_couplings)
    monkeypatch.setattr(_pair_mask, "MAX_KEEP_FRACTION", default_limit)
    monkeypatch.setattr(_pair_mask, "pack_pairs", packed)
    monkeypatch.setattr(_batched, "_gather_block_couplings", gathered)
    masked = score()
    assert packed.call_count == (path == "packed")
    assert gathered.call_count == (path != "empty")
    assert bool(masked.any()) == bool(kept)
    assert masked.tobytes() == dense.tobytes()


def test_layered_pairs_preserve_components_and_audits(monkeypatch):
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    hkl_list = HKLS + [tuple(-value for value in hkl) for hkl in HKLS]
    grid = np.arange(500.0, 4000.0, 8.0)

    def score():
        audit = {"start_eV": grid[0], "stop_eV": grid[-1], "n_electrons": 4}
        with np.errstate(over="ignore"):
            spec = mc_cxr_spectrum(
                _segments(),
                grid,
                crystal="hopg",
                hkl_list=hkl_list,
                n_hat=TILTED_N_HAT,
                layers=LAYERS,
                components=True,
                truncation_audit=audit,
                B_ang2=0.8,
            )
        return spec, audit

    original_tables = _batched._batched_tables

    def small_units(st):
        tables = original_tables(st)
        tables.seg_block = 7
        return tables

    monkeypatch.setattr(_batched, "_batched_tables", small_units)
    default_limit = _pair_mask.MAX_KEEP_FRACTION
    monkeypatch.setattr(_pair_mask, "MAX_KEEP_FRACTION", None)
    dense, dense_audit = score()
    packed = Mock(wraps=_pair_mask.pack_pairs)
    monkeypatch.setattr(_pair_mask, "MAX_KEEP_FRACTION", default_limit)
    monkeypatch.setattr(_pair_mask, "pack_pairs", packed)
    masked, masked_audit = score()
    assert packed.call_count > 1
    assert "electron_mass" in dense_audit
    assert dense_audit.keys() == masked_audit.keys()
    for key, value in dense_audit.items():
        assert np.asarray(value).tobytes() == np.asarray(masked_audit[key]).tobytes()
    for ref, candidate in zip(dense, masked, strict=True):
        assert ref.tobytes() == candidate.tobytes()


def test_native_cxr_keeps_dense_columns_by_default(monkeypatch):
    monkeypatch.delenv("PYRITE_FERRITE_CXR_MASK", raising=False)
    st = SimpleNamespace(request=None)
    tables, block, bracket = object(), object(), object()
    prepared = _pair_mask.prepare(st, tables, block, bracket, native=object(), limit=0.60)
    assert prepared == (block, tables, bracket)
