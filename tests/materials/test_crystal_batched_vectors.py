"""Batched ``reciprocal_g_vectors`` vs the scalar ``reciprocal_g_vector``.

One ``pyrite._native`` call projects every reflection of a batch with the same
per-row operations the scalar binding performs, so each row must be
bit-identical to the scalar call under both kernel backends; inputs the native
gate refuses keep the per-row loop.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials import crystal
from pyrite.materials.crystal import CRYSTALS, reciprocal_g_vector, reciprocal_g_vectors
from tests.helpers.native_parity import assert_same_bits

_HKLS = [
    (0, 0, 0),
    (0, 0, 2),
    (1, 1, 1),
    (2, 2, 2),
    (-2, 3, -1),
    (17, -13, 11),
    (10, 0, -7),
    (0, 5, 3),
]
_KEYS = [
    key for key in ("mos2", "hopg", "silicon", "germanium", "diamond", "quartz") if key in CRYSTALS
]


@pytest.mark.parametrize("key", _KEYS)
@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_batched_rows_match_scalar_bits(monkeypatch, key, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    lattice = CRYSTALS[key]["lattice"]
    vecs = reciprocal_g_vectors(_HKLS, lattice)
    assert vecs.shape == (len(_HKLS), 3)
    assert vecs.dtype == np.float64
    for i, hkl in enumerate(_HKLS):
        g_vec, g_mag = reciprocal_g_vector(hkl, lattice)
        assert_same_bits(vecs[i], g_vec)
        # The scalar magnitude is the norm of the same vector.
        assert_same_bits(np.linalg.norm(vecs[i]), g_mag)


def test_empty_and_single_inputs(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    lattice = CRYSTALS["mos2"]["lattice"]
    empty = reciprocal_g_vectors([], lattice)
    assert empty.shape == (0, 3)
    one = reciprocal_g_vectors([(1, 1, 1)], lattice)
    assert one.shape == (1, 3)
    assert_same_bits(one[0], reciprocal_g_vector((1, 1, 1), lattice)[0])


def test_nonfinite_hkl_keeps_per_row_route(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    lattice = CRYSTALS["silicon"]["lattice"]
    hkls = [(1, 1, 1), (2, 0, 0)]
    vecs = reciprocal_g_vectors(hkls, lattice)
    for i, hkl in enumerate(hkls):
        assert_same_bits(vecs[i], reciprocal_g_vector(hkl, lattice)[0])
    # A non-finite batch falls back to the per-row loop, which keeps NumPy's
    # promotion for that row; the finite rows still match the scalar calls.
    weird = [(1, 1, 1), (np.inf, 0, 0)]
    vecs = reciprocal_g_vectors(weird, lattice)
    for i, hkl in enumerate(weird):
        assert_same_bits(vecs[i], reciprocal_g_vector(hkl, lattice)[0])


def test_general_lattice_matches_scalar(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    lattice = {
        "system": "general",
        "a": 5.1,
        "b": 6.2,
        "c": 7.3,
        "alpha": 80.0,
        "beta": 95.0,
        "gamma": 110.0,
    }
    vecs = reciprocal_g_vectors(_HKLS, lattice)
    for i, hkl in enumerate(_HKLS):
        assert_same_bits(vecs[i], reciprocal_g_vector(hkl, lattice)[0])


def test_selector_routes_the_batch_to_native_once(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    lattice = CRYSTALS["mos2"]["lattice"]
    hkl = np.asarray(_HKLS, dtype=np.float64)
    direct = np.asarray(
        _native.materials_reflection_vectors(hkl, crystal._reciprocal_basis(lattice))
    )
    spy = Mock(wraps=_native.materials_reflection_vectors)
    monkeypatch.setattr(_native, "materials_reflection_vectors", spy)
    vecs = reciprocal_g_vectors(_HKLS, lattice)
    if native_rounding_verified("blas_dot", "blas_gemv"):
        assert_same_bits(vecs, direct)
        spy.assert_called_once()
    else:
        spy.assert_not_called()
    # Under numba the native twin is never routed.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    spy.reset_mock()
    reciprocal_g_vectors(_HKLS, lattice)
    spy.assert_not_called()
