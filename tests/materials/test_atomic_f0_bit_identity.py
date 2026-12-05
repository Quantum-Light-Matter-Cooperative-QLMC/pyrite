"""Bit-identity of the cached Waasmaier--Kirfel ``f0`` against ``xraydb.f0``.

``materials.atomic`` unpacks each element's Waasmaier rows once and evaluates
``f0 = offset; for s, e in zip(scales, exponents): f0 += s*exp(-e*q*q)`` with
the same NumPy operations, in the same order, on the same arrays as
``xraydb.f0``; these tests pin that the bits never move, for every element the
catalog uses and for scalar, 1-D and 2-D ``g`` including 0, under the
installed-xraydb-version guard.
"""

import numpy as np
import pytest
import xraydb

from pyrite.materials import atomic
from pyrite.materials.atomic import cromer_mann_f0
from pyrite.materials.crystal import CRYSTALS
from tests.helpers.native_parity import assert_same_bits


def _catalog_elements():
    elements = {el for info in CRYSTALS.values() for el, _ in info["basis"]}
    return sorted(elements)


def _reference(element, g):
    """The historical evaluation: ``xraydb.f0`` on ``s = g/(4 pi)`` raveled."""
    g_arr = np.asarray(g, dtype=float)
    s = (g_arr / (4.0 * np.pi)).ravel()
    return np.asarray(xraydb.f0(element, s), dtype=float).reshape(g_arr.shape)


@pytest.mark.parametrize("element", _catalog_elements())
def test_f0_1d_matches_xraydb_bits(element):
    g = 4.0 * np.pi * np.array([0.0, 1e-12, 0.25, 1.0, 3.7, 6.0, 12.0, 75.398, 100.0])
    assert cromer_mann_f0(element, g).shape == g.shape
    assert_same_bits(cromer_mann_f0(element, g), _reference(element, g))


@pytest.mark.parametrize("element", _catalog_elements())
def test_f0_2d_and_scalar_match_xraydb_bits(element):
    rng = np.random.default_rng(7)
    g2 = rng.uniform(0.0, 30.0, size=(4, 5))
    g2[0, 0] = 0.0
    got = cromer_mann_f0(element, g2)
    want = _reference(element, g2)
    assert got.shape == (4, 5)
    assert_same_bits(got, want)
    for value in (0.0, 1.5, 23.0):
        scalar = cromer_mann_f0(element, value)
        assert scalar.shape == ()
        assert_same_bits(scalar, _reference(element, value))


def test_f0_int_ion_matches_xraydb_bits():
    g = np.linspace(0.0, 20.0, 33)
    assert_same_bits(cromer_mann_f0(42, g), _reference(42, g))


def test_f0_unknown_ion_keeps_xraydb_error():
    with pytest.raises(ValueError, match="No ion"):
        cromer_mann_f0("Xx", np.array([1.0]))
    with pytest.raises(ValueError, match="No ion"):
        cromer_mann_f0("Xx", 1.0)


def test_f0_version_guard_falls_back_to_xraydb(monkeypatch):
    atomic._f0_coefficients.cache_clear()
    monkeypatch.setattr(atomic, "_F0_XRAYDB_VERSIONS", frozenset())
    assert atomic._f0_coefficients("Mo") is None
    g = np.linspace(0.0, 25.0, 64)
    assert_same_bits(cromer_mann_f0("Mo", g), _reference("Mo", g))
    assert_same_bits(cromer_mann_f0("Mo", 2.5), _reference("Mo", 2.5))
    atomic._f0_coefficients.cache_clear()


def test_f0_coefficients_are_the_xraydb_rows():
    db = xraydb.get_xraydb()
    rows = [r for r in db.get_cache("Waasmaier") if "Mo".title() == r.ion]
    row = rows[0]
    offset, scales, exponents = atomic._f0_coefficients("Mo")
    assert offset == row.offset
    assert_same_bits(scales, db.unpack(row.scale))
    assert_same_bits(exponents, db.unpack(row.exponents))
