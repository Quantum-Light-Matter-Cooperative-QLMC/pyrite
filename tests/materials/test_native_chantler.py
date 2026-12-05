"""Bit-pattern parity of the Rust Chantler twin (`pyrite._native.materials_chantler_f1f2`)
with xraydb's `f1_chantler`/`f2_chantler`, and of `henke_dispersion` across backends.

The twin ports xraydb 4.6.1's `_from_chantler` for both columns: the window
trim, the `1e-99` floor, SciPy 1.18.1's FITPACK interpolating cubic spline for
f1 (`curfit`/`fpcurf` s=0, `fpbspl`, `fpgivs`, `fprota`, `fpback`, `splev` ext=0)
and the log-log `np.interp`/`np.exp` interpolation for f2. Comparisons are on
``.view(np.uint64)`` so -0.0/0.0 and NaN payloads are distinguished too.
"""

from unittest.mock import Mock

import numpy as np
import pytest
import xraydb
from xraydb import get_xraydb

from pyrite import _native
from pyrite.materials import atomic as atomic_module
from pyrite.materials.atomic import _chantler_nodes, henke_dispersion, load_henke
from pyrite.materials.catalog import load_material_catalog
from tests.helpers.native_parity import assert_same_bits

#: Elements that must be covered on top of the catalog's own.
REQUIRED_ELEMENTS = ("Si", "Cu", "Mo", "W", "Au")


def _catalog_elements():
    """Every element symbol the bundled catalog's media and crystals use."""
    catalog = load_material_catalog()
    elements = {element for medium in catalog.media.values() for element, _ in medium.composition}
    for crystal in catalog.crystals.values():
        elements.update(element for element, _ in crystal.composition)
    return sorted(elements, key=xraydb.atomic_number)


def _elements():
    known = set(_catalog_elements())
    known.update(REQUIRED_ELEMENTS)
    return sorted(known, key=xraydb.atomic_number)


def _queries(te, rng):
    """Queries across one table: random, at/next to every node, near both
    window ends, endpoint-exact, short, long and unsorted."""
    lo, hi = te[0], te[-1]
    parts = [
        np.exp(rng.uniform(np.log(lo), np.log(hi), 256)),
        te,
        np.nextafter(te, -np.inf),
        np.nextafter(te, np.inf),
        np.array([te[0], te[1], te[3], te[4], te[-5], te[-4], te[-2], te[-1]]),
        np.array([np.nextafter(te[0], np.inf), np.nextafter(te[-1], -np.inf)]),
        te[5:9],
        np.exp(rng.uniform(np.log(lo), np.log(hi), 4096)),
    ]
    big = np.exp(rng.uniform(np.log(lo), np.log(hi), 512))
    parts.append(big[::-1].copy())
    parts.append(rng.permutation(big))
    energies = np.concatenate(parts)
    return energies[(energies >= lo) & (energies <= hi)]


@pytest.mark.parametrize("element", _elements())
def test_chantler_f1f2_bits_match_xraydb(element):
    te, f1, f2 = _chantler_nodes(element)
    energies = _queries(te, np.random.default_rng(20260921))
    # Compare in chunks: the window trim is per call, so both sides must see
    # the same query set. Tables with repeated nodes (e.g. Cs) make xraydb's
    # UnivariateSpline reject windows containing them; the twin must refuse
    # the same calls.
    for start in range(0, energies.size, 64):
        chunk = energies[start : start + 64]
        try:
            want_f1 = np.atleast_1d(np.asarray(xraydb.f1_chantler(element, chunk), dtype=float))
        except ValueError:
            with pytest.raises(ValueError):
                _native.materials_chantler_f1f2(chunk, te, f1, f2)
            continue
        want_f2 = np.atleast_1d(np.asarray(xraydb.f2_chantler(element, chunk), dtype=float))
        got_f1, got_f2 = _native.materials_chantler_f1f2(chunk, te, f1, f2)
        assert_same_bits(got_f1, want_f1)
        assert_same_bits(got_f2, want_f2)


@pytest.mark.parametrize("element", REQUIRED_ELEMENTS)
def test_chantler_single_energy_scalar_path(element):
    te, f1, f2 = _chantler_nodes(element)
    for energy in (te[len(te) // 2], te[1], np.nextafter(te[0], np.inf), te[-1]):
        query = np.array([energy])
        got_f1, got_f2 = _native.materials_chantler_f1f2(query, te, f1, f2)
        assert got_f1.shape == (1,) and got_f2.shape == (1,)
        assert_same_bits(got_f1, np.atleast_1d(xraydb.f1_chantler(element, query)))
        assert_same_bits(got_f2, np.atleast_1d(xraydb.f2_chantler(element, query)))


def test_chantler_binding_validates_arguments():
    te, f1, f2 = _chantler_nodes("Si")
    query = np.array([8048.0])
    with pytest.raises(ValueError, match="energies"):
        _native.materials_chantler_f1f2(query.astype(np.float32), te, f1, f2)
    with pytest.raises(ValueError, match="energies"):
        _native.materials_chantler_f1f2(np.ones((4, 2))[:, 0], te, f1, f2)
    with pytest.raises(ValueError, match="energies"):
        _native.materials_chantler_f1f2(8048.0, te, f1, f2)
    with pytest.raises(ValueError, match="nodes_e"):
        _native.materials_chantler_f1f2(query, te.reshape(1, -1), f1, f2)
    with pytest.raises(ValueError, match="nodes_f1"):
        _native.materials_chantler_f1f2(query, te, f1[:-1], f2)
    with pytest.raises(ValueError, match="nodes_f2"):
        _native.materials_chantler_f1f2(query, te, f1, f2[::2])
    with pytest.raises(ValueError, match="no Chantler node"):
        _native.materials_chantler_f1f2(np.array([0.5]), te, f1, f2)
    with pytest.raises(ValueError, match="must not be empty"):
        _native.materials_chantler_f1f2(np.array([]), te, f1, f2)


def _henke_energies(element, rng):
    emin, emax = atomic_module._chantler_bounds(element)
    inside = np.exp(rng.uniform(np.log(emin * 1.000001), np.log(emax * 0.999999), 300))
    outside = np.array([0.0, -5.0, emin, emax, emax * 1.5, 1e9])
    return np.concatenate((inside, outside, rng.permutation(inside)[:50]))


@pytest.mark.parametrize("element", REQUIRED_ELEMENTS)
def test_henke_dispersion_bits_across_backends(element, monkeypatch):
    rng = np.random.default_rng(77)
    energies = _henke_energies(element, rng)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    ref_fp, ref_fpp = henke_dispersion(element, energies)
    memo_fp, memo_fpp = henke_dispersion(element, energies)
    assert memo_fp is ref_fp and memo_fpp is ref_fpp  # memo returns the frozen pair
    assert not ref_fp.flags.writeable and not ref_fpp.flags.writeable

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    got_fp, got_fpp = henke_dispersion(element, energies)
    assert_same_bits(got_fp, ref_fp)
    assert_same_bits(got_fpp, ref_fpp)
    assert not got_fp.flags.writeable and not got_fpp.flags.writeable
    memo2_fp, memo2_fpp = henke_dispersion(element, energies)
    assert memo2_fp is got_fp and memo2_fpp is got_fpp

    # Out-of-range positions are NaN in both, with the same bit pattern.
    emin, emax = atomic_module._chantler_bounds(element)
    out = (energies <= emin) | (energies >= emax)
    assert np.all(np.isnan(got_fp[out])) and np.all(np.isnan(ref_fp[out]))
    assert_same_bits(got_fp[out], ref_fp[out])

    # Scalar (0-d) request and strict "raise" mode agree across backends too.
    scalar = float(np.exp(rng.uniform(np.log(emin * 1.01), np.log(emax * 0.99))))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    ref_scalar = henke_dispersion(element, scalar)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    got_scalar = henke_dispersion(element, scalar)
    assert got_scalar[0].shape == ref_scalar[0].shape == ()
    assert_same_bits(got_scalar[0], ref_scalar[0])
    assert_same_bits(got_scalar[1], ref_scalar[1])

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    with pytest.raises(ValueError, match="outside Chantler range"):
        henke_dispersion(element, energies, "raise")
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    with pytest.raises(ValueError, match="outside Chantler range"):
        henke_dispersion(element, energies, "raise")
    clean = energies[(energies > emin) & (energies < emax)][:25]
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    ref_raise = henke_dispersion(element, clean, "raise")
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    got_raise = henke_dispersion(element, clean, "raise")
    assert_same_bits(got_raise[0], ref_raise[0])
    assert_same_bits(got_raise[1], ref_raise[1])


def test_load_henke_bits_across_backends(monkeypatch):
    for element in ("Si", "W", "Au"):
        load_henke.cache_clear()
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        ref = load_henke(element)
        load_henke.cache_clear()
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        got = load_henke(element)
        assert_same_bits(got[0], ref[0])
        assert_same_bits(got[1], ref[1])
        assert_same_bits(got[2], ref[2])
        load_henke.cache_clear()


def _spy_on_twin(monkeypatch):
    spy = Mock(wraps=_native.materials_chantler_f1f2)
    monkeypatch.setattr(_native, "materials_chantler_f1f2", spy)
    return spy


def test_twin_called_under_rust_with_verified_sites(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert atomic_module.native_rounding_verified(*atomic_module._CHANTLER_SITES)
    spy = _spy_on_twin(monkeypatch)
    henke_dispersion("Si", np.array([8048.0, 9000.0, 30000.0]))
    spy.assert_called_once()
    args = spy.call_args.args
    assert args[0].shape == (3,)
    assert args[1].ndim == args[2].ndim == args[3].ndim == 1


def test_twin_not_called_under_numba(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    spy = _spy_on_twin(monkeypatch)
    fp, fpp = henke_dispersion("Si", np.array([8048.0, 9000.0]))
    spy.assert_not_called()
    assert_same_bits(fp, xraydb.f1_chantler("Si", np.array([8048.0, 9000.0])))
    assert_same_bits(fpp, xraydb.f2_chantler("Si", np.array([8048.0, 9000.0])))


def test_twin_not_called_with_an_unverified_site(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(atomic_module, "native_rounding_verified", lambda *sites: False)
    spy = _spy_on_twin(monkeypatch)
    energies = np.array([8048.0, 9000.0])
    fp, fpp = henke_dispersion("Si", energies)
    spy.assert_not_called()
    assert_same_bits(fp, xraydb.f1_chantler("Si", energies))
    assert_same_bits(fpp, xraydb.f2_chantler("Si", energies))


def test_twin_not_called_for_an_unknown_xraydb_version(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(xraydb, "__version__", "0.0.0-unknown")
    spy = _spy_on_twin(monkeypatch)
    energies = np.array([8048.0, 9000.0])
    fp, fpp = henke_dispersion("Si", energies)
    spy.assert_not_called()
    assert_same_bits(fp, xraydb.f1_chantler("Si", energies))
    assert_same_bits(fpp, xraydb.f2_chantler("Si", energies))


def test_load_henke_routes_through_the_twin(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert atomic_module.native_rounding_verified(*atomic_module._CHANTLER_SITES)
    spy = _spy_on_twin(monkeypatch)
    load_henke.cache_clear()
    try:
        load_henke("Cu")
        spy.assert_called_once()
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        load_henke.cache_clear()
        load_henke("Cu")
        spy.assert_called_once()  # still one call: numba keeps the reference
    finally:
        load_henke.cache_clear()


def test_node_cache_reads_xraydb_once_per_element(monkeypatch):
    db = get_xraydb()
    calls = []
    real_unpack = db.unpack

    def counting_unpack(value):
        calls.append(value)
        return real_unpack(value)

    monkeypatch.setattr(db, "unpack", counting_unpack)
    atomic_module._chantler_nodes.cache_clear()
    try:
        first = atomic_module._chantler_nodes("Si")
        second = atomic_module._chantler_nodes("Si")
        assert first is second
        assert len(calls) == 3  # energy, f1, f2 -- once per element
    finally:
        atomic_module._chantler_nodes.cache_clear()
