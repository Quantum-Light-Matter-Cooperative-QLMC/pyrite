"""Bit-pattern and dispatch regressions for host crystal reflection setup."""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials import _native_reflections, crystal

_HKLS = [(1, 1, 1), (2, 2, 2), (-2, -2, -2), (0, 0, 2), (3, -1, 7), (1.25, -0.5, 0.0)]
_ENERGIES = np.array(
    [0.01, 284.1, 284.3, 1838.8, 1839.2, 2471.8, 2472.2, 2519.9, 2520.3, 20000.1, 20000.7, 2e6]
)
# The catalog crystals the crystal tests use, minus hopg (its ELSEPA table is
# absent in this environment).
_CRYSTAL_KEYS = sorted(set(crystal.CRYSTALS) - {"hopg"})
# NumPy elides the right-hand temporary of `stored * temporary` from 256 KiB,
# i.e. 16384 complex128 values, reversing the multiply operands. mos2 at
# g_max 20 / 22 1/Angstrom brackets that threshold (14328 / 19082 candidates),
# and the production selection cap enumerates the full 769554.
_ELISION_BELOW_INVANG = 20.0
_ELISION_ABOVE_INVANG = 22.0
_FULL_SIZE_INVANG = 4.0 * np.pi * 6.0


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("key", _CRYSTAL_KEYS)
@pytest.mark.parametrize("use_henke", [False, True])
@pytest.mark.parametrize("bonding_charge", [False, True])
@pytest.mark.parametrize("B_ang2", [0.0, 0.47])
def test_coupling_table_bits(monkeypatch, key, use_henke, bonding_charge, B_ang2):
    def tables():
        return crystal.reflection_coupling_tables(
            key, _HKLS, _ENERGIES, B_ang2, use_henke, bonding_charge=bonding_charge
        )

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = tables()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = tables()
    for got, want in zip(actual, expected, strict=True):
        _assert_bits(got, want)
    if use_henke:
        assert np.isnan(actual[0][:, [0, -1]]).all()
        assert np.isnan(actual[1][:, [0, -1]]).all()
        assert np.isfinite(actual[2:]).all()


@pytest.mark.parametrize(
    ("key", "energy", "cutoff"),
    [(key, 2520.3, 5.5) for key in _CRYSTAL_KEYS]
    + [
        ("mos2", 1000.0, _ELISION_BELOW_INVANG),
        ("mos2", 1000.0, _ELISION_ABOVE_INVANG),
        ("silicon", 1000.0, 22.0),
    ],
)
@pytest.mark.parametrize("use_henke", [False, True])
def test_reflection_family_bits(monkeypatch, key, energy, cutoff, use_henke):
    group = Mock(wraps=_native_reflections.group_reflections)
    monkeypatch.setattr(crystal, "group_reflections", group)
    monkeypatch.setattr(_native_reflections, "group_reflections", group)
    args = (key, energy, 0.47, use_henke, cutoff)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = crystal._reflection_families(*args)
    want = group.call_args.args
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = crystal._reflection_families(*args)
    assert list(actual.items()) == list(expected.items())
    for got, ref in zip(group.call_args.args, want, strict=True):
        _assert_bits(got, ref)


def test_reflection_family_full_size(monkeypatch):
    """Production-size enumeration (the layered/mos2_5mev selection cap).

    769554 candidates exceed the 16384-element temporary-elision threshold,
    so NumPy reverses the ``F * exp(...)`` multiply operands there; the twin
    must follow the reversed order to stay bit-identical.
    """
    group = Mock(wraps=_native_reflections.group_reflections)
    monkeypatch.setattr(crystal, "group_reflections", group)
    monkeypatch.setattr(_native_reflections, "group_reflections", group)
    args = ("mos2", 1000.0, 0.47, True, _FULL_SIZE_INVANG)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = crystal._reflection_families(*args)
    want = group.call_args.args
    assert want[0].shape[0] >= 16_384
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = crystal._reflection_families(*args)
    assert list(actual.items()) == list(expected.items())
    for got, ref in zip(group.call_args.args, want, strict=True):
        _assert_bits(got, ref)


@pytest.mark.parametrize("use_henke", [False, True])
@pytest.mark.parametrize("bonding_charge", [False, True])
def test_coupling_table_full_size(monkeypatch, use_henke, bonding_charge):
    """Tables over the full mos2 reflection set above the elision threshold."""
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    hkl_list = crystal.dominant_reflections(
        "mos2", n_families=10**9, B_ang2=0.47, g_max_invang=_ELISION_ABOVE_INVANG
    )
    # 15930 kept members; the underlying enumeration is 19082 candidates,
    # above the 16384-element elision threshold.
    assert len(hkl_list) > 15_000

    def tables():
        return crystal.reflection_coupling_tables(
            "mos2", hkl_list, _ENERGIES, 0.47, use_henke, bonding_charge=bonding_charge
        )

    expected = tables()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = tables()
    for got, want in zip(actual, expected, strict=True):
        _assert_bits(got, want)
    if use_henke:
        assert np.isnan(actual[0][:, [0, -1]]).all()
        assert np.isnan(actual[1][:, [0, -1]]).all()
        assert np.isfinite(actual[2:]).all()


class _NumPyProxy:
    def __getattr__(self, name):
        return getattr(np, name)


@pytest.mark.parametrize("family", [False, True], ids=["coupling", "families"])
def test_reflection_selector(monkeypatch, family):
    if family:
        names = ("materials_reflection_candidates", "materials_reflection_metrics")
        sites = _native_reflections._FAMILY_SITES

        def run(xp=np):
            return crystal._reflection_families("hbn", 1000.0, 0.47, True, 8.0)

        def check(got, want):
            assert list(got.items()) == list(want.items())
    else:
        names = ("materials_reflection_magnitudes", "materials_reflection_coupling_tables")
        sites = _native_reflections._COUPLING_SITES

        def run(xp=np):
            return crystal.reflection_coupling_tables("silicon", _HKLS, _ENERGIES, 0.47, xp=xp)

        def check(got, want):
            for actual, expected in zip(got, want, strict=True):
                _assert_bits(actual, expected)

    spies = [Mock(wraps=getattr(_native, name)) for name in names]
    for name, spy in zip(names, spies, strict=True):
        monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    reference = run()
    for spy in spies:
        spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    verified = native_rounding_verified(*sites)
    check(run(), reference)
    assert [spy.call_count for spy in spies] == [int(verified)] * len(spies)
    for spy in spies:
        spy.reset_mock()
    if not family:
        check(run(xp=_NumPyProxy()), reference)
        for spy in spies:
            spy.assert_not_called()
    for site in sites:
        with monkeypatch.context() as unverified:
            unverified.setattr(native_reference, "_verified", native_reference._verified - {site})
            check(run(), reference)
        for spy in spies:
            spy.assert_not_called()


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("hkl", np.empty((1, 3), dtype=np.int64)),
        ("hkl", np.empty((3,))),
        ("reciprocal_basis", np.empty((2, 3))),
        ("reciprocal_basis", np.eye(3, dtype=np.float32)),
    ],
)
def test_magnitude_binding_validation(name, bad):
    args = {"hkl": np.ones((1, 3)), "reciprocal_basis": np.eye(3)}
    args[name] = bad
    with pytest.raises(ValueError, match=name):
        _native.materials_reflection_magnitudes(**args)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("g_mag", np.ones(2)),
        ("site_elements", np.array([1], dtype=np.int64)),
        ("positions", np.ones((1, 2))),
        ("factors", np.ones((1, 1))),
        ("factors", np.ones(1, complex)),
    ],
)
def test_metric_binding_validation(name, bad):
    args = {
        "hkl": np.ones((1, 3)),
        "g_mag": np.ones(1),
        "positions": np.zeros((1, 3)),
        "site_elements": np.array([0], dtype=np.int64),
        "factors": np.ones((1, 1), complex),
        "b_ang2": 0.47,
    }
    args[name] = bad
    with pytest.raises(ValueError, match=name):
        _native.materials_reflection_metrics(**args)


def _group_reflections_reference(hkl, g_mag, metric):
    fams = {}
    for i in range(hkl.shape[0]):
        key = (round(float(g_mag[i]), 6), round(float(metric[i]), 9))
        fams.setdefault(key, []).append(tuple(int(x) for x in hkl[i]))
    return fams


def test_group_reflections_matches_the_per_element_loop():
    rng = np.random.default_rng(1432)
    hkl = rng.integers(-9, 10, size=(4_000, 3)).astype(float)
    hkl[:7] = -0.0
    g_mag = np.round(rng.uniform(0.1, 3.0, 4_000), 3) + rng.choice([0.0, 4e-7, 5e-7, -5e-7], 4_000)
    metric = rng.uniform(0.0, 2e-3, 4_000)
    metric[::5] = metric[0]
    metric[1] = -0.0
    want = _group_reflections_reference(hkl, g_mag, metric)
    got = _native_reflections.group_reflections(hkl, g_mag, metric)
    assert [repr(item) for item in got.items()] == [repr(item) for item in want.items()]
    assert all(type(i) is int for rows in got.values() for row in rows for i in row)
