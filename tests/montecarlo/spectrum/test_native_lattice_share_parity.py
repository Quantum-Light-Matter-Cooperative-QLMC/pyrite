"""Bit-pattern and routing tests for the native lattice-share correction."""

from unittest.mock import Mock

import numpy as np
import pytest
from numba import config, get_num_threads, set_num_threads

from pyrite import _native
from pyrite._bremslib_table import BremsLibBremsstrahlungTable
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials import _native_reflections, crystal
from pyrite.montecarlo.runner.reflection_cutoff import iter_reflection_shells
from pyrite.montecarlo.spectrum import brem_lattice_share as share

_HKLS = [
    (1, 1, 1),
    (-1, -1, -1),
    (2, 2, 0),
    (2, 2, 2),
    (3, -1, 7),
    (1.25, -0.5, 0.0),
    (0, 0, -4),
    (1, 1, 1),
    (0, 0, 200),
]


@pytest.fixture(params=[1, min(4, config.NUMBA_NUM_THREADS)])
def threads(request):
    previous = get_num_threads()
    set_num_threads(request.param)
    try:
        yield request.param
    finally:
        set_num_threads(previous)


def _assert_bits(got, want):
    assert (got.shape, got.dtype) == (want.shape, want.dtype)
    assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("key", ["mos2", "silicon", "hopg", "cdwo4"])
@pytest.mark.parametrize("bonding", [False, True])
def test_reflection_and_shell_bits(monkeypatch, key, bonding, threads):
    info = crystal.CRYSTALS[key]
    composition = [(el, i * 0.025) for i, el in enumerate(dict(info["basis"]), 1)]
    if not bonding:
        monkeypatch.setitem(crystal.CRYSTALS, key, {**info, "bonding_dF": {}})
    for b, hkls in [(0.0, _HKLS), (0.47, _HKLS[::-1]), (3.0, _HKLS[:5]), (0.12, _HKLS[-1:])]:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        g = np.array([crystal.reciprocal_g_vector(h, info["lattice"])[1] for h in hkls])
        u = np.array([crystal.U_g(key, h, 5000.0, b, bonding_charge=bonding) for h in hkls])
        expected_shells, expected_weights = share.reflection_shell_weights(
            key, hkls, b, composition
        )
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        batch = _native_reflections.reflection_potentials(key, hkls, b, bonding_charge=bonding)
        if native_rounding_verified(*_native_reflections._POTENTIAL_SITES):
            assert batch is not None
            _assert_bits(batch[0], g)
            _assert_bits(batch[1], u)
        else:
            assert batch is None
        shells, weights = share.reflection_shell_weights(key, hkls, b, composition)
        _assert_bits(shells, expected_shells)
        assert list(weights) == list(expected_weights)
        for el in weights:
            _assert_bits(weights[el], expected_weights[el])


def test_reflection_selector(monkeypatch, threads):
    potentials = Mock(wraps=_native.materials_reflection_potentials)
    magnitudes = Mock(wraps=_native.materials_reflection_magnitudes)
    monkeypatch.setattr(_native, "materials_reflection_potentials", potentials)
    monkeypatch.setattr(_native, "materials_reflection_magnitudes", magnitudes)

    def run():
        return share.reflection_shell_weights("silicon", _HKLS, 0.47, [("Si", 0.05)])

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected_g, expected_w = run()
    potentials.assert_not_called()
    magnitudes.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    sites = _native_reflections._POTENTIAL_SITES
    verified = native_rounding_verified(*sites)
    run()
    assert potentials.call_count == magnitudes.call_count == int(verified)
    if verified:
        assert potentials.call_args.kwargs["threads"] == threads
    potentials.reset_mock()
    magnitudes.reset_mock()
    for site in sites:
        with monkeypatch.context() as unverified:
            unverified.setattr(native_reference, "_verified", native_reference._verified - {site})
            g, w = run()
        _assert_bits(g, expected_g)
        _assert_bits(w["Si"], expected_w["Si"])
        potentials.assert_not_called()
        magnitudes.assert_not_called()


def test_lazy_shell_prefix_order(monkeypatch):
    # Includes cutoffs on both sides of the 16,384-candidate operand-order
    # threshold in the family metric and can contain tied metrics.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = list(iter_reflection_shells("mos2", 0.47, 23.0, 1.5))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert list(iter_reflection_shells("mos2", 0.47, 23.0, 1.5)) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_corrected_group_bits(monkeypatch, dtype, threads):
    rng = np.random.default_rng(1432)
    theta_nodes = np.array([15.0, 37.0, 60.0, 129.0])
    theta = np.sort(np.r_[np.linspace(0.0, 180.0, 137), theta_nodes])
    kernel = share.LatticeShareKernel(
        np.array([1.5, 3.4, 6.0]),
        np.array([20.0, 45.0]),
        theta_nodes,
        np.linspace(0.0, 1.05, 10),
        rng.random((3, 2, 4, 9)),
        1,
        1,
    )
    base = rng.uniform(0.1, 3.0, (5, 3, theta.size)).astype(dtype)
    base[0, 1, 5] = -0.25  # clamp even outside the correction range
    table = BremsLibBremsstrahlungTable(
        14,
        "si",
        "original",
        np.array([15.0, 20.0, 30.0, 45.0, 50.0]),
        np.array([0.01, 0.15, 1.0]),
        np.full(5, 0.99),
        rng.random((5, 3)).astype(dtype),
        np.deg2rad(theta),
        base,
    )
    entries = [
        (table, "Si", 0.05, np.array([2e-11, 0.0, 3e-10])),
        (table, "C", 0.02, np.array([0.0, 6e-10, 5e-10])),
    ]

    def tables():
        return share._lattice_share_tables(entries, kernel, np.array([2.0, 3.4, 5.5]))

    names = ("spectrum_host_share_integrals", "spectrum_host_share_theta_delta")
    spies = [Mock(wraps=getattr(_native, name)) for name in names]
    for name, spy in zip(names, spies, strict=True):
        monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = tables()
    for spy in spies:
        spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    for (actual, info), (want, want_info) in zip(tables(), expected, strict=True):
        _assert_bits(actual.scaled_ddcs_mb_sr, want.scaled_ddcs_mb_sr)
        _assert_bits(actual.scaled_sdcs_mb, want.scaled_sdcs_mb)
        assert info == want_info
        assert info.removed_fraction.hex() == want_info.removed_fraction.hex()
    assert spies[0].call_args.kwargs["threads"] == threads
    if native_rounding_verified("numpy_interp"):
        assert spies[1].call_args.kwargs["threads"] == threads
    spies[1].reset_mock()
    monkeypatch.setattr(
        native_reference, "_verified", native_reference._verified - {"numpy_interp"}
    )
    tables()
    spies[1].assert_not_called()


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("hkl", np.array([[1, 1, 1]])),
        ("g_mag", np.zeros(1)),
        ("positions", np.zeros((1, 2))),
        ("site_elements", np.array([1], np.int64)),
        ("elements", [(14.0, np.ones(2))]),
        ("b_ang2", "not a factor"),
        ("volume_ang3", 0.0),
        ("potential_scale", np.nan),
        ("bonding", (np.zeros((1, 3), np.int64), np.zeros(0, complex))),
        ("threads", -1),
    ],
)
def test_potential_binding_validation(name, bad):
    args = dict(
        hkl=np.ones((1, 3)),
        g_mag=np.ones(1),
        positions=np.zeros((1, 3)),
        site_elements=np.zeros(1, np.int64),
        elements=[(14.0, np.ones(1))],
        b_ang2=0.47,
        volume_ang3=10.0,
        potential_scale=1.0,
    )
    args[name] = bad
    with pytest.raises(ValueError, match=name):
        _native.materials_reflection_potentials(**args)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("base", np.zeros((2, 1, 2))),
        ("ddcs", np.zeros((1, 2, 2), np.float32)),
        ("touched", np.ones(2, bool)),
        ("widths", np.ones(2)),
        ("cosine", [0.5]),
        ("sine", np.ones(3)),
        ("threads", 1.25),
    ],
)
def test_integral_binding_validation(name, bad):
    args = dict(
        base=np.ones((1, 2, 2)),
        ddcs=np.ones((1, 2, 2)),
        touched=np.ones(1, bool),
        widths=np.ones(1),
        cosine=np.ones(1),
        sine=np.ones(1),
    )
    args[name] = bad
    with pytest.raises(ValueError, match=name):
        _native.spectrum_host_share_integrals(**args)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("theta", np.zeros((1, 2))),
        ("nodes", np.array([1.0, 1.0])),
        ("delta", np.ones((1, 2))),
        ("threads", -5),
    ],
)
def test_theta_binding_validation(name, bad):
    args = dict(theta=np.ones(1), nodes=np.array([0.0, 1.0]), delta=np.ones((2, 2)))
    args[name] = bad
    with pytest.raises(ValueError, match=name):
        _native.spectrum_host_share_theta_delta(**args)
