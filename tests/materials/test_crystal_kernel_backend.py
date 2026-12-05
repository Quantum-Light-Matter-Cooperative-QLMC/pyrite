"""Backend selection and same-machine bit parity for crystal numerics."""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials import CATALOG, crystal
from pyrite.materials._structure_factors import bonding_corrections

_LATTICE = dict(system="general", a=2.891, b=3.789, c=5.013, alpha=78.3, beta=92.5, gamma=109.7)
_HKL = (2, 2, 2)
_ENERGIES = np.array([[502.1, 3443.3751379784744], [7891.1, 30000.0]])


_GATED = {
    "reciprocal_basis": ("blas_dot",),
    "reciprocal_g_vector": ("blas_dot", "blas_gemv"),
    "bonding_corrections": ("blas_dot", "blas_gemv"),
    "structure_factor": ("blas_dot", "numpy_complex_mul"),
    "chi_g": ("numpy_complex_mul",),
}


def _bonding():
    spec = CATALOG.crystal("silicon")
    return bonding_corrections(
        spec.measured_structure_factors,
        spec.lattice,
        spec.basis,
        g_of=lambda hkl: crystal.reciprocal_g_vector(hkl, spec.lattice)[1],
        f0_of=crystal.cromer_mann_f0,
    )


def _assert_result(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, tuple):
        for a, e in zip(actual, expected, strict=True):
            _assert_result(a, e)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_result(actual[key], expected[key])
    else:
        a, e = np.asarray(actual), np.asarray(expected)
        assert (a.shape, a.dtype, a.flags.c_contiguous) == (e.shape, e.dtype, e.flags.c_contiguous)
        assert a.tobytes() == e.tobytes()


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("direct_lattice_vectors", lambda: crystal._direct_lattice_vectors(_LATTICE)),
        ("cross3", lambda: crystal._cross3(np.array([0.1, 0.2, 0.3]), np.array([0.5, -0.6, 0.7]))),
        ("reciprocal_basis", lambda: crystal._reciprocal_basis(_LATTICE)),
        (
            "reciprocal_g_vector",
            lambda: crystal.reciprocal_g_vector((1.25, -0.675, 2.875), _LATTICE),
        ),
        ("beta_from_Ee", lambda: crystal.beta_from_Ee(10425.900101825098)),
        ("g_mag", lambda: crystal.g_mag(2.7)),
        ("debye_waller", lambda: crystal.debye_waller(np.float64(12.287697100769332), 1.0)),
        ("bonding_charge_correction", lambda: crystal.bonding_charge_correction("silicon", _HKL)),
        ("bonding_corrections", _bonding),
        ("structure_factor", lambda: crystal.structure_factor("silicon", _HKL, 2500.0, 0.46)),
        ("structure_factor", lambda: crystal.structure_factor("silicon", _HKL, _ENERGIES, 0.46)),
        ("chi_g", lambda: crystal.chi_g("silicon", _HKL, 2500.0, 0.46)),
        ("chi_g", lambda: crystal.chi_g("silicon", _HKL, _ENERGIES, 0.46)),
        ("chi_g", lambda: crystal.chi_g("hopg", _HKL, _ENERGIES, 0.46)),
    ],
)
def test_crystal_selector(monkeypatch, twin, call):
    monkeypatch.setattr(crystal, "_RECIP_BASIS_CACHE", {})
    name = f"materials_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    sites = _GATED.get(twin, ())
    if not sites or native_rounding_verified(*sites):
        spy.assert_called()
    else:
        spy.assert_not_called()
    _assert_result(actual, expected)
    for site in sites:
        spy.reset_mock()
        crystal._RECIP_BASIS_CACHE.clear()
        monkeypatch.setattr(
            native_reference, "_verified", frozenset(native_reference.SITE_PROBES) - {site}
        )
        _assert_result(call(), expected)
        spy.assert_not_called()


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_crystal_validation(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    with pytest.raises(ValueError, match="^unknown crystal system 'invalid'$"):
        crystal._direct_lattice_vectors({"system": "invalid"})
    with pytest.raises(OverflowError, match="cannot convert float infinity to integer"):
        crystal.bonding_charge_correction("silicon", (np.inf, 0, 0))
    with pytest.raises(ZeroDivisionError, match="float division by zero"):
        crystal.g_mag(0.0)
