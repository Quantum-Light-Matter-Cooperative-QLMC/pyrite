"""Exercise backend selection from the production attenuation and thermal paths."""

from collections import OrderedDict
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.materials import attenuation
from pyrite.materials import photon_cross_sections as photon
from pyrite.materials.channeling import thermal

_ENERGY = np.geomspace(1.0, 1e11, 24).reshape(4, 6)[:, ::2]
_DEPTH = np.array([[0.0, 1.4, 5.0]])
_COMPOSITION = [("Si", 0.04), ("Fe", 0.03)]
_LAYERS = [(0.0, 1.5, _COMPOSITION), (1.5, 5.0, [("C", 0.06)])]
_DISTANCES = np.array([[0.0], [0.25], [5.0], [7.0]])


def _interpolate():
    knots = photon._table()[14][photon.PHOTON_CHANNELS["photoelectric"]]
    return photon._interpolate(*knots, _ENERGY)


def _assert_result(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_result(actual[key], expected[key])
    else:
        a, b = np.asarray(actual), np.asarray(expected)
        assert (a.shape, a.dtype, a.flags.writeable) == (b.shape, b.dtype, b.flags.writeable)
        assert a.flags.c_contiguous == b.flags.c_contiguous
        assert a.flags.f_contiguous == b.flags.f_contiguous
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("interpolate", _interpolate),
        ("photon_cross_sections", lambda: photon.photon_cross_sections_ang2("Si", _ENERGY)),
        (
            "total_photon_cross_section",
            lambda: photon.total_photon_cross_section_ang2("Si", _ENERGY),
        ),
        ("mu_total_inv_ang", lambda: attenuation._mu_total_inv_ang(_COMPOSITION, _ENERGY)),
        ("layer_dz", lambda: attenuation._layer_dz(_DEPTH.ravel()[::2], -0.9, 0.25, 4.0)),
        (
            "layer_path_length",
            lambda: attenuation._layer_path_length(_DEPTH, 0.0, _DISTANCES, 0.25, 4.0),
        ),
        ("stack_tau", lambda: attenuation._stack_tau(_LAYERS, _DEPTH, -0.3, _ENERGY)),
        (
            "stack_tau",
            lambda: attenuation._stack_tau(
                _LAYERS, _DEPTH, 0.6, _ENERGY, exit_distance_ang=_DISTANCES
            ),
        ),
        ("debye_integral", lambda: thermal.debye_integral(_ENERGY / 1e6)),
        ("debye_integral", lambda: thermal.debye_integral(np.asfortranarray(_ENERGY / 1e6))),
        ("debye_integral", lambda: thermal.debye_integral(5.16)),
        ("debye_b_factor", lambda: thermal.debye_b_factor(_ENERGY / 1e6, 27, 650)),
        ("fit_debye_temperature", lambda: thermal.fit_debye_temperature(0.43, 300, 27)),
    ],
)
def test_attenuation_and_thermal_selector(monkeypatch, twin, call):
    monkeypatch.setattr(photon, "_TOTAL_MEMO", OrderedDict())
    name = f"materials_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()

    photon._TOTAL_MEMO.clear()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    site = {
        "layer_dz": "numpy_signed_zero",
        "layer_path_length": "numpy_signed_zero",
        "stack_tau": "numpy_signed_zero",
        "fit_debye_temperature": "scipy_brent",
    }.get(twin)
    if site is None or native_rounding_verified(site):
        spy.assert_called()
    else:
        spy.assert_not_called()
    _assert_result(actual, expected)
    if site:
        spy.reset_mock()
        monkeypatch.setattr(
            native_reference, "_verified", frozenset(native_reference.SITE_PROBES) - {site}
        )
        _assert_result(call(), expected)
        spy.assert_not_called()


def test_rust_total_preserves_readonly_memo(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(photon, "_TOTAL_MEMO", OrderedDict())
    spy = Mock(wraps=_native.materials_total_photon_cross_section)
    monkeypatch.setattr(_native, "materials_total_photon_cross_section", spy)
    first = photon.total_photon_cross_section_ang2("Si", _ENERGY)
    second = photon.total_photon_cross_section_ang2("Si", _ENERGY.copy())
    spy.assert_called_once()
    assert first is second
    assert not second.flags.writeable


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize("exit_distance", [None, _DISTANCES])
@pytest.mark.parametrize(
    ("depth", "evaluated"),
    [(np.array([[0.0, 0.7, 1.4, 3.0, 5.0]]), (4, 1)), (_DEPTH[:, :1], (4, 5))],
)
def test_stack_tau_evaluates_broadcast_energies_once(
    monkeypatch, backend, exit_distance, depth, evaluated
):
    # Channeling spectra broadcast one line energy across every depth: mu is
    # evaluated per distinct energy when the depth grid spans the broadcast axis.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(photon, "_TOTAL_MEMO", OrderedDict())
    energy = np.broadcast_to(_ENERGY[:, :1], (4, 5))
    expected = attenuation._stack_tau(
        _LAYERS, depth, -0.3, energy.copy(), exit_distance_ang=exit_distance
    )
    photon._TOTAL_MEMO.clear()
    actual = attenuation._stack_tau(_LAYERS, depth, -0.3, energy, exit_distance_ang=exit_distance)
    _assert_result(actual, expected)
    assert {key[1] for key in photon._TOTAL_MEMO} == {evaluated}


def test_f32_geometry_stays_on_reference(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    spy = Mock(wraps=_native.materials_layer_dz)
    monkeypatch.setattr(_native, "materials_layer_dz", spy)
    result = attenuation._layer_dz(_DEPTH.astype(np.float32), 0.4, 0.0, 5.0)
    spy.assert_not_called()
    assert result.dtype == np.float32


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_preserved_validation(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    with pytest.raises(KeyError, match="Unknown element symbol"):
        photon.total_photon_cross_section_ang2("unknown", _ENERGY)
    with pytest.raises(ValueError, match="energy_eV must be one-dimensional"):
        attenuation.linear_attenuation_inv_mm("silicon", _ENERGY)
    with pytest.raises(ValueError, match="Debye integral requires y > 0"):
        thermal.debye_integral(np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="temperature_K must be positive"):
        thermal.debye_b_factor(0.0, 26.0, 640.0)
    with pytest.raises(ValueError, match="B_ang2 must be positive"):
        thermal.fit_debye_temperature(0.0, 300.0, 26.0)
    with pytest.raises(ValueError, match=r"f\(a\) and f\(b\) must have different signs"):
        thermal.fit_debye_temperature(1e-50, 300.0, 26.0)
    with pytest.raises(OverflowError):
        thermal.debye_b_factor(30.0, 12.0, 1e160)
    with (
        np.errstate(divide="ignore"),
        pytest.raises(ValueError, match="Debye integral requires y > 0"),
    ):
        thermal.debye_b_factor(1e300, 12.0, 1e-300)
