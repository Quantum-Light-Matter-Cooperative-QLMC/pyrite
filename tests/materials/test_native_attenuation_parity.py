"""Bit-pattern comparisons for EPDL interpolation and layered Beer–Lambert depth."""

import numpy as np
import pytest
from xraydb import atomic_symbol

from pyrite import _native
from pyrite.materials import attenuation
from pyrite.materials import photon_cross_sections as photon

_BAND = (photon.EPDL_E_MIN_EV, photon.EPDL_E_MAX_EV)
_LAYERS = [
    (0.0, 13.7, [("Si", 0.041), ("O", 0.083)]),
    (13.7, 180.0, [("C", 0.12)]),
    (180.0, 230.5, [("Au", 0.06), ("Ni", 0.013)]),
]


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")


def _assert_bits(actual, expected):
    assert actual.shape == np.shape(expected)
    assert actual.dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(actual.view(np.uint64), np.asarray(expected).view(np.uint64))


@pytest.mark.parametrize("z", range(1, 101))
def test_epdl_channels_and_total_bits(z):
    tables = photon._table()[z]
    knots = tuple(tables[mt] for mt in photon.PHOTON_CHANNELS.values())
    dense = np.geomspace(*_BAND, 8192)
    bounds = np.array(_BAND)
    for e, s in knots:
        energy = np.sort(
            np.concatenate((dense, e, np.nextafter(e, -np.inf), np.nextafter(e, np.inf)))
        )
        _assert_bits(
            _native.materials_interpolate(e, s, energy),
            photon._interpolate(e, s, energy),
        )

    all_knots = np.unique(np.concatenate([e for e, _ in knots]))
    grid = np.unique(
        np.concatenate(
            (
                dense,
                all_knots,
                np.nextafter(all_knots, -np.inf),
                np.nextafter(all_knots, np.inf),
                bounds,
                np.nextafter(bounds, 0.0),
                np.nextafter(bounds, np.inf),
                [-np.inf, np.inf, np.nan],
            )
        )
    )
    channels = photon.photon_cross_sections_ang2(atomic_symbol(z), grid)
    for actual, expected in zip(
        _native.materials_photon_cross_sections(grid, knots, _BAND), channels.values(), strict=True
    ):
        _assert_bits(actual, expected)
    _assert_bits(
        _native.materials_total_photon_cross_section(grid, knots, _BAND),
        photon.total_photon_cross_section_ang2(atomic_symbol(z), grid),
    )


@pytest.mark.parametrize("n_z", [-0.72, -0.0, 0.0, 0.72])
@pytest.mark.parametrize(("top", "bottom"), [(-0.0, 0.0), (0.0, -0.0), (-0.0, 13.7), (0.0, 0.0)])
def test_layer_paths_keep_numpy_signed_zeros(n_z, top, bottom):
    # NumPy orders opposite-signed zeros in minimum/maximum; a layer face at
    # -0.0 is where a tie-picks-second rule would flip a zero's sign.
    z = np.array([-2.0, -0.0, 0.0, 13.7, 20.0])
    exit_distance = np.array([0.0, -0.0, 0.0, 17.1, 250.0])
    _assert_bits(
        _native.materials_layer_dz(z, n_z, top, bottom),
        attenuation._layer_dz(z, n_z, top, bottom),
    )
    _assert_bits(
        _native.materials_layer_path_length(z, n_z, exit_distance, top, bottom),
        attenuation._layer_path_length(z, n_z, exit_distance, top, bottom),
    )


@pytest.mark.parametrize("n_z", [-0.72, -1e-15, -0.0, 0.0, 1e-15, 0.72])
@pytest.mark.parametrize("cap_exit", [False, True])
def test_layered_attenuation_bits(n_z, cap_exit):
    z = np.array([[-2.0, -0.0, 0.0, 10.5, 13.7, 65.0, 180.0, 200.0, 230.5, 235.0]] * 3)
    energy = np.geomspace(1.0, 1.0e11, z.size).reshape(z.shape)
    exit_distance = np.broadcast_to(np.array([[0.0], [17.1], [250.0]]), z.shape).copy()
    layers = []
    for top, bottom, comp in _LAYERS:
        elements = [(n, photon.total_photon_cross_section_ang2(el, energy)) for el, n in comp]
        mu = _native.materials_mu_total_inv_ang(elements)
        _assert_bits(mu, attenuation._mu_total_inv_ang(comp, energy))
        _assert_bits(
            _native.materials_layer_dz(z, n_z, top, bottom),
            attenuation._layer_dz(z, n_z, top, bottom),
        )
        _assert_bits(
            _native.materials_layer_path_length(z, n_z, exit_distance, top, bottom),
            attenuation._layer_path_length(z, n_z, exit_distance, top, bottom),
        )
        layers.append(((top, bottom), mu))
    exit_grid = exit_distance if cap_exit else None
    _assert_bits(
        _native.materials_stack_tau(z, n_z, layers, exit_grid),
        attenuation._stack_tau(_LAYERS, z, n_z, energy, exit_distance_ang=exit_grid),
    )


def test_native_attenuation_rejects_invalid_arrays():
    knots = np.array([1.0, 2.0])
    z = np.ones((2, 3))
    with pytest.raises(ValueError, match="at least two knots"):
        _native.materials_interpolate(knots[:1], knots, z)
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.materials_layer_dz(z.T, 0.25, 0.0, 3.0)
    with pytest.raises(ValueError, match="wrong shape"):
        _native.materials_layer_path_length(z, 0.25, z.reshape(3, 2), 0.0, 3.0)
    with pytest.raises(ValueError, match="wrong shape"):
        _native.materials_mu_total_inv_ang([(1.0, z), (2.0, z.ravel())])
    with pytest.raises(ValueError, match="wrong shape"):
        _native.materials_stack_tau(z, 0.25, [((0.0, 3.0), z.ravel())])


def test_interpolation_reuses_intervals_in_both_grid_directions():
    e = np.array([2.0, 3.0, 3.0, 9.0, 12.0])
    s = np.array([1.3, 4.1, 8.7, 6.3, 0.4])
    grid = np.array([9.5, 3.1, 3.0, 2.5, 1.0, 12.0, 4.1, 3.3, 10.0])
    _assert_bits(_native.materials_interpolate(e, s, grid), photon._interpolate(e, s, grid))
