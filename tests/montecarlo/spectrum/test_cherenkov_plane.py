"""Joint propagating spectra of one crossing, prior to detector response.

Validation: cherenkov-joint-slab-field
Validation: cherenkov-joint-face-energy
"""

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.montecarlo.spectrum._cherenkov_disk_feedback import _screened_disk_passages
from pyrite.montecarlo.spectrum._cherenkov_plane import (
    _joint_downstream_spectrum,
    _joint_window_spectrum,
)
from pyrite.montecarlo.spectrum.optical_transition_validity import hemisphere_directions
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_disk_feedback import _constant_disk, _path
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import _reciprocal_current_overlap
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _history_legs,
    _rectangle_photons,
    _silica_pass,
    _slab_histories,
)
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows

_GRID = np.array([1.5, 2.25, 3.0])


def _passage(kinetic, medium):
    # An oblique second leg excites both polarizations and breaks x,y symmetry.
    u = np.array([0.0, 0.0, 1.0])
    v = np.array([-0.05, 0.03, np.sqrt(1 - 0.05**2 - 0.03**2)])
    first, second = 4000.0, 6000.0 / v[2]
    path = _rows(
        [kinetic, kinetic - 0.2],
        [kinetic - 0.2, kinetic - 0.5],
        [first, second],
        electron=[0, 0],
        v_hat=np.stack([u, v]),
        r_mid=np.stack([first * u / 2, first * u + second * v / 2]),
        t_start_ang=np.array([0.0, 5500.0]),
    )
    path["event_kind"][-1] = EVENT_EXIT_BOTTOM
    if kinetic == 230:
        [path] = _screened_disk_passages(
            path, medium, n_incident=1, thickness_mm=0.001, radius_mm=0.002
        )
    # The subthreshold case tests the field only, outside the feedback envelope.
    return path


def _reference(path, energy):
    rows, [(order, betas, _)] = _slab_histories(path, 1, 0.001)
    legs = _history_legs(rows, order, 2)

    def field(nx, ny):
        return _reciprocal_current_overlap(
            nx, ny, index=1.46, energy_eV=energy, thickness=0.001, legs=legs, vacuum_betas=betas
        )[1]

    directions, weights = hemisphere_directions(64, 24, forward=True)
    face = weights @ np.sum(abs(field(*directions[:, :2].T)) ** 2, axis=1)
    bounds = np.array([0.25, 2.25, -2.0, 2.0]) * 1e-3
    return [
        face,
        _rectangle_photons(field, energy, 0.001, 128, bounds, padding=4),
        _rectangle_photons(field, energy, 0.002, 128, bounds, padding=4),
    ]


def _spectra(path, medium, grid, xp):
    values = [
        _joint_downstream_spectrum(path, medium, grid, xp=xp),
        _joint_window_spectrum(path, medium, grid, distance_um=1, xp=xp),
        _joint_window_spectrum(path, medium, grid, distance_um=2, xp=xp),
    ]
    for spectrum in values:
        assert isinstance(spectrum, xp.ndarray)
        assert spectrum.shape == grid.shape and spectrum.dtype == xp.float64
    return xp.stack(values, axis=1)


@pytest.mark.parametrize("kinetic", [230.0, 100.0])
def test_spectra_match_independent_reciprocal_field(kinetic):
    medium = _constant_disk()
    path = _passage(kinetic, medium)
    expected = [_reference(path, energy) for energy in _GRID]
    actual = _spectra(path, medium, _GRID, np)
    # The independent reference retains three extra digits of alpha.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)
    assert np.all((actual[:, 1:] > 0) & (actual[:, 1:] < actual[:, :1]))


def test_screened_native_passages_against_finite_disk_extrema():
    # Job 25654 at b13cc0dc7a03, n=1.46. Sample the largest discrepancies
    # on the downstream hemisphere (primary 2) and far window (primary 5).
    # The disk reports eV/eV for faces, photons/eV for the windows.
    medium = _constant_disk()
    _, batch = _silica_pass(0.001, 6, seed=11)
    paths = _screened_disk_passages(
        batch, medium, n_incident=6, thickness_mm=0.001, radius_mm=0.002
    )
    face = _joint_downstream_spectrum(paths[1], medium, np.array([1.828125]))
    windows = [
        _joint_window_spectrum(paths[4], medium, np.array([1.875]), distance_um=distance)[0]
        for distance in (1, 2)
    ]
    # The 5% study target applies only to these resolved comparisons.
    np.testing.assert_allclose(face, 0.003005208262755064 / 1.828125, rtol=0.05, atol=0)
    np.testing.assert_allclose(windows, [0.000616799132832, 0.000440011025083], rtol=0.05, atol=0)


def test_vacuum_and_distance_limits():
    path = _path(loss=0)
    np.testing.assert_allclose(_spectra(path, _constant_disk(1), _GRID, np), 0, atol=1e-25)
    medium = _constant_disk()
    for distance in (True, 0, 1.5, 3, np.nan):
        with pytest.raises(ValueError, match="distance"):
            _joint_window_spectrum(path, medium, _GRID, distance_um=distance)
    with pytest.raises(ValueError, match="bound band"):
        _joint_window_spectrum(path, medium, np.array([1.49, 2.0]), distance_um=1)
    with pytest.raises(ValueError, match="energy vector"):
        _joint_downstream_spectrum(path, medium, np.array([]))


def cuda_joint_parity(kinetic):
    """Remote CUDA probe on a fixed, identical two-leg passage at kinetic keV."""
    import cupy as cp

    medium = _constant_disk()
    path = _passage(kinetic, medium)
    grid = np.linspace(1.5, 3.0, 33)
    cpu = _spectra(path, medium, grid, np)
    cuda = _spectra(path, medium, grid, cp)
    # FP64, allowing for FFT and reduction order and small phase differences.
    actual = cp.asnumpy(cuda)
    np.testing.assert_allclose(actual, cpu, rtol=1e-11, atol=0)
    relative = np.max(np.abs(actual / cpu - 1), axis=0)
    return {
        "kinetic_keV": kinetic,
        "energy_nodes": len(grid),
        "max_relative": dict(zip(("downstream", "1um", "2um"), relative.tolist(), strict=True)),
    }


@pytest.mark.skipif(BACKEND.name != "cuda", reason="run with PYRITE_TEST_BACKEND=cuda")
@pytest.mark.slow
@pytest.mark.parametrize("kinetic", [230.0, 100.0])
def test_cuda_joint_spectra(kinetic):
    cuda_joint_parity(kinetic)
