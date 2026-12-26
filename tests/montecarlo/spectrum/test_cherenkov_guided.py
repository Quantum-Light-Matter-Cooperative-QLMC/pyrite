"""Lossless waveguide limits. Validation: cherenkov-guided-spectrum"""

import numpy as np
import pytest

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from pyrite.montecarlo.spectrum._cherenkov_guided import _guided_spectrum
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_field import _DEPTH, _straight
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows


def _normal(index, beta, depth, cells=1):
    # depth in units of 1/k at 2 eV
    thickness = depth * HC_EV_ANG * 1e-7 / (4 * np.pi)
    kinetic = (1 / np.sqrt(1 - beta**2) - 1) * M_E_EV * 1e-3
    segments = _rows(
        [kinetic],
        [kinetic],
        thickness * 1e7,
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
        t_start_ang=np.zeros(1),
    )
    return _guided_spectrum(
        segments, index=index, energy_eV=2.0, thickness_mm=thickness, subdivisions=cells, n_phi=1
    )


def test_vacuum_and_loss_refusal():
    np.testing.assert_array_equal(_normal(1, 0.9, 1), [0, 0])
    for n in (1.5 + 1e-12j, 0.9, np.nan):
        with pytest.raises(ValueError, match="lossless"):
            _normal(n, 0.9, 1)


def test_single_even_tm_branch():
    # eps=2, g=2a and gD=pi/2 satisfy g tan(gD/2)=eps a.
    # In centered coordinates integrate cos(gz) cos(2gz) in the
    # core and the exponential tails times cos(2gz) outside.
    g = 2 / np.sqrt(5)
    a = g / 2
    depth = np.pi / (2 * g)
    core = (np.sin(np.pi / 4) + np.sin(3 * np.pi / 4) / 3) / (2 * g)
    tails = -np.sqrt(2) * (2 * g) / (a * a + 4 * g * g)
    norm = (depth + 1 / g) / 4 + 1 / (2 * a)
    expected = ALPHA_FS / 2 * (1 + a * a) * (core + tails) ** 2 / norm
    for cells in (1, 7):
        te, tm = _normal(np.sqrt(2), 1 / (2 * g), depth, cells)
        assert te == 0
        assert tm == pytest.approx(expected, rel=1e-12, abs=0)


def test_thick_trapped_cone():
    # n²-1/beta² > 1. Bulk Frank–Tamm is extensive, interface terms
    # remain finite. Allow 1% at over 1000 vacuum wavelengths.
    depth = 10000
    te, tm = _normal(2, 0.9, depth)
    assert te == 0
    assert tm == pytest.approx(ALPHA_FS / 2 * depth * (1 - 1 / 1.8**2), rel=0.01)


def test_inclined_split_invariance():
    args = dict(energy_eV=2.0, index=1.46, thickness_mm=_DEPTH, n_phi=32)
    got = _guided_spectrum(_straight(), subdivisions=1, **args)
    assert np.all(got > 0)
    np.testing.assert_allclose(
        _guided_spectrum(_straight(), subdivisions=5, **args), got, rtol=1e-12
    )
