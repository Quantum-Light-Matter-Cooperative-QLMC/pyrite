"""Validation: photon-bragg-reciprocity"""

import numpy as np
import pytest
from scipy.linalg import expm

from pyrite.montecarlo.spectrum import diffracted_brem as db
from pyrite.montecarlo.spectrum.diffracted_characteristic import kossel_term

S = np.array([0.0, 0.0, 1.0])
N = np.array([0.6, 0.0, 0.8])
G = np.array([0.0, 0.0, -3.2])
E = 2 * db._HBARC_EV_ANG


@pytest.mark.parametrize("sense", [1, -1])
def test_real_photon_selection(sense):
    refs = db.bragg_reflections(
        dict(crystal="silicon", hkl_list=[(0, 0, -4 * sense)]), sense * N, [1000, 10000]
    )
    assert len(refs) == 1
    edges = np.linspace(0, 100000, 9)
    grid, line = db.reflection_line(
        np.ones(8), edges, None, sense * N, sense * G, S, E, 1e-5, -2e-5 + 1e-6j
    )
    assert np.all(np.diff(grid) > 0) and np.max(line) > 0
    term = kossel_term(np.ones(8), edges, sense * N, sense * G, S, grid, 1e-5, -2e-5 + 1e-6j, 1j)
    assert np.all(np.isfinite(term)) and np.any(term)


@pytest.mark.parametrize("chi", [0j, -2e-5 + 2e-6j])
def test_bragg_boundary(chi):
    L = 1e5
    u = np.array([0, L / 3, L])
    t, d, x = db._slab_modes([E], N, G, S, 1e-5, chi, u, L, cross=True)
    expected = np.zeros((3, 3), complex)
    for c in (1, 0.28):
        matrix = 1j / 0.8 * np.array([[chi, c * 1e-5], [-c * 1e-5, -chi]])
        m = expm(L * matrix)
        for i, z in enumerate(u):
            a, b = expm(z * matrix) @ [1, -m[1, 0] / m[1, 1]]
            expected[:, i] += [abs(a) ** 2 / 2, abs(b) ** 2 / 2, c * a.conjugate() * b]
    np.testing.assert_allclose(np.array([t, d, x])[:, :, 0], expected, atol=2e-10, rtol=2e-10)
    if not chi:
        np.testing.assert_allclose(t - d, t[0, 0] - d[0, 0], atol=1e-12)


def test_grazing_sample_has_no_kossel_correction():
    term = kossel_term(
        np.ones(1), np.array([0.0, 1e5]), N, G, S, np.array([2 * E]), 1e-5, -2e-5 + 1e-6j, 1j
    )
    np.testing.assert_allclose(term, 0, atol=1e-14)


def test_thick_lossless_bragg_saturates():
    with np.errstate(over="raise", invalid="raise"):
        t, d, _ = db._slab_modes([E], N, G, S, 1e-5, 0j, [0.0, 1e9], 1e9, cross=True)
    np.testing.assert_allclose(t[:, 0], [1, 0], atol=1e-12)
    np.testing.assert_allclose(d[:, 0], [1, 0], atol=1e-12)
