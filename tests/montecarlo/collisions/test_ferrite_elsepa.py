"""ELSEPA parity fixtures from Ferrite 061da137324ce077e2d108e1075ac501777c3e58."""

import numpy as np
import pytest
from numba import njit

from pyrite.montecarlo.transport import scattering

EPS = np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("_pyrite_ferrite")


@pytest.fixture
def tables():
    # The second packed element contains rising, falling and zero-mass
    # panels. The coarse guide exercises bisection within a cell.
    energies = np.array([0.25, 16.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    log_rates = np.array([16.2, 15.3, 17.9, 16.75, 16.05, 14.4, 13.1])
    mu = np.array([0.0, 0.01, 0.09, 0.20, 0.80, 1.0])
    densities = np.array(
        [
            [1.0, 4.0, 3.0, 1.0, 0.2, 0.1],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [9.0, 6.0, 3.0, 1.1, 0.1, 0.0],
            [0.0, 0.0, 0.2, 1.6, 1.7, 2.0],
            [8.0, 0.0, 0.0, 1.5, 1.0, 0.3],
            [0.5, 1.8, 4.8, 2.1, 0.25, 0.25],
            [8.0, 8.0, 0.9, 0.0, 0.0, 0.0],
        ]
    )
    pdf, cdf = scattering.elsepa_angular_pdf(mu, densities)
    guide = scattering.elsepa_guide_table(cdf, cells=4)
    return energies, np.log(energies * 1e3), log_rates, cdf, pdf, mu, guide


@njit
def rate_batch(nodes, rates, start, length, energies):
    out = np.empty_like(energies)
    for i, energy in enumerate(energies):
        out[i] = scattering._elsepa_rate_scalar(energy, nodes, rates, start, length)
    return out


@njit
def cosine_batch(nodes, cdf, pdf, mu, guide, start, length, energies, uniforms):
    out = np.empty_like(energies)
    for i, energy in enumerate(energies):
        out[i] = scattering._sample_cos_theta_elsepa(
            energy, uniforms[i], nodes, cdf, pdf, mu, guide, start, length
        )
    return out


def neighbors(values):
    return np.r_[np.nextafter(values, -np.inf), values, np.nextafter(values, np.inf)]


def test_rate_matches_numba_at_and_between_active_nodes(native, tables):
    energies, nodes, log_rates, *_ = tables
    queries = np.r_[0.25, neighbors(energies[2:]), np.geomspace(0.5, 8, 89), 12.0]
    args = nodes, log_rates, 2, 5, queries
    actual = native.elsepa_rate_batch(*args)
    np.testing.assert_allclose(actual, rate_batch(*args), rtol=64 * EPS, atol=0)
    assert actual[0] == pytest.approx(np.exp(log_rates[2]))
    assert actual[-1] == pytest.approx(np.exp(log_rates[-1]))


def test_cosines_match_numba_at_guide_and_cdf_edges(native, tables):
    energies, nodes, _, cdf, pdf, mu, guide = tables
    rng = np.random.default_rng(418)
    draws = np.r_[neighbors(np.linspace(0, 1, guide.shape[1])), neighbors(cdf[2:].ravel())]
    draws = np.unique(np.clip(np.r_[draws, rng.random(64)], 0, 1))
    probes = np.r_[0.25, neighbors(energies[2:]), np.sqrt(2.0), 12.0]
    queries = np.repeat(probes, draws.size)
    args = nodes, cdf, pdf, mu, guide, 2, 5, queries, np.tile(draws, probes.size)
    actual = native.elsepa_cosine_batch(*args)
    # cos(theta) = 1 - 2*mu can be zero. Bound absolute error on [-1, 1].
    np.testing.assert_allclose(actual, cosine_batch(*args), rtol=0, atol=32 * EPS)
    np.testing.assert_array_equal(
        native.elsepa_cosine_batch(*args).view(np.uint64), actual.view(np.uint64)
    )
    np.testing.assert_array_less(np.diff(actual.reshape(-1, draws.size), axis=1), 32 * EPS)


def test_elsepa_empty_batches_and_invalid_tables(native, tables):
    _, nodes, rates, cdf, pdf, mu, guide = tables
    empty = np.empty(0)
    assert native.elsepa_rate_batch(nodes, rates, 2, 5, empty).size == 0
    assert native.elsepa_cosine_batch(nodes, cdf, pdf, mu, guide, 2, 5, empty, empty).size == 0
    for start, length in [(2, 1), (2, 6), (np.iinfo(np.uintp).max, 2)]:
        with pytest.raises(ValueError, match="table"):
            native.elsepa_rate_batch(nodes, rates, start, length, empty)
    with pytest.raises(ValueError, match="table"):
        native.elsepa_rate_batch(nodes, rates[:-1], 2, 5, empty)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.elsepa_cosine_batch(
            nodes, np.asfortranarray(cdf), pdf, mu, guide, 2, 5, empty, empty
        )
    with pytest.raises(ValueError, match="table"):
        native.elsepa_cosine_batch(nodes, cdf, pdf, mu[:-1], guide, 2, 5, empty, empty)
    with pytest.raises(ValueError, match="uniforms"):
        native.elsepa_cosine_batch(nodes, cdf, pdf, mu, guide, 2, 5, np.ones(1), empty)

    for bad_guide in (np.full_like(guide, -1), np.full_like(guide, cdf.shape[1])):
        with pytest.raises(ValueError, match="guide"):
            native.elsepa_cosine_batch(nodes, cdf, pdf, mu, bad_guide, 2, 5, np.ones(1), np.ones(1))
