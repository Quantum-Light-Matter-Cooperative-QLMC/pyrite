"""Qualify the Ferrite mixed-elastic deterministic batch against the flight helpers."""

import os
from pathlib import Path
from types import BuiltinFunctionType

import numpy as np
import pytest
from numba import njit

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.transport import mixed_elastic as mixed
from pyrite.montecarlo.transport.scattering import pack_elsepa_tables
from pyrite.xsgen.elsepa.parse import parse_dcs

EPS = np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_MIXED_SITE")
    if site is None:
        return pytest.importorskip("_pyrite_ferrite")
    module = load_native_cpu(force=True)
    assert module is not None
    assert Path(module.__file__).resolve().is_relative_to(Path(site).resolve())
    assert isinstance(module.mixed_elastic_batch, BuiltinFunctionType)
    return module


@njit
def numba_batch(counts, starts, lengths, nodes, rates, moments, layers, queries):
    result = np.empty((layers.size, 6))
    for i, layer in enumerate(layers):
        energy, low, high, step = queries[i]
        n_el = counts[layer]
        hard = 0.0
        for slot in range(n_el):
            hard += mixed._mixed_hard_rate_scalar(
                energy, nodes, rates, moments[0], starts[layer, slot], lengths[layer, slot]
            )
        bound = mixed._layer_hard_rate_bound(
            low, high, layer, n_el, nodes, rates, moments[0], starts, lengths
        )
        soft_1, soft_2 = mixed._layer_soft_rates(
            energy, layer, n_el, nodes, rates, starts, lengths, moments
        )
        first, second = mixed._hinge_moments(step * 1e-8, soft_1, soft_2)
        result[i, 0] = hard
        result[i, 1] = bound
        result[i, 2] = soft_1
        result[i, 3] = soft_2
        result[i, 4] = first
        result[i, 5] = second
    return result


@pytest.fixture(scope="module")
def packed():
    source = (
        Path(__file__).resolve().parents[2] / "data/xsgen/elsepa/test-run-output/dcs_1p000e03.dat"
    )
    panel = parse_dcs(source.read_bytes())
    # Keep the vendor panel at 1 keV. Derived neighbors vary the angular
    # distribution and total rate so that both interpolation and node-side
    # maxima are observable in CI without fetching the release bundle.
    angular = panel.dcs_cm2_sr
    forward = angular * np.exp(-8.0 * panel.mu)
    first = {
        "energy_eV": np.array([500.0, 1000.0, 2500.0]),
        "total_elastic_cm2": panel.total_elastic_cm2 * np.array([0.4, 1.0, 0.5]),
        "mu": panel.mu,
        "dcs_cm2_sr": np.stack((forward, angular, forward)),
    }
    second = {
        "energy_eV": np.array([750.0, 1000.0, 2000.0, 3000.0]),
        "total_elastic_cm2": panel.total_elastic_cm2 * np.array([0.3, 1.0, 0.5, 0.2]),
        "mu": panel.mu,
        "dcs_cm2_sr": np.stack((angular, angular, forward, angular)),
    }
    group = pack_elsepa_tables([[first], [second, first], []], [[3e22], [2e22, 4e22], []])
    _, starts, lengths, nodes, rates, *_ = group
    moments = mixed.mixed_elastic_tables(group, 0.2)
    return np.array([1, 2, 0], dtype=np.int64), starts, lengths, nodes, rates, moments


def test_vendor_panel_knots_clamps_and_hinges(native, packed):
    knots = np.array([0.5, 0.75, 1.0, 2.0, 2.5, 3.0])
    energies = np.r_[0.25, knots * (1 - 64 * EPS), knots, knots * (1 + 64 * EPS), 6.0]
    q = np.column_stack(
        (energies, 0.8 * energies, 1.25 * energies, np.linspace(0, 100, len(energies)))
    )
    layers = np.repeat([1, 0, 2, 1], len(q)).astype(np.int64)
    queries = np.tile(q, (4, 1))
    expected = numba_batch(*packed, layers, queries)
    actual = native.mixed_elastic_batch(*packed, layers, queries)
    # Rate logs/exponents may differ at the last bits across platform libm.
    # The second hinge moment subtracts quantities of order the first.
    np.testing.assert_allclose(actual[:, :4], expected[:, :4], rtol=64 * EPS, atol=0)
    np.testing.assert_allclose(actual[:, 4:], expected[:, 4:], rtol=64 * EPS, atol=16 * EPS)
    np.testing.assert_array_equal(actual[layers == 2], 0.0)
    np.testing.assert_array_equal(actual[queries[:, 3] == 0, 4:], 0.0)
    np.testing.assert_array_equal(actual[: len(q)], actual[-len(q) :])
    assert np.any(actual[:, 2:4] > 0)
    assert np.all(actual[:, 0] <= actual[:, 1] * (1 + 32 * EPS))


def test_bound_dominates_across_internal_knots(native, packed):
    energies = np.linspace(0.25, 6.0, 501)
    queries = np.column_stack(
        (
            energies,
            np.full_like(energies, 0.25),
            np.full_like(energies, 6.0),
            np.zeros_like(energies),
        )
    )
    actual = native.mixed_elastic_batch(*packed, np.zeros(len(queries), dtype=np.int64), queries)
    assert np.all(actual[:, 0] <= actual[:, 1] * (1 + 32 * EPS))
    np.testing.assert_array_equal(actual[:, 1], actual[0, 1])

    counts, starts, lengths, nodes, rates, moments = packed
    no_hard = (np.zeros_like(nodes), *moments[1:])
    zero = native.mixed_elastic_batch(
        counts,
        starts,
        lengths,
        nodes,
        rates,
        no_hard,
        np.array([1], dtype=np.int64),
        # 0.8 keV lies inside the first element's soft-support panel.
        np.array([[0.8, 0.5, 3.0, 40.0]]),
    )
    np.testing.assert_array_equal(zero[:, :2], 0.0)
    assert np.all(zero[:, 2:4] > 0)


def test_empty_and_invalid_batches(native, packed):
    layer = np.array([0], dtype=np.int64)
    query = np.array([[1.0, 0.5, 3.0, 10.0]])
    assert native.mixed_elastic_batch(*packed, layer[:0], query[:0]).shape == (0, 6)
    with pytest.raises(ValueError, match="shapes"):
        native.mixed_elastic_batch(*packed, layer, query[:, :3].copy())
    with pytest.raises(ValueError, match="layer"):
        native.mixed_elastic_batch(*packed, layer - 1, query)
    with pytest.raises(ValueError, match="query"):
        native.mixed_elastic_batch(*packed, layer, np.array([[1.0, 3.0, 0.5, 10.0]]))
    counts, starts, lengths, *columns = packed
    with pytest.raises(ValueError, match="element count"):
        native.mixed_elastic_batch(counts + 3, starts, lengths, *columns, layer, query)
    with pytest.raises(ValueError, match="packed element"):
        native.mixed_elastic_batch(counts, starts, lengths * 10, *columns, layer, query)
