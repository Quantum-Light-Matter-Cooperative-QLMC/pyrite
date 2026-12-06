"""Qualification of the archived packed radiative-moment lookup."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest
from numba import config

from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport import _radiative_moment_qualification
from pyrite.montecarlo.transport._jit_moment_lookup import table_moments
from pyrite.montecarlo.transport._radiative_moment_qualification import table_moments_batch
from pyrite.montecarlo.transport.hard_radiative import pack_radiative_layer_tables
from pyrite.montecarlo.transport.radiative_moment_transport import pack_transport_moments
from tests.helpers.bremslib import synthetic_bremslib_arrays

_FLAG = "PYRITE_FERRITE_RADIATIVE_MOMENTS"


@pytest.fixture(params=[False, True], ids=["numba", "ferrite"])
def backend(monkeypatch, request):
    monkeypatch.delenv(_FLAG, raising=False)
    if request.param:
        site = os.environ.get("PYRITE_TEST_FERRITE_RADIATIVE_MOMENTS_SITE")
        native = (
            import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
        )
        kernel = getattr(native, "radiative_table_moments_batch", None)
        if kernel is None and not site:
            pytest.skip("installed wheel lacks the radiative-moment batch kernel")
        assert isbuiltin(kernel)
        compiled = import_module(kernel.__module__)
        assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
        if site:
            assert not config.DISABLE_JIT
            assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())

        def forbid_fallback(*_args):
            pytest.fail("forced Ferrite dispatch used the Numba fallback")

        monkeypatch.setattr(
            _radiative_moment_qualification, "_numba_table_moments_batch", forbid_fallback
        )
        monkeypatch.setenv(_FLAG, "1")


@pytest.fixture
def packed():
    # Heterogeneous counts and coverage as in the archived two-layer fixture.
    energies = np.array([1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9])
    scale = np.arange(1.0, energies.size + 1.0)
    values = np.column_stack((0.1 * scale, 0.2 * scale, np.full(energies.size, 0.3)))
    values[0, 1] = 0.0
    plasma = np.r_[0.0, 31.05, 0.0, 4.0, 4.0, 3.0, energies, np.log(energies), values.ravel()]
    plasma.flags.writeable = False
    return plasma, energies, values


def test_packed_lookup_matches_scalar_and_exact_endpoints(backend, packed):
    plasma, nodes, values = packed
    layers = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    energies = np.r_[
        nodes[[0, 4, 3, 6, 1, 5, 2]],
        np.sqrt(nodes[1] * nodes[2]),
        np.nextafter(nodes[6], 0.0),
        np.nextafter(nodes[0], np.inf),
    ]
    expected = np.array(
        [table_moments(plasma, 2, layer, e) for layer, e in zip(layers, energies, strict=True)]
    )
    result = table_moments_batch(plasma, 2, layers, energies)
    assert result.shape == (energies.size, 2)
    assert result.dtype == np.float64
    # libm log can shift a bracket fraction by a few ULPs of log(energy).
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=2e-15)
    np.testing.assert_array_equal(
        result[:4].view(np.uint64), values[[0, 4, 3, 6], :2].view(np.uint64)
    )


def test_noncontiguous_and_empty_query_batches(backend, packed):
    plasma, nodes, values = packed
    layers = np.array([0, -1, 1, -1, 0, -1])[::2]
    result = table_moments_batch(
        plasma, 2, layers, np.array([nodes[0], 0.0, nodes[6], 0.0, nodes[3]])[::2]
    )
    np.testing.assert_array_equal(result, values[[0, 6, 3], :2])
    assert table_moments_batch(plasma, 2, layers[:0], nodes[:0]).shape == (0, 2)


@pytest.mark.parametrize("energy", [0.0, np.nan, np.inf, np.nextafter(1e3, 0), 1e7])
def test_outside_layer_coverage_is_rejected(backend, packed, energy):
    plasma, _, _ = packed
    with pytest.raises(ValueError, match="coverage"):
        table_moments_batch(plasma, 2, [1, 0], [1e8, energy])


def test_rejects_invalid_query_shape_and_layer(backend, packed):
    plasma, _, _ = packed
    with pytest.raises(ValueError, match="one-dimensional"):
        table_moments_batch(plasma, 2, [[0]], [1e3])
    with pytest.raises(ValueError, match="equal lengths"):
        table_moments_batch(plasma, 2, [0, 1], [1e3])
    with pytest.raises(ValueError, match="malformed"):
        table_moments_batch(plasma, -1, [0], [1e3])
    with pytest.raises(ValueError, match="layer index"):
        table_moments_batch(plasma, 2, [-1], [1e3])


@pytest.mark.parametrize(
    ("index", "value", "error"),
    [(2, -1, "malformed"), (3, 1.5, "malformed"), (4, 99, "malformed"), (4, 1, "fewer than two")],
)
def test_invalid_packed_header_is_rejected(backend, packed, index, value, error):
    plasma, _, _ = packed
    malformed = plasma.copy()
    malformed[index] = value
    with pytest.raises(ValueError, match=error):
        table_moments_batch(malformed, 2, [0], [1e3])


@pytest.fixture(scope="module")
def transport_packed():
    table = prepare_bremslib_table(
        synthetic_bremslib_arrays(theta_step_deg=10),
        atomic_number=14,
        key="synthetic/Si",
        digest="0" * 64,
    )
    tables = {"Si": table}
    compositions = [[("Si", 0.05)], [("Si", 0.02)]]
    lo, hi = 12_000.0, 175_000.0
    exact = pack_radiative_layer_tables(compositions, tables, lo, hi, dielectric=True)
    return pack_transport_moments(compositions, tables, lo, hi, 1_000.0, exact)


@pytest.mark.slow
def test_radiative_transport_packer_output(backend, transport_packed):
    layers = np.array([0, 1, 0, 1, 0])
    queries = np.array([12_000.0, 175_000.0, 13_000.0, 53_000.0, 171_000.0])
    expected = [
        table_moments(transport_packed, 2, layer, energy)
        for layer, energy in zip(layers, queries, strict=True)
    ]
    result = table_moments_batch(transport_packed, 2, layers, queries)
    # Smooth positive per-layer moments; allow platform libm rounding after log interpolation.
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)
