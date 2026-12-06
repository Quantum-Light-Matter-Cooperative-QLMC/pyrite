"""Qualify only geometric node generation through the optional CPU extension."""

import math
import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite import _continuum_grid as grid
from pyrite._energy_grid_encoding import decode_energy_grid, encode_energy_grid
from pyrite._native_cpu import load_native_cpu
from pyrite.campaign._continuum_case_grid import _automatic_case_brem_grid, _automatic_grid_nodes


@pytest.fixture(scope="module")
def native_nodes():
    forced = os.environ.get("PYRITE_FERRITE_CONTINUUM_GRID") == "1"
    if not forced:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    kernel = native.continuum_geometric_nodes
    compiled = import_module(kernel.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if forced:
        site = Path(os.environ["PYTHONPATH"]).resolve()
        assert Path(compiled.__file__).resolve().is_relative_to(site)
    return kernel


@pytest.mark.parametrize(
    ("floor", "stop", "ratio", "size"),
    [
        pytest.param(4.0, 7.0, 2.0, 2, id="single-lattice-node"),
        pytest.param(4.0, math.nextafter(4.0, math.inf), 2.0, 2, id="adjacent-floor-and-stop"),
        pytest.param(4.0, 16.0, 2.0, 3, id="stop-on-lattice"),
        pytest.param(4.0, math.nextafter(8.0, math.inf), 2.0, 2, id="stop-just-above-lattice"),
        pytest.param(4.0, math.nextafter(12.0, -math.inf), 2.0, 2, id="below-half-step"),
        pytest.param(4.0, 12.0, 2.0, 2, id="exact-half-step"),
        pytest.param(4.0, math.nextafter(12.0, math.inf), 2.0, 3, id="above-half-step"),
        pytest.param(1.0, 1.0 + 3 * math.ulp(1.0), 1.0 + math.ulp(1.0), 4, id="ulp-ratio"),
        pytest.param(2.0**-1073, 2.0**-1070, 2.0, 4, id="subnormal"),
        pytest.param(2.0**1022, 1.5 * 2.0**1023, 3.0, 2, id="rounding-at-high-energy"),
        pytest.param(2.0**1023, 1.5 * 2.0**1023, 2.0, 2, id="overflow-before-stop"),
    ],
)
def test_lattice_bytes_and_endpoint_inclusion(native_nodes, floor, stop, ratio, size):
    actual = native_nodes(floor, stop, ratio)
    expected = grid._deterministic_geometric_nodes(floor, stop, ratio)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape == (size,)
    assert actual.flags.c_contiguous
    assert actual[0] == floor
    assert actual[-1] == stop
    assert (actual[1:] > actual[:-1]).all()
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    ("floor", "stop", "ratio"),
    [
        (math.nan, 4.0, 2.0),
        (1.0, math.inf, 2.0),
        (1.0, 4.0, math.inf),
        (0.0, 4.0, 2.0),
        (4.0, 4.0, 2.0),
        (1.0, 4.0, 1.0),
        (math.ulp(0.0), 4.0, grid.CONTINUUM_RATIO),
    ],
)
def test_binding_refuses_invalid_or_nonadvancing_inputs(native_nodes, floor, stop, ratio):
    with pytest.raises(ValueError, match=r"expected finite inputs|ratio does not advance"):
        native_nodes(floor, stop, ratio)


def test_uniform_encoding_keeps_legacy_triple(native_nodes):
    inputs = (4.0, 12.0, 2.0)
    expected = encode_energy_grid(grid._deterministic_geometric_nodes(*inputs))
    actual = encode_energy_grid(native_nodes(*inputs))
    assert actual == expected == (4.0, 20.0, 8.0)
    assert decode_energy_grid(actual).tobytes() == decode_energy_grid(expected).tobytes()


@pytest.mark.parametrize(
    ("material", "energy_keV", "stack_media"),
    [("hopg", 30.0, ()), ("tungsten", 30.0, ()), ("mos2", 20.0, ("silicon",))],
)
def test_automatic_case_retains_encoded_identity(
    native_nodes, monkeypatch, material, energy_keV, stack_media
):
    python_nodes = grid._deterministic_geometric_nodes
    calls = []

    def checked_native(floor, stop, ratio):
        actual = native_nodes(floor, stop, ratio)
        assert actual.tobytes() == python_nodes(floor, stop, ratio).tobytes()
        calls.append(actual.size)
        return actual

    _automatic_grid_nodes.cache_clear()
    try:
        expected = _automatic_case_brem_grid(material, energy_keV, stack_media)
        _automatic_grid_nodes.cache_clear()
        monkeypatch.setattr(grid, "_deterministic_geometric_nodes", checked_native)
        actual = _automatic_case_brem_grid(material, energy_keV, stack_media)
        assert len(calls) == 1
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        assert decode_energy_grid(actual).tobytes() == decode_energy_grid(expected).tobytes()
    finally:
        _automatic_grid_nodes.cache_clear()
