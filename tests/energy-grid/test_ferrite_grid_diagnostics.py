"""Parity for the optional CPU energy-grid diagnostic boundary."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._energy_grid_encoding import decode_energy_grid, encode_energy_grid
from pyrite._native_cpu import load_native_cpu
from pyrite.energy_grid import _diagnostics, bandwidth_check, convergence

FLAG = "PYRITE_FERRITE_GRID_DIAGNOSTICS"


@pytest.fixture(scope="module")
def native():
    forced = os.environ.get(FLAG) == "1"
    if not forced:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.grid_bin_masses.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if forced:
        site = Path(os.environ["PYTHONPATH"]).resolve()
        assert Path(compiled.__file__).resolve().is_relative_to(site)
    return native


@pytest.mark.parametrize(
    ("quadrature", "coords", "mass"),
    [
        ("node", [1.0, 5.0, 9.0], [0.0, 2.0, 4.0, 2.0, 0.0]),
        ("bin-mean", [0.0, 3.0, 7.0, 11.0], [0.0, 0.0, 8.0, 0.0, 0.0]),
    ],
)
def test_edge_bins(native, monkeypatch, quadrature, coords, mass):
    monkeypatch.setenv(FLAG, "1")
    nodes = np.array([1.0, 5.0, 9.0])
    density = np.array([0.0, 2.0, 0.0])
    edges = np.array([-2.0, 1.0, 3.0, 7.0, 9.0, 13.0])
    cells = bandwidth_check._cells(nodes, quadrature)
    actual = bandwidth_check._bin_masses(nodes, density, edges, quadrature=quadrature)
    assert cells.tobytes() == np.asarray(coords).tobytes()
    assert actual.tobytes() == np.asarray(mass).tobytes()
    assert actual.sum() == 8.0
    assert _diagnostics._yield_and_centroid(nodes, density) == (8.0, 5.0)


@pytest.mark.parametrize("quadrature", ["node", "bin-mean"])
@pytest.mark.parametrize("empty", [False, True], ids=["narrow-line", "empty"])
def test_intrinsic_batch(native, monkeypatch, quadrature, empty):
    # Support differs on both sides. The dense uniform reference and the
    # nonuniform candidate sample a line narrower than a coarse diagnostic bin.
    ref_nodes = np.arange(940.0, 1350.0, 0.125)
    cand_nodes = np.geomspace(1000.0, 1400.0, 801)
    ref = np.exp(-0.5 * ((ref_nodes - 1100.0) / 0.8) ** 2)
    cand = np.exp(-0.5 * ((cand_nodes - 1100.0) / 0.8) ** 2)
    if empty:
        ref.fill(0.0)
        cand.fill(0.0)

    edges = np.array([900.0, 1021.3, 1099.9, 1100.1, 1232.5, 1350.0, 1500.0])
    args = (ref_nodes, ref, cand_nodes, cand)
    kwargs = {"bin_eV": 50.0, "quadrature": quadrature}
    monkeypatch.setenv(FLAG, "0")
    expected = bandwidth_check._intrinsic_bins(*args, **kwargs)
    expected_mass = bandwidth_check._bin_masses(ref_nodes, ref, edges, quadrature=quadrature)
    expected_cells = bandwidth_check._cells(cand_nodes, quadrature)
    encoded_before = [encode_energy_grid(axis) for axis in (ref_nodes, cand_nodes)]

    snapped = []
    kernel = native.grid_intrinsic_deviation

    def record_edges(ref_nodes, ref, cand_cells, cand, edges, bin_mean):
        snapped.append(edges.copy())
        return kernel(ref_nodes, ref, cand_cells, cand, edges, bin_mean)

    monkeypatch.setattr(native, "grid_intrinsic_deviation", record_edges)
    monkeypatch.setenv(FLAG, "1")
    actual = bandwidth_check._intrinsic_bins(*args, **kwargs)
    actual_mass = bandwidth_check._bin_masses(ref_nodes, ref, edges, quadrature=quadrature)
    cells = bandwidth_check._cells(cand_nodes, quadrature)
    assert cells.tobytes() == expected_cells.tobytes()
    (used_edges,) = snapped
    # Independent left insertion of nominal edges, plus the original endpoints.
    interior = expected_cells[(expected_cells > cand_nodes[0]) & (expected_cells < cand_nodes[-1])]
    nominal = cand_nodes[0] + 50.0 * np.arange(1, 8)
    indexes = np.minimum((interior[:, None] < nominal).sum(axis=0), interior.size - 1)
    exact_edges = np.r_[cand_nodes[0], interior[indexes], cand_nodes[-1]]
    assert used_edges.tobytes() == exact_edges.tobytes()
    assert actual["n_bins"] == expected["n_bins"] == 8
    assert actual["bin_eV"] == expected["bin_eV"]

    # The two paths share cumulative summation order. Allow for rounding in
    # the interpolation, its subtraction, and normalization by the mass.
    np.testing.assert_allclose(actual_mass, expected_mass, rtol=0, atol=4e-15 * expected_mass.sum())
    integrated = (
        np.dot(ref, np.diff(bandwidth_check._cells(ref_nodes, quadrature)))
        if quadrature == "bin-mean"
        else np.trapezoid(ref, ref_nodes)
    )
    np.testing.assert_allclose(actual_mass.sum(), integrated, rtol=ref.size * np.finfo(float).eps)
    for field in ("l1_rel", "max_bin_rel", "reference_split_bound"):
        np.testing.assert_allclose(actual[field], expected[field], atol=8e-15, rtol=8e-15)
    assert (actual["l1_rel"] <= actual["reference_split_bound"]) == (
        expected["l1_rel"] <= expected["reference_split_bound"]
    )
    for nodes, encoded in zip((ref_nodes, cand_nodes), encoded_before, strict=True):
        after = encode_energy_grid(nodes)
        assert type(after) is type(encoded)
        if isinstance(encoded, tuple):
            assert after == encoded
        assert decode_energy_grid(after).tobytes() == decode_energy_grid(encoded).tobytes()


@pytest.mark.parametrize("sign", [1.0, 0.0, -1.0])
def test_convergence_moments_keep_positive_yield_rule(native, monkeypatch, sign):
    nodes = np.linspace(1000.0, 1200.0, 513)
    density = sign * np.exp(-0.5 * ((nodes - 1089.0) / 2.0) ** 2)
    background = np.full_like(nodes, 0.1)
    monkeypatch.setenv(FLAG, "0")
    expected = convergence.spectrum_observables(nodes, density, background, detectors={})
    calls = []
    kernel = native.grid_yield_and_centroid

    def record_moments(nodes, density, positive_only):
        calls.append(positive_only)
        return kernel(nodes, density, positive_only)

    monkeypatch.setattr(native, "grid_yield_and_centroid", record_moments)
    monkeypatch.setenv(FLAG, "1")
    actual = convergence.spectrum_observables(nodes, density, background, detectors={})
    assert calls == [True, True]
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=4e-15)
    assert np.isfinite(actual["centroid_eV"]) == (sign > 0.0)


@pytest.mark.parametrize("empty", [False, True])
def test_histogram_deviation(native, monkeypatch, empty):
    reference = np.array([0.0, 0.0, 0.0]) if empty else np.array([0.0, 1.0, 4.0])
    candidate = np.array([1.25, 1.0, 2.75])
    monkeypatch.setenv(FLAG, "1")
    actual = bandwidth_check._histogram_deviation(reference, candidate)
    if empty:
        assert np.isnan(list(actual.values())).all()
    else:
        assert actual == {"l1_rel": 0.5, "max_bin_rel": 0.3125}


def test_default_and_strided_layout_use_numpy(monkeypatch):
    def unexpected_load(**kwargs):
        pytest.fail("this diagnostic must use NumPy")

    monkeypatch.setattr(_diagnostics, "load_native_cpu", unexpected_load)
    nodes = np.arange(1.0, 10.0)
    density = np.ones_like(nodes)
    monkeypatch.delenv(FLAG, raising=False)
    assert _diagnostics._yield_and_centroid(nodes, density) == (8.0, 5.0)
    monkeypatch.setenv(FLAG, "1")
    assert _diagnostics._yield_and_centroid(nodes[::2], density[::2]) == (8.0, 5.0)


def test_direct_binding_rejects_incompatible_input(native):
    with pytest.raises(ValueError, match="C-contiguous"):
        native.grid_yield_and_centroid(np.arange(8.0)[::2], np.ones(4), False)
    with pytest.raises(ValueError, match="matching lengths"):
        native.grid_histogram_deviation(np.ones(4), np.ones(3))
    with pytest.raises(ValueError, match="strictly increasing"):
        native.grid_midpoint_cells(np.array([1.0, 1.0]))


def test_reference_split_uses_right_hand_cell_on_exact_edge(native, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    nodes = np.array([1.0, 5.0, 9.0])
    density = np.array([2.0, 1.0, 0.0])
    actual = bandwidth_check._intrinsic_bins(
        nodes, density, nodes, density, bin_eV=4.0, quadrature="node"
    )
    # The cut at 5 eV bounds the ambiguity by twice the right cell's mass (2)
    # over the whole histogram (8).
    assert actual == {
        "bin_eV": 4.0,
        "n_bins": 2,
        "l1_rel": 0.0,
        "max_bin_rel": 0.0,
        "reference_split_bound": 0.5,
    }
