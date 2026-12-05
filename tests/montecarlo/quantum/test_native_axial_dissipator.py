"""Bounded parity of the axial Lindblad assembly across kernel backends."""

from functools import cache

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import states
from pyrite.montecarlo.channeling._native_axial_dissipator import native_axial_dissipator
from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
from pyrite.montecarlo.channeling.axial_mcwf import AxialMCWF
from pyrite.montecarlo.channeling.operators import _kinematics

BOTH = ("tds", "electronic")
ENERGY = 5e6
# Relative L2 bounds. The TDS rates carry FFT roundoff and cancellation in
# the variance and sink subtractions. The electronic rate adds a quadrature
# sum and folding, while the density and phase coefficients only scale.
BOUNDS = {
    "tds_grid_rate": 3e-14,
    "tds_sink_rate": 5e-14,
    "tds_base_rates": 3e-14,
    "tds_base_spectra": 3e-14,
    "phase_spectra": 2e-15,
    "electronic_rate": 2e-14,
    "electron_density": 2e-15,
    "electronic_damping": 4e-15,
}


@cache
def _profile(crystal="silicon", axis=(0, 0, 1)):
    return axial_profile(crystal, axis)


def _arrays(dissipator):
    for field in BOUNDS:
        value = getattr(dissipator, field)
        if field == "phase_spectra":
            for element, spectrum in value.items():
                yield field, element, spectrum
        else:
            yield field, "", value


def _compare_metadata(actual, expected):
    assert actual.grid == expected.grid
    assert actual.hbar_v_eV_ang == expected.hbar_v_eV_ang
    assert actual.tds_sources == expected.tds_sources
    assert actual.tds_image_cells == expected.tds_image_cells
    assert actual.phase_spectra.keys() == expected.phase_spectra.keys()
    for field in ("electronic_q_inv_ang", "electronic_weights"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def _build_both(monkeypatch, profile, cells, shape, mechanisms):
    products = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        products[backend] = axial_dissipator(profile, ENERGY, cells, shape, mechanisms=mechanisms)
    return products["rust"], products["numba"]


@pytest.mark.parametrize(
    ("crystal", "axis", "cells", "shape", "mechanisms"),
    [
        ("silicon", (0, 0, 1), (1, 1), (32, 32), BOTH),
        ("silicon", (0, 1, 1), (2, 1), (20, 12), BOTH),
        ("silicon", (0, 0, 1), (2, 1), (15, 11), BOTH),
        ("gaas", (0, 0, 1), (1, 1), (12, 10), BOTH),
        ("silicon", (0, 0, 1), (1, 2), (12, 16), ("tds",)),
        ("silicon", (0, 0, 1), (2, 3), (12, 11), ("electronic",)),
        ("silicon", (0, 0, 1), (1, 1), (2, 3), ()),
    ],
    ids=["production", "multi-string-tiled", "untiled", "gaas", "tds", "electronic", "empty"],
)
def test_field_parity(monkeypatch, crystal, axis, cells, shape, mechanisms):
    actual, expected = _build_both(monkeypatch, _profile(crystal, axis), cells, shape, mechanisms)
    _compare_metadata(actual, expected)
    for (field, element, got), (_, _, want) in zip(_arrays(actual), _arrays(expected), strict=True):
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        error = np.linalg.norm((got - want).ravel())
        norm = np.linalg.norm(want.ravel())
        relative = error / norm if norm else error
        print(f"parity {field} {relative:.9e}")
        assert error <= BOUNDS[field] * norm, (field, element, relative)


def test_selector_reads_backend_at_call_time(monkeypatch):
    calls = []
    original = _native.quantum_axial_dissipator

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, "quantum_axial_dissipator", record)
    _build_both(monkeypatch, _profile(), (1, 1), (7, 6), BOTH)
    assert len(calls) == 1

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "bad")
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND"):
        axial_dissipator(_profile(), ENERGY, (1, 1), (7, 6))


def test_threads_do_not_change_bits(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    profile = _profile()
    cells = (2, 1)
    grid = axial_dissipator(profile, ENERGY, cells, (31, 29), mechanisms=()).grid
    one, four = (
        native_axial_dissipator(
            profile, grid, cells, _kinematics(ENERGY), ENERGY, BOTH, None, threads=threads
        )
        for threads in (1, 4)
    )
    assert one is not None and four is not None
    _compare_metadata(one, four)
    for (field, element, got), (_, _, want) in zip(_arrays(four), _arrays(one), strict=True):
        assert got.tobytes() == want.tobytes(), (field, element)


@pytest.mark.parametrize(
    ("argument", "bad_value"),
    [
        ("shape", (1, 4)),
        ("cells", (-1, 1)),
        ("period", (np.nan, 1.0)),
        ("hbar_v", 0.0),
        ("density", np.ones((3, 3), dtype=np.float64)),
        ("density", np.ones((3, 4), dtype=np.complex128)),
        ("q_nodes", np.ones(1, dtype=np.float32)),
        ("q_weights", np.ones(2)),
        ("potentials", np.ones((1, 3, 4))),
        ("displacements", np.ones((1, 1))),
        ("tds_orders", np.zeros((1, 3), dtype=np.int64)),
        ("tds_transforms", np.ones((1, 2))),
        ("source_elements", np.ones(1, dtype=np.int64)),
        ("source_data", np.ones((1, 2))),
        ("threads", -1),
    ],
)
def test_invalid_binding_input_names_argument(argument, bad_value):
    args = {
        "shape": (4, 4),
        "cells": (1, 1),
        "period": (2.5, 2.5),
        "hbar_v": 1000.0,
        "density": np.ones((3, 3), dtype=np.complex128),
        "q_nodes": np.ones(1),
        "q_weights": np.ones(1),
        "potentials": np.ones((1, 4, 4)),
        "displacements": np.ones(1),
        "tds_orders": np.zeros((1, 2), dtype=np.int64),
        "tds_transforms": np.ones((1, 1)),
        "source_elements": np.zeros(1, dtype=np.int64),
        "source_data": np.ones((1, 3)),
    }
    args[argument] = bad_value
    with pytest.raises(ValueError, match=argument):
        _native.quantum_axial_dissipator(**args)


def test_mcwf_agrees_statistically(monkeypatch):
    profile = _profile()
    cells, shape, energy = (1, 1), (12, 12), 1e6
    potential = profile.on_grid(cells, shape)
    entry = states.gaussian(waist_ang=0.6)
    histories = 64
    results = []
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        dissipator = axial_dissipator(profile, energy, cells, shape)
        results.append(
            AxialMCWF(dissipator, energy, potential).run(
                entry, [200.0, 600.0], histories, seed=11, step_ang=10.0
            )
        )
    reference, native = results
    assert all(reference.jumps[kind] > 0 for kind in BOTH)
    # Six combined binomial standard errors for survival fractions and six
    # combined Poisson standard errors for jump counts (repeated jumps allowed).
    survival = 0.5 * (reference.surviving + native.surviving)
    tolerance = 6.0 * np.sqrt(2.0 * survival * (1.0 - survival) / histories)
    assert np.all(np.abs(reference.surviving - native.surviving) <= tolerance)
    for kind, count in reference.jumps.items():
        actual = native.jumps[kind]
        assert abs(actual - count) <= 6.0 * np.sqrt(actual + count)
