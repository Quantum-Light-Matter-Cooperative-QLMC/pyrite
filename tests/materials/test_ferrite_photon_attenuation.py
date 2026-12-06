"""Qualification of the optional Rust EPDL path against the production CPU path."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.instrument import primary_transmission
from pyrite.materials import MediumSpec, attenuation
from pyrite.materials import photon_cross_sections as photon


@pytest.fixture(scope="module", autouse=True)
def compiled_ferrite():
    install_dir = os.environ.get("PYRITE_TEST_FERRITE_PHOTON_SITE")
    if not install_dir:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    for name in (
        "materials_photon_cross_sections",
        "materials_total_photon_cross_section",
        "materials_mu_total_inv_ang",
    ):
        compiled = import_module(getattr(native, name).__module__)
        assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
        if install_dir:
            assert Path(compiled.__file__).resolve().is_relative_to(Path(install_dir).resolve())
    return native


def _assert_parity(expected, actual):
    expected, actual = np.asarray(expected), np.asarray(actual)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float64
    invalid = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(actual), invalid)
    np.testing.assert_array_equal(
        actual[~invalid].view(np.uint64), expected[~invalid].view(np.uint64)
    )


def _compare_element(element, energy):
    expected = photon.photon_cross_sections_ang2(element, energy)
    actual = photon._ferrite_photon_cross_sections_ang2(element, energy)
    assert tuple(actual) == tuple(expected) == tuple(photon.PHOTON_CHANNELS)
    for name, values in expected.items():
        _assert_parity(values, actual[name])
        assert actual[name].flags.writeable

    total = photon._ferrite_total_photon_cross_section_ang2(element, energy)
    _assert_parity(photon.total_photon_cross_section_ang2(element, energy), total)
    assert not total.flags.writeable


@pytest.mark.parametrize("element", ["H", "O", "Al", "Si", "Cu", "Pb", "Fm"])
def test_all_channel_knots_and_one_sided_limits(element):
    knots = np.unique(np.concatenate([e for e, _ in photon._ferrite_photon_knots(element)]))
    energy = np.column_stack((np.nextafter(knots, -np.inf), knots, np.nextafter(knots, np.inf)))
    _compare_element(element, energy)
    # Reverse the grid to exercise interval reuse and searches in both directions.
    _compare_element(element, energy[::-1, ::-1])


@pytest.mark.parametrize(
    "energy",
    [
        8_000.0,
        [1.0e11, 8_000.0, 1.0, 0.5, 0.0, -1.0, 1.0001e11, np.nan, -np.inf, np.inf],
        np.geomspace(100, 2.0e7, 128).astype(np.float32).reshape(8, 16)[::-1, ::2],
        np.asfortranarray([[1.0e4, 2.0e4], [1.02e6, 2.04e6]]),
        np.empty((2, 0, 3)),
    ],
)
def test_shapes_and_mixture_masks(energy):
    _compare_element("Si", energy)
    for comp in ([("Si", 0.04994)], [("Al", 0.0470), ("O", 0.0705), ("Si", 0.01)]):
        expected = attenuation._mu_total_inv_ang(comp, energy)
        actual = attenuation._ferrite_mu_total_inv_ang(iter(comp), energy)
        assert type(actual) is type(expected)
        _assert_parity(expected, actual)


def test_private_wrappers_match_input_errors_and_empty_composition():
    for symbol in ("?", "Og"):
        for evaluator in (
            photon.photon_cross_sections_ang2,
            photon._ferrite_photon_cross_sections_ang2,
            photon.total_photon_cross_section_ang2,
            photon._ferrite_total_photon_cross_section_ang2,
        ):
            with pytest.raises(KeyError, match=r"element symbol|covers Z"):
                evaluator(symbol, 8_000.0)
    for evaluator in (
        photon.photon_cross_sections_ang2,
        photon._ferrite_photon_cross_sections_ang2,
        photon.total_photon_cross_section_ang2,
        photon._ferrite_total_photon_cross_section_ang2,
    ):
        with pytest.raises(ValueError, match="convert"):
            evaluator("Si", "invalid energy")
    assert attenuation._ferrite_mu_total_inv_ang([], None) == 0.0


def test_binding_checks_knot_lengths(compiled_ferrite):
    knots = list(photon._ferrite_photon_knots("Cu"))
    knots[0] = (knots[0][0][:-1], knots[0][1])
    with pytest.raises(ValueError, match="matching arrays"):
        compiled_ferrite.materials_total_photon_cross_section(
            np.array([8_000.0]), knots, (photon.EPDL_E_MIN_EV, photon.EPDL_E_MAX_EV)
        )


def test_mixture_retains_composition_order():
    total = photon.total_photon_cross_section_ang2("Si", 8_000.0).item()
    composition = [("Si", 1e16 / total), ("Si", 1.0 / total), ("Si", 1.0 / total)]
    forward = attenuation._ferrite_mu_total_inv_ang(composition, 8_000.0)
    reverse = attenuation._ferrite_mu_total_inv_ang(composition[::-1], 8_000.0)
    assert forward != reverse
    _assert_parity(attenuation._mu_total_inv_ang(composition, 8_000.0), forward)
    _assert_parity(attenuation._mu_total_inv_ang(composition[::-1], 8_000.0), reverse)


def test_filter_and_layered_escape_use_the_same_attenuation(monkeypatch):
    alumina = MediumSpec("alumina-foil", (("Al", 0.0470), ("O", 0.0705)))
    energy = np.geomspace(1.0e3, 3.0e4, 512)
    depths = np.linspace(0.0, 4.0e4, energy.size)
    layers = [(0.0, 4.0e4, alumina.composition)]

    def evaluate():
        mu = attenuation.linear_attenuation_inv_mm(alumina, energy)
        assert not mu.flags.writeable
        transmission = primary_transmission([[[0.1], [2.0]]], mu[None, :])
        escape = np.exp(-attenuation._stack_tau(layers, depths, -0.32, energy))
        return mu, transmission, escape

    expected = evaluate()
    monkeypatch.setattr(attenuation, "_mu_total_inv_ang", attenuation._ferrite_mu_total_inv_ang)
    for reference, native in zip(expected, evaluate(), strict=True):
        _assert_parity(reference, native)
