"""Bit parity of the coherent dispersion spline against the installed SciPy."""

from dataclasses import astuple, fields
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.interpolate import PPoly, make_interp_spline

from pyrite import _native
from pyrite._util import native_reference
from pyrite.montecarlo.spectrum import _native_dispersion
from pyrite.montecarlo.spectrum.coherent_dispersion import CoherentDispersionLaw
from tests.helpers.native_parity import assert_same_bits


@pytest.fixture
def calibrated():
    assert set(_native_dispersion.SITES) <= native_reference.calibrate(*_native_dispersion.SITES)


@pytest.mark.parametrize("seed", [1729, 2683, 8191, 65537])
def test_cubic_spline_stages_match_scipy(calibrated, seed):
    rng = np.random.default_rng(seed)
    for n in range(4, 201):
        nodes = np.cumsum(2.0 ** rng.uniform(-8.0, 8.0, n)) - 5.3
        values = rng.uniform(-1.0, 1.0, n) * 2.0 ** rng.uniform(-24.0, 24.0, n)
        if seed == 1729:
            values[::3] = -0.0
        reference = make_interp_spline(nodes, values, k=3)
        knots, coefficients = _native.materials_spline_interpolate(nodes, values)
        assert_same_bits(knots, reference.t)
        assert_same_bits(coefficients, reference.c)

        queries = np.r_[
            nodes,
            knots,
            nodes[:-1] + np.diff(nodes) * rng.random(n - 1),
            np.nextafter(nodes, -np.inf),
            np.nextafter(nodes, np.inf),
            np.nan,
        ]
        rng.shuffle(queries)
        poly = PPoly.from_spline(reference)
        offset = None if seed < 8191 else 34.0
        if offset is not None:
            poly.c[-1] += offset
        rust = _native.materials_spline_ppoly(knots, coefficients, offset)
        for got, want in zip(rust, (poly, poly.derivative(), poly.derivative(2)), strict=True):
            assert_same_bits(got, want.c)
            assert_same_bits(_native.materials_ppoly_evaluate(knots, got, queries), want(queries))


@pytest.mark.parametrize("crystal", ["hopg", "wse2"])
@pytest.mark.parametrize("use_henke", [True, False])
def test_coherent_law_identity(calibrated, monkeypatch, crystal, use_henke):
    def evaluate(backend):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        law = CoherentDispersionLaw(crystal, 100.0, 6000.0, use_henke=use_henke)
        breaks = law.breaks
        query = np.stack((breaks[:-1], (breaks[:-1] + breaks[1:]) * 0.5, breaks[1:])).T
        phase = law(query)  # noncontiguous array through the normal entry point
        scalar = law(law.stop)
        assert np.shape(scalar) == ()
        certificates = np.array(
            [astuple(law.certificate(a, b)) for a, b in zip(breaks[:-1], breaks[1:], strict=True)]
        )
        jumps = [law.slope_jump_bound(b) for b in breaks]
        return law, phase, scalar, certificates, jumps, law.bands()

    scipy_law, *reference, scipy_bands = evaluate("numba")
    rust_law, *actual, rust_bands = evaluate("rust")
    assert rust_law.fingerprint == scipy_law.fingerprint
    assert_same_bits(rust_law.breaks, scipy_law.breaks)
    for got, want in zip(actual, reference, strict=True):
        assert_same_bits(got, want)
    for atom, reference_atom in zip(rust_law.atoms, scipy_law.atoms, strict=True):
        for poly, reference_poly in zip(atom.f1, reference_atom.f1, strict=True):
            assert_same_bits(poly.x, reference_poly.x)
            assert_same_bits(poly.c, reference_poly.c)
    for field in fields(rust_bands):
        assert_same_bits(getattr(rust_bands, field.name), getattr(scipy_bands, field.name))


@pytest.mark.parametrize("site", _native_dispersion.SITES)
def test_rounding_probe_discriminates(calibrated, site):
    expected, evaluate = native_reference.SITE_PROBES[site](_native)
    mask = _native.reference_mask()
    bit = dict(_native.reference_sites())[site]
    assert_same_bits(evaluate(), expected)
    try:
        _native.reference_set_mask(mask ^ bit)
        assert np.asarray(evaluate()).tobytes() != np.asarray(expected).tobytes()
    finally:
        _native.reference_set_mask(mask)


@pytest.mark.parametrize("missing", [None, *_native_dispersion.SITES])
def test_selector_and_unverified_site_fallback(calibrated, monkeypatch, missing):
    names = ("materials_spline_interpolate", "materials_spline_ppoly", "materials_ppoly_evaluate")
    spies = [Mock(wraps=getattr(_native, name)) for name in names]
    for name, spy in zip(names, spies, strict=True):
        monkeypatch.setattr(_native, name, spy)
    energy = np.array([284.0, 286.0, 450.0])
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    scipy_law = CoherentDispersionLaw("hopg", 100.0, 500.0)
    expected = scipy_law(energy)
    for spy in spies:
        spy.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "  RuSt  ")
    if missing is not None:
        monkeypatch.setattr(native_reference, "_verified", native_reference._verified - {missing})
    rust_law = CoherentDispersionLaw("hopg", 100.0, 500.0)
    assert_same_bits(rust_law(energy), expected)
    for spy in spies:
        assert spy.call_count == (missing is None)

    # The selector is read again at evaluation time, even for an existing law.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert_same_bits(rust_law(energy), expected)
    assert spies[-1].call_count == (missing is None)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "invalid")
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND"):
        rust_law(energy)


def test_spline_bindings_validate_arguments():
    nodes = np.arange(4.0)
    knots = np.r_[[0.0] * 4, [3.0] * 4]
    cases = [
        (_native.materials_spline_interpolate, (nodes.astype(np.float32), nodes), "nodes"),
        (_native.materials_spline_interpolate, (nodes[None], nodes), "nodes"),
        (_native.materials_spline_interpolate, (nodes[:3], nodes[:3]), "nodes"),
        (_native.materials_spline_interpolate, (np.zeros(4), nodes), "nodes"),
        (_native.materials_spline_interpolate, (nodes, nodes[:3]), "values"),
        (_native.materials_spline_ppoly, (nodes, nodes), "knots"),
        (_native.materials_spline_ppoly, (knots, nodes[:3]), "coefficients"),
        (_native.materials_spline_ppoly, (knots, nodes, "bad"), "offset"),
        (_native.materials_ppoly_evaluate, (knots, nodes, nodes), "coefficients"),
        (_native.materials_ppoly_evaluate, (knots, np.zeros((4, 6)), nodes), "coefficients"),
        (_native.materials_ppoly_evaluate, (knots, np.zeros((4, 7)), nodes[::2]), "queries"),
    ]
    for binding, args, argument in cases:
        with pytest.raises(ValueError, match=argument):
            binding(*args)
