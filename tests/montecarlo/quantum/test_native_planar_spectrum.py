"""Bounded planar emission parity and bitwise depth-endpoint regression."""

from dataclasses import fields
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission,
    tds_kernel,
)
from pyrite.montecarlo.channeling.states import gaussian

ENERGY = 12.5e6
CATALOG_COLUMNS = (
    "delta_eV",
    "hwhm_eV",
    "max_member_hwhm_eV",
    "gamma_exponent",
    "strength_per_ang",
)
SPECTRUM_FIELDS = (
    "spectrum",
    "capture_spectrum",
    "free_free_spectrum",
    "stokes",
    "line_yield",
    "line_rates",
    "bound_population",
    "path_populations",
)
ROUTES = (
    "quantum_planar_transitions",
    "quantum_planar_clusters",
    "quantum_planar_segment",
    "quantum_planar_spectrum",
)


@pytest.fixture(scope="module")
def crystal():
    # A bound band crosses the barrier across the Bloch grid at this energy.
    profile = planar_profile("silicon", (1, -1, 0), 293.15)
    grid = {"n_cells": 4, "max_order": 8}
    kernel = tds_kernel(profile, ENERGY, **grid) + electronic_kernel(profile, ENERGY, **grid)
    return profile, kernel


def _solver(crystal, margin=300.0):
    profile, kernel = crystal
    return DensityMatrixSolver(profile, ENERGY, kernel, margin_eV=margin)


def _same_bits(actual, reference):
    if reference is None:
        assert actual is None
        return
    got, want = np.asarray(actual), np.asarray(reference)
    assert (got.shape, got.dtype) == (want.shape, want.dtype)
    assert got.tobytes() == want.tobytes()


def _peak_error(actual, reference):
    got, want = np.asarray(actual), np.asarray(reference)
    assert (got.shape, got.dtype) == (want.shape, want.dtype)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    finite = ~np.isnan(want)
    delta = np.max(np.abs(got[finite] - want[finite]), initial=0.0)
    peak = np.max(np.abs(want[finite]), initial=0.0)
    if peak == 0.0:
        assert delta == 0.0
        return 0.0
    return delta / peak


def _catalog_errors(actual, reference):
    for name in ("block", "kind", "upper", "lower", "group"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(reference, name))
    errors = {
        name: _peak_error(getattr(actual, name), getattr(reference, name))
        for name in (*CATALOG_COLUMNS, "gamma", "beta")
    }
    errors["members.amplitude"] = _peak_error(
        np.concatenate([row[2] for row in actual.members]),
        np.concatenate([row[2] for row in reference.members]),
    )
    for (lower, upper, _), (want_lower, want_upper, _) in zip(
        actual.members, reference.members, strict=True
    ):
        np.testing.assert_array_equal(lower, want_lower)
        np.testing.assert_array_equal(upper, want_upper)
    for group, want in zip(actual.groups, reference.groups, strict=True):
        np.testing.assert_array_equal(group.lines, want.lines)
        for name in ("amplitude", "eigenvalues", "right", "left", "hbar_v_eV_ang"):
            key = f"groups.{name}"
            errors[key] = max(
                errors.get(key, 0.0), _peak_error(getattr(group, name), getattr(want, name))
            )
    return errors


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize(
    ("options", "directions"),
    [
        (
            {
                "final_states": "tracked",
                "absorption": True,
                "aperture_rad": 0.002,
                "divergence_y_rad": 0.0015,
                "energy_spread_eV": 1.1e4,
                "path_limits_ang": [0.0, 23.0, 190.0, 335.0],
                "surface_normal": (0.04, -0.03, 1.0),
                "n_aperture": 2,
                "n_divergence": 3,
            },
            (np.array([[0.0], [0.004]]), np.array([0.05, 0.9])),
        ),
        ({"include_capture": False, "absorption": False, "cluster_tol_eV": 0.0}, (0.002, 0.3)),
    ],
    ids=["tracked-absorbed-quadrature", "bound-point"],
)
def test_planar_spectrum_parity_and_selector(monkeypatch, crystal, backend, options, directions):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    solver = _solver(crystal)
    args = (solver, 360.0, np.linspace(1000.0, 45_000.0, 117), *directions)
    kwargs = dict(dz_ang=30.0, sample_ang=90.0, incidence_rad=0.0005, **options)
    expected = emission.channeling_spectrum(*args, **kwargs)

    native = {name: Mock(wraps=getattr(_native, name)) for name in ROUTES}
    for name, mock in native.items():
        monkeypatch.setattr(_native, name, mock)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    actual = emission.channeling_spectrum(*args, **kwargs)
    assert np.max(actual.spectrum) > 0
    if options.get("final_states") == "tracked":
        assert set(actual.lines.kind) == {0, 1, 2}
        assert np.max(actual.capture_spectrum) > 0
        assert np.max(actual.free_free_spectrum) > 0
        assert any(len(upper) > 1 for _, upper, _ in actual.lines.members)
    else:
        assert not np.any(actual.capture_spectrum)
        assert not np.any(actual.free_free_spectrum)

    errors = _catalog_errors(actual.lines, expected.lines)
    errors.update(
        {
            name: _peak_error(getattr(actual, name), getattr(expected, name))
            for name in SPECTRUM_FIELDS
        }
    )
    for name, error in errors.items():
        print(f"{backend} {name}: {error:.3e}")
        # One peak-relative bound per array allows small cancellation residuals
        # from the coherence contractions, profile evaluation and quadratures.
        # A zero reference requires exact zero.
        # LAPACK eigenvectors and their inverses amplify perturbations of the
        # coherence generator by the inverse separation of its nearby modes.
        scale_bound = 1e-9 if name in ("groups.right", "groups.left") else 1e-12
        assert error <= scale_bound, (name, error, scale_bound)

    if backend == "numba":
        for mock in native.values():
            mock.assert_not_called()
    else:
        for mock in native.values():
            mock.assert_called()
        assert native["quantum_planar_segment"].call_count == 4
        spectrum = native["quantum_planar_spectrum"]
        spectrum.assert_called_once()
        args = spectrum.call_args.args
        baseline = spectrum(*args, threads=1)
        for threads in (2, 4):
            _same_bits(spectrum(*args, threads=threads), baseline)


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize("stopping", [0.0, 250.0])
@pytest.mark.parametrize("entry", ["lattice", "state", "initial"])
def test_depth_history_bit_identity(monkeypatch, crystal, backend, stopping, entry):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    solver = _solver(crystal, margin=5.0)
    lines = emission.emission_lines(solver, final_states="tracked")
    options = {}
    if entry == "state":
        options["entry_state"] = gaussian(waist_ang=3.0, dimension=1, center_ang=(0.31,))
    elif entry == "initial":
        rho, free, outside = solver.entry_state(0.0007, 0.0002)
        options["entry_initial"] = (rho, float(free.sum()) + outside)
    args = (solver, lines, 510.0, 40.0, 160.0, 0.0, 0.0)
    options["stopping_eV_per_ang"] = stopping
    reference_segments, candidate_segments = [], []
    original = emission.segment_advance

    def reference(solver, segment, step, stopping):
        def advance(rho, entry):
            result = solver.propagate(
                segment, step, initial=(rho, entry), stopping_eV_per_ang=stopping, record_every=1
            )
            assert result.free_flux[-1] > 0.0
            values = result.final_density, result.total_flux[-1], float(result.bound_population[-1])
            reference_segments.append(values)
            return values

        return advance

    def candidate(*args):
        advance = original(*args)

        def capture(*args):
            values = advance(*args)
            candidate_segments.append(values)
            return values

        return capture

    reproject = Mock(wraps=solver._reproject)
    monkeypatch.setattr(solver, "_reproject", reproject)
    monkeypatch.setattr(emission, "segment_advance", reference)
    expected = emission._depth_history(*args, **options)
    assert bool(reproject.call_count) == bool(stopping)
    solver.restore_entry_basis()
    reproject.reset_mock()
    monkeypatch.setattr(emission, "segment_advance", candidate)
    actual = emission._depth_history(*args, **options)
    assert bool(reproject.call_count) == bool(stopping)
    for got, want in zip(candidate_segments, reference_segments, strict=True):
        for value, expected_value in zip(got, want, strict=True):
            _same_bits(value, expected_value)
    for field in fields(expected):
        _same_bits(getattr(actual, field.name), getattr(expected, field.name))


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_planar_validation_precedes_new_routes(monkeypatch, crystal, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    solver = _solver(crystal)
    mocks = [Mock() for _ in ROUTES]
    for name, mock in zip(ROUTES, mocks, strict=True):
        monkeypatch.setattr(_native, name, mock)
    with pytest.raises(ValueError, match="final_states must be one of"):
        emission.channeling_spectrum(solver, 300.0, [3000.0], 0.0, final_states="invalid")
    with pytest.raises(ValueError, match="surface_normal must point into the slab"):
        emission.channeling_spectrum(solver, 300.0, [3000.0], 0.0, surface_normal=(0, 0, -1))
    with pytest.raises(ValueError, match="thickness_ang and dz_ang must be positive"):
        emission.segment_advance(solver, 1.0, 0.0, 0.0)
    for mock in mocks:
        mock.assert_not_called()


def test_planar_bindings_name_invalid_inputs():
    floats = np.zeros(1)
    flags = np.ones(1, dtype=bool)
    with pytest.raises(ValueError, match="dipoles"):
        _native.quantum_planar_transitions(
            floats, flags, flags, np.ones(2, dtype=complex), floats, floats, (1.0,) * 8, 1e-12
        )
    with pytest.raises(ValueError, match="keys"):
        _native.quantum_planar_clusters(np.zeros(1, dtype=np.int64), floats, None)
    with pytest.raises(ValueError, match="stepper"):
        _native.quantum_planar_segment(None, floats, floats, 1.0, 1.0, 1)
    with pytest.raises(ValueError, match="rays"):
        _native.quantum_planar_spectrum(floats, floats, 1, (), floats, 0.0, None)
