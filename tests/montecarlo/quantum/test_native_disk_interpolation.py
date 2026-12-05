"""Bounded parity of the native band-limited disk interpolation (#508).

The Rust twin of ``CylindricalProjection.harmonics``' two einsums is
``QuantumDiskInterpolator.values``. This family is bounded, not bit-exact:
NumPy contracts the einsums in its order and faer in its own, so the compared
quantities agree only to rounding. The bound below is a norm-relative error of
the full ``harmonics`` output (fft2, interpolation, tilt phase and final fft
stay in NumPy on both backends, so only the interpolation differs).
Observed on macOS arm64: worst relative L2 error of 6.5e-16 over the probes
below (bound 1e-12). The interpolator itself is bit-identical across thread
counts, checked with ``assert_same_bits``.

Validation: cr-vortex-string-coupling
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from pyrite._util.kernel_backend import kernel_backend
from pyrite.montecarlo.channeling import states
from pyrite.montecarlo.channeling.realspace import RealSpaceGrid
from pyrite.montecarlo.channeling.vortex import CylindricalProjection
from tests.helpers.native_parity import assert_same_bits

# Norm-relative bound on ||native - reference|| / ||reference|| of `harmonics`.
# The einsum contraction is the only routed step; see the module docstring for
# the observed worst error.
HARMONICS_RTOL = 1e-12

GRID = RealSpaceGrid((20.0, 20.0), (64, 64))
CENTER = (10.0, 10.0)

#: Tilts chosen to exercise several angular node counts, with and without one.
TILTS = [(0.0, 0.0), (1.7, -0.6), (12.0, 3.0), (-25.0, 9.0)]


def _reference_harmonics(projection, phi, tilt_inv_ang):
    """The NumPy reference path of `CylindricalProjection.harmonics`."""
    n_theta = projection._theta_nodes(tilt_inv_ang)
    x, y, ex, ey = projection._bases[n_theta][:4]
    spectrum = np.fft.fft2(phi) / phi.size
    partial = np.einsum("ab,rtb->rta", spectrum, ey)
    values = np.einsum("rta,rta->rt", ex, partial)
    values = values * np.exp(1j * (tilt_inv_ang[0] * x + tilt_inv_ang[1] * y))
    return np.fft.fft(values, axis=1) * (np.sqrt(2.0 * np.pi) / n_theta)


def _rel_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest.fixture
def projection():
    return CylindricalProjection(GRID, CENTER, 9.5, max_ell=8, n_radial=24)


@pytest.fixture
def random_state():
    rng = np.random.default_rng(508)
    return rng.standard_normal(GRID.shape) + 1j * rng.standard_normal(GRID.shape)


@pytest.mark.parametrize("tilt", TILTS)
def test_harmonics_matches_the_reference_on_random_states(projection, random_state, tilt):
    phi = random_state / np.sqrt(GRID.norm(random_state))
    actual = projection.harmonics(phi, tilt)
    expected = _reference_harmonics(projection, phi, tilt)
    assert actual.shape == expected.shape
    assert _rel_l2(actual, expected) < HARMONICS_RTOL


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize(("ell", "p"), [(0, 0), (1, 0), (-2, 1), (3, 0)])
def test_project_and_disk_weight_match_on_free_vortex_probes(projection, tilt, ell, p):
    phi = GRID.sample(states.laguerre_gauss(ell, p, waist_ang=2.0, center_ang=CENTER))
    harmonics = projection.harmonics(phi, tilt)
    expected = _reference_harmonics(projection, phi, tilt)
    assert _rel_l2(harmonics, expected) < HARMONICS_RTOL

    a = expected
    columns = np.mod(projection.ells, a.shape[1])
    expected_populations = projection._rho_weight @ (np.abs(a[:, columns]) ** 2)
    expected_weight = float(projection._rho_weight @ np.sum(np.abs(a) ** 2, axis=1))
    # Norm-relative: individual P_l can be near zero, so a pointwise rtol alone
    # would compare rounding noise against noise.
    assert _rel_l2(projection.project(phi, tilt), expected_populations) < HARMONICS_RTOL
    assert projection.disk_weight(phi, tilt) == pytest.approx(expected_weight, rel=1e-12)


def test_selector_caches_the_native_interpolator_per_n_theta(projection, random_state):
    from pyrite import _native

    projection.harmonics(random_state, TILTS[1])
    n_theta = projection._theta_nodes(TILTS[1])
    entry = projection._bases[n_theta]
    assert len(entry) == 5
    if kernel_backend() == "rust":
        assert isinstance(entry[4], _native.QuantumDiskInterpolator)
    else:
        assert entry[4] is None


def _native_interpolator(projection, tilt):
    from pyrite import _native

    projection.harmonics(np.ones(projection.grid.shape, dtype=complex), tilt)
    n_theta = projection._theta_nodes(tilt)
    _, _, ex, ey, _ = projection._bases[n_theta]
    return (
        _native.QuantumDiskInterpolator(np.ascontiguousarray(ex), np.ascontiguousarray(ey)),
        n_theta,
    )


@pytest.mark.skipif(kernel_backend() != "rust", reason="the binding exists only under rust")
def test_values_are_bit_identical_across_thread_counts(projection, random_state):
    interpolator, n_theta = _native_interpolator(projection, TILTS[2])
    spectrum = np.fft.fft2(random_state) / random_state.size
    single = interpolator.values(np.ascontiguousarray(spectrum), threads=1)
    four = interpolator.values(np.ascontiguousarray(spectrum), threads=4)
    assert single.shape == (24, n_theta)
    assert single.dtype == np.complex128
    # Bit-identical: compare the raw uint64 view of the complex128 values.
    assert_same_bits(single.view(np.uint64), four.view(np.uint64))


@pytest.mark.skipif(kernel_backend() != "rust", reason="the binding exists only under rust")
def test_bad_shapes_and_dtypes_raise_value_error(projection):
    from pyrite import _native

    n_theta = projection._theta_nodes(TILTS[0])
    projection.harmonics(np.ones(GRID.shape, dtype=complex), TILTS[0])
    x, y, ex, ey, _ = projection._bases[n_theta]
    ex = np.ascontiguousarray(ex)
    ey = np.ascontiguousarray(ey)
    good = _native.QuantumDiskInterpolator(ex, ey)
    spectrum = np.ascontiguousarray(
        np.fft.fft2(np.ones(GRID.shape)) / GRID.shape[0] / GRID.shape[1]
    )

    with pytest.raises(ValueError, match="ex must be a 3-D complex128"):
        _native.QuantumDiskInterpolator(ex.real.copy(), ey)
    with pytest.raises(ValueError, match="ex must be a 3-D complex128"):
        _native.QuantumDiskInterpolator(ex[0], ey)
    with pytest.raises(ValueError, match="ey must be a 3-D complex128"):
        _native.QuantumDiskInterpolator(ex, ey.astype(np.complex64))
    with pytest.raises(ValueError, match="ey must share ex's radial and angular"):
        _native.QuantumDiskInterpolator(ex, ey[:-1])
    with pytest.raises(ValueError, match="ex must be a C-contiguous"):
        _native.QuantumDiskInterpolator(np.asfortranarray(ex), ey)

    with pytest.raises(ValueError, match="spectrum must be a 2-D complex128"):
        good.values(spectrum.real.copy())
    with pytest.raises(ValueError, match="spectrum must be a 2-D complex128"):
        good.values(spectrum.ravel())
    with pytest.raises(ValueError, match="spectrum has shape"):
        good.values(np.zeros((GRID.shape[0], GRID.shape[1] + 1), dtype=complex))
    with pytest.raises(ValueError, match="spectrum must be a C-contiguous"):
        good.values(np.asfortranarray(spectrum))
    with pytest.raises(ValueError, match="threads must be a non-negative integer"):
        good.values(spectrum, threads=-1)


def _production_projection():
    """The production axial case's OAM disk: Si <001>, 1x1 cell, 32x32 grid."""
    from pyrite.materials.channeling.axial import axial_profile

    profile = axial_profile("silicon", (0, 0, 1))
    cell = profile.period_ang[0]
    grid = RealSpaceGrid((cell, cell), (32, 32))
    return CylindricalProjection(grid, (0.0, 0.0), 0.5, max_ell=8, n_radial=48)


def test_benchmark_harmonics_per_call_at_production_size(monkeypatch, capsys):
    projection = _production_projection()
    rng = np.random.default_rng(627)
    phi = rng.standard_normal(projection.grid.shape) + 1j * rng.standard_normal(
        projection.grid.shape
    )
    tilt = (0.0, 0.0)
    n_theta = projection._theta_nodes(tilt)
    repeats = 200

    timings = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        projection._bases.clear()
        projection.harmonics(phi, tilt)  # warm the cache and the pools
        start = time.perf_counter()
        for _ in range(repeats):
            projection.harmonics(phi, tilt)
        timings[backend] = (time.perf_counter() - start) / repeats

    with capsys.disabled():
        print(
            f"\nharmonics per call at 32x32 grid, n_radial=48, n_theta={n_theta}: "
            f"numba {timings['numba'] * 1e3:.3f} ms, rust {timings['rust'] * 1e3:.3f} ms "
            f"({timings['numba'] / timings['rust']:.2f}x)"
        )
    # Both backends stay inside the parity bound at the production size.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    projection._bases.clear()
    reference = projection.harmonics(phi, tilt)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    projection._bases.clear()
    routed = projection.harmonics(phi, tilt)
    assert _rel_l2(routed, reference) < HARMONICS_RTOL
