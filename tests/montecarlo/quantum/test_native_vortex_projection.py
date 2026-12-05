"""Bounded parity of the fused native OAM batch projection (#508).

`pyrite._native.QuantumVortexProjector` fuses the per-state observation of
``CylindricalProjection`` (the grid FFT, the disk interpolation, the carrier
tilt phase, the azimuthal FFT and the ``|a|^2`` contraction) into one batch
call, routed by ``CylindricalProjection.project``/``project_batch`` and
``axial_mcwf._observe`` under the rust backend only; the NumPy path is
unchanged. This family is BOUNDED parity, not bit-exact: ``rustfft`` and
SciPy's pocketfft round differently and the contraction runs in a fixed
sequential order instead of BLAS's, so the compared quantities agree only to
rounding. The bound below is relative to the largest magnitude of the compared
``P_l`` outputs (individual ``P_l`` can be near zero). Observed on macOS
arm64 (release build): worst relative-to-max error 4.1e-16 over the cases
below (bound 1e-12). The fused call is bit-identical across thread counts
(``assert_same_bits``), and ``AxialStepper.advance`` /
``QuantumDiskInterpolator.values`` keep pinned output digests: the
optimizations behind them (whole-slab FFT calls, one pool entry per advance,
merged scaling passes) preserve the operation order, which was verified
bit-for-bit against the pre-optimization implementation on captured
production calls (18/18 advance and 72/72 values calls, thread counts 1, 4
and 11).

Validation: cr-vortex-string-coupling
"""

from __future__ import annotations

import hashlib
import platform
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._util.kernel_backend import kernel_backend
from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import axial_mcwf, states, vortex
from pyrite.montecarlo.channeling._native_vortex import native_vortex_projector
from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
from pyrite.montecarlo.channeling.axial_mcwf import AxialMCWF
from pyrite.montecarlo.channeling.realspace import RealSpaceGrid
from pyrite.montecarlo.channeling.vortex import CylindricalProjection
from tests.helpers.native_parity import assert_same_bits

# Relative-to-max bound on max|native - reference| / max|reference| of the
# projected P_l; see the module docstring for the observed worst error.
PROJECT_RTOL = 1e-12

#: Pinned output digests of `AxialStepper.advance` and
#: `QuantumDiskInterpolator.values` on the fixed inputs of `_pinned_inputs`;
#: they lock the bits of the optimized kernels (see the module docstring).
#: The FFT and matrix-product kernels round per platform (SIMD paths), so the
#: digests are checked only where they were recorded, macOS arm64; thread
#: invariance is checked everywhere.
ADVANCE_DIGEST = "f48d98ea8429f9482430f410fe9c83ea216a142ffd2f9963a89fc77d845a003d"
VALUES_DIGEST = "71544392330e6b7a1567c94c422b906d9337725248f5d682d8b01b9b08ecf956"
PINNED_PLATFORM = sys.platform == "darwin" and platform.machine() == "arm64"

AREA = 0.37


def _rel_to_max(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    scale = np.max(np.abs(expected))
    error = float(np.max(np.abs(actual - expected)))
    return error / scale if scale else error


def _random_states(rng, grid, batch, dead=()):
    phis = rng.standard_normal((batch, *grid.shape)) + 1j * rng.standard_normal(
        (batch, *grid.shape)
    )
    phis /= np.sqrt(np.sum(np.abs(phis) ** 2, axis=(1, 2)) * grid.cell_area_ang2)[:, None, None]
    for b in dead:
        phis[b] = 0.0
    return phis


def _pinned_inputs():
    """Fixed advance and values inputs (one shared random stream, in order)."""
    rng = np.random.default_rng(2024)
    shape = (12, 10)
    electrons = 5
    nx, ny = shape
    phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
    lagged = rng.standard_normal((electrons, nx, ny)) + 1j * rng.standard_normal(
        (electrons, nx, ny)
    )
    full = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (electrons, nx, ny)))
    live = np.array([True, True, False, True, True])
    thresholds = np.array([0.0, 0.35, 0.0, 0.5, 0.0])
    dims = (5, 33, 8, 4)
    n_radial, n_theta, ex_nx, ex_ny = dims
    ex = rng.standard_normal((n_radial, n_theta, ex_nx)) + 1j * rng.standard_normal(
        (n_radial, n_theta, ex_nx)
    )
    ey = rng.standard_normal((n_radial, n_theta, ex_ny)) + 1j * rng.standard_normal(
        (n_radial, n_theta, ex_ny)
    )
    spectrum = rng.standard_normal((ex_nx, ex_ny)) + 1j * rng.standard_normal((ex_nx, ex_ny))
    return phase, lagged, full, live, thresholds, shape, electrons, ex, ey, spectrum


#: (grid extent, shape, radius, max_ell, n_radial, batch, dead index or None)
CASES = [
    ((6.0, 5.0), (12, 10), 2.4, 3, 9, 4, None),
    ((8.0, 8.0), (16, 16), 3.5, 8, 24, 1, None),
    ((8.0, 8.0), (16, 16), 1.2, 0, 6, 7, 5),
    ((2.0, 2.0), (32, 32), 0.9, 8, 48, 3, 1),
    ((10.0, 6.0), (20, 12), 2.9, 5, 16, 2, None),
]

#: Tilts exercising several angular node counts, with and without one.
TILTS = [(0.0, 0.0), (1.7, -0.6), (12.0, 3.0), (-25.0, 9.0)]


@pytest.mark.parametrize(
    ("extent", "shape", "radius", "max_ell", "n_radial", "batch", "dead"), CASES
)
def test_project_batch_matches_the_numpy_reference(
    monkeypatch, extent, shape, radius, max_ell, n_radial, batch, dead
):
    grid = RealSpaceGrid(extent, shape)
    center = (0.3 * extent[0], 0.6 * extent[1])
    projection = CylindricalProjection(grid, center, radius, max_ell, n_radial)
    rng = np.random.default_rng(508 + max_ell + batch)
    phis = _random_states(rng, grid, batch, dead=(dead,) if dead is not None else ())
    tilts = [TILTS[b % len(TILTS)] for b in range(batch)]

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    projection._bases.clear()
    projection._projectors.clear()
    reference = np.stack([projection.project(phis[b], tilts[b]) for b in range(batch)])

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    projection._bases.clear()
    projection._projectors.clear()
    routed = projection.project_batch(phis, tilts)
    error = _rel_to_max(routed, reference)
    print(
        f"grid={shape} radius={radius} max_ell={max_ell} n_radial={n_radial} "
        f"batch={batch} dead={dead}: rel-to-max {error:.3e}"
    )
    assert routed.shape == (batch, len(projection.ells))
    assert routed.dtype == np.float64
    assert error <= PROJECT_RTOL
    if dead is not None:
        assert np.all(routed[dead] == 0.0)
    # The single-state `project` routes through the same fused call.
    single = projection.project(phis[0], tilts[0])
    assert _rel_to_max(single, reference[0]) <= PROJECT_RTOL


def test_project_batch_groups_states_by_angular_node_count(monkeypatch):
    grid = RealSpaceGrid((8.0, 8.0), (16, 16))
    projection = CylindricalProjection(grid, (4.0, 4.0), 3.0, 4, 12)
    rng = np.random.default_rng(77)
    phis = _random_states(rng, grid, 4)
    tilts = [(0.0, 0.0), (1.7, -0.6), (12.0, 3.0), (0.0, 0.0)]
    expected_counts = {projection._theta_nodes(t): 0 for t in tilts}
    for t in tilts:
        expected_counts[projection._theta_nodes(t)] += 1

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    native = Mock(wraps=_native.QuantumVortexProjector)
    monkeypatch.setattr(_native, "QuantumVortexProjector", native)
    projection._bases.clear()
    projection._projectors.clear()
    out = projection.project_batch(phis, tilts)
    # One native projector per distinct angular node count, none under numba.
    assert native.call_count == len(expected_counts)
    assert out.shape == (4, len(projection.ells))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    projection._bases.clear()
    projection._projectors.clear()
    native.reset_mock()
    out_numba = projection.project_batch(phis, tilts)
    assert native.call_count == 0
    assert _rel_to_max(out, out_numba) <= PROJECT_RTOL


@pytest.mark.skipif(kernel_backend() != "rust", reason="the binding exists only under rust")
def test_fused_project_is_bit_identical_across_thread_counts():
    grid = RealSpaceGrid((8.0, 8.0), (16, 16))
    projection = CylindricalProjection(grid, (4.0, 4.0), 3.0, 6, 20)
    rng = np.random.default_rng(91)
    phis = _random_states(rng, grid, 5, dead=(2,))
    tilts = [TILTS[b % len(TILTS)] for b in range(5)]
    projection.harmonics(phis[0], tilts[0])
    n_theta = projection._theta_nodes(tilts[0])
    x, y, ex, ey, _ = projection._bases[n_theta]
    projector = native_vortex_projector(ex, ey, x, y, projection._rho_weight, projection.ells)
    assert projector is not None
    phis_c = np.ascontiguousarray(phis)
    tilts_c = np.ascontiguousarray(tilts)
    single = projector.project(phis_c, tilts_c, threads=1)
    for threads in (2, 4, 11):
        multi = projector.project(phis_c, tilts_c, threads=threads)
        assert_same_bits(multi.view(np.uint64), single.view(np.uint64))


def test_observe_routes_the_live_batch_in_one_call(monkeypatch):
    """`_observe` with a projection observable: batch path under rust, loop under numba."""
    grid = RealSpaceGrid((8.0, 8.0), (16, 16))
    projection = CylindricalProjection(grid, (4.0, 4.0), 3.0, 4, 12)
    rng = np.random.default_rng(15)
    batch = 6
    lagged = rng.standard_normal((batch, *grid.shape)) + 1j * rng.standard_normal(
        (batch, *grid.shape)
    )
    half = np.exp(1j * rng.uniform(0.0, 1.0, (batch, *grid.shape)))
    live = np.array([True, True, False, True, True, False])
    lagged[~live] = 0.0
    tilts = [TILTS[b % len(TILTS)] for b in range(batch)]
    area = grid.cell_area_ang2

    results = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        projection._bases.clear()
        projection._projectors.clear()
        results[backend] = axial_mcwf._observe(projection, lagged, half, live, tilts, area, None)
    error = _rel_to_max(results["rust"], results["numba"])
    print(f"_observe batch path vs loop: rel-to-max {error:.3e}")
    assert error <= PROJECT_RTOL

    # Under rust the live states went through the native batch calls only.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    projection._bases.clear()
    projection._projectors.clear()
    calls = []
    original = vortex.native_vortex_project

    def spy(projector, phis, tilts):
        calls.append(len(phis))
        return original(projector, phis, tilts)

    monkeypatch.setattr(vortex, "native_vortex_project", spy)
    total = axial_mcwf._observe(projection, lagged, half, live, tilts, area, None)
    assert calls and sum(calls) == int(live.sum())
    assert total is not None
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    projection._bases.clear()
    projection._projectors.clear()
    calls.clear()
    axial_mcwf._observe(projection, lagged, half, live, tilts, area, None)
    assert calls == []


def test_selector_never_calls_the_new_binding_under_numba(monkeypatch):
    profile = axial_profile("silicon", (0, 0, 1))
    grid = RealSpaceGrid((profile.period_ang[0], profile.period_ang[1]), (12, 12))
    potential = profile.on_grid((1, 1), (12, 12))
    dissipator = axial_dissipator(profile, 1e6, (1, 1), (12, 12))
    solver = AxialMCWF(dissipator, 1e6, potential)
    projection = CylindricalProjection(
        grid, profile.strings[0].position_ang, 0.5, 4, profile=profile
    )
    for backend, expected in (("numba", 0), ("rust", 1)):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        projection._bases.clear()
        projection._projectors.clear()
        native = Mock(wraps=_native.QuantumVortexProjector)
        monkeypatch.setattr(_native, "QuantumVortexProjector", native)
        result = solver.run(
            states.gaussian(waist_ang=0.6),
            [100.0],
            4,
            seed=5,
            step_ang=10.0,
            observable=projection,
        )
        assert native.call_count == expected
        assert result.histories == 4


def test_full_run_parity_between_backends_with_dead_states(monkeypatch):
    """A small `AxialMCWF.run` with a projection observable and absorbed electrons."""
    profile = axial_profile("silicon", (0, 0, 1))
    grid = RealSpaceGrid((profile.period_ang[0], profile.period_ang[1]), (12, 12))
    potential = profile.on_grid((1, 1), (12, 12))
    dissipator = axial_dissipator(profile, 1e6, (1, 1), (12, 12))
    solver = AxialMCWF(dissipator, 1e6, potential)
    projection = CylindricalProjection(
        grid, profile.strings[0].position_ang, 0.5, 4, profile=profile
    )

    def hook(electron, phi, tilt):
        return None if electron % 2 == 0 else phi

    results = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        projection._bases.clear()
        projection._projectors.clear()
        results[backend] = solver.run(
            states.gaussian(waist_ang=0.6),
            [100.0, 300.0],
            8,
            seed=3,
            step_ang=10.0,
            observable=projection,
            jump_hook=hook,
        )
    reference, native = results["numba"], results["rust"]
    assert reference.jumps == native.jumps
    assert reference.jumps["absorbed"] == 4
    np.testing.assert_array_equal(reference.surviving, native.surviving)
    error = _rel_to_max(native.observables, reference.observables)
    print(f"full run with dead states: rel-to-max {error:.3e}, jumps {reference.jumps}")
    assert error <= PROJECT_RTOL


def test_harmonics_and_disk_weight_still_match_under_rust(monkeypatch):
    """`harmonics`/`disk_weight` keep their own (disk-values) path under rust."""
    grid = RealSpaceGrid((20.0, 20.0), (24, 24))
    projection = CylindricalProjection(grid, (10.0, 10.0), 9.5, 6, 16)
    rng = np.random.default_rng(31)
    phi = rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape)
    phi /= np.sqrt(grid.norm(phi))
    for tilt in TILTS[:3]:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        projection._bases.clear()
        projection._projectors.clear()
        ref_h = projection.harmonics(phi, tilt)
        ref_w = projection.disk_weight(phi, tilt)
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        projection._bases.clear()
        projection._projectors.clear()
        got_h = projection.harmonics(phi, tilt)
        got_w = projection.disk_weight(phi, tilt)
        err_h = float(np.linalg.norm(got_h - ref_h) / np.linalg.norm(ref_h))
        print(
            f"tilt={tilt}: harmonics rel L2 {err_h:.3e}, disk_weight {got_w:.12f} vs {ref_w:.12f}"
        )
        assert err_h <= PROJECT_RTOL
        assert abs(got_w - ref_w) <= PROJECT_RTOL * max(abs(ref_w), 1.0)
        # The fused `project` agrees with the harmonics-based contraction too.
        columns = np.mod(projection.ells, ref_h.shape[1])
        ref_p = projection._rho_weight @ (np.abs(ref_h[:, columns]) ** 2)
        assert _rel_to_max(projection.project(phi, tilt), ref_p) <= PROJECT_RTOL


def test_advance_outputs_are_pinned_and_thread_invariant():
    """`advance` keeps its exact bits: pinned digest and thread invariance."""
    phase, lagged, full, live, thresholds, shape, electrons, _, _, _ = _pinned_inputs()
    nx, ny = shape
    stepper = _native.AxialStepper(np.ascontiguousarray(phase), nx, ny, AREA, float(nx * ny))
    results = {}
    for threads in (1, 4, 11):
        lag, steps, norms = stepper.advance(
            np.ascontiguousarray(lagged),
            np.ascontiguousarray(full),
            np.ascontiguousarray(live),
            np.ascontiguousarray(thresholds),
            7,
            threads=threads,
        )
        results[threads] = (lag, steps, norms)
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(lag).tobytes())
        digest.update(np.ascontiguousarray(norms).tobytes())
        digest.update(np.array([steps]).tobytes())
        if PINNED_PLATFORM:
            assert digest.hexdigest() == ADVANCE_DIGEST, f"threads={threads} changed the bits"
    base = results[1]
    for threads in (4, 11):
        lag, steps, norms = results[threads]
        assert steps == base[1]
        assert_same_bits(lag.view(np.uint64), base[0].view(np.uint64))
        assert_same_bits(norms, base[2])


def test_values_outputs_are_pinned_and_thread_invariant():
    """`values` keeps its exact bits: pinned digest and thread invariance."""
    _, _, _, _, _, _, _, ex, ey, spectrum = _pinned_inputs()
    interpolator = _native.QuantumDiskInterpolator(
        np.ascontiguousarray(ex), np.ascontiguousarray(ey)
    )
    results = {}
    for threads in (1, 4, 11):
        values = interpolator.values(np.ascontiguousarray(spectrum), threads=threads)
        results[threads] = values
        digest = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
        if PINNED_PLATFORM:
            assert digest == VALUES_DIGEST, f"threads={threads} changed the values bits"
    assert_same_bits(results[4].view(np.uint64), results[1].view(np.uint64))
    assert_same_bits(results[11].view(np.uint64), results[1].view(np.uint64))


def test_projector_validates_inputs():
    grid = RealSpaceGrid((8.0, 8.0), (16, 16))
    projection = CylindricalProjection(grid, (4.0, 4.0), 3.0, 4, 12)
    rng = np.random.default_rng(5)
    projection.harmonics(
        rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape), (0.0, 0.0)
    )
    n_theta = projection._theta_nodes((0.0, 0.0))
    x, y, ex, ey, _ = projection._bases[n_theta]
    ex = np.ascontiguousarray(ex)
    ey = np.ascontiguousarray(ey)
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    rho = np.ascontiguousarray(projection._rho_weight)
    ells = np.ascontiguousarray(projection.ells)
    good = _native.QuantumVortexProjector(ex, ey, x, y, rho, ells)
    phis = np.zeros((2, *grid.shape), dtype=complex)
    tilts = np.zeros((2, 2))

    with pytest.raises(ValueError, match="ex must be a 3-D complex128"):
        _native.QuantumVortexProjector(ex.real.copy(), ey, x, y, rho, ells)
    with pytest.raises(ValueError, match="ey must share ex's radial and angular"):
        _native.QuantumVortexProjector(ex, ey[:-1], x, y, rho, ells)
    with pytest.raises(ValueError, match="x and y must have shape"):
        _native.QuantumVortexProjector(ex, ey, x[:-1], y, rho, ells)
    with pytest.raises(ValueError, match="rho_weight must hold one weight per radial ring"):
        _native.QuantumVortexProjector(ex, ey, x, y, rho[:-1], ells)
    with pytest.raises(ValueError, match="ells must be a 1-D int64"):
        _native.QuantumVortexProjector(ex, ey, x, y, rho, ells.astype(np.int32))
    with pytest.raises(ValueError, match="ells must hold at least one"):
        _native.QuantumVortexProjector(ex, ey, x, y, rho, np.zeros(0, dtype=np.int64))

    with pytest.raises(ValueError, match="phis must be a 3-D complex128"):
        good.project(phis[0], tilts)
    with pytest.raises(ValueError, match="phis must have shape"):
        good.project(np.zeros((2, grid.shape[0], grid.shape[1] + 1), dtype=complex), tilts)
    with pytest.raises(ValueError, match="tilts must be a 2-D float64"):
        good.project(phis, tilts.astype(np.float32))
    with pytest.raises(ValueError, match="tilts has shape"):
        good.project(phis, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="threads must be a non-negative integer"):
        good.project(phis, tilts, threads=-1)
    out = good.project(phis, tilts)
    assert out.shape == (2, len(projection.ells))
    assert out.dtype == np.float64
    assert np.all(out == 0.0)
