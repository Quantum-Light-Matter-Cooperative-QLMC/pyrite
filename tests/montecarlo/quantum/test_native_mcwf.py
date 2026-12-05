"""Bit-exact per-electron RNG streams and bounded parity of the native planar MCWF loop.

`quantum_mcwf_run` (`crates/pyrite-quantum/src/mcwf.rs`) ports
`MCWFSolver.run` (`mcwf.py`). Each electron owns a buffered Philox stream keyed
exactly like `mcwf_stream_key`, so its draws are the reference NumPy
`Generator(Philox(key=...))` draws bit for bit (the key derivation is pinned by
the crate's unit test; the Philox port by `test_per_electron_philox_streams`).
Physics parity is bounded: the norm, weights and jump probabilities are
recomputed with sequential f64 sums where the reference uses NumPy's pairwise
reductions, so a draw landing within rounding of a threshold can flip an event.
Recorded statistics then agree to rounding (documented bound below); the
eigensolve gauge of the two backends differs, so `final_density` coherences are
compared through gauge-invariant parts only.

Validation: cr-mcwf-unravelling, cr-entry-state-projection
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    MCWFSolver,
    electronic_kernel,
    mcwf_stream_key,
    tds_kernel,
)
from pyrite.montecarlo.channeling import states as st
from pyrite.montecarlo.channeling._native_mcwf import _mcwf_args
from pyrite.montecarlo.channeling.mcwf import _rng
from tests.helpers.native_parity import assert_same_bits

ENERGY_EV = 17e6
GRID = {"n_cells": 4, "max_order": 8}

# Recorded statistics agree between the backends to rounding of the shared f64
# reductions; observed maxima over the parity cases below: 1.7e-14 (band
# populations), 7.8e-16 (bound population), 6.1e-15 (band SEMs). Dechanneling
# energies come from the two backends' eigensolves, which differ by a few ULP
# (tests/montecarlo/quantum/test_native_bloch_expm.py), so they compare at a
# 1e-12 relative bound.
STAT_ATOL = 1e-12
ENERGY_RTOL = 1e-12

PLAIN = dict(
    n_electrons=64, thickness_ang=2000.0, dz_ang=50.0, seed=7, divergence_rad=1e-3, record_every=10
)
STOPPING = dict(
    n_electrons=64,
    thickness_ang=2000.0,
    dz_ang=50.0,
    seed=8,
    divergence_rad=1e-3,
    record_every=10,
    stopping_eV_per_ang=200.0,
    reprojection_tolerance=1e-3,
)
MIXTURE = dict(
    n_electrons=48,
    thickness_ang=1000.0,
    dz_ang=50.0,
    seed=11,
    entry_state=st.mixture(
        [
            (3.0, st.gaussian(waist_ang=0.5, dimension=1)),
            (1.0, st.gaussian(waist_ang=2.0, dimension=1, center_ang=0.4)),
        ]
    ),
    record_every=5,
)
OFFSET = dict(
    n_electrons=32,
    thickness_ang=1500.0,
    dz_ang=25.0,
    seed=5,
    incidence_rad=2e-4,
    record_every=20,
    first_electron=100,
)
PARITY_CASES = {"plain": PLAIN, "stopping": STOPPING, "mixture": MIXTURE, "offset": OFFSET}


@pytest.fixture(scope="module")
def profile():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        return planar_profile("silicon", (1, 1, 0), 293.15)


@pytest.fixture(scope="module")
def kernel(profile):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        return tds_kernel(profile, ENERGY_EV, **GRID) + electronic_kernel(
            profile, ENERGY_EV, **GRID
        )


def _mcwf(profile, kernel, backend, monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    return MCWFSolver(DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=5.0))


def _same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.view(np.uint64).tobytes() == b.view(np.uint64).tobytes()


# -- per-electron RNG streams ---------------------------------------------------


@pytest.mark.parametrize("seed,electron", [(1, 0), (12345, 7), (99, 123), (2**63 + 5, 10**6)])
def test_per_electron_philox_streams_match_numpy_bit_for_bit(seed, electron):
    # The Rust stream of `quantum_mcwf_run` is Philox::from_key(mcwf_stream_key)
    # (key derivation pinned in crates/pyrite-quantum/src/mcwf.rs tests); its
    # first draws must equal `_rng(seed, electron)`'s bit for bit.
    key = int(mcwf_stream_key(seed, electron))
    rust_draws = _native.NumpyGenerator.philox(key=key).random(64)
    reference_draws = _rng(seed, electron).random(64)
    assert_same_bits(rust_draws, reference_draws)


# -- run parity between the backends ---------------------------------------------


@pytest.mark.parametrize("case", sorted(PARITY_CASES))
def test_run_fates_and_statistics_match_across_backends(profile, kernel, monkeypatch, case):
    options = PARITY_CASES[case]
    results = {
        backend: _mcwf(profile, kernel, backend, monkeypatch).run(**options)
        for backend in ("numba", "rust")
    }
    reference, native = results["numba"], results["rust"]
    assert_same_bits(reference.z_ang, native.z_ang)
    assert_same_bits(reference.kinetic_energy_eV, native.kinetic_energy_eV)
    assert reference.jumps == native.jumps
    assert reference.entry_flux == native.entry_flux
    # Per-electron fates (entry, dechanneling owner, depth and energy) are
    # identical: no draw of these seeds lands within rounding of a threshold.
    np.testing.assert_array_equal(reference.dechanneled_electron, native.dechanneled_electron)
    np.testing.assert_array_equal(reference.dechanneled_depth_ang, native.dechanneled_depth_ang)
    np.testing.assert_allclose(
        reference.dechanneled_energy_eV,
        native.dechanneled_energy_eV,
        rtol=ENERGY_RTOL,
        atol=0.0,
        equal_nan=True,
    )
    # Recorded statistics agree within the documented rounding bound.
    for field in (
        "trace",
        "free_flux",
        "overflow_flux",
        "reprojection_flux",
        "bound_population",
        "band_populations",
        "band_populations_sem",
        "bound_population_sem",
    ):
        got, want = getattr(native, field), getattr(reference, field)
        assert got.shape == want.shape
        assert np.max(np.abs(got - want)) <= STAT_ATOL, field
    # final_density: the two backends' eigensolves pick different eigenvector
    # gauges, so compare the gauge-invariant diagonal (band populations summed
    # over blocks) and the per-block trace.
    diag = np.diagonal(native.final_density, axis1=1, axis2=2)
    diag_ref = np.diagonal(reference.final_density, axis1=1, axis2=2)
    assert np.max(np.abs(diag - diag_ref)) <= STAT_ATOL
    assert np.max(np.abs(np.trace(diag) - np.trace(diag_ref))) <= STAT_ATOL


# -- MCWF against the density solver within 3 SEM ---------------------------------


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_ensemble_mean_matches_density_matrix(profile, kernel, monkeypatch, backend):
    density = _mcwf(profile, kernel, backend, monkeypatch).solver
    reference = density.propagate(6000.0, 50.0, divergence_rad=1e-3, record_every=20)
    result = MCWFSolver(density).run(
        1500, 6000.0, 50.0, seed=7, divergence_rad=1e-3, record_every=20
    )
    assert result.jumps > 100
    n = 1500

    def within(got, expected, sem):
        assert np.all(np.abs(got - expected) <= 3.0 * np.maximum(sem, 1e-12))

    within(result.bound_population, reference.bound_population, result.bound_population_sem)
    bands = reference.band_populations.shape[1]
    within(
        result.band_populations[:, :bands],
        reference.band_populations,
        result.band_populations_sem[:, :bands],
    )
    for got, expected in [
        (result.trace, reference.trace),
        (result.free_flux + result.entry_flux, reference.free_flux + reference.entry_flux),
        (result.overflow_flux, reference.overflow_flux),
    ]:
        sem = np.sqrt(np.clip(expected * (1.0 - expected), 1e-12, None) / n)
        within(got, expected, sem)


# -- backend selector --------------------------------------------------------------


def test_numba_backend_falls_through_to_the_reference(profile, kernel, monkeypatch):
    import pyrite.montecarlo.channeling._native_mcwf as native_module
    from pyrite.montecarlo.channeling.mcwf import MCWFResult

    original = native_module.native_mcwf_run
    solver = _mcwf(profile, kernel, "numba", monkeypatch)
    monkeypatch.setattr(native_module, "native_mcwf_run", lambda *a, **k: None)
    result = solver.run(8, 500.0, 50.0, seed=3, divergence_rad=1e-3)
    assert isinstance(result, MCWFResult)
    # Under rust the same call is routed to the native result.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    sentinel = object()
    monkeypatch.setattr(native_module, "native_mcwf_run", lambda *a, **k: sentinel)
    assert solver.run(4, 100.0, 50.0, seed=1) is sentinel
    # And the dispatcher itself reports the unselected backend as None.
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert (
        original(
            solver,
            4,
            100.0,
            50.0,
            seed=1,
            incidence_rad=0.0,
            divergence_rad=0.0,
            record_every=1,
            first_electron=0,
            stopping_eV_per_ang=0.0,
            reprojection_tolerance=1e-4,
            entry_state=None,
            entry_impact="averaged",
        )
        is None
    )


# -- thread-count invariance --------------------------------------------------------


def test_thread_count_does_not_change_the_native_result(profile, kernel, monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    solver = _mcwf(profile, kernel, "rust", monkeypatch)
    options = dict(
        n_electrons=48,
        thickness_ang=1000.0,
        dz_ang=50.0,
        seed=9,
        divergence_rad=1e-3,
        record_every=5,
        stopping_eV_per_ang=200.0,
        reprojection_tolerance=1e-3,
    )
    args = _mcwf_args(
        solver,
        options["n_electrons"],
        options["thickness_ang"],
        options["dz_ang"],
        seed=options["seed"],
        incidence_rad=0.0,
        divergence_rad=options["divergence_rad"],
        record_every=options["record_every"],
        first_electron=0,
        stopping_eV_per_ang=options["stopping_eV_per_ang"],
        reprojection_tolerance=options["reprojection_tolerance"],
        entry_state=None,
        entry_impact="averaged",
    )
    outputs = {}
    for threads in (1, 4):
        outputs[threads] = _native.quantum_mcwf_run(*args, threads=threads)
    for threads in (4,):
        stats_a, events_a, final_a = outputs[1]
        stats_b, events_b, final_b = outputs[threads]
        for a, b in zip(stats_a, stats_b, strict=True):
            _same_bits(a, b)
        _same_bits(events_a[0], events_b[0])
        _same_bits(events_a[1], events_b[1])
        _same_bits(events_a[2], events_b[2])
        assert events_a[3] == events_b[3] and events_a[4] == events_b[4]
        _same_bits(final_a, final_b)


# -- bad input ----------------------------------------------------------------------


def test_bad_inputs_raise_value_error(profile, kernel, monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    solver = _mcwf(profile, kernel, "rust", monkeypatch)
    with pytest.raises(ValueError, match="positive"):
        solver.run(0, 100.0, 10.0, seed=0)
    with pytest.raises(ValueError, match="record_every"):
        solver.run(4, 100.0, 10.0, seed=0, record_every=0)
    with pytest.raises(ValueError, match="own momentum spread"):
        solver.run(
            4,
            100.0,
            10.0,
            seed=0,
            divergence_rad=1e-3,
            entry_state=st.gaussian(waist_ang=1.0, dimension=1),
        )
    args = list(
        _mcwf_args(
            solver,
            4,
            100.0,
            10.0,
            seed=0,
            incidence_rad=0.0,
            divergence_rad=0.0,
            record_every=1,
            first_electron=0,
            stopping_eV_per_ang=0.0,
            reprojection_tolerance=1e-4,
            entry_state=None,
            entry_impact="averaged",
        )
    )
    bad = list(args)
    bad[6] = np.zeros(3, dtype=np.float64)  # channel_roots length
    with pytest.raises(ValueError, match="channel_roots"):
        _native.quantum_mcwf_run(*bad)
    bad = list(args)
    bad[8] = 5  # entry_mode
    with pytest.raises(ValueError, match="entry_mode"):
        _native.quantum_mcwf_run(*bad)
    bad = list(args)
    bad[14] = 0  # n_electrons
    with pytest.raises(ValueError, match="n_electrons"):
        _native.quantum_mcwf_run(*bad)
    bad = list(args)
    bad[4] = np.asfortranarray(args[4])  # loss not C-contiguous
    with pytest.raises(ValueError, match="loss"):
        _native.quantum_mcwf_run(*bad)
