"""Bounded CPU parity of the axial MCWF split-step batch stepper.

`pyrite._native.AxialStepper` ports the per-step loop body of
`AxialMCWF._run_cpu` (`lagged *= full; lagged = fft2(potential_phase *
ifft2(lagged))` plus the norm-threshold stop) to the Rust core. This family
is BOUNDED parity, not bit-exact: `rustfft` and SciPy's pocketfft round
differently, so spectra and norms are compared in relative L2 with the bounds
stated below, never bitwise. Step counts, the threshold stop, dead-row
handling and thread-count invariance are exact.

Observed on macOS arm64 (release build): advance-vs-reference relative L2
errors stay at 1e-15..1e-14 for the spectra and norms of the cases below
(9 steps on a (12, 10) batch of 5, 40 steps on a (32, 32) batch of 25), and
a full small `AxialMCWF.run` agrees to 1.4e-15 in relative L2 of the
observables with identical event sequences.

Validation: cr-axial-realspace-dissipator
"""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import axial_mcwf, states
from pyrite.montecarlo.channeling._native_axial import native_axial_advance, native_axial_stepper
from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
from pyrite.montecarlo.channeling.axial_mcwf import AxialMCWF, _fft2, _ifft2

# Relative L2 bounds for the FFT round-trip rounding (rustfft vs pocketfft).
LAGGED_RTOL = 1e-12
NORMS_RTOL = 1e-12
# Relative L2 bound of a full run's observables when the event sequence is
# identical on both backends.
OBS_RTOL = 1e-12

AREA = 0.37


@pytest.fixture(scope="module")
def si001():
    return axial_profile("silicon", (0, 0, 1))


def _inputs(shape, electrons, seed, absorptive=0.3):
    """Random potential phase, spectra and kinetic factors of one batch."""
    rng = np.random.default_rng(seed)
    nx, ny = shape
    modulus = np.exp(-absorptive * rng.random(shape))
    phase = modulus * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
    lagged = rng.normal(size=(electrons, nx, ny)) + 1j * rng.normal(size=(electrons, nx, ny))
    full = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (electrons, nx, ny)))
    return phase, lagged, full


def _stepper(shape, seed=3, electrons=2):
    phase, _, _ = _inputs(shape, electrons, seed)
    return _native.AxialStepper(
        np.ascontiguousarray(phase), shape[0], shape[1], AREA, shape[0] * shape[1]
    )


def _reference_advance(potential_phase, lagged, full, live, thresholds, max_steps, area, cells):
    """The reference per-step loop of ``AxialMCWF._run_cpu``, without jumps."""
    lagged = lagged.copy()
    taken = 0
    norms = np.zeros(lagged.shape[0])
    for _ in range(max_steps):
        lagged *= full
        lagged = _fft2(potential_phase * _ifft2(lagged))
        taken += 1
        norms = np.sum(np.abs(lagged) ** 2, axis=(1, 2)) * area / cells
        if np.any(live & (norms <= thresholds)):
            break
    return lagged, taken, norms


def _rel_l2(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    scale = np.linalg.norm(expected)
    error = np.linalg.norm(actual - expected)
    return error / scale if scale else error


@pytest.mark.parametrize(
    ("shape", "electrons", "max_steps", "seed"),
    [((12, 10), 5, 9, 101), ((32, 32), 25, 40, 202)],
    ids=["small", "prod"],
)
def test_advance_matches_reference_steps_without_jumps(shape, electrons, max_steps, seed):
    phase, lagged, full = _inputs(shape, electrons, seed=seed)
    cells = shape[0] * shape[1]
    stepper = _native.AxialStepper(np.ascontiguousarray(phase), shape[0], shape[1], AREA, cells)
    live = np.ones(electrons, dtype=bool)
    thresholds = np.zeros(electrons)  # positive norms never cross zero
    actual, steps, norms = stepper.advance(lagged, full, live, thresholds, max_steps, threads=4)
    expected, expected_steps, expected_norms = _reference_advance(
        phase, lagged, full, live, thresholds, max_steps, AREA, cells
    )
    assert steps == expected_steps == max_steps
    assert actual.dtype == np.complex128 and actual.shape == lagged.shape
    assert norms.dtype == np.float64 and norms.shape == (electrons,)
    lagged_err = _rel_l2(actual, expected)
    norms_err = _rel_l2(norms, expected_norms)
    print(
        f"shape={shape} steps={steps}: lagged rel L2 {lagged_err:.3e}, norms rel L2 {norms_err:.3e}"
    )
    assert lagged_err <= LAGGED_RTOL
    assert norms_err <= NORMS_RTOL


def test_advance_stops_at_the_first_crossing_step():
    shape, electrons, max_steps = (8, 6), 3, 12
    phase, lagged, full = _inputs(shape, electrons, seed=5, absorptive=1.0)
    cells = shape[0] * shape[1]
    stepper = _native.AxialStepper(np.ascontiguousarray(phase), shape[0], shape[1], AREA, cells)
    live = np.ones(electrons, dtype=bool)
    # Reference norms after each step; the absorptive phase decays them.
    per_step = []
    lag = lagged.copy()
    for _ in range(max_steps):
        lag *= full
        lag = _fft2(phase * _ifft2(lag))
        per_step.append(np.sum(np.abs(lag) ** 2, axis=(1, 2)) * AREA / cells)
    for b in range(electrons):
        assert all(per_step[s + 1][b] < per_step[s][b] for s in range(max_steps - 1))
    # Electron 0 crosses at step 4, electron 1 at step 7, electron 2 never:
    # a threshold midway between the norms of the neighbouring steps.
    stops = [4, 7, None]
    thresholds = np.array(
        [
            -1.0 if stop is None else 0.5 * (per_step[stop - 1][b] + per_step[stop - 2][b])
            for b, stop in enumerate(stops)
        ]
    )
    actual, steps, norms = stepper.advance(lagged, full, live, thresholds, max_steps, threads=3)
    assert steps == 4
    assert _rel_l2(norms, per_step[3]) <= NORMS_RTOL
    # The driver handles the crossing and advances again: electron 1 crosses at
    # overall step 7, i.e. 3 steps into the second advance.
    thresholds[0] = -1.0
    actual, steps, norms = stepper.advance(actual, full, live, thresholds, max_steps - 4, threads=3)
    assert steps == 3
    assert _rel_l2(norms, per_step[6]) <= NORMS_RTOL


def test_dead_electrons_are_left_untouched():
    shape, electrons = (7, 5), 3
    phase, lagged, full = _inputs(shape, electrons, seed=9)
    cells = shape[0] * shape[1]
    stepper = _native.AxialStepper(np.ascontiguousarray(phase), shape[0], shape[1], AREA, cells)
    live = np.array([True, False, True])
    thresholds = np.zeros(electrons)
    actual, steps, norms = stepper.advance(lagged, full, live, thresholds, 6, threads=2)
    assert steps == 6
    # The dead row is returned bit-identical, not stepped.
    np.testing.assert_array_equal(actual[1], lagged[1])
    # The live rows agree with the reference loop, which steps every row.
    expected, expected_steps, expected_norms = _reference_advance(
        phase, lagged, full, live, thresholds, 6, AREA, cells
    )
    assert steps == expected_steps
    for b in (0, 2):
        assert _rel_l2(actual[b], expected[b]) <= LAGGED_RTOL
        assert abs(norms[b] - expected_norms[b]) <= NORMS_RTOL * abs(expected_norms[b])
    # In `_run_cpu` a dead row is always zero (entry absorption zeroes `phi`
    # before `lagged` is built, a removed jump sets `lagged[b] = 0`), and
    # stepping an all-zero row is a no-op, so "untouched" matches the
    # reference exactly:
    zeroed = lagged.copy()
    zeroed[1] = 0.0
    ref_zero, _, _ = _reference_advance(phase, zeroed, full, live, thresholds, 6, AREA, cells)
    np.testing.assert_array_equal(ref_zero[1], np.zeros(shape, dtype=complex))


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_dead_rows_are_zero_at_every_record(monkeypatch, si001, backend):
    """The untouched-dead-row shortcut is exact because dead rows are zero."""
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    captured = []
    original = axial_mcwf._observe

    def spy(observable, lagged, half, live, tilts, area, total):
        captured.append((lagged.copy(), live.copy()))
        return original(observable, lagged, half, live, tilts, area, total)

    monkeypatch.setattr(axial_mcwf, "_observe", spy)
    dissipator = axial_dissipator(si001, 1e6, (1, 1), (12, 12))
    solver = AxialMCWF(dissipator, 1e6, si001.on_grid((1, 1), (12, 12)))

    def hook(electron, phi, tilt):
        return None if electron % 2 == 0 else phi

    result = solver.run(
        states.gaussian(waist_ang=0.6), [100.0, 300.0], 8, seed=3, step_ang=10.0, jump_hook=hook
    )
    assert result.jumps["absorbed"] == 4
    assert captured
    for lagged, live in captured:
        assert np.all(lagged[~live] == 0.0)


def test_thread_count_does_not_change_bits():
    shape, electrons = (12, 10), 6
    phase, lagged, full = _inputs(shape, electrons, seed=13)
    cells = shape[0] * shape[1]
    stepper = _native.AxialStepper(np.ascontiguousarray(phase), shape[0], shape[1], AREA, cells)
    live = np.array([True] * 5 + [False])
    thresholds = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.0])
    results = {}
    for threads in (1, 2, 4):
        results[threads] = stepper.advance(lagged, full, live, thresholds, 10, threads=threads)
    base = results[1]
    for threads in (2, 4):
        actual, steps, norms = results[threads]
        assert steps == base[1]
        np.testing.assert_array_equal(actual.view(np.float64), base[0].view(np.float64))
        np.testing.assert_array_equal(norms, base[2])


def test_constructor_validates_inputs():
    phase, _, _ = _inputs((6, 4), 1, seed=3)
    with pytest.raises(ValueError, match="potential_phase must be a 2-D complex128 array"):
        _native.AxialStepper(np.ascontiguousarray(phase.real), 6, 4, AREA, 24.0)
    with pytest.raises(ValueError, match="potential_phase must have shape \\(6, 4\\)"):
        _native.AxialStepper(np.ascontiguousarray(phase[:, :3]), 6, 4, AREA, 24.0)
    with pytest.raises(ValueError, match="nx and ny must be positive"):
        _native.AxialStepper(np.zeros((0, 4), dtype=complex), 0, 4, AREA, 24.0)
    with pytest.raises(ValueError, match="area and cells must be finite and positive"):
        _native.AxialStepper(np.ascontiguousarray(phase), 6, 4, 0.0, 24.0)


def test_advance_validates_inputs():
    stepper = _stepper((6, 4))
    _, lagged, full = _inputs((6, 4), 2, seed=3)
    live = np.ones(2, dtype=bool)
    thresholds = np.zeros(2)
    with pytest.raises(ValueError, match="lagged must be a 3-D complex128 array"):
        stepper.advance(lagged[0], full, live, thresholds, 3)
    with pytest.raises(ValueError, match="lagged must have shape \\(B, 6, 4\\)"):
        stepper.advance(np.zeros((2, 6, 5), dtype=complex), full, live, thresholds, 3)
    with pytest.raises(ValueError, match="lagged must be a C-contiguous"):
        stepper.advance(np.ascontiguousarray(lagged)[:, ::2, :], full, live, thresholds, 3)
    with pytest.raises(ValueError, match="full must be a 3-D complex128 array"):
        stepper.advance(lagged, full.real.copy(), live, thresholds, 3)
    with pytest.raises(ValueError, match="full must have shape"):
        stepper.advance(lagged, np.zeros((2, 6, 5), dtype=complex), live, thresholds, 3)
    with pytest.raises(ValueError, match="live must be a 1-D bool array"):
        stepper.advance(lagged, full, live.astype(np.int64), thresholds, 3)
    with pytest.raises(ValueError, match="live must have length 2"):
        stepper.advance(lagged, full, np.ones(3, dtype=bool), thresholds, 3)
    with pytest.raises(ValueError, match="thresholds must be a 1-D float64 array"):
        stepper.advance(lagged, full, live, thresholds.astype(np.float32), 3)
    with pytest.raises(ValueError, match="thresholds must have length 2"):
        stepper.advance(lagged, full, live, np.zeros(3), 3)
    with pytest.raises(ValueError, match="max_steps must be a non-negative integer"):
        stepper.advance(lagged, full, live, thresholds, -1)
    with pytest.raises(ValueError, match="threads must be a non-negative integer"):
        stepper.advance(lagged, full, live, thresholds, 3, threads=-2)


def test_selector_routes_only_under_rust(monkeypatch, si001):
    phase = np.exp(1j * np.linspace(0.0, 1.0, 144)).reshape(12, 12)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert native_axial_stepper(phase, (12, 12), AREA, 144.0) is None
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    stepper = native_axial_stepper(phase, (12, 12), AREA, 144.0)
    assert isinstance(stepper, _native.AxialStepper)
    _, lagged, full = _inputs((12, 12), 2, seed=17)
    actual, steps, norms = native_axial_advance(
        stepper, lagged, full, np.ones(2, dtype=bool), np.zeros(2), 3
    )
    assert steps == 3
    assert actual.shape == lagged.shape and norms.shape == (2,)
    # `_run_cpu` builds exactly one stepper per call under rust, none under numba.
    dissipator = axial_dissipator(si001, 1e6, (1, 1), (12, 12))
    solver = AxialMCWF(dissipator, 1e6, si001.on_grid((1, 1), (12, 12)))
    entry = states.gaussian(waist_ang=0.6)
    for backend, expected_calls in (("numba", 0), ("rust", 1)):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        native = Mock(wraps=_native.AxialStepper)
        monkeypatch.setattr(_native, "AxialStepper", native)
        result = solver.run(entry, [100.0], 4, seed=5, step_ang=10.0)
        assert native.call_count == expected_calls
        assert result.histories == 4


@pytest.mark.parametrize("mechanisms", [(), ("tds", "electronic")], ids=["no-jumps", "with-jumps"])
def test_full_run_parity_between_backends(monkeypatch, si001, mechanisms):
    """A full small `AxialMCWF.run` on both backends.

    Compared: event counts per mechanism, sink depths, per-record jump
    history, surviving fraction and the observable ensemble means. With no
    jumps (empty mechanisms: unitary propagation) and whenever no norm draw
    lands within FFT rounding of a threshold, the event sequence is identical
    and everything except the observables matches exactly; the observables
    then agree to OBS_RTOL in relative L2. If a draw does land within rounding
    of a threshold the sequences may diverge, and the counts then agree
    statistically (6 binomial standard errors), as the bounded class allows.
    """
    dissipator = axial_dissipator(si001, 1e6, (1, 1), (12, 12), mechanisms=mechanisms)
    solver = AxialMCWF(dissipator, 1e6, si001.on_grid((1, 1), (12, 12)))
    entry = states.gaussian(waist_ang=0.6)
    depths = [200.0, 600.0]
    histories = 24
    results = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        results[backend] = solver.run(
            entry, depths, histories, seed=11, step_ang=10.0, batch_size=histories
        )
    reference, native = results["numba"], results["rust"]
    assert reference.histories == native.histories == histories
    np.testing.assert_array_equal(reference.depths_ang, native.depths_ang)
    if not mechanisms:
        assert reference.jumps == native.jumps == {"tds": 0, "sink": 0, "electronic": 0}
        assert reference.sink_depths_ang.size == native.sink_depths_ang.size == 0
    same_events = reference.jumps == native.jumps and np.array_equal(
        reference.sink_depths_ang, native.sink_depths_ang
    )
    if same_events:
        for kind in reference.jump_history:
            np.testing.assert_array_equal(reference.jump_history[kind], native.jump_history[kind])
        np.testing.assert_array_equal(reference.surviving, native.surviving)
    else:
        for kind in reference.jumps:
            count = reference.jumps[kind]
            sigma = np.sqrt(max(count * (histories - count), histories) / histories**3) * histories
            assert abs(reference.jumps[kind] - native.jumps[kind]) <= 6.0 * sigma + 1.0
        for index in range(len(depths)):
            p = reference.surviving[index]
            sigma = (
                np.sqrt(p * (1.0 - p) / histories) if 0.0 < p < 1.0 else 1.0 / np.sqrt(histories)
            )
            assert abs(reference.surviving[index] - native.surviving[index]) <= 6.0 * sigma + 1e-12
    error = _rel_l2(native.observables, reference.observables)
    print(f"mechanisms={mechanisms}: same events={same_events}, observables rel L2 {error:.3e}")
    if same_events:
        assert error <= OBS_RTOL
    else:
        # Ensemble means of |phi|^2 (each entry at most 1 / area) over
        # `histories` trajectories: 6 standard errors plus a rounding floor.
        area = dissipator.grid.cell_area_ang2
        atol = 6.0 / (2.0 * area * np.sqrt(histories)) + 1e-12
        assert np.max(np.abs(native.observables - reference.observables)) <= atol
