"""Bounded parity for the four axial TDS jump kernels and the seeded CPU sampler."""

from functools import cache

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import _native_axial_dissipator, states
from pyrite.montecarlo.channeling.axial_dissipator import AxialDissipator, axial_dissipator
from pyrite.montecarlo.channeling.axial_mcwf import _SHELL_EDGES, AxialMCWF

ENERGY = 5e6


@cache
def _profile(axis):
    return axial_profile("silicon", axis)


def _dissipator(monkeypatch, axis=(0, 0, 1), cells=(1, 1), shape=(32, 32), energy=ENERGY):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    return axial_dissipator(_profile(axis), energy, cells, shape, mechanisms=("tds",))


def _relative_error(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    return np.linalg.norm((actual - expected).ravel()) / np.linalg.norm(expected.ravel())


def _displacements(edges):
    rng = np.random.default_rng(284)
    # Sample throughout each shell, including both radial boundaries.
    radius = rng.uniform(edges[:-1, None], edges[1:, None], (edges.size - 1, 512))
    radius[:, 0] = edges[:-1]
    radius[:, -1] = edges[1:]
    angle = rng.uniform(0.0, 2.0 * np.pi, radius.shape)
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)


@pytest.mark.parametrize(
    ("axis", "cells", "shape"),
    [((0, 0, 1), (1, 1), (32, 32)), ((0, 1, 1), (2, 1), (15, 11))],
    ids=["production", "multi-string-odd-rectangular"],
)
def test_kernel_parity(monkeypatch, axis, cells, shape):
    d = _dissipator(monkeypatch, axis, cells, shape)
    if cells != (1, 1):
        assert len(d.tds_sources) > 1
    for source in sorted({0, len(d.tds_sources) - 1}):
        string = d.tds_sources[source]
        entry = states.gaussian(waist_ang=0.6, center_ang=string.position_ang)
        density = np.abs(d.grid.sample(entry)) ** 2
        edges = np.sqrt(string.displacement_ang2) * _SHELL_EDGES
        samples = _displacements(edges)
        proposals = samples[:, :4].reshape(-1, 2)
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        expected = d.tds_weight_spectrum(source, density)
        weights = d.tds_weight(expected, proposals)
        envelope = d.tds_weight_envelope(expected, edges)
        phases = d.tds_phase(source, proposals)
        random_weights = d.tds_weight(expected, samples.reshape(-1, 2)).reshape(samples.shape[:2])

        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        coefficients = d.tds_weight_spectrum(source, density)
        native_envelope = d.tds_weight_envelope(expected, edges)
        native_phases = d.tds_phase(source, proposals)
        # FFT cancellation in the spectrum and phase and summation order in
        # the trigonometric polynomial affect roundoff. Use relative L2 bounds.
        for name, actual, reference, bound in (
            ("spectrum", coefficients, expected, 1e-14),
            ("weight", d.tds_weight(expected, proposals), weights, 2e-14),
            ("phase", native_phases, phases, 1e-14),
        ):
            error = _relative_error(actual, reference)
            print(f"{shape} source={source} {name} relative L2={error:.9e}")
            assert error <= bound
        np.testing.assert_array_equal(d.tds_phase(source, proposals[0]), native_phases[0])
        assert d.tds_phase(source, np.empty((0, 2))).shape == (0, *shape)
        # Bound each annulus relative to its own envelope. Include the full
        # spectrum -> envelope path when checking the rejection majorant.
        error = np.max(np.abs(native_envelope - envelope) / envelope)
        print(f"{shape} source={source} envelope max relative={error:.9e}")
        np.testing.assert_allclose(native_envelope, envelope, rtol=1e-12, atol=0.0)
        majorant = d.tds_weight_envelope(coefficients, edges)
        assert np.all(random_weights <= majorant[:, None])


def test_weight_of_distant_string_under_cancellation(monkeypatch):
    d = _dissipator(monkeypatch, axis=(0, 1, 1), cells=(2, 1), shape=(15, 11))
    density = np.abs(d.grid.sample(states.gaussian(waist_ang=0.6))) ** 2
    source = len(d.tds_sources) - 1
    coefficients = d.tds_weight_spectrum(source, density)
    edges = np.sqrt(d.tds_sources[source].displacement_ang2) * _SHELL_EDGES
    offsets = _displacements(edges)[:, :4].reshape(-1, 2)
    phases = d.tds_phase(source, offsets)
    direct = np.sum(density * phases**2, axis=(1, 2)) * d.grid.cell_area_ang2
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = d.tds_weight(coefficients, offsets)
    # The trigonometric sum cancels for a distant string. Bound the absolute
    # error versus the direct real-space integral by the Fourier L1 scale.
    error = np.max(np.abs(actual - direct)) / np.sum(np.abs(coefficients))
    print(f"distant string weight max error / Fourier L1={error:.9e}")
    assert error <= 2e-14


def test_selector_reads_at_call_time(monkeypatch):
    d = _dissipator(monkeypatch, shape=(6, 5))
    density = np.ones(d.grid.shape)
    native_grid = _native.QuantumAxialTdsJump(d.grid.shape, d.grid.extent_ang)

    calls = []

    class Recorder:
        def __getattr__(self, name):
            def record(*args, **kwargs):
                calls.append(name)
                return getattr(native_grid, name)(*args, **kwargs)

            return record

    monkeypatch.setattr(_native_axial_dissipator, "_tds_jump_grid", lambda _: Recorder())
    offsets, edges = [0.1, 0.0], [0.0, 0.1, 0.5]

    def evaluate():
        coefficients = d.tds_weight_spectrum(0, density)
        return (
            d.tds_weight(coefficients, offsets),
            d.tds_weight_envelope(coefficients, edges),
            d.tds_phase(0, offsets),
        )

    evaluate()
    assert not calls
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    evaluate()
    assert calls == ["tds_weight_spectrum", "tds_weight", "tds_weight_envelope", "tds_phase"]
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "bad")
    coefficients = np.zeros((12, 10), dtype=complex)
    for method, args in (
        (d.tds_weight_spectrum, (0, density)),
        (d.tds_weight, (coefficients, offsets)),
        (d.tds_weight_envelope, (coefficients, edges)),
        (d.tds_phase, (0, offsets)),
    ):
        with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND"):
            method(*args)


def test_threads_are_bit_identical(monkeypatch):
    d = _dissipator(monkeypatch)
    kernel = _native.QuantumAxialTdsJump(d.grid.shape, d.grid.extent_ang)
    source = d.tds_sources[-1]
    spectrum = d.phase_spectra[source.element].astype(np.complex128)
    phase_args = (spectrum, source.position_ang, source.displacement_ang2)
    spectrum_args = (spectrum, np.ones(d.grid.shape), *phase_args[1:])
    coefficients = kernel.tds_weight_spectrum(*spectrum_args)
    edges = np.sqrt(source.displacement_ang2) * _SHELL_EDGES
    offsets = _displacements(edges)[:, :4].reshape(-1, 2)
    for method, args in (
        (kernel.tds_weight_spectrum, spectrum_args),
        (kernel.tds_weight, (coefficients, offsets)),
        (kernel.tds_weight_envelope, (coefficients, edges)),
        (kernel.tds_phase, (*phase_args, offsets)),
    ):
        assert method(*args, threads=1).tobytes() == method(*args, threads=4).tobytes()


@pytest.mark.parametrize(
    ("method", "argument", "bad"),
    [
        ("tds_weight_spectrum", "spectrum", np.zeros((4, 4))),
        ("tds_weight_spectrum", "density", np.zeros((4, 3))),
        ("tds_weight_spectrum", "density", np.zeros((4, 4), dtype=np.float32)),
        ("tds_weight_spectrum", "position", (0.0,)),
        ("tds_weight_spectrum", "displacement", -1.0),
        ("tds_weight", "coefficients", np.zeros((8, 8))),
        ("tds_weight", "coefficients", np.zeros((8, 1), dtype=complex)),
        ("tds_weight", "offsets", np.zeros((4, 3))),
        ("tds_weight", "threads", -1),
        ("tds_weight_envelope", "edges", np.zeros((2, 1))),
        ("tds_weight_envelope", "edges", np.array([])),
        ("tds_weight_envelope", "edges", np.array([0.0, 1.0, 0.5])),
        ("tds_weight_envelope", "threads", "four"),
        ("tds_phase", "spectrum", np.zeros((5, 4), dtype=complex)),
        ("tds_phase", "offsets", np.zeros(3)),
        ("tds_phase", "offsets", np.zeros((2, 2), dtype=np.float32)),
        ("tds_phase", "displacement", np.nan),
    ],
)
def test_invalid_input_names_argument(method, argument, bad):
    kernel = _native.QuantumAxialTdsJump((4, 4), (2.5, 2.5))
    source = {
        "spectrum": np.ones((4, 4), dtype=complex),
        "position": (0.1, 0.2),
        "displacement": 0.1,
    }
    coefficients = np.ones((8, 8), dtype=complex)
    offsets = np.ones((2, 2))
    inputs = {
        "tds_weight_spectrum": dict(source, density=np.ones((4, 4))),
        "tds_weight": dict(coefficients=coefficients, offsets=offsets),
        "tds_weight_envelope": dict(coefficients=coefficients, edges=np.array([0.0, 1.0])),
        "tds_phase": dict(source, offsets=offsets),
    }[method]
    inputs[argument] = bad
    with pytest.raises(ValueError, match=argument):
        getattr(kernel, method)(**inputs)


def test_seeded_mcwf_jump_sources_and_observables(monkeypatch):
    """Compare coupled histories for a seed away from rounded decision thresholds."""
    energy = 1e6
    d = _dissipator(monkeypatch, shape=(12, 12), energy=energy)
    potential = _profile((0, 0, 1)).on_grid((1, 1), d.grid.shape)
    solver = AxialMCWF(d, energy, potential)
    entry = states.gaussian(waist_ang=0.6)
    original_spectrum = AxialDissipator.tds_weight_spectrum
    original_phase = AxialDissipator.tds_phase
    sources, accepted = [], []

    def record_source(self, source, density):
        sources.append(source)
        return original_spectrum(self, source, density)

    def record_offset(self, source, offset):
        accepted.append((source, *offset))
        return original_phase(self, source, offset)

    monkeypatch.setattr(AxialDissipator, "tds_weight_spectrum", record_source)
    monkeypatch.setattr(AxialDissipator, "tds_phase", record_offset)
    reference = solver.run(entry, [200.0, 600.0], 48, seed=11, step_ang=10.0)
    reference_sources, reference_accepted = sources.copy(), accepted.copy()
    sources.clear()
    accepted.clear()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = solver.run(entry, [200.0, 600.0], 48, seed=11, step_ang=10.0)
    # Counts, sink depths, source order and accepted draws pin the discrete
    # RNG decisions. The density means detect drift in the post-jump states.
    assert reference.jumps["tds"] == len(reference_sources) > 0
    assert reference.jumps == actual.jumps
    assert sources == reference_sources
    np.testing.assert_array_equal(accepted, reference_accepted)
    np.testing.assert_array_equal(actual.sink_depths_ang, reference.sink_depths_ang)
    np.testing.assert_array_equal(actual.surviving, reference.surviving)
    error = _relative_error(actual.observables, reference.observables)
    print(f"MCWF jumps={actual.jumps}, density means relative L2={error:.9e}")
    # Up to 60 split steps with FFTs, including the jump and renormalization.
    assert error <= 2e-13
