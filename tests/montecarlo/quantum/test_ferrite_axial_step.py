"""Installed-wheel checks for the opt-in axial MCWF depth step."""

import numpy as np
import pytest

from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import (
    AxialEnergyMCWFOptions,
    IncidentEnergyEnsemble,
    axial_energy_mcwf,
)
from pyrite.montecarlo.channeling import axial_mcwf as mc
from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
from pyrite.montecarlo.channeling.axial_propagation import AxialPropagationConfig
from pyrite.montecarlo.channeling.states import gaussian


@pytest.fixture
def ferrite_step():
    return pytest.importorskip("_pyrite_ferrite").QuantumAxialStep


@pytest.fixture
def ferrite_opt_in(ferrite_step, monkeypatch):
    def prepare(phase):
        workspace = ferrite_step(phase)

        def advance(lagged, full):
            workspace.step(lagged, full)
            return lagged

        return advance

    def enable():
        monkeypatch.setattr(mc, "_prepare_cpu_step", prepare)

    return enable


@pytest.mark.parametrize("shape", [(1, 1), (4, 7), (7, 4), (8, 8)])
def test_prepared_axial_step_matches_numpy_and_preserves_norm(ferrite_step, shape):
    rng = np.random.default_rng(17)
    full = np.exp(1j * rng.normal(size=(3, *shape)))
    phase = np.exp(1j * rng.normal(size=shape))
    lagged = rng.normal(size=full.shape) + 1j * rng.normal(size=full.shape)
    expected = lagged.copy()
    norm = np.linalg.norm(lagged, axis=(1, 2))
    workspace = ferrite_step(phase)
    for _ in range(5):
        expected = np.fft.fft2(phase * np.fft.ifft2(expected * full))
        workspace.step(lagged, full)
    np.testing.assert_allclose(lagged, expected, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(np.linalg.norm(lagged, axis=(1, 2)), norm, rtol=3e-14)
    assert workspace.buffer_bytes >= 2 * phase.nbytes


def test_prepared_axial_step_refuses_wrong_shape_and_layout(ferrite_step):
    phase = np.ones((3, 4), dtype=complex)
    lagged = np.ones((2, 3, 4), dtype=complex)
    with pytest.raises(ValueError, match="prepared grid"):
        ferrite_step(phase).step(lagged, lagged.copy().reshape(2, 4, 3))
    with pytest.raises(ValueError, match="C-contiguous"):
        ferrite_step(phase).step(lagged, lagged[:, :, ::-1].copy(order="F"))
    np.testing.assert_array_equal(lagged, 1.0)


def test_axial_step_matches_cpu_jump_history_and_exit_spectrum(ferrite_opt_in, monkeypatch):
    crystal = axial_profile("silicon", (0, 0, 1), 293.15)
    shape = (16, 16)
    solver = mc.AxialMCWF(
        axial_dissipator(crystal, 1e6, (1, 1), shape), 1e6, crystal.on_grid((1, 1), shape)
    )

    def observe(state, tilt):
        return np.abs(np.fft.fft2(state)) ** 2 * (solver.grid.cell_area_ang2 / np.prod(shape))

    def run():
        return solver.run(
            gaussian(waist_ang=0.25),
            (0.0, 500.0, 1000.0),
            12,
            seed=17,
            step_ang=10.0,
            batch_size=8,
            observable=observe,
        )

    streams = []
    original_rng = mc._rng

    def traced_rng(seed, electron):
        rng = original_rng(seed, electron)
        streams.append(rng)
        return rng

    monkeypatch.setattr(mc, "_rng", traced_rng)
    base = run()
    base_streams = streams[:]
    streams.clear()
    ferrite_opt_in()
    trial = run()
    for expected, actual in zip(base_streams, streams, strict=True):
        np.testing.assert_array_equal(
            expected.bit_generator.random_raw(8), actual.bit_generator.random_raw(8)
        )
    assert sum(base.jumps.values()) > 0
    assert trial.jumps == base.jumps
    np.testing.assert_array_equal(trial.surviving, base.surviving)
    np.testing.assert_array_equal(trial.sink_depths_ang, base.sink_depths_ang)
    for kind, hist in trial.jump_history.items():
        np.testing.assert_array_equal(hist, base.jump_history[kind])
    np.testing.assert_allclose(trial.observables, base.observables, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(trial.observables.sum(axis=(1, 2)), trial.surviving, atol=3e-14)


def test_axial_energy_checkpoint_resumes_in_same_native_mode(ferrite_opt_in):
    ferrite_opt_in()
    beam = IncidentEnergyEnsemble(1e6, energy_nodes_eV=(990000.0, 1010000.0), node_weights=(1, 1))
    config = AxialPropagationConfig(
        mode="mcwf",
        kinetic_energy_eV=1e6,
        shape=(8, 8),
        depths_ang=(0.0, 50.0, 100.0),
        step_ang=10.0,
    )
    energies = np.tile(beam.energy_nodes_eV, 3)
    saved = []
    settings = dict(histories=6, seed=17)
    common = dict(electron_energies_eV=energies, coherence_pairs=[(0, 1)])
    complete = axial_energy_mcwf(
        beam,
        config,
        options=AxialEnergyMCWFOptions(**settings, chunk_size=2, checkpoint_every=2),
        checkpoint_callback=saved.append,
        **common,
    )
    replayed = axial_energy_mcwf(
        beam,
        config,
        options=AxialEnergyMCWFOptions(**settings, chunk_size=3, max_cached_solvers=1),
        resume_from=saved[0],
        **common,
    )
    assert saved[0].processed_histories == 2
    assert replayed.jumps == complete.jumps
    for field in (
        "density_by_bin_per_ang2",
        "coherence_per_ang2",
        "surviving_by_bin",
        "bin_counts",
    ):
        np.testing.assert_array_equal(getattr(replayed, field), getattr(complete, field))
