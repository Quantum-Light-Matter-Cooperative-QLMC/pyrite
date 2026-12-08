"""CUDA facet navigation against the exact grooved CPU core."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from pyrite.montecarlo.groove import _first_surface_event_scalar_numba, blazed_groove_spec
from pyrite.montecarlo.runner.block_transport import transport_electron_blocks
from pyrite.montecarlo.runner.step_budget import retry_step_budget
from pyrite.montecarlo.transport import _simulate_trajectories, batching, continuation
from tests.montecarlo.runner.test_block_transport import _grooved_kw
from tests.montecarlo.transport.test_groove import _SIM_KW, SPEC, _tilt_kw
from tests.montecarlo.transport.test_transport_continuation_cuda import (
    _HAS_CUDA,
    REFERENCE,
    _assert_identical,
    _continued,
)

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device"),
    pytest.mark.usefixtures("fp64_transport"),
]


@pytest.mark.parametrize("spacing,tilt", [(2000.0, 45.0), (5000.0, 30.0), (10000.0, 60.0)])
def test_facet_search_matches_cpu(spacing, tilt):
    import cupy as cp

    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_device import I32_THREE, _first_surface_event

    @jit.rawkernel()
    def search(rays, result, spacing, depth, st, ct):
        i = jit.grid(1)
        if i < rays.shape[0]:
            for transition in range(I32_THREE):
                result[i, transition] = _first_surface_event(
                    rays[i, 0], rays[i, 1], rays[i, 2], rays[i, 3],
                    spacing, depth, st, ct, transition,
                )  # fmt: skip

    spec = blazed_groove_spec(spacing, np.pi / 2, np.deg2rad(tilt), np.pi)
    angle = spec.tilt_polar_rad
    geometry = tuple(map(np.float64, (spacing, spec.depth_ang, np.sin(angle), np.cos(angle))))
    _, depth, st, ct = geometry
    rng = np.random.default_rng(973)
    azimuth = rng.uniform(-np.pi, np.pi, 1024)
    rays = np.column_stack(
        (
            rng.uniform(-32.0 * spacing, 32.0 * spacing, len(azimuth)),
            rng.uniform(-depth, 2.0 * depth, len(azimuth)),
            np.cos(azimuth),
            np.sin(azimuth),
        )
    )
    grazing = [
        (phase * spacing, height * depth, dx, dz)
        for phase in (-2.0, -0.5, 0.0, 0.5, 2.0)
        for height in (0.0, 0.5, 1.0)
        for dx, dz in ((1.0, 0.0), (-1.0, 0.0), (st, ct), (ct, -st))
    ]
    rays = np.vstack((rays, grazing))
    if tilt == 45.0:
        # At 45 degrees the ordinates of the two facets are x and spacing-x.
        rays = np.vstack((rays, (0.25 * spacing, 0.375 * spacing, 1.0, 0.0)))
    expected = np.array(
        [
            [_first_surface_event_scalar_numba(*ray, *geometry, code) for code in range(3)]
            for ray in rays
        ]
    )
    result = cp.empty(expected.shape, dtype=expected.dtype)
    threads = 128
    search(
        ((len(rays) + threads - 1) // threads,), (threads,), (cp.asarray(rays), result, *geometry)
    )
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * spacing)
    if tilt == 45.0:
        np.testing.assert_allclose(
            actual[-1], spacing * np.array([0.125, 0.125, 0.375]), rtol=1e-12
        )


def _grooved(config, **kwargs):
    defaults = _SIM_KW | _tilt_kw() | {
        "groove": SPEC, "radiative_model": "uncoupled", "transport_core": "cuda"
    }  # fmt: skip
    return _simulate_trajectories(**(defaults | kwargs), per_electron_config=config)


@pytest.mark.parametrize("energy_model,straggling", [("frozen", False), ("midpoint", True)])
@pytest.mark.parametrize("elastic_model", ["sr", "mott", "elsepa"])
def test_grooved_first_material_row_matches_cpu(energy_model, straggling, elastic_model):
    options = dict(
        energy_model=energy_model,
        straggling=straggling,
        elastic_model=elastic_model,
        crystal_width_mm=0.03,
        crystal_height_mm=0.03,
    )
    cpu = _grooved(REFERENCE, transport_core="per-electron", **options)
    gpu = _grooved(REFERENCE, **options)
    ids_cpu, first_cpu = np.unique(cpu["elec_id"], return_index=True)
    ids_gpu, first_gpu = np.unique(gpu["elec_id"], return_index=True)
    np.testing.assert_array_equal(ids_cpu, ids_gpu)
    for column in ("E_keV", "L_ang", "r_mid", "t_ang", "v_hat"):
        np.testing.assert_allclose(
            gpu[column][first_gpu],
            cpu[column][first_cpu],
            rtol=2e-12,
            atol=2e-12,
            err_msg=column,
        )


def test_grooved_cuda_schedules_match_across_refills_and_replay(monkeypatch):
    kw = _grooved_kw() | dict(
        transport_core="cuda", Ne=80, crystal_width_mm=0.03, crystal_height_mm=0.03
    )
    reference = _grooved(REFERENCE, **kw)
    assert np.bincount(reference["vacuum_elec_id"]).max() > 1
    replayed = _grooved(replace(REFERENCE, seg_capacity=1, max_batch=9), **kw)
    _assert_identical(reference, replayed)
    order = np.random.default_rng(973).permutation(kw["Ne"]).astype(np.int32)
    monkeypatch.setattr(
        batching,
        "_drive_continuation_rounds",
        partial(continuation._drive_continuation_rounds, history_order=order),
    )
    for quantum, lanes in ((1, 23), (71, 13)):
        continued = _grooved(_continued(quantum, lanes), **kw)
        _assert_identical(reference, continued)


def test_grooved_cuda_blocks_join_material_and_vacuum_rows(monkeypatch):
    from pyrite._backend import select_cupy_backend
    from pyrite.montecarlo.runner import block_transport

    backend = select_cupy_backend()
    monkeypatch.setattr(block_transport, "BACKEND", backend)
    kw = _grooved_kw() | {"transport_core": "cuda"}
    count = 40
    config = _continued(64, 13)
    reference = _grooved(config, Ne=count, **kw)
    assert reference["vacuum_elec_id"].size

    def simulate_block(start, stop):
        return _grooved(
            config,
            Ne=stop - start,
            _electron_start=start,
            _energy_range_keV=(5.0, kw["E0_keV"]),
            keep_segments_on_device=True,
            **kw,
        )

    joined = transport_electron_blocks(simulate_block, count, 7, seed=kw["seed"], bunch={})
    assert isinstance(joined["electron_id"], backend.xp.ndarray)
    assert isinstance(joined["vacuum_elec_id"], np.ndarray)
    _assert_identical(reference, joined)


@pytest.mark.parametrize("config", [REFERENCE, _continued(1, 1)])
@pytest.mark.parametrize(
    "scale,max_steps,error",
    [
        (1.0, 1, "grooved surface event limit exhausted"),
        (1e-11, 100, "repeated zero-length grooved surface events"),
    ],
)
def test_grooved_cuda_surface_errors_match_cpu(config, scale, max_steps, error, monkeypatch):
    from pyrite.montecarlo.transport import host_pass

    original = host_pass.initial_beam_positions
    position = np.array([3000.0, 0.0, 8000.0]) * scale

    def placed_entry(*args, **kwargs):
        pos, slopes, record = original(*args, **kwargs)
        pos[:] = position
        return pos, slopes, record

    monkeypatch.setattr(host_pass, "initial_beam_positions", placed_entry)
    direction = np.array([1.0, 0.0, 0.02])
    direction /= np.linalg.norm(direction)
    groove = replace(SPEC, spacing_ang=SPEC.spacing_ang * scale, depth_ang=SPEC.depth_ang * scale)
    kw = dict(
        groove=groove, Ne=1, thickness_ang=1.0e7, beam_dir=direction,
        n_atoms_per_ang3=1e-12, max_steps=max_steps,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match=error):
        _grooved(REFERENCE, transport_core="per-electron", **kw)
    with pytest.raises(RuntimeError, match=error):
        _grooved(config, **kw)


@pytest.mark.slow
@pytest.mark.parametrize("elastic_model", ["sr", "mott", "elsepa"])
@pytest.mark.parametrize("energy_model,straggling", [("frozen", False), ("midpoint", True)])
def test_grooved_cpu_cuda_ensemble_agreement(elastic_model, energy_model, straggling):
    def observables(rows):
        return np.array([
            rows["n_backscattered"] / rows["Ne"],
            rows["n_transmitted"] / rows["Ne"],
            rows["n_side_exited"] / rows["Ne"],
            rows["vacuum_elec_id"].size / rows["Ne"],
            rows["L_ang"].sum() / rows["Ne"],
            np.average(rows["r_mid"][:, 2], weights=rows["L_ang"]),
            np.average(rows["E_keV"], weights=rows["L_ang"]),
        ])  # fmt: skip

    kw = _grooved_kw() | dict(
        Ne=256, elastic_model=elastic_model, energy_model=energy_model, straggling=straggling,
        crystal_width_mm=0.003, crystal_height_mm=0.003,
    )  # fmt: skip
    differences, reference = [], []
    for seed in range(973, 981):
        cpu = observables(_grooved(REFERENCE, **(kw | {"seed": seed})))
        gpu = observables(_grooved(REFERENCE, **(kw | {"seed": seed, "transport_core": "cuda"})))
        reference.append(cpu)
        differences.append(gpu - cpu)
    differences = np.asarray(differences)
    # The seeds are paired because both cores address the same per-history
    # streams. A near-zero paired variance leaves only a rounding allowance.
    stderr = differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
    rounding = 2e-12 * np.maximum(1.0, np.abs(np.mean(reference, axis=0)))
    assert np.all(np.abs(differences.mean(axis=0)) <= 4.0 * stderr + rounding)


@pytest.mark.parametrize("config", [REFERENCE, _continued(7, 4)])
def test_grooved_cuda_step_budget_retry_matches_full_history(config, monkeypatch):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "4")
    tiny = replace(SPEC, spacing_ang=2.0, depth_ang=2.0 * SPEC.depth_ang / SPEC.spacing_ang)
    options = dict(Ne=8, groove=tiny, thickness_ang=5e4)
    attempts = []

    def run(max_steps):
        attempts.append(max_steps)
        return _grooved(config, max_steps=max_steps, **options)

    retried = retry_step_budget(run)
    assert attempts[0] == 4 and len(attempts) > 1
    _assert_identical(_grooved(REFERENCE, **options), retried)


def test_grooved_monolithic_and_specialized_match(monkeypatch):
    from pyrite.montecarlo.transport import _jit_launch

    reference = _grooved(REFERENCE, Ne=80)
    monkeypatch.setattr(_jit_launch, "_SPECIALIZE_TRANSPORT_KERNEL", False)
    _assert_identical(reference, _grooved(REFERENCE, Ne=80))
