"""CUDA facet navigation against the exact grooved CPU core."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from pyrite.montecarlo.groove import _first_surface_event_scalar_numba, blazed_groove_spec
from pyrite.montecarlo.transport import _simulate_trajectories, batching, continuation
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
    np.testing.assert_allclose(cp.asnumpy(result), expected, rtol=1e-12, atol=1e-12 * spacing)


def _grooved(config, **kwargs):
    defaults = _SIM_KW | _tilt_kw() | {
        "groove": SPEC, "radiative_model": "uncoupled", "transport_core": "cuda"
    }  # fmt: skip
    return _simulate_trajectories(**(defaults | kwargs), per_electron_config=config)


@pytest.mark.parametrize("energy_model,straggling", [("frozen", False), ("midpoint", True)])
def test_grooved_first_material_row_matches_cpu(energy_model, straggling):
    options = dict(energy_model=energy_model, straggling=straggling)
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
    kw = dict(Ne=80, crystal_width_mm=0.03, crystal_height_mm=0.03)
    reference = _grooved(REFERENCE, **kw)
    assert reference["vacuum_elec_id"].size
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


def test_grooved_monolithic_and_specialized_match(monkeypatch):
    from pyrite.montecarlo.transport import _jit_launch

    reference = _grooved(REFERENCE, Ne=80)
    monkeypatch.setattr(_jit_launch, "_SPECIALIZE_TRANSPORT_KERNEL", False)
    _assert_identical(reference, _grooved(REFERENCE, Ne=80))
