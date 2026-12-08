"""CUDA facet navigation against the exact grooved CPU core."""

import numpy as np
import pytest

from pyrite.montecarlo.groove import _first_surface_event_scalar_numba, blazed_groove_spec
from tests.montecarlo.transport.test_transport_continuation_cuda import _HAS_CUDA


@pytest.mark.hardware
@pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device")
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
