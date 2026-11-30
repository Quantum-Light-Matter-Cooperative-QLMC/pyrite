"""FP64 GPU fusion: covered cells, affine escape, and refusal semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    fp64_fused_trial,
    try_fp64_spectrum,
)


def _call(xp, rows, photons, staged, *, band=None, covered=True, plasma=0.0):
    return try_fp64_spectrum(
        [("C", 0.1)], staged, {"C": covered}, rows=rows, photons=photons,
        options=("bremslib", plasma, band, None, 2, None), xp=xp,
    )  # fmt: skip


def test_disabled_and_cpu_refusal():
    rows = (np.ones(2),) * 5
    photons = (np.ones(2), np.ones(2), [])
    assert _call(np, rows, photons, {}) is None
    with fp64_fused_trial() as stats:
        assert _call(np, rows, photons, {}) is None
    assert stats["launches"] == 0
    assert stats["refusals"] == {"backend_or_precision": 1}


@pytest.mark.parametrize("plasma", [0.0, 30.0])
@pytest.mark.parametrize("layer_count", [1, 2])
def test_gpu_spectrum_matches_portable(plasma, layer_count):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("GPU required")
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        _StagedBremsLib,
        bremslib_segment_state,
        evaluate_bremslib,
    )
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    rng = np.random.default_rng(1566)
    nominal = cp.linspace(0, 1, 18)
    table = _StagedBremsLib(
        table=SimpleNamespace(
            atomic_number=6, minimum_incident_energy_keV=1.0, maximum_incident_energy_keV=100.0
        ),
        log_incident_energy=cp.log(cp.array([1.0, 10.0, 100.0])),
        inner_reduced_energy=nominal[1:-1],
        nominal_reduced_energy=nominal,
        top_reduced_energy=cp.array([0.99, 0.995, 0.999]),
        scaled_sdcs_mb=cp.ones((3, 18)),
        theta_rad=cp.linspace(0, np.pi, 9),
        scaled_ddcs_mb_sr=cp.asarray(rng.uniform(0.1, 5, (3, 9, 18))),
        array_module=cp,
    )
    t = cp.asarray(rng.uniform(1, 100, 517))
    length = cp.asarray(rng.uniform(0, 1000, t.size))
    cosine = cp.asarray(rng.uniform(-1, 1, t.size))
    start = cp.asarray(rng.uniform(0, 1000, (t.size, layer_count)))
    end = cp.asarray(rng.uniform(0, 1000, (t.size, layer_count)))
    grid = cp.geomspace(10, 120000, 41)
    mu = cp.asarray(rng.uniform(0, 0.01, (layer_count, grid.size)))
    state = bremslib_segment_state(table, t, cosine)
    density = evaluate_bremslib(table, state, grid)
    if plasma:
        scale = (1.0 + t[:, None] * 1000 / 510998.95) * plasma
        density = density * cp.square(grid[None, :] / cp.hypot(grid[None, :], scale))
    transmission = mean_transmission(start @ mu, end @ mu, xp=cp)
    expected = ((0.1 * 1e24 * length * 1e-8) @ (density * transmission)) / 2
    rows = (t, length, cosine, start, end)
    photons = (grid, mu[0], list(mu) if layer_count > 1 else [])
    with fp64_fused_trial(row_tile=128) as stats:
        got = _call(cp, rows, photons, {"C": table}, plasma=plasma)
        assert _call(cp, rows, photons, {"C": table}, covered=False) is None
        assert _call(cp, rows, photons, {"C": table}, band=grid) is None
    assert stats["launches"] == 5
    assert stats["scored_rows"] == 517
    assert stats["refusals"] == {"uncovered": 1, "unsupported_estimator": 1}
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(expected), rtol=2e-12, atol=0)
