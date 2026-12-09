"""Prepared incident-blended BremsLib coefficients on the P0 kernel (#1890).

C_j = (1-g) L_j + g U_j once per row, then one lerp (``node``) or one
intercept-slope product (``slope``) per ordinary reduced-energy cell. Rounding
differs from the two-lerp-then-blend reference; support must not.
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_trial
from tests.montecarlo.spectrum.test_brem_fp64_fused_1566 import _call, _staged_table

_MODES = ("node", "slope")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(p0_control=True, p0_coefficients="tip"), "coefficients must be"),
        (dict(p0_coefficients="node"), "require an enabled P0 trial"),
    ],
)
def test_trial_rejects_invalid_coefficients(kwargs, message):
    with pytest.raises(ValueError, match=message), fp64_fused_trial(**kwargs):
        pass


def test_production_auto_uses_slope_coefficients(monkeypatch):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _production_stats

    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    assert _production_stats()["p0_coefficients"] == "slope"
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "fp64")
    assert _production_stats()["p0_coefficients"] == ""


def _extreme(cp, table, rng):
    """Forward-peaked, highly unequal (1e-12..1e6) and exact-zero node values."""
    ddcs = cp.asnumpy(table.scaled_ddcs_mb_sr).copy()  # (incident, angle, node)
    theta = np.linspace(0, np.pi, ddcs.shape[1])
    ddcs *= np.exp(-20.0 * theta)[None, :, None]  # forward-peaked DDCS
    ddcs[:, :, 1::2] *= 10.0 ** rng.uniform(-12, 6, ddcs[:, :, 1::2].shape)
    ddcs[:, :, 5] = 0.0  # exact interior zero in both incident rows
    ddcs[1, :, 9] = 0.0  # zero in one incident row only
    return replace(table, scaled_ddcs_mb_sr=cp.asarray(ddcs))


def _knot_grid(nominal, tm):
    """Photon nodes on and one ULP either side of each reduced-energy knot."""
    knots = np.asarray(nominal)[1:] * tm
    near = np.r_[knots, np.nextafter(knots, 0), np.nextafter(knots, np.inf)]
    return np.unique(np.r_[np.geomspace(10, 120000, 47), near[near > 0]])


def _rows(cp, rng, count=192):
    t = cp.asarray(np.r_[10.0, 10.0, rng.uniform(1, 100, count)])
    return (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
    )


def _run(cp, table, rows, grid, flags):
    mu = cp.asarray(np.random.default_rng(7).uniform(0, 0.002, (2, grid.size)))
    photons = (grid, mu[0], list(mu))
    q = cp.where(cp.arange(grid.size) % 5 == 0, 0.0, grid)
    ids = cp.arange(rows[0].size) % 2
    with fp64_fused_trial(min_cells=0, row_tile=64, node_split=2, **flags) as stats:
        spec = _call(cp, rows, photons, {"C": table}, plasma=30.0)
        band = _call(cp, rows, photons, {"C": table}, band=q, plasma=30.0, row_ids=lambda: ids)
    return (cp.asnumpy(spec), cp.asnumpy(band)), stats


def _max_relative(expected, actual):
    nonzero = expected != 0
    return float(np.max(np.abs(actual - expected)[nonzero] / np.abs(expected[nonzero])))


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("attenuation", [False, True])
def test_gpu_coefficients_match_all_fp64_route(mode, attenuation, cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(1890)
    table = _staged_table(cp, rng)
    rows = _rows(cp, rng)
    grid = cp.asarray(_knot_grid(cp.asnumpy(table.nominal_reduced_energy), 1e4))
    base = {"p0_attenuation": True, "p0_depth_limit": 32} if attenuation else {"p0_control": True}
    reference, _ = _run(cp, table, rows, grid, base)
    result, stats = _run(cp, table, rows, grid, {**base, "p0_coefficients": mode})
    replay, _ = _run(cp, table, rows, grid, {**base, "p0_coefficients": mode})
    assert stats["p0_launches"] > 0
    assert stats["p0_baseline_tiles"] == 0
    assert all(key.endswith(":" + mode) for key in stats["p0_kernel_variants"])
    for expected, actual, again in zip(reference, result, replay, strict=True):
        np.testing.assert_array_equal(actual, again)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        assert _max_relative(expected, actual) <= 1e-12


@pytest.mark.parametrize("mode", _MODES)
def test_gpu_coefficients_extreme_nodes_keep_support_and_sign(mode, cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(18901)
    table = _extreme(cp, _staged_table(cp, rng), rng)
    rows = _rows(cp, rng)
    grid = cp.asarray(_knot_grid(cp.asnumpy(table.nominal_reduced_energy), 1e4))
    reference, _ = _run(cp, table, rows, grid, {"p0_control": True})
    result, _ = _run(cp, table, rows, grid, {"p0_control": True, "p0_coefficients": mode})
    for expected, actual in zip(reference, result, strict=True):
        assert np.all(actual >= 0) and np.all(np.isfinite(actual))
        np.testing.assert_array_equal(actual == 0, expected == 0)
        # Sums of nonnegative cells: rounding stays bounded by the peak.
        assert np.max(np.abs(actual - expected)) <= 1e-13 * np.max(expected)


@pytest.mark.parametrize("mode", _MODES)
def test_gpu_prepare_coefficients_layout(mode, cupy_dispatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _prepare_coefficients

    cp = cupy_dispatch
    rng = np.random.default_rng(3)
    n, nr = 37, 18
    lower = rng.uniform(0, 5, (n, nr))
    upper = rng.uniform(0, 5, (n, nr))
    lower[0, 3] = upper[0, 3] = 0.0
    g = rng.uniform(0, 1, n)
    g[:2] = (0.0, 1.0)
    inv_dx = np.full(nr - 1, 17.0)
    state = SimpleNamespace(
        lower_values=cp.asarray(lower),
        upper_values=cp.asarray(upper),
        energy_fraction=cp.asarray(g),
    )
    coeff, slope = _prepare_coefficients(cp, state, cp.asarray(inv_dx), {"p0_coefficients": mode})
    assert (slope is coeff) == (mode == "node")
    coeff, slope = cp.asnumpy(coeff), cp.asnumpy(slope)
    blended = lower + g[:, None] * (upper - lower)  # unfused; the kernel may contract
    ordinary = nr - 2 if mode == "slope" else nr - 1
    prepared = coeff[: ordinary * n].reshape(ordinary, n)
    np.testing.assert_allclose(prepared, blended[:, :ordinary].T, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(prepared[:, 0], lower[0, :ordinary])  # g = 0 is exact
    assert prepared[3, 0] == 0.0  # exact zero survives the blend
    tail = coeff[ordinary * n :].reshape(4, n)
    expected_tail = np.stack([lower[:, -2], lower[:, -1], upper[:, -2], upper[:, -1]])
    np.testing.assert_array_equal(tail, expected_tail)
    if mode == "slope":
        expected = np.diff(blended[:, : nr - 1], axis=1).T * 17.0
        np.testing.assert_allclose(slope.reshape(nr - 2, n), expected, rtol=0, atol=1e-12)
