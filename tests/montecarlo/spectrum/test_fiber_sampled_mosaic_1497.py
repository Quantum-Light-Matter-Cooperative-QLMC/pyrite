"""Per-history sampled mosaic in the full-fiber scorer (#1497).

Validation: cxr-fiber-intensity-average
"""

import numpy as np
import pytest

from tests.montecarlo.spectrum.test_fiber_model_1480 import _model

SEEDS = 8


def _scene(electrons=64, rows=4):
    """Frozen segments (deterministic, CPU); rows per electron share its ID."""
    rng = np.random.default_rng(7)
    n = electrons * rows
    v = rng.normal(size=(n, 3)) * [0.3, 0.3, 1.0] + [0, 0, 2.0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    segments = dict(
        r_mid=np.column_stack(
            [rng.uniform(-2e4, 2e4, n), rng.uniform(-2e4, 2e4, n), rng.uniform(50, 3950, n)]
        ),
        v_hat=v,
        L_ang=rng.uniform(20, 80, n),
        E_keV=rng.uniform(25, 30, n),
        t_ang=np.zeros(n),
        t0_ang=np.zeros(n),
        elec_id=np.repeat(np.arange(electrons), rows),
        layer=np.zeros(n, dtype=np.int16),
        Ne=electrons,
        thickness_ang=4000.0,
        n_backscattered=0,
        n_missed=0,
    )
    options = dict(surface_hkl=(0, 0, 1), theta_obs_rad=np.deg2rad(60.0))
    return segments, np.linspace(1000.0, 12000.0, 600), options


def test_sampled_mosaic_matches_gauss_hermite_yield_within_statistical_error():
    """ZYH (3.5 deg): history draws vs the 5x5 Gauss-Hermite rule, same frozen scene.

    The standard error is the spread of the integrated yield over independent
    tilt seeds on the identical trajectories; the 5x5 rule's integrated yield
    agrees with 3x3 and 7x7 to 1e-5 here, far inside it.
    """
    segments, grid, options = _scene()
    domain = _model().prepare()
    fwhm = np.deg2rad(3.5)
    reference = np.asarray(
        domain.spectrum(segments, grid, mosaic_fwhm_rad=fwhm, mosaic_nodes=5, **options)
    ).sum()
    sampled = np.array(
        [
            np.asarray(
                domain.spectrum(
                    segments,
                    grid,
                    mosaic_fwhm_rad=fwhm,
                    mosaic_nodes=1,
                    mosaic_sampling="history",
                    mosaic_seed=seed,
                    **options,
                )
            ).sum()
            for seed in range(SEEDS)
        ]
    )
    stderr = sampled.std(ddof=1) / np.sqrt(SEEDS)
    assert 0 < stderr < 1e-2 * reference
    assert abs(sampled.mean() - reference) < 3.0 * stderr
    assert len(set(sampled.tolist())) == SEEDS  # each seed draws different tilts


def test_sampled_mosaic_is_reproducible_and_needs_a_seed():
    segments, grid, options = _scene(electrons=8)
    domain = _model().prepare()
    kwargs = dict(mosaic_fwhm_rad=np.deg2rad(0.8), mosaic_sampling="history", **options)
    first = np.asarray(domain.spectrum(segments, grid, mosaic_seed=3, **kwargs))
    again = np.asarray(domain.spectrum(segments, grid, mosaic_seed=3, **kwargs))
    np.testing.assert_array_equal(first, again)
    with pytest.raises(ValueError, match="mosaic_seed"):
        domain.spectrum(segments, grid, **kwargs)
