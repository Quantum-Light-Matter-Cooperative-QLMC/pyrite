"""Same-machine bit parity for the float64 elastic scattering kernels."""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import scattering
from tests.helpers.native_parity import assert_same_bits


def _neighbors(nodes):
    """Each knot and its immediate float64 neighbors."""
    return np.concatenate([np.nextafter(nodes, -np.inf), nodes, np.nextafter(nodes, np.inf)])


def test_browning_and_screened_rutherford():
    rng = np.random.default_rng(414)
    energy = np.concatenate(([0.1, 30.0, 300.0], 10.0 ** rng.uniform(-1.0, 2.5, 61)))
    uniforms = np.concatenate(
        ([0.0, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), 1.0], rng.random(60))
    )

    for z in (1.0, 14.0, 92.0):
        assert_same_bits(
            _native.scattering_sigma_browning_cm2(z, energy),
            scattering._sigma_browning_cm2(z, energy),
        )
        assert_same_bits(
            _native.scattering_alpha_sr_joy_numba(z, energy),
            scattering._alpha_sr_joy_numba(z, energy),
        )
        assert_same_bits(
            _native.scattering_sample_cos_theta_sr_numba(z, energy, uniforms),
            scattering._sample_cos_theta_sr_numba(z, energy, uniforms),
        )

        z17 = z**1.7
        browning = (3.0e-18 * z17, 0.005 * z17, 0.0007 * z * z)
        joy_numerator = 3.4e-3 * z**0.67
        for e, xi in zip(energy, uniforms, strict=True):
            alpha = scattering._alpha_sr_joy_scalar(joy_numerator, e)
            assert_same_bits(_native.scattering_alpha_sr_joy_scalar(joy_numerator, e), alpha)
            assert_same_bits(
                _native.scattering_sigma_browning_cm2_scalar(*browning, e),
                scattering._sigma_browning_cm2_scalar(*browning, e),
            )
            assert_same_bits(
                _native.scattering_scatter_rates_mott_scalar(e, *browning),
                scattering._scatter_rates_mott_scalar(e, *browning),
            )
            rates = (7.6e-23 * z * z * 4.0e22, joy_numerator)
            assert_same_bits(
                _native.scattering_scatter_rates_sr_scalar(e, *rates),
                scattering._scatter_rates_sr_scalar(e, *rates),
            )
            assert_same_bits(
                _native.scattering_sample_cos_theta_from_alpha(alpha, xi),
                scattering._sample_cos_theta_from_alpha(alpha, xi),
            )
            assert_same_bits(
                _native.scattering_sample_cos_theta_joy_scalar(z, e, xi),
                scattering._sample_cos_theta_joy_scalar(z, e, xi),
            )


def test_flattened_mott_interpolation():
    rng = np.random.default_rng(415)
    nodes = np.array([2.0, 4.0, 1.0, 1.7, 2.5, 3.3, 5.0])
    values = rng.uniform(-6.0, -0.25, nodes.size)
    queries = np.concatenate(([0.5, 6.0], _neighbors(nodes[2:]), rng.uniform(1.0, 5.0, 64)))
    for query in queries:
        for start, length in ((2, 5), (2, 1)):
            args = (query, nodes, values, start, length)
            assert_same_bits(
                _native.scattering_interp_mott_log_alpha_scalar(*args),
                scattering._interp_mott_log_alpha_scalar(*args),
            )

    with pytest.raises(ValueError, match="table"):
        scattering._interp_mott_log_alpha_scalar(1.0, nodes, values, 2, 0)
    with pytest.raises(ValueError, match="table"):
        _native.scattering_interp_mott_log_alpha_scalar(1.0, nodes, values, 2, 0)


def test_mott_sampling_consumes_identical_uniforms():
    nodes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    values = np.array([-0.2, -0.95, -2.3, -2.45, -4.2])
    rng = np.random.default_rng(416)
    energy = np.concatenate(
        (
            [0.005, 200.0, 0.0],
            _neighbors(10.0**nodes / 1e3),
            10.0 ** rng.uniform(-2.0, 2.0, 238),
        )
    ).reshape(16, 16)
    seed = 7951
    numba_rng = np.random.default_rng(seed)
    draw_rng = np.random.default_rng(seed)
    # The first case precomputes interpolation slopes in Numba. The short
    # input interpolates on demand, and the one-knot table uses a constant.
    for energies, log_energy, log_alpha in (
        (energy, nodes, values),
        (np.array([0.65, 6.5]), nodes, values),
        (np.array([0.25, 1.5]), nodes[:1], values[:1]),
    ):
        expected = scattering._sample_cos_theta_mott_scalar(
            energies, numba_rng, log_energy, log_alpha
        )
        draws = draw_rng.random(energies.shape)
        assert_same_bits(
            _native.scattering_sample_cos_theta_mott_scalar(energies, draws, log_energy, log_alpha),
            expected,
        )
    assert_same_bits(draw_rng.random(), numba_rng.random())


@pytest.fixture
def elsepa_tables():
    energy = np.array([0.25, 16.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    log_energy = np.log(energy * 1e3)
    log_rate = np.array([16.2, 15.3, 17.9, 16.75, 16.05, 14.4, 13.1])
    mu = np.array([0.0, 0.01, 0.09, 0.20, 0.80, 1.0])
    # Constant, rising, falling and zero-mass panels. The guide is deliberately
    # coarse enough that some cells require further bisection.
    density = np.array(
        [
            [1.0, 4.0, 3.0, 1.0, 0.2, 0.1],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [9.0, 6.0, 3.0, 1.1, 0.1, 0.0],
            [0.0, 0.0, 0.2, 1.6, 1.7, 2.0],
            [8.0, 0.0, 0.0, 1.5, 1.0, 0.3],
            [0.5, 1.8, 4.8, 2.1, 0.25, 0.25],
            [8.0, 8.0, 0.9, 0.0, 0.0, 0.0],
        ]
    )
    pdf, cdf = scattering.elsepa_angular_pdf(mu, density)
    guide = scattering.elsepa_guide_table(cdf, cells=4)
    return energy, log_energy, log_rate, cdf, pdf, mu, guide


def test_elsepa_bracket_rate_and_sampling(elsepa_tables):
    energy, log_energy, log_rate, cdf, pdf, mu, guide = elsepa_tables
    rng = np.random.default_rng(417)
    start, length = 2, 5
    for query in np.concatenate((_neighbors(log_energy[start:]), [1.0, 12.0, np.nan])):
        args = (query, log_energy, start, length)
        row, fraction = _native.scattering_elsepa_bracket(*args)
        expected_row, expected_fraction = scattering._elsepa_bracket(*args)
        assert row == expected_row
        assert_same_bits(fraction, expected_fraction)

    queries = np.concatenate(([0.25, 12.0], _neighbors(energy[start:]), rng.uniform(0.5, 8.0, 64)))
    uniforms = np.concatenate(
        ([0.0, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), 1.0], rng.random(queries.size - 4))
    )
    for e, xi in zip(queries, uniforms, strict=True):
        rate_args = (e, log_energy, log_rate, start, length)
        assert_same_bits(
            _native.scattering_elsepa_rate_scalar(*rate_args),
            scattering._elsepa_rate_scalar(*rate_args),
        )
        sample_args = (e, xi, log_energy, cdf, pdf, mu, guide, start, length)
        assert_same_bits(
            _native.scattering_sample_cos_theta_elsepa(*sample_args),
            scattering._sample_cos_theta_elsepa(*sample_args),
        )


def test_elsepa_guided_panel_and_inversion(elsepa_tables):
    _, _, _, cdf, pdf, mu, guide = elsepa_tables
    rng = np.random.default_rng(418)
    draws = np.concatenate(
        (
            [-np.inf, -0.25, -0.0, 1.5, np.inf, np.nan],
            _neighbors(np.linspace(0.0, 1.0, guide.shape[1])),
            rng.random(64),
        )
    )
    for row in range(cdf.shape[0]):
        for xi in np.concatenate((draws, _neighbors(cdf[row]))):
            args = (cdf, guide, row, xi)
            assert _native.scattering_elsepa_panel(*args) == scattering._elsepa_panel(*args)
            args = (cdf, pdf, mu, guide, row, xi)
            assert_same_bits(
                _native.scattering_elsepa_invert_row(*args),
                scattering._elsepa_invert_row(*args),
            )


def test_native_rejects_invalid_table_and_array_shapes(elsepa_tables):
    _, log_energy, log_rate, cdf, pdf, mu, guide = elsepa_tables
    with pytest.raises(ValueError, match="table"):
        _native.scattering_elsepa_bracket(1.0, log_energy, 0, 1)
    with pytest.raises(ValueError, match="table"):
        _native.scattering_elsepa_rate_scalar(1.0, log_energy, log_rate[:2], 2, 5)
    with pytest.raises(ValueError, match="table"):
        _native.scattering_elsepa_panel(cdf, guide, len(cdf), 0.5)
    bad_guide = np.full_like(guide, cdf.shape[1])
    with pytest.raises(ValueError, match="table"):
        _native.scattering_elsepa_invert_row(cdf, pdf, mu, bad_guide, 0, 0.5)
    with pytest.raises(ValueError, match="table"):
        _native.scattering_sample_cos_theta_elsepa(
            1.0,
            0.5,
            log_energy,
            cdf,
            pdf,
            mu[:-1],
            guide,
            2,
            5,
        )
    with pytest.raises(ValueError, match="uniforms"):
        _native.scattering_sample_cos_theta_sr_numba(1.0, np.ones(2), np.ones(1))
    with pytest.raises(ValueError, match="uniforms"):
        _native.scattering_sample_cos_theta_mott_scalar(
            np.ones((1, 2)),
            np.ones(2),
            log_energy,
            log_rate,
        )
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.scattering_elsepa_panel(np.asfortranarray(cdf), guide, 0, 0.5)


def test_native_singular_scalar_division_uses_ieee():
    with pytest.raises(ZeroDivisionError):
        scattering._alpha_sr_joy_scalar(1.0, 0.0)
    assert_same_bits(_native.scattering_alpha_sr_joy_scalar(1.0, 0.0), np.inf)


def test_mott_sampling_rejects_fortran_order_arrays(elsepa_tables):
    _, log_energy, log_rate, _, _, _, _ = elsepa_tables
    energy = np.ones((2, 3))
    with pytest.raises(ValueError, match="energy_kev.*C-contiguous"):
        _native.scattering_sample_cos_theta_mott_scalar(
            np.asfortranarray(energy), np.ones((2, 3)), log_energy, log_rate
        )
