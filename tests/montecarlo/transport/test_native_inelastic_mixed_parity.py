"""Same-machine bit parity for the hard-inelastic and mixed-elastic Rust kernels.

ADR-0024: each `pyrite._native` function must reproduce its Numba twin bit for
bit on the same machine. Floats go through `assert_same_bits`; integers and
booleans through `==`.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import hard_inelastic, mixed_elastic
from tests.helpers.native_parity import assert_same_bits

# (U, W_resonance) pairs spanning conduction band, valence and K shells.
SHELLS = ((0.0, 16.7), (99.0, 120.0), (1839.0, 2100.0), (69525.0, 75000.0))
BRANCHES = (0, 1, 2, 3, 4, 5)
CUTOFFS = (50.0, 1000.0, 1.0e9)
DRAWS = (
    0.0,
    np.nextafter(0.0, 1.0),
    1e-12,
    0.13,
    0.5,
    0.87,
    np.nextafter(1.0, 0.0),
    1.0,
)


def _neighbors(values):
    values = np.asarray(values, dtype=np.float64)
    return np.concatenate((np.nextafter(values, -np.inf), values, np.nextafter(values, np.inf)))


def _energies():
    rng = np.random.default_rng(431)
    base = np.geomspace(2.0e3, 1.0e7, 9)
    # At and beside every shell's peak end 3 W_res - 2 U, the resonance and the
    # cutoffs, plus a few energies below the resonances (the `return 1.0` limit).
    peaks = [3.0 * w - 2.0 * u for u, w in SHELLS if u > 0.0]
    special = _neighbors(np.array(peaks + [w for _, w in SHELLS] + [50.0, 1000.0]))
    return np.concatenate((base, special, [5.0], 10.0 ** rng.uniform(2.7, 7.0, 10)))


def _cases():
    for energy_eV in _energies():
        for ionization_eV, resonance_eV in SHELLS:
            for branch in BRANCHES:
                for cutoff_eV in CUTOFFS:
                    yield energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV


# ---- hard inelastic: stream keys and log grid -------------------------------


def test_hard_stream_keys():
    rng = np.random.default_rng(432)
    keys = np.concatenate(
        (
            np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64),
            rng.integers(0, 2**64, 24, dtype=np.uint64),
        )
    )
    assert (
        _native.hard_inelastic_hard_keys_from_stream_keys(keys)
        == hard_inelastic.hard_keys_from_stream_keys(keys)
    ).all()
    for key in keys:
        assert _native.hard_inelastic_hard_stream_key_scalar(int(key)) == int(
            hard_inelastic._hard_stream_key_scalar(np.uint64(key))
        )
    for seed, ne, start in ((0, 5, 0), (12345, 17, 5), (2**63, 3, 7)):
        got = _native.hard_inelastic_hard_stream_keys(seed, ne, start=start)
        want = hard_inelastic.hard_stream_keys(seed, ne, start=start)
        assert got.dtype == np.uint64
        assert (got == want).all()
    with pytest.raises(ValueError, match="uint64"):
        _native.hard_inelastic_hard_stream_keys(0, 2, start=2**64 - 1)


def test_log_grid_frac():
    rng = np.random.default_rng(433)
    grid = np.unique(
        np.concatenate(([np.log(50.0)], np.sort(rng.uniform(np.log(50.0), np.log(1.0e7), 9))))
    )
    queries = np.concatenate(
        (
            [-np.inf, np.nextafter(grid[0], -np.inf), grid[0]],
            _neighbors(grid),
            [np.nextafter(grid[-1], np.inf), np.inf],
            rng.uniform(grid[0], grid[-1], 24),
        )
    )
    for n in (grid.size, 5):
        for query in queries:
            got = _native.hard_inelastic_log_grid_frac(grid, n, query)
            lo, frac = hard_inelastic._log_grid_frac(grid, n, query)
            assert got[0] == lo
            assert_same_bits(got[1], frac)
    with pytest.raises(ValueError, match="hard-inelastic"):
        _native.hard_inelastic_log_grid_frac(grid, grid.size + 1, 1.0)


# ---- hard inelastic: loss laws and bounds -----------------------------------


def test_split_branch_and_loss_bounds():
    for branch in (-2, -1, 0, 1, 2, 3, 4, 5, 6, 100):
        got = _native.hard_inelastic_split_branch(branch)
        want = hard_inelastic._split_branch(branch)
        assert got[0] == want[0] and got[1] == want[1]
    for case in _cases():
        energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV = case
        assert_same_bits(
            _native.hard_inelastic_hard_loss_bounds(*case),
            hard_inelastic._hard_loss_bounds(*case),
        )


def test_triangle_moller_bhabha_and_cdf_density():
    rng = np.random.default_rng(434)
    for energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV in _cases():
        lower, upper, peak_end = hard_inelastic._hard_loss_bounds(
            energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV
        )
        ws = _neighbors(np.array([lower, upper, 0.5 * (lower + upper)]))
        if upper > lower:
            ws = np.concatenate((ws, rng.uniform(lower, upper, 3)))
        prime = energy_eV + ionization_eV
        # The kernels only evaluate the laws for 0 < w < prime (upper <= W_max
        # stays below E + U); the Numba twin raises ZeroDivisionError outside.
        ws = ws[(ws > 0.0) & (ws < prime)]
        for w in ws:
            assert_same_bits(
                _native.hard_inelastic_triangle_cdf(peak_end, lower, w),
                hard_inelastic._triangle_cdf(peak_end, lower, w),
            )
            assert_same_bits(
                _native.hard_inelastic_moller_j0(energy_eV, prime, w),
                hard_inelastic._moller_j0(energy_eV, prime, w),
            )
            assert_same_bits(
                _native.hard_inelastic_bhabha_j0(energy_eV, w),
                hard_inelastic._bhabha_j0(energy_eV, w),
            )
        for kind in (0, 1, 2, 7):
            for w in ws[:6]:
                assert_same_bits(
                    _native.hard_inelastic_hard_cdf_density(
                        kind, energy_eV, prime, peak_end, lower, w
                    ),
                    hard_inelastic._hard_cdf_density(kind, energy_eV, prime, peak_end, lower, w),
                )


def test_qmin_ev_scalar():
    rng = np.random.default_rng(435)
    for energy_eV in _energies():
        transfers = np.concatenate(
            (
                _neighbors(np.array([0.0, 0.5 * energy_eV, energy_eV])),
                rng.uniform(0.0, energy_eV, 3),
            )
        )
        for transfer_eV in transfers:
            assert_same_bits(
                _native.hard_inelastic_qmin_ev_scalar(energy_eV, transfer_eV),
                hard_inelastic._qmin_ev_scalar(energy_eV, transfer_eV),
            )


def test_sample_hard_transfer_eV_and_bisection():
    for case in _cases():
        for u in DRAWS:
            assert_same_bits(
                _native.hard_inelastic_sample_hard_transfer_ev(*case, u),
                hard_inelastic._sample_hard_transfer_eV(*case, u),
            )
            assert_same_bits(
                _native.hard_inelastic_sample_hard_transfer_ev_bisection(*case, u),
                hard_inelastic._sample_hard_transfer_eV_bisection(*case, u),
            )


# ---- hard inelastic: collision directions -----------------------------------


def test_hard_cosines_and_secondary_direction():
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, 0.0, np.sqrt(1.0 - 0.81)],
            [0.3, -0.4, np.sqrt(1.0 - 0.25)],
        ]
    )
    for case in _cases():
        energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV = case
        if branch % 3 == 2 or (branch % 3 != 2 and ionization_eV == 0.0):
            transfer_eV = hard_inelastic._sample_hard_transfer_eV(*case, 0.37)
        else:
            transfer_eV = 0.5 * (energy_eV + ionization_eV)
        for u in DRAWS:
            assert_same_bits(
                _native.hard_inelastic_hard_primary_cosine(
                    energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u
                ),
                hard_inelastic._hard_primary_cosine(
                    energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u
                ),
            )
            assert_same_bits(
                _native.hard_inelastic_hard_secondary_cosine(
                    energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u
                ),
                hard_inelastic._hard_secondary_cosine(
                    energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u
                ),
            )
        for dx, dy, dz in directions:
            for u_q, u_phi in (
                (0.0, 0.0),
                (0.5, 0.25),
                (1.0, np.nextafter(1.0, 0.0)),
                (0.13, 0.87),
            ):
                args = (dx, dy, dz, energy_eV, ionization_eV, resonance_eV, branch, transfer_eV)
                assert_same_bits(
                    _native.hard_inelastic_hard_secondary_direction(*args, u_q, u_phi),
                    hard_inelastic._hard_secondary_direction(*args, u_q, u_phi),
                )


def test_soft_loss_sample_keV():
    rng = np.random.default_rng(437)
    # (mean, variance) covering every case: non-positive mean/variance, case I
    # (mean^2 > 9 var), case II (3 var < mean^2 <= 9 var) and case III, with
    # both sides of case III's weight threshold across many stream draws.
    moments = (
        (0.0, 1.0),
        (-3.0, 1.0),
        (5.0, 0.0),
        (5.0, -1.0),
        (10.0, 0.5),  # case I
        (10.0, 11.0),  # case II (100 > 3*11, <= 9*11)
        (10.0, 12.0),  # case III (100 <= 36? no: 3*12=36 < 100) -> case II boundary
        (1.0, 1.0),  # case III (1 <= 3)
        (0.5, 0.25),
        (3.0, 3.0),  # mean^2 == 9 var boundary
        (np.sqrt(3.0), 1.0),  # mean^2 == 3 var boundary
    )
    keys = rng.integers(0, 2**64, 40, dtype=np.uint64)
    for mean, variance in moments:
        for key in keys:
            for counter in (0, 1, 2, 3, 7, 2**64 - 2):
                got = _native.hard_inelastic_soft_loss_sample_kev(
                    mean, variance, int(key), int(counter)
                )
                want = hard_inelastic._soft_loss_sample_keV(
                    mean, variance, np.uint64(key), np.uint64(counter)
                )
                assert_same_bits(got[0], want[0])
                assert got[1] == int(want[1])


def _channel_tables(rng):
    n_ch, n_grid = 4, 6
    log_grid = np.log(np.geomspace(1.0e3, 1.0e7, n_grid))
    channel_rate = rng.uniform(0.2, 5.0, (n_ch, n_grid))
    channel_u = np.array([0.0, 99.0, 1839.0, 0.0])
    channel_w = np.array([16.7, 120.0, 2100.0, 16.7])
    channel_branch = np.array([0, 2, 5, 1], dtype=np.int64)
    channel_code = np.array([10, 21, 32, 43], dtype=np.int64)
    return log_grid, channel_rate, channel_u, channel_w, channel_branch, channel_code


def test_sample_hard_collision():
    rng = np.random.default_rng(438)
    log_grid, channel_rate, channel_u, channel_w, channel_branch, channel_code = _channel_tables(
        rng
    )
    n_ch, n_grid = channel_rate.shape
    directions = np.array([[1.0, 0.0, 0.0], [0.3, -0.4, np.sqrt(0.75)]])
    for energy_eV in np.concatenate((np.geomspace(2.0e3, 1.0e7, 6), _neighbors(np.exp(log_grid)))):
        lo, f = hard_inelastic._log_grid_frac(log_grid, n_grid, np.log(energy_eV))
        # Targets at and beside every channel's cumulative rate, plus 0 and the total.
        cumulative = np.cumsum(
            channel_rate[:, lo] + f * (channel_rate[:, lo + 1] - channel_rate[:, lo])
        )
        targets = np.concatenate(
            ([0.0], _neighbors(cumulative), [cumulative[-1] * 1.0001, cumulative[-1] + 1.0])
        )
        for target in targets:
            for e_end_kev, e_cut_kev in (
                (energy_eV * 1e-3, 0.0),
                (energy_eV * 1e-3, energy_eV * 1e-3),
                # A soft-debited row end below E: the positron W_max = E clamp.
                (energy_eV * 0.5e-3, 0.0),
            ):
                for secondaries in (False, True):
                    for u_w, u_q, u_phi in ((0.0, 0.0, 0.0), (0.37, 0.61, 0.13), (1.0, 1.0, 1.0)):
                        for dx, dy, dz in directions:
                            args = (
                                target,
                                energy_eV,
                                e_end_kev,
                                e_cut_kev,
                                u_w,
                                u_q,
                                u_phi,
                                dx,
                                dy,
                                dz,
                                channel_rate,
                                n_ch,
                                lo,
                                f,
                                channel_u,
                                channel_w,
                                channel_branch,
                                channel_code,
                                50.0,
                                secondaries,
                            )
                            got = _native.hard_inelastic_sample_hard_collision(*args)
                            want = hard_inelastic._sample_hard_collision(*args)
                            assert got[1] == want[1] and got[7] == want[7]
                            assert_same_bits(got[0], want[0])
                            assert_same_bits(got[2:7], want[2:7])
    with pytest.raises(ValueError, match="hard-inelastic"):
        _native.hard_inelastic_sample_hard_collision(
            0.0,
            1e4,
            10.0,
            0.0,
            0.5,
            0.5,
            0.5,
            1.0,
            0.0,
            0.0,
            channel_rate,
            n_ch + 1,
            0,
            0.0,
            channel_u,
            channel_w,
            channel_branch,
            channel_code,
            50.0,
            False,
        )


# ---- mixed elastic -----------------------------------------------------------


def _mixed_tables(rng):
    """Two packed elements of 8 nodes each, plus the split/moment tables."""
    energies_eV = np.geomspace(5.0e1, 2.0e7, 8)
    log_e = np.log(np.concatenate((energies_eV, energies_eV * 1.7)))
    n = log_e.size
    log_rate = rng.uniform(-2.0, 6.0, n)
    hard_fraction = rng.uniform(0.05, 1.0, n)
    start = np.array([[0, 8]], dtype=np.int64)
    length = np.array([[8, 8]], dtype=np.int64)
    t1_lo = rng.uniform(0.0, 0.4, n)
    t1_hi = rng.uniform(0.0, 0.4, n)
    t2_lo = rng.uniform(0.0, 0.2, n)
    t2_cross = rng.uniform(0.0, 0.2, n)
    t2_hi = rng.uniform(0.0, 0.2, n)
    return log_e, log_rate, hard_fraction, start, length, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi


def _energies_kev(log_e):
    return np.concatenate(
        (
            np.exp(log_e) * 1e-3,
            np.nextafter(np.exp(log_e) * 1e-3, np.inf),
            np.nextafter(np.exp(log_e) * 1e-3, 0.0),
            np.exp(_neighbors(log_e)) * 1e-3,
            [0.01, 1.0e6],
            10.0 ** np.random.default_rng(439).uniform(-2.0, 7.0, 8),
        )
    )


def test_mixed_hard_rates_and_bounds():
    rng = np.random.default_rng(440)
    log_e, log_rate, hard_fraction, start, length, *_ = _mixed_tables(rng)
    for e_kev in _energies_kev(log_e):
        for s, n in ((0, 8), (8, 8)):
            assert_same_bits(
                _native.mixed_elastic_mixed_hard_rate_scalar(
                    e_kev, log_e, log_rate, hard_fraction, s, n
                ),
                mixed_elastic._mixed_hard_rate_scalar(e_kev, log_e, log_rate, hard_fraction, s, n),
            )
            assert_same_bits(
                _native.mixed_elastic_mixed_hard_quantile_scalar(
                    0.37, e_kev, log_e, hard_fraction, s, n
                ),
                mixed_elastic._mixed_hard_quantile_scalar(0.37, e_kev, log_e, hard_fraction, s, n),
            )
        energies = _energies_kev(log_e)
        for e_lo, e_hi in zip(energies[:6], energies[6:12], strict=False):
            for s, n in ((0, 8), (8, 8)):
                assert_same_bits(
                    _native.mixed_elastic_hard_rate_bound_scalar(
                        e_lo, e_hi, log_e, log_rate, hard_fraction, s, n
                    ),
                    mixed_elastic._hard_rate_bound_scalar(
                        e_lo, e_hi, log_e, log_rate, hard_fraction, s, n
                    ),
                )
            assert_same_bits(
                _native.mixed_elastic_layer_hard_rate_bound(
                    e_lo, e_hi, 0, 2, log_e, log_rate, hard_fraction, start, length
                ),
                mixed_elastic._layer_hard_rate_bound(
                    e_lo, e_hi, 0, 2, log_e, log_rate, hard_fraction, start, length
                ),
            )
        # Element choice at and beside each cumulative rate, plus rejects.
        rates = [
            mixed_elastic._mixed_hard_rate_scalar(e_kev, log_e, log_rate, hard_fraction, s, n)
            for s, n in ((0, 8), (8, 8))
        ]
        cumulative = np.cumsum(rates)
        targets = np.concatenate(([0.0, -1.0], _neighbors(cumulative), [cumulative[-1], 1.0e30]))
        for target in targets:
            got = _native.mixed_elastic_mixed_hard_element(
                target, e_kev, 0, 2, log_e, log_rate, hard_fraction, start, length
            )
            want = mixed_elastic._mixed_hard_element(
                target, e_kev, 0, 2, log_e, log_rate, hard_fraction, start, length
            )
            assert got == want


def test_grid_rate_bound():
    rng = np.random.default_rng(441)
    log_grid = np.log(np.geomspace(1.0e2, 1.0e7, 7))
    n = log_grid.size
    rate = rng.uniform(0.0, 10.0, n)
    queries = _neighbors(log_grid)
    for log_low in np.concatenate(([-np.inf], queries, [np.inf])):
        for log_high in np.concatenate((queries, [np.inf])):
            assert_same_bits(
                _native.mixed_elastic_grid_rate_bound(rate, log_grid, n, log_low, log_high),
                mixed_elastic._grid_rate_bound(rate, log_grid, n, log_low, log_high),
            )


def test_plan_mixed_step():
    rng = np.random.default_rng(442)
    small = np.array([2.0e-9, 3.0e-9, 5.0e-9])
    large = np.array([2.0, 3.0, 5.0])
    proposals = [
        (10.0, 20.0, 30.0),
        (20.0, 10.0, 30.0),
        (20.0, 30.0, 10.0),
        (10.0, 10.0, 10.0),  # ties keep the earlier clock's end
        (1.0e9, 1.0e9, 1.0e9),
        (0.1, 20.0, 30.0),
    ]
    proposals += [tuple(rng.uniform(0.0, 50.0, 3)) for _ in range(8)]
    for elastic, inelastic, radiative in proposals:
        for bounds in (small, large):
            for limit in (1.0, 1.0e6, 1.0e12):
                got = _native.mixed_elastic_plan_mixed_step(
                    elastic, inelastic, radiative, bounds, limit
                )
                want = mixed_elastic._plan_mixed_step(elastic, inelastic, radiative, bounds, limit)
                assert got[1] == want[1]
                assert_same_bits(got[0], want[0])
    with pytest.raises(ValueError, match="mixed-elastic"):
        _native.mixed_elastic_plan_mixed_step(1.0, 2.0, 3.0, np.array([1.0, 2.0]), 1.0)


def test_mixed_soft_rates():
    rng = np.random.default_rng(443)
    log_e, log_rate, hard_fraction, start, length, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi = (
        _mixed_tables(rng)
    )
    tables = (hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)
    for e_kev in _energies_kev(log_e):
        for s, n in ((0, 8), (8, 8)):
            assert_same_bits(
                _native.mixed_elastic_mixed_soft_rates_scalar(
                    e_kev, log_e, log_rate, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi, s, n
                ),
                mixed_elastic._mixed_soft_rates_scalar(
                    e_kev, log_e, log_rate, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi, s, n
                ),
            )
        assert_same_bits(
            _native.mixed_elastic_layer_soft_rates(
                e_kev, 0, 2, log_e, log_rate, start, length, *tables
            ),
            mixed_elastic._layer_soft_rates(e_kev, 0, 2, log_e, log_rate, start, length, tables),
        )


def test_hinge_moments_sample_mu_and_direction():
    rng = np.random.default_rng(444)
    log_e, log_rate, hard_fraction, start, length, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi = (
        _mixed_tables(rng)
    )
    tables = (hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)
    for step_cm in np.concatenate(
        ([0.0], _neighbors(np.array([1.0e-6, 1.0, 1.0e3])), rng.uniform(0.0, 1e3, 6))
    ):
        for soft1 in (0.0, 1e-8, 0.5, 1e4):
            for soft2 in (0.0, 1e-8, 0.5, 1e4):
                assert_same_bits(
                    _native.mixed_elastic_hinge_moments(step_cm, soft1, soft2),
                    mixed_elastic._hinge_moments(step_cm, soft1, soft2),
                )
    # sample_hinge_mu on both sides of the box boundary a, incl. degenerate cases.
    moment_pairs = [
        (0.0, 0.5),
        (-1.0, 0.5),
        (0.25, 0.1),
        (0.25, -0.5),
        (0.49, 0.2),
        (0.6, 0.3),
        (0.1, 0.0),
    ]
    moment_pairs += [
        (float(rng.uniform(0.01, 0.9)), float(rng.uniform(-0.2, 0.6))) for _ in range(8)
    ]
    for first, second in moment_pairs:
        # Replicate the box boundary `a` to probe uniforms on both sides of it.
        if first > 0.0 and first != 0.5:
            sec = 0.0 if second < 0.0 else second
            mu_0 = (2.0 * first - 3.0 * sec) / (1.0 - 2.0 * first)
            if mu_0 < 0.0:
                mu_0 = 0.0
            a = 1.0 - 2.0 * first + mu_0
            if a > 1.0:
                a = 1.0
            us = np.concatenate(
                ([0.0, np.nextafter(1.0, 0.0)], _neighbors(np.array([a])), rng.uniform(0.0, 1.0, 4))
            )
            if a >= 1.0:
                # u >= 1.0 with a == 1.0 divides by zero in the Numba twin.
                us = us[us < 1.0]
            else:
                us = np.append(us, 1.0)
        else:
            us = np.array([0.0, 0.5, 1.0])
        for u in us:
            assert_same_bits(
                _native.mixed_elastic_sample_hinge_mu(first, second, u),
                mixed_elastic._sample_hinge_mu(first, second, u),
            )
    # The full hinge direction, with both stream draws advancing.
    directions = np.array([[1.0, 0.0, 0.0], [0.3, -0.4, np.sqrt(0.75)], [-1.0, 0.0, 0.0]])
    for e_kev in _energies_kev(log_e)[:8]:
        for dx, dy, dz in directions:
            for step_ang in (0.0, 1.0, 1234.5, 1.0e7):
                for key, draw in ((0, 0), (12345, 7), (2**63, 2**64 - 2)):
                    native_args = (
                        dx,
                        dy,
                        dz,
                        step_ang,
                        e_kev,
                        0,
                        2,
                        log_e,
                        log_rate,
                        start,
                        length,
                        *tables,
                        key,
                        draw,
                    )
                    numba_args = (
                        dx,
                        dy,
                        dz,
                        step_ang,
                        e_kev,
                        0,
                        2,
                        log_e,
                        log_rate,
                        start,
                        length,
                        tables,
                        np.uint64(key),
                        np.uint64(draw),
                    )
                    assert_same_bits(
                        _native.mixed_elastic_hinge_direction(*native_args),
                        mixed_elastic._hinge_direction(*numba_args),
                    )


def test_fortran_order_tables_are_rejected():
    rng = np.random.default_rng(439)
    log_e = np.log(np.geomspace(1.0e3, 1.0e7, 8))
    log_rate = rng.uniform(-8.0, -1.0, 8)
    hard_fraction = rng.uniform(0.1, 0.9, 8)
    start = np.zeros((2, 2), dtype=np.int64)
    length = np.full((2, 2), 4, dtype=np.int64)
    with pytest.raises(ValueError, match="start.*C-contiguous"):
        _native.mixed_elastic_layer_hard_rate_bound(
            1.0e3, 1.0e4, 0, 2, log_e, log_rate, hard_fraction, np.asfortranarray(start), length
        )
    channel_rate = rng.uniform(0.2, 5.0, (4, 6))
    with pytest.raises(ValueError, match="channel_rate.*C-contiguous"):
        _native.hard_inelastic_sample_hard_collision(
            0.5,
            1.0e4,
            1.0,
            0.5,
            0.1,
            0.2,
            0.3,
            0.0,
            0.0,
            1.0,
            np.asfortranarray(channel_rate),
            4,
            0,
            0.5,
            np.zeros(4),
            np.zeros(4),
            np.zeros(4, dtype=np.int64),
            np.zeros(4, dtype=np.int64),
            50.0,
            True,
        )
