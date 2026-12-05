"""Bit-exact parity of the Rust stopping and Urban straggling kernels with Numba.

ADR-0024, P0 spike. On one machine ``pyrite._native`` must reproduce the Numba
kernels bit for bit: no Numba function sets ``fastmath``, Rust never fuses or
reassociates, and both lower ``log``/``exp`` to the same platform libm calls.
The corpus covers all 42 transport elements, compounds, both sides of every
Joy--Luo/Berger--Seltzer crossover, the inadmissible-channel fallbacks and
chunked Poisson means.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials._transport_data import TRANSPORT_ELEMENTS
from pyrite.montecarlo.transport import stopping, straggling
from pyrite.montecarlo.transport.kinematics import stream_keys
from tests.helpers.native_parity import assert_same_bits

U64 = np.uint64
ELEMENTS = sorted(TRANSPORT_ELEMENTS)
COMPOUNDS = {
    "graphite": [("C", 0.1133)],
    "silicon": [("Si", 0.04994)],
    "tungsten": [("W", 0.06306)],
    "quartz": [("Si", 0.02656), ("O", 0.05312)],
    "gallium-arsenide": [("Ga", 0.02213), ("As", 0.02213)],
    "water": [("H", 0.0669), ("O", 0.03345)],
}
ENERGIES_KEV = np.concatenate(
    [np.geomspace(0.012, 2_000.0, 401), [0.02, np.nextafter(0.02, 1.0), 0.04, 1.0, 5.0, 30.0]]
)
STEPS_ANG = (-1.0, 0.0, 1e-3, 0.5, 20.0, 400.0, 5e3, 2e5)


def _table(composition):
    return straggling.urban_element_table(composition)


def _energies_around_crossovers(e_cross):
    """The grid plus each crossover and the float just below it."""
    edges = np.concatenate([e_cross, np.nextafter(e_cross, 0.0)])
    return np.sort(np.concatenate([ENERGIES_KEV, edges]))


@pytest.mark.parametrize("name", sorted(COMPOUNDS))
@pytest.mark.parametrize("delta", [0.0, 0.25])
def test_compound_stopping_matches(name, delta):
    _, J, k, coeff, e_cross = _table(COMPOUNDS[name])
    E = _energies_around_crossovers(e_cross)
    assert_same_bits(
        _native.stopping_spliced_compound(J, k, coeff, e_cross, delta, E),
        stopping._dEds_spliced_compound(J, k, coeff, e_cross, delta, E),
    )
    assert_same_bits(
        _native.stopping_bethe_compound(J, coeff, delta, E),
        stopping._dEds_bs_compound(J, coeff, delta, E),
    )
    assert_same_bits(
        _native.stopping_joy_luo_compound(J, k, coeff, E),
        stopping._dEds_compound(J, k, coeff, E),
    )


@pytest.mark.parametrize("element", ELEMENTS)
def test_element_stopping_matches(element):
    _, J, k, coeff, e_cross = _table([(element, 0.05)])
    E = _energies_around_crossovers(e_cross)
    for delta in (0.0, 0.3):
        want = [
            straggling._dEds_spliced_element_scalar(J[0], k[0], coeff[0], e_cross[0], delta, e)
            for e in E
        ]
        got = _native.stopping_spliced_element(J[0], k[0], coeff[0], e_cross[0], delta, E)
        assert_same_bits(got, want)


def test_sbethe_interpolation_matches():
    nodes_keV = np.geomspace(0.1, 1_000.0, 61)
    log_energy = np.log(nodes_keV)
    log_stopping = np.log(0.04 * nodes_keV**-0.8 * np.log(nodes_keV + 2.0))
    E = np.concatenate([np.geomspace(0.05, 2_000.0, 997), nodes_keV])
    want = [stopping._dEds_sbethe_scalar(log_energy, log_stopping, e) for e in E]
    assert_same_bits(_native.stopping_sbethe(log_energy, log_stopping, E), want)


@pytest.mark.parametrize("element", ELEMENTS)
def test_channels_and_moments_match(element):
    Z, J, k, coeff, e_cross = _table([(element, 0.05)])
    for e in ENERGIES_KEV:
        C = -straggling._dEds_spliced_element_scalar(J[0], k[0], coeff[0], e_cross[0], 0.0, e)
        for c in (C, 0.5 * C, 0.0, -C):
            assert_same_bits(
                _native.urban_channels(Z[0], J[0], c, e),
                straggling._urban_channels_scalar(Z[0], J[0], c, e),
            )
        for s in STEPS_ANG:
            assert_same_bits(
                _native.urban_moments_element(Z[0], J[0], C, e, s),
                straggling._urban_moments_element_scalar(Z[0], J[0], C, e, s),
            )


def test_poisson_matches():
    rates = (-1.0, 0.0, 1e-12, 1e-3, 0.1, 1.0, 2.5, 10.0, 63.9, 64.0, 64.0001, 200.0, 1_000.5)
    counters = (0, 7, 2**63, 2**64 - 3)
    for key in map(int, stream_keys(4_242, 40)):
        for lam in rates:
            for counter in counters:
                n, after = straggling._urban_poisson_scalar(lam, U64(key), U64(counter))
                assert _native.urban_poisson(lam, key, counter) == (int(n), int(after))


def test_ionisation_matches():
    u = np.concatenate([[0.0, 0.5, np.nextafter(1.0, 0.0)], np.linspace(0.0, 0.999, 101)])
    for t_up in (0.0100001, 0.5, 2.5, 15.0, 150.0):
        got = [_native.urban_ionisation_kev(x, t_up) for x in u]
        want = [straggling._urban_ionisation_keV(x, t_up) for x in u]
        assert_same_bits(got, want)


@pytest.mark.parametrize("element", ["H", "C", "O", "Si", "Fe", "Ge", "Pd", "W", "Bi"])
def test_sample_element_matches(element):
    Z, J, k, coeff, e_cross = _table([(element, 0.05)])
    keys = stream_keys(77, 6)
    for e in ENERGIES_KEV[::4]:
        C = -straggling._dEds_spliced_element_scalar(J[0], k[0], coeff[0], e_cross[0], 0.0, e)
        for s in STEPS_ANG:
            for key, counter in zip(map(int, keys), (0, 3, 2**40, 2**64 - 2, 11, 1), strict=True):
                dE, after = straggling._urban_sample_element_keV(
                    Z[0], J[0], C, e, s, U64(key), U64(counter)
                )
                got_dE, got_after = _native.urban_sample_element(Z[0], J[0], C, e, s, key, counter)
                assert_same_bits(got_dE, dE)
                assert got_after == int(after)


@pytest.mark.parametrize("name", sorted(COMPOUNDS))
def test_sample_compound_matches(name):
    Z, J, k, coeff, e_cross = _table(COMPOUNDS[name])
    keys = stream_keys(2_026, 5)
    for e in ENERGIES_KEV[::8]:
        for s in STEPS_ANG:
            for key in map(int, keys):
                for delta, scale in ((0.0, 1.0), (0.2, 0.7)):
                    dE, after = straggling._urban_sample_compound_keV(
                        Z, J, k, coeff, e_cross, delta, e, s, U64(key), U64(5), scale
                    )
                    got = _native.urban_sample_compound(
                        Z, J, k, coeff, e_cross, delta, e, s, key, 5, scale
                    )
                    assert_same_bits(got[0], dE)
                    assert got[1] == int(after)


def test_batch_matches_flight_by_flight():
    Z, J, k, coeff, e_cross = _table(COMPOUNDS["quartz"])
    rng = np.random.default_rng(5)
    n = 2_000
    energies = np.exp(rng.uniform(np.log(0.05), np.log(300.0), n))
    steps = np.exp(rng.uniform(np.log(1e-2), np.log(5e4), n))
    keys = stream_keys(31, n)
    counters = rng.integers(0, 2**62, n).astype(np.uint64)
    losses, advanced = _native.urban_sample_compound_batch(
        Z, J, k, coeff, e_cross, 0.0, energies, steps, keys, counters, 0.9
    )
    want = [
        straggling._urban_sample_compound_keV(Z, J, k, coeff, e_cross, 0.0, e, s, key, c, 0.9)
        for e, s, key, c in zip(energies, steps, keys, counters, strict=True)
    ]
    assert_same_bits(losses, [w[0] for w in want])
    np.testing.assert_array_equal(advanced, np.array([w[1] for w in want], dtype=np.uint64))


def test_mismatched_element_columns_are_rejected():
    Z, J, k, coeff, e_cross = _table(COMPOUNDS["quartz"])
    with pytest.raises(ValueError, match="coeff has length"):
        _native.urban_sample_compound(Z, J, k, coeff[:1], e_cross, 0.0, 10.0, 1.0, 1, 0)


def test_poisson_unsampleable_means_raise_value_error():
    # lam / 64 rounds to zero for the smallest subnormals: Numba then divides
    # by the zero chunk count and raises ZeroDivisionError.
    with pytest.raises(ZeroDivisionError):
        straggling._urban_poisson_scalar(5e-324, U64(1), U64(0))
    for lam in (5e-324, 1e-323, np.inf, np.nan, 1.0e300):
        with pytest.raises(ValueError, match="non-finite or too large"):
            _native.urban_poisson(lam, 1, 0)
    # Non-positive means (including -inf) keep the Numba result, no error.
    assert _native.urban_poisson(-np.inf, 1, 7) == (0, 7)
    assert _native.urban_poisson(0.0, 1, 7) == (0, 7)
    assert _native.urban_poisson(-1.0, 1, 7) == (0, 7)


def test_sample_element_and_compound_propagate_poisson_errors():
    Z, J, k, coeff, e_cross = _table([("C", 0.05)])
    # A huge step makes sigma * s_ang overflow to inf: unsampleable.
    with pytest.raises(ValueError, match="non-finite or too large"):
        _native.urban_sample_element(Z[0], J[0], 1.0, 1.0e5, 1.0e308, 1, 0)
    with pytest.raises(ValueError, match="non-finite or too large"):
        _native.urban_sample_compound(Z, J, k, coeff, e_cross, 0.0, 1.0e5, 1.0e308, 1, 0)
    with pytest.raises(ValueError, match="non-finite or too large"):
        _native.urban_sample_compound_batch(
            Z,
            J,
            k,
            coeff,
            e_cross,
            0.0,
            np.array([1.0e5]),
            np.array([1.0e308]),
            np.array([1], dtype=np.uint64),
            np.array([0], dtype=np.uint64),
        )
