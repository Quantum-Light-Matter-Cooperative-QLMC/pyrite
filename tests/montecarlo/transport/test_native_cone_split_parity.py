"""Same-machine bit parity for the detector-cone splitting kernels."""

import math

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import cone_split, scattering
from pyrite.montecarlo.transport.kinematics import _stream_uniform_scalar
from pyrite.montecarlo.transport.stopping import _MC2_KEV
from tests.helpers.native_parity import assert_same_bits


@pytest.fixture
def elsepa_tables():
    energy = np.array([16.0, 0.5, 1.0, 2.0, 4.0])
    mu = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    density = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [4.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.0],
            [3.0, 1.0, 0.0, 1.0, 2.0, 0.25, 0.25],
            [0.25, 1.0, 2.0, 0.0, 0.0, 1.0, 4.0],
        ]
    )
    pdf, cdf = scattering.elsepa_angular_pdf(mu, density)
    guide = scattering.elsepa_guide_table(cdf, cells=4)
    return np.log(energy * 1e3), cdf, pdf, mu, guide


def _neighbors(values):
    return np.concatenate((np.nextafter(values, -np.inf), values, np.nextafter(values, np.inf)))


def test_event_and_copy_keys():
    rng = np.random.default_rng(419)
    streams = np.concatenate(
        (np.array([0, 1, 2**63, 2**64 - 1], np.uint64), rng.bit_generator.random_raw(64))
    )
    flights = np.concatenate(([-(2**63), -1, 0, 2**63 - 1], rng.integers(0, 1000, 64)))
    keys = cone_split.split_stream_keys(streams)
    assert (_native.cone_split_split_stream_keys(streams) == keys).all()
    for key, flight in zip(keys, flights, strict=True):
        assert _native.cone_split_event_key(key, flight) == cone_split._event_key(key, flight)
    # Both sides get the same array, in either accepted flight dtype.
    for dtype in (np.int64, np.uint64):
        f = flights.astype(dtype)
        for k, ff in (
            (keys, f),
            (keys[:1], f),
            (keys, f[:1]),
            (keys[:0], f[:0]),
        ):
            assert (
                _native.cone_split_copy_stream_keys(k, ff) == cone_split.copy_stream_keys(k, ff)
            ).all()
        # A uint64 array with the high bit set keeps its bit pattern.
        big = np.array([2**63, 2**64 - 1, 0], dtype=np.uint64)
        assert (
            _native.cone_split_copy_stream_keys(keys[:3], big)
            == cone_split.copy_stream_keys(keys[:3], big)
        ).all()
    with pytest.raises(ValueError, match="flights"):
        _native.cone_split_copy_stream_keys(keys, np.array([1.5, 2.5]))
    assert_same_bits(
        _native.cone_split_ladder_uniforms(keys, flights),
        cone_split._ladder_uniforms(keys, flights),
    )
    assert_same_bits(
        _native.cone_split_ladder_uniforms(keys[:0], flights[:0]),
        cone_split._ladder_uniforms(keys[:0], flights[:0]),
    )


def test_policy_and_weight_ladder():
    for scale in (0.5, math.inf):
        cone = cone_split.ConeSplit(
            (0.0, 0.0, 1.0), 0.25, 0.125, min_energy_keV=1.0, angle_scale=scale
        )
        assert_same_bits(_native.cone_split_policy(0.125, 1.0, scale), cone.policy())

    rng = np.random.default_rng(420)
    powers = np.exp2([-1073, -1022, -2, -1, 0, 1, 250, 1023])
    weights = np.concatenate((_neighbors(powers), np.exp2(rng.uniform(-1074, 1024, 65))))
    keys = rng.bit_generator.random_raw(weights.size)
    flights = rng.integers(0, 1000, weights.size)
    # When the draw is in (1/2, 1), the ladder rounds each neighboring
    # weight to 1 and the draw is exactly on the middle survival threshold.
    draws = cone_split._ladder_uniforms(keys, flights)
    i = np.flatnonzero((draws > 0.5) & (draws < np.nextafter(1.0, 0.0)))[0]
    for w, k, f in (
        (weights, keys, flights),
        (_neighbors(draws[i : i + 1]), keys[i : i + 1], flights[i : i + 1]),
        (weights[:1], keys, flights),
        (weights[:0], keys[:0], flights[:0]),
    ):
        with np.errstate(over="ignore"):
            expected_kept, expected_ladder = cone_split.weight_ladder(w, k, f)
        kept, ladder = _native.cone_split_weight_ladder(w, k, f)
        assert (kept == expected_kept).all()
        assert_same_bits(ladder, expected_ladder)
    for invalid in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive and finite"):
            _native.cone_split_weight_ladder(np.array([invalid]), keys[:1], flights[:1])


def test_fortran_order_tables_are_rejected(elsepa_tables):
    _, cdf, pdf, mu, guide = elsepa_tables
    with pytest.raises(ValueError, match="cdf.*C-contiguous"):
        _native.cone_split_row_cdf_at(np.asfortranarray(cdf), pdf, mu, 0, 0.5)
    with pytest.raises(ValueError, match="pdf.*C-contiguous"):
        _native.cone_split_row_cdf_at(cdf, np.asfortranarray(pdf), mu, 0, 0.5)
    with pytest.raises(ValueError, match="guide.*C-contiguous"):
        _native.cone_split_mu_of_xi(0, 0.5, 0.5, cdf, pdf, mu, np.asfortranarray(guide))
    with pytest.raises(ValueError, match="cdf.*C-contiguous"):
        _native.cone_split_cone_split_event(
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            1.0,
            np.array([1e-20, 0.0, 0.0]),
            0,
            4.0,
            np.log([1e3, 2e3]),
            np.asfortranarray(cdf),
            pdf,
            mu,
            guide,
            0,
            2,
        )


def test_cdf_quantile_and_arc(elsepa_tables):
    _, cdf, pdf, mu, guide = elsepa_tables
    rng = np.random.default_rng(421)
    queries = np.concatenate((_neighbors(mu), rng.random(32), [np.nan]))
    for row in range(len(pdf)):
        for m in queries:
            args = (cdf, pdf, mu, row, m)
            assert_same_bits(_native.cone_split_row_cdf_at(*args), cone_split._row_cdf_at(*args))
    # Probe every uniform threshold in the CDF and every guide-cell boundary.
    xi = np.unique(np.clip(_neighbors(np.r_[cdf.ravel(), np.linspace(0.0, 1.0, 5)]), 0.0, 1.0))
    for row in range(len(pdf) - 1):
        for fraction in (0.0, rng.random(), 1.0):
            for u in np.r_[xi, rng.random(16)]:
                args = (row, fraction, u, cdf, pdf, mu, guide)
                assert_same_bits(_native.cone_split_mu_of_xi(*args), cone_split._mu_of_xi(*args))

    for cos_c in _neighbors(np.array([-1.0, 1.0])):
        args = (0.0, 1.0, 0.0, 1.0, cos_c)
        assert_same_bits(
            _native.cone_split_arc_half_width(*args), cone_split._arc_half_width(*args)
        )
    for sin_t in _neighbors(np.array([1e-300])):
        for cos_c in (0.0, 0.25):
            args = (0.5, sin_t, 0.0, 1.0, cos_c)
            assert_same_bits(
                _native.cone_split_arc_half_width(*args), cone_split._arc_half_width(*args)
            )


def _compare_event(d, n, cos_c, sin_c, target, angle_scale, key, energy, tables, start, length):
    policy = np.array([target, 0.0, angle_scale])
    args = (*d, *n, cos_c, sin_c, policy, np.uint64(key), energy, *tables, start, length)
    expected = cone_split.cone_split_event(*args)
    actual = _native.cone_split_cone_split_event(*args)
    assert actual[0] == expected[0]
    assert_same_bits(actual[1:], expected[1:])
    return expected


def test_split_event(elsepa_tables):
    rng = np.random.default_rng(422)
    directions = rng.normal(size=(64, 2, 3))
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    keys = rng.bit_generator.random_raw(len(directions))
    energies = np.resize([0.125, 0.5, 0.75, 1.5, 4.0, 8.0], len(directions))
    angles = np.resize([0.0, 2.0**-20, 0.2, 0.8, math.pi / 2, math.pi - 2.0**-20], len(directions))
    outcomes = set()
    for (d, n), key, energy, angle in zip(directions, keys, energies, angles, strict=True):
        for target, scale in ((1e-20, 0.0), (0.1, 0.0), (0.1, 0.1), (1e-20, 100.0)):
            made, *_ = _compare_event(
                d,
                n,
                math.cos(angle),
                math.sin(angle),
                target,
                scale,
                key,
                energy,
                elsepa_tables,
                1,
                4,
            )
            outcomes.add(made)
    assert outcomes == {True, False}

    for d in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        for sign in (-1, 1):
            n = tuple(sign * v for v in d)
            made, *_ = _compare_event(d, n, 0.0, 1.0, 1e-20, 0.0, keys[0], 4.0, elsepa_tables, 1, 4)
            assert made
    # Disjoint rows make the conservative band bound positive even though the
    # interpolated quantiles never enter the narrow cone around the incident ray.
    d = (0.0, 0.0, 1.0)
    made, *_ = _compare_event(
        d,
        d,
        math.cos(0.15),
        math.sin(0.15),
        1e-20,
        0.0,
        keys[0],
        math.sqrt(0.5),
        elsepa_tables,
        1,
        4,
    )
    assert not made


def test_split_event_roulette_thresholds():
    mu = np.array([0.0, 1.0])
    cdf = np.array([mu, mu])
    pdf = np.ones_like(cdf)
    guide = scattering.elsepa_guide_table(cdf, cells=4)
    energy = 1.0
    tables = (np.log([1e3, 2e3]), cdf, pdf, mu, guide)
    d = (0.0, 0.0, 1.0)
    n = (0.0, 0.0, -1.0)

    # These keys invert SplitMix64 at its counter 0 and counter 3 threshold.
    first = np.uint64(0x2FEDF1EFCE1D5545)
    assert_same_bits(_stream_uniform_scalar(first, np.uint64(0)), 0.5)
    for target, survives in (
        (0.5, True),
        (np.nextafter(1.0, 0.0), True),
        (1.0, False),
        (np.nextafter(1.0, 2.0), False),
    ):
        made, *_ = _compare_event(d, n, 0.0, 1.0, target, 0.0, first, energy, tables, 0, 2)
        assert made == survives

    second = np.uint64(0xA2C5C163F8D4E648)
    assert_same_bits(_stream_uniform_scalar(second, np.uint64(3)), 0.25)
    made, _, _, oz, w = _compare_event(d, n, 0.0, 1.0, 0.5, 0.0, second, energy, tables, 0, 2)
    assert made
    assert_same_bits(w, 0.5)
    scale = (1.0 + energy / _MC2_KEV) * math.acos(-oz) / 2.0
    for u_ref, survives in ((scale / 2.0, False), (scale, False), (scale * 2.0, True)):
        made, *_ = _compare_event(d, n, 0.0, 1.0, 0.5, u_ref, second, energy, tables, 0, 2)
        assert made == survives

    # Counter 1 is exactly zero, giving mu = 0. A perpendicular target
    # with this cosine cutoff yields a zero-width arc at the band endpoint.
    endpoint = np.uint64(0xC3910C8D016B07D6)
    assert_same_bits(_stream_uniform_scalar(endpoint, np.uint64(1)), 0.0)
    made, *_ = _compare_event(
        d, (1.0, 0.0, 0.0), 0.1, 1.0, 0.5, 0.0, endpoint, energy, tables, 0, 2
    )
    assert not made
