"""Bitwise parity for the host pair-production and annihilation kernels."""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import annihilation as ann
from pyrite.montecarlo.transport import pair_production as pair
from tests.helpers.native_parity import assert_same_bits

_KEYS = (*range(32), 97, 2**64 - 1, 2**97 + 3, 2**128 - 1)
_DIRECTIONS = np.array([[1.0, 0.0, -0.0], [-0.8, 0.16, 0.23], [0.11, -0.42, 0.8]])
_PHI2_CUTOFF_EV = 1_087_213.6591715217
_HEITLER_ENERGIES = (0.0, 1.0e-12, 0.1, 50.0, 511.0, 5.0e4, 1.0e9)


def _neighbours(value):
    return np.asarray([np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf)])


def _generators(key):
    rust = _native.NumpyGenerator.philox(key=key)
    python = np.random.Generator(np.random.Philox(key=key))
    if key % 2:
        # Exercise a partially consumed Philox block and a cached uint32.
        assert rust.integers(0, 2**32) == python.integers(0, 2**32)
    return rust, python


def _check_state(rust, python):
    got, want = rust.state(full=True), python.bit_generator.state
    assert got.keys() == want.keys()
    assert got["state"].keys() == want["state"].keys()
    for field in ("key", "counter"):
        assert got["state"][field].dtype == want["state"][field].dtype
        assert got["state"][field].tolist() == want["state"][field].tolist()
    assert got["buffer"].dtype == want["buffer"].dtype
    assert got["buffer"].tolist() == want["buffer"].tolist()
    for field in ("bit_generator", "buffer_pos", "has_uint32", "uinteger"):
        assert got[field] == want[field]


def _position(rng):
    state = rng.bit_generator.state
    return 4 * (int(state["state"]["counter"][0]) - 1) + state["buffer_pos"]


def _pair_cases(*, sampling=False):
    # The host formulas are smooth at b=1 and F0=0. The two phi terms can
    # actually switch between zero and positive just above threshold for Z=99.
    return (
        (1, np.nextafter(pair.PAIR_THRESHOLD_EV, np.inf)),
        (99, np.nextafter(pair.PAIR_THRESHOLD_EV, np.inf)),
        *(() if sampling else [(99, energy) for energy in _neighbours(_PHI2_CUTOFF_EV)]),
        (99, 1_087_230.0),  # phi1 is clipped, phi2 is positive
        *[(99, energy) for energy in _neighbours(1_087_254.3670168063)],
        *[(1, energy) for energy in _neighbours(7_349_541.988806602)],
        *[
            (99, energy)
            for energy in _neighbours(2 * pair._screening_radius(99) * pair._ELECTRON_REST_EV)
        ],
        (13, 2.0e6),
        (82, 1.0e8),
    )


def test_pair_corrections_match_python():
    for z in range(1, 100):
        assert_same_bits(_native.pair_production_screening_radius(z), pair._screening_radius(z))
        assert_same_bits(_native.pair_production_coulomb_correction(z), pair._coulomb_correction(z))
    for z, energy in _pair_cases():
        kappa = float(energy) / pair._ELECTRON_REST_EV
        assert_same_bits(
            _native.pair_production_low_energy_correction(kappa, z),
            pair._low_energy_correction(kappa, z),
        )


def test_pair_phi_and_density_match_python():
    for z, energy in _pair_cases():
        kappa = float(energy) / pair._ELECTRON_REST_EV
        lo = 1.0 / kappa
        eps = np.r_[_neighbours(lo), _neighbours(1.0 - lo), 0.2, 0.5, 0.8].reshape(3, 3)
        assert_same_bits(_native.pair_production_phi(eps, kappa, z), pair._phi(eps, kappa, z))
        assert_same_bits(_native.pair_production_phi(0.5, kappa, z), pair._phi(0.5, kappa, z))
        assert_same_bits(
            _native.pair_production_pair_reduced_energy_density(eps, energy, z),
            pair.pair_reduced_energy_density(eps, energy, z),
        )
    empty = np.empty((0, 2))
    assert_same_bits(
        _native.pair_production_pair_reduced_energy_density(empty, 2.0e6, 1),
        pair.pair_reduced_energy_density(empty, 2.0e6, 1),
    )


def test_pair_polar_cosine_and_rotation_match_python():
    energy = np.array([[-0.0], [1.0e-16], [511.0], [1.0e6], [1.0e12]])
    u = np.array([0.0, 0.125, 0.5, np.nextafter(1.0, 0.0), 1.0])
    assert_same_bits(
        _native.pair_production_sample_pair_polar_cosine(energy, u),
        pair.sample_pair_polar_cosine(energy, u),
    )
    for x in _neighbours(0.9):
        direction = np.array([x, np.sqrt(1.0 - x * x), -0.0])
        for cosine in (1.0, -1.0, -0.0, 0.8, np.nextafter(1.0, np.inf)):
            for phi in (-0.0, 1.3, np.pi):
                assert_same_bits(
                    _native.pair_production_rotate(direction, cosine, phi),
                    pair._rotate(direction, cosine, phi),
                )


def test_pair_sampler_rejection_branches_and_states():
    branches = set()
    for z, energy in _pair_cases(sampling=True):
        kappa = float(energy) / pair._ELECTRON_REST_EV
        phi1, phi2 = pair._phi(0.5, kappa, z)
        one = 2.0 / 3.0 * (0.5 - 1.0 / kappa) ** 2 * float(phi1)
        two = float(phi2)
        for key in _KEYS:
            rust, python = _generators(key)
            before = _position(python)
            reference = np.random.Generator(np.random.Philox(key=key))
            reference.bit_generator.state = python.bit_generator.state
            expected = pair.sample_pair_reduced_energy(energy, z, python)
            actual = _native.pair_production_sample_pair_reduced_energy(energy, z, rust)
            assert_same_bits(actual, expected)
            _check_state(rust, python)
            used = _position(python) - before
            if one + two <= 0.0:
                assert used == 1
                branches.add("flat")
            else:
                assert used % 3 == 0
                draws = reference.random(used)
                branches.add("cubic" if draws[-3] < one / (one + two) else "linear")
                if used > 3:
                    branches.add("rejected")
    assert branches == {"flat", "cubic", "linear", "rejected"}


def test_pair_rejection_limit_advances_the_same_stream():
    # On the positive side of the phi2 clipping boundary only a tiny interval
    # around eps=1/2 accepts. This Philox key reaches the host's proposal cap.
    energy = np.nextafter(_PHI2_CUTOFF_EV, -np.inf)
    rust, python = _generators(0)
    before = _position(python)
    with pytest.raises(RuntimeError, match="did not converge"):
        pair.sample_pair_reduced_energy(energy, 99, python)
    with pytest.raises(RuntimeError, match="did not converge"):
        _native.pair_production_sample_pair_reduced_energy(energy, 99, rust)
    assert _position(python) - before == 3 * pair._MAX_REJECTIONS
    _check_state(rust, python)


def test_pair_products_and_states():
    with np.errstate(invalid="ignore"):
        for z, energy in _pair_cases(sampling=True):
            for i, key in enumerate(_KEYS):
                direction = _DIRECTIONS[i % len(_DIRECTIONS)].copy()
                rust, python = _generators(key)
                expected = pair.sample_pair(energy, z, direction, python)
                electron, positron, electron_direction, positron_direction = (
                    _native.pair_production_sample_pair(energy, z, direction, rust)
                )
                assert_same_bits((electron, positron), (expected.electron_eV, expected.positron_eV))
                assert_same_bits(electron_direction, expected.electron_direction)
                assert_same_bits(positron_direction, expected.positron_direction)
                _check_state(rust, python)


@pytest.mark.parametrize("in_flight", [False, True])
def test_lineage_keys_match_python(in_flight):
    parent = np.array([[0], [761], [2**63], [2**64 - 1]], dtype=np.uint64)
    ordinal = np.array([0, 19, 2**64 - 1], dtype=np.uint64)
    for left, right in [(parent, ordinal), (parent, 7), (2**64 - 1, 2**64 - 1)]:
        got = _native.pair_production_pair_photon_stream_key(left, right)
        want = pair.pair_photon_stream_key(left, right)
        assert np.asarray(got).tolist() == np.asarray(want).tolist()
        got = _native.annihilation_annihilation_stream_keys(left, right, in_flight=in_flight)
        want = ann.annihilation_stream_keys(left, right, in_flight=in_flight)
        assert np.asarray(got).tolist() == np.asarray(want).tolist()
        if isinstance(got, np.ndarray):
            assert got.dtype == np.uint64


def test_heitler_helpers_match_python():
    energies = np.array([*_HEITLER_ENERGIES, -0.0]).reshape(2, 4)
    g = ann._gamma(energies)
    assert_same_bits(_native.annihilation_gamma(energies), g)
    assert_same_bits(_native.annihilation_zeta_min(g), ann._zeta_min(g))
    assert_same_bits(
        _native.annihilation_heitler_cross_section_ang2(energies),
        ann.heitler_cross_section_ang2(energies),
    )
    for energy in _HEITLER_ENERGIES[1:]:
        g = float(ann._gamma(energy))
        lo = ann._zeta_min(g)
        zeta = np.r_[_neighbours(lo), _neighbours(0.5), -0.0, 0.25, 1.0].reshape(3, 3)
        assert_same_bits(_native.annihilation_gamma(energy), g)
        assert_same_bits(_native.annihilation_zeta_min(g), lo)
        assert_same_bits(_native.annihilation_s(0.5, g), ann._S(0.5, g))
        with np.errstate(divide="ignore", invalid="ignore"):
            assert_same_bits(_native.annihilation_s(zeta, g), ann._S(zeta, g))
        assert_same_bits(
            _native.annihilation_heitler_zeta_density(zeta, energy),
            ann.heitler_zeta_density(zeta, energy),
        )


def test_heitler_zeta_and_states():
    attempts = set()
    for energy in _HEITLER_ENERGIES:
        for key in _KEYS:
            rust, python = _generators(key)
            before = _position(python)
            assert_same_bits(
                _native.annihilation_sample_heitler_zeta(energy, rust),
                ann.sample_heitler_zeta(energy, python),
            )
            _check_state(rust, python)
            attempts.add((_position(python) - before) // 2)
    assert min(attempts) == 1
    assert max(attempts) > 2


def test_heitler_photons_and_states():
    with np.errstate(invalid="ignore"):
        for energy in _HEITLER_ENERGIES:
            for i, key in enumerate(_KEYS):
                direction = _DIRECTIONS[i % len(_DIRECTIONS)].copy()
                rust, python = _generators(key)
                got = _native.annihilation_sample_heitler(energy, direction, rust)
                want = ann.sample_heitler(energy, direction, python)
                assert_same_bits(got[0], want[0])
                assert_same_bits(got[1], want[1])
                _check_state(rust, python)


def test_at_rest_directions_and_states():
    for key in _KEYS:
        rust, python = _generators(key)
        assert_same_bits(
            _native.annihilation_sample_at_rest_directions(rust),
            ann.sample_at_rest_directions(python),
        )
        _check_state(rust, python)


def test_at_rest_pole_signed_zero_and_state():
    python = np.random.Generator(np.random.Philox(key=17))
    state = python.bit_generator.state
    state["buffer_pos"] = 2
    state["buffer"][2:] = 0
    python.bit_generator.state = state
    rust = _native.NumpyGenerator.philox_from_state(state)
    assert_same_bits(
        _native.annihilation_sample_at_rest_directions(rust),
        ann.sample_at_rest_directions(python),
    )
    _check_state(rust, python)


def test_heitler_rejection_limit_and_zero_division_states():
    rust, python = _generators(1)
    before = _position(python)
    for sampler, rng in [
        (ann.sample_heitler_zeta, python),
        (_native.annihilation_sample_heitler_zeta, rust),
    ]:
        with np.errstate(invalid="ignore"):
            with pytest.raises(RuntimeError, match="did not converge"):
                sampler(-ann.ELECTRON_REST_KEV, rng)
        with pytest.raises(ZeroDivisionError):
            sampler(np.inf, rng)
    assert _position(python) - before == 2 * ann._MAX_REJECTIONS
    _check_state(rust, python)


def test_optical_depth_single_and_batched_rows():
    e0 = np.geomspace(1.0e-9, 1.0e9, 129)
    e1 = e0 * np.linspace(1.0, 0.5, e0.size)
    length = np.linspace(0.0, 4.0, e0.size)
    density = np.linspace(0.01, 0.3, e0.size)
    fraction = np.linspace(0.0, 1.0, e0.size)
    for selection in (slice(0), slice(None), *(slice(i, i + 1) for i in range(e0.size))):
        args = tuple(x[selection].copy() for x in (e0, e1, length, density))
        for f in (0.5, fraction[selection].copy()):
            assert_same_bits(
                _native.annihilation_row_optical_depth(*args, fraction=f),
                ann.row_optical_depth(*args, fraction=f),
            )
        assert_same_bits(
            _native.annihilation_row_optical_depth(*args), ann.row_optical_depth(*args)
        )


def test_zero_dimensional_power_matches_numpy():
    eps = 0.8436457070788544
    for value in (eps, np.array(eps), np.array([eps])):
        assert_same_bits(
            _native.pair_production_pair_reduced_energy_density(value, 1.0e8, 82),
            pair.pair_reduced_energy_density(value, 1.0e8, 82),
        )
    g = 2.4634702811902125
    for value in (g, np.array(g), np.array([g])):
        assert_same_bits(_native.annihilation_s(0.91, value), ann._S(0.91, value))


def test_signed_zero_and_nan_follow_numpy():
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = np.array([0.0, -0.0, 1.0, np.nan])
        assert_same_bits(_native.pair_production_phi(eps, 3.0, 8), pair._phi(eps, 3.0, 8))
        for direction, cosine in [(np.zeros(3), -0.0), (_DIRECTIONS[0], np.nan)]:
            assert_same_bits(
                _native.pair_production_rotate(direction, cosine, 0.0),
                pair._rotate(direction, cosine, 0.0),
            )
        for zeta in (np.float64(0.0), np.array([0.0, -0.0, np.nan])):
            assert_same_bits(_native.annihilation_s(zeta, 1.0), ann._S(zeta, 1.0))


def test_array_contracts_and_sampler_errors():
    with pytest.raises(ValueError, match="eps"):
        _native.pair_production_phi(np.ones((2, 3), order="F"), 2.5, 13)
    with pytest.raises(ValueError, match="kinetic_kev"):
        _native.annihilation_gamma(np.array([511], dtype=np.int64))
    with pytest.raises(ValueError, match="uniform"):
        _native.pair_production_sample_pair_polar_cosine(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="photon_ordinal"):
        _native.pair_production_pair_photon_stream_key(1, np.ones(3, dtype=np.int64))
    with pytest.raises(ValueError, match="direction"):
        _native.pair_production_rotate(np.ones(6)[::2], 1.0, 0.0)
    with pytest.raises(ValueError, match="direction"):
        _native.pair_production_rotate(np.ones((3, 1)), 1.0, 0.0)
    with pytest.raises(ValueError, match="e_start_kev"):
        _native.annihilation_row_optical_depth(np.ones((2, 2)), np.ones(2), 1.0, 1.0)
    with pytest.raises(ZeroDivisionError):
        _native.pair_production_low_energy_correction(-0.0, 1)
    with pytest.raises(ZeroDivisionError):
        _native.annihilation_s(-0.0, 1.0)
    with pytest.raises(ZeroDivisionError):
        _native.annihilation_heitler_zeta_density(np.array([0.5]), 0.0)
    rust, python = _generators(1)
    for sampler, rng in [
        (pair.sample_pair_reduced_energy, python),
        (_native.pair_production_sample_pair_reduced_energy, rust),
    ]:
        with pytest.raises(ValueError, match="above 2"):
            sampler(pair.PAIR_THRESHOLD_EV, 13, rng)
        with pytest.raises(ValueError, match="Z=1..99"):
            sampler(2.0e6, 100, rng)
    _check_state(rust, python)
