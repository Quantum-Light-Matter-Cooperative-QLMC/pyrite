"""Same-machine bit parity for the photon Rayleigh/Compton final-state samplers.

The material tables (coherent form factors, incoherent scattering functions,
``ComptonShells``) need downloaded EPDL data, so synthetic tables of the exact
shapes are built here and injected into the Python samplers with monkeypatch,
while the native twins take the same arrays directly.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from pyrite.materials.photon_cross_sections import EPDL_E_MAX_EV, EPDL_E_MIN_EV
from pyrite.montecarlo.transport import photon_scattering as scattering
from pyrite.montecarlo.transport.compton_profiles import ComptonShells
from pyrite.montecarlo.transport.photon_sampling import (
    MAX_REJECTIONS,
    UniformDraws,
    clipped_factor_table,
    cumulative_weights,
    incident_ray,
    scatter_direction,
    select_interval,
)
from pyrite.montecarlo.transport.photon_scattering import (
    _compton_proposal,
    _doppler_energy,
    _doppler_ratio,
    _profile_cdf,
    _profile_inverse,
    _projected_momentum,
    _shell_support,
    sample_compton,
    sample_rayleigh,
)
from tests.helpers.native_parity import assert_same_bits

# Synthetic lin-lin tables of the exact shapes of the EPDL knot tables.
FORM_X = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
FORM_F = np.array([8.0, 7.5, 6.0, 4.0, 2.0, 0.8, 0.2])
S_X = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0])
S_F = np.array([0.0, 0.8, 2.0, 4.5, 7.0, 8.0])
# Synthetic EADL-shaped shells: one K shell at 9000 eV, plus outer shells.
SHELLS = ComptonShells(
    np.array([1, 2, 3, 11], dtype=np.int64),
    np.array([2.0, 2.0, 4.0, 6.0]),
    np.array([5.0, 40.0, 500.0, 9000.0]),
    np.array([0.6, 0.5, 0.25, 0.05]),
)

RAYS = [
    np.array([0.0, 0.0, 1.0]),
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([1.0, 2.0, -2.0]) / 3.0,
    np.array([-2.0, 1.0, 2.0]) / 3.0,
]


@pytest.fixture
def patched(monkeypatch):
    """Inject the synthetic tables into the Python samplers."""
    monkeypatch.setattr(scattering, "coherent_form_factor_table", lambda element: (FORM_X, FORM_F))
    monkeypatch.setattr(
        scattering, "incoherent_scattering_function_table", lambda element: (S_X, S_F)
    )
    monkeypatch.setattr(scattering, "compton_shells", lambda element: SHELLS)


def _py_clipped(table, limit):
    return clipped_factor_table(table, limit)


def _native_clipped(table, limit):
    return _native.photon_clipped_factor_table(table[0], table[1], limit)


def _py_rayleigh(form_x, form_f, energy, ray, uniforms):
    return sample_rayleigh("X", energy, ray, uniforms)


def _py_compton(s_x, s_f, shells, energy, ray, uniforms):
    return sample_compton("X", energy, ray, uniforms)


def _native_compton(s_x, s_f, shells, energy, ray, uniforms):
    return _native.photon_sample_compton(
        s_x,
        s_f,
        shells.designators,
        shells.electrons,
        shells.binding_energy_eV,
        shells.profile_j0_au,
        energy,
        ray,
        uniforms,
    )


def _call_both(native_fn, python_fn, *args):
    """Call both sides; assert the same exception type (and message) or return both."""
    try:
        py_exc = None
        py_result = python_fn(*args)
    except Exception as exc:  # comparing exception kinds is the point
        py_result, py_exc = None, exc
    try:
        native_exc = None
        native_result = native_fn(*args)
    except Exception as exc:
        native_result, native_exc = None, exc
    if py_exc is not None or native_exc is not None:
        assert type(native_exc) is type(py_exc), (native_exc, py_exc)
        if isinstance(py_exc, (ValueError, RuntimeError)):
            assert str(native_exc) == str(py_exc), (native_exc, py_exc)
        return None
    return native_result, py_result


def _assert_event_same_bits(native, event):
    """Compare a native PhotonScatter tuple with the Python dataclass."""
    assert native[5] == event.draws_used
    assert native[7] == event.subshell_designator
    for index, field in (
        (0, "photon_energy_eV"),
        (2, "electron_energy_eV"),
        (4, "one_minus_cosine"),
        (6, "binding_energy_eV"),
    ):
        assert_same_bits(native[index], getattr(event, field))
    assert_same_bits(native[1], event.photon_direction)
    if event.electron_direction is None:
        assert native[3] is None
    else:
        assert_same_bits(native[3], event.electron_direction)


def test_constants_match_the_python_bit_patterns():
    assert _native.photon_max_rejections() == MAX_REJECTIONS
    assert_same_bits(_native.photon_epdl_e_min_ev(), EPDL_E_MIN_EV)
    assert_same_bits(_native.photon_epdl_e_max_ev(), EPDL_E_MAX_EV)
    assert_same_bits(_native.photon_hc_ev_ang(), HC_EV_ANG)
    assert_same_bits(_native.photon_alpha_fs(), ALPHA_FS)
    assert_same_bits(_native.photon_m_e_ev(), M_E_EV)
    assert_same_bits(_native.photon_d1(), scattering._D1)
    assert_same_bits(_native.photon_d2(), scattering._D2)


def test_incident_ray_parity():
    energies = [
        1.0,
        1.0000000001,
        5.0e4,
        1.0e11,
        0.999,
        1.0e11 * 1.0000001,
        0.0,
        -5.0,
        np.nan,
        np.inf,
    ]
    directions = [
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -2.0]) / 3.0,
        np.array([0.0, 0.0, 2.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([np.nan, 0.0, 1.0]),
        np.array([1.0, 0.0]),
    ]
    for energy in energies:
        for ray in directions:
            both = _call_both(_native.photon_incident_ray, incident_ray, energy, ray)
            if both is not None:
                assert_same_bits(both[0], both[1])


def test_clipped_factor_table_parity():
    tables = [
        (FORM_X, FORM_F),
        (np.array([1.0, 2.0]), np.array([3.0, 4.0])),
        (np.array([0.0, 1.0, 2.0]), np.array([1.0, -1.0, 2.0])),
        (np.array([0.0, 1.0, 2.0]), np.array([1.0, np.nan, 2.0])),
    ]
    limits = [0.0, 1e-9, 0.25, 0.3, 1.0, 2.0, 8.0, 100.0, 1e9]
    for table in tables:
        for limit in limits:
            both = _call_both(_native_clipped, _py_clipped, table, limit)
            if both is not None:
                assert_same_bits(both[0][0], both[1][0])
                assert_same_bits(both[0][1], both[1][1])


def test_cumulative_weights_and_select_interval_parity():
    rng = np.random.default_rng(11)
    weight_sets = [
        np.array([1.0, 2.0, 3.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.5]),
        np.array([0.0]),
        np.array([]),
        np.array([1.0, -1.0]),
        np.array([np.nan, 1.0]),
        np.array([1e308, 1e308]),
        np.array([0.0, 0.0]),
        rng.random(30),
    ]
    for weights in weight_sets:
        with np.errstate(over="ignore"):
            both = _call_both(_native.photon_cumulative_weights, cumulative_weights, weights)
        if both is not None:
            assert_same_bits(both[0], both[1])
            draws = np.concatenate(([0.0, np.nextafter(1.0, 0.0)], rng.random(20)))
            for draw in draws:
                both_slot = _call_both(
                    _native.photon_select_interval, select_interval, both[1], draw
                )
                if both_slot is not None:
                    assert both_slot[0] == both_slot[1]


def test_scatter_direction_parity():
    rng = np.random.default_rng(21)
    deltas = np.concatenate(([0.0, 1e-300, 0.5, 1.0, 1.9999999999999998, 2.0], rng.random(20)))
    azimuths = np.concatenate(([0.0, np.pi / 2, 2 * np.pi], rng.uniform(0, 2 * np.pi, 20)))
    for ray in RAYS:
        for delta in deltas:
            for azimuth in azimuths:
                both = _call_both(
                    _native.photon_scatter_direction, scatter_direction, ray, delta, azimuth
                )
                if both is not None:
                    assert_same_bits(both[0][0], both[1][0])
                    assert_same_bits(both[0][1], both[1][1])
                    assert not both[0][0].flags.writeable
                    assert not both[1][0].flags.writeable


def test_scatter_direction_parity_dense_small_azimuths():
    """NumPy calls libm ``sin`` and ``cos`` separately; a merged Darwin
    ``__sincos_stret`` sine differs for about 1.4 % of arguments in [0, 1)."""
    for azimuth in np.linspace(0.0, 1.0, 1024, endpoint=False):
        both = _call_both(
            _native.photon_scatter_direction, scatter_direction, RAYS[3], 0.5, azimuth
        )
        assert both is not None
        assert_same_bits(both[0][0], both[1][0])
        assert_same_bits(both[0][1], both[1][1])


def test_compton_proposal_parity_both_mixture_branches():
    rng = np.random.default_rng(31)
    for alpha in (1e-8, 1e-3, 0.0979, 0.5, 1.0, 195.7):
        logarithm = np.log1p(2 * alpha)
        width = -np.expm1(-2 * logarithm)
        threshold = logarithm / (logarithm + width / 2)
        uniforms = np.concatenate(
            (
                [0.0, threshold, np.nextafter(threshold, 0.0), np.nextafter(threshold, 1.0)],
                rng.random(2 * 400),
            )
        )
        for start in range(0, uniforms.size - 1, 2):
            pair = uniforms[start : start + 2]
            draws = UniformDraws(pair)
            expected = _compton_proposal(alpha, draws)
            got = _native.photon_compton_proposal(alpha, pair)
            assert got[2] == draws.count == 2
            assert_same_bits(got[:2], expected)


def test_profile_and_root_helpers_parity():
    rng = np.random.default_rng(41)
    momenta = np.concatenate(
        (
            [-np.inf, -10.0, -1.0, -1e-9, -0.0, 0.0, 1e-9, 1.0, 10.0, np.inf, np.nan],
            rng.uniform(-50, 50, 200),
        )
    )
    levels = np.concatenate(
        (
            [
                -1.0,
                0.0,
                1e-300,
                0.25,
                0.4999999999999999,
                0.5,
                0.75,
                np.nextafter(1.0, 0.0),
                1.0,
                1.5,
                np.nan,
            ],
            rng.random(200),
        )
    )
    for j0 in (0.01, 0.25, 0.6, 3.0):
        for momentum in momenta:
            assert_same_bits(_native.photon_profile_cdf(j0, momentum), _profile_cdf(j0, momentum))
        for level in levels:
            assert_same_bits(_native.photon_profile_inverse(j0, level), _profile_inverse(j0, level))
    for tau in (0.0, 1e-12, 0.5, 0.99, 1.0):
        for tau_c in (0.2, 0.8, 1.0):
            for delta in (0.0, 1e-12, 1.0, 2.0):
                both = _call_both(
                    _native.photon_projected_momentum,
                    _projected_momentum,
                    tau,
                    tau_c,
                    delta,
                )
                if both is not None:
                    assert_same_bits(both[0], both[1])
    # momentum = ±1/tau_c makes the quadratic's A coefficient exactly zero.
    for tau_c in (0.5, 0.8, 0.95):
        for delta in (0.5, 1.0, 2.0):
            for tau_max in (0.9, 1.0):
                for momentum in (
                    0.0,
                    1.0 / tau_c,
                    -1.0 / tau_c,
                    1e-9,
                    -1e-9,
                    5.0,
                    -5.0,
                    np.inf,
                    -np.inf,
                    np.nan,
                    *rng.uniform(-20, 20, 50),
                ):
                    both = _call_both(
                        _native.photon_doppler_ratio,
                        _doppler_ratio,
                        momentum,
                        tau_c,
                        delta,
                        tau_max,
                    )
                    if both is not None:
                        assert_same_bits(both[0], both[1])


def test_shell_support_zero_binding_and_zero_angle():
    # binding = 0 at delta = 0 makes scale exactly 0, so highest = lowest and
    # the shell weight is 0 (the `else lowest` branch of _shell_support).
    shells = ComptonShells(
        np.array([1], dtype=np.int64), np.array([2.0]), np.array([0.0]), np.array([0.5])
    )
    alpha = 1.0e4 / M_E_EV
    for delta in (0.0, 1e-12, 2.0):
        native_support = _native.photon_shell_support(
            1.0e4, alpha, delta, shells.electrons, shells.binding_energy_eV, shells.profile_j0_au
        )
        py_support = _shell_support(1.0e4, alpha, delta, shells)
        if py_support is None:
            assert native_support is None
        else:
            assert native_support is not None
            assert_same_bits(native_support[0], py_support[0])
            assert_same_bits(native_support[1], py_support[1])


def test_shell_support_and_doppler_energy_parity():
    rng = np.random.default_rng(51)
    energies = [
        1.0,
        4.9,
        5.0,
        5.1,
        40.0,
        500.0,
        9000.0,
        9000.1,
        9050.0,
        1.0e4,
        1.0e5,
        1.0e8,
        1.0e11,
    ]
    for energy in energies:
        alpha = energy / M_E_EV
        for delta in (0.0, 1e-9, 0.25, 1.0, 1.9999999999999998, 2.0):
            py_support = _shell_support(energy, alpha, delta, SHELLS)
            native_support = _native.photon_shell_support(
                energy,
                alpha,
                delta,
                SHELLS.electrons,
                SHELLS.binding_energy_eV,
                SHELLS.profile_j0_au,
            )
            if py_support is None:
                assert native_support is None
                continue
            assert native_support is not None
            assert_same_bits(native_support[0], py_support[0])
            assert_same_bits(native_support[1], py_support[1])
            # Doppler energy on this support, several tapes per (energy, delta).
            for _ in range(4):
                uniforms = rng.random(64)
                draws = UniformDraws(uniforms)
                expected = _doppler_energy(energy, alpha, delta, SHELLS, py_support, draws)
                got = _native.photon_doppler_energy(
                    energy,
                    alpha,
                    delta,
                    SHELLS.electrons,
                    SHELLS.binding_energy_eV,
                    SHELLS.profile_j0_au,
                    np.asarray(py_support[0]),
                    py_support[1],
                    uniforms,
                )
                assert got[1] == expected[1]
                assert got[2] == draws.count
                assert_same_bits(got[0], expected[0])


def test_sample_rayleigh_parity(patched):
    rng = np.random.default_rng(61)
    for energy in (1.0, 100.0, 5.0e4, 1.0e8, 1.0e11):
        for ray in RAYS[:3]:
            for _ in range(12):
                uniforms = rng.random(64)
                event = sample_rayleigh("X", energy, ray, uniforms)
                got = _native.photon_sample_rayleigh(FORM_X, FORM_F, energy, ray, uniforms)
                _assert_event_same_bits(got, event)
    # Tapes whose first proposals reject several times before accepting:
    # slot ~ 1 picks the last interval, x-draw 1/2 lands mid-interval where
    # the interpolated form factor is far below the envelope, accept-draw ~ 1.
    reject_triple = np.array([np.nextafter(1.0, 0.0), 0.5, np.nextafter(1.0, 0.0)])
    for energy in (5.0e4, 1.0e8):
        for seed in range(6):
            tape = np.random.default_rng(1000 + seed).random(64)
            tape[: 3 * len(reject_triple)] = np.tile(reject_triple, 3)
            event = sample_rayleigh("X", energy, RAYS[3], tape)
            got = _native.photon_sample_rayleigh(FORM_X, FORM_F, energy, RAYS[3], tape)
            _assert_event_same_bits(got, event)
            assert event.draws_used > 4


def test_sample_rayleigh_rejection_budget_and_uniform_errors(patched, monkeypatch):
    # Repeating (slot ~ 1, x-draw 1/2, accept-draw ~ 1) always rejects: at the
    # last interval the interpolated form factor stays far below the envelope.
    reject_tape = np.tile(
        np.array([np.nextafter(1.0, 0.0), 0.5, np.nextafter(1.0, 0.0)]), MAX_REJECTIONS + 3
    )
    with pytest.raises(RuntimeError, match="Rayleigh rejection budget exhausted"):
        _native.photon_sample_rayleigh(FORM_X, FORM_F, 1.0e5, RAYS[0], reject_tape)
    monkeypatch.setattr(scattering, "MAX_REJECTIONS", 1_000)
    with pytest.raises(RuntimeError, match="Rayleigh rejection budget exhausted"):
        sample_rayleigh("X", 1.0e5, RAYS[0], reject_tape[: 3 * 1_000 + 8])
    for bad in ([], [np.nan], [-0.1], [1.0], [0.5, np.inf]):
        both = _call_both(
            _native.photon_sample_rayleigh,
            _py_rayleigh,
            FORM_X,
            FORM_F,
            1.0e5,
            RAYS[0],
            np.asarray(bad, dtype=float),
        )
        assert both is None
    # A valid tape truncated by one draw raises the exhaustion ValueError.
    tape = np.random.default_rng(77).random(64)
    event = sample_rayleigh("X", 1.0e5, RAYS[0], tape)
    both = _call_both(
        _native.photon_sample_rayleigh,
        _py_rayleigh,
        FORM_X,
        FORM_F,
        1.0e5,
        RAYS[0],
        tape[: event.draws_used - 1],
    )
    assert both is None


def test_sample_compton_parity(patched):
    rng = np.random.default_rng(71)
    energies = [40.0, 500.0, 9000.1, 9050.0, 2.0e4, 1.0e5, 511.0e3, 1.0e8, 1.0e11]
    for energy in energies:
        for ray in RAYS:
            for _ in range(8):
                uniforms = rng.random(96)
                both = _call_both(
                    _native_compton, _py_compton, S_X, S_F, SHELLS, energy, ray, uniforms
                )
                if both is not None:
                    _assert_event_same_bits(both[0], both[1])


def test_sample_compton_support_edges_and_errors(patched, monkeypatch):
    # Below every binding energy (or with an underflowed profile) the impulse
    # approximation has no final state.
    for energy in (1.0, 4.9, 5.1):
        both = _call_both(
            _native_compton, _py_compton, S_X, S_F, SHELLS, energy, RAYS[0], np.array([0.5])
        )
        assert both is None
    # An all-zero scattering function has no positive support.
    zeros = np.zeros_like(S_F)
    monkeypatch.setattr(
        scattering, "incoherent_scattering_function_table", lambda element: (S_X, zeros)
    )
    both = _call_both(
        _native_compton,
        _py_compton,
        S_X,
        zeros,
        SHELLS,
        1.0e5,
        RAYS[0],
        np.array([0.5]),
    )
    assert both is None
    monkeypatch.setattr(
        scattering, "incoherent_scattering_function_table", lambda element: (S_X, S_F)
    )
    # Invalid energies raise the shared EPDL-domain ValueError on both samplers.
    for energy in (0.0, np.nan, np.inf, 2.0e11):
        both = _call_both(
            _native_compton, _py_compton, S_X, S_F, SHELLS, energy, RAYS[0], np.array([0.5])
        )
        assert both is None
        both = _call_both(
            _native.photon_sample_rayleigh,
            _py_rayleigh,
            FORM_X,
            FORM_F,
            energy,
            RAYS[0],
            np.array([0.5]),
        )
        assert both is None
    # A non-unit direction raises the unit-vector ValueError.
    both = _call_both(
        _native_compton,
        _py_compton,
        S_X,
        S_F,
        SHELLS,
        1.0e5,
        np.array([0.0, 0.0, 2.0]),
        np.array([0.5]),
    )
    assert both is None
    # Invalid uniforms raise the shared ValueError.
    for bad in ([], [np.nan], [1.0], [-1e-9]):
        both = _call_both(
            _native_compton,
            _py_compton,
            S_X,
            S_F,
            SHELLS,
            1.0e5,
            RAYS[0],
            np.asarray(bad, dtype=float),
        )
        assert both is None
    # Angular rejection budget: near-one draws propose x ~ 0 where S(x) ~ 0.
    reject_tape = np.full(3 * MAX_REJECTIONS + 8, np.nextafter(1.0, 0.0))
    with pytest.raises(RuntimeError, match="Compton rejection budget exhausted"):
        _native_compton(S_X, S_F, SHELLS, 5.0e4, RAYS[0], reject_tape)
    monkeypatch.setattr(scattering, "MAX_REJECTIONS", 1_000)
    with pytest.raises(RuntimeError, match="Compton rejection budget exhausted"):
        sample_compton("X", 5.0e4, RAYS[0], reject_tape[: 3 * 1_000 + 8])
