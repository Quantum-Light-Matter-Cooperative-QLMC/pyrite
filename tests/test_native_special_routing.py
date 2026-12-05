"""Bitwise parity and backend routing for the remaining SciPy primitives."""

import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy import linalg, optimize, special

from pyrite import _native
from pyrite._util import native_special
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite._util.native_reference import calibrate
from pyrite.montecarlo.channeling import (
    axial_fiber_unraveling,
    axial_jump_instrument,
    axial_jump_unraveling,
    energy_ensemble,
    temporal_radiation,
)
from pyrite.montecarlo.channeling.axial_energy_mcwf import _radiation_bins, sample_electron_energies
from pyrite.montecarlo.spectrum import optical_finite_screen
from pyrite.montecarlo.spectrum.cxr import _mosaic_sampled
from pyrite.montecarlo.transport import (
    shell_gos,
    shell_oscillators,
    shell_partition,
    shell_sampling,
)
from tests.helpers.native_parity import assert_same_bits
from tests.montecarlo.channeling.test_channeling_energy_ensemble import _axial_fixture, _AxialConfig
from tests.montecarlo.collisions.test_shell_partition import _fixture_closure, _silicon_fixture
from tests.montecarlo.quantum.test_channeling_axial_jump_instrument import _scalar


@pytest.mark.parametrize("name", ["k0", "k1"])
def test_cephes_bessel_bits(name):
    xmin = np.finfo(float).smallest_subnormal
    x = np.concatenate(
        (
            np.arange(1, 33) * xmin,
            np.geomspace(xmin, 2.0, 8193),
            np.linspace(0.0, 2.0, 16_385),
            np.linspace(2.0, 750.0, 16_385),
            [np.nextafter(2.0, 0.0), np.nextafter(2.0, np.inf)],
            [-0.0, -1.0, -np.inf, np.inf, 1e300, np.nan],
            np.array([0xFFF8000000000065, 0x7FF0000000000025], dtype=np.uint64).view(np.float64),
        )
    )
    with np.errstate(all="ignore"):
        assert_same_bits(getattr(_native, f"special_{name}")(x), getattr(special, name)(x))


@pytest.mark.parametrize(("name", "x"), [("k0", 0.1), ("k1", 1.97)])
def test_bessel_follows_scipy_rounding_site(name, x):
    mask = _native.reference_mask()
    bit = dict(_native.reference_sites())["scipy"]
    fun = getattr(_native, f"special_{name}")
    x = np.array(x)
    try:
        _native.reference_set_mask(mask | bit)
        fused = fun(x)
        _native.reference_set_mask(mask & ~bit)
        plain = fun(x)
    finally:
        _native.reference_set_mask(mask)
    assert fused.view(np.uint64) != plain.view(np.uint64)
    assert_same_bits(fused if mask & bit else plain, getattr(special, name)(x))


def _trace(solve, objective, a, b, **options):
    points = []

    def traced(x):
        assert type(x) is float
        points.append(x)
        return objective(x)

    try:
        return solve(traced, a, b, **options), points
    except (ValueError, TypeError, RuntimeError, ZeroDivisionError) as error:
        return error, points


@pytest.mark.parametrize(
    ("objective", "bracket", "options"),
    [
        (lambda x: math.cos(x) - x, (0, 2), {}),
        (lambda x: x**3 - x - 1, (3, 1), dict(xtol=1e-14, rtol=1e-14)),
        (lambda x: x**3 - 0.1, (0, 2), dict(xtol=1e-300, rtol=1e-15, maxiter=500)),
        (lambda x: x, (-0.0, 1), dict(maxiter=0)),
        (lambda x: x - 1, (0, 1), dict(xtol=1e-8)),
        (lambda x: x, (-1, 2), dict(xtol=-1.2542332e-14, rtol=0, maxiter=-1)),
        (lambda x: x, (-1, 2), dict(xtol=-0.0)),
        (lambda x: x, (-1, 2), dict(rtol=1e-18, maxiter=-1)),
        (lambda x: x, (-1, 2), dict(maxiter=-1)),
        (lambda x: x, (-1, 2), dict(maxiter=1.5)),
        (lambda x: x, (-1, 2), dict(maxiter=2**40)),
        (lambda x: x, (-1, 2), dict(maxiter=0)),
        (lambda x: x * x - 2, (0, 2), dict(maxiter=1)),
        (lambda x: x * x + 1, (-1, 2), {}),
        (lambda x: np.nan, (-1, 2), {}),
        (lambda x: np.nan if x == 0 else x, (-1, 1), {}),
        (lambda x: 1 / x, (-1, 1), {}),
    ],
)
def test_brentq_root_trace_and_errors(objective, bracket, options):
    expected, ref_points = _trace(optimize.brentq, objective, *bracket, **options)
    actual, rust_points = _trace(_native.special_brentq, objective, *bracket, **options)
    assert_same_bits(rust_points, ref_points)
    if isinstance(expected, Exception):
        assert type(actual) is type(expected)
        assert str(actual) == str(expected)
        for name, value in vars(expected).items():
            assert_same_bits(getattr(actual, name), value)
    else:
        assert_same_bits(actual, expected)


def _hard_loss():
    material, closure = _fixture_closure(1e4)
    partition = shell_partition.partition_shell_rates(material, closure, 50.0)
    probabilities = partition.hard_channel_probabilities.ravel()
    # Select a nonzero close branch so sampling exercises its inverse integral.
    index = np.flatnonzero(probabilities[2::3])[0] * 3 + 2
    u_channel = (probabilities[:index].sum() + 0.5 * probabilities[index]) / probabilities.sum()
    loss = shell_sampling.sample_shell_hard_loss(material, partition, u_channel, 0.37)
    return loss.transfer_eV, loss.secondary_energy_eV, loss.local_deposit_eV


def _waiting(solve):
    def evolve(state, depth):
        return state * np.exp(-0.17 * depth)

    depth, state = solve(SimpleNamespace(evolve=evolve), np.array([1.0]), 0.31, 0.0, 9.0, 1.0, 1e-8)
    return depth, state[0]


def _outgoing_depth():
    model, window = _scalar()
    sample = axial_jump_instrument.sample_absorbing_outgoing(
        model, window.reshape(2, 2), 7.0, np.random.default_rng(172)
    )
    return (
        sample.depth_ang,
        *sample.position_index,
        *sample.momentum_index,
        sample.outgoing_weight,
        sample.rate_inv_ang,
    )


@pytest.mark.parametrize(
    ("owner", "run"),
    [
        (
            shell_oscillators,
            lambda: [osc.resonance_energy_eV for osc in _silicon_fixture().oscillators],
        ),
        (shell_gos, lambda: shell_gos.density_effect_correction(_silicon_fixture(), 1e10)),
        (shell_sampling, _hard_loss),
        (axial_fiber_unraveling, lambda: _waiting(axial_fiber_unraveling._waiting)),
        (axial_jump_unraveling, lambda: _waiting(axial_jump_unraveling._waiting_depth)),
        (axial_jump_instrument, _outgoing_depth),
    ],
    ids=["oscillator", "density-effect", "hard-loss", "fiber", "jump", "instrument"],
)
def test_real_brentq_objectives_and_callers(monkeypatch, owner, run):
    # Record the solves from the real caller, including its bracket and tolerances.
    def routed(*args, **options):
        value, points = _trace(native_special.brentq, *args, **options)
        solves.append((value, points))
        return value

    monkeypatch.setattr(owner, "brentq", routed)
    if hasattr(owner, "expm"):
        # The bounded Rust expm would change the objective; hold it fixed so the
        # comparison isolates the bit-exact Brent solver.
        monkeypatch.setattr(owner, "expm", linalg.expm)
    solves = []
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = run()
    reference_solves = solves.copy()
    assert reference_solves
    solves.clear()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert native_rounding_verified("scipy_brent")
    assert_same_bits(run(), expected)
    for (ref_root, ref_points), (rust_root, rust_points) in zip(
        reference_solves, solves, strict=True
    ):
        assert_same_bits(rust_root, ref_root)
        assert_same_bits(rust_points, ref_points)


def _sample_energies():
    dist = energy_ensemble.IncidentEnergyEnsemble(100.0, energy_spread_eV=17.0)
    return sample_electron_energies(dist, 20, seed=273, sampling="continuous")


def _axial_deposit():
    line = SimpleNamespace(
        initial=0, delta_eV=1.0, polarization=lambda rho: np.diag([0.75 * rho, 0.25 * rho])
    )
    catalog = SimpleNamespace(lines=[line], gamma=2.0, photon_energy_eV=lambda line: 103.0)
    levels = SimpleNamespace(unpack=lambda row: row)
    return _radiation_bins(
        np.array([[0.7], [0.5]]),
        levels,
        catalog,
        np.array([0.0, 3.0]),
        np.array([91.0, 102.0, 115.0]),
        2.0,
    )


def _ensemble_spectrum(monkeypatch):
    _axial_fixture(monkeypatch)
    app = ModuleType("pyrite.apps.axial_channeling")
    app._level_observable = lambda config: None
    app.axial_radiation = lambda diag: SimpleNamespace(
        catalog=SimpleNamespace(
            lines=[None], photon_energy_eV=lambda line: 103.0 * diag.config.kinetic_energy_eV / 1e6
        ),
        photons=lambda sample: np.array([0.6]),
        cumulative=np.array([[np.diag([0.75, 0.25])]]),
    )
    monkeypatch.setitem(sys.modules, app.__name__, app)
    ensemble = energy_ensemble.IncidentEnergyEnsemble(
        1e6, energy_nodes_eV=(1e6, 2e6), node_weights=(1.0, 2.0)
    )
    return energy_ensemble.axial_energy_spectrum(
        ensemble, _AxialConfig(), [90, 102, 117, 210], detector_sigma_eV=5.0
    ).photon_density_per_eV


def _screen_field():
    screen = optical_finite_screen.PECCircularScreen(0.6e-6, beta_x=0.19)
    return optical_finite_screen.circular_pec_transition_field(
        4.0, screen, nx=32, ny=32, dx_m=0.05e-6, dy_m=0.05e-6
    ).electric_xy_v_s_m


@pytest.mark.parametrize(
    ("run", "functions"),
    [
        (lambda _: _sample_energies(), {"ndtr", "ndtri"}),
        (lambda _: _axial_deposit(), {"ndtr"}),
        (_ensemble_spectrum, {"ndtr"}),
        (
            lambda _: temporal_radiation._deposit(
                np.array([1.2, 2.7]), np.array([[1.0, 2.0]]), np.array([0.0, 1.5, 4.0]), 0.6
            ),
            {"ndtr"},
        ),
        (lambda _: _mosaic_sampled.history_tilts(439, [5, 6, 8], 0.001, 17), {"ndtri"}),
        (lambda _: _screen_field(), {"k0", "k1"}),
    ],
    ids=["energy-draws", "axial-deposition", "ensemble", "temporal", "mosaic", "pec-screen"],
)
def test_real_special_callers(monkeypatch, run, functions):
    called = set()

    def record(name, native):
        def evaluate(x):
            called.add(name)
            return native(x)

        return evaluate

    for name in functions:
        attr = f"special_{name}"
        monkeypatch.setattr(_native, attr, record(name, getattr(_native, attr)))

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = run(monkeypatch)
    assert not called
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert native_rounding_verified("scipy")
    actual = run(monkeypatch)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    assert called == functions


@pytest.mark.parametrize("name", ["ndtr", "ndtri", "k0", "k1", "brentq"])
def test_masked_sites_and_selector(monkeypatch, name):
    site = "scipy_brent" if name == "brentq" else "scipy"
    args = (lambda x: x**2 - 2, 0.0, 2.0) if name == "brentq" else (0.37,)
    options = {"xtol": 1e-14} if name == "brentq" else {}
    evaluate = getattr(native_special, name)
    scipy = optimize if name == "brentq" else special
    expected = getattr(scipy, name)(*args, **options)
    calls = []
    original = getattr(_native, f"special_{name}")

    def native(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, f"special_{name}", native)
    for backend in ("numba", "  RuSt  "):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        actual = evaluate(*args, **options)
        assert type(actual) is type(expected)
        assert_same_bits(actual, expected)
    assert calls == [name]

    # An unavailable calibration is different from a verified plain rounding bit.
    monkeypatch.setattr("pyrite._util.native_reference._verified", calibrate() - {site})
    assert_same_bits(evaluate(*args, **options), expected)
    assert calls == [name]
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "invalid")
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND"):
        evaluate(*args, **options)


@pytest.mark.parametrize("name", ["ndtr", "ndtri", "k0", "k1"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ufunc_shape_dtype_and_strides(monkeypatch, name, dtype):
    x = np.linspace(0.1, 0.9, 24, dtype=dtype).reshape(4, 6)[:, ::-2].T
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    result = getattr(native_special, name)(x)
    expected = getattr(special, name)(x)
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    assert result.tobytes() == expected.tobytes()
