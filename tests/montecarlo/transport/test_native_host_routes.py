"""Host transport selectors preserve the reference bits and use the chosen kernel."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo import groove
from pyrite.montecarlo.transport import (
    batching,
    cone_split,
    layer_tables,
    scattering,
    shell_sampling,
    straggling,
)
from tests.helpers.native_parity import assert_same_bits
from tests.montecarlo.collisions.test_energy_loss_straggling import COMPOUNDS
from tests.montecarlo.transport.test_groove import MARCH_SPEC, SPEC, TP
from tests.montecarlo.transport.test_native_scattering_parity import (
    elsepa_tables as packed_elsepa_fixture,  # noqa: F401
)
from tests.montecarlo.transport.test_transport_diagnostics import CARBON


def _unexpected(*args, **kwargs):
    pytest.fail("the inactive kernel was called")


def _run_both(monkeypatch, call, references, bindings):
    with monkeypatch.context() as patch:
        patch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        for name in bindings:
            patch.setattr(_native, name, _unexpected)
        reference = call()
    with monkeypatch.context() as patch:
        patch.setenv("PYRITE_KERNEL_BACKEND", "rust")
        for owner, name in references:
            patch.setattr(owner, name, _unexpected)
        native = call()
    return native, reference


@pytest.mark.parametrize("secondary", [False, True])
def test_shell_world_directions(monkeypatch, secondary):
    loss = shell_sampling.ShellHardLoss(0, 14, "K", "close", 4000.0, 1800.0, 2200.0, 0.0, 0.0, None)
    collision = shell_sampling.ShellHardCollision(loss, 2200.0, 0.94, 1.2, 0.46, 1.2 + np.pi)
    if not secondary:
        collision = replace(collision, cos_secondary=None, secondary_azimuth_rad=None)
    incoming = np.array([0.3, -0.4, 0.5])
    incoming /= np.linalg.norm(incoming)

    native, reference = _run_both(
        monkeypatch,
        lambda: shell_sampling.shell_collision_world_directions(collision, tuple(incoming)),
        [(shell_sampling, "_rotate_direction_scalar")],
        ["geometry_rotate_direction_scalar"],
    )
    assert_same_bits(native.primary, reference.primary)
    assert all(type(value) is float for value in native.primary)
    if secondary:
        assert_same_bits(native.secondary, reference.secondary)
        assert all(type(value) is float for value in native.secondary)
    else:
        assert native.secondary is reference.secondary is None


def _strided(values):
    out = np.empty(2 * values.size, dtype=values.dtype)
    out[::2] = values
    return out[::2]


@pytest.mark.parametrize("model", ["mott", "elsepa", "sr"])
def test_flight_diagnostic_summary(monkeypatch, model, packed_elsepa_fixture):  # noqa: F811
    Z, J, k, coeff, cross = straggling.urban_element_table(CARBON)
    _, log_energy, log_rate, *_ = packed_elsepa_fixture
    group = (
        None,
        np.array([[2]], dtype=np.int32),
        np.array([[5]], dtype=np.int32),
        _strided(log_energy),
        _strided(log_rate),
    )
    native, reference = _run_both(
        monkeypatch,
        lambda: batching._flight_diagnostic_summary(
            [0.6, 5.01, 30.0],
            [1.5, 80.0, 20.0],
            [0, 1, 1],
            [0, 0, 0],
            [0.5, 5.0],
            [_strided(J)],
            [Z],
            [_strided(k)],
            [_strided(coeff)],
            [_strided(cross)],
            [np.array([CARBON[0][1] * 1e24])],
            model,
            group,
        ),
        [
            (batching, "_dEds_spliced_compound"),
            (batching, "_elsepa_rate_scalar"),
            (batching, "_sigma_browning_cm2"),
        ],
        [
            "stopping_spliced_compound",
            "scattering_elsepa_rate_scalar",
            "scattering_sigma_browning_cm2",
        ],
    )
    assert native.keys() == reference.keys()
    assert native.pop("n_flights") == reference.pop("n_flights") == 3
    for key, summary in native.items():
        assert summary.keys() == reference[key].keys()
        assert_same_bits(tuple(summary.values()), tuple(reference[key].values()))


def _cold_mott_tables():
    # Start both runs cold so cache hits cannot hide an incorrect selector.
    scattering._mott_alpha_from_table.cache_clear()
    scattering._native_mott_alpha_from_table.cache_clear()


def test_mott_layer_tables(monkeypatch):
    def build():
        _cold_mott_tables()
        tables = layer_tables.build_layer_tables([(0.0, 100.0, [("Si", 0.05)])], "mott", None)
        return (*tables[:6], *tables[6][0][0], *tables[7:-1], *tables[-1])

    native, reference = _run_both(
        monkeypatch, build, [(scattering, "_sigma_browning_cm2")], ["scattering_sigma_browning_cm2"]
    )
    for got, want in zip(native, reference, strict=True):
        assert np.asarray(got).dtype == np.asarray(want).dtype
        assert_same_bits(got, want)


def test_mott_alpha_table_owner(monkeypatch):
    # The scattering owner routes every caller, including _sample_cos_theta.
    def build():
        _cold_mott_tables()
        return scattering._mott_alpha_table("Si", 14)

    native, reference = _run_both(
        monkeypatch, build, [(scattering, "_sigma_browning_cm2")], ["scattering_sigma_browning_cm2"]
    )
    for got, want in zip(native, reference, strict=True):
        assert_same_bits(got, want)


@pytest.mark.parametrize("energy, step", [(0.6, 20.0), (30.0, 0.0), (120.0, 200.0)])
def test_urban_loss_moments(monkeypatch, energy, step):
    native, reference = _run_both(
        monkeypatch,
        lambda: straggling.urban_loss_moments_keV(COMPOUNDS["ws2"], energy, step, delta=0.15),
        [
            (straggling, "_dEds_spliced_element_scalar"),
            (straggling, "_urban_moments_element_scalar"),
        ],
        ["stopping_spliced_element", "urban_moments_element"],
    )
    assert all(type(value) is float for value in native)
    assert_same_bits(native, reference)


@pytest.mark.parametrize("count", [0, 16])
def test_weight_ladder(monkeypatch, count):
    rng = np.random.default_rng(4207)
    weights = np.exp2(rng.uniform(-9, 1, count))
    keys = rng.integers(0, 2**64, 2 * count, dtype=np.uint64)[::2]
    flights = rng.integers(-3, 1000, 2 * count, dtype=np.int32)[::2]
    native, reference = _run_both(
        monkeypatch,
        lambda: cone_split.weight_ladder(weights, keys, flights),
        [(cone_split, "_ladder_uniforms")],
        ["cone_split_ladder_uniforms"],
    )
    np.testing.assert_array_equal(native[0], reference[0], strict=True)
    assert native[1].dtype == reference[1].dtype == np.float64
    assert_same_bits(native[1], reference[1])


@pytest.mark.parametrize("transition", [None, "exit", "entry"])
def test_first_surface_event(monkeypatch, transition):
    p = [0.25 * MARCH_SPEC.spacing_ang, 0.0, 0.75 * MARCH_SPEC.depth_ang]
    d = np.array([1.0, 0.0, -0.2])
    d /= np.linalg.norm(d)
    native, reference = _run_both(
        monkeypatch,
        lambda: groove.first_surface_event(p, d, MARCH_SPEC, transition),
        [
            (groove, "_first_surface_event_scalar_numba"),
            (groove, "_groove_in_material_scalar_numba"),
        ],
        ["geometry_first_surface_event_scalar"],
    )
    assert type(native) is type(reference) is float
    assert_same_bits(native, reference)


def test_groove_binding_corpus():
    native = _native.geometry_first_surface_event_scalar
    reference = groove._first_surface_event_scalar_numba
    st, ct = np.sin(TP), np.cos(TP)
    h, period = SPEC.depth_ang, SPEC.spacing_ang
    # Horizontal inside/outside, parallel to either facet, no forward band,
    # starts on the band endpoints, and cancellation in the two-sided probe.
    rays = [
        (0.25 * period, z, dx, dz)
        for z in (-1.0, 0.0, 0.75 * h, h, np.nextafter(h, np.inf), 2.0 * h)
        for dx, dz in ((1.0, 0.0), (-1.0, 0.0), (st, ct), (ct, -st), (0.0, -1.0), (0.0, 1.0))
    ]
    rays += [
        (0.25 * period + 1e8 * period, 0.75 * h, -1.0, 0.0),
        (h * np.tan(TP), h + 1.0, 0.0, -1.0),
        (0.25 * period, np.nextafter(h, np.inf), 1.0, -16.0 * np.finfo(float).eps),
        (0.0, 0.0, 0.0, 0.0),
    ]
    rng = np.random.default_rng(4206)
    for spec in (SPEC, MARCH_SPEC):
        sample = rng.uniform((-2, -1, -1, -1), (3, 2, 1, 1), (128, 4))
        sample[:, 0] *= spec.spacing_ang
        sample[:, 1] *= spec.depth_ang
        for px, pz, dx, dz in [*rays, *sample]:
            for code in (0, 1, 2):
                args = px, pz, dx, dz, spec.spacing_ang, spec.depth_ang, st, ct, code
                assert_same_bits(native(*args), reference(*args))


@pytest.mark.parametrize(
    ("index", "value", "argument"),
    [
        (0, 1e100, "px"),
        (3, np.nan, "dz"),
        (4, 0.0, "spacing"),
        (8, 3, "transition_code"),
    ],
)
def test_groove_binding_rejects_invalid_arguments(index, value, argument):
    args = [1.0, 0.6, 1.0, 0.0, 2.0, 1.0, np.sin(TP), np.cos(TP), 0]
    args[index] = value
    with pytest.raises(ValueError, match=argument):
        _native.geometry_first_surface_event_scalar(*args)
