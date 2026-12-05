"""The private ``PYRITE_KERNEL_BACKEND`` CPU kernel-backend selector.

``PYRITE_KERNEL_BACKEND=numba|rust`` picks the implementation behind the CPU
transport dispatch points (see ``transport/_kernel_backend.py``). These tests
pin the environment parsing, the per-axis routing (native for every axis
combination ``validate_core_axes`` accepts, generated here from that validator
rather than listed by hand), signature equality against each Numba core, and
end-to-end bit-identity of full seeded simulations on both backends.
"""

import inspect
import itertools

import numpy as np
import pytest

import pyrite._native as native
from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.groove import blazed_groove_spec
from pyrite.montecarlo.transport import (
    PerElectronTransportConfig,
    TransportLUTConfig,
    _kernel_backend,
    core_specializations,
    cores,
    host_pass,
    shell_transport,
)
from pyrite.montecarlo.transport import (
    _simulate_trajectories as simulate,
)
from pyrite.montecarlo.transport.cone_split import ConeSplit, _ConeSplitPass
from pyrite.montecarlo.transport.core_adapters import validate_core_axes
from pyrite.montecarlo.transport.mixed_elastic import MixedElasticParameters

BACKEND_ENV = "PYRITE_KERNEL_BACKEND"

BASE = dict(
    E0_keV=25.0,
    E_cut_keV=5.0,
    Ne=8,
    seed=19,
    max_steps=600,
    element="C",
    n_atoms_per_ang3=0.1136,
    thickness_ang=2_000.0,
    elastic_model="sr",
    transport_lut_config=TransportLUTConfig(enabled=False),
    radiative_model="uncoupled",
    per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=3),
)

#: The seven core axes, in the ``_NATIVE_CPU_CORES`` key order.
_AXIS_NAMES = ("grooved", "per_electron", "lut", "inelastic", "radiative", "cone_split", "mixed")


def _accepted(axes):
    try:
        validate_core_axes(**axes)
    except ValueError:
        return False
    return True


def _all_axes():
    for bits in itertools.product((False, True), repeat=len(_AXIS_NAMES)):
        yield dict(zip(_AXIS_NAMES, bits, strict=True))


#: Every axis combination ``validate_core_axes`` accepts: the selector must
#: route each of them to its ``pyrite._native`` core under ``rust``.
SUPPORTED_AXES = tuple(axes for axes in _all_axes() if _accepted(axes))

#: Valid combinations the Rust core does not implement -- must stay empty.
UNPORTED_AXES = tuple(
    axes for axes in SUPPORTED_AXES if _kernel_backend.native_cpu_core(**axes) is None
)

#: Combinations ``validate_core_axes`` rejects: no core exists for them.
INVALID_AXES = tuple(axes for axes in _all_axes() if not _accepted(axes))

#: The Numba core of each supported specialization, for signature equality.
NUMBA_CORE_FOR_AXES = tuple(
    (axes, cores.make_cpu_transport_core(**axes)) for axes in SUPPORTED_AXES
)


def _sbethe_table(scale=1.0):
    return dict(
        stopping_energy_eV=np.array([1_000.0, 10_000.0, 30_000.0, 80_000.0]),
        stopping_eV_per_angstrom=scale * np.array([7.0, 4.0, 2.0, 1.0]),
    )


def _elsepa_table(scale):
    mu = np.linspace(0.0, 1.0, 17)
    return dict(
        energy_eV=np.array([1_000.0, 10_000.0, 30_000.0, 80_000.0]),
        total_elastic_cm2=scale * np.array([3.0e-18, 1.0e-18, 6.0e-19, 4.0e-19]),
        mu=mu,
        dcs_cm2_sr=scale * 1e-20 / (mu[None, :] + np.array([[0.10], [0.13], [0.18], [0.21]])),
    )


def _mixed_sr_table(Z=14):
    """Screened-Rutherford law in ELSEPA table form, covering 20-2000 keV."""
    mu = np.concatenate([[0.0], np.geomspace(1e-9, 1.0, 400)])
    energies_kev = np.geomspace(20.0, 2000.0, 12)
    alpha = 3.4e-3 * Z**0.67 / energies_kev
    rel = (energies_kev + 511.0) / (energies_kev + 1024.0)
    sigma = 5.21e-21 * Z * Z * 4.0 * np.pi / energies_kev**2 / (alpha * (1.0 + alpha)) * rel**2
    dcs = (sigma * alpha * (1.0 + alpha) / (4.0 * np.pi))[:, None] / (
        mu[None, :] + alpha[:, None]
    ) ** 2
    return {
        "energy_eV": energies_kev * 1e3,
        "total_elastic_cm2": sigma,
        "mu": mu,
        "dcs_cm2_sr": dcs,
    }


# ---- synthetic shell soft/hard tables -----------------------------------------
#
# The shell soft/hard production path pulls its tables from the pinned SBETHE
# catalog, which is not fetched in every environment, so these tests substitute
# a synthetic (but structurally exact) ShellInelasticTables builder, the same
# approach as test_native_transport_core_parity.py; every other stage of the
# production dispatch runs unchanged.


def _prepared_stopping(scale=1.0, lo_eV=50.0, hi_eV=2.0e5, nodes=24):
    """A prepared ``(log E_keV, log S_keV/Ang)`` SBETHE-style table."""
    energy_eV = np.geomspace(lo_eV, hi_eV, nodes)
    stopping_eV_per_ang = scale * 10.0 * (energy_eV / 1_000.0) ** -0.5
    return np.log(energy_eV * 1.0e-3), np.log(stopping_eV_per_ang * 1.0e-3)


_BRANCH_NAMES = ("distant_longitudinal", "distant_transverse", "close")
_CHANNEL_U_EV = (25.0, 80.0, 300.0)
_CHANNEL_W_EV = (40.0, 120.0, 450.0)
_CHANNEL_BRANCH = (0, 1, 2)
_CHANNEL_CODE = (0, 1, 5)
_CHANNEL_SHARE = (0.5, 0.3, 0.2)


def _fake_shell_tables(
    materials, cutoff_eV, stopping_tables, e_min_keV, e_max_keV, *, projectile="electron"
):
    """Synthetic `ShellInelasticTables` on the given layers' stopping nodes."""
    from pyrite.montecarlo.transport.shell_transport import HardChannel, ShellInelasticTables

    n_layers = len(stopping_tables)
    max_ch = len(_CHANNEL_U_EV)
    n_grid = np.array([table[0].size for table in stopping_tables], dtype=np.int32)
    width = int(n_grid.max())
    log_energy = np.zeros((n_layers, width))
    hard_rate = np.zeros((n_layers, width))
    omega2 = np.zeros((n_layers, width))
    channel_rate = np.zeros((n_layers, max_ch, width))
    ionization = np.zeros((n_layers, max_ch))
    resonance = np.zeros((n_layers, max_ch))
    branch = np.zeros((n_layers, max_ch), dtype=np.int64)
    code = np.full((n_layers, max_ch), -1, dtype=np.int16)
    channels = []
    for layer, (log_e, _log_s) in enumerate(stopping_tables):
        n = log_e.size
        log_energy[layer, :n] = log_e
        log_energy[layer, n:] = log_e[-1]
        span = log_e[-1] - log_e[0]
        rate = 2.0e-3 * (1.0 - 0.5 * (log_e - log_e[0]) / span)  # 1/Angstrom
        hard_rate[layer, :n] = rate
        hard_rate[layer, n:] = rate[-1]
        omega2[layer, :] = 1.0e-6
        for k in range(max_ch):
            channel_rate[layer, k, :n] = _CHANNEL_SHARE[k] * rate
            channel_rate[layer, k, n:] = _CHANNEL_SHARE[k] * rate[-1]
            ionization[layer, k] = _CHANNEL_U_EV[k]
            resonance[layer, k] = _CHANNEL_W_EV[k]
            branch[layer, k] = _CHANNEL_BRANCH[k]
            code[layer, k] = _CHANNEL_CODE[k]
        channels.append(
            tuple(
                HardChannel(
                    k,
                    6 + k,
                    f"shell{k}",
                    _BRANCH_NAMES[_CHANNEL_BRANCH[k]],
                    _CHANNEL_U_EV[k],
                    _CHANNEL_W_EV[k],
                    False,
                )
                for k in range(max_ch)
            )
        )
    soft = tuple((log_e.copy(), log_s + np.log(0.85)) for log_e, log_s in stopping_tables)
    return ShellInelasticTables(
        float(cutoff_eV),
        tuple(str(material) for material in materials),
        soft,
        n_grid,
        log_energy,
        hard_rate,
        omega2,
        np.full(n_layers, max_ch, dtype=np.int32),
        channel_rate,
        ionization,
        resonance,
        branch,
        code,
        tuple(channels),
        projectile,
    )


@pytest.fixture
def shell_tables(monkeypatch):
    """Replace the catalog-backed shell table builder with the synthetic one."""
    monkeypatch.setattr(shell_transport, "cached_shell_inelastic_tables", _fake_shell_tables)


SHELL_KWARGS = dict(
    stopping_tables=[_prepared_stopping()],
    inelastic_model="shell-soft-hard",
    inelastic_cutoff_eV=50.0,
    inelastic_materials=["carbon"],
)

LUT_KWARGS = dict(
    transport_lut_config=TransportLUTConfig(enabled=True, rel_tol=1e-3),
    stopping_tables=[_sbethe_table()],
)


# ---- synthetic BremsLib tables (coupled radiative axis) -----------------------
#
# Like the shell tables above, the production coupled-radiative mode pulls its
# BremsLib tables from the pinned library, so these tests substitute synthetic
# (but structurally exact) ones from tests.helpers.bremslib.


def _bremslib_table(atomic_number, scale=1.0e5):
    """Synthetic BremsLib table covering 10-200 keV, scaled to emit hard photons."""
    from dataclasses import replace

    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=atomic_number)
    energy = table.incident_energy_keV.copy()
    energy[0], energy[-1] = 10.0, 200.0
    return replace(
        table,
        incident_energy_keV=energy,
        scaled_sdcs_mb=table.scaled_sdcs_mb * scale,
        scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * scale,
    )


BREMSLIB_TABLES = {"C": _bremslib_table(6), "Si": _bremslib_table(14)}

RAD_KWARGS = dict(
    E0_keV=60.0,
    E_cut_keV=10.0,
    thickness_ang=4_000.0,
    composition=[("C", 0.1)],
    stopping_tables=[_prepared_stopping()],
    radiative_model="bremslib-soft-hard",
    radiative_cutoff_eV=1_000.0,
    bremslib_tables=BREMSLIB_TABLES,
)


# ---- grooved, cone-split and mixed-elastic scenario kwargs --------------------


def _groove_spec(spacing_ang, tilt_polar_rad=np.deg2rad(45.0)):
    """Blazed-groove spec in the restricted geometry (theta_obs=90, azim=180)."""
    return blazed_groove_spec(
        spacing_ang=spacing_ang,
        theta_obs_rad=np.pi / 2,
        tilt_polar_rad=tilt_polar_rad,
        tilt_azim_rad=np.pi,
    )


def _groove_beam(spec):
    """Sample-frame beam/tilt kwargs matching the spec's tilt."""
    beam, _n_hat = tilted_geometry(np.pi / 2, spec.tilt_polar_rad, np.pi)
    return dict(
        beam_dir=beam,
        tilt_polar_rad=float(spec.tilt_polar_rad),
        tilt_azim_rad=np.pi,
    )


GROOVE_SPEC = _groove_spec(2.0e3)
GROOVE_KWARGS = dict(
    E0_keV=60.0,
    thickness_ang=2.0e4,
    max_steps=2_000,
    groove=GROOVE_SPEC,
    **_groove_beam(GROOVE_SPEC),
)

CONE_KWARGS = dict(
    E0_keV=50.0,
    E_cut_keV=1.0,
    transport_core="per-electron",
    elastic_model="elsepa",
    layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 2_000.0, [("C", 0.1136)])],
    elastic_tables=[[_elsepa_table(1.0), _elsepa_table(1.5)], [_elsepa_table(0.7)]],
    stopping_tables=[_sbethe_table(1.0), _sbethe_table(1.2)],
    energy_model="midpoint",
    _cone_split=_ConeSplitPass(ConeSplit((0.0, 0.0, 1.0), 0.6, 0.05)),
)

MIXED_KWARGS = dict(
    E0_keV=200.0,
    E_cut_keV=30.0,
    seed=11,
    max_steps=100_000,
    composition=[("Si", 0.05)],
    thickness_ang=2.0e4,
    elastic_model="elsepa",
    elastic_tables=[[_mixed_sr_table()]],
    stopping_tables=[_prepared_stopping(hi_eV=1.0e6)],
    energy_model="midpoint",
    transport_core="per-electron",
    mixed_elastic=MixedElasticParameters(c1=0.1, c2=0.15),
)


# ---- environment parsing ------------------------------------------------------


def test_kernel_backend_defaults_to_numba(monkeypatch):
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    assert _kernel_backend.kernel_backend() == "numba"


@pytest.mark.parametrize("value", ["numba", "NUMBA", " numba ", "rust", "RUST", " Rust "])
def test_kernel_backend_parses_case_insensitively(monkeypatch, value):
    monkeypatch.setenv(BACKEND_ENV, value)
    assert _kernel_backend.kernel_backend() == value.strip().lower()


def test_kernel_backend_blank_means_default(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "   ")
    assert _kernel_backend.kernel_backend() == "numba"


@pytest.mark.parametrize("value", ["cupy", "rust-gpu", "0", "numbaa"])
def test_kernel_backend_rejects_other_values(monkeypatch, value):
    monkeypatch.setenv(BACKEND_ENV, value)
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND must be one of numba, rust"):
        _kernel_backend.kernel_backend()


# ---- the supported-axis table and the native cores' signatures -----------------


def test_every_valid_axis_combination_is_supported():
    assert UNPORTED_AXES == ()


@pytest.mark.parametrize("axes", SUPPORTED_AXES, ids=[str(a) for a in SUPPORTED_AXES])
def test_native_cpu_core_supports_every_valid_axes_combination(axes):
    assert _kernel_backend.native_cpu_core(**axes) is not None, axes


@pytest.mark.parametrize("axes", INVALID_AXES, ids=[str(a) for a in INVALID_AXES])
def test_native_cpu_core_has_no_core_for_the_rejected_axes(axes):
    assert _kernel_backend.native_cpu_core(**axes) is None, axes


@pytest.mark.parametrize(
    "axes,numba_core", NUMBA_CORE_FOR_AXES, ids=[str(a) for a, _ in NUMBA_CORE_FOR_AXES]
)
def test_native_cores_match_the_numba_core_signatures(axes, numba_core):
    native_core = _kernel_backend.native_cpu_core(**axes)
    assert list(inspect.signature(native_core).parameters) == list(
        inspect.signature(numba_core.py_func).parameters
    ), axes


# ---- selection ------------------------------------------------------------------


def test_select_cpu_core_returns_the_numba_core_by_default(monkeypatch):
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_core = object()
    assert _kernel_backend.select_cpu_core(numba_core) is numba_core
    assert _kernel_backend.select_cpu_core(numba_core, per_electron=True) is numba_core
    assert _kernel_backend.select_cpu_core(numba_core, lut=True) is numba_core
    assert _kernel_backend.select_cpu_core(numba_core, grooved=True) is numba_core
    assert _kernel_backend.select_cpu_core(numba_core, radiative=True) is numba_core


def test_select_cpu_core_routes_every_valid_axes_combination_to_native_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    numba_core = object()
    for axes in SUPPORTED_AXES:
        assert _kernel_backend.select_cpu_core(
            numba_core, **axes
        ) is _kernel_backend.native_cpu_core(**axes), axes
    for axes in INVALID_AXES:
        assert _kernel_backend.select_cpu_core(numba_core, **axes) is numba_core, axes


def test_specializations_route_through_the_selector(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    assert (
        core_specializations.exact_ungrooved_core(
            per_electron=False, inelastic=False, radiative=False
        )
        is _kernel_backend.native_cpu_core()
    )
    assert core_specializations.exact_ungrooved_core(
        per_electron=True, inelastic=False, radiative=False
    ) is _kernel_backend.native_cpu_core(per_electron=True)
    # The shell soft/hard specialization routes to the native inelastic axis.
    assert core_specializations.exact_ungrooved_core(
        per_electron=False, inelastic=True, radiative=False
    ) is _kernel_backend.native_cpu_core(inelastic=True)
    assert core_specializations.exact_ungrooved_core(
        per_electron=True, inelastic=True, radiative=False
    ) is _kernel_backend.native_cpu_core(per_electron=True, inelastic=True)
    # The coupled radiative specialization routes to the native radiative axis.
    assert core_specializations.exact_ungrooved_core(
        per_electron=False, inelastic=False, radiative=True
    ) is _kernel_backend.native_cpu_core(radiative=True)
    assert core_specializations.exact_ungrooved_core(
        per_electron=True, inelastic=True, radiative=True
    ) is _kernel_backend.native_cpu_core(per_electron=True, inelastic=True, radiative=True)
    # Cone-split and mixed route to their native per-electron cores.
    assert core_specializations.cone_split_core(
        inelastic=False, radiative=False
    ) is _kernel_backend.native_cpu_core(per_electron=True, cone_split=True)
    assert core_specializations.mixed_elastic_core(
        inelastic=False, radiative=False
    ) is _kernel_backend.native_cpu_core(per_electron=True, mixed=True)


# ---- dispatch-level routing, spied with monkeypatch ------------------------------


def _spy(monkeypatch, module, name, calls):
    reference = getattr(module, name)

    def spy(*args, **kwargs):
        calls.append(args)
        return reference(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)


def test_lockstep_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep", native_calls)
    result = simulate(**dict(BASE, transport_core="lockstep"))
    assert native_calls and result["L_ang"].size > 0


def test_per_electron_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron", native_calls)
    result = simulate(**dict(BASE, transport_core="per-electron"))
    assert native_calls and result["L_ang"].size > 0


@pytest.mark.parametrize(("value", "expected"), [(None, 1), (" 4 ", 4)])
def test_native_threads_reach_per_electron_binding(monkeypatch, value, expected):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    if value is None:
        monkeypatch.delenv("PYRITE_NATIVE_THREADS", raising=False)
    else:
        monkeypatch.setenv("PYRITE_NATIVE_THREADS", value)
    reference = native.transport_core_per_electron
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs["threads"])
        return reference(*args, **kwargs)

    monkeypatch.setattr(native, "transport_core_per_electron", spy)
    simulate(**dict(BASE, transport_core="per-electron"))
    assert calls and set(calls) == {expected}


def test_lut_lockstep_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep_lut", native_calls)
    numba_calls = []
    _spy(monkeypatch, host_pass, "_transport_core_ungrooved_lut", numba_calls)
    result = simulate(**dict(BASE, transport_core="lockstep", **LUT_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_lut_per_electron_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron_lut", native_calls)
    numba_calls = []
    _spy(monkeypatch, host_pass, "_transport_core_ungrooved_perelectron_lut", numba_calls)
    result = simulate(**dict(BASE, transport_core="per-electron", **LUT_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_shell_lockstep_dispatch_calls_the_native_core_under_rust(monkeypatch, shell_tables):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep", native_calls)
    numba_calls = []
    _spy(monkeypatch, core_specializations, "_transport_core_ungrooved_inelastic", numba_calls)
    result = simulate(**dict(BASE, transport_core="lockstep", **SHELL_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_shell_per_electron_dispatch_calls_the_native_core_under_rust(monkeypatch, shell_tables):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron", native_calls)
    numba_calls = []
    _spy(
        monkeypatch,
        core_specializations,
        "_transport_core_ungrooved_perelectron_inelastic",
        numba_calls,
    )
    result = simulate(**dict(BASE, transport_core="per-electron", **SHELL_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_lut_shell_lockstep_dispatch_calls_the_native_lut_core_under_rust(
    monkeypatch, shell_tables
):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep_lut", native_calls)
    numba_calls = []
    _spy(monkeypatch, host_pass, "_transport_core_ungrooved_lut_inelastic", numba_calls)
    result = simulate(
        **dict(
            BASE,
            transport_core="lockstep",
            transport_lut_config=TransportLUTConfig(enabled=True, rel_tol=1e-3),
            **SHELL_KWARGS,
        )
    )
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_radiative_lockstep_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep", native_calls)
    numba_calls = []
    _spy(monkeypatch, core_specializations, "_transport_core_ungrooved_radiative", numba_calls)
    result = simulate(**dict(BASE, transport_core="lockstep", **RAD_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_radiative_per_electron_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron", native_calls)
    numba_calls = []
    _spy(
        monkeypatch,
        core_specializations,
        "_transport_core_ungrooved_perelectron_radiative",
        numba_calls,
    )
    result = simulate(**dict(BASE, transport_core="per-electron", **RAD_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_shell_radiative_dispatch_calls_the_native_core_under_rust(monkeypatch, shell_tables):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep", native_calls)
    numba_calls = []
    _spy(
        monkeypatch,
        core_specializations,
        "_transport_core_ungrooved_inelastic_radiative",
        numba_calls,
    )
    result = simulate(**dict(BASE, transport_core="lockstep", **{**RAD_KWARGS, **SHELL_KWARGS}))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_grooved_lockstep_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep_grooved", native_calls)
    numba_calls = []
    _spy(monkeypatch, host_pass, "_transport_core_grooved", numba_calls)
    result = simulate(**dict(BASE, transport_core="lockstep", **GROOVE_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_grooved_per_electron_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron_grooved", native_calls)
    numba_calls = []
    _spy(monkeypatch, host_pass, "_transport_core_grooved_perelectron", numba_calls)
    result = simulate(**dict(BASE, transport_core="per-electron", **GROOVE_KWARGS))
    assert native_calls and not numba_calls and result["L_ang"].size > 0


def test_cone_split_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron_cone_split", native_calls)
    result = simulate(**dict(BASE, **CONE_KWARGS))
    assert native_calls and result["L_ang"].size > 0


def test_mixed_dispatch_calls_the_native_core_under_rust(monkeypatch):
    monkeypatch.setenv(BACKEND_ENV, "rust")
    native_calls = []
    _spy(monkeypatch, native, "transport_core_per_electron_mixed", native_calls)
    result = simulate(**dict(BASE, **MIXED_KWARGS))
    assert native_calls and result["L_ang"].size > 0


def test_default_backend_never_touches_the_native_core(monkeypatch):
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    native_calls = []
    _spy(monkeypatch, native, "transport_core_lockstep", native_calls)
    _spy(monkeypatch, native, "transport_core_per_electron", native_calls)
    _spy(monkeypatch, native, "transport_core_lockstep_lut", native_calls)
    _spy(monkeypatch, native, "transport_core_per_electron_lut", native_calls)
    _spy(monkeypatch, native, "transport_core_lockstep_grooved", native_calls)
    _spy(monkeypatch, native, "transport_core_per_electron_grooved", native_calls)
    _spy(monkeypatch, native, "transport_core_per_electron_cone_split", native_calls)
    _spy(monkeypatch, native, "transport_core_per_electron_mixed", native_calls)
    result = simulate(**dict(BASE, transport_core="per-electron"))
    assert not native_calls and result["L_ang"].size > 0


# ---- end-to-end bit-identity ------------------------------------------------------


def _assert_bit_identical(actual, expected, path="result"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_bit_identical(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_bit_identical(a, e, f"{path}[{i}]")
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, path
        assert actual.tobytes() == expected.tobytes(), path
    elif isinstance(expected, (float, np.floating)):
        assert np.array(actual).tobytes() == np.array(expected).tobytes(), path
    else:
        assert actual == expected, path


EQUALITY_CASES = [
    ("lockstep-plain", dict(transport_core="lockstep")),
    ("per-electron-plain", dict(transport_core="per-electron")),
    ("lockstep-straggling", dict(transport_core="lockstep", straggling=True, max_dE_frac=0.02)),
    (
        "per-electron-straggling",
        dict(transport_core="per-electron", straggling=True, max_dE_frac=0.02),
    ),
    ("lockstep-lut", dict(transport_core="lockstep", **LUT_KWARGS)),
    ("per-electron-lut", dict(transport_core="per-electron", **LUT_KWARGS)),
    ("lockstep-shell", dict(transport_core="lockstep", **SHELL_KWARGS)),
    ("per-electron-shell", dict(transport_core="per-electron", **SHELL_KWARGS)),
    (
        "lockstep-shell-secondaries",
        dict(transport_core="lockstep", secondary_threshold_eV=100.0, **SHELL_KWARGS),
    ),
    (
        "per-electron-shell-secondaries",
        dict(transport_core="per-electron", secondary_threshold_eV=100.0, **SHELL_KWARGS),
    ),
    (
        "lockstep-lut-shell",
        dict(
            transport_core="lockstep",
            transport_lut_config=TransportLUTConfig(enabled=True, rel_tol=1e-3),
            **SHELL_KWARGS,
        ),
    ),
    (
        "per-electron-lut-shell",
        dict(
            transport_core="per-electron",
            transport_lut_config=TransportLUTConfig(enabled=True, rel_tol=1e-3),
            **SHELL_KWARGS,
        ),
    ),
    ("lockstep-radiative", dict(transport_core="lockstep", **RAD_KWARGS)),
    ("per-electron-radiative", dict(transport_core="per-electron", **RAD_KWARGS)),
    (
        "lockstep-shell-radiative",
        dict(transport_core="lockstep", **{**RAD_KWARGS, **SHELL_KWARGS}),
    ),
    (
        "per-electron-shell-radiative",
        dict(transport_core="per-electron", **{**RAD_KWARGS, **SHELL_KWARGS}),
    ),
    ("lockstep-grooved", dict(transport_core="lockstep", **GROOVE_KWARGS)),
    ("per-electron-grooved", dict(transport_core="per-electron", **GROOVE_KWARGS)),
    ("cone-split", dict(**CONE_KWARGS)),
    (
        "cone-split-shell-radiative",
        dict(
            **{
                **CONE_KWARGS,
                "E0_keV": 60.0,
                "E_cut_keV": 10.0,
                "inelastic_model": "shell-soft-hard",
                "inelastic_cutoff_eV": 50.0,
                "inelastic_materials": ["film", "substrate"],
                "radiative_model": "bremslib-soft-hard",
                "radiative_cutoff_eV": 1_000.0,
                "bremslib_tables": BREMSLIB_TABLES,
            }
        ),
    ),
    ("mixed", dict(**MIXED_KWARGS)),
    (
        "mixed-shell-radiative",
        dict(
            **MIXED_KWARGS,
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            inelastic_materials=["silicon"],
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1_000.0,
            bremslib_tables={"Si": BREMSLIB_TABLES["Si"]},
        ),
    ),
]


@pytest.mark.parametrize(
    "overrides", [case[1] for case in EQUALITY_CASES], ids=[case[0] for case in EQUALITY_CASES]
)
def test_rust_backend_is_bit_identical_to_numba(monkeypatch, shell_tables, overrides):
    kwargs = dict(BASE, **overrides)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = simulate(**kwargs)
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = simulate(**kwargs)
    _assert_bit_identical(rust_result, numba_result)
