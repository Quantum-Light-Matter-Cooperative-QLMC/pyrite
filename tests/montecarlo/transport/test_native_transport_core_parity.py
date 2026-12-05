"""Compare the exact CPU cores at their production transport dispatch boundary."""

from copy import deepcopy

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import (
    PerElectronTransportConfig,
    TransportLUTConfig,
    cores,
    host_pass,
    scattering,
    shell_transport,
)
from pyrite.montecarlo.transport import _simulate_trajectories as simulate
from pyrite.montecarlo.transport.events import (
    EVENT_GROOVE_SURFACE,
    EVENT_HARD_INELASTIC,
    EVENT_HARD_RADIATIVE,
    EVENT_LAYER_BOUNDARY,
    EVENT_SUBSTEP,
    TransportStepLimitError,
)
from tests.helpers.native_parity import assert_same_bits


@pytest.fixture(autouse=True)
def _numba_backend(monkeypatch):
    """Keep the Numba cores at the dispatch points these tests intercept.

    The shims below compare the Numba core with the Rust binding themselves,
    so the kernel-backend selector must not swap the Numba core out first.
    """
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


BASE = dict(
    E0_keV=25.0,
    E_cut_keV=5.0,
    Ne=8,
    seed=19,
    max_steps=600,
    composition=[("C", 0.1136)],
    thickness_ang=2_000.0,
    elastic_model="sr",
    transport_lut_config=TransportLUTConfig(enabled=False),
    radiative_model="uncoupled",
    per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=3),
)

CORE_FIELDS = (
    ("alive", "clock", "pos", "dirs", "E_keV", "E_cut"),
    ("seg_count", "exit_code"),
)


def _segment_names(segments):
    """Row-column names matching the production `segments` tuple layout."""
    names = list(host_pass._ROW_FIELDS)
    if len(segments) >= 15:
        names += ["seg_hard_W", "seg_hard_ch", "seg_hard_dir"]
    if len(segments) in (14, 17):
        names += ["seg_rad_k", "seg_rad_Z"]
    return names


LUT_KWARGS = dict(
    transport_lut_config=TransportLUTConfig(enabled=True),
    elastic_model="sr",
    energy_model="midpoint",
)


def _assert_array_bits(native, numba, name):
    assert native.dtype == numba.dtype, name
    assert native.shape == numba.shape, name
    if native.dtype == np.float64:
        try:
            assert_same_bits(native, numba)
        except AssertionError as error:
            raise AssertionError(f"{name}: {error}") from error
    else:
        np.testing.assert_array_equal(native.view(np.uint8), numba.view(np.uint8), err_msg=name)


def _run_both(args, numba_core, native_core, per_electron, *, lazy_cutoff=True, raises=None):
    numba = deepcopy(args)
    native = deepcopy(args)
    if raises is None:
        result = numba_core(*numba)
        assert native_core(*native, lazy_cutoff=lazy_cutoff) == result
    else:
        cls, message = raises
        with pytest.raises(cls, match=message):
            numba_core(*numba)
        with pytest.raises(cls, match=message):
            native_core(*native, lazy_cutoff=lazy_cutoff)
        result = None

    groups = [(5, CORE_FIELDS[0]), (6, _segment_names(native[6])), (7, CORE_FIELDS[1])]
    if not per_electron:
        groups = [(6, CORE_FIELDS[0]), (7, _segment_names(native[7]))]
    for index, names in groups:
        for name, left, right in zip(names, native[index], numba[index], strict=False):
            _assert_array_bits(left, right, name)
    _assert_array_bits(native[8][-1], numba[8][-1], "stragg_dE")
    if not per_electron:
        assert native[1].bit_generator.state == numba[1].bit_generator.state
    return result, numba, native


@pytest.fixture
def dispatch(monkeypatch):
    reference = host_pass.exact_ungrooved_core
    calls = []

    def install(*, capture_only=False, lut=False):
        def make_shim(core, native, per_electron):
            def shim(*args):
                if capture_only:
                    calls.append((deepcopy(args), core))
                    return core(*args)

                result, numba, _ = _run_both(args, core, native, per_electron)
                calls.append((numba, result))
                first = 5 if per_electron else 6
                for dst, src in zip(args[first:8], numba[first:8], strict=True):
                    for out, value in zip(dst, src, strict=True):
                        np.copyto(out, value)
                np.copyto(args[8][-1], numba[8][-1])
                if not per_electron:
                    args[1].bit_generator.state = numba[1].bit_generator.state
                return result

            return shim

        def core_lookup(*, per_electron, inelastic, radiative):
            core = reference(per_electron=per_electron, inelastic=inelastic, radiative=radiative)
            native = (
                _native.transport_core_per_electron
                if per_electron
                else _native.transport_core_lockstep
            )
            return make_shim(core, native, per_electron)

        monkeypatch.setattr(host_pass, "exact_ungrooved_core", core_lookup)
        if lut:
            monkeypatch.setattr(
                host_pass,
                "_transport_core_ungrooved_lut",
                make_shim(
                    host_pass._transport_core_ungrooved_lut,
                    _native.transport_core_lockstep_lut,
                    False,
                ),
            )
            monkeypatch.setattr(
                host_pass,
                "_transport_core_ungrooved_lut_inelastic",
                make_shim(
                    host_pass._transport_core_ungrooved_lut_inelastic,
                    _native.transport_core_lockstep_lut,
                    False,
                ),
            )
            monkeypatch.setattr(
                host_pass,
                "_transport_core_ungrooved_perelectron_lut",
                make_shim(
                    host_pass._transport_core_ungrooved_perelectron_lut,
                    _native.transport_core_per_electron_lut,
                    True,
                ),
            )
            monkeypatch.setattr(
                host_pass,
                "_transport_core_ungrooved_perelectron_lut_inelastic",
                make_shim(
                    host_pass._transport_core_ungrooved_perelectron_lut_inelastic,
                    _native.transport_core_per_electron_lut,
                    True,
                ),
            )
        return calls

    return install


def _elsepa_table(scale):
    mu = np.linspace(0.0, 1.0, 17)
    return dict(
        energy_eV=np.array([1_000.0, 10_000.0, 30_000.0, 80_000.0]),
        total_elastic_cm2=scale * np.array([3.0e-18, 1.0e-18, 6.0e-19, 4.0e-19]),
        mu=mu,
        dcs_cm2_sr=scale * 1e-20 / (mu[None, :] + np.array([[0.10], [0.13], [0.18], [0.21]])),
    )


def _sbethe_table(scale):
    return dict(
        stopping_energy_eV=np.array([1_000.0, 10_000.0, 30_000.0, 80_000.0]),
        stopping_eV_per_angstrom=scale * np.array([7.0, 4.0, 2.0, 1.0]),
    )


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("elastic_model", ["sr", "mott", "elsepa"])
def test_production_dispatch_parity(per_electron, elastic_model, dispatch, monkeypatch, tmp_path):
    calls = dispatch()
    kwargs = dict(BASE, transport_core="per-electron" if per_electron else "lockstep")
    kwargs["elastic_model"] = elastic_model
    if elastic_model == "sr":
        kwargs.update(energy_model="frozen")
    elif elastic_model == "mott":
        path = tmp_path / "mott.csv"
        path.write_text("1, 1000, 0.01\n2, 10000, 0.002\n3, 30000, 0.001\n")
        monkeypatch.setattr(scattering, "_mott_table_path", lambda _element: path)
        kwargs.update(
            thickness_ang=30_000.0,
            E_cut_keV=22.0,
            straggling=True,
            max_dE_frac=0.02,
            crystal_width_mm=0.003,
            crystal_height_mm=0.003,
            beam_fwhm_mm=0.0003,
        )
    else:
        kwargs.update(
            layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 1500.0, [("C", 0.1136)])],
            elastic_tables=[[_elsepa_table(1.0), _elsepa_table(1.5)], [_elsepa_table(0.7)]],
            stopping_tables=[_sbethe_table(1.0), _sbethe_table(1.2)],
            straggling=True,
            max_dE_frac=0.01,
        )
    result = simulate(**kwargs)
    assert calls
    assert result["L_ang"].size > 0
    if elastic_model == "mott":
        assert result["n_cutoff_stopped"] > 0
    if elastic_model == "elsepa":
        assert {EVENT_LAYER_BOUNDARY, EVENT_SUBSTEP} <= set(result["event_kind"])
        if per_electron:
            assert any(args[7][0].max() > args[0][2] for args, _ in calls)
            assert any(args[0][0] > 0 for args, _ in calls)


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.slow
def test_eager_and_lazy_sbethe_cutoff(per_electron, dispatch):
    calls = dispatch(capture_only=True)
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            E_cut_keV=24.0,
            thickness_ang=100_000.0,
            stopping_tables=[_sbethe_table(1.0)],
        )
    )
    assert result["n_cutoff_stopped"] > 0
    eager = cores.make_cpu_transport_core(per_electron=per_electron, lazy_cutoff=False)
    for args, lazy in calls:
        native = (
            _native.transport_core_per_electron if per_electron else _native.transport_core_lockstep
        )
        _run_both(args, lazy, native, per_electron)
        _run_both(args, eager, native, per_electron, lazy_cutoff=False)
        _run_both(args, eager, native, per_electron, lazy_cutoff=True)


@pytest.fixture
def lockstep_call(dispatch):
    calls = dispatch(capture_only=True)
    simulate(**dict(BASE, transport_core="lockstep", Ne=6))
    return calls[0]


def test_lockstep_generator_continues_after_native_call(lockstep_call):
    args, core = lockstep_call
    rng = args[1]
    rng.integers(0, 2**32, dtype=np.uint32)
    before = deepcopy(rng.bit_generator.state)
    assert before["has_uint32"] == 1
    counts, numba, native = _run_both(args, core, _native.transport_core_lockstep, False)
    assert counts[0] > 0
    assert native[1].bit_generator.state["state"] != before["state"]
    assert native[1].bit_generator.state["has_uint32"] == 1
    assert native[1].bit_generator.state["uinteger"] == before["uinteger"]
    assert native[1].integers(0, 2**32, dtype=np.uint32) == numba[1].integers(
        0, 2**32, dtype=np.uint32
    )
    assert_same_bits(native[1].random(8), numba[1].random(8))


def test_lockstep_segment_exhaustion_preserves_draw_order(lockstep_call):
    args, core = lockstep_call
    control = (args[2][0], 1, *args[2][2:])
    args = (*args[:2], control, *args[3:])
    _, _, native = _run_both(
        args,
        core,
        _native.transport_core_lockstep,
        False,
        raises=(RuntimeError, "segment buffer exhausted"),
    )
    assert native[1].bit_generator.state != args[1].bit_generator.state


def test_per_electron_exit_codes_and_step_cap(dispatch):
    calls = dispatch(capture_only=True)
    simulate(
        **dict(
            BASE,
            transport_core="per-electron",
            Ne=6,
            per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=6),
        )
    )
    call, core = calls[0]
    args = deepcopy(call)
    control = (1, 1, *args[1][2:])
    geometry = (*args[2][:3], True, 1e8, 1e8, *args[2][6:])
    args = (args[0], control, geometry, *args[3:])
    alive, _, pos, dirs, energy, cutoff = args[5]
    alive[-1] = False
    pos[:] = [
        [0, 0, 1000],
        [0, 0, 1e-8],
        [0, 0, 2000 - 1e-8],
        [5e7 - 1e-8, 0, 1000],
        [0, 0, 1000],
        [0, 0, 1000],
    ]
    dirs[:] = [[0, 0, 1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    cutoff[0] = energy[0]
    _, _, native = _run_both(args, core, _native.transport_core_per_electron, True)
    np.testing.assert_array_equal(native[7][0], [1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(native[7][1], np.arange(6, dtype=np.int8))


def test_lockstep_step_cap_reaches_host_outcome(dispatch):
    calls = dispatch()
    with pytest.raises(TransportStepLimitError):
        simulate(**dict(BASE, transport_core="lockstep", max_steps=1, thickness_ang=30_000.0))
    assert calls[-1][1][-1] > 0


def test_lockstep_rejects_unsupported_options_and_arrays(lockstep_call):
    args, _ = lockstep_call
    core = _native.transport_core_lockstep
    with pytest.raises(ValueError, match="inelastic_args"):
        core(*args, inelastic_args=(1,))
    with pytest.raises(ValueError, match="radiative_args"):
        core(*args, radiative_args=(1,))
    with pytest.raises(TypeError, match="PCG64"):
        core(args[0], np.random.Generator(np.random.Philox(0)), *args[2:])
    state = args[6]
    for pos in (state[2].astype(np.float32), state[2][:, :2].copy(), state[2][:, ::-1]):
        with pytest.raises(ValueError, match="pos"):
            core(*args[:6], (*state[:2], pos, *state[3:]), *args[7:])


def test_lockstep_zero_elastic_rate_raises_python_error(lockstep_call):
    args, core = lockstep_call
    args[4][6][0].fill(0.0)
    _run_both(
        args,
        core,
        _native.transport_core_lockstep,
        False,
        raises=(ZeroDivisionError, "division by zero"),
    )


def test_lockstep_reports_out_of_bounds_segment_slot(lockstep_call):
    args, _ = lockstep_call
    # A normal shape with zero storage reaches the row commit and returns IndexError.
    segments = tuple(column[:0].copy() for column in args[7])
    with pytest.raises(IndexError, match="seg_dir"):
        _native.transport_core_lockstep(*args[:7], segments, args[8])


def test_lockstep_reports_sbethe_bracket_out_of_bounds(lockstep_call):
    args, _ = lockstep_call
    materials = (
        *args[4][:11],
        True,
        np.array([2], dtype=np.int32),
        np.array([[np.nan, np.log(30.0)]]),
        np.array([[-5.0, -6.0]]),
    )
    with pytest.raises(IndexError, match="L_sbethe_logE"):
        _native.transport_core_lockstep(*args[:4], materials, *args[5:])


# ---- LUT and shell soft/hard axes (slice 2) ---------------------------------
#
# The shell soft/hard production path pulls its tables from the pinned SBETHE
# catalog, which is not fetched in every environment, so the tests substitute a
# synthetic (but structurally exact) ShellInelasticTables builder; every other
# stage of the production dispatch runs unchanged.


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


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_lut_parity(per_electron, straggling, dispatch):
    calls = dispatch(lut=True)
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=straggling,
            **LUT_KWARGS,
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    assert result["n_cutoff_stopped"] + result["n_transmitted"] + result["n_backscattered"] > 0


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_production_lut_mott_multilayer_parity(per_electron, dispatch, monkeypatch, tmp_path):
    calls = dispatch(lut=True)
    path = tmp_path / "mott.csv"
    path.write_text("1, 1000, 0.01\n2, 10000, 0.002\n3, 30000, 0.001\n")
    monkeypatch.setattr(scattering, "_mott_table_path", lambda _element: path)
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            elastic_model="mott",
            layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 30_000.0, [("C", 0.1136)])],
            stopping_tables=[_prepared_stopping(1.0), _prepared_stopping(1.2)],
            straggling=True,
            max_dE_frac=0.02,
            E_cut_keV=22.0,
            thickness_ang=30_000.0,
            **{k: v for k, v in LUT_KWARGS.items() if k != "elastic_model"},
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    assert result["n_cutoff_stopped"] > 0
    assert EVENT_LAYER_BOUNDARY in set(result["event_kind"])


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_shell_parity(per_electron, straggling, dispatch, shell_tables):
    calls = dispatch()
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=straggling,
            **SHELL_KWARGS,
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    assert EVENT_HARD_INELASTIC in set(result["event_kind"])
    assert result["hard_W_keV"].size == result["L_ang"].size
    assert (result["hard_W_keV"] >= 0.0).all()


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_production_shell_secondary_parity(per_electron, dispatch, shell_tables):
    calls = dispatch()
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            secondary_threshold_eV=100.0,
            **SHELL_KWARGS,
        )
    )
    assert calls
    totals = result["secondaries"]["tracks_per_generation"]
    assert len(totals) >= 2 and sum(totals) > BASE["Ne"]
    # sec_on rows: the secondary-direction column carries real directions.
    assert np.abs(result["hard_secondary_v_hat"]).sum() > 0.0
    assert EVENT_HARD_INELASTIC in set(result["event_kind"])


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_production_lut_shell_parity(per_electron, dispatch, shell_tables):
    calls = dispatch(lut=True)
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=True,
            **LUT_KWARGS,
            **SHELL_KWARGS,
        )
    )
    assert calls
    assert EVENT_HARD_INELASTIC in set(result["event_kind"])
    assert result["n_cutoff_stopped"] + result["n_transmitted"] > 0


def test_production_shell_elsepa_multilayer_parity(dispatch, shell_tables):
    calls = dispatch()
    result = simulate(
        **dict(
            BASE,
            transport_core="per-electron",
            elastic_model="elsepa",
            layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 1500.0, [("C", 0.1136)])],
            elastic_tables=[[_elsepa_table(1.0), _elsepa_table(1.5)], [_elsepa_table(0.7)]],
            stopping_tables=[_prepared_stopping(1.0), _prepared_stopping(1.2)],
            inelastic_materials=["film", "substrate"],
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            energy_model="midpoint",
            straggling=True,
            max_dE_frac=0.01,
        )
    )
    assert calls
    assert {EVENT_LAYER_BOUNDARY, EVENT_HARD_INELASTIC} <= set(result["event_kind"])


def test_production_shell_mott_parity(dispatch, shell_tables, monkeypatch, tmp_path):
    calls = dispatch()
    path = tmp_path / "mott.csv"
    path.write_text("1, 1000, 0.01\n2, 10000, 0.002\n3, 30000, 0.001\n")
    monkeypatch.setattr(scattering, "_mott_table_path", lambda _element: path)
    result = simulate(
        **dict(
            BASE,
            transport_core="lockstep",
            elastic_model="mott",
            thickness_ang=30_000.0,
            E_cut_keV=22.0,
            **SHELL_KWARGS,
        )
    )
    assert calls
    assert EVENT_HARD_INELASTIC in set(result["event_kind"])
    assert result["n_cutoff_stopped"] > 0


def test_per_electron_lut_shell_exit_codes_and_step_cap(dispatch, shell_tables):
    calls = dispatch(lut=True, capture_only=True)
    simulate(
        **dict(
            BASE,
            transport_core="per-electron",
            Ne=6,
            per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=6),
            **LUT_KWARGS,
            **SHELL_KWARGS,
        )
    )
    call, core = calls[0]
    args = deepcopy(call)
    control = (1, 1, *args[1][2:])
    geometry = (*args[2][:3], True, 1e8, 1e8, *args[2][6:])
    args = (args[0], control, geometry, *args[3:])
    alive, _, pos, dirs, energy, cutoff = args[5]
    alive[-1] = False
    pos[:] = [
        [0, 0, 1000],
        [0, 0, 1e-8],
        [0, 0, 2000 - 1e-8],
        [5e7 - 1e-8, 0, 1000],
        [0, 0, 1000],
        [0, 0, 1000],
    ]
    dirs[:] = [[0, 0, 1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    cutoff[0] = energy[0]
    _, _, native = _run_both(args, core, _native.transport_core_per_electron_lut, True)
    # Every exit code is reached: cutoff, backscatter, transmitted, side,
    # step-limited and not-entered.
    assert set(native[7][1].tolist()) == {0, 1, 2, 3, 4, 5}
    np.testing.assert_array_equal(native[7][0], [1, 1, 1, 1, 1, 0])


def test_lockstep_lut_generator_continues_after_native_call(dispatch):
    calls = dispatch(lut=True, capture_only=True)
    simulate(**dict(BASE, transport_core="lockstep", Ne=6, **LUT_KWARGS))
    args, core = calls[0]
    rng = args[1]
    rng.integers(0, 2**32, dtype=np.uint32)
    before = deepcopy(rng.bit_generator.state)
    assert before["has_uint32"] == 1
    counts, numba, native = _run_both(args, core, _native.transport_core_lockstep_lut, False)
    assert counts[0] > 0
    assert native[1].bit_generator.state["state"] != before["state"]
    assert native[1].bit_generator.state["has_uint32"] == 1
    assert native[1].bit_generator.state["uinteger"] == before["uinteger"]
    assert native[1].integers(0, 2**32, dtype=np.uint32) == numba[1].integers(
        0, 2**32, dtype=np.uint32
    )
    assert_same_bits(native[1].random(8), numba[1].random(8))


def test_lockstep_lut_segment_exhaustion_preserves_draw_order(dispatch):
    calls = dispatch(lut=True, capture_only=True)
    simulate(**dict(BASE, transport_core="lockstep", Ne=6, **LUT_KWARGS))
    args, core = calls[0]
    control = (args[2][0], 1, *args[2][2:])
    args = (*args[:2], control, *args[3:])
    _, _, native = _run_both(
        args,
        core,
        _native.transport_core_lockstep_lut,
        False,
        raises=(RuntimeError, "segment buffer exhausted"),
    )
    assert native[1].bit_generator.state != args[1].bit_generator.state


# ---- coupled radiative axis (slice 3) ----------------------------------------
#
# The production coupled-radiative mode pulls its BremsLib tables from the
# pinned library, which is not fetched in every environment, so the tests
# substitute synthetic (but structurally exact) BremsLib tables, like the
# shell tables above; every other stage of the production dispatch runs
# unchanged. `radiative_moments` selects the moment-table lookup (the
# production default) or the exact quadrature the row-end events always use.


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

RAD_BASE = dict(
    BASE,
    E0_keV=60.0,
    E_cut_keV=10.0,
    thickness_ang=4_000.0,
    composition=[("C", 0.1)],
    stopping_tables=[_prepared_stopping()],
    radiative_model="bremslib-soft-hard",
    radiative_cutoff_eV=1_000.0,
    bremslib_tables=BREMSLIB_TABLES,
)

RAD_SHELL_KWARGS = dict(
    inelastic_model="shell-soft-hard",
    inelastic_cutoff_eV=50.0,
    inelastic_materials=["carbon"],
)


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("moments", ["table", "exact"])
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_radiative_parity(per_electron, moments, straggling, dispatch):
    calls = dispatch()
    result = simulate(
        **dict(
            RAD_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=straggling,
            radiative_moments=moments,
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    assert EVENT_HARD_RADIATIVE in set(result["event_kind"])
    assert (result["hard_radiative_k_eV"] > 0.0).any()


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("moments", ["table", "exact"])
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_shell_radiative_parity(
    per_electron, moments, straggling, dispatch, shell_tables
):
    calls = dispatch()
    result = simulate(
        **dict(
            RAD_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=straggling,
            radiative_moments=moments,
            **RAD_SHELL_KWARGS,
        )
    )
    assert calls
    assert EVENT_HARD_INELASTIC in set(result["event_kind"])
    assert EVENT_HARD_RADIATIVE in set(result["event_kind"])
    assert (result["hard_radiative_k_eV"] > 0.0).any()


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("moments", ["table", "exact"])
def test_production_radiative_multilayer_parity(per_electron, moments, dispatch):
    calls = dispatch()
    result = simulate(
        **dict(
            RAD_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            radiative_moments=moments,
            layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 4_000.0, [("C", 0.1136)])],
            stopping_tables=[_prepared_stopping(1.0), _prepared_stopping(1.2)],
        )
    )
    assert calls
    assert EVENT_LAYER_BOUNDARY in set(result["event_kind"])
    assert EVENT_HARD_RADIATIVE in set(result["event_kind"])


def test_per_electron_radiative_exit_codes_and_step_cap(dispatch):
    calls = dispatch(capture_only=True)
    simulate(
        **dict(
            RAD_BASE,
            transport_core="per-electron",
            Ne=6,
            per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=6),
            radiative_moments="exact",
        )
    )
    call, core = calls[0]
    args = deepcopy(call)
    control = (1, 1, *args[1][2:])
    geometry = (*args[2][:3], True, 1e8, 1e8, *args[2][6:])
    args = (args[0], control, geometry, *args[3:])
    alive, _, pos, dirs, energy, cutoff = args[5]
    alive[-1] = False
    z_total = args[2][2]
    pos[:] = [
        [0, 0, 1000],
        [0, 0, 1e-8],
        [0, 0, z_total - 1e-8],
        [5e7 - 1e-8, 0, 1000],
        [0, 0, 1000],
        [0, 0, 1000],
    ]
    dirs[:] = [[0, 0, 1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    cutoff[0] = energy[0]
    _, _, native = _run_both(args, core, _native.transport_core_per_electron, True)
    # Every exit code is reached: cutoff, backscatter, transmitted, side,
    # step-limited and not-entered.
    assert set(native[7][1].tolist()) == {0, 1, 2, 3, 4, 5}
    np.testing.assert_array_equal(native[7][0], [1, 1, 1, 1, 1, 0])


def test_radiative_lockstep_generator_continues_after_native_call(dispatch):
    calls = dispatch(capture_only=True)
    simulate(**dict(RAD_BASE, transport_core="lockstep", Ne=6, radiative_moments="exact"))
    args, core = calls[0]
    rng = args[1]
    rng.integers(0, 2**32, dtype=np.uint32)
    before = deepcopy(rng.bit_generator.state)
    assert before["has_uint32"] == 1
    counts, numba, native = _run_both(args, core, _native.transport_core_lockstep, False)
    assert counts[0] > 0
    assert native[1].bit_generator.state["state"] != before["state"]
    assert native[1].bit_generator.state["has_uint32"] == 1
    assert native[1].bit_generator.state["uinteger"] == before["uinteger"]
    assert native[1].integers(0, 2**32, dtype=np.uint32) == numba[1].integers(
        0, 2**32, dtype=np.uint32
    )
    assert_same_bits(native[1].random(8), numba[1].random(8))


def test_radiative_lockstep_segment_exhaustion_preserves_draw_order(dispatch):
    calls = dispatch(capture_only=True)
    simulate(**dict(RAD_BASE, transport_core="lockstep", Ne=6, radiative_moments="exact"))
    args, core = calls[0]
    control = (args[2][0], 1, *args[2][2:])
    args = (*args[:2], control, *args[3:])
    _, _, native = _run_both(
        args,
        core,
        _native.transport_core_lockstep,
        False,
        raises=(RuntimeError, "segment buffer exhausted"),
    )
    assert native[1].bit_generator.state != args[1].bit_generator.state


# ---- grooved axis (slice 4) --------------------------------------------------
#
# The production grooved path is `_run_grooved` (lockstep) and
# `_grooved_core`/`GroovedVacuumCore` (per-electron, with vacuum-capacity
# replay). The shims below replace the two grooved Numba cores at the
# `host_pass` module boundary and compare every argument and result bit for
# bit, exactly like the ungrooved shims above.

from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.groove import blazed_groove_spec, entry_points

GROOVE_PE_FIELDS = ("seg_count", "exit_code", "vac_count")
GROOVE_VAC_FIELDS = ("vac_start", "vac_end", "vac_E", "vac_t0", "vac_id")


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


def _run_both_grooved(
    args, numba_core, native_core, per_electron, *, lazy_cutoff=True, raises=None
):
    """Bit-compare the grooved cores on deep copies of one argument tuple.

    Lockstep args are ``(Ne, rng, control, geometry, groove, materials, mott,
    state, segments, straggling)``; the per-electron args carry ``groove`` at
    index 3 and the extra ``vac_count`` array in ``pe_out``.
    """
    numba = deepcopy(args)
    native = deepcopy(args)
    if raises is None:
        result = numba_core(*numba)
        assert native_core(*native, lazy_cutoff=lazy_cutoff) == result
    else:
        cls, message = raises
        with pytest.raises(cls, match=message):
            numba_core(*numba)
        with pytest.raises(cls, match=message):
            native_core(*native, lazy_cutoff=lazy_cutoff)
        result = None

    groove_index = 3 if per_electron else 4
    state_index = 6 if per_electron else 7
    segments_index = 7 if per_electron else 8
    for name, left, right in zip(
        GROOVE_VAC_FIELDS, native[groove_index][5:10], numba[groove_index][5:10], strict=True
    ):
        _assert_array_bits(left, right, name)
    groups = [
        (state_index, CORE_FIELDS[0]),
        (segments_index, _segment_names(native[segments_index])),
    ]
    if per_electron:
        groups.append((8, GROOVE_PE_FIELDS))
    for index, names in groups:
        for name, left, right in zip(names, native[index], numba[index], strict=False):
            _assert_array_bits(left, right, name)
    _assert_array_bits(native[9][-1], numba[9][-1], "stragg_dE")
    if not per_electron:
        assert native[1].bit_generator.state == numba[1].bit_generator.state
    return result, numba, native


@pytest.fixture
def grooved_dispatch(monkeypatch):
    """Shim the two grooved Numba cores at the `host_pass` dispatch boundary."""
    lockstep_core = host_pass._transport_core_grooved
    perelectron_core = host_pass._transport_core_grooved_perelectron
    calls = []

    def install(*, capture_only=False):
        def make_shim(core, native, per_electron):
            def shim(*args):
                if capture_only:
                    calls.append((deepcopy(args), core))
                    return core(*args)
                result, numba, _ = _run_both_grooved(args, core, native, per_electron)
                calls.append((numba, result))
                groove_index = 3 if per_electron else 4
                state_index = 6 if per_electron else 7
                segments_index = 7 if per_electron else 8
                for dst, src in zip(
                    args[groove_index][5:10], numba[groove_index][5:10], strict=True
                ):
                    np.copyto(dst, src)
                for dst, src in zip(args[state_index], numba[state_index], strict=True):
                    np.copyto(dst, src)
                for dst, src in zip(args[segments_index], numba[segments_index], strict=True):
                    np.copyto(dst, src)
                if per_electron:
                    for dst, src in zip(args[8], numba[8], strict=True):
                        np.copyto(dst, src)
                np.copyto(args[9][-1], numba[9][-1])
                if not per_electron:
                    args[1].bit_generator.state = numba[1].bit_generator.state
                return result

            return shim

        monkeypatch.setattr(
            host_pass,
            "_transport_core_grooved",
            make_shim(lockstep_core, _native.transport_core_lockstep_grooved, False),
        )
        monkeypatch.setattr(
            host_pass,
            "_transport_core_grooved_perelectron",
            make_shim(perelectron_core, _native.transport_core_per_electron_grooved, True),
        )
        return calls

    return install


GROOVE_BASE = dict(
    BASE,
    E0_keV=60.0,
    E_cut_keV=5.0,
    Ne=64,
    thickness_ang=2.0e4,
    max_steps=5_000,
)

GROOVE_SPECS = [
    pytest.param(_groove_spec(2.0e4), id="wide-45"),
    pytest.param(_groove_spec(2.0), id="narrow-45"),
    pytest.param(_groove_spec(1.0e3, np.deg2rad(30.0)), id="mid-30"),
    pytest.param(_groove_spec(5.0e3, np.deg2rad(60.0)), id="mid-60"),
]


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("spec", GROOVE_SPECS)
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_grooved_parity(per_electron, spec, straggling, grooved_dispatch):
    calls = grooved_dispatch()
    result = simulate(
        **dict(
            GROOVE_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            straggling=straggling,
            groove=spec,
            **_groove_beam(spec),
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    if not per_electron:
        nseg, nvac, *_rest = calls[-1][1]
        assert nseg > 0
        assert nvac == result["vacuum_start_ang"].shape[0]


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_production_grooved_reentry_parity(per_electron, grooved_dispatch):
    """A wide groove with enough electrons: facet exits, vacuum re-entry legs
    and GROOVE_SURFACE rows all occur, and the shim verified every call."""
    calls = grooved_dispatch()
    spec = _groove_spec(2.0e4)
    result = simulate(
        **dict(
            GROOVE_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            groove=spec,
            **_groove_beam(spec),
        )
    )
    assert calls
    assert result["vacuum_start_ang"].shape[0] > 0
    assert EVENT_GROOVE_SURFACE in set(result["event_kind"])
    assert result["n_backscattered"] + result["n_cutoff_stopped"] >= 0


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("phase_frac", [0.0, 0.5, 0.98], ids=["peak", "mid", "valley"])
def test_production_grooved_valley_and_peak_phases(
    per_electron, phase_frac, grooved_dispatch, monkeypatch
):
    """Beams entering near the apex (peak), mid-facet and the valley floor."""
    spec = _groove_spec(2.0e4)
    calls = grooved_dispatch()
    sample = host_pass.initial_beam_positions
    x0 = phase_frac * spec.spacing_ang

    def placed_entry(*args, **kwargs):
        pos, slopes, record = sample(*args, **kwargs)
        groove = kwargs["groove"]
        x_e, z_e = entry_points(np.full(pos.shape[0], x0), groove)
        pos[:, 0] = x_e
        pos[:, 2] = z_e
        return pos, slopes, record

    monkeypatch.setattr(host_pass, "initial_beam_positions", placed_entry)
    result = simulate(
        **dict(
            GROOVE_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            groove=spec,
            **_groove_beam(spec),
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    assert EVENT_GROOVE_SURFACE in set(result["event_kind"])


def _graze_args(args, per_electron, max_steps=None):
    """Re-target a captured grooved call at a shallow graze near the surface.

    With the dilute composition of the capture the free path is effectively
    infinite, so every row is truncated by a real facet event: repeated
    exit/re-entry cycles, exactly the scenario of `test_groove.py`'s
    surface-event exhaustion test.
    """
    groove_index = 3 if per_electron else 4
    state_index = 6 if per_electron else 7
    control_index = 1 if per_electron else 2
    pos, dirs = args[state_index][2], args[state_index][3]
    pos[:] = (3000.0, 0.0, 8000.0)
    d = np.array([1.0, 0.0, 0.02])
    dirs[:] = d / np.linalg.norm(d)
    if max_steps is not None:
        control = (max_steps, *args[control_index][1:])
        args = (*args[:control_index], control, *args[control_index + 1 :])
    return args, groove_index


def _dilute_groove_call(grooved_dispatch, per_electron):
    """Capture one grooved call in a dilute slab (facet events dominate)."""
    calls = grooved_dispatch(capture_only=True)
    spec = _groove_spec(2.0e4)
    simulate(
        **dict(
            GROOVE_BASE,
            composition=[("C", 1e-12)],
            transport_core="per-electron" if per_electron else "lockstep",
            groove=spec,
            **_groove_beam(spec),
        )
    )
    assert calls
    return calls[0]


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_grooved_vacuum_overflow_counts_every_leg(per_electron, grooved_dispatch):
    """A small `max_vac` overflows: the count still records every leg while
    only the fitting legs are written, identically in both cores."""
    (args, core) = _dilute_groove_call(grooved_dispatch, per_electron)
    args, groove_index = _graze_args(args, per_electron)
    groove = args[groove_index]
    assert int(groove[4]) > 2  # the production vacuum budget is much larger
    small = 2
    # Lockstep buffers hold `max_vac` rows in total; the per-electron wrapper
    # allocates `batch * max_vac` (slot = i * max_vac + count), as production does.
    rows = small * args[0][1] if per_electron else small
    vac = (
        np.empty((rows, 3), dtype=float),
        np.empty((rows, 3), dtype=float),
        np.empty(rows, dtype=float),
        np.empty(rows, dtype=float),
        np.empty(rows, dtype=np.int64),
    )
    args = (*args[:groove_index], (*groove[:4], small, *vac), *args[groove_index + 1 :])
    native = (
        _native.transport_core_per_electron_grooved
        if per_electron
        else _native.transport_core_lockstep_grooved
    )
    result, numba, _ = _run_both_grooved(args, core, native, per_electron)
    if per_electron:
        assert int(numba[8][2].max()) > small
    else:
        _nseg, nvac, *_rest = result
        assert nvac > small


def test_grooved_per_electron_vacuum_capacity_replay(grooved_dispatch, monkeypatch):
    """The production per-electron wrapper replays a batch whose vacuum legs
    exceed its capacity; every replayed call is parity-checked by the shim."""
    from pyrite.montecarlo.transport import grooved_batches

    calls = grooved_dispatch()
    # Start every batch at one vacuum slot per history so replays are forced.
    monkeypatch.setattr(grooved_batches, "INITIAL_VACUUM_CAPACITY", 1)
    spec = _groove_spec(2.0e4)
    sample = host_pass.initial_beam_positions

    def placed_entry(*args, **kwargs):
        pos, slopes, record = sample(*args, **kwargs)
        pos[:] = (3000.0, 0.0, 8000.0)
        return pos, slopes, record

    monkeypatch.setattr(host_pass, "initial_beam_positions", placed_entry)
    # Dilute slab plus a shallow-graze direction: repeated facet exit/re-entry
    # cycles, so one history needs many vacuum slots (see test_groove.py).
    d = np.array([1.0, 0.0, 0.02])
    result = simulate(
        **dict(
            GROOVE_BASE,
            composition=[("C", 1e-12)],
            transport_core="per-electron",
            beam_dir=d / np.linalg.norm(d),
            tilt_polar_rad=float(spec.tilt_polar_rad),
            tilt_azim_rad=np.pi,
            groove=spec,
        )
    )
    starts = [args[0][0] for args, _ in calls]
    # At least one batch was replayed (called more than once).
    assert len(starts) > len(set(starts))
    assert result["vacuum_start_ang"].shape[0] > 1


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_grooved_lockstep_generator_continues_after_native_call(per_electron, grooved_dispatch):
    (args, core) = _dilute_groove_call(grooved_dispatch, per_electron)
    args, _ = _graze_args(args, per_electron)
    if not per_electron:
        rng = args[1]
        rng.integers(0, 2**32, dtype=np.uint32)
        before = deepcopy(rng.bit_generator.state)
        assert before["has_uint32"] == 1
        counts, numba, native = _run_both_grooved(
            args, core, _native.transport_core_lockstep_grooved, False
        )
        assert counts[0] > 0 and counts[1] > 0
        assert native[1].bit_generator.state["state"] != before["state"]
        assert native[1].bit_generator.state["has_uint32"] == 1
        assert native[1].bit_generator.state["uinteger"] == before["uinteger"]
        assert native[1].integers(0, 2**32, dtype=np.uint32) == numba[1].integers(
            0, 2**32, dtype=np.uint32
        )
        assert_same_bits(native[1].random(8), numba[1].random(8))
    else:
        # The per-electron core draws no shared-stream numbers: its keys are
        # counter-addressed, so there is no generator to continue -- verify parity.
        _run_both_grooved(args, core, _native.transport_core_per_electron_grooved, True)


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
def test_grooved_surface_event_limit_raises(per_electron, grooved_dispatch):
    """More facet events than `max_steps` raises identically in both cores."""
    (args, core) = _dilute_groove_call(grooved_dispatch, per_electron)
    args, _ = _graze_args(args, per_electron, max_steps=1)
    native = (
        _native.transport_core_per_electron_grooved
        if per_electron
        else _native.transport_core_lockstep_grooved
    )
    _run_both_grooved(
        args,
        core,
        native,
        per_electron,
        raises=(RuntimeError, "grooved surface event limit exhausted"),
    )


@pytest.mark.parametrize("per_electron", [False, True], ids=["lockstep", "per-electron"])
@pytest.mark.parametrize("spec", [_groove_spec(2.0), _groove_spec(2.0e4)], ids=["narrow", "wide"])
def test_grooved_production_outcome_counts(per_electron, spec, grooved_dispatch):
    """Grooved production runs terminate every electron exactly once."""
    calls = grooved_dispatch()
    result = simulate(
        **dict(
            GROOVE_BASE,
            transport_core="per-electron" if per_electron else "lockstep",
            groove=spec,
            **_groove_beam(spec),
        )
    )
    assert calls
    total = (
        result["n_backscattered"]
        + result["n_transmitted"]
        + result["n_side_exited"]
        + result["n_cutoff_stopped"]
        + result["n_step_limited"]
    )
    assert total == GROOVE_BASE["Ne"]
    assert result["vacuum_elec_id"].size == result["vacuum_start_ang"].shape[0]


# ---- cone-split and mixed-elastic axes (slice 5) -----------------------------
#
# The production cone-split and mixed-elastic passes select their cores through
# `host_pass.cone_split_core` / `host_pass.mixed_elastic_core`. The shims below
# replace those at the dispatch boundary and run the Numba core and the Rust
# binding on deep copies of the same arguments through the production path,
# asserting bit-identical results — including the cone-split copy buffers.

from pyrite.montecarlo.transport import core_specializations
from pyrite.montecarlo.transport.cone_split import ConeSplit, _ConeSplitPass
from pyrite.montecarlo.transport.events import EVENT_DELTA, EVENT_SOFT_HINGE
from pyrite.montecarlo.transport.mixed_elastic import MixedElasticParameters

#: Field names of the 16-entry `split_args` tuple (`_ConeSplitPass.core_args`).
SPLIT_FIELDS = (
    "sp_nx",
    "sp_ny",
    "sp_nz",
    "sp_cos_c",
    "sp_sin_c",
    "sp_policy",
    "sp_keys",
    "sp_cap",
    "sp_count",
    "sp_killed",
    "sp_pos",
    "sp_dir",
    "sp_E",
    "sp_t",
    "sp_w",
    "sp_flight",
)


def _assert_group(native_group, numba_group, names):
    for name, left, right in zip(names, native_group, numba_group, strict=True):
        if isinstance(left, np.ndarray):
            _assert_array_bits(left, right, name)
        else:
            assert left == right, name


def _run_both_split(args, numba_core, native_core, *, lazy_cutoff=True):
    """Bit-compare the cone-split cores, including the `split_args` buffers.

    The per-electron cone-split args are ``(run, control, geometry, materials,
    mott, state, segments, pe_out, straggling, inelastic_args, radiative_args,
    split_args)``; entry 11 is the 16-entry `split_args` tuple.
    """
    numba = deepcopy(args)
    native = deepcopy(args)
    result = numba_core(*numba)
    assert native_core(*native, lazy_cutoff=lazy_cutoff) == result
    groups = [
        (5, CORE_FIELDS[0]),
        (6, _segment_names(native[6])),
        (7, CORE_FIELDS[1]),
        (11, SPLIT_FIELDS),
    ]
    for index, names in groups:
        _assert_group(native[index], numba[index], names)
    _assert_array_bits(native[8][-1], numba[8][-1], "stragg_dE")
    return result, numba, native


@pytest.fixture
def cone_split_dispatch(monkeypatch):
    """Shim `host_pass.cone_split_core` at the per-electron dispatch boundary."""
    calls = []

    def install(*, capture_only=False):
        def make_shim(inelastic, radiative):
            core = core_specializations.cone_split_core(inelastic=inelastic, radiative=radiative)
            native = _native.transport_core_per_electron_cone_split

            def shim(*args):
                if capture_only:
                    calls.append((deepcopy(args), core))
                    return core(*args)
                result, numba, _ = _run_both_split(args, core, native)
                calls.append((numba, result))
                for dst, src in zip(args[5:8], numba[5:8], strict=True):
                    for out, value in zip(dst, src, strict=True):
                        np.copyto(out, value)
                np.copyto(args[8][-1], numba[8][-1])
                for dst, src in zip(args[11][8:], numba[11][8:], strict=True):
                    np.copyto(dst, src)
                return result

            return shim

        monkeypatch.setattr(
            host_pass,
            "cone_split_core",
            lambda *, inelastic, radiative: make_shim(inelastic, radiative),
        )
        return calls

    return install


@pytest.fixture
def mixed_dispatch(monkeypatch):
    """Shim `host_pass.mixed_elastic_core` at the per-electron dispatch boundary."""
    calls = []

    def install(*, capture_only=False):
        def make_shim(inelastic, radiative):
            core = core_specializations.mixed_elastic_core(inelastic=inelastic, radiative=radiative)
            native = _native.transport_core_per_electron_mixed

            def shim(*args):
                if capture_only:
                    calls.append((deepcopy(args), core))
                    return core(*args)
                result, numba, _ = _run_both(args, core, native, True)
                calls.append((numba, result))
                for dst, src in zip(args[5:8], numba[5:8], strict=True):
                    for out, value in zip(dst, src, strict=True):
                        np.copyto(out, value)
                np.copyto(args[8][-1], numba[8][-1])
                return result

            return shim

        monkeypatch.setattr(
            host_pass,
            "mixed_elastic_core",
            lambda *, inelastic, radiative: make_shim(inelastic, radiative),
        )
        return calls

    return install


#: ELSEPA multilayer stack for the cone-split runs: two elements in the first
#: layer exercise the element pick before every split event.
CONE_BASE = dict(
    BASE,
    E0_keV=50.0,
    E_cut_keV=1.0,
    Ne=8,
    transport_core="per-electron",
    elastic_model="elsepa",
    layers=[(0.0, 20.0, [("C", 0.08), ("Si", 0.03)]), (20.0, 2_000.0, [("C", 0.1136)])],
    elastic_tables=[[_elsepa_table(1.0), _elsepa_table(1.5)], [_elsepa_table(0.7)]],
    stopping_tables=[_sbethe_table(1.0), _sbethe_table(1.2)],
    energy_model="midpoint",
)

#: Cone apertures and policies: a wide forward cone, a gated side cone and a
#: narrow angle-scaled cone.
CONE_POLICIES = [
    pytest.param(
        dict(n_hat=(0.0, 0.0, 1.0), half_angle_rad=0.6, target_weight=0.05),
        id="forward-wide",
    ),
    pytest.param(
        dict(
            n_hat=(1.0, 0.0, 0.0),
            half_angle_rad=0.3,
            target_weight=0.2,
            min_energy_keV=10.0,
        ),
        id="side-gated",
    ),
    pytest.param(
        dict(
            n_hat=(0.0, 1.0, 1.0),
            half_angle_rad=0.15,
            target_weight=0.5,
            angle_scale=1.0,
        ),
        id="narrow-scaled",
    ),
]

#: Collision modes: plain, shell soft/hard, coupled radiative, both.
CONE_MODES = ["plain", "shell", "radiative", "shell-radiative"]


def _cone_mode_kwargs(mode):
    kwargs = {}
    if mode in ("shell", "shell-radiative"):
        kwargs.update(
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            inelastic_materials=["film", "substrate"],
        )
    if mode in ("radiative", "shell-radiative"):
        kwargs.update(
            E0_keV=60.0,
            E_cut_keV=10.0,
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1_000.0,
            bremslib_tables=BREMSLIB_TABLES,
        )
    return kwargs


@pytest.mark.parametrize("policy", CONE_POLICIES)
@pytest.mark.parametrize("mode", CONE_MODES)
def test_production_cone_split_parity(policy, mode, cone_split_dispatch, shell_tables):
    calls = cone_split_dispatch()
    cone = ConeSplit(**policy)
    result = simulate(
        **dict(
            CONE_BASE,
            **_cone_mode_kwargs(mode),
            _cone_split=_ConeSplitPass(cone),
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    record = result["cone_split"]
    if policy.get("n_hat") == (0.0, 0.0, 1.0):
        # The wide forward cone with a low target weight makes copies and kills
        # primaries whose analog outcome enters the cone (EXIT_CONE_SPLIT = 6),
        # all through the parity-checked buffers.
        assert record["parent"].size > 0
        assert (record["weight"] > 0.0).all()
        assert any((args[7][1] == 6).any() for args, _ in calls)
        assert record["killed"].any()


@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_cone_split_straggled_parity(straggling, cone_split_dispatch, shell_tables):
    calls = cone_split_dispatch()
    cone = ConeSplit((0.0, 0.0, 1.0), 0.6, 0.05)
    result = simulate(
        **dict(
            CONE_BASE,
            straggling=straggling,
            max_dE_frac=0.01,
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            inelastic_materials=["film", "substrate"],
            _cone_split=_ConeSplitPass(cone),
        )
    )
    assert calls
    assert result["cone_split"]["parent"].size > 0


def test_cone_split_copy_overflow_counts_every_copy(cone_split_dispatch):
    """A shrunken copy capacity overflows: the count records every copy while
    only the fitting copies are written, identically in both cores."""
    calls = cone_split_dispatch(capture_only=True)
    # A side cone the primaries rarely enter analog, with a tiny target weight
    # (keep = 1 for almost every event): each history makes many copies, and a
    # large production capacity keeps `collect` from raising.
    cone = ConeSplit((1.0, 0.0, 0.0), 0.3, 0.001, max_copies_per_electron=4096)
    # One batch covers every electron, so each per-electron copy count spans
    # the whole history and a capacity of one overflows. The thick slab gives
    # every history many elastic events.
    result = simulate(
        **dict(
            CONE_BASE,
            thickness_ang=2.0e4,
            layers=[
                (0.0, 20.0, [("C", 0.08), ("Si", 0.03)]),
                (20.0, 2.0e4, [("C", 0.1136)]),
            ],
            per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=8),
            _cone_split=_ConeSplitPass(cone),
        )
    )
    assert calls
    # Copies were really made in the production run.
    assert result["cone_split"]["parent"].size > 0
    overflow = False
    for args, core in calls:
        args = deepcopy(args)
        split = args[11]
        ne = int(split[6].size)  # sp_keys is one key per electron
        small = 1
        copies = (
            np.zeros(ne, dtype=np.int64),  # sp_count
            np.zeros(ne, dtype=np.bool_),  # sp_killed
            np.empty((ne * small, 3), dtype=float),  # sp_pos
            np.empty((ne * small, 3), dtype=float),  # sp_dir
            np.empty(ne * small, dtype=float),  # sp_E
            np.empty(ne * small, dtype=float),  # sp_t
            np.empty(ne * small, dtype=float),  # sp_w
            np.empty(ne * small, dtype=np.int64),  # sp_flight
        )
        args = (*args[:11], (*split[:7], small, *copies))
        _result, numba, _native_result = _run_both_split(
            args, core, _native.transport_core_per_electron_cone_split
        )
        # Overflow really happened in at least one batch: one history made
        # more copies than the shrunken capacity, and both cores agree.
        overflow = overflow or int(numba[11][8].max()) > small
    assert overflow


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


MIXED_BASE = dict(
    E0_keV=200.0,
    E_cut_keV=30.0,
    Ne=8,
    seed=11,
    max_steps=100_000,
    composition=[("Si", 0.05)],
    thickness_ang=2.0e4,
    elastic_model="elsepa",
    elastic_tables=[[_mixed_sr_table()]],
    stopping_tables=[_prepared_stopping(hi_eV=1.0e6)],
    energy_model="midpoint",
    transport_core="per-electron",
    transport_lut_config=TransportLUTConfig(enabled=False),
    radiative_model="uncoupled",
    per_electron_config=PerElectronTransportConfig(seg_capacity=1, max_batch=8),
)

#: Mixed parameters: the `C1 = 0` detailed limit (no extra draws) and positive
#: `C1` with several `C2` values.
MIXED_PARAMS = [
    pytest.param(MixedElasticParameters(c1=0.0, c2=0.0), id="c1-zero"),
    pytest.param(MixedElasticParameters(c1=0.05, c2=0.05), id="c1-0.05-c2-0.05"),
    pytest.param(MixedElasticParameters(c1=0.1, c2=0.15), id="c1-0.1-c2-0.15"),
    pytest.param(MixedElasticParameters(c1=0.2, c2=0.2), id="c1-0.2-c2-0.2"),
]

MIXED_MODES = ["plain", "shell", "radiative", "shell-radiative"]


def _mixed_mode_kwargs(mode):
    kwargs = {}
    if mode in ("shell", "shell-radiative"):
        kwargs.update(
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            inelastic_materials=["silicon"],
        )
    if mode in ("radiative", "shell-radiative"):
        kwargs.update(
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1_000.0,
            bremslib_tables={"Si": BREMSLIB_TABLES["Si"]},
        )
    return kwargs


@pytest.mark.parametrize("params", MIXED_PARAMS)
@pytest.mark.parametrize("mode", MIXED_MODES)
def test_production_mixed_parity(params, mode, mixed_dispatch, shell_tables):
    calls = mixed_dispatch()
    result = simulate(**dict(MIXED_BASE, **_mixed_mode_kwargs(mode), mixed_elastic=params))
    assert calls
    assert result["L_ang"].size > 0
    if params.c1 > 0.0:
        # A positive C1 plans mixed steps: hinges and/or rejected proposals.
        assert {EVENT_SOFT_HINGE, EVENT_DELTA} & set(result["event_kind"])


@pytest.mark.parametrize("params", [MIXED_PARAMS[0], MIXED_PARAMS[1]])
@pytest.mark.parametrize("straggling", [False, True], ids=["plain", "straggled"])
def test_production_mixed_straggled_parity(params, straggling, mixed_dispatch, shell_tables):
    """Mixed transport with the shell soft sampler: Urban straggling is refused
    without the shell mode, so both runs use shell-soft-hard."""
    calls = mixed_dispatch()
    result = simulate(
        **dict(
            MIXED_BASE,
            mixed_elastic=params,
            straggling=straggling,
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=50.0,
            inelastic_materials=["silicon"],
        )
    )
    assert calls
    assert result["L_ang"].size > 0
    if params.c1 > 0.0:
        assert {EVENT_SOFT_HINGE, EVENT_DELTA} & set(result["event_kind"])


def test_cone_split_binding_requires_split_args(cone_split_dispatch):
    calls = cone_split_dispatch(capture_only=True)
    cone = ConeSplit((0.0, 0.0, 1.0), 0.6, 0.05)
    simulate(**dict(CONE_BASE, _cone_split=_ConeSplitPass(cone)))
    args, _ = calls[0]
    assert len(args) == 12
    with pytest.raises(TypeError):
        _native.transport_core_per_electron_cone_split(*args[:11])
    # The split buffers must be writable outputs of the right shapes.
    readonly = deepcopy(args)
    readonly[11][8].flags.writeable = False
    with pytest.raises(ValueError, match="sp_count"):
        _native.transport_core_per_electron_cone_split(*readonly)


def test_mixed_binding_validates_mixed_args(mixed_dispatch):
    calls = mixed_dispatch(capture_only=True)
    simulate(**dict(MIXED_BASE, mixed_elastic=MixedElasticParameters()))
    args, _ = calls[0]
    mixed_args = args[11]
    with pytest.raises(TypeError):
        _native.transport_core_per_electron_mixed(*args[:11])
    with pytest.raises(ValueError, match="mix_tables"):
        _native.transport_core_per_electron_mixed(*args[:11], (*mixed_args[:2], mixed_args[2][:5]))
    with pytest.raises(ValueError, match="mix_limit"):
        _native.transport_core_per_electron_mixed(
            *args[:11], (mixed_args[0], mixed_args[1][:-1], mixed_args[2])
        )


def _assert_call_array_bits(actual, expected, name):
    if isinstance(expected, np.ndarray):
        _assert_array_bits(actual, expected, name)
    elif isinstance(expected, (tuple, list)):
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _assert_call_array_bits(left, right, f"{name}[{i}]")


@pytest.mark.parametrize(
    ("binding_suffix", "params"),
    [
        pytest.param("", dict(BASE, straggling=True), id="exact-straggled"),
        pytest.param("_lut", dict(BASE, **LUT_KWARGS), id="lut"),
        pytest.param("", dict(RAD_BASE, **RAD_SHELL_KWARGS), id="shell-radiative"),
        pytest.param(
            "_grooved",
            dict(
                GROOVE_BASE,
                groove=GROOVE_SPECS[2].values[0],
                **_groove_beam(GROOVE_SPECS[2].values[0]),
            ),
            id="grooved",
        ),
        pytest.param(
            "_cone_split",
            dict(CONE_BASE, _cone_split=_ConeSplitPass(ConeSplit((0.0, 0.0, 1.0), 0.6, 0.05))),
            id="cone-split",
        ),
        pytest.param(
            "_mixed",
            dict(MIXED_BASE, mixed_elastic=MixedElasticParameters(c1=0.1, c2=0.15)),
            id="mixed",
        ),
    ],
)
def test_production_per_electron_threads_preserve_every_output_bit(
    monkeypatch, shell_tables, binding_suffix, params
):
    name = f"transport_core_per_electron{binding_suffix}"
    binding = getattr(_native, name)
    parallel_batches = []
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setenv("PYRITE_NATIVE_THREADS", "4")

    def compare(*args, **kwargs):
        # At least four 16-history blocks and distinguish batch-local row slots
        # from global electron indices on calls after the first batch.
        start, count, *_ = args[0]
        if count >= 49:
            serial = deepcopy(args)
            two_threads = deepcopy(args)
            assert binding(*serial, **dict(kwargs, threads=1)) is None
            assert binding(*two_threads, **dict(kwargs, threads=2)) is None
            _assert_call_array_bits(two_threads, serial, "threads=2")
            assert kwargs["threads"] == 4
            result = binding(*args, **kwargs)
            _assert_call_array_bits(args, serial, "threads=4")
            parallel_batches.append(start)
            return result
        return binding(*args, **kwargs)

    monkeypatch.setattr(_native, name, compare)
    result = simulate(
        **dict(
            params,
            Ne=125,
            transport_core="per-electron",
            per_electron_config=PerElectronTransportConfig(
                seg_capacity=1, max_batch=64, probe_electrons=0
            ),
        )
    )
    assert result["L_ang"].size > 0
    assert 0 in parallel_batches
    assert any(start > 0 for start in parallel_batches)


def test_parallel_per_electron_error_preserves_serial_writes(dispatch):
    calls = dispatch(capture_only=True)
    simulate(
        **dict(
            BASE,
            Ne=64,
            transport_core="per-electron",
            per_electron_config=PerElectronTransportConfig(
                seg_capacity=1, max_batch=64, probe_electrons=0
            ),
        )
    )
    args, _ = calls[0]
    _, count, capacity, _ = args[0]
    assert count == 64
    # Keep enough space for the first block and part of the next one.
    short = tuple(column[: 24 * capacity].copy() for column in args[6])
    args = (*args[:6], short, *args[7:])
    serial, parallel = deepcopy(args), deepcopy(args)
    for call, threads in [(serial, 1), (parallel, 4)]:
        with pytest.raises(IndexError, match="seg_dir"):
            _native.transport_core_per_electron(*call, threads=threads)
    _assert_call_array_bits(parallel, serial, "threads=4")
