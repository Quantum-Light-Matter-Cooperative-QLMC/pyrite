"""Compare Ferrite's inline first-flight oracle with the current exact Numba core."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest
from numba import config

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.transport import PerElectronTransportConfig, host_pass
from pyrite.montecarlo.transport import _simulate_trajectories as simulate
from pyrite.montecarlo.transport.cores import EXIT_CUTOFF_STOPPED, EXIT_STEP_LIMITED
from pyrite.montecarlo.transport.events import (
    EVENT_CUTOFF,
    EVENT_ELASTIC,
    TransportStepLimitError,
)

ENERGY_EV = np.array([1_000.0, 10_000.0, 30_000.0, 80_000.0])
# Relativistic clock includes sqrt(1 - gamma**-2), with cancellation at 25 keV.
# The direction can include two library trig evaluations and a normalization.
RTOL = 128 * np.finfo(np.float64).eps
DIRECTION_ATOL = 32 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native_flight():
    site = os.environ.get("PYRITE_TEST_FERRITE_FLIGHT_SITE")
    if not site:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    entry = native.transport_first_flight
    assert isbuiltin(entry)
    compiled = import_module(entry.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert not config.DISABLE_JIT
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return entry


def _elsepa_table(numerator, angular_order):
    # The energy knots and the first DCS shape come from Ferrite 56dc57a7607b,
    # tests/montecarlo/transport/test_native_transport_core_parity.py.
    mu = np.linspace(0.0, 1.0, 17)
    return dict(
        energy_eV=ENERGY_EV,
        total_elastic_cm2=numerator * np.array([3e-18, 1e-18, 6e-19, 4e-19]),
        mu=mu,
        dcs_cm2_sr=numerator * 1e-20 / (angular_order + np.array([[0.10], [0.13], [0.18], [0.21]])),
    )


def _packed_inputs(materials, mott):
    n_stop, log_energy, log_rate = materials[-3:]
    stopping = (log_energy[0, : n_stop[0]], log_rate[0, : n_stop[0]])
    has, start, count, log_e, log_r, cdf, pdf, mu, guide = mott[5:]
    elastic = []
    for offset, length in zip(start[has], count[has], strict=True):
        rows = slice(offset, offset + length)
        elastic.append((log_e[rows], log_r[rows], cdf[rows], pdf[rows], guide[rows]))
    return stopping, mu, elastic


def _assert_flight(result, state, segments, outputs, electron, lane, slot, entrance):
    length, energy, elapsed, direction, element, counter = result
    start_position, start_direction, start_energy, start_clock = entrance
    _, clock, pos, dirs, carried_energy, cutoff = state
    lengths, energies, times, ids, layers, end_energy, end_time, flight, substep, event = segments[
        2:
    ]
    is_cutoff = element is None
    assert (ids[slot], layers[slot], flight[slot], substep[slot]) == (electron, 0, 0, 0)
    assert event[slot] == (EVENT_CUTOFF if is_cutoff else EVENT_ELASTIC)
    counts, exits = outputs
    assert counts[lane] == 1
    assert exits[lane] == (EXIT_CUTOFF_STOPPED if is_cutoff else EXIT_STEP_LIMITED)
    assert energies[slot] == start_energy and times[slot] == start_clock
    assert 0.0 < energy <= start_energy
    if is_cutoff:
        assert energy == cutoff[electron] and counter == 1
    np.testing.assert_allclose(
        [length, energy, start_clock + elapsed],
        [lengths[slot], end_energy[slot], end_time[slot]],
        rtol=RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        [energy, start_clock + elapsed],
        [carried_energy[electron], clock[electron]],
        rtol=RTOL,
        atol=0,
    )
    np.testing.assert_array_equal(segments[0][slot], start_direction)
    np.testing.assert_allclose(
        start_position + 0.5 * length * start_direction,
        segments[1][slot],
        rtol=RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        start_position + length * start_direction,
        pos[electron],
        rtol=RTOL,
        atol=0,
    )
    np.testing.assert_allclose(dirs[electron], direction, rtol=RTOL, atol=DIRECTION_ATOL)


@pytest.mark.slow  # Cold compilation of the exact Numba core can exceed five seconds.
@pytest.mark.parametrize(("compound", "cutoff"), [(False, 5.0), (True, 5.0), (True, 24.9999)])
def test_native_first_flight_matches_numba(native_flight, monkeypatch, compound, cutoff):
    reference = host_pass.exact_ungrooved_core
    selected = set()
    draws = set()
    visited = []

    def lookup(**flags):
        assert flags == dict(per_electron=True, inelastic=False, radiative=False)
        core = reference(**flags)

        def compare(run, control, geometry, materials, mott, state, segments, outputs, straggling):
            start, count, cap, keys = run
            stopping, mu, elastic = _packed_inputs(materials, mott)
            _, clocks, positions, directions, energies, cutoffs = state
            inputs = [
                (positions[e].copy(), directions[e].copy(), energies[e], clocks[e])
                for e in range(start, start + count)
            ]
            result = core(
                run, control, geometry, materials, mott, state, segments, outputs, straggling
            )
            for lane, entrance in enumerate(inputs):
                e = start + lane
                args = (int(keys[e]), entrance[2], cutoffs[e], entrance[1], stopping, mu, elastic)
                actual = native_flight(*args)
                # Independent calls must restart at the same counter and replay bitwise.
                replay = native_flight(*args)
                np.testing.assert_array_equal(
                    np.asarray(actual[:3]).view(np.uint64), np.asarray(replay[:3]).view(np.uint64)
                )
                np.testing.assert_array_equal(
                    np.asarray(actual[3]).view(np.uint64), np.asarray(replay[3]).view(np.uint64)
                )
                assert actual[4:] == replay[4:]
                _assert_flight(actual, state, segments, outputs, e, lane, lane * cap, entrance)
                selected.add(actual[4])
                draws.add(actual[5])
                visited.append(e)
            return result

        return compare

    monkeypatch.setattr(host_pass, "exact_ungrooved_core", lookup)
    mu = np.linspace(0.0, 1.0, 17)
    composition = [("C", 0.1136)]
    tables = [_elsepa_table(1.0, mu)]
    if compound:
        composition.append(("Si", 0.075))
        tables.append(_elsepa_table(1.5, 1.0 - mu))
    kwargs = dict(
        E0_keV=25.0,
        E_cut_keV=cutoff,
        thickness_ang=20_000.0,
        Ne=16,
        seed=19,
        max_steps=1,
        transport_core="per-electron",
        per_electron_config=PerElectronTransportConfig(seg_capacity=2, max_batch=3),
        composition=composition,
        elastic_tables=[tables],
        stopping_tables=[
            dict(
                stopping_energy_eV=ENERGY_EV,
                stopping_eV_per_angstrom=np.array([7.0, 4.0, 2.0, 1.0]),
            )
        ],
        radiative_model="uncoupled",
    )
    if cutoff > 24.0:
        result = simulate(**kwargs)
        assert result["n_cutoff_stopped"] == kwargs["Ne"]
        np.testing.assert_array_equal(result["electron_id"], np.arange(kwargs["Ne"]))
        assert selected == {None}
        assert draws == {1}
    else:
        with pytest.raises(TransportStepLimitError):
            simulate(**kwargs)
        assert selected == ({0, 1} if compound else {0})
        assert draws == ({4} if compound else {3})
    assert visited == list(range(kwargs["Ne"]))
