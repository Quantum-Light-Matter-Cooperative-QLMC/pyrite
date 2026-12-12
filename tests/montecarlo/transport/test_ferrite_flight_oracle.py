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


def _row_starts(counts, cap):
    """First scratch row of each history: the serial CPU core appends densely (#2013)."""
    recorded = np.minimum(np.asarray(counts), cap)
    return np.concatenate(([0], np.cumsum(recorded)[:-1]))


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
            first_rows = _row_starts(outputs[0], cap)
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
                _assert_flight(
                    actual, state, segments, outputs, e, lane, first_rows[lane], entrance
                )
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


def _assert_prefix_replay(short, full):
    for before, after in zip(short, full[: len(short)], strict=True):
        assert before[4:] == after[4:]
        np.testing.assert_array_equal(
            np.asarray((*before[:3], *before[3])).view(np.uint64),
            np.asarray((*after[:3], *after[3])).view(np.uint64),
        )


def _assert_history_rows(rows, segments, electron, first_row, entrance):
    position, direction, energy, clock = entrance
    directions, midpoints, lengths, energies, times, ids, layers = segments[:7]
    end_energy, end_time, flight, substep, event = segments[7:]
    distance = 0.0
    for flight_id, row in enumerate(rows):
        length, end, elapsed, next_direction, element, counter = row
        slot = first_row + flight_id
        assert (ids[slot], layers[slot], flight[slot], substep[slot]) == (electron, 0, flight_id, 0)
        assert event[slot] == (EVENT_CUTOFF if element is None else EVENT_ELASTIC)
        assert counter == 4 * flight_id + (1 if element is None else 4)
        np.testing.assert_allclose(
            [lengths[slot], energies[slot], times[slot], end_energy[slot], end_time[slot]],
            [length, energy, clock, end, clock + elapsed],
            rtol=RTOL,
            atol=0,
        )
        np.testing.assert_allclose(directions[slot], direction, rtol=RTOL, atol=DIRECTION_ATOL)
        distance += length
        np.testing.assert_allclose(
            midpoints[slot],
            position + 0.5 * length * direction,
            rtol=RTOL,
            atol=DIRECTION_ATOL * distance,
        )
        position = position + length * direction
        direction, energy, clock = np.asarray(next_direction), end, clock + elapsed
    return position, direction, energy, clock


@pytest.mark.slow  # The first-flight module also covers cold Numba compilation.
def test_native_material_history_matches_capacity_replay(native_flight, monkeypatch):
    native = import_module(native_flight.__module__).transport_material_history
    assert isbuiltin(native)
    reference = host_pass.exact_ungrooved_core
    prefixes = {}
    replayed = set()
    max_flights = 96
    electron_count = 6

    def lookup(**flags):
        assert flags == dict(per_electron=True, inelastic=False, radiative=False)
        core = reference(**flags)

        def compare(run, control, geometry, materials, mott, state, segments, outputs, straggling):
            start, count, cap, keys = run
            stopping, mu, elastic = _packed_inputs(materials, mott)
            _, clocks, positions, directions, energies, cutoffs = state
            entrances = [
                (positions[e].copy(), directions[e].copy(), energies[e], clocks[e])
                for e in range(start, start + count)
            ]
            result = core(
                run, control, geometry, materials, mott, state, segments, outputs, straggling
            )
            seg_count, exits = outputs
            first_rows = _row_starts(seg_count, cap)
            for lane, entrance in enumerate(entrances):
                e = start + lane
                _, direction, energy, _ = entrance
                native_inputs = (
                    (int(keys[e]), energy, cutoffs[e], direction),
                    stopping,
                    mu,
                    elastic,
                )
                needed, stopped, rows = native(*native_inputs, max_flights, cap)
                assert needed == seg_count[lane] and len(rows) == min(needed, cap)
                assert stopped and exits[lane] == EXIT_CUTOFF_STOPPED
                if e == 0 and cap == 1:
                    assert native(*native_inputs, max_flights, 0) == (needed, True, [])
                    limited_count, limited_stopped, limited_rows = native(*native_inputs, 1, 1)
                    assert (limited_count, limited_stopped) == (1, False)
                    _assert_prefix_replay(limited_rows, rows)
                sample = np.asarray((*entrance[0], *direction, energy, entrance[3])).view(np.uint64)
                if e in prefixes:
                    old_key, old_sample, old_rows = prefixes.pop(e)
                    assert keys[e] == old_key
                    np.testing.assert_array_equal(sample, old_sample)
                    _assert_prefix_replay(old_rows, rows)
                    replayed.add(e)
                final = _assert_history_rows(rows, segments, e, first_rows[lane], entrance)
                if needed > cap:
                    prefixes[e] = (keys[e], sample, rows)
                    continue
                pos, direction, energy, clock = final
                assert energy == energies[e] == cutoffs[e]
                np.testing.assert_allclose(clock, clocks[e], rtol=RTOL, atol=0)
                np.testing.assert_allclose(pos, positions[e], rtol=RTOL, atol=DIRECTION_ATOL)
                np.testing.assert_allclose(direction, directions[e], rtol=RTOL, atol=DIRECTION_ATOL)
            return result

        return compare

    monkeypatch.setattr(host_pass, "exact_ungrooved_core", lookup)
    # Tight forward lobes keep the sampled paths away from the slab exit.
    # The high rate and near entrance cutoff force a small, bounded replay.
    mu = np.r_[np.linspace(0.0, 0.005, 16), 1.0]
    tables = [
        _elsepa_table(scale, mu)
        | dict(
            mu=mu,
            dcs_cm2_sr=np.broadcast_to(
                np.maximum(1e-14, np.exp(-mu / width)), (ENERGY_EV.size, mu.size)
            ).copy(),
        )
        for scale, width in [(65.0, 0.0002), (90.0, 0.0004)]
    ]
    result = simulate(
        E0_keV=25.0,
        E_cut_keV=24.5,
        thickness_ang=20_000.0,
        Ne=electron_count,
        seed=19,
        max_steps=max_flights,
        transport_core="per-electron",
        per_electron_config=PerElectronTransportConfig(
            seg_capacity=1, max_batch=electron_count, probe_electrons=0
        ),
        composition=[("C", 0.1136), ("Si", 0.075)],
        elastic_tables=[tables],
        stopping_tables=[
            dict(
                stopping_energy_eV=ENERGY_EV,
                stopping_eV_per_angstrom=np.array([7.0, 4.0, 2.0, 1.0]),
            )
        ],
        radiative_model="uncoupled",
    )
    assert not prefixes
    assert replayed == set(range(electron_count))
    assert result["n_cutoff_stopped"] == electron_count
    counts = np.bincount(result["elec_id"], minlength=electron_count)
    assert np.all(counts > 1)
    np.testing.assert_array_equal(result["elec_id"], np.repeat(np.arange(electron_count), counts))


def test_native_hard_shell_payload_matches_numba(native_flight):
    from pyrite.montecarlo.transport.hard_inelastic import _sample_hard_collision

    native = import_module(native_flight.__module__)
    rates = np.array([[1.0, 3.0], [2.0, 4.0], [4.0, 2.0]])
    channels = (
        rates,
        np.array([0.0, 100.0, 100.0]),
        np.array([70.0, 200.0, 200.0]),
        np.arange(3, dtype=np.int64),
        np.array([11, 31, 32], dtype=np.int64),
    )
    direction = (0.6, 0.0, 0.8)
    codes, absorption = set(), set()
    for target in (0.5, 2.0, 5.0):
        for end_energy, secondaries in ((1.001, True), (24.0, True), (24.0, False)):
            energies = (25_000.0, end_energy, 1.0, 50.0)
            for uniform in (0.0, 0.1, 0.5, np.nextafter(1.0, 0.0)):
                uniforms = (uniform, 0.62, 0.71)
                result = native.transport_hard_collision(
                    target, energies, uniforms, direction, channels, (0, 0.25), secondaries
                )
                expected = _sample_hard_collision(
                    target,
                    *energies[:3],
                    *uniforms,
                    *direction,
                    0,  # layer: the Numba sampler reads packed (layer, ...) tables
                    rates[None],
                    3,
                    0,
                    0.25,
                    *(column[None] for column in channels[1:]),
                    energies[3],
                    secondaries,
                )
                assert (result[1], result[-1]) == (expected[1], expected[-1])
                codes.add(result[1])
                absorption.add(result[-1])
                np.testing.assert_allclose(result[0], expected[0], rtol=RTOL, atol=0)
                np.testing.assert_allclose(
                    result[2:7], expected[2:7], rtol=RTOL, atol=DIRECTION_ATOL
                )
    assert codes == {11, 31, 32}
    assert absorption == {False, True}


def test_native_hard_photon_moments_and_payload_match_numba(native_flight):
    from pyrite.montecarlo.transport._jit_radiative import (
        radiative_moments_scalar,
        sample_hard_photon_energy_scalar,
    )

    native = import_module(native_flight.__module__)
    table = (
        np.array([10.0, 30.0, 80.0]),
        np.array([0.0, 0.05, 0.3, 1.0]),
        np.array([0.85, 0.95, 0.99]),
        np.array([[1.0, 1.2, 1.5, 1.1], [1.3, 1.2, 1.6, 1.4], [1.2, 1.4, 1.3, 1.7]]),
    )
    for energy in (10_000.0, 25_000.0, 80_000.0):
        for plasma in (0.0, 20.0):
            expected_moments = radiative_moments_scalar(*table, 6.0, energy, 300.0, plasma)
            for uniform in (0.01, 0.25, 0.99):
                args = (6.0, energy, 300.0, uniform, plasma)
                moments, photon = native.transport_hard_photon(table, *args)
                expected_photon = sample_hard_photon_energy_scalar(*table, *args)
                assert 300.0 <= photon <= energy
                np.testing.assert_allclose(moments, expected_moments, rtol=RTOL, atol=0)
                np.testing.assert_allclose(photon, expected_photon, rtol=RTOL, atol=0)


def _coupled_layers(geometry, materials, mott, n_histories):
    """Synthetic two-element tables make both rare hard processes observable."""
    n_layers, interfaces, _, _, _, _, _, tops, bottoms = geometry
    n_stop, log_e, log_s = materials[-3:]
    has, starts, counts, el_e, el_r, cdf, pdf, mu, guides = mott[5:]
    grid = np.log([1.0, 10.0, 30.0, 80.0])
    channel_rates = np.array([[0.002] * 4, [0.008] * 4])
    ionization = np.array([0.0, 100.0])
    resonance = np.array([70.0, 160.0])
    branch = np.array([0, 2], dtype=np.int64)
    code = np.array([0, 1], dtype=np.int16)
    shell = (
        50.0,
        grid,
        channel_rates.sum(axis=0),
        np.full(4, 4e-5),
        (channel_rates, ionization, resonance, branch, code),
    )
    element = (
        np.array([1.0, 30.0, 80.0]),
        np.array([0.0, 0.05, 0.3, 1.0]),
        np.array([0.85, 0.95, 0.99]),
        1e8 * np.array([[1.0, 1.2, 1.5, 1.1], [1.3, 1.2, 1.6, 1.4], [1.2, 1.4, 1.3, 1.7]]),
    )
    layers = []
    for layer in range(n_layers):
        stop = slice(0, n_stop[layer])
        elastic = []
        for offset, length in zip(
            starts[layer, has[layer]], counts[layer, has[layer]], strict=True
        ):
            rows = slice(offset, offset + length)
            elastic.append((el_e[rows], el_r[rows], cdf[rows], pdf[rows], guides[rows]))
        layers.append(
            (
                (tops[layer], bottoms[layer]),
                (log_e[layer, stop], log_s[layer, stop]),
                elastic,
                shell,
                [(6, 1e23, element), (14, 1e23, element)],
            )
        )
    shell_args = (
        np.arange(n_histories, dtype=np.uint64) + 100,
        50.0,
        np.full(n_layers, grid.size, dtype=np.int64),
        np.stack([grid] * n_layers),
        np.stack([shell[2]] * n_layers),
        np.stack([shell[3]] * n_layers),
        np.full(n_layers, 2, dtype=np.int64),
        *(np.stack([column] * n_layers) for column in shell[4]),
    )
    rad_args = (
        np.arange(n_histories, dtype=np.uint64) + 200,
        500.0,
        np.full(n_layers, 2, dtype=np.int32),
        np.full((n_layers, 2), 3, dtype=np.int32),
        np.tile(np.array([6, 14], dtype=np.int32), (n_layers, 1)),
        np.full((n_layers, 2), 1e23),
        *(np.tile(column, (n_layers, 2) + (1,) * column.ndim) for column in element),
        np.full(n_layers, 20.0),
    )
    return layers, interfaces, mu, shell_args, rad_args


def _with_prepared_moments(rad):
    from pyrite.montecarlo.transport._jit_moment_lookup import exact_moments

    energy = np.geomspace(9_000.0, 27_000.0, 32)
    n_layers = rad[2].size
    energies = np.tile(energy, n_layers)
    rates = np.empty(rad[4].shape[1])
    values = np.array(
        [
            (*exact_moments(rad, layer, value, rates), 0.0)
            for layer in range(n_layers)
            for value in energy
        ]
    )
    return (
        *rad[:-1],
        np.concatenate(
            [
                rad[-1],
                energy.size * np.arange(n_layers),
                np.full(n_layers, energy.size),
                energies,
                np.log(energies),
                values.ravel(),
            ]
        ),
    )


def _assert_coupled_row(actual, columns, index, electron):
    (direction, midpoint), scalars, discrete, payload, counters = actual
    layer, flight, substep, event = discrete
    assert (electron, layer, flight, substep, event) == tuple(
        columns[i][index] for i in (5, 6, 9, 10, 11)
    )
    hard_loss, channel, secondary, photon_energy, z = payload
    assert (channel, z) == (columns[13][index], columns[16][index])
    np.testing.assert_allclose(direction, columns[0][index], rtol=RTOL, atol=DIRECTION_ATOL)
    np.testing.assert_allclose(midpoint, columns[1][index], rtol=RTOL, atol=2e-11)
    np.testing.assert_allclose(
        scalars, [columns[i][index] for i in (2, 3, 4, 7, 8)], rtol=RTOL, atol=0
    )
    np.testing.assert_allclose(
        [hard_loss, photon_energy], [columns[12][index], columns[15][index]], rtol=RTOL, atol=0
    )
    np.testing.assert_allclose(secondary, columns[14][index], rtol=RTOL, atol=DIRECTION_ATOL)
    return counters


@pytest.mark.slow
@pytest.mark.parametrize(
    ("straggling", "prepared"),
    ((False, False), (True, False), (False, True)),
)
def test_native_coupled_history_rows_and_replay(native_flight, monkeypatch, straggling, prepared):
    from pyrite.montecarlo.transport.batching import _alloc_batch_scratch
    from pyrite.montecarlo.transport.events import (
        EVENT_HARD_INELASTIC,
        EVENT_HARD_RADIATIVE,
        EVENT_LAYER_BOUNDARY,
        EVENT_SUBSTEP,
    )

    native = import_module(native_flight.__module__).transport_electron_history
    original = host_pass.exact_ungrooved_core
    n_histories = 8
    max_steps = 256
    events = set()

    def lookup(**flags):
        ordinary = original(**flags)
        reference = original(per_electron=True, inelastic=True, radiative=True)

        def compare(run, controls, geometry, materials, mott, state, segments, out, soft):
            start, count, _, keys = run
            layers, interfaces, mu, shell, rad = _coupled_layers(
                geometry, materials, mott, n_histories
            )
            bound = None
            if prepared:
                from pyrite.montecarlo.transport import _jit_cutoff_bound as cutoff_bound

                rad = _with_prepared_moments(rad)
                bound = np.zeros(geometry[0])
                ok = cutoff_bound.sbethe_cutoff_bound(bound, *materials[11:13], materials[14])
                ok = cutoff_bound.add_soft_moment_bound(ok, bound, rad[2], rad[-1], state[-1])
                assert cutoff_bound.widen_cutoff_bound(ok, bound)
            reference_controls = (max_steps, n_histories * max_steps, 2, 1, 0.0015)
            copies = tuple(column.copy() for column in state)
            reference_rows = _alloc_batch_scratch(
                np, count, max_steps, True, True, True, secondaries=True
            )
            counts, exits = np.empty(count, np.int64), np.empty(count, np.int8)
            loss = np.zeros(n_histories)
            reference(
                (start, count, max_steps, keys),
                reference_controls,
                geometry,
                materials,
                mott,
                copies,
                reference_rows,
                (counts, exits),
                (straggling, loss),
                shell,
                rad,
            )
            alive, clock, pos, directions, energy, cutoff = state
            first_rows = _row_starts(counts, max_steps)
            for lane, electron in enumerate(range(start, start + count)):
                entrance = (
                    (int(keys[electron]), int(shell[0][electron]), int(rad[0][electron])),
                    (pos[electron], directions[electron], energy[electron], clock[electron]),
                    cutoff[electron],
                    alive[electron],
                )
                args = (
                    entrance,
                    (max_steps, reference_controls[-1], True, straggling),
                    layers,
                    interfaces,
                    None,
                    mu,
                    (rad[1], rad[-1]),
                    bound,
                )
                full = native(*args, max_steps)
                short = native(*args, 1)
                final, needed, code, lost, counters, rows = full
                assert (needed, code) == (counts[lane], exits[lane])
                assert full[:-1] == short[:-1] and rows[:1] == short[-1]
                assert full == native(*args, max_steps)
                expected_draws = np.zeros(3, dtype=np.uint64)
                for row, index in zip(
                    rows, range(first_rows[lane], first_rows[lane] + needed), strict=True
                ):
                    events.add(row[2][-1])
                    row_counters = _assert_coupled_row(row, reference_rows, index, electron)
                    if reference_rows[10][index] == 0:
                        expected_draws += 1  # Three optical depths at flight start.
                    if reference_rows[11][index] == EVENT_ELASTIC:
                        expected_draws[0] += 3  # Compound element, angle, azimuth.
                    if reference_rows[13][index] >= 0:
                        expected_draws[1] += 4  # Channel, transfer, recoil, azimuth.
                    if reference_rows[15][index] > 0:
                        expected_draws[2] += 2  # Photon element and energy.
                    np.testing.assert_array_equal(row_counters, expected_draws)
                if rows:
                    assert rows[-1][-1] == counters
                for result, expected in zip(
                    final, (copies[2], copies[3], copies[4], copies[1]), strict=True
                ):
                    np.testing.assert_allclose(result, expected[electron], rtol=RTOL, atol=2e-11)
                np.testing.assert_allclose(lost, loss[electron], rtol=RTOL, atol=0)
            return ordinary(run, controls, geometry, materials, mott, state, segments, out, soft)

        return compare

    monkeypatch.setattr(host_pass, "exact_ungrooved_core", lookup)
    mu = np.linspace(0.0, 1.0, 17)
    composition = [("C", 0.1136), ("Si", 0.075)]
    elastic = [_elsepa_table(5.0, mu), _elsepa_table(8.0, 1.0 - mu)]
    stopping = dict(
        stopping_energy_eV=ENERGY_EV,
        stopping_eV_per_angstrom=np.array([7.0, 4.0, 2.0, 1.0]),
    )
    simulate(
        E0_keV=25.0,
        E_cut_keV=10.0,
        thickness_ang=500.0,
        Ne=n_histories,
        seed=91,
        max_steps=max_steps,
        transport_core="per-electron",
        per_electron_config=PerElectronTransportConfig(seg_capacity=max_steps, max_batch=3),
        layers=[(0.0, 5.0, composition), (5.0, 500.0, composition)],
        elastic_tables=[elastic, elastic],
        stopping_tables=[stopping, stopping],
        radiative_model="uncoupled",
    )
    assert {
        EVENT_LAYER_BOUNDARY,
        EVENT_HARD_INELASTIC,
        EVENT_HARD_RADIATIVE,
        EVENT_SUBSTEP,
    } <= events


@pytest.mark.slow
@pytest.mark.parametrize(
    ("elastic_model", "compound", "mixed_c1"),
    [
        ("elsepa", False, None),
        ("sr", False, None),
        ("mott", False, None),
        ("sr", True, None),
        ("mott", True, None),
        ("elsepa", False, 0.05),
        ("elsepa", True, 0.05),
        ("elsepa", True, 0.0),
    ],
)
def test_native_copy_producer_preserves_cascade_lineage(
    native_flight, monkeypatch, elastic_model, compound, mixed_c1
):
    from dataclasses import replace

    from pyrite._mixed_elastic_policy import MixedElasticParameters
    from pyrite.materials import CATALOG
    from pyrite.montecarlo import shell_configuration
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from pyrite.montecarlo.transport.events import (
        EVENT_DELTA,
        EVENT_SOFT_HINGE,
        check_segment_event_contract,
    )
    from pyrite.montecarlo.transport.secondaries import secondary_energy_balance
    from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")

    native = load_native_cpu(force=True)
    mixed = mixed_c1 is not None
    run_batch = native.transport_electron_batch
    assert isbuiltin(run_batch) and run_batch.__module__ == native_flight.__module__
    ranges = []

    def record(ranges_and_capacity, *args, **kwargs):
        assert ("analytic_elastic" in kwargs) == (elastic_model != "elsepa")
        assert ("mixed_elastic" in kwargs) == mixed
        outputs = run_batch(ranges_and_capacity, *args, **kwargs)
        ranges.append((ranges_and_capacity, outputs[1][0].copy()))
        return outputs

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=14)
    table = replace(
        table,
        incident_energy_keV=np.r_[1.0, table.incident_energy_keV[1:-1], 200.0],
        scaled_sdcs_mb=table.scaled_sdcs_mb * 2.5e4,
        scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * 2.5e4,
    )
    material = "silicon"
    kwargs = dict(
        E0_keV=30.0,
        E_cut_keV=5.0,
        thickness_ang=40_000.0,
        Ne=24,
        seed=11,
        max_steps=20_000,
        transport_core="per-electron",
        energy_model="midpoint",
        elastic_model=elastic_model,
        composition=CATALOG.crystal(material).composition,
        stopping_tables=[resolve_catalog_table(material).arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=[material],
        secondary_threshold_eV=1_000.0,
        radiative_model="bremslib-soft-hard",
        radiative_moments="exact",
        radiative_cutoff_eV=1_000.0,
        bremslib_tables={"Si": table},
    )
    if compound:
        # Two elements exercise per-element analytic rate selection.
        kwargs["composition"] = [("C", 0.1136), ("Si", 0.075)]
        carbon = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)
        kwargs["bremslib_tables"] = {
            "C": replace(
                carbon,
                incident_energy_keV=table.incident_energy_keV,
                scaled_sdcs_mb=carbon.scaled_sdcs_mb * 2.5e4,
                scaled_ddcs_mb_sr=carbon.scaled_ddcs_mb_sr * 2.5e4,
            ),
            "Si": table,
        }
    if mixed:
        # C1 = 0 leaves every panel entirely hard, including compound layers.
        kwargs["mixed_elastic"] = MixedElasticParameters(c1=mixed_c1, c2=0.05)
    elif elastic_model == "elsepa":
        kwargs["elastic_tables"] = [[_elsepa_table(20.0, np.linspace(0.0, 1.0, 17))]]
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "per-electron")
    monkeypatch.delenv("PYRITE_FERRITE_TRANSPORT", raising=False)
    expected = simulate(**kwargs, per_electron_config=PerElectronTransportConfig(seg_capacity=512))
    monkeypatch.setenv("PYRITE_FERRITE_TRANSPORT", "1")
    monkeypatch.setattr(native, "transport_electron_batch", record)
    actual = simulate(
        **kwargs,
        per_electron_config=PerElectronTransportConfig(
            seg_capacity=1, max_batch=3, probe_electrons=0
        ),
    )
    assert ranges
    assert any(counts.max() > specs[2] for specs, counts in ranges), ranges
    assert any(specs[0] > 0 for specs, _ in ranges)
    assert np.any(actual["generation"] > 0)
    replayed = simulate(
        **kwargs, per_electron_config=PerElectronTransportConfig(seg_capacity=512, max_batch=7)
    )
    for field in (
        "electron_id",
        "track_id",
        "generation",
        "flight_id",
        "substep_id",
        "event_kind",
        "hard_channel",
        "hard_radiative_Z",
    ):
        np.testing.assert_array_equal(actual[field], expected[field], err_msg=field)
        np.testing.assert_array_equal(actual[field], replayed[field], err_msg=field)
    for field in (
        "r_mid",
        "v_hat",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "hard_W_keV",
        "hard_radiative_k_eV",
    ):
        np.testing.assert_allclose(
            actual[field], expected[field], rtol=RTOL, atol=2e-11, err_msg=field
        )
        np.testing.assert_array_equal(actual[field], replayed[field], err_msg=field)
    for field in ("lineage_key", "parent_hard_ordinal", "launch_kind"):
        np.testing.assert_array_equal(
            actual["secondary_tracks"][field],
            expected["secondary_tracks"][field],
            err_msg=field,
        )
    if mixed_c1 == 0.0:
        assert not {EVENT_SOFT_HINGE, EVENT_DELTA}.intersection(actual["event_kind"])
    elif mixed:
        assert {EVENT_SOFT_HINGE, EVENT_DELTA} <= set(np.unique(actual["event_kind"]))
    check_segment_event_contract(dict(actual, electron_id=actual["track_id"]))
    energy = secondary_energy_balance(actual)
    assert energy["radiated_keV"] > 0.0
    assert abs(energy["residual_keV"]) <= 1e-9 * energy["incident_keV"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("compound", "moments", "owned"),
    [(False, "exact", "0"), (True, "table", "1"), (False, "table", "accounted")],
)
def test_native_cone_split_matches_numba_copies_and_kills(
    native_flight, monkeypatch, compound, moments, owned
):
    from dataclasses import replace

    from pyrite.materials import CATALOG
    from pyrite.montecarlo import shell_configuration
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from pyrite.montecarlo.transport.cone_split import ConeSplit
    from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")

    native = load_native_cpu(force=True)
    run_batch = native.transport_electron_batch
    launches = []

    def record(*args, **kwargs):
        launches.append("cone_split" in kwargs)
        return run_batch(*args, **kwargs)

    tables = {}
    for z, symbol in ((14, "Si"), (6, "C")):
        table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=z)
        energies = np.r_[1.0, table.incident_energy_keV[1:-1], 200.0]
        tables[symbol] = replace(table, incident_energy_keV=energies)
    composition = (
        [("C", 0.1136), ("Si", 0.075)] if compound else CATALOG.crystal("silicon").composition
    )
    kwargs = dict(
        E0_keV=30.0,
        E_cut_keV=5.0,
        thickness_ang=40_000.0,
        Ne=24,
        seed=11,
        max_steps=20_000,
        transport_core="per-electron",
        energy_model="midpoint",
        elastic_model="elsepa",
        composition=composition,
        stopping_tables=[resolve_catalog_table("silicon").arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=["silicon"],
        radiative_model="bremslib-soft-hard",
        radiative_moments=moments,
        radiative_cutoff_eV=1_000.0,
        bremslib_tables=tables,
        # A small u_ref exercises the angle-scaled roulette.
        _cone_split=ConeSplit((1.0, 0.0, 0.0), 0.4, 0.05, 4096, angle_scale=1.0),
    )
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "per-electron")
    monkeypatch.delenv("PYRITE_FERRITE_TRANSPORT", raising=False)
    expected = simulate(**kwargs, per_electron_config=PerElectronTransportConfig(seg_capacity=512))
    monkeypatch.setenv("PYRITE_FERRITE_TRANSPORT", "1")
    monkeypatch.setenv("PYRITE_FERRITE_TRANSPORT_OWNED", owned)
    monkeypatch.setattr(native, "transport_electron_batch", record)
    actual = simulate(
        **kwargs,
        per_electron_config=PerElectronTransportConfig(
            seg_capacity=1, max_batch=3, probe_electrons=0
        ),
    )
    # Primaries split; their copies are a launched generation without splitting.
    assert True in launches and False in launches
    want, got = expected["cone_split"], actual["cone_split"]
    assert want["parent"].size > 0 and want["killed"].any()
    for field in ("parent", "flight", "stream_keys", "killed"):
        np.testing.assert_array_equal(got[field], want[field], err_msg=field)
    for field in ("r_ang", "E_keV", "t_ang"):
        np.testing.assert_allclose(got[field], want[field], rtol=RTOL, atol=2e-11, err_msg=field)
    # The budget test_ferrite_cone_split.py gives cone_split_event across libms.
    for field in ("v_hat", "weight"):
        np.testing.assert_allclose(got[field], want[field], rtol=2e-12, atol=5e-15, err_msg=field)
    # Copies' flights amplify that budget: moving Numba's launch directions by
    # 2e-12 moved these rows by up to 6.4e-7 Å, 6.5e-12 and 7.5e-11 keV.
    primary = dict(r_mid=2e-11, L_ang=2e-11, v_hat=DIRECTION_ATOL, E_end_keV=2e-11)
    copied = dict(r_mid=1e-6, L_ang=1e-6, v_hat=1e-11, E_end_keV=1e-10)
    for result, reference, budgets in (
        (actual, expected, primary),
        (got["copies"], want["copies"], copied),
    ):
        for field in ("electron_id", "flight_id", "substep_id", "event_kind", "hard_channel"):
            np.testing.assert_array_equal(result[field], reference[field], err_msg=field)
        for field, atol in budgets.items():
            np.testing.assert_allclose(
                result[field], reference[field], rtol=RTOL, atol=atol, err_msg=field
            )


def test_bind_core_requires_wheel_elastic_model_support(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.transport._ferrite_electron import _bind_core

    monkeypatch.delenv("PYRITE_FERRITE_TRANSPORT_OWNED", raising=False)
    older = SimpleNamespace(transport_electron_batch=lambda *args, **kwargs: None)
    assert callable(_bind_core(older, False, "elsepa"))
    with pytest.raises(RuntimeError, match="elastic_model='sr'"):
        _bind_core(older, False, "sr")
    newer = SimpleNamespace(
        transport_electron_batch=older.transport_electron_batch,
        transport_electron_elastic_models=("sr", "mott", "elsepa"),
    )
    assert callable(_bind_core(newer, False, "mott"))
    with pytest.raises(RuntimeError, match="mixed elastic"):
        _bind_core(newer, False, "elsepa", split="mixed")
    mixed = SimpleNamespace(**vars(newer), transport_electron_mixed_elastic=True)
    assert callable(_bind_core(mixed, False, "elsepa", split="mixed"))
    with pytest.raises(RuntimeError, match="detector-cone splitting"):
        _bind_core(mixed, False, "elsepa", split="cone")
    cone = SimpleNamespace(**vars(mixed), transport_electron_cone_split=True)
    assert callable(_bind_core(cone, False, "elsepa", split="cone"))
