"""Bounded transport continuation scheduling (#789), without a device.

A NumPy stand-in follows the CUDA kernel's continuation contract: thread
``i`` owns history ``slots[i]``, emits at most ``cap`` rows from its saved row
total, and suspends with ``EXIT_SUSPENDED`` while rows remain. Each row is a
pure function of (history, ordinal), so any lost, duplicated or misordered
row is visible. The device kernel itself is exercised by
``test_transport_continuation_cuda.py``.
"""

import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from inspect import signature
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.groove import GrooveSpec
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.montecarlo.transport._jit_refill import refill_kernel
from pyrite.montecarlo.transport.batching import (
    PerElectronTransportConfig,
    _alloc_hard_scratch,
    _alloc_scratch,
)
from pyrite.montecarlo.transport.continuation import (
    AUTO_ROWS_PER_ROUND,
    EXIT_SUSPENDED,
    TransportContinuationConfig,
    _drive_continuation_rounds,
    active_population,
    automatic_quantum,
    check_device_refill,
    continuation_row_bytes,
    effective_schedule,
    resolve_schedule,
    schedule_from_env,
)
from pyrite.montecarlo.transport.cores import (
    EXIT_BACKSCATTERED,
    EXIT_NOT_ENTERED,
    EXIT_TRANSMITTED,
)

# Mixed track lengths, including zero-row (not entered) and one-row histories.
LENGTHS = np.array([0, 1, 40, 3, 17, 0, 2, 64, 5, 1, 33, 9], dtype=np.int64)
NE = LENGTHS.size
WRITTEN = (0, 2, 5, 7, 12)


def _value(history, ordinal):
    return 1000.0 * history + ordinal


def _fake_core(lengths, launches):
    """NumPy core with the continuation kernel's slot/state/row contract."""

    def core(run, *args, continuation, refill=None):
        if refill is not None:
            _refill_lanes(core, run, *args[:2], continuation, refill)
            return
        _start, count, cap, _keys = run
        scratch, (seg_count, exit_code) = args[0], args[1]
        slots, state_i32, _state_u64, _state_f64 = continuation
        launches.append(np.asarray(slots[:count]).copy())
        for lane in range(count):
            history = int(slots[lane])
            done = int(state_i32[history, 0])  # the stand-in's step is its row count
            emit = min(cap, int(lengths[history]) - done)
            for j in range(emit):
                slot = lane * cap + j
                scratch[0][slot] = _value(history, done + j)
                scratch[2][slot] = done + j
                scratch[5][slot] = history
                scratch[7][slot] = -_value(history, done + j)
                scratch[12][slot] = 0.5 * (done + j)
            seg_count[lane] = emit
            if lengths[history] == 0:
                exit_code[lane] = EXIT_NOT_ENTERED
            elif done + emit < lengths[history]:
                exit_code[lane] = EXIT_SUSPENDED
                state_i32[history, 0] = done + emit
            else:
                exit_code[lane] = EXIT_TRANSMITTED if history % 2 else EXIT_BACKSCATTERED

    return core


def _refill_lanes(core, run, scratch, outputs, continuation, refill):
    """Run the actual worker loop with serial atomics and the existing toy core."""
    tickets, workers, cap, keys = run
    slots, *state = continuation

    def atomic_add(array, index, value):
        prior = array[index]
        array[index] += value
        return prior

    def transport(ticket, base, left, *_args):
        # Translate the device subroutine's ticket to a one-history run.
        area = tuple(col[base : base + left] for col in scratch)
        status = tuple(col[ticket : ticket + 1] for col in outputs)
        core((0, 1, left, keys), area, status, continuation=(slots[ticket : ticket + 1], *state))

    jit = SimpleNamespace(
        rawkernel=lambda: lambda fn: fn,
        atomic_add=atomic_add,
        blockIdx=SimpleNamespace(x=0),
        blockDim=SimpleNamespace(x=workers + 1),
        threadIdx=SimpleNamespace(x=0),
    )
    worker = refill_kernel(jit, transport)
    args = dict.fromkeys(signature(worker).parameters)
    args.update(tickets=tickets, workers=workers, cap=cap, seg_count=outputs[0])
    args["offsets"], args["cursor"] = refill
    # Include a padded thread and reverse the physical order. Consecutive
    # tickets then occupy discontiguous, non-monotone scratch addresses.
    for lane in reversed(range(workers + 1)):
        jit.threadIdx.x = lane
        worker(**args)


def _alloc(rows):
    return _alloc_scratch(np, rows, 1, midpoint=True) + _alloc_hard_scratch(np, rows, 1)


def _shell_alloc(secondaries):
    """Shell soft/hard schema (#797): hard pair, secondary rows, photon pair."""

    def alloc(rows):
        return (
            _alloc_scratch(np, rows, 1, midpoint=True)
            + _alloc_hard_scratch(np, rows, 1, secondaries)
            + _alloc_hard_scratch(np, rows, 1)
        )

    return alloc


def _expected():
    history = np.repeat(np.arange(NE), LENGTHS)
    ordinal = np.concatenate([np.arange(n) for n in LENGTHS])
    return history, ordinal


def _drive(
    cont,
    *,
    budget=1 << 30,
    keep_on_device=False,
    order=None,
    lengths=LENGTHS,
    alloc=_alloc,
    max_batch=None,
):
    launches = []
    total = int(lengths.sum())
    out = tuple(
        np.full((total,) + a.shape[1:], -7, dtype=a.dtype) if a.shape[0] else a for a in alloc(1)
    )
    config = PerElectronTransportConfig(
        scratch_budget_bytes=budget, continuation=cont, max_batch=max_batch
    )
    progress = []
    counts = _drive_continuation_rounds(
        _fake_core(lengths, launches),
        (),
        np,
        lengths.size,
        total,
        np.zeros(lengths.size, dtype=np.uint64),
        np.zeros(lengths.size),
        (False, None),
        (),
        alloc,
        out,
        lambda a: a,
        config,
        keep_on_device,
        on_batch=lambda done, n: progress.append((done, n)),
        history_order=order,
    )
    rows = counts[6] if keep_on_device else out
    return counts, rows, launches, progress


@pytest.mark.parametrize("quantum", [1, 4, 64, 1000])
@pytest.mark.parametrize("active", [1, 3, NE])
@pytest.mark.parametrize("order", ["forward", "reversed", "shuffled"])
def test_rows_reassemble_in_canonical_order(quantum, active, order):
    permutation = {
        "forward": None,
        "reversed": np.arange(NE)[::-1],
        "shuffled": np.random.default_rng(3).permutation(NE),
    }[order]
    cont = TransportContinuationConfig(rows_per_round=quantum, active_histories=active)
    counts, rows, launches, progress = _drive(cont, order=permutation)

    history, ordinal = _expected()
    assert counts[0] == LENGTHS.sum()
    np.testing.assert_array_equal(rows[5], history)
    np.testing.assert_array_equal(rows[2], ordinal)
    np.testing.assert_array_equal(rows[0][:, 0], _value(history, ordinal))
    np.testing.assert_array_equal(rows[7], -_value(history, ordinal))
    np.testing.assert_array_equal(rows[12], 0.5 * ordinal)
    # Not-entered histories are finished, never tallied as an exit.
    entered = np.flatnonzero(LENGTHS > 0)
    assert counts[1] == np.count_nonzero(entered % 2 == 0)
    assert counts[2] == np.count_nonzero(entered % 2 == 1)
    assert counts[3:6] == (0, 0, 0)
    assert max(len(slots) for slots in launches) <= active
    launched = np.concatenate(launches)
    assert set(launched.tolist()) == set(range(NE))
    assert progress[-1] == (NE, NE)
    assert [done for done, _ in progress] == sorted({done for done, _ in progress})


@pytest.mark.parametrize("cap", [1, 5, 32, None])
@pytest.mark.parametrize("resident", [False, True])
def test_device_refill_preserves_permuted_rows_and_progress(cap, resident):
    records = []
    cont = TransportContinuationConfig(
        rows_per_round=cap, active_histories=2, device_refill=True, on_round=records.append
    )
    order = np.random.default_rng(2010).permutation(NE)
    result, rows, _, progress = _drive(cont, order=order, keep_on_device=resident)
    reference, expected, _, _ = _drive(TransportContinuationConfig(rows_per_round=5))
    assert result[:6] == reference[:6]
    for column in WRITTEN:
        np.testing.assert_array_equal(rows[column], expected[column])
    assert progress[-1] == (NE, NE)
    assert [done for done, _ in progress] == sorted({done for done, _ in progress})
    rounds = records[:-1]
    assert sum(r["finished"] for r in rounds) == NE
    assert any(r["device_refills"] > 0 for r in rounds)
    assert all(r["device_refills"] <= r["claim_atomics"] for r in rounds)
    assert all(r["rows"] <= r["launched"] * r["rows_per_round"] for r in rounds)
    if cap == 5:  # Unclaimed IDs survive pressure. Long tracks must resume.
        assert rounds[0]["claimed"] < NE and sum(r["claimed"] for r in rounds) > NE


def test_device_refill_finite_zero_row_window_and_budget():
    records = []
    cont = TransportContinuationConfig(
        rows_per_round=3, active_histories=1, device_refill=True, on_round=records.append
    )
    config = PerElectronTransportConfig(continuation=cont)
    _, budget = active_population(NE, continuation_row_bytes(_alloc(1)), config, cont)
    with pytest.raises(ValueError, match="scratch_budget_bytes"):
        _drive(cont, budget=budget - 1)
    counts, _, _, progress = _drive(cont, budget=budget, lengths=np.zeros(NE, dtype=np.int64))
    assert counts[:6] == (0, 0, 0, 0, 0, 0)
    assert [r["claimed"] for r in records[:-1]] == [8, NE - 8]
    assert progress == [(8, NE), (NE, NE)]
    assert [r["claim_atomics"] for r in records[:-1]] == [8, 4]


def test_device_refill_resizes_and_spills_without_exceeding_batch_limit():
    records = []
    cont = TransportContinuationConfig(
        active_histories=4, device_refill=True, staging_budget_bytes=0, on_round=records.append
    )
    counts, rows, _, _ = _drive(cont, lengths=SHORT, max_batch=17)
    assert counts[0] == SHORT.sum()
    assert records[-1]["spilled_round"] == 0
    assert records[0]["claimed"] == 17
    assert records[1]["rows_per_round"] == 16
    assert all(r["claimed"] <= r["offered"] <= 17 for r in records[:-1])
    np.testing.assert_array_equal(rows[5], np.repeat(np.arange(SHORT.size), SHORT))
    np.testing.assert_array_equal(rows[2], np.concatenate([np.arange(n) for n in SHORT]))


@pytest.mark.parametrize("field", ["groove", "_secondary", "_cone_split", "gdf_source"])
def test_device_refill_refuses_incompatible_modes(field):
    p = SimpleNamespace(
        per_electron_config=PerElectronTransportConfig(
            continuation=TransportContinuationConfig(device_refill=True)
        ),
        groove=None,
        _secondary=None,
        _cone_split=None,
        gdf_source=None,
    )
    check_device_refill(p, "cuda", False)
    setattr(p, field, object())
    with pytest.raises(ValueError, match="device refill requires exact CUDA"):
        check_device_refill(p, "cuda", False)


def test_finished_lanes_are_refilled_and_long_histories_resume():
    records = []
    cont = TransportContinuationConfig(
        rows_per_round=4, active_histories=4, on_round=records.append
    )
    _counts, _rows, launches, _progress = _drive(cont)
    assembly = records.pop()
    assert assembly["phase"] == "assembly" and assembly["rows"] == LENGTHS.sum()
    # Short histories finish first; pending ones join while long ones resume.
    assert launches[0].tolist() == [0, 1, 2, 3]
    assert launches[1].tolist() == [2, 4, 5, 6]
    # Every lane stays occupied while primaries are pending.
    for record, following in zip(records, records[1:], strict=False):
        if record["pending"]:
            assert following["launched"] == 4
    assert records[-1]["pending"] == 0
    resumed = [slots for slots in launches if 7 in slots]
    assert len(resumed) == int(np.ceil(LENGTHS[7] / 4))


def test_device_resident_join_matches_host_rows():
    cont = TransportContinuationConfig(rows_per_round=5, active_histories=3)
    _counts, host_rows, _, _ = _drive(cont)
    _counts, device_rows, _, _ = _drive(cont, keep_on_device=True)
    assert len(host_rows) == len(device_rows)
    for column in WRITTEN:  # the stand-in core leaves other scratch unset
        np.testing.assert_array_equal(host_rows[column], device_rows[column])


def test_device_staging_matches_host_rows():
    cont = TransportContinuationConfig(rows_per_round=5, active_histories=3)
    assert cont.device_staging  # staging is the default again (#866)
    _counts, host_rows, _, _ = _drive(replace(cont, device_staging=False))
    counts, staged_rows, _, _ = _drive(cont)
    assert counts[6] is None
    for column in WRITTEN:
        np.testing.assert_array_equal(host_rows[column], staged_rows[column])


@pytest.mark.parametrize(("budget", "spills"), [(0, True), (4000, True), (None, False)])
def test_staging_spill_matches_host_rows(budget, spills):
    cont = TransportContinuationConfig(rows_per_round=5, active_histories=3)
    _counts, host_rows, _, _ = _drive(replace(cont, device_staging=False))
    records = []
    staged = replace(
        cont, device_staging=True, staging_budget_bytes=budget, on_round=records.append
    )
    counts, rows, _, _ = _drive(staged)
    assert counts[6] is None
    for column in WRITTEN:
        np.testing.assert_array_equal(host_rows[column], rows[column])
    assembly = records[-1]
    assert assembly["phase"] == "assembly"
    assert assembly["staged"] is not spills
    if budget == 4000:
        assert assembly["spilled_round"] > 0  # spills mid-run, not at once


def test_spill_releases_the_device_pool_once():
    """Spilled rounds' cached pool blocks go back to the driver (#825)."""
    from pyrite.montecarlo.transport.continuation import _Retained

    released = []
    pool = SimpleNamespace(free_all_blocks=lambda: released.append(True))
    xp = SimpleNamespace(get_default_memory_pool=lambda: pool)
    cont = TransportContinuationConfig(device_staging=True, staging_budget_bytes=1000)
    retained = _Retained(xp, cont, keep_on_device=False, to_host=np.array)
    retained.append((np.zeros(50),))  # 400 B staged; 2x fits
    assert retained.on_device and not released
    retained.append((np.zeros(50),))  # 800 B staged; 2x exceeds: spill
    retained.append((np.zeros(50),))  # already host-side
    assert not retained.on_device and retained.spilled_round == 1
    assert released == [True]


def test_staging_bound_is_payload_plus_largest_column():
    """The column-by-column join peaks at payload + one column (#866)."""
    from pyrite.montecarlo.transport.continuation import _Retained

    cont = TransportContinuationConfig(device_staging=True, staging_budget_bytes=700)
    retained = _Retained(np, cont, keep_on_device=False, to_host=np.array)
    # 3 x 150 B: 450 staged + one 150 B column fits; twice the payload would not.
    retained.append(tuple(np.zeros(150, np.uint8) for _ in range(3)))
    assert retained.on_device and retained.peak_bytes() == 600
    retained.append(tuple(np.zeros(150, np.uint8) for _ in range(3)), lanes=1)
    assert not retained.on_device and retained.spilled_round == 1


@pytest.mark.parametrize(("limit", "budget"), [(0, 900), (500, 270)])
def test_derived_staging_budget_respects_the_pool_limit(limit, budget):
    """A pool limit caps staging below driver-free memory, so it spills, not OOMs."""
    from pyrite.montecarlo.transport.continuation import staging_budget

    pool = SimpleNamespace(free_bytes=lambda: 200, get_limit=lambda: limit, used_bytes=lambda: 200)
    runtime = SimpleNamespace(memGetInfo=lambda: (800, 2000))
    xp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime), get_default_memory_pool=lambda: pool
    )
    # Driver free 800 + cached 200; a 500 B limit with 200 B in use leaves 300.
    assert staging_budget(xp, TransportContinuationConfig()) == budget


@pytest.mark.parametrize("keep", [False, True])
def test_join_rounds_places_runs_column_by_column(keep):
    from pyrite.montecarlo.transport._continuation_join import join_rounds
    from pyrite.montecarlo.transport.continuation import _canonical_runs

    rows_total = np.array([3, 0, 2], dtype=np.int64)
    # Round 0: history 0 rows 0-1, history 2 row 0; round 1: rest.
    chunks = [
        (np.array([0, 1, 2]), np.array([2, 0, 1])),
        (np.array([2, 0]), np.array([1, 1])),
    ]
    order = [(0, 0), (0, 1), (2, 0), (2, 1), (0, 2)]
    values = np.array([10 * h + k for h, k in order], dtype=np.float64)
    wide = np.stack([values, -values], axis=1)
    retained = [(values[:3].copy(), wide[:3].copy()), (values[3:].copy(), wide[3:].copy())]
    columns = (np.zeros(1), np.zeros((1, 2)), np.zeros(0))
    retained = [(*chunk, np.zeros(0)) for chunk in retained]
    want = np.array([0, 1, 2, 20, 21], dtype=np.float64)
    runs = _canonical_runs(chunks, rows_total)
    if keep:
        out = join_rounds(np, runs, retained, columns, 5)
    else:
        out = (np.full(5, -1.0), np.full((5, 2), -1.0), np.zeros(0))
        assert join_rounds(np, runs, retained, columns, 5, [out[0], out[1], None]) is None
    np.testing.assert_array_equal(out[0], want)
    np.testing.assert_array_equal(out[1], np.stack([want, -want], axis=1))
    assert out[2] is columns[2] or out[2].size == 0
    assert retained == []


class _DeviceLike:
    """Minimal device array: ``get(out=...)`` copies into a host array."""

    def __init__(self, values):
        self.values = values
        self.shape, self.dtype, self.nbytes = values.shape, values.dtype, values.nbytes

    def get(self, out):
        out[...] = self.values
        return out


def test_round_downloads_pack_into_column_blocks():
    """Device rounds download into per-column arena blocks, values unchanged (#825)."""
    from pyrite.montecarlo.transport.continuation import _Retained

    cont = TransportContinuationConfig(device_staging=False)
    retained = _Retained(np, cont, keep_on_device=False, to_host=np.asarray)
    rounds = [
        (
            np.arange(12.0).reshape(4, 3) + 100 * r,
            np.arange(4, dtype=np.int32) + r,
            np.empty((0, 3)),
        )
        for r in range(3)
    ]
    for chunk in rounds:
        retained.append(tuple(_DeviceLike(a) for a in chunk))
    for chunk, got in zip(rounds, retained.chunks, strict=True):
        for want, have in zip(chunk, got, strict=True):
            np.testing.assert_array_equal(have, want)
            assert have.dtype == want.dtype and have.flags.c_contiguous
    # One block per column: rounds of a column share it, columns never do.
    first, second = retained.chunks[0], retained.chunks[1]
    assert first[0].base is second[0].base  # NumPy collapses views to the block
    assert first[0].base is not first[1].base
    retained.close()
    assert retained.arena is None


def test_device_resident_rows_never_spill():
    cont = TransportContinuationConfig(rows_per_round=5, active_histories=3)
    records = []
    _drive(replace(cont, staging_budget_bytes=0, on_round=records.append), keep_on_device=True)
    assert records[-1]["spilled_round"] is None


def test_negative_staging_budget_is_rejected():
    with pytest.raises(ValueError, match="staging_budget_bytes"):
        TransportContinuationConfig(staging_budget_bytes=-1)


def test_scratch_respects_budget_with_staging_and_event_columns():
    row_bytes = continuation_row_bytes(_alloc(1))
    # Midpoint schema plus the photon pair: 7 base + 5 end fields + 2 photon.
    assert row_bytes == 82 + 33 + 10
    cont = TransportContinuationConfig(rows_per_round=8)
    budget = 3 * (8 * (2 * row_bytes + 24) + 13) + 5
    records = []
    _drive(replace(cont, on_round=records.append), budget=budget)
    records = [r for r in records if r["phase"] == "round"]
    assert {r["launched"] for r in records} <= {1, 2, 3}
    assert max(r["launched"] for r in records) == 3
    assert all(r["scratch_bytes"] <= budget for r in records)
    assert all(r["scratch_bytes"] == 3 * 8 * row_bytes for r in records)


@pytest.mark.parametrize("secondaries", [False, True])
@pytest.mark.parametrize("keep_on_device", [False, True])
def test_shell_schema_rows_and_budget(secondaries, keep_on_device):
    alloc = _shell_alloc(secondaries)
    row_bytes = continuation_row_bytes(alloc(1))
    # Midpoint 115 + hard W/channel 10 + photon pair 10, plus (3,) float64 directions.
    assert row_bytes == 135 + (24 if secondaries else 0)
    budget = 2 * (4 * (2 * row_bytes + 24) + 13)
    records = []
    cont = TransportContinuationConfig(rows_per_round=4, on_round=records.append)
    _counts, rows, _, _ = _drive(cont, budget=budget, keep_on_device=keep_on_device, alloc=alloc)
    history, ordinal = _expected()
    np.testing.assert_array_equal(rows[5], history)
    np.testing.assert_array_equal(rows[2], ordinal)
    secondary = rows[14]
    assert secondary.shape == ((LENGTHS.sum(), 3) if secondaries else (0, 3))
    records = [r for r in records if r["phase"] == "round"]
    assert max(r["launched"] for r in records) == 2
    assert all(r["scratch_bytes"] <= budget for r in records)
    assert all(r["scratch_bytes"] == 2 * 4 * row_bytes for r in records)


@pytest.mark.parametrize("secondaries", [False, True])
def test_shell_schema_zero_row_launch(secondaries):
    lengths = np.zeros(4, dtype=np.int64)
    cont = TransportContinuationConfig(rows_per_round=3)
    counts, rows, _, _ = _drive(cont, lengths=lengths, alloc=_shell_alloc(secondaries))
    assert counts[0] == 0
    assert all(column.shape[0] == 0 for column in rows)


def test_one_lane_above_budget_is_rejected():
    cont = TransportContinuationConfig(rows_per_round=64)
    with pytest.raises(ValueError, match="lower rows_per_round"):
        active_population(10, 125, PerElectronTransportConfig(scratch_budget_bytes=100), cont)


def test_population_honours_max_batch_and_explicit_cap():
    config = PerElectronTransportConfig(max_batch=7, continuation=None)
    cont = TransportContinuationConfig(rows_per_round=2)
    assert active_population(100, 125, config, cont)[0] == 7
    assert active_population(100, 125, config, replace(cont, active_histories=3))[0] == 3
    assert active_population(2, 125, config, cont)[0] == 2


@pytest.mark.parametrize(
    ("counts", "quantum"),
    [
        ([], 256),
        ([1, 2, 2, 3] * 25, 16),  # short tracks clamp to the floor
        ([17] * 100, 32),  # rounded up to a power of two
        ([2] * 94 + [40] * 6, 64),  # the 95th percentile, not the mean
        ([2] * 96 + [200] * 4, 16),  # a 4% tail does not raise it
        ([256] * 100, 256),  # suspended lanes keep the ceiling (W 1 MeV)
    ],
)
def test_automatic_quantum_quantile_power_of_two_and_clamp(counts, quantum):
    assert AUTO_ROWS_PER_ROUND == (16, 256)
    assert automatic_quantum(np.asarray(counts, dtype=np.int64)) == quantum


# Thin-target stand-in (#1396): mostly one- to three-row histories, a few long.
SHORT = np.array([1, 2, 3, 2, 1, 0, 2, 3, 1, 2] * 30 + [40, 70, 300], dtype=np.int64)


def _lanes(budget, quantum):
    return budget // (quantum * (2 * continuation_row_bytes(_alloc(1)) + 24) + 13)


def _short_rows(cont, budget, keep_on_device=False):
    records = []
    counts, rows, launches, _ = _drive(
        replace(cont, on_round=records.append),
        budget=budget,
        lengths=SHORT,
        keep_on_device=keep_on_device,
    )
    return counts, rows, launches, [r for r in records if r["phase"] == "round"]


@pytest.mark.parametrize("keep_on_device", [False, True])
def test_automatic_quantum_resizes_after_the_first_round(keep_on_device):
    row_bytes = continuation_row_bytes(_alloc(1))
    budget = 8 * (256 * (2 * row_bytes + 24) + 13)  # eight 256-row lanes
    auto, auto_rows, launches, records = _short_rows(
        TransportContinuationConfig(), budget, keep_on_device
    )
    fixed, fixed_rows, _, fixed_records = _short_rows(
        TransportContinuationConfig(rows_per_round=256), budget, keep_on_device
    )
    # Results do not depend on the quantum: identical rows and tallies.
    assert auto[:6] == fixed[:6]
    for column in WRITTEN:
        np.testing.assert_array_equal(auto_rows[column], fixed_rows[column])
    first, *later = records
    assert (first["rows_per_round"], first["launched"]) == (256, 8)
    assert first["scratch_bytes"] <= budget
    # 16-row lanes: about sixteen times as many fit the same budget.
    steady = [r for r in later if r["pending"] or r["refilled"]]
    assert steady and all(r["rows_per_round"] == 16 for r in steady)
    assert max(r["launched"] for r in later) == _lanes(budget, 16) == 127
    assert all(r["scratch_bytes"] <= budget for r in records)
    assert len(records) < len(fixed_records)
    assert {r["rows_per_round"] for r in fixed_records} == {256}
    launched = np.concatenate(launches)
    assert set(launched.tolist()) == set(range(SHORT.size))


def test_draining_rounds_spread_scratch_over_remaining_lanes():
    row_bytes = continuation_row_bytes(_alloc(1))
    budget = 8 * (256 * (2 * row_bytes + 24) + 13)
    _, _, _launches, records = _short_rows(TransportContinuationConfig(), budget)
    drain = [r for r in records[1:] if not r["pending"] and not r["refilled"]]
    # The 300-row history finishes in fewer rounds than 300 / 16.
    assert drain and len(records) - 1 < int(np.ceil(300 / 16))
    for r in drain:
        assert r["launched"] * r["rows_per_round"] <= 16 * _lanes(budget, 16)
        assert 16 <= r["rows_per_round"] <= 256


def test_explicit_quantum_and_population_caps_win():
    row_bytes = continuation_row_bytes(_alloc(1))
    budget = 8 * (256 * (2 * row_bytes + 24) + 13)
    _, _, _, records = _short_rows(TransportContinuationConfig(rows_per_round=32), budget)
    assert {r["rows_per_round"] for r in records} == {32}
    _, _, _, records = _short_rows(TransportContinuationConfig(active_histories=20), budget)
    assert max(r["launched"] for r in records) == 20
    config = PerElectronTransportConfig(max_batch=20)
    cont = TransportContinuationConfig()
    assert active_population(1000, row_bytes, config, cont, 16)[0] == 20


def test_unset_max_batch_leaves_continuation_to_the_budget():
    config = PerElectronTransportConfig(scratch_budget_bytes=1 << 30)
    cont = TransportContinuationConfig()
    lanes, per_lane = active_population(10**6, 125, config, cont, 16)
    assert lanes == (1 << 30) // per_lane > 65536
    # Full-history keeps its 65,536-electron cap.
    from pyrite.montecarlo.transport.batching import FULL_HISTORY_MAX_BATCH, _batch_size

    assert _batch_size(1, config) == FULL_HISTORY_MAX_BATCH == 65536


def test_continuation_stats_are_recorded_and_cleared():
    from pyrite.montecarlo.transport.continuation import pop_continuation_stats

    pop_continuation_stats()
    row_bytes = continuation_row_bytes(_alloc(1))
    budget = 8 * (256 * (2 * row_bytes + 24) + 13)
    _, _, _, records = _short_rows(TransportContinuationConfig(), budget)
    stats = pop_continuation_stats()
    assert stats == {
        "continuation_rows_per_round": 16,
        "continuation_lanes": _lanes(budget, 16),
        "continuation_rounds": len(records),
        "continuation_passes": 1,
    }
    assert pop_continuation_stats() == {}


@pytest.mark.parametrize(
    "kwargs", [{"rows_per_round": 0}, {"active_histories": 0}, {"rows_per_round": -1}]
)
def test_invalid_schedule_is_rejected(kwargs):
    with pytest.raises(ValueError, match=f"{next(iter(kwargs))} must be a positive integer"):
        TransportContinuationConfig(**kwargs)


def test_history_order_must_be_a_permutation():
    cont = TransportContinuationConfig(rows_per_round=2)
    with pytest.raises(ValueError, match="permutation"):
        _drive(cont, order=np.zeros(NE, dtype=np.int32))


@pytest.mark.parametrize("device_refill", [False, True])
def test_segment_overflow_raises(device_refill):
    cont = TransportContinuationConfig(rows_per_round=2, device_refill=device_refill)
    launches = []
    out = tuple(np.empty((1,) + a.shape[1:], a.dtype) if a.shape[0] else a for a in _alloc(1))
    with pytest.raises(RuntimeError, match="segment buffer exhausted"):
        _drive_continuation_rounds(
            _fake_core(LENGTHS, launches),
            (),
            np,
            NE,
            3,
            np.zeros(NE, dtype=np.uint64),
            np.zeros(NE),
            (False, None),
            (),
            _alloc,
            out,
            lambda a: a,
            PerElectronTransportConfig(continuation=cont),
            False,
        )


@pytest.mark.parametrize("core", ["per-electron", "lockstep"])
@pytest.mark.parametrize(
    "config",
    [
        PerElectronTransportConfig(continuation=TransportContinuationConfig()),
        PerElectronTransportConfig(schedule="continuation"),
    ],
)
def test_host_cores_reject_continuation(core, config):
    with pytest.raises(ValueError, match="requires transport_core='cuda'"):
        simulate_trajectories(
            E0_keV=60.0,
            Ne=4,
            thickness_ang=1_000.0,
            element="C",
            n_atoms_per_ang3=0.1,
            seed=1,
            transport_core=core,
            per_electron_config=config,
        )


# Every ``auto`` support flag off: a supported CUDA pass.
SUPPORTED = dict(cuda=True, lut=False, external_launch=False, gdf=False)
AUTO = PerElectronTransportConfig(schedule="auto")


def test_schedule_defaults_to_continuation_field():
    assert effective_schedule(PerElectronTransportConfig()) == "full-history"
    cont = PerElectronTransportConfig(continuation=TransportContinuationConfig())
    assert effective_schedule(cont) == "continuation"
    forced = replace(cont, schedule="full-history")
    assert resolve_schedule(forced, 10**6, **SUPPORTED).continuation is None


def test_explicit_continuation_keeps_or_creates_its_config():
    created = resolve_schedule(PerElectronTransportConfig(schedule="continuation"), 1, **SUPPORTED)
    assert created.continuation == TransportContinuationConfig()
    cont = TransportContinuationConfig(rows_per_round=9)
    kept = PerElectronTransportConfig(schedule="continuation", continuation=cont)
    # Explicit requests are not second-guessed: unsupported modes raise later.
    assert resolve_schedule(kept, 1, **(SUPPORTED | {"lut": True})).continuation is cont


@pytest.mark.parametrize("Ne", [1, 999, 1000, 100_000])
def test_auto_continues_every_supported_pass(Ne, caplog):
    # No history-count floor (#889): small passes would otherwise launch
    # full-history batches sized by the longest track.
    caplog.set_level("INFO", logger="pyrite.montecarlo.transport.continuation")
    resolved = resolve_schedule(AUTO, Ne, **SUPPORTED)
    assert resolved.schedule == "continuation"
    assert resolved.continuation == TransportContinuationConfig()
    assert f"continuation for {Ne} histories" in caplog.text


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ("cuda", "not 'cuda'"),
        ("lut", "transport LUT"),
        ("external_launch", "external launches"),
        ("gdf", "GDF"),
    ],
)
def test_auto_falls_back_with_a_stated_reason(flag, reason, caplog):
    caplog.set_level("INFO", logger="pyrite.montecarlo.transport.continuation")
    support = SUPPORTED | {flag: not SUPPORTED[flag]}
    resolved = resolve_schedule(AUTO, 10_000, **support)
    assert (resolved.schedule, resolved.continuation) == ("full-history", None)
    assert reason in caplog.text


def test_unknown_schedule_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="transport schedule"):
        PerElectronTransportConfig(schedule="streaming")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_SCHEDULE", "fast")
    with pytest.raises(ValueError, match="PYRITE_MC_TRANSPORT_SCHEDULE"):
        schedule_from_env()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, "auto"), ("", "auto"), (" auto ", "auto"), ("full-history", "full-history")],
)
def test_schedule_env_default(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("PYRITE_MC_TRANSPORT_SCHEDULE", raising=False)
    else:
        monkeypatch.setenv("PYRITE_MC_TRANSPORT_SCHEDULE", raw)
    assert schedule_from_env() == expected


def test_auto_on_a_host_core_is_the_full_history_run():
    kw = dict(
        E0_keV=60.0,
        Ne=4,
        thickness_ang=1_000.0,
        element="C",
        n_atoms_per_ang3=0.1,
        seed=1,
        transport_core="per-electron",
    )
    reference = simulate_trajectories(**kw)
    auto = simulate_trajectories(**kw, per_electron_config=AUTO)
    for key, value in reference.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(auto[key], value, err_msg=key)


@pytest.mark.slow
def test_auto_groove_logs_fallback_and_preserves_output(caplog):
    kw = dict(
        E0_keV=60.0,
        Ne=4,
        thickness_ang=1_000.0,
        element="C",
        n_atoms_per_ang3=0.1,
        seed=1,
        transport_core="auto",
        groove=GrooveSpec(spacing_ang=1.0e4, depth_ang=1.0e3, tilt_polar_rad=0.2),
    )
    reference = simulate_trajectories(**kw)
    caplog.set_level("INFO", logger="pyrite.montecarlo.transport.continuation")
    auto = simulate_trajectories(**kw, per_electron_config=AUTO)
    assert "full-history because the transport core is not 'cuda'" in caplog.text
    for key, value in reference.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(auto[key], value, err_msg=key)


@pytest.mark.slow
def test_schedule_environment_does_not_change_case_identity():
    script = textwrap.dedent("""
        from pyrite.campaign.config import material_sweep
        from pyrite.campaign.profiles import case_content_key
        from pyrite.campaign.sweep import build_cases
        from pyrite.montecarlo.transport.batching import DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
        case = build_cases(material_sweep("silicon"), 4, 4)[0]
        print(DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG.schedule, case_content_key(case))
    """)
    keys = []
    for schedule in (None, "full-history", "continuation", "auto"):
        env = os.environ.copy()
        env.pop("PYRITE_MC_TRANSPORT_SCHEDULE", None)
        if schedule is not None:
            env["PYRITE_MC_TRANSPORT_SCHEDULE"] = schedule
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        selected, key = result.stdout.strip().split()
        assert selected == (schedule or "auto")
        keys.append(key)
    assert len(set(keys)) == 1


def _drive_sink(cont, budget):
    """Drive a device-resident pass whose rows go to a row sink (#1998)."""
    flushes = []
    records = []
    sink = replace(
        cont,
        staging_budget_bytes=budget,
        on_round=records.append,
        _row_sink=lambda columns, rows: flushes.append((rows, columns)),
    )
    counts, joined, _, _ = _drive(sink, keep_on_device=True)
    return counts, joined, flushes, records


@pytest.mark.parametrize("budget", [0, 3000, 1 << 30])
@pytest.mark.parametrize("active", [1, 3, NE])
@pytest.mark.parametrize("device_refill", [False, True])
def test_row_sink_flushes_each_history_in_canonical_order(budget, active, device_refill):
    cont = TransportContinuationConfig(
        rows_per_round=5, active_histories=active, device_refill=device_refill
    )
    reference, joined_rows, _, _ = _drive(cont, keep_on_device=True)
    counts, joined, flushes, records = _drive_sink(cont, budget)

    # Tallies are unchanged; the pass itself returns no rows.
    assert counts[:6] == reference[:6]
    assert all(column.shape[0] == 0 for column in joined)
    assert sum(rows for rows, _ in flushes) == LENGTHS.sum()
    assert all(rows > 0 for rows, _ in flushes)
    assert records[-1]["flushes"] == len(flushes)
    if budget == 1 << 30:
        assert len(flushes) == 1
    if budget == 0:
        assert len(flushes) > 1
    # Concatenated flushes, stably grouped by history, are the joined rows.
    for column in WRITTEN:
        flushed = np.concatenate([columns[column] for _, columns in flushes])
        history = np.concatenate([columns[5] for _, columns in flushes])
        order = np.argsort(history, kind="stable")
        np.testing.assert_array_equal(flushed[order], joined_rows[column])
    # Within each flush, rows are history-major with ordinals ascending.
    for _, columns in flushes:
        history, ordinal = columns[5], columns[2]
        assert np.all(np.diff(history) >= 0)
        same = np.diff(history) == 0
        assert np.all(np.diff(ordinal)[same] == 1)


def test_row_sink_needs_device_resident_rows():
    cont = TransportContinuationConfig(rows_per_round=5, _row_sink=lambda *_: None)
    with pytest.raises(ValueError, match="row sink needs keep_on_device"):
        _drive(cont)


def test_row_sink_flush_restarts_the_staging_account():
    from pyrite.montecarlo.transport.continuation import _Retained

    cont = TransportContinuationConfig(staging_budget_bytes=500)
    retained = _Retained(np, cont, keep_on_device=True, to_host=np.array, flush=True)
    retained.append((np.zeros(25),))  # 200 staged + 200 column
    assert not retained.full()
    retained.append((np.zeros(25),))  # 400 + 400: past the budget, no spill
    assert retained.full() and retained.on_device and retained.spilled_round is None
    assert len(retained.take()) == 2
    assert retained.peak_bytes() == 0 and not retained.full()
    assert retained.flush_peak == 800


def test_row_sink_rejects_a_full_history_pass():
    sink = TransportContinuationConfig(_row_sink=lambda result: None)
    with pytest.raises(ValueError, match=r"row sink does not support .*non-continuation"):
        simulate_trajectories(
            E0_keV=60.0,
            Ne=4,
            thickness_ang=1_000.0,
            element="C",
            n_atoms_per_ang3=0.1,
            seed=1,
            transport_core="per-electron",
            per_electron_config=PerElectronTransportConfig(schedule="auto", continuation=sink),
        )
