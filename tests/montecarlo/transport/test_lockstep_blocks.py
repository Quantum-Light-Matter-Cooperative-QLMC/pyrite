"""Canonical CPU lockstep streams and per-block replay (#1964)."""

from threading import local

import numpy as np
import pytest

from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE as B
from pyrite.montecarlo.groove import blazed_groove_spec
from pyrite.montecarlo.transport import TransportLUTConfig, fixed_buffers, host_memory, host_pass
from pyrite.montecarlo.transport import _simulate_trajectories as simulate
from pyrite.montecarlo.transport._lockstep_pool import lockstep_workers


def _run(n, *, seed=1964, max_steps=256, **kwargs):
    return simulate(
        E0_keV=30.0,
        Ne=n,
        thickness_ang=600.0,
        element="Si",
        n_atoms_per_ang3=0.04996,
        seed=seed,
        elastic_model="sr",
        radiative_model="uncoupled",
        transport_core="lockstep",
        max_steps=max_steps,
        **kwargs,
    )


def test_lockstep_refuses_unaligned_start():
    with pytest.raises(ValueError, match="aligned"):
        _run(3, _electron_start=B - 1)


def test_lockstep_refuses_one_block_before_dispatch(monkeypatch):
    monkeypatch.setattr(host_memory, "host_headroom_bytes", lambda: 1 << 20)
    monkeypatch.setattr(host_pass, "_dispatch_core", lambda _: pytest.fail("kernel launched"))
    with pytest.raises(host_memory.HostMemoryResourceError) as caught:
        _run(B + 5)
    assert caught.value.required_bytes > caught.value.available_bytes == 1 << 20


@pytest.mark.slow  # Cold compilation of the exact and LUT lockstep variants.
@pytest.mark.parametrize("lut", [False, True])
def test_lockstep_aligned_ranges_match_one_population(lut):
    n = 2 * B + 7
    cut = np.linspace(4.5, 5.5, n)
    settings = dict(
        transport_lut_config=TransportLUTConfig(enabled=lut),
        beam_fwhm_mm=0.001,
        crystal_width_mm=0.001,
        crystal_height_mm=0.002,
        energy_spread_frac=0.01,
        straggling=True,
        _energy_range_keV=(4.5, 32.0),
    )
    whole = _run(n, E_cut_by_electrons=cut, **settings)
    assert 0 < whole["n_missed"] < n
    assert whole["elec_id"] is whole["electron_id"]
    assert whole["E_keV"] is whole["E_start_keV"]
    assert whole["t_ang"] is whole["t_start_ang"]
    parts = [
        _run(hi - lo, _electron_start=lo, E_cut_by_electrons=cut[lo:hi], **settings)
        for lo, hi in ((0, B), (B, n))
    ]
    _assert_parts(whole, parts)


def _assert_parts(whole, parts):
    for key, value in whole.items():
        if isinstance(value, np.ndarray):
            offset = B if key in ("elec_id", "electron_id", "vacuum_elec_id") else 0
            tail = parts[1][key]
            joined = np.concatenate((parts[0][key], tail + offset if offset else tail))
            assert (value.dtype, value.shape) == (joined.dtype, joined.shape)
            assert value.tobytes() == joined.tobytes(), key
        elif key.startswith("n_") and key != "n_layers":
            assert value == sum(part[key] for part in parts), key


@pytest.mark.slow  # Cold compilation of grooved transport.
def test_lockstep_groove_phase_and_vacuum_offsets():
    groove = blazed_groove_spec(
        spacing_ang=500.0,
        theta_obs_rad=np.pi / 2,
        tilt_polar_rad=np.pi / 4,
        tilt_azim_rad=np.pi,
    )
    whole = _run(B + 13, groove=groove)
    parts = [_run(B, groove=groove), _run(13, groove=groove, _electron_start=B)]
    _assert_parts(whole, parts)


@pytest.mark.parametrize("workers", [1, 2])  # In-place output windows, then pool scratch.
def test_block_replay_preserves_bunch_and_transport(monkeypatch, workers):
    n = B + 9
    args = dict(long_offsets_fs=np.arange(n), straggling=True)
    direct = _run(n, **args)
    monkeypatch.setattr(fixed_buffers, "FIXED_BUFFER_INITIAL_STEPS", 1)
    monkeypatch.setattr(fixed_buffers, "_FIXED_BUFFER_HINT", local())
    with lockstep_workers(workers, 32 << 20) as request:
        replay = _run(n, **args)
    assert request.active == workers
    assert np.bincount(replay["electron_id"]).max() > 1
    for key, arr in direct.items():
        if isinstance(arr, np.ndarray):
            assert arr.tobytes() == replay[key].tobytes(), key
    np.testing.assert_array_equal(replay["t0_ang"], replay["initial_t0_ang"][replay["elec_id"]])


@pytest.mark.slow
def test_seeded_legacy_launches_reproduce_blocked_hard_photons_and_straggling(monkeypatch):
    """Run the single-launch kernel once per prescribed RNG under a synthetic high rate."""
    from tests.montecarlo.transport.test_radiative_moment_default import _table

    settings = dict(
        E0_keV=60.0,
        thickness_ang=4000.0,
        composition=[("C", 0.1)],
        E_cut_keV=10.0,
        seed=42,
        transport_core="lockstep",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1000.0,
        bremslib_tables={"C": _table()},
        straggling=True,
        # Completion uses a single population-wide generator after the join.
        _complete_hard_photons=False,
    )
    n = 2 * B + 17
    whole = simulate(Ne=n, **settings)
    assert np.any(whole["hard_radiative_k_eV"][whole["electron_id"] >= B] > 0)
    assert np.any(whole["straggle_dE_keV"][B:] > 0)

    # The one-block path runs the original kernel. Specify only the free-path
    # and scattering generator. All counter-addressed keys use the global ID.
    def legacy_rng(seed, start):
        if start:
            seed = np.random.SeedSequence(seed, spawn_key=(0x1964, start // B))
        return np.random.default_rng(seed)

    monkeypatch.setattr(host_pass, "lockstep_rng", legacy_rng)
    parts = [simulate(Ne=min(B, n - lo), _electron_start=lo, **settings) for lo in range(0, n, B)]
    for key in ("L_ang", "v_hat", "E_end_keV", "hard_radiative_k_eV", "straggle_dE_keV"):
        expected = np.concatenate([part[key] for part in parts])
        assert whole[key].tobytes() == expected.tobytes(), key


def test_compacted_rows_are_not_charged_to_worker_memory(monkeypatch):
    """Queen job 22675: a block whose scratch fills ``worker_memory`` still joins."""
    from pyrite.montecarlo.transport import _lockstep_pool

    serial = _run(2 * B + 5)
    original = _lockstep_pool.map_lockstep_blocks

    def scratch_only(run_block, total, required):
        # Leave no room in a task token beyond the fixed scratch itself.
        _lockstep_pool._REQUEST.get().worker_bytes = required
        return original(run_block, total, required)

    monkeypatch.setattr(_lockstep_pool, "map_lockstep_blocks", scratch_only)
    with lockstep_workers(2, 1 << 40) as request:
        threaded = _run(2 * B + 5)
    assert request.active == 2
    for key in ("L_ang", "E_end_keV", "electron_id"):
        assert threaded[key].tobytes() == serial[key].tobytes(), key


def test_serial_blocks_write_in_place_and_match_threads(monkeypatch):
    """Queen jobs 22694/22729: per-block scratch, copies and 4 KiB faults made blocking slower."""
    calls = []
    allocate = host_pass.allocate_fixed_rows

    def counted(schema, **kwargs):
        calls.append(schema["seg_mid"][0])
        return allocate(schema, **kwargs)

    monkeypatch.setattr(host_pass, "allocate_fixed_rows", counted)
    serial = _run(3 * B + 5)
    assert calls == []  # Every coordinator block wrote into the ordered output.
    with lockstep_workers(2, 32 << 20) as request:
        threaded = _run(3 * B + 5)
    assert request.active == 2 and len(calls) == 4
    for key, arr in serial.items():
        if isinstance(arr, np.ndarray):
            assert arr.flags.c_contiguous, key
            assert arr.tobytes() == threaded[key].tobytes(), key


@pytest.fixture
def fresh_replay(monkeypatch):
    from pyrite.montecarlo.transport import _lockstep_pool

    monkeypatch.setattr(fixed_buffers, "FIXED_BUFFER_INITIAL_STEPS", 1)
    monkeypatch.setattr(fixed_buffers, "_FIXED_BUFFER_HINT", local())
    monkeypatch.setattr(_lockstep_pool, "_COMPLETED_REPLAY", local())


@pytest.mark.slow  # Cold compilation of the exact transport core.
def test_parallel_calls_reuse_completed_budget_and_preserve_rows(monkeypatch, fresh_replay):
    from pyrite import montecarlo
    from pyrite.montecarlo.runner.host_parallel import run_case_parallel

    count = 2 * B
    worker_bytes = 32 << 20
    case = {"Ne": count, "Ne_brem": count}
    monkeypatch.setattr(
        montecarlo,
        "run_case",
        lambda case, **_: _run(case["Ne"], transport_lut_config=TransportLUTConfig(enabled=False)),
    )
    dispatch = host_pass._dispatch_core
    budgets = {0: [], B: []}

    def record(prepared):
        p = prepared.inputs
        budgets[p._electron_start].append(p.max_steps)
        return dispatch(prepared)

    def run():
        return run_case_parallel(
            case, transport_core="lockstep", workers=2, worker_bytes=worker_bytes, route="thread"
        )

    monkeypatch.setattr(host_pass, "_dispatch_core", record)
    cold, cold_record = run()
    assert all(attempts[0] == 1 and len(attempts) > 1 for attempts in budgets.values())
    (expected,) = {attempts[-1] for attempts in budgets.values()}
    for attempts in budgets.values():
        attempts.clear()

    warm, warm_record = run()
    assert budgets == {0: [expected], B: [expected]}
    # Kernel overlap may differ on warm runs. Accounting must remain within
    # the same two worker reservations in either order.
    for record in (cold_record, warm_record):
        assert 0 < record.pop("peak_claimed_bytes") <= record["peak_reserved_bytes"]
        assert record["peak_reserved_bytes"] == 2 * worker_bytes
    assert warm_record == cold_record
    for key, value in cold.items():
        if isinstance(value, np.ndarray):
            assert value.tobytes() == warm[key].tobytes(), key
        elif key.startswith("n_"):
            assert value == warm[key], key


@pytest.fixture
def replay_probe(monkeypatch, fresh_replay):
    """Exercise admission and the real coordinator with a four-step test core."""
    attempts = {0: [], B: []}

    def dispatch(t):
        p = t.inputs
        attempts[p._electron_start].append(p.max_steps)
        if p.max_steps < 4:
            return host_pass._lockstep_outcome(t, (0, 0, 0, 0, 0, p.Ne))
        for rows in t.buffers.values():
            rows[:1] = 0
        t.buffers["seg_len"][0] = t.rng.random()
        return host_pass._lockstep_outcome(t, (1, 0, p.Ne, 0, 0, 0))

    def run(**options):
        for trace in attempts.values():
            trace.clear()
        return _run(
            2 * B,
            energy_model="frozen",
            transport_lut_config=TransportLUTConfig(enabled=False),
            **options,
        )

    monkeypatch.setattr(host_pass, "_dispatch_core", dispatch)
    return run, attempts


def test_replay_starts_cold_for_capped_and_incompatible_calls(replay_probe):
    from pyrite.montecarlo.transport import TransportStepLimitError

    run, attempts = replay_probe
    with lockstep_workers(2, 1 << 20):
        run()
    with lockstep_workers(2, 1 << 20), pytest.raises(TransportStepLimitError, match="max_steps=3"):
        run(max_steps=3)
    assert attempts[0] == [1, 2, 3]

    with lockstep_workers(2, 1 << 20):
        run(beam_fwhm_mm=0.001)
    assert attempts == {0: [1, 2, 4], B: [1, 2, 4]}
    with lockstep_workers(2, 1 << 20):
        run()
    assert attempts == {0: [1, 2, 4], B: [1, 2, 4]}


def test_failed_scope_does_not_publish_replay_evidence(replay_probe):
    run, attempts = replay_probe

    def fail_after_transport():
        with lockstep_workers(2, 1 << 20):
            run()
            raise RuntimeError("scoring failed")

    with pytest.raises(RuntimeError, match="scoring failed"):
        fail_after_transport()
    with lockstep_workers(2, 1 << 20):
        run()
    assert attempts == {0: [1, 2, 4], B: [1, 2, 4]}
    with lockstep_workers(2, 1 << 20):
        run()
    assert attempts == {0: [4], B: [4]}


def test_replay_admission_race_uses_original_ladder(monkeypatch, replay_probe):
    run, attempts = replay_probe
    with lockstep_workers(2, 1 << 20):
        expected = run()
    allocate = host_pass._row_buffers
    allocations = {0: [], B: []}

    def refuse_once(p, c, sec_on):
        seen = allocations[p._electron_start]
        seen.append(p.max_steps)
        if seen == [4]:
            raise host_memory.HostMemoryResourceError("lockstep row race", 9, 8)
        return allocate(p, c, sec_on)

    monkeypatch.setattr(host_pass, "_row_buffers", refuse_once)
    with lockstep_workers(2, 1 << 20):
        fallback = run()
    assert allocations == {0: [4, 1, 2, 4], B: [4, 1, 2, 4]}
    assert attempts == {0: [1, 2, 4], B: [1, 2, 4]}
    np.testing.assert_array_equal(fallback["L_ang"], expected["L_ang"])


def test_live_headroom_refuses_speculation_before_allocation(monkeypatch, replay_probe):
    from pyrite.montecarlo.transport import _lockstep_pool
    from pyrite.montecarlo.transport._host_reservations import HostReservation

    run, attempts = replay_probe
    worker_bytes = 1 << 20
    with lockstep_workers(2, worker_bytes):
        run()
    ledger = _lockstep_pool.HostReservationLedger
    can_claim = HostReservation.can_claim
    probing = local()

    def available():
        return 0 if getattr(probing, "active", False) else 4 * worker_bytes

    def probe(token, size):
        probing.active = True
        try:
            return can_claim(token, size)
        finally:
            probing.active = False

    monkeypatch.setattr(
        _lockstep_pool,
        "HostReservationLedger",
        lambda size, scorer: ledger(size, scorer, headroom=available),
    )
    monkeypatch.setattr(HostReservation, "can_claim", probe)
    with lockstep_workers(2, worker_bytes):
        run()
    assert attempts == {0: [1, 2, 4], B: [1, 2, 4]}


def test_qualified_step_limit_restarts_original_ladder(monkeypatch, replay_probe):
    from dataclasses import replace

    run, attempts = replay_probe
    with lockstep_workers(2, 1 << 20):
        run()
    dispatch = host_pass._dispatch_core

    def needs_eight_steps(t):
        result = dispatch(t)
        return replace(result, n_step_limited=t.inputs.Ne) if t.inputs.max_steps < 8 else result

    monkeypatch.setattr(host_pass, "_dispatch_core", needs_eight_steps)
    with lockstep_workers(2, 1 << 20):
        run()
    assert attempts == {0: [4, 1, 2, 4, 8], B: [4, 1, 2, 4, 8]}


def test_warm_replay_keeps_tight_worker_refusal(replay_probe):
    run, attempts = replay_probe
    tight_bytes = 70_000
    with (
        lockstep_workers(2, tight_bytes),
        pytest.raises(host_memory.HostMemoryResourceError, match="lockstep worker_memory") as cold,
    ):
        run()
    with lockstep_workers(2, 1 << 20):
        run()
    with (
        lockstep_workers(2, tight_bytes),
        pytest.raises(host_memory.HostMemoryResourceError, match="lockstep worker_memory") as warm,
    ):
        run()
    assert str(warm.value) == str(cold.value)
    assert attempts[0] == [1, 2]


def test_qualified_dispatch_error_is_not_replayed(monkeypatch, replay_probe):
    run, _ = replay_probe
    with lockstep_workers(2, 1 << 20):
        run()
    attempts = []

    def dispatch(t):
        attempts.append(t.inputs.max_steps)
        raise host_memory.HostMemoryResourceError("dispatch failure", 9, 8)

    monkeypatch.setattr(host_pass, "_dispatch_core", dispatch)
    with (
        lockstep_workers(2, 1 << 20),
        pytest.raises(host_memory.HostMemoryResourceError, match="dispatch failure"),
    ):
        run()
    assert attempts and set(attempts) == {4}
