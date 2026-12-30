"""Electron-block transport and the stream prefix-stability it rests on (#361).

Adaptive electron counts extend a run block by block, so every random input
must be a pure function of ``(seed, electron, draw)``: the block
``[start, stop)`` has to draw exactly its slice of a ``[0, stop)`` run. These
tests pin that for each stream the per-electron/CUDA path consumes, then pin
the consequence end to end -- the block driver's joined output equals one
fixed-N call bit for bit, for several block sizes including non-divisors.

Seeds are arbitrary fixed integers; every comparison is exact (bit-for-bit),
because the claim is equality of addresses, not closeness of distributions.
"""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE
from pyrite.montecarlo.groove import blazed_groove_spec, entry_points
from pyrite.montecarlo.runner import block_transport
from pyrite.montecarlo.runner.block_transport import (
    electron_blocks,
    transport_electron_blocks,
)
from pyrite.montecarlo.transport import _sample_bunch_offsets, stream_keys
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.montecarlo.transport._jit_radiative import radiative_stream_keys
from pyrite.montecarlo.transport.beam_entry import (
    initial_beam_positions,
    upper_beam_energy_keV,
)
from pyrite.montecarlo.transport.hard_inelastic import hard_stream_keys
from pyrite.montecarlo.transport.kinematics import (
    child_stream_root,
    counter_normals,
    counter_uniforms,
)
from pyrite.montecarlo.transverse import (
    TransverseDistribution,
    resolve_transverse_distribution,
    resolved_from_mapping,
    sample_transverse,
)

U64_MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15

_TWISS = asdict(
    resolve_transverse_distribution(
        TransverseDistribution(
            normalized_emittance_x_mm_mrad=1.0, beta_twiss_x_m=0.5, alpha_twiss_x=-0.8
        ),
        energy_keV=30.0,
    )
)
_MICROTRAIN = dict(
    kind="microtrain",
    envelope_rms_fs=200.0,
    microbunch_rms_fs=5.0,
    spacing_fs=40.0,
    timing_jitter_fs=3.0,
    modulation_depth=0.5,
)


def _reference_splitmix64(x):
    """Independent pure-Python SplitMix64 finalizer."""
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & U64_MASK
    return x ^ (x >> 31)


# ---- stream addresses ---------------------------------------------------------


@pytest.mark.parametrize("keys", [stream_keys, hard_stream_keys, radiative_stream_keys])
@pytest.mark.parametrize(("start", "stop"), [(0, 7), (5, 64), (63, 64), (64, 64)])
def test_offset_keys_equal_the_matching_slice(keys, start, stop):
    np.testing.assert_array_equal(keys(91, stop - start, start=start), keys(91, stop)[start:stop])


def test_counter_uniforms_match_an_independent_reference():
    root, start = 0x1234_5678_9ABC_DEF0, 3
    got = counter_uniforms(root, 4, 3, start=start)
    for row, e in enumerate(range(start, start + 4)):
        key = _reference_splitmix64((root + GOLDEN * (e + 1)) & U64_MASK)
        for c in range(3):
            z = _reference_splitmix64((key + GOLDEN * (c + 1)) & U64_MASK)
            assert got[row, c] == ((z >> 12) + 0.5) * 2.0**-52
    assert np.all((got > 0.0) & (got < 1.0))


def test_counter_normals_are_standard_normal():
    """Inverse-CDF normals: moments of N(0, 1) within 5 sigma of their MC error."""
    n = 400_000
    z = counter_normals(0xC0FFEE, n, 1)[:, 0]
    assert abs(z.mean()) < 5.0 / np.sqrt(n)
    assert abs(z.var() - 1.0) < 5.0 * np.sqrt(2.0 / n)
    assert abs(np.mean(z**4) - 3.0) < 5.0 * np.sqrt(96.0 / n)
    # The quantile of the extreme representable uniforms bounds the tails.
    assert np.abs(z).max() < 8.3


# ---- beam and bunch inputs ----------------------------------------------------


@pytest.mark.parametrize("beam", [dict(beam_fwhm_mm=0.1, beam_fwhm_y_mm=0.3), {"twiss": True}])
def test_transverse_entry_blocks_equal_the_slice(beam):
    kw = dict(
        transverse_distribution=_TWISS if "twiss" in beam else None,
        beam_fwhm_mm=beam.get("beam_fwhm_mm"),
        beam_fwhm_y_mm=beam.get("beam_fwhm_y_mm"),
        tilt_polar_rad=0.3,
        tilt_azim_rad=0.1,
        groove=None,
    )
    pos, slopes, _ = initial_beam_positions(5, 50, **kw)
    blk_pos, blk_slopes, _ = initial_beam_positions(5, 20, start=17, **kw)
    np.testing.assert_array_equal(blk_pos, pos[17:37])
    if slopes is not None:
        for whole, part in zip(slopes, blk_slopes, strict=True):
            np.testing.assert_array_equal(part, whole[17:37])


def _grooved_point_source():
    return dict(
        transverse_distribution=None,
        beam_fwhm_mm=None,
        beam_fwhm_y_mm=None,
        tilt_polar_rad=np.pi / 4,
        tilt_azim_rad=np.pi,
        groove=blazed_groove_spec(2.0e4, np.pi / 2, np.pi / 4, np.pi),
    )


@pytest.mark.parametrize(("start", "count"), [(0, 50), (1, 13), (17, 20), (49, 1), (50, 0)])
def test_counter_groove_phase_matches_population_slice(start, count):
    """The future grooved per-electron stream cannot depend on block size."""
    kwargs = _grooved_point_source() | {"counter_groove_phase": True}
    full, _, _ = initial_beam_positions(43, 50, **kwargs)
    block, _, _ = initial_beam_positions(43, count, start=start, **kwargs)
    np.testing.assert_array_equal(block, full[start : start + count])


def test_counter_groove_phase_uses_dedicated_child_draw_zero():
    kwargs = _grooved_point_source() | {"counter_groove_phase": True}
    seed, n = 101, 61
    positions, _, _ = initial_beam_positions(seed, n, **kwargs)
    phases = (
        counter_uniforms(child_stream_root(seed, 3, 2), n, 1)[:, 0] * kwargs["groove"].spacing_ang
    )
    ex, ez = entry_points(phases, kwargs["groove"])
    np.testing.assert_array_equal(positions[:, 0], ex)
    np.testing.assert_array_equal(positions[:, 2], ez)
    assert np.all(positions[:, 1] == 0.0)


def test_legacy_groove_phase_still_matches_lockstep_generator():
    """Do not silently re-pin existing grooved numerical results in this slice."""
    kwargs = _grooved_point_source()
    seed, n = 101, 61
    positions, _, _ = initial_beam_positions(seed, n, **kwargs)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    phases = rng.uniform(0.0, kwargs["groove"].spacing_ang, size=n)
    ex, ez = entry_points(phases, kwargs["groove"])
    np.testing.assert_array_equal(positions[:, 0], ex)
    np.testing.assert_array_equal(positions[:, 2], ez)
    with pytest.raises(ValueError, match="does not support electron blocks"):
        initial_beam_positions(seed, 3, start=7, **kwargs)


def test_twiss_draw_of_an_electron_ignores_the_electron_count():
    resolved = resolved_from_mapping(_TWISS)
    small = sample_transverse(resolved, 10, 3)
    large = sample_transverse(resolved, 1000, 3)
    for a, b in zip(small, large, strict=True):
        np.testing.assert_array_equal(a, b[:10])


@pytest.mark.parametrize(
    "bunch",
    [
        dict(bunch_length_fs=12.0, long_shape="gaussian"),
        dict(bunch_length_fs=12.0, long_shape="uniform"),
        dict(longitudinal_distribution=_MICROTRAIN),
    ],
)
def test_raw_bunch_draws_are_prefix_stable(bunch):
    """Only the population centroid depends on N; each raw draw does not."""
    kw = dict(bunch_length_fs=None, long_shape="gaussian", long_offsets_fs=None) | bunch
    small = _sample_bunch_offsets(40, seed=8, **kw)
    large = _sample_bunch_offsets(400, seed=8, **kw)
    shift = large[:40] - small
    np.testing.assert_allclose(shift, shift[0], rtol=0.0, atol=1e-9 * np.abs(large).max())
    assert abs(small.mean()) < 1e-9 * np.abs(small).max()


# ---- block driver -------------------------------------------------------------

_BASE = dict(
    E0_keV=30.0,
    thickness_ang=5.0e4,
    element="Si",
    n_atoms_per_ang3=0.04996,
    seed=11,
    transport_core="per-electron",
    crystal_width_mm=2e-3,
    crystal_height_mm=2e-3,
    energy_spread_frac=1e-3,
    straggling=True,
    energy_model="midpoint",
)


def _assert_identical(got, ref):
    assert set(got) == set(ref)
    for key, value in ref.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, err_msg=key)
        elif isinstance(value, int | float):
            assert got[key] == value, key


def test_prefix_counts_and_rows_equal_a_new_transport_at_the_same_offset():
    upper = upper_beam_energy_keV(_BASE["E0_keV"], _BASE["energy_spread_frac"])

    def simulate(n):
        return simulate_trajectories(
            Ne=n, _electron_start=11, _energy_range_keV=(5.0, upper), **_BASE
        )

    block = simulate(20)
    prefix = block_transport._primary_prefix(block, 7)
    assert prefix is not None
    _assert_identical(prefix, simulate(7))
    assert prefix["electron_id"] is prefix["elec_id"]
    assert prefix["E_keV"] is prefix["E_start_keV"]
    assert not np.shares_memory(prefix["L_ang"], block["L_ang"])
    assert not np.shares_memory(prefix["initial_v_hat"], block["initial_v_hat"])


@pytest.fixture
def terminal_block():
    from pyrite.montecarlo.transport.events import SegmentEvent as Event

    return dict(
        Ne=4,
        electron_id=np.array([0, 0, 1, 2, 2, 3]),
        event_kind=np.array(
            [
                Event.ELASTIC,
                Event.EXIT_TOP,
                Event.CUTOFF,
                Event.HARD_RADIATIVE,
                Event.EXIT_SIDE,
                Event.EXIT_BOTTOM,
            ],
            dtype=np.int8,
        ),
        initial_E_keV=np.full(4, 30.0),
        hard_radiative_k_eV=np.array([0, 0, 0, 1500, 0, 0]),
        hard_radiative_Z=np.array([0, 0, 0, 6, 0, 0]),
        n_backscattered=1,
        n_transmitted=1,
        n_side_exited=1,
        n_cutoff_stopped=1,
        n_stopped=1,
        n_missed=0,
        n_step_limited=0,
    )


def test_prefix_keeps_only_whole_histories_including_radiative_rows(terminal_block):
    got = block_transport._primary_prefix(terminal_block, 3)
    probe = block_transport._primary_prefix(terminal_block, 3, copy=False)
    for key in ("initial_E_keV", "electron_id", "hard_radiative_k_eV"):
        np.testing.assert_array_equal(probe[key], got[key])
        assert np.shares_memory(probe[key], terminal_block[key])
        assert not np.shares_memory(got[key], terminal_block[key])
    assert got["Ne"] == 3 and got["n_transmitted"] == 0
    assert got["n_backscattered"] == got["n_side_exited"] == got["n_stopped"] == 1
    np.testing.assert_array_equal(got["hard_radiative_k_eV"], [0, 0, 0, 1500, 0])
    np.testing.assert_array_equal(got["hard_radiative_Z"], [0, 0, 0, 6, 0])
    assert terminal_block["Ne"] == 4 and terminal_block["n_transmitted"] == 1


@pytest.mark.parametrize(
    "incomplete",
    [
        dict(event_kind=None),
        dict(n_missed=1),
        dict(n_step_limited=1),
        dict(n_backscattered=0),
        dict(n_stopped=2),
        dict(electron_id=np.array([1, 1, 0, 2, 2, 3])),
        dict(electron_id=np.array([0, 0, 1, 1, 1, 3])),
        dict(event_kind=np.array([0, 4, 7, 9, 6, 3]), n_transmitted=0),
        dict(vacuum_elec_id=np.array([2])),
        dict(extra_array=np.arange(4)),
        dict(transport_diagnostics={}),
        dict(initial_E_keV=np.ones(6)),
    ],
)
def test_uncertain_prefix_uses_replay(terminal_block, incomplete):
    assert block_transport._primary_prefix(terminal_block | incomplete, 2) is None


def test_prefix_allocation_failure_restores_replay_only_for_device_oom(monkeypatch, terminal_block):
    backend = SimpleNamespace(name="cuda", is_array=lambda value: True)
    monkeypatch.setattr(block_transport, "BACKEND", backend)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda exc: isinstance(exc, MemoryError))
    error = MemoryError

    def fail(*args):
        raise error("prefix copy")

    monkeypatch.setattr(block_transport, "_primary_prefix", fail)
    prefix = block_transport._retained_device_prefix
    assert prefix(terminal_block, 2, True, None) is None
    error = ValueError
    assert prefix(terminal_block, 2, False, None) is None
    assert prefix(terminal_block, 2, True, object()) is None
    with pytest.raises(ValueError, match="prefix copy"):
        prefix(terminal_block, 2, True, None)


@pytest.mark.parametrize(
    ("elastic_model", "beam", "bunch"),
    [
        ("elsepa", dict(beam_fwhm_mm=1e-3), dict(bunch_length_fs=10.0)),
        ("sr", dict(beam_fwhm_mm=1e-3), dict(bunch_length_fs=10.0)),
        (
            "elsepa",
            dict(transverse_distribution=_TWISS),
            dict(longitudinal_distribution=_MICROTRAIN),
        ),
    ],
)
def test_block_transport_equals_one_fixed_n_call(elastic_model, beam, bunch):
    """``"sr"`` takes the per-electron LUT driver, ``"elsepa"`` the exact one."""
    n = 50
    kw = _BASE | beam | {"elastic_model": elastic_model}
    ref = simulate_trajectories(Ne=n, **kw, **bunch)
    assert ref["n_missed"] > 0  # the finite footprint is exercised

    # The population's table range, as the runner's block path supplies it:
    # the beam's clamped-spread bound (#1461).
    energy_range = (5.0, upper_beam_energy_keV(kw["E0_keV"], kw["energy_spread_frac"]))
    for block in (7, 16, 50, 64):

        def simulate_block(start, stop):
            return simulate_trajectories(
                Ne=stop - start, _electron_start=start, _energy_range_keV=energy_range, **kw
            )

        got = transport_electron_blocks(simulate_block, n, block, seed=kw["seed"], bunch=bunch)
        _assert_identical(got, ref)


def test_runner_blocks_equal_fixed_n_spectra(monkeypatch):
    """End to end: default shell + coupled radiative modes, spot, spread, bunch,
    brem as a prefix population of the one transport."""
    from pyrite.montecarlo.transport import hard_radiative

    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0,
        n_electrons=12,
        n_electrons_brem=7,
    )
    case = build_cases(sweep)[0]
    ref_tp = runner._transport_case(case, transport_core="per-electron")
    ref = runner._spectrum_case(case, ref_tp)
    complete = hard_radiative.complete_hard_radiative_events
    calls = []

    def observe(rows, *args, **kwargs):
        calls.append(rows["hard_radiative_k_eV"].size)
        return complete(rows, *args, **kwargs)

    monkeypatch.setattr(hard_radiative, "complete_hard_radiative_events", observe)
    for block in (5, 12):
        calls.clear()
        tp = runner._transport_case(case, transport_core="per-electron", block_electrons=block)
        assert calls == [ref_tp["segs"]["hard_radiative_k_eV"].size]
        _assert_identical(tp["segs"], ref_tp["segs"])
        _assert_identical(runner._spectrum_case(case, tp), ref)


def test_block_completion_preserves_monitors_cascades_and_split_events():
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.block_transport import _defer_block_photons

    monitor = SimpleNamespace(defer_photon_completion=True)
    assert _defer_block_photons({}, monitor, None)
    assert not _defer_block_photons({}, object(), None)
    assert not _defer_block_photons({"cone_split": {}}, monitor, None)
    assert not _defer_block_photons({"secondary_threshold_eV": 50.0}, monitor, None)
    for consumer in (None, object()):
        assert not _defer_block_photons({"pair_production_model": "nuclear"}, monitor, consumer)
        assert not _defer_block_photons({"positron_transport": True}, monitor, consumer)


def test_lockstep_limit_cannot_split_a_canonical_block():
    case = build_cases(Sweep(material="hopg", n_electrons=4, n_electrons_brem=2))[0]
    with pytest.raises(ValueError, match="lockstep"):
        runner._transport_case(case, transport_core="lockstep", block_electrons=2)
    with pytest.raises(ValueError, match="lockstep"):
        simulate_trajectories(Ne=2, _electron_start=2, **(_BASE | {"transport_core": "lockstep"}))


def test_in_block_bunch_sampling_is_rejected():
    with pytest.raises(ValueError, match="bunch"):
        simulate_trajectories(Ne=2, _electron_start=2, bunch_length_fs=1.0, **_BASE)


def test_electron_blocks_cover_the_range_once():
    assert electron_blocks(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert electron_blocks(8, 8) == [(0, 8)]
    assert electron_blocks(0, 3) == []
    with pytest.raises(ValueError, match=r"block_electrons must be a positive integer"):
        electron_blocks(5, 0)


def _grooved_kw():
    from pyrite.montecarlo.geometry import tilted_geometry

    beam, _ = tilted_geometry(np.pi / 2, np.pi / 4, np.pi)
    return dict(
        E0_keV=30.0,
        thickness_ang=5.0e4,
        element="Si",
        n_atoms_per_ang3=0.04996,
        seed=19,
        transport_core="per-electron",
        energy_model="midpoint",
        elastic_model="elsepa",
        beam_dir=beam,
        tilt_polar_rad=np.pi / 4,
        tilt_azim_rad=np.pi,
        groove=blazed_groove_spec(2.0e3, np.pi / 2, np.pi / 4, np.pi),
    )


def test_grooved_per_electron_blocks_equal_one_fixed_n_call():
    """Counter phase + electron-major vacuum rows: blocks are exact slices (#972)."""
    n, kw = 40, _grooved_kw()
    ref = simulate_trajectories(Ne=n, **kw)
    assert ref["vacuum_elec_id"].size > 0  # re-entry legs are exercised
    energy_range = (5.0, float(kw["E0_keV"]))
    for block in (7, 16, 40):

        def simulate_block(start, stop):
            return simulate_trajectories(
                Ne=stop - start, _electron_start=start, _energy_range_keV=energy_range, **kw
            )

        got = transport_electron_blocks(simulate_block, n, block, seed=kw["seed"], bunch={})
        _assert_identical(got, ref)


def test_grooved_per_electron_batches_and_capacity_replays_are_invisible(monkeypatch):
    from pyrite.montecarlo.transport import PerElectronTransportConfig, grooved_batches

    # Seed 23 produces multiple vacuum legs in one history with geometric ELSEPA.
    n, kw = 40, _grooved_kw() | {"seed": 23, "radiative_model": "uncoupled"}
    ref = simulate_trajectories(Ne=n, **kw)
    assert np.bincount(ref["vacuum_elec_id"]).max(initial=0) > 1  # one slot must overflow
    monkeypatch.setattr(grooved_batches, "INITIAL_VACUUM_CAPACITY", 1)
    tiny = PerElectronTransportConfig(max_batch=3, seg_capacity=1, probe_electrons=0)
    got = simulate_trajectories(Ne=n, per_electron_config=tiny, **kw)
    _assert_identical(got, ref)


def test_grooved_lockstep_refuses_unaligned_starts():
    kw = _grooved_kw() | {"transport_core": "lockstep"}
    with pytest.raises(ValueError, match="lockstep"):
        simulate_trajectories(Ne=4, _electron_start=4, **kw)


def test_lockstep_outer_blocks_preserve_fixed_trajectories():
    """The last block is short. The continuum cutoff changes inside a full block."""
    width = LOCKSTEP_BLOCK_SIZE
    case = build_cases(
        Sweep(
            material="hopg",
            thickness_ang=500.0,
            beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
            tilt_deg=30.0,
            n_electrons=2 * width + 3,
            n_electrons_brem=width - 3,
        )
    )[0]
    ref = runner._transport_case(case, transport_core="lockstep")
    for limit in (width, 2 * width + 1):
        got = runner._transport_case(case, transport_core="lockstep", block_electrons=limit)
        _assert_identical(got["segs"], ref["segs"])


class _DeviceArray:
    """Stand-in for a device array: array-shaped, but not a NumPy array."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape, self.dtype = self.values.shape, self.values.dtype


def test_merge_joins_host_copies_when_blocks_mix_device_and_host(monkeypatch):
    """A block kept on the device before a transport OOM fail-over joins the host
    blocks completed after it (#1295 job 13876: streamed selection prefix)."""
    from pyrite.montecarlo.runner import block_transport

    def to_cpu(value):
        return np.asarray(getattr(value, "values", value))

    monkeypatch.setattr(block_transport.BACKEND, "to_cpu", to_cpu)
    device = _DeviceArray([0, 1])
    blocks = [
        {"Ne": 2, "elec_id": device, "electron_id": device, "L_ang": _DeviceArray([1.0, 2.0])},
        {"Ne": 1, "elec_id": np.array([2]), "electron_id": np.array([2]), "L_ang": np.array([3.0])},
    ]
    blocks[1]["electron_id"] = blocks[1]["elec_id"]

    merged = block_transport.merge_electron_blocks(blocks)

    assert merged["Ne"] == 3
    assert isinstance(merged["L_ang"], np.ndarray)
    np.testing.assert_array_equal(merged["L_ang"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(merged["elec_id"], [0, 1, 2])
    assert merged["elec_id"] is merged["electron_id"]
