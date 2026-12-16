"""Bounded transport continuation on the exact CUDA kernel (#789, #797).

Continuation changes only the schedule: each history is resumed from the
kernel's own loop-carried state, so every returned array must equal the
full-history run of the same kernel *exactly*, across row quanta, active
populations and refill orders. No tolerance is relaxed. Scheduling without a
device is covered by ``test_transport_continuation.py``. These tests need a
CUDA device and run through ``pyrite remote``.

Validation: gpu-transport-core
"""

import json
import os
import runpy
import subprocess
import sys
import textwrap
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.materials import CATALOG
from pyrite.montecarlo import shell_configuration
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport import (
    TransportLUTConfig,
    batching,
    check_segment_event_contract,
)
from pyrite.montecarlo.transport import (
    _simulate_trajectories as simulate_trajectories,
)
from pyrite.montecarlo.transport import continuation as continuation_module
from pyrite.montecarlo.transport._continuation_statistics import smooth_path_reference
from pyrite.montecarlo.transport.batching import PerElectronTransportConfig
from pyrite.montecarlo.transport.beam_entry import upper_beam_energy_keV
from pyrite.montecarlo.transport.continuation import (
    TransportContinuationConfig,
    _drive_continuation_rounds,
)
from pyrite.montecarlo.transport.events import (
    EVENT_CUTOFF,
    EVENT_HARD_INELASTIC,
    EVENT_HARD_RADIATIVE,
    TransportStepLimitError,
)
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table
from tests.helpers.bremslib import synthetic_bremslib_arrays

try:  # pragma: no cover - depends on the machine, not the branch
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device"),
]

NO_LUT = TransportLUTConfig(enabled=False)
REFERENCE = PerElectronTransportConfig(seg_capacity=16, probe_electrons=0)


def _continued(rows_per_round, active_histories=None, **kwargs):
    cont = TransportContinuationConfig(
        rows_per_round=rows_per_round, active_histories=active_histories
    )
    return replace(REFERENCE, continuation=cont, **kwargs)


def _table(scale, atomic_number=6):
    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=atomic_number)
    return replace(
        table,
        scaled_sdcs_mb=table.scaled_sdcs_mb * scale,
        scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * scale,
    )


def _radiative(config, *, Ne=300, seed=42, **kw):
    return simulate_trajectories(
        E0_keV=60.0,
        Ne=Ne,
        thickness_ang=4_000.0,
        composition=[("C", 0.1)],
        E_cut_keV=10.0,
        seed=seed,
        energy_model="midpoint",
        max_dE_frac=0.05,
        radiative_model="bremslib-soft-hard",
        transport_core="cuda",
        transport_lut_config=NO_LUT,
        per_electron_config=config,
        **({"radiative_cutoff_eV": 1_000.0, "bremslib_tables": {"C": _table(1e5)}} | kw),
    )


def _layered(config, *, energy_model="midpoint", **kw):
    """Uncoupled two-layer prism: layer boundaries, side, top and bottom exits."""
    return simulate_trajectories(
        E0_keV=40.0,
        Ne=400,
        thickness_ang=5.0e4,
        layers=[(0.0, 1.0e4, [("C", 0.176)]), (1.0e4, 5.0e4, [("W", 0.0632)])],
        elastic_model="sr",
        crystal_width_mm=2.0e-3,
        crystal_height_mm=2.0e-3,
        E_cut_keV=5.0,
        seed=7,
        energy_model=energy_model,
        radiative_model="uncoupled",
        transport_core="cuda",
        transport_lut_config=NO_LUT,
        per_electron_config=config,
        **kw,
    )


def _host(value):
    return cupy.asnumpy(value) if isinstance(value, cupy.ndarray) else value


def _assert_identical(reference, candidate):
    assert reference.keys() == candidate.keys()
    for key, expected in reference.items():
        expected, actual = _host(expected), _host(candidate[key])
        if isinstance(expected, np.ndarray):
            assert actual.dtype == expected.dtype, key
            assert actual.shape == expected.shape, key
            # Bitwise, NaN-aware: the same kernel arithmetic must be replayed.
            assert np.array_equal(
                expected.view(np.uint8), np.ascontiguousarray(actual).view(np.uint8)
            ), key
        elif isinstance(expected, dict):
            _assert_identical(expected, actual)
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected), key
            _assert_identical(dict(enumerate(expected)), dict(enumerate(actual)))
        else:
            assert actual == expected, key


@pytest.fixture(scope="module")
def radiative_reference():
    return _radiative(REFERENCE)


@pytest.mark.parametrize(
    ("rows_per_round", "active", "staging"),
    [(1, None, False), (7, None, False), (7, 37, True), (64, 5, False), (4096, None, True)],
)
def test_coupled_radiative_rows_match_full_history(
    radiative_reference, rows_per_round, active, staging
):
    config = _continued(rows_per_round, active)
    config = replace(config, continuation=replace(config.continuation, device_staging=staging))
    result = _radiative(config)
    _assert_identical(radiative_reference, result)
    assert np.count_nonzero(result["event_kind"] == EVENT_HARD_RADIATIVE) > 0
    check_segment_event_contract(result)


def test_refill_order_does_not_change_rows(radiative_reference, monkeypatch):
    order = np.random.default_rng(11).permutation(300).astype(np.int32)
    monkeypatch.setattr(
        batching,
        "_drive_continuation_rounds",
        partial(_drive_continuation_rounds, history_order=order),
    )
    _assert_identical(radiative_reference, _radiative(_continued(5, 23)))


def test_budget_bounds_population_and_matches(radiative_reference):
    records = []
    cont = TransportContinuationConfig(rows_per_round=8, on_round=records.append)
    budget = 50 * (8 * (2 * 125 + 24) + 13)
    config = replace(REFERENCE, scratch_budget_bytes=budget, continuation=cont)
    _assert_identical(radiative_reference, _radiative(config))
    records = [r for r in records if r["phase"] == "round"]
    assert max(r["launched"] for r in records) == 50
    assert all(r["scratch_bytes"] <= budget for r in records)
    assert sum(r["rows"] for r in records) == radiative_reference["electron_id"].size


@pytest.mark.parametrize("staging", [False, True])
def test_automatic_quantum_matches_full_history(radiative_reference, staging):
    """#1396: the quantum changes after round one and in the drain; rows do not."""
    records = []
    cont = TransportContinuationConfig(device_staging=staging, on_round=records.append)
    # Eight 256-row lanes: the probe round leaves pending histories to refill.
    budget = 8 * (256 * (2 * 125 + 24) + 13)
    config = replace(REFERENCE, scratch_budget_bytes=budget, continuation=cont)
    _assert_identical(radiative_reference, _radiative(config))
    records = [r for r in records if r["phase"] == "round"]
    assert records[0]["rows_per_round"] == 256 and records[0]["launched"] == 8
    assert len({r["rows_per_round"] for r in records}) > 1
    assert max(r["launched"] for r in records) > 8
    assert all(r["scratch_bytes"] <= budget for r in records)


@pytest.mark.parametrize("energy_model", ["midpoint", "frozen"])
def test_layered_prism_exits_match_full_history(energy_model):
    reference = _layered(REFERENCE, energy_model=energy_model)
    assert reference["n_side_exited"] > 0
    assert reference["n_backscattered"] > 0
    assert np.unique(reference["layer"]).size == 2
    _assert_identical(reference, _layered(_continued(3, 41), energy_model=energy_model))


def test_device_resident_rows_match_full_history():
    reference = _layered(REFERENCE, keep_segments_on_device=True)
    candidate = _layered(_continued(9, 64), keep_segments_on_device=True)
    _assert_identical(reference, candidate)


# Completed photon kinematics stay host arrays: mixed residency (#905).
_HOST_PHOTON_FIELDS = ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c")


def _assert_resident(result):
    for key in ("L_ang", "E_end_keV", "event_kind", "hard_radiative_k_eV", "hard_radiative_Z"):
        assert isinstance(result[key], cupy.ndarray), key
    for key in _HOST_PHOTON_FIELDS:
        assert isinstance(result[key], np.ndarray), key


@pytest.mark.parametrize(
    "config", [REFERENCE, _continued(7, 37), _continued(4096)], ids=["batch", "cont", "cont-wide"]
)
def test_coupled_radiative_resident_rows_match_host_rows(radiative_reference, config):
    """#905: resident coupled rows, photon completion included, equal host rows."""
    resident = _radiative(config, keep_segments_on_device=True)
    _assert_resident(resident)
    _assert_identical(radiative_reference, resident)
    assert np.count_nonzero(_host(resident["hard_radiative_k_eV"]) > 0.0) > 0


def test_shell_radiative_resident_rows_match_host_rows():
    mode = {"straggling": True, "radiative": True}
    reference = _shell(REFERENCE, **mode)
    resident = _shell(_continued(7, 37), keep_segments_on_device=True, **mode)
    _assert_resident(resident)
    _assert_identical(reference, resident)


def test_resident_completion_without_photons_matches_host():
    # A negligible cross section leaves the coupled rows without photons.
    kw = {"Ne": 4, "seed": 3, "bremslib_tables": {"C": _table(1e-12)}}
    reference = _radiative(REFERENCE, **kw)
    assert not np.any(reference["hard_radiative_k_eV"] > 0.0)
    resident = _radiative(REFERENCE, keep_segments_on_device=True, **kw)
    _assert_resident(resident)
    _assert_identical(reference, resident)


@pytest.mark.parametrize("budget", [0, 200_000, None], ids=["every-round", "mid", "one-flush"])
def test_row_sink_flushes_equal_the_joined_rows(budget):
    """#1998: flushed rows, regrouped per history, are the joined rows bit for bit."""
    kw = {"keep_segments_on_device": True, "_complete_hard_photons": False}
    joined = _radiative(_continued(7, 37), **kw)
    flushes, records = [], []
    cont = TransportContinuationConfig(
        rows_per_round=7,
        active_histories=37,
        staging_budget_bytes=1 << 40 if budget is None else budget,
        on_round=records.append,
        _row_sink=flushes.append,
    )
    result = _radiative(replace(REFERENCE, continuation=cont), **kw)
    for key in ("n_backscattered", "n_transmitted", "n_side_exited", "n_cutoff_stopped"):
        assert result[key] == joined[key], key
    assert result["electron_id"].size == 0
    assert (len(flushes) == 1) is (budget is None)
    assert records[-1]["flushes"] == len(flushes)
    ids = np.concatenate([_host(f["electron_id"]) for f in flushes])
    order = np.argsort(ids, kind="stable")
    per_row = [k for k, v in joined.items() if getattr(v, "shape", ())[:1] == (ids.size,)]
    assert {"L_ang", "E_end_keV", "event_kind", "hard_radiative_k_eV"} <= set(per_row)
    for key in per_row:
        flushed = np.concatenate([_host(f[key]) for f in flushes])[order]
        expected = _host(joined[key])
        assert flushed.dtype == expected.dtype, key
        assert np.array_equal(
            np.ascontiguousarray(expected).view(np.uint8),
            np.ascontiguousarray(flushed).view(np.uint8),
        ), key


def test_row_sink_rejects_completed_photon_directions():
    cont = TransportContinuationConfig(rows_per_round=7, _row_sink=lambda result: None)
    with pytest.raises(ValueError, match="completed photon directions"):
        _radiative(replace(REFERENCE, continuation=cont), keep_segments_on_device=True)


def test_step_limit_is_reported_identically():
    with pytest.raises(TransportStepLimitError) as expected:
        _layered(REFERENCE, max_steps=6)
    with pytest.raises(TransportStepLimitError) as actual:
        _layered(_continued(4, 50), max_steps=6)
    assert str(actual.value) == str(expected.value)


def _shell(config, *, secondaries=False, straggling=False, radiative=False, **kw):
    """Silicon under shell soft/hard inelastic transport (covered material)."""
    if not shell_configuration._default_path().is_file():
        pytest.skip("pinned SBETHE reference data have not been fetched")
    if secondaries:
        kw.setdefault("secondary_threshold_eV", 10_000.0)
    if radiative:
        kw |= {
            "radiative_model": "bremslib-soft-hard",
            "radiative_cutoff_eV": 1_000.0,
            "bremslib_tables": {"Si": _table(1e5, atomic_number=14)},
        }
    return simulate_trajectories(
        30.0,
        kw.pop("Ne", 200),
        kw.pop("thickness_ang", 2.0e4),
        composition=CATALOG.crystal("silicon").composition,
        E_cut_keV=10.0,
        seed=kw.pop("seed", 11),
        energy_model="midpoint",
        max_dE_frac=0.05,
        elastic_model="sr",
        stopping_tables=[resolve_catalog_table("silicon").arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=["silicon"],
        straggling=straggling,
        transport_core="cuda",
        transport_lut_config=NO_LUT,
        per_electron_config=config,
        **kw,
    )


SHELL_MODES = [
    pytest.param({}, id="shell"),
    pytest.param({"secondaries": True}, id="shell-secondaries"),
    pytest.param({"straggling": True}, id="shell-straggling"),
    pytest.param({"straggling": True, "radiative": True}, id="shell-straggling-radiative"),
    pytest.param({"secondaries": True, "straggling": True, "radiative": True}, id="shell-all"),
]


@pytest.mark.parametrize("mode", SHELL_MODES)
@pytest.mark.parametrize(
    ("rows_per_round", "active", "staging"),
    [(1, None, False), (7, 37, True), (4096, None, False)],
)
def test_shell_rows_match_full_history(mode, rows_per_round, active, staging):
    reference = _shell(REFERENCE, **mode)
    config = _continued(rows_per_round, active)
    config = replace(config, continuation=replace(config.continuation, device_staging=staging))
    result = _shell(config, **mode)
    _assert_identical(reference, result)
    assert np.count_nonzero(reference["event_kind"] == EVENT_HARD_INELASTIC) > 0
    if mode.get("radiative"):
        assert np.count_nonzero(reference["event_kind"] == EVENT_HARD_RADIATIVE) > 0
    if not mode.get("secondaries"):
        # Cascade output appends secondary histories; the row contract is per pass.
        check_segment_event_contract(result)


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_cascade_auto_continues_every_generation(precision):
    mode = dict(
        secondaries=True, secondary_threshold_eV=1000.0, Ne=64, transport_precision=precision
    )
    continuation_module.pop_continuation_stats()
    reference = _shell(replace(REFERENCE, schedule="full-history"), **mode)
    assert not continuation_module.pop_continuation_stats()
    generations = reference["secondaries"]["n_generations"]
    assert generations > 1
    for schedule in ("continuation", "auto"):
        result = _shell(replace(REFERENCE, schedule=schedule), **mode)
        _assert_identical(reference, result)
        assert (
            continuation_module.pop_continuation_stats().get("continuation_passes", 0)
            == generations
        )


def test_shell_refill_order_and_small_population(monkeypatch):
    mode = {"secondaries": True, "straggling": True}
    reference = _shell(REFERENCE, **mode)

    def permuted(*args, **kwargs):
        # Every transport pass, the secondary cascade's included, gets its own order.
        order = np.random.default_rng(5).permutation(args[3]).astype(np.int32)
        return _drive_continuation_rounds(*args, **kwargs, history_order=order)

    monkeypatch.setattr(batching, "_drive_continuation_rounds", permuted)
    _assert_identical(reference, _shell(_continued(3, 5), **mode))


def test_shell_budget_bounds_population_and_matches():
    mode = {"secondaries": True, "radiative": True}
    reference = _shell(REFERENCE, **mode)
    records = []
    cont = TransportContinuationConfig(rows_per_round=8, on_round=records.append)
    # Midpoint 115 + hard pair 10 + secondary directions 24 + photon pair 10.
    budget = 40 * (8 * (2 * 159 + 24) + 13)
    config = replace(REFERENCE, scratch_budget_bytes=budget, continuation=cont)
    _assert_identical(reference, _shell(config, **mode))
    rounds = [r for r in records if r["phase"] == "round"]
    assert rounds[0]["row_bytes"] == 159
    assert max(r["launched"] for r in rounds) == 40
    assert all(r["scratch_bytes"] <= budget for r in rounds)


@pytest.mark.parametrize("energy_model", ["midpoint", "frozen"])
@pytest.mark.parametrize("staging", [False, True])
def test_urban_straggling_matches_full_history(energy_model, staging):
    reference = _layered(REFERENCE, energy_model=energy_model, straggling=True)
    assert reference["n_side_exited"] > 0
    config = _continued(3, 41)
    config = replace(config, continuation=replace(config.continuation, device_staging=staging))
    _assert_identical(reference, _layered(config, energy_model=energy_model, straggling=True))


def test_urban_straggling_with_radiation_matches_full_history():
    reference = _radiative(REFERENCE, straggling=True)
    for quantum, active in ((1, None), (64, 5), (4096, None)):
        _assert_identical(reference, _radiative(_continued(quantum, active), straggling=True))


def test_shell_step_limit_is_reported_identically():
    with pytest.raises(TransportStepLimitError) as expected:
        _shell(REFERENCE, straggling=True, max_steps=6)
    with pytest.raises(TransportStepLimitError) as actual:
        _shell(_continued(4, 50), straggling=True, max_steps=6)
    assert str(actual.value) == str(expected.value)


def test_lut_is_rejected():
    with pytest.raises(NotImplementedError, match="transport LUT"):
        simulate_trajectories(
            E0_keV=40.0,
            Ne=16,
            thickness_ang=1.0e4,
            element="C",
            n_atoms_per_ang3=0.176,
            elastic_model="sr",
            radiative_model="uncoupled",
            transport_core="cuda",
            transport_lut_config=TransportLUTConfig(),
            per_electron_config=_continued(8),
        )


# Production elastic model (#799): ELSEPA always runs the exact kernel.
_ELSEPA = dict(
    E0_keV=30.0,
    thickness_ang=5.0e4,
    element="Si",
    n_atoms_per_ang3=0.04996,
    seed=11,
    elastic_model="elsepa",
    energy_model="midpoint",
    transport_core="cuda",
)


def _elsepa(config, Ne=200, **kw):
    return simulate_trajectories(Ne=Ne, per_electron_config=config, **(_ELSEPA | kw))


@pytest.mark.parametrize("energy_model", ["midpoint", "frozen"])
def test_elsepa_rows_match_full_history(energy_model):
    reference = _elsepa(REFERENCE, energy_model=energy_model)
    for config in (_continued(5, 31), _continued(256)):
        _assert_identical(reference, _elsepa(config, energy_model=energy_model))


@pytest.mark.slow
def test_mott_rows_match_full_history():
    # Mott defaults to the LUT; compare schedules on the supported exact core.
    kw = dict(elastic_model="mott", transport_lut_config=NO_LUT)
    reference = _elsepa(REFERENCE, **kw)
    _assert_identical(reference, _elsepa(_continued(7, 31), **kw))


def test_elsepa_coupled_radiative_rows_match_full_history():
    kw = dict(
        element="C",
        n_atoms_per_ang3=0.1,
        E0_keV=60.0,
        thickness_ang=4_000.0,
        E_cut_keV=10.0,
        max_dE_frac=0.05,
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1_000.0,
        bremslib_tables={"C": _table(1e5)},
    )
    reference = _elsepa(REFERENCE, **kw)
    assert np.count_nonzero(reference["event_kind"] == EVENT_HARD_RADIATIVE) > 0
    _assert_identical(reference, _elsepa(_continued(6, 40), **kw))


def test_electron_block_with_beam_spot_matches_full_history():
    """An adaptive block draws its slice of the streams; spot and energy spread.

    Blocks take no in-block bunch sampling (the block driver offsets times).
    """
    spread = 1e-3
    kw = dict(
        _electron_start=70,
        _energy_range_keV=(5.0, upper_beam_energy_keV(_ELSEPA["E0_keV"], spread)),
        crystal_width_mm=2e-3,
        crystal_height_mm=2e-3,
        beam_fwhm_mm=1e-3,
        energy_spread_frac=spread,
    )
    reference = _elsepa(REFERENCE, Ne=90, **kw)
    assert reference["n_missed"] > 0
    _assert_identical(reference, _elsepa(_continued(7, 19), Ne=90, **kw))


def test_auto_schedule_continues_and_matches(caplog):
    caplog.set_level("INFO", logger=continuation_module.__name__)
    reference = _elsepa(REFERENCE)
    auto = replace(REFERENCE, schedule="auto")
    _assert_identical(reference, _elsepa(auto))
    assert "auto: continuation for 200 histories" in caplog.text
    caplog.clear()
    lut = simulate_trajectories(
        Ne=200,
        per_electron_config=auto,
        **(_ELSEPA | {"elastic_model": "sr", "transport_lut_config": TransportLUTConfig()}),
    )
    assert lut["electron_id"].size
    assert "full-history because the CUDA transport LUT" in caplog.text


_RUNNER_SCRIPT = textwrap.dedent(
    """
    import hashlib, json, sys
    import numpy as np
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
    from pyrite.montecarlo import runner

    case = build_cases(Sweep(material=sys.argv[1], thickness_ang=2.0e4,
        beam=BeamSpec(energy_keV=60.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0, n_electrons=96, n_electrons_brem=64), **json.loads(sys.argv[2]))[0]
    out = runner.run_case(case, transport_core="cuda")
    digest, values = {}, {}
    for key in sorted(out):
        value = out[key]
        if isinstance(value, np.ndarray) and value.dtype != object:
            digest[key] = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            values[key] = np.asarray(value, dtype=float).tolist()
    print(json.dumps(dict(digest=digest, values=values)))
    """
)


# Device line reductions are not bitwise repeatable: two full-history runs of
# one case already differ in the last bits (#1225; FP64 sums since #1313).
# Brem and the grids stay bitwise, which pins the trajectories themselves.
_DEVICE_ORDER_SPECTRA = frozenset({"spec", "spec_characteristic", "spec_pxr", "spec_cbs"})


def _runner_digest(material, schedule, models):
    env = os.environ | {"PYRITE_MC_TRANSPORT_SCHEDULE": schedule}
    done = subprocess.run(
        [sys.executable, "-c", _RUNNER_SCRIPT, material, json.dumps(models)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.parametrize(
    "material,models",
    # pbwo4 has no conduction-band shell data, so the shell-soft-hard default
    # refuses it; legacy ``auto`` resolves it to continuous stopping (#1225).
    [("pbwo4", {"inelastic_model": "auto"}), ("silicon", {})],
)
def test_runner_production_defaults_identical_under_env_continuation(material, models):
    """Production models (ELSEPA, coupled BremsLib; shell soft/hard for
    silicon, continuous for pbwo4) reach continuation through the process
    environment and return identical spectra."""
    reference = _runner_digest(material, "full-history", models)
    candidate = _runner_digest(material, "continuation", models)
    assert reference["digest"].keys() == candidate["digest"].keys()
    assert {"spec", "brem"} <= reference["digest"].keys()
    for key, digest in reference["digest"].items():
        if key in _DEVICE_ORDER_SPECTRA:
            expected = np.asarray(reference["values"][key])
            np.testing.assert_allclose(
                candidate["values"][key], expected, rtol=1e-5, atol=1e-6 * np.abs(expected).max()
            )
        else:
            assert candidate["digest"][key] == digest, key


@pytest.mark.slow
def test_runner_retry_and_block_monitor_match_full_history(monkeypatch):
    """Real step-limit retries and an early block stop preserve the output."""
    from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
    from pyrite.montecarlo import runner

    case = build_cases(
        Sweep(
            material="hopg",
            thickness_ang=1e4,
            beam=BeamSpec(energy_keV=30.0),
            tilt_deg=30.0,
            n_electrons=60,
            n_electrons_brem=60,
        )
    )[0]
    real_simulate = runner.simulate_trajectories

    class Monitor:
        """The block-monitor protocol of ``transport_monitored_blocks``."""

        realized = cut_at = None

        def __init__(self):
            self.blocks = []

        def next_point(self):
            return None  # no decision point: the plan's 20-electron floor sets blocks

        def on_block(self, start, stop, block):
            self.blocks.append((start, stop, block["electron_id"].size))

        def should_stop(self, stop, recheck_at=None):
            if stop >= 40:
                self.realized = 40
            return self.realized is not None

        def truncate(self, cut):
            raise AssertionError(f"unexpected truncation at {cut}")

    def run(config):
        budgets = []

        def simulate(*args, max_steps, **kwargs):
            budgets.append(max_steps)
            kwargs["transport_lut_config"] = NO_LUT
            return real_simulate(*args, max_steps=max_steps, per_electron_config=config, **kwargs)

        monkeypatch.setattr(runner.case_driver, "simulate_trajectories", simulate)
        monitor = Monitor()
        result = runner._transport_case(
            case, transport_core="cuda", block_electrons=20, block_monitor=monitor
        )
        return result, monitor.blocks, budgets

    monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "1")
    reference, ref_blocks, ref_budgets = run(REFERENCE)
    candidate, blocks, budgets = run(_continued(7, 13))
    assert ref_budgets == budgets
    assert max(budgets) > 1
    assert blocks == ref_blocks and [b[:2] for b in blocks] == [(0, 20), (20, 40)]
    _assert_identical(reference["segs"], candidate["segs"])


@pytest.mark.parametrize("budget", [0, 1 << 16, None])
@pytest.mark.parametrize("mode", ["radiative", "shell-all"])
def test_bounded_staging_spill_matches_full_history(radiative_reference, mode, budget):
    """Forced spill (#842): staged rounds move to the host; rows stay bitwise."""
    records = []
    cont = TransportContinuationConfig(
        rows_per_round=7,
        active_histories=37,
        device_staging=True,
        staging_budget_bytes=budget,
        on_round=records.append,
    )
    config = replace(REFERENCE, continuation=cont)
    if mode == "radiative":
        reference, result = radiative_reference, _radiative(config)
    else:
        shell = {"secondaries": True, "straggling": True, "radiative": True}
        reference, result = _shell(REFERENCE, **shell), _shell(config, **shell)
    _assert_identical(reference, result)
    assembly = [r for r in records if r["phase"] == "assembly"]
    if budget == 0:
        assert all(r["spilled_round"] == 0 for r in assembly)
    elif budget is None:
        assert all(r["staged"] for r in assembly)


@pytest.mark.parametrize(
    ("floor", "capacity", "batch"),
    [(10_000.0, None, 53), (10_000.0, 1, 53), (1.0, 1, 17), (1e6, 2, 1)],
)
def test_photon_scoring_retains_only_selected_rows(floor, capacity, batch):
    from pyrite.montecarlo.transport.events import TERMINAL_EVENTS

    terminal_only = floor == 1e6
    kw = dict(
        keep_segments_on_device=True, _complete_hard_photons=False, Ne=8 if terminal_only else 128
    )
    reference = REFERENCE
    joined = _radiative(reference, **kw)
    records = []
    config = replace(
        reference,
        continuation=TransportContinuationConfig(
            rows_per_round=1 if terminal_only else 31,
            active_histories=batch,
            _photon_score_floor_eV=floor,
            _photon_rows_per_history=capacity,
            on_round=records.append,
        ),
    )
    sparse = _radiative(config, **kw)
    photons = _host(joined["hard_radiative_k_eV"]) >= floor
    terminal = np.isin(_host(joined["event_kind"]), tuple(TERMINAL_EVENTS))
    selected = photons | terminal
    assert photons.any() == (not terminal_only)
    assert (~selected).any()
    if floor == 1.0:
        assert (photons & terminal).any()
        assert (photons & ~terminal).any()
    rounds = [record for record in records if record["phase"] == "round"]
    assert sum(record["rows"] for record in rounds) == selected.size
    assert sum(record["retained_rows"] for record in rounds) == selected.sum()
    if capacity is not None:
        slots = min(config.continuation.rows_per_round, capacity)
        assert all(
            record["scratch_bytes"] == batch * slots * record["row_bytes"] for record in rounds
        )
    if terminal_only:
        assert any(record["retained_rows"] == 0 for record in rounds)
    for key in ("n_backscattered", "n_transmitted", "n_side_exited", "n_cutoff_stopped"):
        assert sparse[key] == joined[key]
    for key in (
        "electron_id",
        "flight_id",
        "substep_id",
        "event_kind",
        "r_mid",
        "v_hat",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "t_start_ang",
        "t_end_ang",
        "layer",
        "hard_radiative_k_eV",
        "hard_radiative_Z",
    ):
        np.testing.assert_array_equal(_host(sparse[key]), _host(joined[key])[selected], err_msg=key)


def test_direct_photon_rows_preserve_discrete_forward_scores():
    scorer_path = (
        Path(__file__).resolve().parents[3] / "checks/geant4_performance/discrete_forward.py"
    )
    scorer_type = runpy.run_path(str(scorer_path))["DiscreteForward"]
    size, first, seed = 128, 173, 42
    request = {
        "fine_edges_keV": np.linspace(10.0, 60.0, 6),
        "score_floor_keV": 10.0,
        "acceptance": {"half_angle_deg": 90, "min_cosine": 0.0},
        "geometry": {"width_x_mm": 1.0, "z_max_mm": 0.0004},
    }

    class PrimaryScorer(scorer_type):
        def __init__(self):
            super().__init__(request, [], [("C", 0.1)], {"C": _table(1e5)})
            self.primary = {}

        def _add(self, angle, stage, owner, bins, energy, weight=None):
            super()._add(angle, stage, owner, bins, energy, weight)
            fields = np.zeros((2, size, self.edges.size - 1))
            np.add.at(fields[0], (owner, bins), 1)
            np.add.at(fields[1], (owner, bins), energy)
            self.primary[angle, stage] = fields

    config = replace(
        REFERENCE,
        continuation=TransportContinuationConfig(
            rows_per_round=31,
            active_histories=29,
            _photon_tail_rows=512,
            _photon_score_floor_eV=10_000.0,
            _photon_rows_per_history=1,
        ),
    )
    results = []
    for mode in (REFERENCE, config):
        rows = _radiative(
            mode,
            Ne=size,
            seed=seed,
            _electron_start=first,
            keep_segments_on_device=True,
            _complete_hard_photons=False,
        )
        scorer = PrimaryScorer()
        scorer.start(seed)
        scorer.block(rows, first, size)
        results.append(scorer)
    full, direct = results
    assert full.primary[90, "source"][0].sum() > 0
    assert full.primary[90, "escape"][0].sum() > 0
    assert direct.record() == full.record()
    assert direct.primary.keys() == full.primary.keys()
    for key in full.primary:
        np.testing.assert_array_equal(direct.primary[key], full.primary[key])


@pytest.mark.slow
@pytest.mark.skipif(BACKEND.name != "cuda", reason="compact path statistics require NVIDIA CUDA")
@pytest.mark.parametrize(("quantum", "lanes", "shell"), [(1, 7, False), (None, 31, True)])
def test_compact_path_statistics_match_full_rows(quantum, lanes, shell):
    direction = (0.6, 0.0, 0.8)
    kw = dict(
        Ne=43,
        _electron_start=173,
        transport_precision="fp64",
        seed=42,
        keep_segments_on_device=True,
        _complete_hard_photons=False,
        beam_fwhm_mm=0.002,
        crystal_width_mm=0.002,
        crystal_height_mm=0.002,
    )
    transport = partial(_shell, radiative=True) if shell else _radiative
    joined = transport(REFERENCE, **kw)
    full = smooth_path_reference(joined, direction)
    records = []
    compact_config = replace(
        REFERENCE,
        continuation=TransportContinuationConfig(
            rows_per_round=quantum,
            active_histories=lanes,
            on_round=records.append,
            _path_proxy_direction=direction,
        ),
    )
    if quantum == 1:
        with pytest.raises(TransportStepLimitError):
            transport(compact_config, max_steps=1, **kw)
        records.clear()
    compact = transport(compact_config, **kw)
    assert "L_ang" not in compact
    assert compact["_electron_start"] == 173
    assert compact["radiative"] == joined["radiative"]
    assert isinstance(compact["_smooth_path_ang"], cupy.ndarray)
    rows = _host(compact["_physical_rows_by_electron"])
    np.testing.assert_array_equal(rows, full.physical_rows)
    # The GPU dot can contract FMAs. The full-row oracle uses a host dot and
    # the arithmetic is amplified by 1/(1-cos(18 degrees)) before exponentiation.
    np.testing.assert_allclose(
        _host(compact["_smooth_path_ang"]), full.smooth_path_ang, rtol=5e-13, atol=0
    )
    assert np.any(rows == 0) and np.any(rows > 0)
    assert compact["n_missed"] > 0
    for key in (
        "n_backscattered",
        "n_transmitted",
        "n_side_exited",
        "n_cutoff_stopped",
        "n_missed",
    ):
        assert compact[key] == joined[key]
    assert all(r["scratch_bytes"] == 0 and r["retained_rows"] == 0 for r in records)
    assert sum(r["rows"] for r in records) == rows.sum()
    if quantum == 1:
        assert any(r["refilled"] > 0 for r in records)
        assert rows.max() > quantum


@pytest.mark.parametrize("config", [REFERENCE, _continued(7, 37)])
@pytest.mark.parametrize("precision, flag", [("fp64", 1), ("mixed", 2)])
def test_lazy_cutoff_skip_is_bitwise(config, precision, flag, monkeypatch):
    """The CUDA lazy midpoint cutoff (#2123) skips only solves that cannot truncate."""
    from pyrite.montecarlo.transport import _jit_launch

    def run():
        return simulate_trajectories(
            E0_keV=60.0,
            Ne=300,
            thickness_ang=4_000.0,
            composition=[("Si", 0.05)],
            E_cut_keV=10.0,
            seed=42,
            energy_model="midpoint",
            max_dE_frac=0.05,
            stopping_tables=[resolve_catalog_table("silicon").arrays()],
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1_000.0,
            bremslib_tables={"Si": _table(1e5, atomic_number=14)},
            transport_core="cuda",
            transport_precision=precision,
            transport_lut_config=NO_LUT,
            per_electron_config=config,
        )

    flags = []
    bound_args = _jit_launch._cutoff_bound_args

    def recorded(*args):
        result = bound_args(*args)
        flags.append(int(result[0]))
        return result

    monkeypatch.setattr(_jit_launch, "_cutoff_bound_args", recorded)
    lazy = run()
    assert flags and set(flags) == {flag}
    monkeypatch.setattr(
        _jit_launch, "_cutoff_bound_args", lambda *args: (np.int32(0), cupy.zeros(1))
    )
    eager = run()
    assert np.count_nonzero(_host(eager["event_kind"]) == EVENT_CUTOFF) > 0
    _assert_identical(eager, lazy)
