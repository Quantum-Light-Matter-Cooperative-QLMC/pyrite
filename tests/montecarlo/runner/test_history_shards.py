"""History shards join to the single fixed-count run bit for bit (#1387).

Each shard transports its electron range in isolation and crosses a process
boundary as a pickle; the join must equal ``run_case`` on the per-electron
core exactly, for several shard counts including a non-divisor of N. Seeds
are fixed by the sweep; every comparison is exact.
"""

import pickle

import numpy as np
import pytest

from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE as B
from pyrite.montecarlo.realization import TransportRealization, bind_realization
from pyrite.montecarlo.runner.block_transport import ShardJoin
from pyrite.montecarlo.runner.history_shards import (
    refuse_unshardable,
    run_case_from_shards,
    shard_ranges,
    transport_history_shard,
)
from pyrite.montecarlo.runner.scheduling import _UNTIMED_OUTPUT_KEYS


def _case():
    # Default shell + coupled radiative modes, spot, spread and bunch: both
    # population-wide host steps run; brem is a prefix of the transport.
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0, energy_spread_frac=1e-3, bunch_length_fs=5.0),
        tilt_deg=30.0,
        n_electrons=13,
        n_electrons_brem=7,
    )
    return build_cases(sweep)[0]


def _assert_identical(got, ref, path=""):
    assert set(got) == set(ref), path
    for key, value in ref.items():
        where = f"{path}.{key}"
        if where in {".line_grid_diagnostic.cache", ".line_grid_resolved.cache"}:
            # Cache warmth is operational telemetry, not a scientific result.
            assert got[key] in {"hit", "miss"}
            continue
        if isinstance(value, dict):
            _assert_identical(got[key], value, where)
        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, err_msg=where)
        elif isinstance(value, int | float | str | bool):
            assert got[key] == value, where


@pytest.fixture(scope="module")
def case_and_reference():
    case = bind_realization(_case(), TransportRealization())
    ref = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        ref.pop(key, None)
    segs = runner._transport_case(case, transport_core="per-electron")["segs"]
    return case, ref, segs


@pytest.mark.parametrize(("shard_electrons", "block_electrons"), [(5, None), (4, 3), (13, 6)])
def test_sharded_run_equals_one_fixed_n_run(case_and_reference, shard_electrons, block_electrons):
    """K = 3, 4 and 1 shards over N = 13 (5 and 4 do not divide it)."""
    case, ref, segs = case_and_reference
    ranges = shard_ranges(case, shard_electrons)
    assert ranges[-1][1] == 13
    # Reverse order: no shard depends on another having run first.
    published = {
        span: pickle.dumps(
            transport_history_shard(case, *span, block_electrons=block_electrons),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        for span in reversed(ranges)
    }
    shards = [pickle.loads(published[span]) for span in ranges]
    # Rows, bunch timing and completed hard-photon vectors, then the spectra.
    joined = runner._transport_case(
        case, transport_core="per-electron", block_electrons=ShardJoin(tuple(shards))
    )
    _assert_identical(joined["segs"], segs)
    _assert_identical(run_case_from_shards(case, shards), ref)


def test_shard_rows_are_the_matching_slice(case_and_reference):
    case, _, _ = case_and_reference
    whole = transport_history_shard(case, 0, 13)
    part = transport_history_shard(case, 5, 9)
    rows = (whole["electron_id"] >= 5) & (whole["electron_id"] < 9)
    np.testing.assert_array_equal(part["L_ang"], whole["L_ang"][rows])
    np.testing.assert_array_equal(part["electron_id"], whole["electron_id"][rows])
    assert part["Ne"] == 4
    assert part["hard_radiative_direction"] is None  # completed once, at the join


@pytest.mark.slow
@pytest.mark.parametrize("scenario", ["spread", "twiss", "compound", "layers"])
def test_thread_shards_match_serial_rows_and_spectra(scenario, monkeypatch):
    """Check entry states, layer tables, the joined bunch and the final spectra (#2005)."""
    from dataclasses import replace

    from pyrite.campaign.longitudinal import LongitudinalDistribution
    from pyrite.detectors import EnergyBins
    from pyrite.geometry import Layer, Slab, Stack
    from pyrite.montecarlo.bunch_front import BunchFrontTilt
    from pyrite.montecarlo.runner.host_parallel import run_case_parallel
    from pyrite.montecarlo.transverse import TransverseDistribution

    beam = BeamSpec.isotropic(None, energy_keV=30.0)
    target = Slab("hopg", 1000.0, tilt_deg=30.0, width=None, height=None)
    if scenario == "spread":
        beam = BeamSpec(
            energy_keV=30.0,
            energy_spread_frac=0.002,
            transverse_fwhm_y_mm=0.3,
            bunch_length_fs=5.0,
            long_shape="uniform",
        )
    elif scenario == "twiss":
        beam = BeamSpec.with_transverse(
            TransverseDistribution(
                normalized_emittance_x_mm_mrad=1.0, beta_twiss_x_m=0.5, alpha_twiss_x=-0.8
            ),
            energy_keV=30.0,
            longitudinal=LongitudinalDistribution("gaussian", 5.0),
        )
    elif scenario == "compound":
        target = Slab("hbn", 1000.0, tilt_deg=30.0, width=None, height=None)
        beam = BeamSpec(energy_keV=30.0, bunch_front_tilt=BunchFrontTilt(10.0))
    else:
        target = Stack((Layer("hopg", 500.0), Layer("silicon", 500.0)), 30.0, footprint=None)
        beam = replace(beam, long_offsets_fs=tuple(float(i) for i in range(13)))
    sweep = Sweep(
        target=target,
        beam=beam,
        energy_bins=EnergyBins(
            cxr=np.linspace(1000.0, 20000.0, 100), brem=np.arange(1000.0, 30000.0, 1000.0)
        ),
        n_families=2,
    )
    # Exercise tails of both kinds, with a non-default common table floor.
    counts = (7, 13) if scenario == "twiss" else (13, 7)
    case = replace(build_cases(sweep, *counts)[0], E_cut_lines_keV=4.0, E_cut_brem_keV=1.5)
    case = bind_realization(case, TransportRealization())
    transport = runner._transport_case
    reference_rows = transport(case, transport_core="per-electron")["segs"]
    reference = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        reference.pop(key, None)

    checked_join = False

    def checked(*args, **kwargs):
        nonlocal checked_join
        result = transport(*args, **kwargs)
        if isinstance(kwargs.get("block_electrons"), ShardJoin):
            _assert_identical(result["segs"], reference_rows)
            checked_join = True
        return result

    monkeypatch.setattr(runner, "_transport_case", checked)
    output, record = run_case_parallel(
        case, transport_core="per-electron", workers=2, worker_bytes=1 << 30, route="thread"
    )
    assert checked_join
    assert record["route"] == "thread" and record["shards"] > 2
    _assert_identical(output, reference)


def test_join_refuses_an_incomplete_shard_set(case_and_reference):
    case, _, _ = case_and_reference
    shard = transport_history_shard(case, 0, 5)
    with pytest.raises(ValueError, match="5 electrons; the case has 13"):
        run_case_from_shards(case, [shard])


def test_lockstep_partition_and_rejected_boundaries(monkeypatch):
    from dataclasses import replace

    case = replace(_case(), Ne=3 * B + 7)
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    assert refuse_unshardable(case, "auto") == "lockstep"
    assert shard_ranges(case, 2 * B + 1, transport_core="auto") == [(0, 2 * B), (2 * B, 3 * B + 7)]
    with pytest.raises(ValueError, match="lockstep"):
        shard_ranges(case, B - 1, transport_core="lockstep")
    for start, stop in ((1, B), (B, 2 * B - 1)):
        with pytest.raises(ValueError, match="align"):
            transport_history_shard(case, start, stop, transport_core="lockstep")


@pytest.mark.slow
def test_lockstep_history_shards_preserve_all_columns(monkeypatch):
    """Nontrivial beam, bunch, hard events and a partial block at the end."""
    from dataclasses import replace

    monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "512")
    case = replace(_case(), Ne=2 * B + 11, Ne_brem=B + 7, thickness_ang=350.0)
    ref = runner._transport_case(case, transport_core="lockstep")
    for width in (B, 2 * B):
        ranges = shard_ranges(case, width, transport_core="lockstep")
        pieces = {
            span: transport_history_shard(case, *span, transport_core="lockstep")
            for span in reversed(ranges)
        }
        joined = runner._transport_case(
            case,
            transport_core="lockstep",
            block_electrons=ShardJoin(tuple(pieces[span] for span in ranges)),
        )
        _assert_identical(joined["segs"], ref["segs"])


def test_unsupported_cores_and_cases_fail_early(monkeypatch):
    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    case = _case()
    with pytest.raises(ValueError, match="cuda"):
        refuse_unshardable(case, "cuda")
    with pytest.raises(ValueError, match="adaptive"):
        refuse_unshardable({**case, "adaptive_precision": {}})
    with pytest.raises(ValueError, match="cascades"):
        refuse_unshardable({**case, "secondary_threshold_eV": 1e3})
    with pytest.raises(ValueError, match="detector-cone splitting"):
        refuse_unshardable({**case, "cone_split": {}})
    with pytest.raises(ValueError, match="within N"):
        transport_history_shard(case, 10, 14)


def test_marker_isolates_grid_cache_without_changing_per_electron_numbers(case_and_reference):
    from pyrite._backend import BACKEND

    if BACKEND.name != "cpu":
        pytest.skip("an unmarked case scores on the session's device backend")
    case, reference, _ = case_and_reference
    ordinary = dict(case)
    ordinary.pop("transport_realization")
    plain = runner.run_case(ordinary, transport_core="per-electron")
    assert (
        plain["line_grid_diagnostic"]["cache_key"] != reference["line_grid_diagnostic"]["cache_key"]
    )
    for key in ("spec", "brem", "E_grid", "E_grid_brem", "brem_wide"):
        np.testing.assert_array_equal(plain[key], reference[key], err_msg=key)


def test_marked_case_honors_auto_env_and_pool_default(case_and_reference, monkeypatch):
    from pyrite.montecarlo.runner.scheduling import _pool_worker

    case, reference, _ = case_and_reference
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "auto")
    np.testing.assert_array_equal(runner.run_case(case)["spec"], reference["spec"])
    # A pool's injected lockstep default is not an inherited user pin.
    monkeypatch.setattr(runner, "_WORKER_INHERITED_CORE", "")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    worker = _pool_worker(case, transport=False)
    np.testing.assert_array_equal(worker(case)["spec"], reference["spec"])
    assert runner.env_value("PYRITE_MC_TRANSPORT_CORE") == "lockstep"


def test_device_scored_join_refuses_a_cpu_process(monkeypatch):
    from pyrite.montecarlo.runner.chunking import _RESOURCE_POLICY

    monkeypatch.setattr(_RESOURCE_POLICY, "gpu", False)
    case = bind_realization(_case(), TransportRealization(scoring="gpu"))
    shards = [transport_history_shard(case, *span) for span in shard_ranges(case, 7)]
    with pytest.raises(ValueError, match="scoring='gpu' needs a GPU process"):
        run_case_from_shards(case, shards)


@pytest.mark.hardware
@pytest.mark.slow
@pytest.mark.parametrize("shard_electrons", [5, 4])
def test_device_scored_join_equals_the_device_scored_single_run(shard_electrons):
    """#1387: CPU transport shards + a GPU-scored join = the marked GPU-scored run.

    Shards cross a pickle boundary, as from CPU workers. Exact on the same
    device; CPU-scored marked results are pinned by the tests above.
    """
    from pyrite._backend import BACKEND

    if BACKEND.name != "cuda":
        pytest.skip("requires CUDA backend")
    case = bind_realization(_case(), TransportRealization(scoring="gpu"))
    ref = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        ref.pop(key, None)
    shards = [
        pickle.loads(pickle.dumps(transport_history_shard(case, *span)))
        for span in shard_ranges(case, shard_electrons)
    ]
    got = run_case_from_shards(case, shards)
    _assert_identical(_host(got), _host(ref))
    cpu = runner.run_case(
        bind_realization(_case(), TransportRealization()), transport_core="per-electron"
    )
    # Sanity only: the device realization is the same physics through FP32 line
    # kernels, 1.6e-4 of peak on the RTX 5080 (King 15416); not an exactness claim.
    assert (
        np.abs(np.asarray(_host(ref)["spec"]) - cpu["spec"]).max()
        <= 1e-3 * np.abs(cpu["spec"]).max()
    )


def _host(value):
    from pyrite._backend import BACKEND

    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    return BACKEND.to_cpu(value) if BACKEND.is_array(value) else value
