"""Adaptive policy lowering, stable identity, and realized provenance (#361)."""

import json
import pickle
from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite._cxr_grid_policy import CxrYieldStatisticsWarning
from pyrite._sampling import adaptive_sampling
from pyrite.campaign.profiles import case_content_key, dataset_identity
from pyrite.campaign.sweep import BeamSpec, build_cases
from pyrite.campaign.sweep import Sweep as LegacySweep
from pyrite.checkpoints import _checkpoint_io, _checkpoint_store
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics
from pyrite.montecarlo import Case, runner
from pyrite.montecarlo.runner.adaptive import without_wall_clock
from pyrite.results import Settings, store_result


@pytest.fixture
def scene():
    return pr.Scene(
        pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "hopg", thickness_ang=1e4, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)
        ),
        pr.Detector(),
        physics=pr.Physics(bremsstrahlung_model="eedl", radiative_model="uncoupled"),
    )


@pytest.fixture
def precision():
    return pr.config.AdaptiveSampling(
        0.1,
        40,
        60,
        observables=("cxr", "brem"),
        brem_target_rse=0.1,
        brem_min_histories=40,
        brem_max_histories=60,
    )


@pytest.fixture
def numerics(precision):
    return _bounded_numerics(adaptive_sampling(precision))


def _bounded_numerics(sampling):
    # These tests own adaptive scheduling/provenance, not production reflection
    # selection or grid convergence. Keep real scoring on a bounded fixed set.
    return pr.Numerics(
        sampling=sampling,
        radiation=RadiationNumerics(
            cxr_reflections=pr.config.CxrReflections(n_families=2),
            energy_bins=pr.detectors.EnergyBins(
                cxr=np.arange(500.0, 8000.0, 100.0), brem=np.arange(500.0, 30000.0, 500.0)
            ),
        ),
        execution=KernelTuning(transport_core="per-electron"),
    )


def test_precision_roundtrips_json_and_process_pickle(precision):
    assert (
        pr.config.AdaptiveSampling.from_dict(json.loads(json.dumps(precision.to_dict())))
        == precision
    )
    assert pickle.loads(pickle.dumps(precision)) == precision
    assert "realized_electrons" not in precision.to_dict()


def test_precision_freezes_caller_owned_sequences():
    observables = ["cxr"]
    band = [1000.0, 3000.0]
    precision = pr.config.AdaptiveSampling(0.1, 40, 60, observables=observables, band_eV=band)
    observables.append("brem")
    band[1] = 5000.0
    assert precision.observables == ("cxr",)
    assert precision.band_eV == (1000.0, 3000.0)


def test_numerics_requires_typed_precision():
    with pytest.raises(TypeError, match="sampling must be"):
        pr.Numerics(sampling={"target_rse": 0.1})
    with pytest.raises(ValueError, match="per-electron or CUDA"):
        pr.Numerics(
            sampling=pr.config.AdaptiveSampling(0.1, 40, 60),
            execution=KernelTuning(transport_core="lockstep"),
        )


@pytest.mark.parametrize("invalid", [True, 1.5, "123"])
def test_numerics_rejects_noninteger_seeds(invalid):
    with pytest.raises(ValueError, match="seed must be an integer"):
        pr.Numerics(seed=invalid)


def test_seed_override_preserves_default_and_sweep_independence(scene):
    baseline = api.build_case(scene, pr.Numerics())
    seeded = api.build_case(scene, pr.Numerics(seed=123))
    assert baseline.seed == 1
    assert seeded.seed == 123
    assert case_content_key(baseline) != case_content_key(seeded)
    points = pr.Sweep(scene, {"beam.energy_keV": (20.0, 30.0)}).cases(pr.Numerics(seed=123))
    assert [case.seed for case in points] == [123, 124]


def test_lowering_uses_policy_maximum(scene, numerics):
    first = api.build_case(scene, numerics)
    assert first.Ne == first.Ne_brem == numerics.sampling.max_histories
    assert first.adaptive_precision == numerics.sampling.to_dict()
    assert pickle.loads(pickle.dumps(first)).to_dict().keys() == first.to_dict().keys()
    assert Case(**first.to_dict()).adaptive_precision == first.adaptive_precision


def test_fixed_n_identity_matches_the_pre_precision_baseline(identity_pin):
    sweep = LegacySweep(
        material="hopg", beam=BeamSpec(energy_keV=30), thickness_ang=1e4, tilt_deg=30
    )
    # Re-pinned for the deliberate CBS v4 (#513) and line-kinematics v5 (#439)
    # identity generations, then the corrected-stopping v2 marker (1f22f89c), then
    # #278's automatic continuum grid (``continuum_grid_model`` joins the identity),
    # then #1166's diffracted-brem marker, then #1191's v8 node-support escape marker,
    # then #1201's v9 edge-geometric line-table escape marker, then #642's default
    # shell soft-loss straggling (straggling=False reproduces the prior pins). The
    # case key then moved with #1243's measured default line bandwidth (its policy
    # payload); the dataset identity, which hashes no case policy, did not.
    # #1301 adds the fiber-texture domain to hopg's dataset crystallography.
    # #1305: fp64-segment-sum-v1 brem markers.
    # #1429: cpu-fused-f64-v1 BremsLib marker.
    # #1633: cuda-fused-algebra-v1 BremsLib marker.
    # #1634: cuda-fp32-shallow-escape-v1 BremsLib marker (FP32 shallow escape).
    # #1891: gpu-compound-shared-escape-v1 BremsLib marker (shared compound escape).
    # #1890: gpu-prepared-slope-v1 BremsLib marker (prepared slope coefficients).
    identity = dataset_identity("hopg", Settings(), sweep, bremsstrahlung_model="eedl")
    identity_pin("dataset/hopg/30keV-fixed-n-eedl/parameter_sha256", identity["parameter_sha256"])
    case = build_cases(
        sweep,
        n_electrons=60,
        n_electrons_brem=60,
        bremsstrahlung_model="eedl",
        radiative_model="uncoupled",
    )[0]
    assert "adaptive_precision" not in case
    identity_pin("case/hopg/30keV-fixed-n-eedl/case_content_key", case_content_key(case))


def test_adaptive_dataset_identity_hashes_policy_not_unused_fixed_counts(scene, precision):
    sweep = LegacySweep(
        material="hopg", beam=scene.beam, target=scene.target, detector=scene.detector
    )
    settings = Settings(precision=precision)
    first = dataset_identity("hopg", settings, sweep, bremsstrahlung_model="eedl")
    other = dataset_identity(
        "hopg",
        replace(settings, n_electrons=7, n_electrons_brem=3),
        sweep,
        bremsstrahlung_model="eedl",
    )
    changed = dataset_identity(
        "hopg",
        replace(settings, precision=replace(precision, target_rse=0.2)),
        sweep,
        bremsstrahlung_model="eedl",
    )
    assert first["parameter_sha256"] == other["parameter_sha256"]
    assert first["parameter_sha256"] != changed["parameter_sha256"]
    assert first["resolved_parameters"]["adaptive_precision"] == json.loads(
        json.dumps(precision.to_dict())
    )


@pytest.fixture
def adaptive_output(scene, numerics):
    case = api.build_case(scene, numerics)
    with pytest.warns(CxrYieldStatisticsWarning, match="stopped at Ne=60, Ne_brem=60"):
        output = runner.run_case(case, transport_core="per-electron")
    return case, output


@pytest.mark.slow
def test_public_runner_equals_fixed_n_and_records_statistics(adaptive_output):
    case, output = adaptive_output
    statistics = output["adaptive_sampling"]
    assert statistics["statistics_limited"]
    assert statistics["realized_electrons"] == statistics["realized_electrons_brem"] == 60
    assert statistics["precision"] == case.adaptive_precision
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    reference = runner.run_case(fixed, transport_core="per-electron")
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid"):
        np.testing.assert_array_equal(output[key], reference[key])


def test_split_transport_spectrum_path_retains_provenance(scene, numerics):
    case = api.build_case(scene, numerics)
    with pytest.warns(CxrYieldStatisticsWarning):
        transport = runner._transport_case(case, transport_core="per-electron")
    output = runner._spectrum_case(case, transport)
    assert output["adaptive_sampling"]["realized_electrons"] == transport["Ne_lines"]
    assert case.Ne == numerics.sampling.max_histories


@pytest.mark.parametrize("split", [False, True])
def test_early_stop_preserves_requested_case_and_matches_realized_fixed_n(scene, split):
    precision = pr.config.AdaptiveSampling(
        1.0,
        40,
        200,
        observables=("cxr", "brem"),
        brem_target_rse=1.0,
        brem_min_histories=40,
        brem_max_histories=200,
        max_history_share=1.0,
        min_effective_histories=0.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    case = api.build_case(scene, _bounded_numerics(adaptive_sampling(precision)))
    key = case_content_key(case)
    if split:
        output = runner._spectrum_case(
            case, runner._transport_case(case, transport_core="per-electron")
        )
    else:
        output = runner.run_case(case, transport_core="per-electron")
    n = output["adaptive_sampling"]["realized_electrons"]
    assert n == 40 < case.Ne == 200
    assert case_content_key(case) == key
    fixed = {k: v for k, v in case.items() if k != "adaptive_precision"}
    fixed.update(Ne=n, Ne_brem=n)
    reference = runner.run_case(fixed, transport_core="per-electron")
    for field in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid"):
        np.testing.assert_array_equal(output[field], reference[field])


def test_public_batch_means_survive_checkpoint_storage(scene, numerics, tmp_path):
    numerics = replace(
        numerics, sampling=replace(numerics.sampling, batch_means_band_eV=(1000.0, 3000.0))
    )
    case = api.build_case(scene, numerics)
    with pytest.warns(CxrYieldStatisticsWarning):
        output = runner.run_case(case, transport_core="per-electron")
    results = {}
    store_result(results, case, output)
    _checkpoint_store.save("batch", tmp_path, results)
    record = _checkpoint_store.load("batch", tmp_path)[case.name][case.E0_keV]
    batch = record["adaptive_sampling"]["batch_means"]
    assert batch["n_batches"] == 20
    for component in ("spec", "brem_wide"):
        np.testing.assert_array_equal(
            batch[component]["standard_error"],
            output["adaptive_sampling"]["batch_means"][component]["standard_error"],
        )


def test_simulate_carries_requested_identity_and_realized_provenance(scene, numerics):
    with pytest.warns(CxrYieldStatisticsWarning):
        result = pr.simulate(
            scene.beam, scene.target, scene.detector, physics=scene.physics, numerics=numerics
        )
    sampling = result.provenance["adaptive_sampling"]
    assert sampling["mode"] == "adaptive" and sampling["realized_electrons"] == 60
    assert result.provenance["identity_digest"] == case_content_key(
        result.case, xsgen_tables=result.provenance["xsgen_tables"]
    )
    assert result.case.Ne == numerics.sampling.max_histories


@pytest.mark.slow
def test_checkpoint_components_and_cas_roundtrip_realized_provenance(tmp_path, adaptive_output):
    case, output = adaptive_output
    results = {}
    store_result(results, case, output)
    _checkpoint_store.save("adaptive", tmp_path, results)
    restored = _checkpoint_store.load("adaptive", tmp_path)[case.name][case.E0_keV]
    assert restored["adaptive_sampling"] == output["adaptive_sampling"]
    for component in _checkpoint_store.COMPONENTS:
        artifact = _checkpoint_store.component_path("adaptive", component, tmp_path)
        if component in _checkpoint_store.OPTIONAL_COMPONENTS:
            # Channeling-off adaptive checkpoints retain the three-file layout.
            assert not artifact.exists()
            continue
        record = _checkpoint_io.load(str(artifact))[case.name][case.E0_keV]
        assert record["adaptive_sampling"] == output["adaptive_sampling"]
        assert record["case"]["adaptive_precision"] == case.adaptive_precision
    key = case_content_key(case)
    _checkpoint_store.cas_save("hopg", key, tmp_path, output)
    assert (
        _checkpoint_store.cas_load("hopg", key, tmp_path)["adaptive_sampling"]
        == output["adaptive_sampling"]
    )


def test_adaptive_policy_survives_configured_case_lowering(scene, precision):
    legacy = LegacySweep(
        material="hopg", beam=scene.beam, target=scene.target, detector=scene.detector
    )
    cases = api.build_configured_cases(legacy, Settings(precision=precision))
    assert cases[0]["adaptive_precision"] == precision.to_dict()


def test_public_sweep_retains_policy_for_every_case(scene, numerics):
    sweep = pr.Sweep(scene, {"beam.energy_keV": [20.0, 30.0]})
    assert all(
        case["adaptive_precision"] == numerics.sampling.to_dict() for case in sweep.cases(numerics)
    )


def test_unsupported_routes_fail_before_transport(scene, numerics, monkeypatch):
    case = api.build_case(scene, numerics)
    monkeypatch.setattr(
        runner, "_transport_case", lambda *_a, **_kw: pytest.fail("transport started")
    )
    with pytest.raises(ValueError, match="observation directions"):
        runner.run_case(case, observation_directions=np.array([[0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match="observation directions"):
        runner.run_case_directions(case, [[0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="coherent"):
        api.build_case(
            replace(scene, physics=replace(scene.physics, emission="coherent")), numerics
        )


def test_adaptive_case_rejects_count_mismatch(scene, numerics):
    case = api.build_case(scene, numerics)
    with pytest.raises(ValueError, match=r"precision\.max_histories"):
        replace(case, Ne=40)


def test_pre_precision_case_pickle_state_keeps_manual_controls(scene):
    # Fixed families keep the trailing measured-selection field empty, so the
    # prefix below models a pre-precision state (fiber HOPG selects, #1301).
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=8, brem_histories=4),
        radiation=RadiationNumerics(cxr_reflections=pr.config.CxrReflections(n_families=2)),
    )
    case = api.build_case(scene, numerics)
    case = replace(case, E_cut_lines_keV=7.0, E_cut_brem_keV=2.0, brem_step_eV=100.0)
    # Frozen/slotted dataclasses pickle a positional list of field values.
    # Precision was appended after all existing fields, so old state is a prefix.
    old_state = case.__getstate__()[:-1]
    restored = Case.__new__(Case)
    restored.__setstate__(old_state)
    assert "adaptive_precision" not in restored
    assert restored.E_cut_lines_keV == 7.0
    assert restored.E_cut_brem_keV == 2.0
    assert restored.brem_step_eV == 100.0
    assert case_content_key(restored) == case_content_key(case)


@pytest.mark.parametrize(
    "route,value",
    [
        ("gdf_source", {}),
        ("groove_spacing_ang", 100.0),
    ],
)
def test_unsupported_block_routes_are_rejected_at_case_boundary(scene, numerics, route, value):
    case = api.build_case(scene, numerics)
    with pytest.raises(ValueError, match=route):
        replace(case, **{route: value})


def test_physical_detector_is_rejected_at_lowering(scene, numerics):
    detector = pr.detectors.PlanarDetector(
        pr.detectors.PlanarPose((0.0, 0.0, 50.0)), size_mm=(1.0, 1.0)
    )
    with pytest.raises(ValueError, match="physical detectors"):
        api.build_case(replace(scene, detector=detector), numerics)


@pytest.mark.slow
def test_mixed_cpu_pool_preserves_fixed_case_and_adaptive_provenance(scene, monkeypatch):
    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    precision = pr.config.AdaptiveSampling(
        1.0,
        40,
        200,
        max_history_share=1.0,
        min_effective_histories=0.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    adaptive = api.build_case(scene, _bounded_numerics(adaptive_sampling(precision)))
    fixed = api.build_case(
        scene, _bounded_numerics(FixedSampling(cxr_histories=8, brem_histories=4))
    )
    expected_fixed = runner.run_cases([fixed], max_workers=1, progress=False, engine="cpu")[0]
    expected_adaptive = runner.run_case(adaptive, transport_core="per-electron")
    outputs = runner.run_cases([adaptive, fixed], max_workers=1, progress=False, engine="cpu")
    assert without_wall_clock(outputs[0]["adaptive_sampling"]) == without_wall_clock(
        expected_adaptive["adaptive_sampling"]
    )
    assert "adaptive_sampling" not in outputs[1]
    for field in ("spec", "spec_characteristic", "brem", "brem_wide"):
        # Parent/worker BLAS reductions may differ by a few ulps, and the
        # windowed node reduction's far tail (#1191) chunks by thread count, so
        # low tail bins carry peak-scale rounding. The adaptive/fixed comparison
        # within one process is exact above.
        expected = expected_adaptive[field]
        np.testing.assert_allclose(
            outputs[0][field], expected, rtol=2e-14, atol=1e-14 * np.abs(expected).max()
        )
        np.testing.assert_array_equal(outputs[1][field], expected_fixed[field])


@pytest.mark.parametrize("inherited", ["auto", "per-electron", "lockstep"])
def test_adaptive_worker_only_overrides_automatic_pool_pin(monkeypatch, inherited):
    from pyrite._util.env import env_value
    from pyrite.montecarlo.realization import effective_core_pin
    from pyrite.montecarlo.runner.adaptive import _adaptive_worker_call

    monkeypatch.setattr(runner, "_WORKER_INHERITED_CORE", inherited)
    pinned = "lockstep" if inherited == "auto" else inherited
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", pinned)

    def observe(_case):
        # The override is context-local: the process environment never changes.
        return effective_core_pin(), env_value("PYRITE_MC_TRANSPORT_CORE")

    core, env_inside = _adaptive_worker_call(observe, {})
    assert core == ("per-electron" if inherited == "auto" else inherited)
    assert env_inside == pinned
    assert effective_core_pin() == pinned


def test_adaptive_worker_pin_is_isolated_between_threads(monkeypatch):
    """Concurrent cases see their own core; neither restores over the other (#1423)."""
    import threading

    from pyrite._util.env import env_value
    from pyrite.montecarlo.realization import effective_core_pin
    from pyrite.montecarlo.runner.adaptive import _adaptive_worker_call

    monkeypatch.setattr(runner, "_WORKER_INHERITED_CORE", "")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    both_inside = threading.Barrier(2, timeout=30)
    seen = {}

    def adaptive(_case):
        both_inside.wait()  # the other thread's case is live now
        seen["adaptive"] = effective_core_pin()
        both_inside.wait()

    def fixed():
        both_inside.wait()
        seen["fixed"] = effective_core_pin()
        both_inside.wait()

    thread = threading.Thread(target=fixed)
    thread.start()
    _adaptive_worker_call(adaptive, {})
    thread.join(30)
    assert seen == {"adaptive": "per-electron", "fixed": "lockstep"}
    assert env_value("PYRITE_MC_TRANSPORT_CORE") == "lockstep"


def test_precision_cannot_cross_with_electron_count_sweep(scene, precision):
    sweep = LegacySweep(
        material="hopg",
        beam=scene.beam,
        target=scene.target,
        detector=scene.detector,
        n_electrons=[40, 60],
    )
    with pytest.raises(ValueError, match="electron-count sweep grids"):
        build_cases(sweep, precision=precision)


def test_precision_accepts_a_bare_observable_name():
    """A single name is one observable, not its characters (``tuple("cxr")``)."""
    precision = pr.config.AdaptiveSampling(
        target_rse=0.1,
        min_histories=10,
        max_histories=20,
        observables="brem",
    )
    assert precision.observables == ("brem",)


def test_precision_min_histories_defaults_to_100_within_the_maximum():
    """An omitted minimum is 100 histories, capped at the maximum (#1253)."""
    precision = pr.config.AdaptiveSampling(target_rse=0.1, max_histories=60)
    assert precision.min_histories == 60
    assert pr.config.AdaptiveSampling(target_rse=0.1, max_histories=600).min_histories == 100
    assert pr.config.AdaptiveSampling.from_dict(precision.to_dict()) == precision


def test_precision_requires_only_target_and_maximum():
    with pytest.raises(TypeError, match="requires max_histories"):
        pr.config.AdaptiveSampling(target_rse=0.1)


def test_stored_chunk_hint_loads_and_stays_out_of_identity():
    """Stored ``block_electrons`` (before 0.38.0) never changed decisions (#1253)."""
    from pyrite._precision import identity_policy

    plain = pr.config.AdaptiveSampling(target_rse=0.1, max_histories=60)
    stored = {**plain.to_dict(), "block_electrons": 20}
    assert pr.config.AdaptiveSampling.from_dict(stored) == plain
    assert "block_electrons" not in plain.to_dict()
    assert identity_policy(stored) == plain.to_dict()


def test_stored_stability_blocks_loads_as_stability_checks():
    policy = pr.config.AdaptiveSampling(target_rse=0.1, max_histories=60, stability_checks=2)
    stored = {**policy.to_dict(), "stability_blocks": 1}
    del stored["stability_checks"]
    assert pr.config.AdaptiveSampling.from_dict(stored).stability_checks == 1


def _arrays(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _arrays(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _arrays(item, f"{path}[{index}]")
    elif isinstance(value, np.ndarray) and value.size:
        yield path, value


@pytest.mark.filterwarnings("ignore::pyrite._cxr_grid_policy.CxrYieldStatisticsWarning")
@pytest.mark.parametrize("sampling", ["adaptive", "fixed"])
def test_cases_on_threads_match_serial_and_own_their_arrays(scene, numerics, sampling):
    """Seeds are schedule-independent and outputs alias nothing (#1423).

    Two threads run three seeds submitted in reverse order: each output equals
    the serial one bit for bit (adaptive: with the same realized history
    count), and no output array shares memory with another case's output or
    with any case.
    """
    from concurrent.futures import ThreadPoolExecutor

    if sampling == "fixed":
        numerics = _bounded_numerics(FixedSampling(cxr_histories=60, brem_histories=60))
    base = api.build_case(scene, numerics)
    cases = {seed: replace(base, seed=seed) for seed in (1, 2, 3)}

    def run(case):
        return runner.run_case(case, transport_core="per-electron")

    serial = {seed: run(case) for seed, case in cases.items()}
    with ThreadPoolExecutor(2) as pool:
        futures = {seed: pool.submit(run, cases[seed]) for seed in reversed(cases)}
        threaded = {seed: future.result() for seed, future in futures.items()}

    for seed, output in threaded.items():
        if sampling == "adaptive":
            realized = output["adaptive_sampling"]["realized_electrons"]
            assert realized == serial[seed]["adaptive_sampling"]["realized_electrons"]
        expected = dict(_arrays(serial[seed]))
        got = dict(_arrays(output))
        assert got.keys() == expected.keys() and got
        for path, array in got.items():
            np.testing.assert_array_equal(array, expected[path], err_msg=f"seed {seed} {path}")
    assert len({serial[1]["spec"].tobytes(), serial[2]["spec"].tobytes()}) == 2

    outputs = [list(_arrays(o)) for o in threaded.values()]
    inputs = [a for case in cases.values() for _, a in _arrays(dict(case))]
    for i, mine in enumerate(outputs):
        others = [a for j, o in enumerate(outputs) if j != i for _, a in o] + inputs
        for path, array in mine:
            assert not any(np.shares_memory(array, other) for other in others), path
