"""Synthetic optical outputs exercise persistence without transport or field solves."""

from dataclasses import asdict

import numpy as np
import pytest

from pyrite._optical_payload import optical_content_sha256
from pyrite._util.hashing import canonical_json_digest
from pyrite.checkpoints import _checkpoint_io as io
from pyrite.checkpoints import _checkpoint_store as store
from pyrite.checkpoints import persistence
from pyrite.config import Cherenkov
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.montecarlo.spectrum.coherent_population import physical_bunch_electrons
from pyrite.montecarlo.trajectories import TrajectoryArtifact
from pyrite.results import slim_results, store_result
from pyrite.results.selection import slim_case_record
from tests.checkpoint.test_recompute import _fake_case
from tests.helpers import fake_out


def _inputs():
    case = _fake_case("film", 230.0)
    case["E_grid_brem"] = (50.0, 500.0, 50.0)
    detector = CalibratedPulseEnergyDetector(
        np.array([1.5, 3.0]), np.array([0.3, 0.6]), 1e12, "synthetic"
    )
    config = Cherenkov.silica(detector=detector, distance_um=2).to_record()
    population = physical_bunch_electrons(case)
    case["cherenkov"] = config
    energy = np.linspace(1.5, 3.0, 33)
    collected = energy * 1e-4
    optical = {
        "digest": config["digest"],
        "energy_eV": energy,
        "cherenkov_internal": np.full_like(energy, 0.005),
        "optical_joint": collected * 2,
        "collected": collected,
        "optical_detected": asdict(detector.predict(energy, collected * population)),
        "electrons_per_pulse": population,
        "downstream_eV_per_primary": float(np.trapezoid(energy * collected * 2, energy)),
        "units": "photons/(incident primary eV)",
        "optical_joint_domain": "downstream hemisphere, infinite-film estimate",
        "n_incident": case["Ne"],
        "extra": "preserved",
    }
    optical["content_sha256"] = optical_content_sha256(optical)
    return case, {**fake_out(case), "optical": optical}


def _records():
    case, output = _inputs()
    results = {}
    store_result(results, case, output)
    return results


def _check(record):
    case, output = _inputs()
    assert record["case"]["cherenkov"] == case["cherenkov"]
    np.testing.assert_equal(record["optical"], output["optical"])


def test_optical_component_and_cas_keep_an_independent_grid(tmp_path):
    records = _records()
    store.save("hopg", tmp_path, records)
    assert (tmp_path / "hopg/optical.h5").is_file()
    assert "optical" not in io.load(str(tmp_path / "hopg/line.h5"))["film"][230.0]
    optical = io.load(str(tmp_path / "hopg/optical.h5"))["film"][230.0]
    assert "E_grid" not in optical
    _check(optical)
    _check(store.load_selected("hopg", tmp_path, {("film", 230.0)})["film"][230.0])
    record = store.load("hopg", tmp_path)["film"][230.0]
    _check(record)
    payload = persistence._cas_payload_from_record(record)
    store.cas_save("hopg", "a" * 64, tmp_path, payload)
    reused = {}
    store_result(reused, record["case"], store.cas_load("hopg", "a" * 64, tmp_path))
    _check(reused["film"][230.0])


def test_slim_keeps_optical_precision_and_refuses_incomplete_transfers():
    records = _records()
    slim = slim_results(records, downcast=True)["film"][230.0]
    _check(slim)
    assert slim["E_grid"].dtype == np.float32
    assert slim["optical"]["energy_eV"].dtype == np.float64
    _check(slim_case_record(slim, material="hopg", label="film"))
    with pytest.raises(ValueError, match="retain optical"):
        slim_results(records, fields=["spec", "E_grid"])


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "unexpected",
        "config",
        "digest",
        "count",
        "grid",
        "shape",
        "negative",
        "nan",
        "reading",
        "detector",
        "voltage",
        "pulse",
        "units",
        "energy",
        "population",
        "unknown_model",
    ],
)
def test_invalid_optical_result_refused_before_mutation(defect):
    case, output = _inputs()
    optical = output["optical"]
    reading = optical["optical_detected"]
    if defect == "missing":
        output.pop("optical")
    elif defect == "unexpected":
        case.pop("cherenkov")
    elif defect == "config":
        case["cherenkov"]["model"] = "other"
    elif defect == "digest":
        optical["digest"] = "c" * 64
    elif defect == "count":
        optical["n_incident"] += 1
    elif defect == "grid":
        optical["energy_eV"][3] += 1e-8
    elif defect == "shape":
        optical["collected"] = np.zeros(32)
    elif defect == "negative":
        optical["optical_joint"][0] = -0.1
    elif defect == "nan":
        optical["cherenkov_internal"][0] = np.nan
    elif defect == "reading":
        reading.pop("absorbed_joule_per_pulse")
    elif defect == "detector":
        reading["response_sha256"] = "b" * 64
    elif defect == "units":
        optical["units"] = "photons per sr"
    elif defect == "energy":
        optical["downstream_eV_per_primary"] *= 2
    elif defect == "population":
        optical["electrons_per_pulse"] *= 2
    elif defect == "pulse":
        reading["absorbed_joule_per_pulse"] *= 2
    elif defect == "unknown_model":
        config = case["cherenkov"]
        config["model"] = "legacy"
        config.pop("digest")
        optical["digest"] = config["digest"] = canonical_json_digest(config)
    elif defect == "voltage":
        reading["reported_voltage_v"] = np.inf
    if defect != "voltage":
        # Check the semantic contract even when the bytes are self-consistent.
        optical["content_sha256"] = optical_content_sha256(optical)
    results = {}
    with pytest.raises(ValueError, match="optical"):
        store_result(results, case, output)
    assert not results


@pytest.mark.parametrize("defect", ["case", "reading", "missing", "finite_value"])
def test_corrupt_or_missing_optical_component_fails_closed(tmp_path, defect):
    store.save("hopg", tmp_path, _records())
    path = tmp_path / "hopg/optical.h5"
    if defect == "missing":
        path.unlink()
    else:
        data = io.load(str(path))
        record = data["film"][230.0]
        if defect == "case":
            record["case"]["seed"] += 1
        elif defect == "finite_value":
            record["optical"]["optical_joint"][0] *= 1.1
        else:
            record["optical"].pop("optical_detected")
        io.dump(data, str(path))
    with pytest.raises(ValueError, match="optical"):
        store.load("hopg", tmp_path)
    with pytest.raises(ValueError, match="optical"):
        store.load_selected("hopg", tmp_path, {("film", 230.0)})


def test_optical_shards_survive_streaming_consolidation(tmp_path):
    records = _records()
    store.save_part("hopg", tmp_path, "film", records["film"])
    _check(store.load_parts("hopg", tmp_path)["film"][230.0])
    store.save_streaming("hopg", tmp_path, store.load_metadata("hopg", tmp_path))
    store.clear_parts("hopg", tmp_path)
    _check(store.load("hopg", tmp_path)["film"][230.0])
    records["film"][230.0].pop("optical")
    with pytest.raises(ValueError, match="optical"):
        store.save_part("hopg", tmp_path, "film", records["film"])
    with pytest.raises(ValueError, match="optical"):
        store.save("hopg", tmp_path, records)
    _check(store.load("hopg", tmp_path)["film"][230.0])


@pytest.mark.parametrize("retain_results", [True, False])
@pytest.mark.parametrize("defect", ["missing", "disabled"])
def test_metadata_resume_needs_the_optical_component(tmp_path, retain_results, defect):
    from pyrite.runs.run import run_sweep

    case, _ = _inputs()
    records = _records()
    identity = {"profile": "full", "parameter_sha256": "a" * 64}
    store.save("hopg", tmp_path, records)
    persistence._manifest_save(str(tmp_path / "hopg"), records, identity)
    if defect == "disabled":
        case.pop("cherenkov")
    else:
        (tmp_path / "hopg/optical.h5").unlink()
    with pytest.raises(ValueError, match="optical"):
        run_sweep(
            [case],
            {},
            checkpoint_dir=tmp_path,
            dataset_identity=identity,
            progress=False,
            metadata_only_complete=True,
            retain_results=retain_results,
        )


def test_optical_and_unselected_cases_can_resume_together(tmp_path, monkeypatch):
    from pyrite.runs.run import run_sweep

    cases = []
    records = {}
    for i in range(8):
        case, output = _inputs()
        case["name"] = f"film-{i}"
        if i % 2:
            case.pop("cherenkov")
            output.pop("optical")
        cases.append(case)
        store_result(records, case, output)
    store.save("hopg", tmp_path, records)
    companion = io.load(str(tmp_path / "hopg/optical.h5"))
    assert list(companion) == [f"film-{i}" for i in range(0, 8, 2)]
    resumed = {}

    def no_work(cases, **kw):
        assert not cases

    monkeypatch.setattr("pyrite.runs.run.run_cases", no_work)
    assert run_sweep(cases, resumed, checkpoint_dir=tmp_path, progress=False)
    for i, case in enumerate(cases):
        record = resumed[case["name"]][230.0]
        if i % 2:
            assert "optical" not in record
        else:
            _check(record)


def test_partial_line_merge_cannot_overwrite_an_unrelated_optical_case():
    from pyrite.results import merge_dataset

    local = _records()
    incoming_case = _fake_case("film", 230.0)
    incoming = {"film": {230.0: {"case": incoming_case, "spec": np.zeros(10)}}}
    with pytest.raises(ValueError, match="optical"):
        merge_dataset(local, incoming, "line")
    np.testing.assert_array_equal(local["film"][230.0]["spec"], 0.1)


@pytest.mark.parametrize("source", ["memory", "components", "shard", "monolith"])
def test_same_name_and_energy_do_not_override_optical_identity(tmp_path, source):
    from pyrite.runs.run import run_sweep

    case, _ = _inputs()
    case["cherenkov"]["distance_um"] = 1.0
    config = case["cherenkov"]
    config.pop("digest")
    config["digest"] = canonical_json_digest(config)
    records = _records()
    checkpoint = tmp_path / "hopg"
    if source == "components":
        store.save("hopg", tmp_path, records)
    elif source == "shard":
        store.save_part("hopg", tmp_path, "film", records["film"])
    elif source == "monolith":
        checkpoint = tmp_path / "hopg.pkl"
        persistence._checkpoint_save(checkpoint, records)
    with pytest.raises(ValueError, match="optical"):
        run_sweep(
            [case],
            records if source == "memory" else {},
            checkpoint_path=checkpoint,
            progress=False,
        )


@pytest.mark.parametrize("field", ["E_grid_line", "E_grid_brem"])
def test_retuned_optical_case_cannot_satisfy_original_request(tmp_path, field):
    from pyrite.runs.run import run_sweep

    case, _ = _inputs()
    results = _records()
    results["film"][230.0]["case"][field] = (100.0, 500.0, 100.0)
    with pytest.raises(ValueError, match="optical checkpoint source"):
        run_sweep([case], results, checkpoint_dir=tmp_path, progress=False)


@pytest.mark.parametrize("defect", ["missing", "digest"])
def test_wrong_optical_cas_blob_cannot_supply_a_result(tmp_path, defect):
    from pyrite.runs.run import run_sweep

    case, output = _inputs()
    if defect == "missing":
        output.pop("optical")
    else:
        output["optical"]["digest"] = "f" * 64
    store.cas_save("hopg", "a" * 64, tmp_path, output)
    results = {}
    with pytest.raises(ValueError, match="optical"):
        run_sweep(
            [case],
            results,
            checkpoint_dir=tmp_path,
            progress=False,
            content_key_fn=lambda c: "a" * 64,
        )
    assert not results


def test_reline_preserves_optical_grid_and_count_and_reseeds_cas(tmp_path, monkeypatch):
    from pyrite._energy_grid_encoding import decode_energy_grid
    from pyrite.checkpoints import recompute

    monkeypatch.setattr(
        "pyrite.montecarlo.runner._cxr_pair_for_case",
        lambda case, grid, **kwargs: (np.ones_like(grid), None, np.zeros_like(grid)),
    )
    monkeypatch.setattr("pyrite.campaign.profiles.case_content_key", lambda case: "d" * 64)
    store.save("hopg", tmp_path, _records())
    path = tmp_path / "hopg"
    recompute.recxr_checkpoint(path, "hopg", from_config=False, line_step_eV=5.0)
    record = store.load("hopg", tmp_path)["film"][230.0]
    _check(record)
    np.testing.assert_array_equal(record["E_grid"], np.arange(100.0, 200.0, 5.0))
    np.testing.assert_array_equal(
        decode_energy_grid(record["case"]["E_grid_line"]), record["E_grid"]
    )
    blob = store.cas_load("hopg", "d" * 64, tmp_path)
    np.testing.assert_equal(blob["optical"], record["optical"])
    with pytest.raises(ValueError, match="optical"):
        recompute.recxr_checkpoint(path, "hopg", from_config=False, cxr_ne=20)
    _check(store.load("hopg", tmp_path)["film"][230.0])


def _artifact(tmp_path, case):
    path = tmp_path / "track.h5"
    path.write_bytes(b"fixture")
    return TrajectoryArtifact(
        case=case,
        path=path,
        schema_version=2,
        attrs={"segment_count": 1},
        provenance={},
        settings={},
        transport={},
        units={},
    )


@pytest.mark.parametrize("field", ["seed", "E_grid_line", "E_grid_brem"])
def test_replay_refuses_a_different_optical_checkpoint_source(tmp_path, field):
    from pyrite.checkpoints import trajectory_scoring as scoring

    case, _ = _inputs()
    store.save("hopg", tmp_path, _records())
    artifact = _artifact(tmp_path, case)
    plan = scoring.StemPlan("hopg", {"parameter_sha256": "a" * 64}, [artifact])
    assert scoring.score_stem(plan, tmp_path, max_segments=1).kept == 1
    case[field] = case["seed"] + 1 if field == "seed" else (100.0, 500.0, 100.0)
    with pytest.raises(scoring.TrajectoryArtifactError, match="optical"):
        scoring.score_stem(plan, tmp_path, max_segments=1)


def test_replayed_optical_export_checks_the_source_and_keeps_detector(tmp_path, monkeypatch):
    import json
    from dataclasses import replace
    from types import SimpleNamespace

    from pyrite.api import source_content_key_fn
    from pyrite.checkpoints import trajectory_scoring as scoring

    case, output = _inputs()
    artifact = _artifact(tmp_path, case)
    target = tmp_path / "result.npz"
    result = SimpleNamespace(
        cxr=SimpleNamespace(incoherent=None, coherent=None),
        brem=None,
        characteristic=None,
        transition=None,
        channeling=None,
        provenance={"identity_digest": source_content_key_fn()(case)},
        optical=output["optical"],
    )
    monkeypatch.setattr(
        "pyrite.campaign.trajectory_io.load_trajectories",
        lambda *a, **k: SimpleNamespace(case=case, _stored_fingerprint=None, _brem_source="mc"),
    )
    monkeypatch.setattr("pyrite.scoring._score_recorded", lambda *a, **k: result)
    assert scoring.score_saved(artifact, target, max_segments=1).written
    with np.load(target) as data:
        metadata = json.loads(str(data["metadata"]))
        assert metadata["case"]["cherenkov"] == case["cherenkov"]
        assert metadata["optical"]["optical_detected"] == output["optical"]["optical_detected"]
        assert metadata["optical"]["n_incident"] == case["Ne"]
        assert metadata["case"]["Ne"] == case["Ne"]
        assert metadata["case"]["bunch_charge_pc"] == case.get("bunch_charge_pc", 1.0)
        assert metadata["case"]["rep_rate_hz"] == case.get("rep_rate_hz")
        np.testing.assert_array_equal(data["optical_energy_eV"], output["optical"]["energy_eV"])
        for key in ("optical_joint", "cherenkov_internal", "collected"):
            np.testing.assert_array_equal(data[key], output["optical"][key])
            assert metadata["units"][key] == "photons / incident primary / eV"
    assert not scoring.score_saved(artifact, target, max_segments=1).written
    with np.load(target) as data:
        arrays = dict(data)
    disabled = replace(artifact, case={key: v for key, v in case.items() if key != "cherenkov"})
    with pytest.raises(scoring.TrajectoryArtifactError, match="optical"):
        scoring.score_saved(disabled, target, max_segments=1)
    for damaged in (
        {**metadata, "identity_digest": "0" * 64},
        {**metadata, "case": {**metadata["case"], "E0_keV": 175.0}},
        {**metadata, "case": {**metadata["case"], "name": "another"}},
    ):
        np.savez(target, **{**arrays, "metadata": np.array(json.dumps(damaged))})
        with pytest.raises(scoring.TrajectoryArtifactError, match="optical"):
            scoring.score_saved(artifact, target, max_segments=1)
    np.savez(target, **arrays, transition_density=output["spec"])
    with pytest.raises(scoring.TrajectoryArtifactError, match="standalone transition"):
        scoring.score_saved(artifact, target, max_segments=1)
    np.savez(target, **arrays)
    artifact.path.write_bytes(b"different track")
    with pytest.raises(scoring.TrajectoryArtifactError, match="optical"):
        scoring.score_saved(artifact, target, max_segments=1)


@pytest.mark.parametrize("defect", ["selected", "component", "both", "line", "continuum"])
def test_optical_ownership_survives_results_cas_and_checkpoints(tmp_path, defect):
    case, raw = _inputs()
    saved = _records()
    record = saved["film"][230.0]
    for payload, settings in ((raw, case), (record, record["case"])):
        if defect in ("selected", "both"):
            settings["transition_radiation"] = {"model": "planar-stack"}
        if defect in ("component", "both"):
            payload["spec_transition"] = np.ones_like(payload["spec"])
        if defect in ("line", "continuum"):
            grid = payload["E_grid" if defect == "line" else "E_grid_brem"]
            grid[0] = 3.0  # Even a shared band endpoint is ambiguous.
    results = {}
    for operation in (
        lambda: store_result(results, case, raw),
        lambda: persistence._cas_payload_from_record(record),
        lambda: store.save("hopg", tmp_path, saved),
    ):
        with pytest.raises(ValueError, match="optical_joint"):
            operation()
    assert results == {}
    assert not (tmp_path / "hopg").exists()


def test_injected_transition_companion_is_rejected_after_join(tmp_path):
    records = _records()
    store.save("hopg", tmp_path, records)
    record = records["film"][230.0]
    record["spec_transition"] = np.ones_like(record["spec"])
    transition = store._component_store(records, "transition")
    io.dump(transition, str(tmp_path / "hopg/transition.h5"))
    with pytest.raises(ValueError, match="already includes"):
        store.load("hopg", tmp_path)
    with pytest.raises(ValueError, match="already includes"):
        store.load_selected("hopg", tmp_path, {("film", 230.0)})


@pytest.mark.parametrize("sidecar", ["cases.json", "meta.json"])
def test_optical_repair_rejects_mismatched_campaign_identity(tmp_path, sidecar):
    import json

    from pyrite.checkpoints.recompute_defaults import dataset_context

    parameters = {"source_content_keys": ["a" * 64]}
    identity = dict(
        material="sio2", variant="cherenkov", parameter_sha256=canonical_json_digest(parameters)
    )
    meta = {"dataset_identity": dict(identity, resolved_parameters=parameters)}
    cases = dict(identity, schema="cxr.case-manifest.v1")
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    context = dataset_context(tmp_path, require_identity=True)
    assert context.identified and not context.use_profile_defaults(True)
    changed = json.loads((tmp_path / sidecar).read_text())
    changed.get("dataset_identity", changed)["parameter_sha256"] = "b" * 64
    (tmp_path / sidecar).write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="optical"):
        dataset_context(tmp_path, require_identity=True)


@pytest.mark.parametrize("sidecar", [True, False])
def test_profile_cannot_replace_a_missing_optical_campaign_identity(tmp_path, sidecar):
    import json

    from pyrite.checkpoints.recompute_defaults import dataset_context, optical_repair_key

    path = tmp_path / ("alias" if sidecar else "sio2@cherenkov-0123456789ab")
    path.mkdir()
    if sidecar:
        cases = dict(schema="cxr.case-manifest.v1", material="sio2", variant="cherenkov")
        (path / "cases.json").write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="missing optical"):
        dataset_context(path, catalog_profile="standard", require_identity=True)
    with pytest.raises(ValueError, match="missing optical"):
        optical_repair_key(path, _records(), {"brem_step_eV": 100.0})


@pytest.mark.parametrize("field", ["E_grid", "E_grid_brem"])
def test_optical_repair_checks_materialized_grids(tmp_path, monkeypatch, field):
    import json

    from pyrite.checkpoints.recompute_defaults import optical_repair_key

    parameters = {"source_content_keys": ["a" * 64, "b" * 64]}
    identity = dict(
        material="sio2",
        variant="cherenkov",
        resolved_parameters=parameters,
        parameter_sha256=canonical_json_digest(parameters),
    )
    (tmp_path / "meta.json").write_text(json.dumps({"dataset_identity": identity}))
    # A one-energy replay has no cases.json and only a subset of the pinned keys.
    monkeypatch.setattr("pyrite.api.source_content_key_fn", lambda: lambda case: "b" * 64)
    results = _records()
    key = optical_repair_key(tmp_path, results, {})
    record = results["film"][230.0]
    assert key(record["case"]) == "b" * 64
    record[field][0] += 1.0
    with pytest.raises(ValueError, match="grid"):
        optical_repair_key(tmp_path, results, {})


def test_optical_repairs_refuse_overlap_before_any_scoring():
    from pyrite.checkpoints._repair_planning import _BremRequest, _plan_brem, _plan_cxr

    records = _records()
    request = _BremRequest(None, None, None, None, np.array([2.0, 3.0]), False)
    with pytest.raises(ValueError, match="disjoint"):
        _plan_brem(records, request, False)
    with pytest.raises(ValueError, match="disjoint"):
        _plan_cxr(records, None, False, True, None, False, 0.5, False, 2.0, 3.0)
    with pytest.raises(ValueError, match="disjoint"):
        _plan_cxr(records, None, False, True, None, False, 4.0, False, 4.0, 16.0)
    _check(records["film"][230.0])


@pytest.mark.parametrize("dataset", ["line", "brem"])
@pytest.mark.parametrize("force", [True, False])
def test_optical_merge_rejects_conflicting_arrays_before_mutation(dataset, force):
    from pyrite.results import merge_dataset

    local = {} if force else _records()
    incoming = _records()
    record = incoming["film"][230.0]
    if dataset == "line":
        record["spec_transition"] = np.ones_like(record["spec"])
    else:
        record["E_grid_brem"][0] = 3.0
    with pytest.raises(ValueError, match="optical_joint"):
        merge_dataset(local, incoming, dataset, force=force)
    if force:
        assert not local
    else:
        np.testing.assert_equal(local, _records())
