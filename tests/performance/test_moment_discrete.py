"""Fixed-population discrete moment qualification keeps statistical and input gates."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

CHECKS = Path(__file__).parents[2] / "checks/equal_precision"
POLICY = CHECKS / "moment-discrete-978.json"


@pytest.fixture
def diagnostic(monkeypatch):
    monkeypatch.syspath_prepend(str(CHECKS))
    return runpy.run_path(str(CHECKS / "qualify_moment_discrete.py"))


def test_zero_sparse_and_dense_count_discordance(diagnostic):
    endpoint = diagnostic["endpoint"]
    reference = np.ones(20_000)
    candidate = reference.copy()
    options = dict(cap=2, minimum=1, relative=True, margin=0.01, alpha=0.01, comparisons=96)
    same = endpoint(reference, candidate, **options)
    assert same["status"] == "passed"
    assert same["nonzero_pairs"] == 0
    assert same["difference_ci"][1] > 0
    candidate[0] = 2
    sparse = endpoint(reference, candidate, **options)
    assert sparse["status"] == "passed"
    assert sparse["nonzero_pairs"] == 1
    assert sparse["difference_ci"][1] > same["difference_ci"][1]
    dense = endpoint(reference, np.full(reference.size, 2), **options)
    assert dense["status"] == "failed"
    assert dense["nonzero_pairs"] == reference.size


def test_zero_count_with_no_reference_events_remains_unresolved(diagnostic):
    result = diagnostic["endpoint"](
        np.zeros(6144),
        np.zeros(6144),
        cap=100,
        minimum=1,
        relative=True,
        margin=0.01,
        alpha=0.01,
        comparisons=96,
    )
    assert result["status"] == "unresolved"
    assert result["reference_mean_ci"][0] == 0
    assert result["zero_discordance_histories_at_observed_inner_margin"] is None


def test_binary_margin_is_inclusive(diagnostic):
    reference = np.zeros(6000)
    options = dict(cap=1, minimum=1, relative=False, alpha=0.01, comparisons=96)
    edge = diagnostic["endpoint"](reference, reference, margin=0.002, **options)
    assert edge["status"] == "passed"
    margin = edge["difference_ci"][1]
    assert (
        diagnostic["endpoint"](reference, reference, margin=margin, **options)["status"] == "passed"
    )
    smaller = np.nextafter(margin, 0.0)
    assert (
        diagnostic["endpoint"](reference, reference, margin=smaller, **options)["status"]
        == "unresolved"
    )
    assert (
        diagnostic["endpoint"](reference, 1 - reference, margin=0.002, **options)["status"]
        == "failed"
    )


def test_admitted_support(diagnostic):
    support = diagnostic["score_support"]
    case = dict(energy_keV=300, cutoff_eV=10_000)
    assert support(case, "hard_count") == (30, 1)
    endpoint = diagnostic["endpoint"]
    options = dict(cap=30, minimum=1, relative=True, margin=0.01, alpha=0.01, comparisons=96)
    with pytest.raises(ValueError, match="integer scores"):
        endpoint(np.zeros(2), np.full(2, 1.5), **options)
    with pytest.raises(ValueError, match="known support violated"):
        endpoint(np.ones(2), np.full(2, 31), **options)


def test_missing_groups_retain_full_family_budget(diagnostic, tmp_path):
    result = diagnostic["qualify"](
        {"per-electron": tmp_path, "cuda": tmp_path}, json.loads(POLICY.read_bytes()), "a", "b"
    )
    checks = [check for group in result["results"] for check in group["checks"].values()]
    assert result["comparisons"] == len(checks) == 96
    assert {check["status"] for check in checks} == {"unresolved"}
    assert {check["paired_histories_available"] for check in checks} == {0}


def test_cuda_raw_score_digest_and_coupling_are_checked(diagnostic, tmp_path):
    from analyze_moment_transport import METRICS
    from paired_equivalence import coupling_record

    scores = {key: np.zeros(2) for key in METRICS}
    case = {"cutoff_eV": 1000}
    seed = 97821
    coupling = coupling_record(seed, 2)
    for variant in ("exact", "table"):
        path = tmp_path / f"{variant}.npz"
        np.savez(path, **scores)
        record = {
            "schema": "radiative-moment-transport-diagnostic-v1",
            "scene": {"id": "si"},
            "core": "cuda",
            "cutoff_eV": 1000,
            "seed": seed,
            "histories": 2,
            "moment_variant": variant,
            "moment_results": [],
            "primary_coupling": coupling,
            "raw_scores_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tables": {},
            "qualification_978": {"job_id": "1"},
        }
        path.with_suffix(".json").write_text(json.dumps(record))
    load, match = diagnostic["load"], diagnostic["matched_groups"]
    groups, _ = match(load(tmp_path, "cuda"), "si", case, "table", [seed], ["hard_count"], 2)
    assert len(groups) == 1
    record["primary_coupling"] = coupling | {"ordered_primary_range": [1, 3]}
    path.with_suffix(".json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="coupling provenance mismatch"):
        match(load(tmp_path, "cuda"), "si", case, "table", [seed], ["hard_count"], 2)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="score digest mismatch"):
        load(tmp_path, "cuda")


@pytest.mark.parametrize(("variant", "rtol"), [("table", 2e-4), ("refined", 1e-4)])
def test_benchmark_preparation_uses_the_audited_variant(diagnostic, monkeypatch, variant, rtol):
    from types import SimpleNamespace

    from benchmark_moment_production import install_preparation

    from pyrite.montecarlo.transport import radiative_moment_transport as transport
    from pyrite.montecarlo.transport.radiative_moments import MomentPolicy

    def prepare(*args, policy, **kwargs):
        return SimpleNamespace(
            digest="prepared",
            identity_json=json.dumps({"rtol": policy.rtol}),
            max_error_fraction=[0.1],
            energy_eV=[np.ones(2)],
        )

    monkeypatch.setattr(transport, "prepare_radiative_moments", prepare)
    audit = []
    install_preparation(variant, audit)
    transport.prepare_radiative_moments(policy=MomentPolicy(), source_admission="exact-reference")
    assert audit[0]["identity"]["rtol"] == rtol
