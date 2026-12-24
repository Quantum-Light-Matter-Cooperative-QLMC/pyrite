"""Checks for the #1660 forward spectral design and known-photon tallies."""

import json
import math
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from pyrite._util.hashing import canonical_json_digest
from pyrite.perf.benchmark_matrix import (
    SPECTRAL_MATRIX_SCHEMA,
    load_spectral_manifest,
    validate_spectral_amendment,
)
from pyrite.perf.comparison import (
    resolve_spectral_request,
    spectral_bin_indices,
    spectral_bin_sums,
)

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "checks/equal_precision/build_matrix.py"
MANIFEST = ROOT / "checks/geant4_performance/forward-spectral-v1.json"
SI = "spectral-v1-silicon-300kev-tr0.3-0deg"


@pytest.fixture(scope="module")
def contract():
    return json.loads(MANIFEST.read_text())


def test_manifest_rebuilds_byte_for_byte_and_keeps_legacy_separate(tmp_path, contract):
    output = tmp_path / "forward.json"
    subprocess.run(
        [sys.executable, str(BUILDER), "--forward-spectral", "--output", str(output)],
        check=True,
    )
    assert output.read_bytes() == MANIFEST.read_bytes()
    assert contract["schema"] == SPECTRAL_MATRIX_SCHEMA
    assert len(contract["cases"]) == 32
    assert len({case["id"] for case in contract["cases"]}) == 32
    assert {case["energy_keV"] for case in contract["cases"]} == {
        30,
        50,
        100,
        300,
        1000,
        3000,
        5000,
        10000,
    }
    w = next(case for case in contract["cases"] if case["material"] == "tungsten")
    assert w["density_g_cm3"] == 19.261064912240354
    assert contract["legacy"]["w_density_g_cm3"] == 19.3
    legacy = json.loads((ROOT / "checks/equal_precision/matrix.json").read_text())
    assert legacy["n_cases"] == 44
    with pytest.raises(ValueError, match="schema"):
        resolve_spectral_request(legacy, SI, "A", "ss")


def test_common_geometry_and_request_controls(contract):
    nominal = resolve_spectral_request(contract, SI, "D", "ss")
    wider = resolve_spectral_request(contract, SI, "D", "mixed-msc", width_mm=40)
    assert nominal["geometry"]["width_x_mm"] == 10
    assert wider["geometry"]["width_y_mm"] == 40
    assert wider["elastic"]["pyrite_mixed_max_step_um"] == pytest.approx(
        wider["scene"]["thickness_um"] / 10
    )
    assert nominal["geometry"]["z_max_mm"] == pytest.approx(0.3 * 0.1054 / 2.3291534103942357 * 10)
    assert nominal["geometry"]["z_max_mm"] == wider["geometry"]["z_max_mm"]
    assert nominal["acceptance"]["solid_angle_sr"] == pytest.approx(math.pi * (2 - math.sqrt(3)))
    assert nominal["engines"]["geant4"]["gamma_production_threshold_keV"] == 1
    assert nominal["engines"]["pyrite"]["hard_soft_separator_keV"] == 1
    assert nominal["physics"]["electron_tracking_cutoff_keV"] == 10
    assert nominal["request_sha256"] != wider["request_sha256"]
    for requested in [
        {"width_mm": 11},
        {"half_angle_deg": 60},
        {"score_floor_keV": 2},
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            resolve_spectral_request(contract, SI, "D", "ss", **requested)
    with pytest.raises(ValueError, match="unsupported"):
        resolve_spectral_request(contract, SI, "E", "ss")


def test_bin_ties_floor_exact_zeros_and_actual_energy(contract):
    request = resolve_spectral_request(contract, SI, "D", "ss", score_floor_keV=10)
    edges = np.asarray(request["fine_edges_keV"])
    assert edges.shape == (257,)
    assert edges[64] == 10
    energies = [0.5, 1, np.nextafter(10.0, 0.0), 10, edges[65], edges[-1]]
    np.testing.assert_array_equal(
        spectral_bin_indices(request, energies), [-1, -1, -1, 64, 65, 255]
    )
    with pytest.raises(ValueError, match="endpoint"):
        spectral_bin_indices(request, [np.nextafter(edges[-1], np.inf)])
    cut = request["acceptance"]["min_cosine"]
    counts, energy_sums = spectral_bin_sums(
        request, energies, [1, 1, 1, cut, np.nextafter(cut, 0.0), 1]
    )
    assert np.all(counts[:64] == 0)
    assert np.all(energy_sums[:64] == 0)
    assert counts.sum() == 2
    assert energy_sums.sum() == 310
    assert counts[65] == energy_sums[65] == 0
    counts32, energy32 = spectral_bin_sums(
        request, energies, [1, 1, 1, cut, np.nextafter(cut, 0.0), 1], bins=32
    )
    np.testing.assert_array_equal(counts32, counts.reshape(32, 8).sum(axis=1))
    np.testing.assert_array_equal(energy32, energy_sums.reshape(32, 8).sum(axis=1))


def test_pilot_amendment_preserves_candidate_ids(contract):
    candidate = {
        "id": "",
        "disposition": "unresolved",
        "reason": "awaiting matched pilot evidence",
    }
    amendment = {
        "schema": "pyrite.forward-spectral.pilot-amendment.v1",
        "contract_sha256": canonical_json_digest(contract),
        "candidates": [{**candidate, "id": case["id"]} for case in contract["cases"]],
    }
    validate_spectral_amendment(contract, amendment)
    amendment["candidates"][0]["disposition"] = "suitable"
    with pytest.raises(ValueError, match="missing pilot evidence"):
        validate_spectral_amendment(contract, amendment)
    amendment["candidates"].pop()
    with pytest.raises(ValueError, match="dropped"):
        validate_spectral_amendment(contract, amendment)


@pytest.mark.parametrize("version", ["v1", "2bs"])
def test_recorded_pilot_amendment_pins_evidence_to_frozen_candidates(version):
    design = MANIFEST if version == "v1" else MANIFEST.with_name("forward-spectral-2bs.json")
    contract = load_spectral_manifest(design)
    amendment_path = MANIFEST.with_name(f"forward-spectral-pilot-amendment-{version}.json")
    amendment = json.loads(amendment_path.read_text())
    validate_spectral_amendment(contract, amendment)
    assert amendment["suitability"] == contract["pilot"]["suitability"]
    assert amendment["status"] == "provisional"
    assert amendment["submission_ready"] is False
    evidence_by_digest = {
        canonical_json_digest(record): record["case"] for record in amendment["evidence"].values()
    }
    assert [row["id"] for row in amendment["candidates"]] == [
        case["id"] for case in contract["cases"]
    ]
    for row in amendment["candidates"]:
        expected = (
            "over-budget"
            if version == "v1" and row["id"] == "spectral-v1-tungsten-300kev-tr0.1-0deg"
            else "unresolved"
        )
        assert row["disposition"] == expected
        for digest in row.get("evidence_sha256", []):
            assert evidence_by_digest[digest] == row["id"]
    assert {
        digest for row in amendment["candidates"] for digest in row.get("evidence_sha256", [])
    } == evidence_by_digest.keys()


def test_hemisphere_and_weighted_pairing_use_the_same_photon_energies(contract):
    creation = resolve_spectral_request(contract, SI, "C", "mixed-msc", half_angle_deg=90)
    escape = resolve_spectral_request(contract, SI, "D", "mixed-msc", half_angle_deg=90)
    energies = [4, 20, 80]
    cosines = [0, 0.5, np.nextafter(0.0, -1.0)]
    source_count, source_energy = spectral_bin_sums(creation, energies, cosines, bins=64)
    escape_count, escape_energy = spectral_bin_sums(
        escape, energies, cosines, weights=[1, 0.25, 0], bins=64
    )
    assert creation["acceptance"]["solid_angle_sr"] == 2 * math.pi
    assert np.all(escape_count <= source_count)
    assert np.all(escape_energy <= source_energy)
    assert source_count.sum() == 2
    assert source_energy.sum() == 24
    assert escape_count.sum() == 1.25
    assert escape_energy.sum() == 9
    for empty in spectral_bin_sums(escape, [], []):
        np.testing.assert_array_equal(empty, np.zeros(256))


def test_recorded_table_audit_matches_frozen_contract(contract):
    audit = json.loads(
        (MANIFEST.parent / "forward-spectral-pyrite-table-audit-v1.json").read_text()
    )
    assert audit["contract_sha256"] == canonical_json_digest(contract)
    assert audit["electron_range_keV"] == [10, 10000]
    assert audit["runtime_admission"] == "unmeasured"
    assert audit["status"] == "nominal-table-coverage-verified"
    assert set(audit["materials"]) == {"silicon", "tungsten"}
    for material in audit["materials"].values():
        assert material["elsepa"]["join_eV"] == [1000000.0, 1250000.0]
        assert material["epdl"]["tested_band_eV"] == [1000, 10000000]
        assert material["radiative_moments"]["max_held_out_error_fraction"] <= 1


def test_frozen_inference_request_matches_the_common_contract(contract):
    amendment_path = MANIFEST.parent / "forward-spectral-pilot-amendment-v1.json"
    amendment = json.loads(amendment_path.read_text())
    handoff = amendment["inference_handoff"]
    raw = (MANIFEST.parent / handoff["request_file"]).read_bytes()
    request = json.loads(raw)

    assert request == resolve_spectral_request(
        contract,
        "spectral-v1-tungsten-300kev-tr0.1-0deg",
        "D",
        "ss",
        half_angle_deg=30,
        width_mm=10,
        score_floor_keV=10,
    )
    assert request["request_sha256"] == handoff["request_sha256"]
    assert request["request_sha256"] == (
        "1f5d5b063ca25b03648a9e7a72da98f0760eceb4abefd96da68ed4ca58758b4e"
    )
    assert handoff["status"] == "frozen-for-pilot-and-profiling"
    assert handoff["confirmation_ready"] is False
    evidence = amendment["evidence"][handoff["evidence"]]
    assert evidence["request_sha256"] == request["request_sha256"]
    assert sha256(raw).hexdigest() == evidence["request_file_sha256"]
    assert evidence["case"] == request["scene"]["id"]


def test_2bs_anchor_matches_pinned_base_amendment(tmp_path):
    amendment = MANIFEST.with_name("forward-spectral-2bs.json")
    manifest = load_spectral_manifest(amendment)
    anchor = json.loads(MANIFEST.with_name("forward-spectral-w300-d-ss-2bs.json").read_text())
    assert anchor == resolve_spectral_request(
        manifest,
        "spectral-v1-tungsten-300kev-tr0.1-0deg",
        "D",
        "ss",
        half_angle_deg=30,
        width_mm=10,
        score_floor_keV=10,
    )
    assert anchor["engines"]["geant4"]["brem_angular"] == "2bs"
    (tmp_path / amendment.name).write_bytes(amendment.read_bytes())
    base = json.loads(MANIFEST.read_text())
    base["engines"]["geant4"]["em_table_bins_per_decade"] += 1
    (tmp_path / MANIFEST.name).write_text(json.dumps(base))
    with pytest.raises(ValueError, match="base contract digest"):
        load_spectral_manifest(tmp_path / amendment.name)


def test_six_scene_profiles_retain_failed_attempts_and_2bs_populations():
    import csv
    from collections import Counter

    design = load_spectral_manifest(MANIFEST.with_name("forward-spectral-2bs.json"))
    with MANIFEST.with_name("forward-profiles-2bs.csv").open() as source:
        rows = list(csv.DictReader(source))
    completed = [row for row in rows if row["status"] == "profiling-only"]
    failed = [row for row in rows if row["status"] == "failed-cuda-headers"]
    assert len(rows) == 54 and len(completed) == 36 and len(failed) == 18
    assert len({row["population_sha256"] for row in completed}) == 36
    assert all(not row["warm_s"] and not row["n"] for row in failed)
    assert Counter(row["population_sha256"] for row in failed) == Counter(
        row["population_sha256"] for row in completed if row["arm"] == "pyrite"
    )
    expected = set()
    for material in ("silicon", "tungsten"):
        for energy in (300, 1000, 10000):
            request = resolve_spectral_request(
                design,
                f"spectral-v1-{material}-{energy}kev-tr0.1-0deg",
                "D",
                "ss",
                width_mm=10,
                half_angle_deg=30,
                score_floor_keV=10,
            )
            expected.update(
                (request["request_sha256"], arm, repeat)
                for arm in ("geant4", "pyrite")
                for repeat in ("r0", "r1", "r2")
            )
    assert {(row["request_sha256"], row["arm"], row["repeat"]) for row in completed} == expected


def test_profile_review_rejects_an_unpinned_archive(tmp_path):
    (tmp_path / "SHA256SUMS.all").write_text("")
    result = subprocess.run(
        [
            sys.executable,
            MANIFEST.with_name("review_forward_profiles.py"),
            tmp_path,
            tmp_path / "review",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode and "original six-scene archive" in result.stderr
    assert not (tmp_path / "review").exists()
