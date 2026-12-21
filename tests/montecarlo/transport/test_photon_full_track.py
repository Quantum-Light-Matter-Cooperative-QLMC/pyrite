"""Pin the external photon comparison, including its unresolved W discrepancy.

Most tests replay independent history blocks. Two slow tests rerun the CPU
photon tracker against the Livermore GaAs and xraylib W references.
"""

import gzip
import hashlib
import importlib.util
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3] / "checks" / "photon_full_track"


@pytest.fixture(scope="module")
def comparison():
    spec = importlib.util.spec_from_file_location("cases", BENCH / "cases.py")
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    with patch.dict(sys.modules, {"cases": cases}):
        return runpy.run_path(str(BENCH / "compare.py"))


def test_fraction_keeps_paired_block_covariance(comparison):
    # A fixed R/T in every history block has zero ratio SE, even when
    # numerator and denominator individually have substantial scatter.
    entry = {"total": [[4], [8], [12]], "redist": [[1], [2], [3]]}
    mean, se = comparison["_fraction"](entry, [1, 1, 1], 0, 1, np.array([0, 1]))
    assert mean == 0.25
    assert se == 0


def test_net_line_keeps_side_window_covariance(comparison):
    # Each block has peak - left - right = 2; independent window errors
    # would give a spurious positive uncertainty.
    entry = {"total": [[1, 4, 1], [2, 6, 2], [3, 8, 3]]}
    assert comparison["_line"](entry, "total", [1, 1, 1], np.array([0, 1, 3, 4]), 1, 3) == (
        2,
        0,
    )


def test_committed_reduction_checksums():
    manifest = json.loads((BENCH / "provenance.json").read_text())
    assert len(manifest["committed_reduction_sha256"]) == 16
    for path, digest in manifest["committed_reduction_sha256"].items():
        assert hashlib.sha256((BENCH / path).read_bytes()).hexdigest() == digest


def test_missing_case_cannot_pass(comparison, monkeypatch, tmp_path):
    monkeypatch.setitem(comparison["main"].__globals__, "HERE", tmp_path)
    with pytest.raises(FileNotFoundError):
        comparison["main"]([])


@pytest.fixture(scope="module")
def macros():
    cases = ModuleType("cases")
    cases.__dict__.update(runpy.run_path(str(BENCH / "cases.py")))
    with patch.dict(sys.modules, {"cases": cases}):
        return runpy.run_path(str(BENCH / "make_macros.py"))


def test_complete_cascade_changes_only_atomic_settings_and_output_name(macros):
    original = macros["macro"]("w_0p3mev", 0)
    matched = macros["macro"]("w_0p3mev", 0, complete_cascade=True)
    restored = matched.replace("/process/em/auger true\n", "/process/em/auger false\n")
    restored = restored.replace("/process/em/deexcitationIgnoreCut true\n", "")
    restored = restored.replace("w_0p3mev_s00_cascade", "w_0p3mev_s00")
    assert restored == original
    assert "/testem/stack/killSecondaries 3\n" in matched
    assert "/random/setSeeds 34100 5\n" in matched


def test_cascade_logs_require_completed_histories_and_settings(comparison, tmp_path):
    path = tmp_path / "cascade.log.gz"
    header = "Auger electron cascade enabled 1\n### === Ignore cuts flag: 1\n"
    with gzip.open(path, "wt") as stream:
        stream.write(header)
    verify = comparison["verify_cascade_logs"]
    with pytest.raises(ValueError, match="completed"):
        verify("w_0p3mev", [path], 100)
    with gzip.open(path, "at") as stream:
        stream.write(" The run was 100 e- of 300 keV through 100 um of Tungsten\n")
    verify("w_0p3mev", [path], 100)
    with pytest.raises(ValueError, match="primary count"):
        verify("w_0p3mev", [path], 200)
    with pytest.raises(ValueError, match="nonduplicate"):
        verify("w_0p3mev", [path, path], 100)
    with gzip.open(path, "wt") as stream:
        stream.write(header.replace("Ignore cuts flag: 1", "Ignore cuts flag: 0"))
        stream.write(" The run was 100 e- of 300 keV through 100 um of Tungsten\n")
    with pytest.raises(ValueError, match="not enabled"):
        verify("w_0p3mev", [path], 100)


def test_cascade_comparison_cannot_pass_without_historical_gate_coverage(comparison, tmp_path):
    record = comparison["load_record"](BENCH / "reference" / "w_0p3mev.json")
    path, output = tmp_path / "reference.json", tmp_path / "report.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="verified complete-cascade"):
        comparison["main"](["compare-cascade", "w_0p3mev", str(path)])
    record["relaxation"] = "complete-cascade"
    for entry in record["apertures"].values():
        for label in ("total", "direct", "redist"):
            entry[label] = np.zeros_like(entry[label]).tolist()
    path.write_text(json.dumps(record))
    assert comparison["main"](["compare-cascade", "w_0p3mev", str(path), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["scope"] == "w_0p3mev"
    assert report["gated_count"] == 0
    assert report["missing_gates"]


def test_compaction_preserves_window_block_samples(comparison):
    edges = comparison["edges_eV"](0.3)
    rng = np.random.default_rng(341)
    entry = {
        label: rng.random((4, len(edges) - 1)).tolist() for label in ("total", "direct", "redist")
    }
    record = {"case": "w_0p3mev", "edges_eV": edges.tolist(), "apertures": {"R": entry}}
    compact = comparison["compact_record"](record)["apertures"]["R"]
    for lo, hi in compact["windows_eV"]:
        for label in ("total", "direct", "redist"):
            np.testing.assert_array_equal(
                comparison["_counts"](compact, label, lo, hi, edges),
                comparison["_counts"](entry, label, lo, hi, edges),
            )


def test_incident_gamma_direct_classification(comparison, tmp_path):
    path = tmp_path / "gamma.log.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("GAM 0 20000 1 0 0 1 0 0 primary 1\n")
        stream.write("GAM 1 8200 -1 0 0 -1 0 0 phot 1\n")
        stream.write("GAM 2 19000 -1 0 0 -1 0 0 primary 0\n")
    rows = comparison["_parse"]([path], 0.1, 100, source_creator="primary")
    np.testing.assert_array_equal(rows[-1], [True, False, False])
    # The full-track electron-source convention remains unchanged.
    assert not comparison["_parse"]([path], 0.1, 100)[-1].any()


@pytest.fixture(scope="module")
def diagnostic(comparison):
    cases, reducer = ModuleType("cases"), ModuleType("compare")
    cases.__dict__.update(runpy.run_path(str(BENCH / "cases.py")))
    reducer.__dict__.update(comparison)
    with patch.dict(sys.modules, {"cases": cases, "compare": reducer}):
        return runpy.run_path(str(BENCH / "monoenergetic.py"))


def test_matched_photon_tally_keeps_zero_histories(diagnostic):
    # Two photons from one incident history must stay correlated; 99 blocks
    # with no detections still contribute to the mean and standard error.
    record = diagnostic["tally"](
        np.array([0, 0]),
        np.array([8200, 8200]),
        np.zeros((2, 3)),
        np.tile([0, 0, -1], (2, 1)),
        np.array([False, False]),
        100,
        creator=np.array(["phot", "phot"]),
    )
    mean, se = diagnostic["summarize"](record)["R"]["creator:phot"]["La"]
    assert mean == pytest.approx(0.02)
    assert se == pytest.approx(0.02)
    assert np.asarray(record["apertures"]["R"]["redist"]).sum() == 2
    assert np.asarray(record["apertures"]["T"]["total"]).sum() == 0
    with pytest.raises(ValueError, match="event id"):
        diagnostic["tally"](
            np.array([-1]),
            np.array([8200]),
            np.zeros((1, 3)),
            np.array([[0, 0, -1]]),
            np.array([False]),
            100,
        )


def test_matched_photon_reduction_rejects_incomplete_or_wrong_run(diagnostic, tmp_path):
    path = tmp_path / "run.log.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("GAM 0 20000 1 0 0 1 0 0 primary 1\n")
    with pytest.raises(ValueError, match="completed"):
        diagnostic["verify_geant4_run"](path, 20, 100)
    with gzip.open(path, "at") as stream:
        stream.write(" The run was 100 gamma of 20 keV through 100 um of Tungsten\n")
    diagnostic["verify_geant4_run"](path, 20, 100)
    with pytest.raises(ValueError, match="does not match"):
        diagnostic["verify_geant4_run"](path, 12, 100)
    with pytest.raises(ValueError, match="does not match"):
        diagnostic["verify_geant4_run"](path, 20, 1000)


@pytest.mark.parametrize("energy", [12, 20, 30])
def test_matched_photon_evidence_preserves_history_blocks(diagnostic, energy):
    directory = BENCH / "monoenergetic-results"
    manifest = json.loads((directory / "provenance.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert len(manifest["committed_reduction_sha256"]) == 12
    assert manifest["ledger_status"] == "discrepancy"
    for setting in ("auger-off", "auger-cut", "cascade", "pyrite"):
        name = f"w_{energy}kev_{setting}"
        data = (directory / f"{name}.json.gz").read_bytes()
        assert (
            hashlib.sha256(data).hexdigest()
            == manifest["committed_reduction_sha256"][f"{name}.json.gz"]
        )
        record = json.loads(gzip.decompress(data))
        assert record["events"] == 100_000
        assert record["energy_keV"] == energy
        rebuilt = diagnostic["summarize"](record)
        for aperture, labels in record["apertures"].items():
            assert np.asarray(labels["total"]).shape[0] == 100
            np.testing.assert_array_equal(
                labels["total"], np.asarray(labels["direct"]) + labels["redist"]
            )
            for label, windows in rebuilt[aperture].items():
                for window, mean_se in windows.items():
                    np.testing.assert_allclose(
                        summary[name][aperture][label][window], mean_se, rtol=1e-14, atol=0
                    )


def test_complete_cascade_w_reference_clears_failures_without_losing_gates(comparison, tmp_path):
    directory = BENCH / "cascade-results"
    manifest = json.loads((directory / "provenance.json").read_text())
    for name, digest in manifest["committed_sha256"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    assert (
        manifest["original_pyrite_result_sha256"]
        == hashlib.sha256((BENCH / "results" / "w_0p3mev.json.gz").read_bytes()).hexdigest()
    )
    reference = comparison["load_record"](directory / "reference.json.gz")
    assert reference["events"] == 10_000_000
    assert len(reference["log_sha256"]) == 10
    path = tmp_path / "report.json"
    assert not comparison["main"](
        ["compare-cascade", "w_0p3mev", str(directory / "reference.json.gz"), "--output", str(path)]
    )
    fresh = json.loads(path.read_text())
    stored = json.loads((directory / "report.json").read_text())
    assert fresh["gated_count"] == stored["gated_count"] == 11
    assert fresh["missing_gates"] == fresh["failures"] == []
    for aperture, bands in fresh["matched"].items():
        for band, observables in bands.items():
            if "skipped" in observables:
                continue
            for observable, result in observables.items():
                pinned = stored["matched"][aperture][band][observable]
                assert result["gated"] == pinned["gated"]
                assert result["pass_"] == pinned["pass_"]
                np.testing.assert_allclose(result["pyrite"], pinned["pyrite"], rtol=1e-14)
                np.testing.assert_allclose(result["geant4"], pinned["geant4"], rtol=1e-14)


@pytest.mark.parametrize("case", [f"{t}_{e}mev" for t in ("si", "w") for e in ("0p3", 1, 3, 10)])
def test_committed_comparison_keeps_known_discrepancy_visible(comparison, case):
    record = comparison["load_record"](BENCH / "results" / f"{case}.json")
    assert record["events"] == 20_000
    assert record["meta"]["first_batches"] == list(range(0, 400, 20))
    assert record["format"] == "photon-full-track-windows.v1"
    report = comparison["compare_case"](case)
    failures = {
        (aperture, band, observable)
        for aperture, bands in report.items()
        for band, row in bands.items()
        for observable, result in row.items()
        if isinstance(result, dict) and result["gated"] and not result["pass_"]
    }
    expected = (
        {("R", "1-10keV", "redistributed"), ("R", "1-10keV", "redistributed_fraction")}
        if case == "w_0p3mev"
        else set()
    )
    assert failures == expected


def _assert_report_matches(actual, expected):
    """Keep report structure/verdicts exact; permit binary64 arithmetic rounding."""
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_report_matches(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for value, pinned in zip(actual, expected, strict=True):
            _assert_report_matches(value, pinned)
    elif isinstance(expected, float):
        # One ULP in hypot can propagate through the 3*sigma limit. Four ULPs
        # cover the two rounded operations without a physical/absolute tolerance.
        np.testing.assert_array_max_ulp(actual, expected, maxulp=4)
    else:
        assert actual == expected


@pytest.mark.parametrize("changed", [{"pass_": False}, {"gated": False}, {"sigma": 0.1}])
def test_report_comparison_rejects_changed_gates_and_numerics(comparison, changed):
    gate = comparison["_gate"]((1.0, 0.01), (1.0, 0.01), 0.1)
    with pytest.raises(AssertionError):
        _assert_report_matches({**gate, **changed}, gate)


@pytest.mark.parametrize(
    "round_toward", [None, -np.inf, np.inf], ids=["native", "down-ulp", "up-ulp"]
)
def test_complete_cascade_matrix_retains_all_100_gates(
    comparison, tmp_path, monkeypatch, round_toward
):
    # libm/SIMD hypot can round one ULP differently across supported platforms.
    if round_toward is not None:
        hypot = comparison["np"].hypot
        monkeypatch.setattr(
            comparison["np"],
            "hypot",
            lambda *args, **kwargs: np.nextafter(hypot(*args, **kwargs), round_toward),
        )
    directory = BENCH / "cascade-matrix-results"
    manifest = json.loads((directory / "provenance.json").read_text())
    for name, digest in manifest["committed_sha256"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    total, shards = 11, 0  # Prior retained W 300 keV rerun has 11 gates.
    for case, expected in manifest["cases"].items():
        source = BENCH / "results" / f"{case}.json.gz"
        assert (
            hashlib.sha256(source.read_bytes()).hexdigest()
            == manifest["original_pyrite_sha256"][case]
        )
        reference = comparison["load_record"](directory / f"{case}.json.gz")
        count = len(reference["log_sha256"])
        shards += count
        assert reference["events"] == count * 1_000_000
        output = tmp_path / f"{case}.json"
        assert not comparison["main"](
            ["compare-cascade", case, str(directory / f"{case}.json.gz"), "--output", str(output)]
        )
        fresh = json.loads(output.read_text())
        stored = json.loads((directory / f"{case}-report.json").read_text())
        _assert_report_matches(fresh, stored)
        assert fresh["failures"] == fresh["missing_gates"] == []
        assert fresh["gated_count"] == expected["gated_count"]
        total += fresh["gated_count"]
    assert shards == manifest["shards"] == 49
    assert total == manifest["total_gated_count_including_prior_w"] == 100


@pytest.fixture(scope="module")
def alloy(comparison):
    cases, reducer = ModuleType("cases"), ModuleType("compare")
    cases.__dict__.update(runpy.run_path(str(BENCH / "cases.py")))
    reducer.__dict__.update(comparison)
    with patch.dict(sys.modules, {"cases": cases, "compare": reducer}):
        return runpy.run_path(str(BENCH / "alloy_fluorescence.py"))


def test_alloy_composition_matches_geant4_nist_gaas(alloy):
    (ga, n_ga), (as_, n_as) = alloy["composition"]()
    assert (ga, as_) == ("Ga", "As") and n_ga == n_as
    # Back to mass density: 5.31 g/cm^3 for one Ga and one As atom per unit.
    rho = n_ga * 1e24 * (69.723 + 74.9216) / 6.02214076e23
    assert rho == pytest.approx(5.31, rel=1e-12)
    text = alloy["macro"](11.5, 100, 7)
    for line in (
        "/testem/det/setAbsMat G4_GALLIUM_ARSENIDE",
        "/testem/det/setAbsThick 0.2 mm",
        "/process/em/auger true",
        "/process/em/deexcitationIgnoreCut true",
        "/gun/energy 11.5 keV",
        "/gun/position -0.1000010 0 0 mm",
        "/testem/stack/killSecondaries 3",
    ):
        assert line in text.splitlines()


def test_alloy_line_windows_are_single_bins_on_both_sides_of_edges(alloy):
    edges = alloy["EDGES_EV"]
    for lo, hi in alloy["WINDOWS"].values():
        assert lo in edges and hi in edges and hi - lo == 500
    # As K-alpha/beta must sit above the Ga K edge for secondary excitation;
    # 11.5 keV must stay below the As K edge (11.867 keV).
    assert alloy["WINDOWS"]["As_Ka"][0] > alloy["GA_K_EDGE_EV"]
    assert set(alloy["GATED"][11.5]) == {"Ga_Ka", "Ga_Kb"}


def test_alloy_reduction_rejects_wrong_material_or_run(alloy):
    verify = alloy["verify_geant4_log"]
    good = " The run was 100 gamma of 15 keV through 200 um  of G4_GALLIUM_ARSENIDE\n"
    verify(good, 15.0, 100)
    with pytest.raises(ValueError, match="completed"):
        verify("GAM 0 15000 1 0 0 1 0 0 primary 1\n", 15.0, 100)
    with pytest.raises(ValueError, match="does not match"):
        verify(good, 30.0, 100)
    with pytest.raises(ValueError, match="does not match"):
        verify(good, 15.0, 1000)
    with pytest.raises(ValueError, match="G4_GALLIUM_ARSENIDE"):
        verify(good.replace("G4_GALLIUM_ARSENIDE", "Tungsten"), 15.0, 100)


def _alloy_record(alloy, rate, *, engine="x", energy=15.0, blocks=100, events=1_000_000):
    """Fixed per-block Ga K-alpha counts on R with small block scatter."""
    record = alloy["tally"](
        np.array([0]), np.array([9200.0]), np.zeros((1, 3)), np.array([[0, 0, -1.0]]),
        np.array([False]), 100,
    )  # fmt: skip
    size = events // blocks
    counts = np.zeros((blocks, len(alloy["EDGES_EV"]) - 1), dtype=np.int64)
    column = int(np.searchsorted(alloy["EDGES_EV"], 9200.0, side="right") - 1)
    counts[:, column] = np.round(rate * size + np.tile([-3, 3], blocks // 2)).astype(int)
    record["apertures"]["R"]["total"] = counts.tolist()
    record.update(block_sizes=[size] * blocks, format="f", engine=engine, energy_keV=energy)
    return record


def test_alloy_gate_detects_missing_secondary_fluorescence(alloy):
    g = _alloy_record(alloy, 0.01)
    report = alloy["compare"](_alloy_record(alloy, 0.0102), g)
    assert report["R"]["Ga_Ka"]["gated"] and report["R"]["Ga_Ka"]["pass_"]
    # A 15% deficit, the scale of an omitted As->Ga contribution, must fail.
    report = alloy["compare"](_alloy_record(alloy, 0.0085), g)
    assert alloy["failures"](report) == ["R/Ga_Ka"]
    # Windows with fewer than MIN_COUNTS Geant4 counts only report.
    assert not report["T"]["Ga_Ka"]["gated"]
    with pytest.raises(ValueError, match="energy"):
        alloy["compare"](_alloy_record(alloy, 0.01, energy=30.0), g)


def test_alloy_merge_concatenates_independent_shards(alloy):
    a = _alloy_record(alloy, 0.01, engine="p")
    b = _alloy_record(alloy, 0.01, engine="p")
    a.update(seed=1, first_history=0, ga_k_excitation=dict(ga_above_k_edge=10, indirect=2))
    b.update(seed=1, first_history=1_000_000, ga_k_excitation=dict(ga_above_k_edge=30, indirect=8))
    merged = alloy["merge"]([a, b])
    assert len(merged["block_sizes"]) == 200
    assert len(merged["apertures"]["R"]["total"]) == 200
    g = _alloy_record(alloy, 0.01)
    assert alloy["compare"](merged, g)["indirect_ga_k_fraction"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="disagree"):
        alloy["merge"]([a, _alloy_record(alloy, 0.01, engine="other")])


def test_alloy_livermore_arm_changes_only_physics_constructor(alloy):
    penelope = alloy["macro"](15.0, 100, 7).splitlines()
    livermore = alloy["macro"](15.0, 100, 7, "emlivermore").splitlines()
    changed = [(a, b) for a, b in zip(penelope, livermore, strict=True) if a != b]
    assert changed == [
        ("/testem/phys/addPhysics empenelope", "/testem/phys/addPhysics emlivermore")
    ]
    with pytest.raises(ValueError, match="physics"):
        alloy["macro"](15.0, 100, 7, "emstandard")


ALLOY = BENCH / "alloy-results"
#: Pre-registered Penelope reference: Ga K deficit near the Ga K edge
PENELOPE_FAILURES = [
    "gaas_11p5kev/R/Ga_Ka",
    "gaas_11p5kev/R/Ga_Kb",
    "gaas_15kev/R/Ga_Ka",
    "gaas_30kev/R/Ga_Ka",
    "gaas_30kev/T/Ga_Ka",
]


def test_alloy_evidence_checksums():
    manifest = json.loads((ALLOY / "provenance.json").read_text())
    assert len(manifest["committed_record_sha256"]) == 9
    for path, digest in manifest["committed_record_sha256"].items():
        assert hashlib.sha256((ALLOY / path).read_bytes()).hexdigest() == digest


def _alloy_report(alloy, arm):
    report = {}
    for energy in alloy["ENERGIES_KEV"]:
        stem = alloy["name"](energy)
        p = alloy["_load"](ALLOY / f"{stem}_pyrite.json.gz")
        g = alloy["_load"](ALLOY / f"{stem}_geant4{arm}.json.gz")
        assert len(p["block_sizes"]) == len(g["block_sizes"]) == 1000
        assert sum(p["block_sizes"]) == sum(g["block_sizes"]) == 1_000_000
        report[stem] = alloy["compare"](p, g)
    return report


def test_alloy_penelope_reference_keeps_ga_k_deficit_visible(alloy):
    report = _alloy_report(alloy, "")
    failed = [f"{case}/{f}" for case, r in report.items() for f in alloy["failures"](r)]
    assert failed == PENELOPE_FAILURES
    gated = sum(e["gated"] for r in report.values() for a in ("R", "T") for e in r[a].values())
    assert gated == 7
    # The near-edge primary baseline carries the largest deficit.
    assert report["gaas_11p5kev"]["R"]["Ga_Ka"]["ratio"] == pytest.approx(1.928, abs=1e-3)
    assert report["gaas_15kev"]["R"]["As_Ka"]["pass_"]


@pytest.mark.slow
def test_live_gaas_reflected_ga_ka_matches_livermore(alloy):
    """15 keV excites As K fluorescence, which can excite a second Ga K vacancy."""
    live = alloy["run_pyrite"](15.0, events=100_000, seed=1232, first_history=0)
    live["energy_keV"] = 15.0  # Metadata normally supplied by the benchmark CLI.
    reference = alloy["_load"](ALLOY / "gaas_15kev_geant4_emlivermore.json.gz")
    gate = alloy["compare"](live, reference)["R"]["Ga_Ka"]
    assert gate["gated"] and gate["pass_"], gate


def test_alloy_livermore_arm_passes_every_preregistered_gate(alloy):
    report = _alloy_report(alloy, "_emlivermore")
    assert [f for r in report.values() for f in alloy["failures"](r)] == []
    gated = [
        (case, a, w)
        for case, r in report.items()
        for a in ("R", "T")
        for w, e in r[a].items()
        if e["gated"]
    ]
    # The Livermore reference holds 1000+ counts in one more window (8 gated).
    assert len(gated) == 8
    # Secondary fluorescence is a large share of Ga K excitation only once As K
    # is excited, so the passing 15/30 keV Ga K gates are sensitive to it.
    assert report["gaas_11p5kev"]["indirect_ga_k_fraction"] < 0.02
    for case in ("gaas_15kev", "gaas_30kev"):
        assert report[case]["indirect_ga_k_fraction"] > 0.3
        assert report[case]["R"]["Ga_Ka"]["gated"] and report[case]["R"]["Ga_Ka"]["pass_"]


@pytest.fixture(scope="module")
def escape(comparison):
    cases, reducer = ModuleType("cases"), ModuleType("compare")
    cases.__dict__.update(runpy.run_path(str(BENCH / "cases.py")))
    reducer.__dict__.update(comparison)
    with patch.dict(sys.modules, {"cases": cases, "compare": reducer}):
        return runpy.run_path(str(BENCH / "annihilation_escape.py"))


@pytest.mark.slow
def test_live_w_direct_511_matches_xraylib(escape, comparison):
    """Uncollided external photons have unit T acceptance through 4 mm of W."""
    live = escape["run_pyrite"]("w_ext", events=20_000, seed=1232, first_history=0)
    counts = escape["window_counts"](live, "T", "direct", 504e3, 520e3)
    mean, se = comparison["_mean_se"](counts, live["block_sizes"])
    # photon-annihilation-escape adjudication: xraylib 4.3.0 total (cm²/g),
    # including Rayleigh, times TestEm5 density (g/cm³) and path (cm).
    expected = np.exp(-0.13381 * 19.3 * 0.4)
    assert mean == pytest.approx(expected, abs=max(0.01 * expected, 3 * se))


def test_escape_macros_place_sources_in_testem5_frame(escape):
    ext = escape["macro"]("w_ext", 100, 7).splitlines()
    internal = escape["macro"]("si_int", 100, 7).splitlines()
    assert "/gun/position -2.0000010 0 0 mm" in ext  # 1 nm before the -T/2 face
    assert "/gun/position 0.0000000 0 0 mm" in internal  # slab centre
    assert "/testem/det/setAbsMat Tungsten" in ext
    assert "/testem/det/setAbsThick 25 mm" in internal
    assert "/gun/energy 510.99895 keV" in ext
    livermore = escape["macro"]("w_ext", 100, 7, "emlivermore").splitlines()
    assert [(a, b) for a, b in zip(ext, livermore, strict=True) if a != b] == [
        ("/testem/phys/addPhysics empenelope", "/testem/phys/addPhysics emlivermore")
    ]


def test_escape_observables_align_with_histogram_edges(escape):
    edges = escape["EDGES_EV"]
    assert np.all(np.diff(edges) > 0)
    for _, _, lo, hi, _, _ in escape["OBSERVABLES"]:
        assert lo in edges and hi in edges
    # The 511 keV line sits strictly inside the direct window's last bins.
    assert edges[-1] > escape["ENERGY_KEV"] * 1e3 > 504.0e3


def _escape_record(escape, config, direct_rate, *, engine="x", events=1_000_000):
    record = escape["tally"](
        config, np.array([0]), np.array([511e3]), np.array([[0, 0, 1e9]]),
        np.array([[0, 0, 1.0]]), np.array([True]), 100,
    )  # fmt: skip
    size = events // 100
    counts = np.zeros((100, len(escape["EDGES_EV"]) - 1), dtype=np.int64)
    column = int(np.searchsorted(escape["EDGES_EV"], 511e3, side="right") - 1)
    counts[:, column] = np.round(direct_rate * size + np.tile([-5, 5], 50)).astype(int)
    record["apertures"]["T"]["direct"] = counts.tolist()
    record.update(block_sizes=[size] * 100, format="f", engine=engine)
    return record


def test_escape_direct_gate_tolerance(escape):
    g = _escape_record(escape, "w_ext", 0.02)
    ok = escape["compare"](_escape_record(escape, "w_ext", 0.0203), g)
    assert ok["T"]["direct_511"]["gated"] and ok["T"]["direct_511"]["pass_"]
    bad = escape["compare"](_escape_record(escape, "w_ext", 0.0206), g)
    assert escape["failures"](bad) == ["T/direct_511"]
    assert "W_Ka" in bad["R"]
    assert (
        "W_Ka"
        not in escape["compare"](
            _escape_record(escape, "si_ext", 0.02), _escape_record(escape, "si_ext", 0.02)
        )["R"]
    )
    with pytest.raises(ValueError, match="configuration"):
        escape["compare"](_escape_record(escape, "w_int", 0.02), g)


def test_escape_reduction_rejects_wrong_run(escape):
    verify = escape["verify_geant4_log"]
    good = (
        " The run was 100 gamma of 510.999 keV through 4 mm  of Tungsten (density: 19.3 g/cm3 )\n"
    )
    verify(good, "w_ext", 100)
    with pytest.raises(ValueError, match="does not match"):
        verify(good, "w_ext", 1000)
    with pytest.raises(ValueError, match="Silicon"):
        verify(good, "si_ext", 100)
    with pytest.raises(ValueError, match="completed"):
        verify("GAM 0 511000 0 0 0 1 0 0 primary 1\n", "w_ext", 100)


def test_alloy_windows_hold_the_documented_eadl_lines(alloy):
    # The adjacent single-bin windows split As K-alpha: Ka2 (K-L2, 10.46 keV)
    # falls in the window labelled Ga_Kb, Ka1 (K-L3, 10.50 keV) only 0.7 eV
    # above the 10.5 keV edge. Gate decisions stay like-for-like only while
    # these placements hold, so pin them against the packaged EADL energies.
    from pyrite.montecarlo.eadl_relaxation import load_eadl_relaxation

    def window(energy):
        hits = [n for n, (lo, hi) in alloy["WINDOWS"].items() if lo <= energy < hi]
        return hits[0] if hits else None

    def k_lines(element):
        k = load_eadl_relaxation(element).subshells[0]
        assert k.shell_designator == 1
        return dict(zip(k.radiative_final.tolist(), k.radiative_energy_eV.tolist(), strict=True))

    ga, as_ = k_lines("Ga"), k_lines("As")
    assert window(ga[3]) == window(ga[4]) == "Ga_Ka"  # K-L2, K-L3
    assert window(as_[3]) == "Ga_Kb"  # As Ka2 shares the Ga K-beta window
    assert window(as_[4]) == "As_Ka" and as_[4] - 10500.0 < 5.0
    assert window(ga[7]) == "Ga_Kb"  # K-M3


ESCAPE = BENCH / "escape-results"


def test_escape_evidence_checksums():
    manifest = json.loads((ESCAPE / "provenance.json").read_text())
    assert len(manifest["committed_record_sha256"]) == 12
    for path, digest in manifest["committed_record_sha256"].items():
        assert hashlib.sha256((ESCAPE / path).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("arm", ["", "_emlivermore"])
def test_escape_passes_every_gate_against_both_geant4_arms(escape, arm):
    gated = 0
    for config in escape["CONFIGS"]:
        p = escape["_load"](ESCAPE / f"{config}_pyrite.json.gz")
        g = escape["_load"](ESCAPE / f"{config}_geant4{arm}.json.gz")
        assert sum(p["block_sizes"]) == sum(g["block_sizes"]) == 1_000_000
        report = escape["compare"](p, g)
        assert escape["failures"](report) == []
        gated += sum(e["gated"] for a in report.values() for e in a.values())
        # Narrow-beam 511 keV escape is the sharpest check: within 0.4%.
        direct = report["T"]["direct_511"]
        assert direct["gated"] and abs(direct["ratio"] - 1) < 0.004
    assert gated == 14


def test_escape_w_backscatter_shape_follows_doppler_broadening(escape):
    # Below the pre-registered 1000-count threshold. Free-electron Compton
    # gave 0.20 (w_ext, 300-504 keV: no K/L-shell Doppler tail) and 0.51
    # (w_int, 100-300 keV: narrow single-backscatter peak). The #1231 rerun
    # with impulse-approximation broadening and Compton-vacancy relaxation
    # (job 14196, commit 8fd3b1a16) brings both within counting statistics.
    rows = {}
    for config in ("w_ext", "w_int"):
        report = escape["compare"](
            escape["_load"](ESCAPE / f"{config}_pyrite.json.gz"),
            escape["_load"](ESCAPE / f"{config}_geant4.json.gz"),
        )
        rows[config] = report["R"]
    for config, window, ratio in (
        ("w_ext", "redist_300-504keV", 25 / 30),
        ("w_int", "redist_100-300keV", 81 / 80),
    ):
        row = rows[config][window]
        assert not row["gated"] and row["pass_"]
        assert row["ratio"] == pytest.approx(ratio)


def test_shard_merges_reject_duplicates(escape, alloy):
    record = escape["tally"](
        "w_ext", np.array([0]), np.array([511e3]), np.array([[0, 0, 1e9]]),
        np.array([[0, 0, 1.0]]), np.array([True]), 100,
    )  # fmt: skip
    record.update(format="f", engine="p", seed=1, first_history=0)
    with pytest.raises(ValueError, match="duplicate"):
        escape["merge"]([record, dict(record)])
    other = dict(record, first_history=100)
    assert len(escape["merge"]([record, other])["block_sizes"]) == 200
    g = _alloy_record(alloy, 0.01)
    g.update(seed=1, first_history=0)
    with pytest.raises(ValueError, match="duplicate"):
        alloy["merge"]([g, dict(g)])


@pytest.fixture(scope="module")
def coupled_shower(comparison):
    def module(filename, name):
        loaded = ModuleType(name)
        loaded.__dict__.update(runpy.run_path(str(BENCH / filename)))
        return loaded

    compare = ModuleType("compare")
    compare.__dict__.update(comparison)
    with pytest.MonkeyPatch.context() as imports:
        imports.setitem(sys.modules, "cases", module("cases.py", "cases"))
        imports.setitem(sys.modules, "compare", compare)
        imports.setitem(
            sys.modules,
            "annihilation_escape",
            module("annihilation_escape.py", "annihilation_escape"),
        )
        imports.setitem(sys.modules, "pyrite_bench", module("pyrite_bench.py", "pyrite_bench"))
        return runpy.run_path(str(BENCH / "coupled_shower.py"))


def test_coupled_macro_changes_only_stacking_and_declared_cut(coupled_shower):
    macro = coupled_shower["macro"]
    enabled = macro(100, 204801, True, 1)
    disabled = macro(100, 204801, False, 1)
    sensitivity = macro(100, 204801, True, 300)
    assert enabled.replace("killSecondaries 0", "killSecondaries 3") == disabled
    assert enabled.replace("/run/setCut 1 nm", "/run/setCut 300 nm") == sensitivity
    assert "/gun/energy 4 MeV" in enabled
    assert "/process/em/auger true" in enabled
    assert "/process/em/pixe true" in enabled


def test_coupled_aperture_tally_keeps_empty_blocks(coupled_shower):
    counts = coupled_shower["tally"](
        np.array([0, 99]),
        np.array([4e6, 511e3]),
        np.zeros((2, 3)),
        np.array([[0, 0, 1], [0, 0, -1]]),
        np.array([True, False]),
        100,
    )
    forward = np.asarray(counts["apertures"]["T"]["direct"])
    backward = np.asarray(counts["apertures"]["R"]["redist"])
    assert forward.shape[0] == backward.shape[0] == 100
    assert forward.sum() == forward[0, -1] == 1
    assert backward.sum() == backward[-1, 3] == 1


def test_coupled_reference_requires_matching_summary_and_tags_annihilation(
    coupled_shower, tmp_path
):
    path = tmp_path / "reference.log.gz"
    text = (
        "The run was 100 gamma of 4 MeV through 4 mm of Tungsten\n"
        "Total energy deposit in absorber per event = 500 keV +- 15 keV\n"
        "Energy balance :  edep + eleak = 4 MeV\n"
        "GAM 0 4000000 5 0 0 1 0 0 primary 1\n"
        "GAM 99 511000 -5 0 0 -1 0 0 annihil 1\n"
    )
    path.write_bytes(gzip.compress(text.encode()))
    reduce = coupled_shower["reduce_geant4"]
    record = reduce(path, 100, 204801, True, 1)
    assert record["apertures"]["R"]["annihilation_creator"][-1][3] == 1
    assert record["apertures"]["R"]["direct"][-1][3] == 0
    assert record["energy_summary"]["mean_deposited_plus_leaked_eV"] == 4e6
    with pytest.raises(ValueError, match="stacking-off"):
        reduce(path, 100, 204801, False, 1)
    with pytest.raises(ValueError, match="run summary"):
        reduce(path, 200, 204801, True, 1)


def test_coupled_gates_require_coverage_and_feedback_sensitivity(coupled_shower):
    compare = coupled_shower["compare"]
    edges = coupled_shower["EDGES_EV"]

    def arm(reference, feedback, n):
        direct = np.zeros((100, len(edges) - 1), dtype=int)
        direct[:, -1] = n
        redist = np.full_like(direct, n)
        redist[:, 3] = n if feedback else 0
        return {
            "engine": "geant4-testem5-empenelope" if reference else "pyrite-cpu",
            "seed": 204801 + int(feedback) if reference else 204803,
            "production_cut_nm": 1,
            "first_history": 0,
            "events": 10_000,
            "edges_eV": edges,
            "feedback": feedback,
            "apertures": {
                aperture: {"direct": direct.tolist(), "redist": redist.tolist()}
                for aperture in ("T", "R")
            },
        }

    p, p0 = arm(False, True, 10), arm(False, False, 10)
    g, g0 = arm(True, True, 10), arm(True, False, 10)
    assert compare([p], [p0], [g], [g0])["pass_"]

    g_sparse = arm(True, True, 9)
    assert not compare([p], [p0], [g_sparse], [g0])["pass_"]
    assert not compare([p], [dict(p, feedback=False)], [g], [g0])["pass_"]
    with pytest.raises(ValueError, match="overlapping"):
        compare([p, p], [p0], [g], [g0])


def test_coupled_reference_energy_blocks_require_all_primaries(coupled_shower):
    reduce = coupled_shower["_reference_energy_blocks"]
    deposited = "\n".join(f"DEP {i} {3_000_000 if i == 99 else 0}" for i in range(100))
    charged = "\nG4WT0 > CHG 99 3 400000 0\nCHG 99 4 100000 200000"
    history = np.array([0, 99])
    energy = np.array([4e6, 3e5])
    blocks = reduce(deposited + charged, history, energy, 100)
    assert blocks["unaccounted_eV"][0] == blocks["unaccounted_eV"][-1] == 0
    assert blocks["escaped_charged_kinetic_eV"][-1] == 5e5
    assert blocks["escaped_positron_rest_eV"][-1] == 2e5
    with pytest.raises(ValueError, match="exactly one"):
        reduce(deposited + "\nDEP 99 0", history, energy, 100)
    with pytest.raises(ValueError, match="duplicated"):
        reduce(deposited + charged + "\nCHG 99 3 0 0", history, energy, 100)


def test_coupled_pilot_replays_without_qualifying_any_gate(coupled_shower):
    root = BENCH / "coupled-pilot-results"
    provenance = json.loads((root / "provenance.json").read_text())
    for filename, digest in provenance["committed_record_sha256"].items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest

    def arm(name):
        return [json.loads(gzip.decompress((root / f"{name}.json.gz").read_bytes()))]

    geant_on = arm("geant4-on")
    report = coupled_shower["compare"](
        arm("pyrite-on"), arm("pyrite-off"), geant_on, arm("geant4-off")
    )
    expected = json.loads((root / "report.json").read_text())
    for name, gate in report["gates"].items():
        previous = expected["gates"][name]
        for key in ("qualified", "pass_", "reference_counts"):
            assert gate[key] == previous[key]
        for key in ("pyrite", "geant4", "sigma", "limit"):
            assert gate[key] == pytest.approx(previous[key], rel=1e-13)
    for aperture, value in report["sensitivity"].items():
        previous = expected["sensitivity"][aperture]
        assert value["pass_"] == previous["pass_"]
        for key in ("pyrite", "geant4"):
            assert value[key] == pytest.approx(previous[key], rel=1e-13)
    assert not report["pass_"]
    assert not any(gate["qualified"] for gate in report["gates"].values())
    assert max(map(abs, geant_on[0]["energy_eV"]["unaccounted_eV"])) < 1e-5


def test_coupled_contiguous_comparison_retains_all_five_gates(coupled_shower):
    root = BENCH / "coupled-contiguous-results"
    provenance = json.loads((root / "provenance.json").read_text())
    for name, digest in provenance["committed_record_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest

    def arm(name, events):
        records = json.loads(gzip.decompress((root / f"{name}.json.gz").read_bytes()))
        assert len(records) == 20
        assert sum(record["events"] for record in records) == events
        return records

    p_on = arm("pyrite-feedback", 100_000)
    p_off = arm("pyrite-no-feedback", 100_000)
    g_on = arm("geant4-on", 1_000_000)
    g_off = arm("geant4-off", 1_000_000)
    g_cut = arm("geant4-cut300", 1_000_000)
    assert {record["production_cut_nm"] for record in g_cut} == {300}
    report = coupled_shower["compare"](p_on, p_off, g_on, g_off)
    assert report["pass_"]
    assert len(report["gates"]) == 5
    assert all(gate["qualified"] and gate["pass_"] for gate in report["gates"].values())
    assert all(result["pass_"] for result in report["sensitivity"].values())
    for record in [*g_on, *g_cut]:
        # 50,000 histories per shard yield 500 histories per independent block.
        assert max(map(abs, record["energy_eV"]["unaccounted_eV"])) < 1e-4
    assert all(not any(record["energy_eV"]["charged_unresolved_eV"]) for record in p_on)


def test_coupled_annihilation_tag_follows_scattered_photon_only(coupled_shower):
    from pyrite.montecarlo.transport.photon_histories import (
        PHOTON_CHANNEL_ORDER,
        daughter_stream_key,
    )

    root = np.uint64(57)
    scatter = daughter_stream_key(root, 0)
    line = daughter_stream_key(root, 2)
    outgoing = daughter_stream_key(scatter, 0)
    destroyed = np.uint64(95)
    secondary = daughter_stream_key(destroyed, 1)
    collisions = {
        "key": np.array([root, scatter, destroyed]),
        "channel": [
            PHOTON_CHANNEL_ORDER.index(name) for name in ("incoherent", "coherent", "photoelectric")
        ],
    }
    tagged = coupled_shower["_annihilation_exits"](
        {root, destroyed}, collisions, {"key": np.array([outgoing, line, secondary])}
    )
    np.testing.assert_array_equal(tagged, [True, False, False])


@pytest.fixture(scope="module")
def electron_shower(coupled_shower, comparison):
    cases = ModuleType("cases")
    cases.__dict__.update(runpy.run_path(str(BENCH / "cases.py")))
    compare = ModuleType("compare")
    compare.__dict__.update(comparison)
    coupled = ModuleType("coupled_shower")
    coupled.__dict__.update(coupled_shower)
    with pytest.MonkeyPatch.context() as imports:
        imports.setitem(sys.modules, "cases", cases)
        imports.setitem(sys.modules, "compare", compare)
        imports.setitem(sys.modules, "coupled_shower", coupled)
        escape = ModuleType("annihilation_escape")
        escape.__dict__.update(runpy.run_path(str(BENCH / "annihilation_escape.py")))
        imports.setitem(sys.modules, "annihilation_escape", escape)
        return runpy.run_path(str(BENCH / "electron_shower.py"))


def test_electron_reference_reduces_only_matching_filter_run(electron_shower, tmp_path):
    check = electron_shower
    macro = check["macro"](100, 204861, True)
    assert "/gun/particle e-" in macro and "/process/em/lowestElectronEnergy 1 keV" in macro
    assert "/process/eLoss/fluct false" in macro
    path = tmp_path / "filtered.log.gz"
    path.write_bytes(
        gzip.compress(
            b"2048 matched W filter: centre 6.5 mm, thickness 1 mm\n"
            b"The run was 100 e- of 4 MeV through 4 mm  of Tungsten\n"
            b"GAM 0 2000000 8 0 0 1 0 0 eBrem 1\n"
            b"GAM 99 511000 8 0 0 1 0 0 annihil 1\n"
        )
    )
    reference = check["reduce_geant4"](path, 100, 204861, True, filtered=True)
    assert reference["apertures"]["T"]["direct"][0][-1] == 1
    assert reference["apertures"]["T"]["redist"][-1][3] == 1
    with pytest.raises(ValueError, match="filter geometry"):
        check["reduce_geant4"](path, 100, 204861, True)


def test_electron_feedback_difference_uses_paired_blocks(electron_shower):
    edges = electron_shower["EDGES_EV"]

    def pyrite_arm(feedback):
        return [
            dict(
                seed=seed,
                schema="photon-coupled-electron-pilot.v1",
                filtered=False,
                feedback=feedback,
                edges_eV=edges,
                events=10,
                proposals=600,
                directional_nodes=64,
                source_identity=f"source-{seed}",
                direct_per_primary=[0, 0, 0, 0, 0, 0.1],
                redistributed_per_primary=[0, 0, base + int(feedback) * 0.25, 0, 0, 0],
            )
            for seed, base in [(100, 0.0), (200, 0.5)]
        ]

    def reference_arm(feedback):
        return [
            dict(
                seed=seed,
                schema="photon-coupled-electron-reference.v1",
                filtered=False,
                feedback=feedback,
                edges_eV=edges,
                events=100,
                apertures={
                    "T": {
                        "direct": [[0, 0, 0, 0, 0, 1]] * 100,
                        "redist": [[0, 0, int(feedback), 0, 0, 0]] * 100,
                    },
                },
            )
            for seed in [300 + int(feedback), 400 + int(feedback)]
        ]

    on, off = pyrite_arm(True), pyrite_arm(False)
    geant_on, geant_off = reference_arm(True), reference_arm(False)
    compare = electron_shower["compare"]
    report = compare(on, off[::-1], geant_on, geant_off, filtered=False)
    assert report["windows"][2]["pyrite_feedback_delta"] == (0.25, 0.0)
    assert report["windows"][2]["geant4_feedback_delta"] == (1.0, 0.0)
    assert report["pyrite_histories"] == 20
    assert report["geant4_histories"] == 200
    off[0]["source_identity"] = "wrong"
    with pytest.raises(ValueError, match="source identity"):
        compare(on, off, geant_on, geant_off, filtered=False)


def test_contiguous_creator_replay_preserves_history_coverage(coupled_shower):
    root = BENCH / "coupled-contiguous-results"
    provenance = json.loads((root / "provenance.json").read_text())
    tagged_path = root / "pyrite-annihilation-creators.json.gz"
    raw = tagged_path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest() == provenance["committed_record_sha256"][tagged_path.name]
    )

    def arm(name):
        return json.loads(gzip.decompress((root / f"{name}.json.gz").read_bytes()))

    tagged = json.loads(gzip.decompress(raw))
    original = arm("pyrite-feedback")
    assert len(tagged) == len(original) == 20
    for replay, previous in zip(tagged, original, strict=True):
        for key in ("seed", "first_history", "events"):
            assert replay[key] == previous[key]
        for name in ("R", "T"):
            creators = np.asarray(replay["apertures"][name]["annihilation_creator"])
            redist = np.asarray(previous["apertures"][name]["redist"])
            assert creators.shape == redist.shape
            assert np.all(creators <= redist)

    report = coupled_shower["compare_annihilation_creators"](tagged, arm("geant4-on"))
    expected = json.loads((root / "annihilation-creator-report.json").read_text())
    assert report["edges_eV"] == expected["edges_eV"]
    for name in ("R", "T"):
        result, saved = report["apertures"][name], expected["apertures"][name]
        for key in ("pyrite_counts", "geant4_counts"):
            assert result[key] == saved[key]
        for key in ("pyrite", "geant4", "combined_se"):
            assert result[key] == pytest.approx(saved[key], rel=1e-13)


def test_electron_sizing_replay_and_held_out_coverage_gate(electron_shower):
    root = BENCH / "coupled-electron-sizing-results"
    provenance = json.loads((root / "provenance.json").read_text())
    for name, checksum in provenance["committed_record_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum

    def arm(kind, feedback, engine):
        path = root / f"{kind}-{feedback}-{engine}.json.gz"
        return json.loads(gzip.decompress(path.read_bytes()))

    compare = electron_shower["compare"]
    for kind in ("contiguous", "filtered"):
        actual = compare(
            arm(kind, "feedback", "pyrite"),
            arm(kind, "no-feedback", "pyrite"),
            arm(kind, "feedback", "geant4"),
            arm(kind, "no-feedback", "geant4"),
            filtered=kind == "filtered",
        )
        saved = json.loads((root / f"{kind}-report.json").read_text())
        assert actual["pyrite_histories"] == saved["pyrite_histories"] == 96
        assert actual["geant4_histories"] == saved["geant4_histories"] == 300_000
        for row, expected in zip(actual["windows"], saved["windows"], strict=True):
            assert row["edges_eV"] == expected["edges_eV"]
            for field in ("pyrite_feedback_delta", "geant4_feedback_delta"):
                assert row[field] == pytest.approx(expected[field], rel=1e-13)
        if kind == "contiguous":
            verdict = electron_shower["qualify_contiguous"](actual)
            assert not verdict["exposure"]
            assert not verdict["sensitivity"]
            assert not verdict["pass_"]


def test_electron_contiguous_gates_require_signal_and_agreement(electron_shower):
    broad = dict(
        edges_eV=[100_000, 4_100_000],
        pyrite_direct=(0.04, 0.001),
        geant4_direct=(0.041, 0.0001),
        pyrite_redistributed=(0.01, 0.0002),
        geant4_redistributed=(0.011, 0.0001),
    )
    peak = dict(
        edges_eV=[504_000, 520_000],
        geant4_redistributed_counts=1200,
        pyrite_feedback_delta=(0.0002, 0.00003),
        geant4_feedback_delta=(0.00025, 0.00002),
    )
    report = dict(
        filtered=False,
        pyrite_histories=768,
        geant4_histories=2_400_000,
        geant4_control_histories=2_400_000,
        windows=[broad, peak],
    )
    qualify = electron_shower["qualify_contiguous"]
    assert qualify(report)["pass_"]
    assert not qualify(dict(report, geant4_control_histories=300_000))["exposure"]
    peak["pyrite_feedback_delta"] = (0.00001, 0.00003)
    assert not qualify(report)["pass_"]
    peak["pyrite_feedback_delta"] = (0.0005, 0.00003)
    verdict = qualify(report)
    assert verdict["sensitivity"]
    assert not verdict["gates"]["511kev_feedback_increment"]["pass_"]
    assert not verdict["pass_"]


def test_held_out_contiguous_electron_replays_frozen_gates(electron_shower):
    root = BENCH / "coupled-electron-contiguous-results"
    provenance = json.loads((root / "provenance.json").read_text())
    for name, checksum in provenance["committed_record_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum

    def arm(feedback, engine):
        path = root / f"contiguous-{feedback}-{engine}.json.gz"
        rows = json.loads(gzip.decompress(path.read_bytes()))
        assert len(rows) == 96
        return rows

    pyrite_on = arm("feedback", "pyrite")
    pyrite_off = arm("no-feedback", "pyrite")
    geant4_on = arm("feedback", "geant4")
    geant4_off = arm("no-feedback", "geant4")
    compare = electron_shower["compare"]
    qualify = electron_shower["qualify_contiguous"]
    report = compare(pyrite_on, pyrite_off, geant4_on, geant4_off, filtered=False)
    expected = json.loads((root / "report.json").read_text())
    assert report["pyrite_histories"] == expected["pyrite_histories"] == 768
    assert report["geant4_histories"] == expected["geant4_histories"] == 2_400_000
    assert report["geant4_control_histories"] == expected["geant4_control_histories"] == 2_400_000
    verdict = qualify(report)
    assert verdict["exposure"] and verdict["sensitivity"] and verdict["pass_"]
    assert verdict["pass_"] == expected["qualification"]["pass_"]
    assert set(verdict["gates"]) == set(expected["qualification"]["gates"])
    for name, gate in verdict["gates"].items():
        saved = expected["qualification"]["gates"][name]
        assert gate["gated"] and gate["pass_"] and saved["gated"] and saved["pass_"]
        for field in ("pyrite", "geant4", "limit", "sigma"):
            assert gate[field] == pytest.approx(saved[field], rel=1e-13)

    incomplete = compare(pyrite_on, pyrite_off, geant4_on, geant4_off[:-1], filtered=False)
    assert not qualify(incomplete)["exposure"]

    disabled_on = [dict(row, feedback=True) for row in pyrite_off]
    disabled = compare(disabled_on, pyrite_off, geant4_on, geant4_off, filtered=False)
    assert not qualify(disabled)["sensitivity"]
