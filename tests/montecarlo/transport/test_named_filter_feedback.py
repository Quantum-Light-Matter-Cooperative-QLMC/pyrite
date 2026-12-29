"""Region attribution and held-out replay for the named tungsten filter (#2063)."""

import gzip
import importlib.util
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3] / "checks" / "photon_full_track"


@pytest.fixture(scope="module")
def modules():
    with pytest.MonkeyPatch.context() as imports:
        for name in (
            "cases",
            "compare",
            "annihilation_escape",
            "pyrite_bench",
            "coupled_shower",
            "electron_shower",
            "filter_feedback",
            "filter_replay",
        ):
            spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            imports.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
        return sys.modules["filter_feedback"], sys.modules["filter_replay"]


@pytest.fixture(scope="module")
def check(modules):
    return modules[0]


@pytest.fixture(scope="module")
def replay(modules):
    return modules[1]


def test_target_only_feedback_cannot_become_a_filter_signal(check):
    # Same history, species, photon energy and detector. A target-born charge
    # can cross into the plate before it emits. Its birth is still in the slab.
    positions = np.array([[0, 0, 3.99], [0, 0, 6.01], [0, 0, 2]]) * 1e7
    tags = check.tag_births(positions, np.array([0, 0, 2]))
    assert tags.tolist() == [1, 2, 3]
    target = check.counts([0], [511_000], [4.0], tags[:1], blocks=2)
    assert target["all"] == target["control"] == [4.0, 0.0]
    assert target["filter_only"] == target["mixed"] == [0.0, 0.0]
    mixed = check.counts([0, 0, 0], [511_000] * 3, [4.0, 1.0, 0.5], tags, blocks=2)
    assert mixed["all"] == [5.5, 0.0]
    assert mixed["control"] == mixed["target_only"] == [4.0, 0.0]
    assert mixed["filter_only"] == [1.0, 0.0]
    assert mixed["mixed"] == [0.5, 0.0]
    with pytest.raises(ValueError, match="outside"):
        check.tag_births(np.array([[0, 0, 5]]) * 1e7, np.array([0]))


def test_matched_tallies_keep_empty_blocks_and_window_edges(check):
    values = check.counts(
        [0, 0, 0, 2, 2, 2],
        [99_999, 100_000, 504_000, 519_999, 520_000, 4_100_000],
        [1] * 6,
        [2, 0, 1, 3, 2, 2],
        blocks=3,
    )
    assert values["all"] == [2, 0, 2]
    assert values["control"] == [2, 0, 0]
    assert values["filter_peak"] == [0, 0, 1]
    with pytest.raises(ValueError, match="tag"):
        check.counts([0], [511_000], [1], [4], blocks=1)


def test_reference_requires_real_tags_full_exposure_and_resolved_settings(check, tmp_path):
    settings = """geant4-11-04-patch-02
PhysicsList::AddPhysicsList: <empenelope>
Checking overlaps for volume TungstenFilter:0 (G4Box) ... OK!
2048 matched W filter: centre 6.5 mm, thickness 1 mm
Lowest e+e- kinetic energy 1 keV
Fluctuations of dE/dx are enabled 0
Fluorescence enabled 1
Auger electron cascade enabled 1
PIXE atomic de-excitation enabled 1
De-excitation module ignores cuts 1
Material : Tungsten
 Range cuts : gamma 10 Ang e- 10 Ang e+ 10 Ang proton 10 Ang
 Energy thresholds : gamma 990 eV e- 990 eV e+ 990 eV
The run was 100 e- of 4 MeV through 4 mm of Tungsten (density: 19.3 g/cm3 )
"""
    events = "".join(f"G4WT0 > DEP {i} 0\n" for i in range(100))
    text = (
        settings
        + events
        + """G4WT0 > BIRTH Absorber e-
G4WT0 > BIRTH TungstenFilter e+
G4WT0 > CROSS Absorber
G4WT0 > GAM 0 511000 8 0 0 1 0 0 annihil 0 1
G4WT0 > GAM 98 511000 8 0 0 1 0 0 annihil 0 2
G4WT0 > GAM 99 511000 -8 0 0 -1 0 0 annihil 0 2
"""
    )
    log = tmp_path / "test.log.gz"
    commands = tmp_path / "test.mac"
    commands.write_text(check.macro(100, 42, True))

    def reduce(data):
        log.write_bytes(gzip.compress(data.encode()))
        return check.geant4_blocks(log, commands, 100, 42)

    record = reduce(text)
    assert record["births"] == [1, 0, 0, 1]
    assert record["crossings"] == [1, 0]
    assert record["counts"]["control"] == [1] + [0] * 99
    assert record["counts"]["filter_only"] == [0] * 98 + [1, 0]
    with pytest.raises(ValueError, match="lineage tags"):
        reduce(text.replace("annihil 0 2", "annihil 0"))
    with pytest.raises(ValueError, match="end-of-event"):
        reduce(text.replace("DEP 45 ", "DEP 44 "))
    with pytest.raises(ValueError, match="reference missing"):
        reduce(text.replace("990 eV", "3 keV"))
    with pytest.raises(ValueError, match="macro"):
        check.geant4_blocks(log, commands, 100, 43)


def test_probes_and_physical_vetoes_are_required(replay):
    protocol = replay.read_protocol()
    path = replay.RESULTS / "setup.json.gz"
    setup = replay._load(path)
    assert setup["pyrite"]["verified_untagged"]
    assert setup["pyrite"]["counts"]["control"] == setup["pyrite-veto"]["counts"]["all"]
    for engine in ("pyrite", "geant4"):
        full = setup[engine]["counts"]
        veto = setup[engine + "-veto"]["counts"]
        assert sum(full["filter_only"]) > 0
        assert sum(veto["target_only"]) > 0
        assert not any(veto["filter_only"] + veto["mixed"])
    setup["paths"]["forward"][2][1] = "Tungsten"
    with pytest.raises(ValueError, match="material boundary"):
        replay.verify_setup(setup, protocol)
    setup = replay._load(path)
    setup["paths"]["reverse"][1][3] = 3.9
    with pytest.raises(ValueError, match="material boundary"):
        replay.verify_setup(setup, protocol)
    setup = replay._load(path)
    setup["geant4-veto"]["counts"] = setup["geant4"]["counts"]
    with pytest.raises(ValueError, match="contaminated veto"):
        replay.verify_setup(setup, protocol)
    setup = replay._load(path)
    setup["pyrite-veto"]["counts"]["target_only"] = [0]
    with pytest.raises(ValueError, match="control"):
        replay.verify_setup(setup, protocol)


def test_replay_rejects_target_only_substitution_or_missing_blocks(replay):
    setup = replay._load(replay.RESULTS / "setup.json.gz")
    for engine in ("pyrite", "geant4"):
        control = setup[engine + "-veto"]["counts"]
        assert not replay._scores(control, engine)["filter_feedback"].any()
        # Substituting the target-only tally leaks target signal into the
        # filter partition, despite a genuine nonzero filter birth counter.
        control["filter_only"] = control["target_only"]
        with pytest.raises(ValueError, match="paired control"):
            replay._scores(control, engine)
        control["target_only"] = control["target_only"][:-1]
        with pytest.raises(ValueError, match="history block"):
            replay._scores(control, engine)


def test_target_only_control_exercises_real_charged_returns(replay):
    # Diagnostic only. Repeat a sizing seed with both directions of travel.
    path = replay.RESULTS / "crossing-control.json.gz"
    assert (
        replay.file_sha256(path)
        == "136872635ae9e6730bddd5a4a0a63a20e8c16147e7507f2bb5e0cbdceb6fabd0"
    )
    data = replay._load(path)
    full, veto = data["pyrite"], data["pyrite-veto"]
    spec = replay.read_protocol()["pyrite"]
    assert full["seed"] == veto["seed"] == 20631004 < spec["first_seed"]
    assert full["verified_untagged"] and not full["veto"] and veto["veto"]
    assert full["provenance"] == veto["provenance"]
    replay._verify_pyrite(full, spec["identity"])
    assert full["crossings"] == veto["crossings"] == [1, 2]
    before = replay._scores(full["counts"], "pyrite")
    after = replay._scores(veto["counts"], "pyrite")
    assert before["filter_feedback"][0] > 0 == after["filter_feedback"][0]
    assert before["target_only"][0] == after["target_only"][0] > 0
    assert before["control"][0] == after["all"][0]


@pytest.fixture(scope="module")
def evidence(replay):
    return {
        name: replay._load(replay.RESULTS / f"{name}.json.gz")["rows"]
        for name in ("pyrite", "geant4")
    }


def test_named_filter_held_out_gate(replay, evidence):
    assert (
        replay.file_sha256(replay.RESULTS / "provenance.json")
        == "1588a4cb8478d1434799953022499c5ccac921d84dddf18a7ec3c9e0da15dcf9"
    )
    report = replay.replay()
    assert report["units"] == "photons per incident electron"
    assert report["coverage"] and report["sensitivity"]
    assert report["geant4"]["tagged_sum"] == 1464
    assert report["pyrite"]["tagged_sum"] == pytest.approx(1.0875793727124938, rel=1e-12, abs=0)
    expected = {}
    for engine, seed, n, size, blocks in (
        ("pyrite", 20640000, 960, 8, 960),
        ("geant4", 20650000, 400, 250, 40000),
    ):
        rows = evidence[engine]
        assert [r["seed"] for r in rows] == list(range(seed, seed + n))
        assert report[engine]["blocks"] == blocks
        assert report[engine]["events"] == blocks * size
        # Recompute independently from full minus control, including all
        # zero blocks. Never treat individual weighted photons as samples.
        rates = [
            (full - control) / size
            for r in rows
            for full, control in zip(r["counts"]["all"], r["counts"]["control"], strict=True)
        ]
        assert 0 < rates.count(0.0) < len(rates) == blocks
        mean, se = statistics.mean(rates), statistics.stdev(rates) / math.sqrt(blocks)
        assert mean > 5 * se > 0
        assert report["gate"][engine] == pytest.approx((mean, se), rel=1e-12, abs=0)
        expected[engine] = (mean, se)
    p, ps = expected["pyrite"]
    g, gs = expected["geant4"]
    limit = max(0.1 * g, 3 * math.hypot(ps, gs))
    assert report["gate"]["limit"] == pytest.approx(limit, rel=1e-12, abs=0)
    assert report["pass_"] is (abs(p - g) <= limit)
    assert report["pass_"]


def test_reference_hit_minimum_is_inclusive(replay, evidence):
    protocol = replay.read_protocol()
    decision = protocol["decision"]
    assert decision["minimum_geant4_tagged_hits"] == 1000
    # Move the threshold across the observed count without changing either
    # spectrum. Sensitivity and agreement cannot replace reference statistics.
    for minimum, qualifies in ((1464, True), (1465, False)):
        decision["minimum_geant4_tagged_hits"] = minimum
        report = replay.compare(**evidence, protocol=protocol)
        assert report["sensitivity"] and report["gate"]["pass_"]
        assert report["coverage"] is qualifies
        assert report["pass_"] is qualifies


@pytest.mark.parametrize("engine", ["pyrite", "geant4"])
def test_incomplete_or_mismatched_holdout_cannot_qualify(engine, replay, evidence):
    protocol = replay.read_protocol()
    rows = evidence[engine]
    for invalid in (rows[1:], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError, match="seeds"):
            replay._measure(engine, invalid, protocol)
    with pytest.raises(ValueError, match="exposure"):
        replay._measure(engine, [dict(rows[0], events=0), *rows[1:]], protocol)
    if engine == "geant4":
        wrong = dict(rows[0], macro_sha256="0" * 64)
    else:
        wrong = dict(rows[0], provenance=rows[1]["provenance"])
    with pytest.raises(ValueError, match=r"Geant4 commands|production proposal"):
        replay._measure(engine, [wrong, *rows[1:]], protocol)
    # All original aperture counts survive. Aggregate agreement cannot
    # validate a sample without charged filter births or a reverse visit.
    i = next(i for i, r in enumerate(rows) if any(r["counts"]["filter_only"]))
    missing = list(rows)
    missing[i] = dict(rows[i], births=rows[i]["births"][:2] + [0, 0])
    no_return = [dict(r, crossings=[0, r["crossings"][1]]) for r in rows]
    for incomplete in (missing, no_return):
        report = replay.compare(**{**evidence, engine: incomplete}, protocol=protocol)
        assert not report["coverage"] and not report["pass_"]


def test_unresolved_or_disagreeing_filter_increment_fails(replay, evidence):
    protocol = replay.read_protocol()
    ref = evidence["geant4"]
    rows = evidence["pyrite"]
    # Concentrate the entire signal in one primary-history block to
    # preserve the total while removing statistical resolution.
    total = sum(r["counts"]["filter_only"][0] + r["counts"]["mixed"][0] for r in rows)
    first = next(i for i, r in enumerate(rows) if any(r["births"][2:]))

    def adjusted(row, signal):
        c = row["counts"]
        counts = dict(
            c, all=[c["control"][0] + signal], filter_only=[signal], mixed=[0], filter_peak=[0]
        )
        return dict(row, counts=counts)

    unresolved = [adjusted(r, total if i == first else 0) for i, r in enumerate(rows)]
    report = replay.compare(unresolved, ref, protocol)
    assert report["coverage"] and report["gate"]["pass_"]
    assert not report["sensitivity"] and not report["pass_"]
    wrong = [
        adjusted(r, 4 * (r["counts"]["filter_only"][0] + r["counts"]["mixed"][0])) for r in rows
    ]
    report = replay.compare(wrong, ref, protocol)
    assert report["coverage"] and report["sensitivity"]
    assert not report["gate"]["pass_"] and not report["pass_"]


def test_stale_numeric_report_cannot_pass_with_same_verdict(replay, tmp_path):
    for name in ("pyrite.json.gz", "geant4.json.gz"):
        (tmp_path / name).write_bytes((replay.RESULTS / name).read_bytes())
    meta = replay._load(replay.RESULTS / "provenance.json")
    stale = replay._load(replay.RESULTS / "report.json")
    stale["gate"]["sigma"] *= 2
    replay._write(tmp_path / "report.json", stale)
    replay._write(tmp_path / "provenance.json", meta)
    with pytest.raises(ValueError, match="changed evidence"):
        replay.replay(tmp_path)
    meta["files_sha256"]["report.json"] = replay.file_sha256(tmp_path / "report.json")
    replay._write(tmp_path / "provenance.json", meta)
    with pytest.raises(ValueError, match="recorded report"):
        replay.replay(tmp_path)


def test_rebased_sample_matches_original_captures(replay, evidence):
    parity = replay._load(replay.RESULTS / "rebase-parity.json")
    assert parity["protocol_sha256"] == replay.PROTOCOL_SHA256
    expected = {str(row["seed"]): row["capture_sha256"] for row in evidence["pyrite"][::120]}
    for seed, file in ((20630000, "setup.json.gz"), (20631004, "crossing-control.json.gz")):
        hashes = replay._load(replay.RESULTS / file)["raw_sha256"]
        expected[str(seed)] = hashes["pyrite.json.gz"]
        expected[f"{seed}-veto"] = hashes["pyrite-veto.json.gz"]
    assert len(expected) == 12
    assert parity["identical_capture_sha256"] == expected
