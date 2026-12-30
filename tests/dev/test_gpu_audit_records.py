"""Check the GPU evidence and viewer offline, without timing assertions in CI."""

import csv
import json
import math
from collections import defaultdict
from itertools import pairwise
from statistics import median

import pytest

from checks.gpu_algorithms import explore
from checks.gpu_algorithms.workloads import CONTINUUM

_MEASURED = "80afaf719a25"
_ROTATED = "948a95684fe1"
_SMALL_CARD = "455fa71a6120"


def _key(row):
    return tuple(row[k] for k in ("backend", "real", "transport", "phase", "case", "seed"))


def test_measured_controls_match_untouched_main_and_each_other():
    original = explore.read_rows("main")
    refs = {_key(row): row for row in original}
    assert len(refs) == len(original) == 2 * 47
    assert {row["backend"] for row in original} == {"cuda", "rocm"}
    assert all(row["revision"].startswith("1c0bd98947ef") for row in original)
    assert all(len(row["times_ms"]) == 3 for row in original)
    tracks = defaultdict(dict)
    for row in explore.read_rows("rotated"):
        assert row["revision"].startswith(_ROTATED)
        key, track = _key(row), row["track"]
        if track == "continuum":
            continue  # This control already uses fast line scoring.
        assert row["device"] == refs[key]["device"]
        assert row["signatures"]["base"] == refs[key]["signature"], (key, track)
        assert track not in tracks[key]
        tracks[key][track] = row
    assert tracks.keys() == refs.keys()
    covered = {
        backend: {(key[1:], t) for key, group in tracks.items() if key[0] == backend for t in group}
        for backend in ("cuda", "rocm")
    }
    assert len(covered["cuda"]) == 78
    assert covered["cuda"] == covered["rocm"]
    for records in tracks.values():
        if "fast" in records and "combined" in records:
            assert records["combined"]["signatures"] == records["fast"]["signatures"]
        inputs = [r["decision_signatures"] for r in records.values()]
        assert all(d == inputs[0] for d in inputs)
    for backend in ("cuda", "rocm"):
        for real in ("float32", "float64"):
            quickstart = next(
                records
                for (device, dtype, _, phase, case, _), records in tracks.items()
                if (device, dtype, phase, case) == (backend, real, "case", "quickstart")
            )
            assert set(quickstart) == {"standard", "fast", "combined"}
            fast = quickstart["fast"]["work"]
            assert set(quickstart["standard"]["decision_signatures"]) == {
                "cxr",
                "brem",
                "characteristic",
            }
            assert fast["base"]["histories"] == fast["trial"]["histories"]
            assert 0 < fast["trial"]["fast_cells"] < fast["trial"]["fast_full_cells"]


def test_recorded_standard_savings_exercise_the_intended_work():
    for row in explore.read_rows("rotated") + explore.read_rows("t400"):
        if row["track"] != "standard":
            continue
        before, after = row["work"]["base"], row["work"]["trial"]
        name = row["case"]
        if name == "quickstart":
            assert 0 < after["reused_histories"] and 0 < after["reused_rows"]
            assert after["completions"] == 1 < before["completions"]
            assert after["histories"] + after["reused_histories"] < before["histories"]
            assert after["monitor_brem"] < before["monitor_brem"]
        elif name.startswith("wide-") and row["real"] == "float32":
            assert 0 < after["continuum_searches"] * 2 == before["continuum_searches"]
        elif name == "lines":
            assert before["rate_rows"] == 65_536 and after["rate_rows"] == 4
        elif name == "continuous":
            assert before["rate_rows"] == after["rate_rows"] == 65_536
        elif name.startswith("axial"):
            assert 0 < after["draw_launches"] < before["draw_launches"]


def _rows(name):
    with (explore.HERE / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_scheduling_guards_keep_both_monitors_and_all_segments():
    cases = defaultdict(set)
    savings = defaultdict(list)
    for row in _rows("schedules"):
        if not row["revision"].startswith(_MEASURED):
            continue  # Deliberate counterexamples before the material guard.
        key = row["backend"], row["real"]
        case = tuple(row[k] for k in ("case", "limit", "policy", "seed"))
        assert case not in cases[key]
        cases[key].add(case)
        assert not row["changed"], (key, case)
        assert len(row["decision_signature"]) == 64
        after = int(row["trial_histories"])
        assert after > 0
        savings[key].append(int(row["earlier_histories"]) - after)
    assert len(cases) == 4
    assert len(cases["rocm", "float32"]) == 72
    assert all(group == cases["rocm", "float32"] for group in cases.values())
    assert all(min(group) > 0 for group in savings.values())


def test_short_launch_counterexamples_and_final_retries():
    stages = defaultdict(list)
    final = defaultdict(set)
    for row in _rows("restart-guards"):
        stage = row["stage"]
        stages[stage].append(row)
        if stage.endswith("-final"):
            assert row["revision"] == _MEASURED
            case = tuple(row[k] for k in ("real", "case", "seed", "target", "brem_limit"))
            assert case not in final[row["device"], stage]
            final[row["device"], stage].add(case)
        if stage.endswith(("-final", "-retry")):
            assert row["same_output"] == "1" and not row["changed_inputs"]
    assert sum(r["same_output"] == "0" for r in stages["fp64-open"]) == 6
    mixed = stages["mixed-open"] + stages["more-open"]
    assert len(mixed) == 160 and all(r["same_output"] == "1" for r in mixed)
    assert sum(r["changed_inputs"] == "cxr" for r in mixed) == 28
    for device in ("rtx5080", "radeon8060s"):
        for stage, count in (("mixed-final", 120), ("more-final", 40), ("slab-final", 72)):
            assert len(final[device, stage]) == count
            assert final[device, stage] == final["rtx5080", stage]
        failed = [
            r
            for r in stages["silicon-open"]
            if r["device"] == device and r["changed_inputs"] == "characteristic"
        ]
        assert sum(r["real"] == "float64" for r in failed) == 12
        assert sum(r["real"] == "float32" for r in failed) == 3
        assert all(r["case"] == "thick-si" and r["same_output"] == "0" for r in failed)


def test_fp64_pilots_cover_prefix_tiles_and_the_first_restart():
    verified = [r for r in _rows("prefix-tiles") if r["stage"] == "verified"]
    assert len(verified) == 2 * 2 * 24
    assert all(r["same_output"] == "1" and not r["changed_inputs"] for r in verified)
    restarts = explore.read_rows("fp64-restart")
    assert len(restarts) == 2 * 2 * 2 * 2
    for row in restarts:
        assert row["signatures"]["full"] == row["signatures"]["half"]
        assert row["histories"]["full"] - row["histories"]["half"] == 3526
        assert all(len(arm) == 7 for arm in row["times_ms"].values())


def _check_errors(metric):
    assert max(metric["l1"], metric["over_peak"], abs(metric["integral_bias"])) <= 1e-6
    assert 0 <= metric["strong"] <= metric["active"] <= 1e-4
    assert metric["negatives"] == metric["peak_shift_eV"] == 0


@pytest.mark.parametrize(
    ("name", "pairs"),
    [
        ("paired", 5),
        ("sensitivity", 1),
        ("t400", 5),
        ("grid-scan", 5),
        ("continuum", 5),
        ("replication", 25),
        ("timing-noise", 100),
        ("rotated", 24),
        ("quickstart-seeds", 1),
    ],
)
def test_recompute_gpu_timings_and_numerical_limits(name, pairs):
    records = explore.read_rows(name)
    assert records
    for row in records:
        revision = _SMALL_CARD if "T400" in row["device"] else _MEASURED
        if name in ("rotated", "quickstart-seeds"):
            assert row["rotate"] == (name == "rotated")
            assert bool(row["seed_offset"]) == (name == "quickstart-seeds")
            revision = _ROTATED
        assert row["revision"].startswith(revision)
        assert row["warmups"] == 2
        for arm in ("base", "trial"):
            samples = row["times_ms"][arm]
            expected = 1 if row.get("seed_offset") else pairs
            if name == "rotated" and _key(row)[1:5] == ("float64", "fp64", "case", "quickstart"):
                expected = 8
            assert len(samples) == expected and all(math.isfinite(t) and t > 0 for t in samples)
            assert median(samples) == row["median_ms"][arm]
            assert row["work"][arm]["device_peak_in_use_bytes"] > 0
        times, digests = row["median_ms"], row["signatures"]
        assert times["base"] / times["trial"] == pytest.approx(row["speedup"])
        if "combined" in row["accuracy"]:
            _check_errors(row["accuracy"]["combined"])
        assert not row["work"]["base"].get("sampled_continua")
        if row["track"] != "continuum":
            assert not row["work"]["base"].get("fast_batches")
        if row["track"] == "standard" or row["case"] in ("explicit", "selection", "boundary"):
            assert digests["base"] == digests["trial"]
            assert not row["accuracy"]["changed"]
            assert not row["work"]["trial"].get("fast_batches")
        else:
            allowed = set()
            if row["track"] != "continuum":
                allowed.add("spec")
                _check_errors(row["accuracy"]["lines"])
            if row["work"]["trial"].get("sampled_continua"):
                allowed.update(("brem", "brem_wide"))
                _check_errors(row["accuracy"]["continuum"])
                if "brem" in row["accuracy"]["changed"]:
                    _check_errors(row["accuracy"]["resampled"])
            assert set(row["accuracy"]["changed"]) <= allowed


def test_continuum_work_and_support_controls():
    standard = {
        (r["device"], r["case"]): r
        for r in explore.read_rows("paired")
        if r["real"] == "float64" and r["track"] == "fast" and r["case"] in CONTINUUM
    }
    inputs = defaultdict(set)
    for row in explore.read_rows("continuum"):
        assert row["track"] == "continuum"
        device, case = row["device"], row["case"]
        entry = case, row["seed_offset"]
        assert entry not in inputs[device]
        inputs[device].add(entry)
        before, after = row["work"]["base"], row["work"]["trial"]
        assert before["fast_batches"] == after["fast_batches"]
        if case == "wide-hopg":
            assert not after.get("sampled_continua")
            assert after["continuum_cells"] == before["continuum_cells"]
            assert row["signatures"]["base"] == row["signatures"]["trial"]
        else:
            assert 0 < after["continuum_nodes"] < before["continuum_nodes"]
            assert 0 < after["continuum_cells"] < before["continuum_cells"]
            assert after["sampled_continua"] == 1
        if not row["seed_offset"] and "T400" not in device:
            fast = standard[device, case]
            assert fast["signatures"]["trial"] == row["signatures"]["trial"]
    assert len(inputs) == 3
    for group in inputs.values():
        assert group == {(case, offset) for case in CONTINUUM for offset in (0, 101, 283)}
    sweep = explore.read_rows("continuum-sweep")
    assert len(sweep) == 40 and all(r["same_support"] for r in sweep)
    assert sum(not r["operations"]["bypass"] for r in sweep) == 25
    for row in sweep:
        _check_errors(row["error"])


def test_isolated_continuum_calls_match_the_complete_runs():
    cases = {
        (r["backend"], r["case"]): r
        for r in explore.read_rows("continuum")
        if not r["seed_offset"] and "T400" not in r["device"]
    }
    for row in explore.read_rows("continuum-kernel"):
        assert row["revision"].startswith(_MEASURED)
        case = cases.pop((row["backend"], row["case"]))
        assert row["seed"] == case["seed"]
        assert row["real"] == case["real"] == "float64"
        assert set(row["times_ms"]) == {"base", "trial", "plan"}
        for samples in row["times_ms"].values():
            assert len(samples) == 25 and all(math.isfinite(t) and t > 0 for t in samples)
        selected = sum(row["selected"])
        for arm, nodes in (("base", row["nodes"]), ("trial", selected or row["nodes"])):
            assert case["work"][arm]["continuum_nodes"] == nodes
            assert case["work"][arm]["continuum_cells"] == row["rows"] * nodes
        _check_errors(row["errors"])
        if selected:
            assert row["errors"] == case["accuracy"]["continuum"]
        else:
            assert row["case"] == "wide-hopg" and not any(row["errors"].values())
    assert not cases


def test_table_admission_on_the_same_small_card():
    cases = defaultdict(dict)
    for row in explore.read_rows("admission"):
        assert row["policy"] == "balanced"
        assert "T400" in row["device"]
        assert row["revision"] not in cases[row["case"]]
        cases[row["case"]][row["revision"]] = row
    assert set(cases) == {"preview", "quickstart"}
    for case, measured in cases.items():
        old, new = sorted(measured.values(), key=lambda r: "refusal" not in r)
        assert old["revision"].startswith("1c0bd98947ef")
        for k in ("device", "seed", "budget", "reflections", "tabulation_points"):
            assert old[k] == new[k]
        assert old["bytes_for_call"] > new["budget"] >= new["bytes_for_call"]
        saving = 2 * 4 * new["reflections"] * (new["tabulation_points"] - 1)
        assert old["bytes_for_call"] - new["bytes_for_call"] == saving
        assert "CXR line tables" in old["refusal"]
        assert new["streamed"] and new["n_segments"] == 127_018
        if case == "quickstart":
            fast = next(
                row
                for row in explore.read_rows("t400")
                if row["case"] == case and row["real"] == "float32"
            )
            assert (fast["track"], fast["real"]) == ("fast", "float32")
            assert fast["signatures"]["base"] == new["signature"]

    warm = {
        row["real"]: row["signatures"]
        for row in explore.read_rows("t400")
        if row["case"] == "quickstart"
    }
    assert set(warm) == {"float32", "float64"}
    axis = set()
    for row in explore.read_rows("axis-admission"):
        assert row["device"] == "t400"
        if row["status"] == "refused":
            assert row["hkl"] == 8192 and row["table_bytes"] > row["device_budget_bytes"]
            continue
        assert row["status"] == "ok"
        assert row["hkl"] == 160 and row["per_call"] == 8192
        assert row["table_bytes"] < row["device_budget_bytes"]
        assert row["segments"] == 127_018
        axis.add((row["case"], row["math"], row["real"]))
        if row["case"] == "quickstart" and row.get("times_ms"):
            arm = "trial" if row["math"] == "fast" else "base"
            assert row["signature"] == warm[row["real"]][arm]
        for differences in row.get("changed", {}).values():
            assert all(
                key.startswith(("_adaptive_route.", "_streamed_line_grid_pass."))
                or key in {"line_grid_diagnostic.cache", "line_grid_resolved.cache"}
                for key in differences
            )
    assert axis == {
        (case, mode, real)
        for case in ("preview", "quickstart")
        for mode in ("reproducible", "fast")
        for real in ("float32", "float64")
    }


def test_longer_timings_repeat_the_same_scientific_comparison():
    trials = explore.read_rows("paired") + explore.read_rows("continuum")
    baseline = {
        (_key(row), row["track"]): row
        for row in trials
        if not row["seed_offset"] and "T400" not in row["device"]
    }
    repeats = explore.read_rows("replication")
    noise = explore.read_rows("timing-noise")
    rotated = explore.read_rows("rotated")
    assert len(rotated) == len(baseline) == 2 * 83
    assert {(_key(r), r["track"]) for r in rotated} == baseline.keys()
    for row in repeats + noise + rotated:
        control = baseline[_key(row), row["track"]]
        assert row["signatures"] == control["signatures"]
        assert row["decision_signatures"] == control["decision_signatures"]
        assert row["accuracy"] == control["accuracy"]
    coverage = defaultdict(set)
    for row in repeats:
        cases = coverage[row["backend"]]
        case = _key(row)[1:], row["track"]
        assert case not in cases
        cases.add(case)
    assert len(coverage["cuda"]) == 29
    assert coverage["cuda"] == coverage["rocm"]
    assert len(noise) == 8
    silicon = {
        (name, track)
        for name in ("wide-silicon", "smooth-silicon")
        for track in ("standard", "combined", "continuum")
    }
    controls = {("explicit", "fast"), ("wide-hopg", "continuum")}
    assert all(r["backend"] == "cuda" and r["real"] == "float64" for r in noise)
    assert {(r["case"], r["track"]) for r in noise} == silicon | controls


def test_case_blocks_exercise_the_pool_cadence_and_match_the_original_seed():
    references = {
        (r["backend"], r["real"], r["case"]): r["signatures"]["trial"]
        for r in explore.read_rows("rotated")
        if r["track"] == "fast"
    }
    schedules = defaultdict(dict)
    for row in explore.read_rows("pool-cadence"):
        assert len(row["times_ms"]) == len(row["end_bytes"]) == 64
        assert all(math.isfinite(t) and t > 0 for t in row["times_ms"])
        assert row["peak"] >= max(row["end_bytes"]) > 0
        every = row["every"]
        assert row["released"] == list(range(every, 65, every))
        if row["revision"].startswith(_ROTATED):
            assert row["backend"] == "cuda"
            assert row["reuse_bytes"] == (1 << 30 if every == 64 else 0)
        else:
            assert row["revision"].startswith(_MEASURED)
        for name in row["cases"]:
            expected = references[row["backend"], row["real"], name]
            assert row["signatures"][name] == expected
        group = schedules[row["revision"], row["backend"], row["schedule"]]
        assert row["run"] not in group
        group[row["run"]] = every
    assert len(schedules) == 9
    assert all(group == {0: 8, 1: 64, 2: 64, 3: 8} for group in schedules.values())


def test_serial_controls_use_the_same_workloads_as_the_rotated_pairs():
    references = {
        (r["case"], r["track"]): r["signatures"]
        for r in explore.read_rows("rotated")
        if r["backend"] == "cuda" and r["real"] == "float64" and r["phase"] == "case"
    }
    groups = defaultdict(dict)
    for row in explore.read_rows("case-batches"):
        assert row["revision"].startswith(_ROTATED)
        assert row["backend"] == "cuda" and row["real"] == "float64"
        assert len(row["times_ms"]) == 64
        assert all(math.isfinite(t) and t > 0 for t in row["times_ms"])
        key = row["case"], row["track"]
        assert row["signature"] == references[key][row["arm"]]
        assert row["run"] not in groups[key]
        groups[key][row["run"]] = row["arm"]
    coarse = {"hopg", "silicon", "mos2"}
    silicon = {"wide-silicon", "smooth-silicon"}
    assert groups.keys() == (
        {(name, "standard") for name in coarse | silicon | {"wide-hopg", "smooth-mos2"}}
        | {(name, "combined") for name in coarse}
        | {(name, "continuum") for name in silicon | {"wide-hopg"}}
        | {("explicit", "fast")}
    )
    order = {0: "base", 1: "trial", 2: "trial", 3: "base"}
    assert all(group == order for group in groups.values())


def test_64_case_sweeps_match_both_the_main_and_production_controls():
    seeds = [1, 102, 284, 368, 482, 710, 948, 1298]
    controls = defaultdict(dict)
    for row in explore.read_rows("rotated") + explore.read_rows("quickstart-seeds"):
        if (
            row["case"] == "quickstart"
            and row["phase"] == "case"
            and row["real"] == "float32"
            and row["track"] in ("standard", "combined")
        ):
            controls[row["backend"], row["seed"]][row["track"]] = row
    assert set(controls) == {(v, s) for v in ("cuda", "rocm") for s in seeds}
    for pair in controls.values():
        base, fast = pair["standard"], pair["combined"]
        assert base["signatures"]["trial"] == fast["signatures"]["base"]
        assert base["decision_signatures"] == fast["decision_signatures"]

    batches = set()
    for row in explore.read_rows("series"):
        vendor, mode = row["backend"], row["mode"]
        expected = "1c0bd98947ef" if mode == "original" else _ROTATED
        assert row["revision"].startswith(expected)
        assert row["seeds"] == seeds and row["warmups"] == 2
        interval = 64 if vendor == "cuda" and mode != "original" else 8
        assert row["released"] == list(range(interval, 65, interval))
        assert row["peak"] > 0
        assert len(row["times_ms"]) == 64
        assert all(math.isfinite(t) and t > 0 for t in row["times_ms"])
        arm = "trial" if mode == "fast" else "base"
        assert row["signatures"] == [
            controls[vendor, seed]["combined"]["signatures"][arm] for seed in seeds
        ]
        batch = vendor, mode, row["rep"]
        assert batch not in batches
        batches.add(batch)
    assert batches == {
        (vendor, mode, rep)
        for vendor in ("cuda", "rocm")
        for mode in ("original", "reproducible", "fast")
        for rep in (0, 1)
    }


def _viewer_data():
    payload = explore.render().split('type="application/json">', 1)[1].split("</script>", 1)[0]
    return json.loads(payload)


def test_viewer_includes_seed_checks_and_separates_atomic_scatter():
    data = _viewer_data()
    baseline = {(_key(r), r["track"]) for r in data["paired"]}
    rescanned = {(_key(r), r["track"]) for r in data["grid-scan"]}
    assert len(rescanned) == 2 * 6 and rescanned < baseline
    offsets = defaultdict(list)
    for row in data["sensitivity"]:
        seed = row["seed"] - row["seed_offset"]
        case = (_key(dict(row, seed=seed)), row["track"])
        assert case in baseline
        offsets[case].append(row["seed_offset"])
    assert len(offsets) == 2 * 6
    assert all(sorted(group) == [101, 283, 367, 481, 709, 947, 1297] for group in offsets.values())
    assert {r["backend"] for r in data["repeatability"]} == {"cuda", "rocm"}
    for row in data["repeatability"]:
        assert row["real"] == "float32" and row["case"] == "explicit"
        assert not any(key == _key(row) for key, _ in baseline)
        for samples in row["samples"].values():
            assert len(samples) == 5
            for sample in samples:
                assert sample["windows"] > 0
                assert max(sample["lines"]["l1"], sample["lines"]["over_peak"]) <= 1e-12


def test_weak_bin_checks_include_all_positive_bins():
    groups = defaultdict(list)
    for row in _viewer_data()["wings"]:
        groups[row["backend"], row["real"], row["case"], row["seed"]].append(row)
    assert len(groups) == 2 * 2 * 8
    for samples in groups.values():
        samples.sort(key=lambda r: float(r["floor"]))
        assert [float(r["floor"]) for r in samples] == [0, 1e-12, 1e-9, 1e-6, 1e-3]
        all_bins = samples[0]
        assert int(all_bins["included"]) + int(all_bins["zeros"]) == int(all_bins["nodes"])
        for lower, higher in pairwise(samples):
            assert int(lower["included"]) >= int(higher["included"])
            assert float(lower["max_relative"]) >= float(higher["max_relative"]) >= 0
