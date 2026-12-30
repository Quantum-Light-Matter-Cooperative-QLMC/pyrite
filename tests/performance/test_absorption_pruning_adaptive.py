"""Fail closed before comparing through-write costs on fresh #1939 requests."""

from copy import deepcopy

import numpy as np
import pytest

from checks import absorption_pruning_adaptive_1939 as study


def _dispatch(rows):
    launches = sum((n + 65535) // 65536 for n in rows)
    return dict(
        spectrum_launches=launches,
        launches=launches,
        escape_geometry={"single": launches},
        threads=128,
        row_tile=65536,
        node_split=1,
        reciprocal=True,
        refusals={},
        p0_launches=0,
        p0_attenuation=False,
        p0_coefficients="",
        mixed_cells=False,
        mixed_attenuation=False,
        compound_launches=0,
        reduce_launches=0,
        scored_rows=sum(rows),
    )


def _auto(band):
    d = _dispatch([5_000_000])
    n = d["launches"]
    d.update(
        p0_attenuation=True,
        p0_launches=n,
        p0_attenuation_launches=n,
        p0_baseline_tiles=0,
        p0_coefficients="slope",
        spectrum_launches=0 if band else n,
        band_launches=n if band else 0,
    )
    return d


def _trial(variant="B", rows=5_000_000):
    reuse, ends = study.VARIANTS[variant]
    widths = np.diff((0, *(ends or study.STANDARD))).tolist()
    n = len(widths)
    keep = rows // 2
    hits = {"certificate_pieces": n - 1, "certificate_brackets:W": n - 1} if reuse else {}
    hits.update(rows=n - 1, geometry=n - 1, coverage=n - 1)
    return dict(
        variant=variant,
        n_segments=rows,
        setup=dict(
            blocks=[[width, rows, rows, keep] for width in widths],
            hits=hits,
            reuse=True,
            reuse_certificate=reuse,
            photon_stops=ends,
        ),
        certificate=dict(calls=n, elements=n, pieces=n * rows, table_builds=1),
        dispatch=_dispatch([keep] * n),
        pruning=dict(
            dielectric_brem_calls=n,
            policy=dict(threshold=1e-9, model="bremslib-final-continuum-pruning-v1"),
            admissions={"brem": dict(admitted=1, refused=0)},
            counts={
                "brem": dict(
                    calls=n,
                    items=rows * n,
                    kept=keep * n,
                    pairs=rows * sum(widths),
                    kept_pairs=keep * sum(widths),
                )
            },
            bypasses={},
        ),
    )


@pytest.mark.parametrize("variant", ["P", "C", "L", "B"])
def test_conditional_radius_checks_each_disjoint_slice_before_using_smaller_tile_count(variant):
    trial = _trial(variant)
    assert trial["dispatch"]["launches"] > 256
    p = np.ones(3814)
    low, high = study.certified_interval(p, 1e-8 * p, trial)
    assert np.all(low <= p)
    assert np.all(high >= p + 1e-8)
    assert np.all(high - p <= 1e-6)


@pytest.mark.parametrize(
    "problem",
    [
        "width",
        "before",
        "after",
        "calls",
        "bypass",
        "tiles",
        "hits",
        "bound",
        "rounding",
        "negative",
        "raw_cap",
    ],
)
def test_bad_primary_evidence_cannot_admit_the_fast_route(problem):
    row = _trial(rows=256 * 65536 + 1) if problem == "raw_cap" else _trial()
    p = np.ones(3814)
    c = np.zeros_like(p)
    if problem == "width":
        row["setup"]["blocks"][0][0] -= 1
        row["setup"]["blocks"][1][0] += 1
    if problem == "before":
        row["setup"]["blocks"][0][2] += 1
    if problem == "after":
        row["setup"]["blocks"][0][3] -= 1
    if problem == "calls":
        row["certificate"]["calls"] -= 1
    if problem == "bypass":
        row["pruning"]["bypasses"]["brem"] = 1
    if problem == "tiles":
        row["dispatch"]["launches"] -= 1
    if problem == "hits":
        row["setup"]["hits"].clear()
    if problem == "bound":
        c[1] = 1.01e-6
    if problem == "rounding":
        c[1] = 1e-6
    if problem == "negative":
        p[0] = -1
    with pytest.raises(ValueError, match=r"partition|evidence|dispatch|allowance|bound|audit"):
        study.certified_interval(p, c, row)


def test_realized_stop_and_moments_must_match_but_wall_clock_is_per_arm():
    row = dict(
        realized_electrons=512,
        realized_electrons_brem=512,
        statistics_limited=True,
        stop_reason="max_electrons",
        statistics={"brem": {"mean": 0.2, "elapsed_s": 42.0, "figure_of_merit": 0.2}},
    )
    other = deepcopy(row)
    other["statistics"]["brem"].update(elapsed_s=43.0, figure_of_merit=0.3)
    study.compare_sampling(row, other)
    other["statistics"]["brem"]["mean"] += 1e-8
    with pytest.raises(ValueError, match="monitor"):
        study.compare_sampling(row, other)
    with pytest.raises(ValueError, match="monitor"):
        study.compare_sampling(row, dict(row, realized_electrons_brem=256))


def test_live_policy_matches_its_archive_without_ignoring_a_changed_band():
    import json

    live = dict(precision=study.policy("total").to_dict(), statistics={})
    archive = json.loads(json.dumps(live))
    study.compare_sampling(live, archive)
    archive["precision"]["band_eV"][0] += 1
    with pytest.raises(ValueError, match="monitor"):
        study.compare_sampling(live, archive)


def test_calibration_requires_seven_wins_five_percent_and_independent_numerical_audits():
    records = [dict(P=10.0, C=9.6, L=9.4, B=9.0) for _ in range(8)]
    assert study.choose_layout(records, set()) == "B"
    assert study.choose_layout(records, {"B"}) == "L"
    records[0]["L"] = records[1]["L"] = 11.0
    assert study.choose_layout(records, {"B"}) == "P"
    with pytest.raises(ValueError, match="calibration"):
        study.choose_layout(records[:-1], set())
    with pytest.raises(ValueError, match="finalist"):
        study.choose_layout(records, {"P", "C", "L", "B"})


def test_gpu_launcher_import_is_separate_from_calibration_and_requests(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from checks import absorption_pruning_requests_1939 as driver

    name = "pyrite.montecarlo.transport._jit_launch"
    events = []
    pool = SimpleNamespace(used_bytes=iter([1024, 1536]).__next__)

    def load(module):
        events.append(module)
        return SimpleNamespace(__file__=__file__)

    def calibrate(root, _):
        events.append("calibration")
        assert (root / "import.json").is_file()
        raise RuntimeError("calibration reached")

    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "auto")
    monkeypatch.setattr(driver, "REAL", np.float64)
    monkeypatch.setattr(driver, "xp", SimpleNamespace(get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(driver, "sync", lambda: events.append("sync"))
    monkeypatch.setattr(driver, "import_module", load)
    monkeypatch.setattr(driver, "perf_counter", iter([3.0, 3.125]).__next__)
    monkeypatch.setattr(driver, "calibration", calibrate)
    monkeypatch.setattr(driver, "BACKEND", SimpleNamespace(name="cpu"))
    with pytest.raises(ValueError, match="requires pinned"):
        driver.run(tmp_path, None)
    assert not events
    monkeypatch.setattr(driver, "BACKEND", SimpleNamespace(name="cuda"))
    with pytest.raises(RuntimeError, match="calibration reached"):
        driver.run(tmp_path, None)
    assert events == [name, "sync", "calibration"]
    assert json.loads((tmp_path / "import.json").read_text()) == dict(
        module=name,
        present=name in sys.modules,
        source=driver.file_sha256(__file__),
        before=1024,
        after=1536,
        seconds=0.125,
    )


def test_live_fallback_only_for_refused_certificate_on_the_same_prefix(monkeypatch):
    import os

    from checks import absorption_pruning_requests_1939 as driver

    case, transport = {}, object()
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "auto")
    monkeypatch.setattr(driver, "sync", lambda: None)
    events = []

    def reject(score, base, tp, record):
        assert base is case and tp is transport
        events.append(("pruned", os.environ["PYRITE_BREM_FP64_FUSED"]))
        raise driver.CertificateRefused("layout refused")

    def full(base, tp):
        assert base is case and tp is transport
        events.append(("full", os.environ["PYRITE_BREM_FP64_FUSED"]))
        return "unpruned"

    row = dict(variant="P")
    monkeypatch.setattr(driver, "pruned", reject)
    assert driver.final_score(full, case, transport, row) == "unpruned"
    assert row["fallback"] == "layout refused" and "fallback_dispatch" in row
    assert events == [("pruned", "fp64"), ("full", "fp64")]
    assert os.environ["PYRITE_BREM_FP64_FUSED"] == "auto"

    def broken(*args):
        raise RuntimeError("unrelated scoring error")

    monkeypatch.setattr(driver, "pruned", broken)
    with pytest.raises(RuntimeError, match="unrelated"):
        driver.final_score(full, case, transport, dict(variant="L"))
    assert len(events) == 2
    assert os.environ["PYRITE_BREM_FP64_FUSED"] == "auto"


def _output():
    from scripts.reliable_precision.fixtures import tungsten_slab

    grid = tungsten_slab(512, energy_keV=1000.0, thickness_ang=1e7)["E_grid_brem"]
    return dict(
        E_grid=grid,
        E_grid_brem=grid,
        spec=np.zeros_like(grid),
        spec_characteristic=np.zeros_like(grid),
        brem=np.ones_like(grid),
        brem_wide=np.ones_like(grid),
    )


def test_independent_full_score_and_fallback_are_checked_separately():
    full = _output()
    candidate = {**full, "brem_omission_bound": np.zeros(3814)}
    row = _trial()
    assert study.audit_score(row, candidate, full, full, 5_000_000)["auto_gate"] == 0
    wrong = {**full, "brem_wide": full["brem_wide"] + 1e-10}
    with pytest.raises(ValueError, match="outside the conditional interval"):
        study.audit_score(row, candidate, full, wrong, 5_000_000)
    with pytest.raises(ValueError, match="raw row count"):
        study.audit_score(row, candidate, full, full, 5_000_001)
    fallback = dict(fallback="refused", fallback_dispatch=_dispatch([5_000_000]))
    assert study.audit_score(fallback, full, full, full, 5_000_000) == dict(auto_gate=0)
    with pytest.raises(ValueError, match="fallback differs"):
        study.audit_score(fallback, full, full, wrong, 5_000_000)
    with pytest.raises(ValueError, match="fallback differs"):
        study.audit_score(fallback, candidate, full, full, 5_000_000)


def test_geometry_can_split_segments_without_adding_primary_histories():
    # Frozen W 1 MeV geometry has 113 more affine pieces than transport rows.
    row = _trial(rows=2_311_600)
    row["n_segments"] = 2_311_487
    for block in row["setup"]["blocks"]:
        block[1] = row["n_segments"]
    full = _output()
    candidate = {**full, "brem_omission_bound": np.zeros(3814)}
    assert study.audit_score(row, candidate, full, full, 2_311_600)["auto_gate"] == 0
    with pytest.raises(ValueError, match="raw row count"):
        study.audit_score(row, candidate, full, full, 2_311_487)
    row["setup"]["blocks"][-1][1] += 1
    with pytest.raises(ValueError, match="population evidence"):
        study.audit_score(row, candidate, full, full, 2_311_600)


def _sampling():
    import json

    from pyrite.montecarlo.runner.adaptive import decision_points

    return dict(
        precision=json.loads(json.dumps(study.policy("L").to_dict())),
        observables=["brem"],
        band_eV=list(study.BANDS["L"]),
        transport_core="cuda",
        checks=len(list(decision_points(128, 512, 0.1))),
        realized_electrons=512,
        realized_electrons_brem=512,
        statistics_limited=True,
        stop_reason="max_electrons",
        statistics={
            "brem": dict(
                n_electrons=512,
                independent_unit="original_primary_history",
                variance_guard={"state": "bypassed"},
                requested_variance_guard_pass=None,
                monitored_only=False,
                current_stop_rule_pass=False,
                relative_se=0.11,
                passes={"relative_se": False},
            )
        },
    )


def test_capped_request_requires_complete_unchanged_monitor_evidence():
    record = _sampling()
    study.check_monitor(record, "L")
    for key, value in (
        ("checks", 1),
        ("statistics_limited", False),
        ("realized_electrons_brem", 128),
        ("observables", ["characteristic"]),
        ("band_eV", list(study.BANDS["total"])),
    ):
        with pytest.raises(ValueError, match="primary-monitor"):
            study.check_monitor({**record, key: value}, "L")
    record["statistics"]["brem"]["requested_variance_guard_pass"] = True
    with pytest.raises(ValueError, match="primary-monitor"):
        study.check_monitor(record, "L")


@pytest.mark.parametrize("math_mode", ["reproducible", "fast"])
def test_triplet_readback_requires_metadata_source_and_spectra(tmp_path, math_mode):
    from checks import absorption_pruning_requests_1939 as driver

    fields = _output()
    import json

    scores = np.r_[np.zeros(511), 1.0]
    sampling = study.run_stopping_rule(
        study.policy("L"), lambda a, b, _: {"brem": scores[a:b]}, chunk=512
    )
    sampling = json.loads(json.dumps({**sampling, "transport_core": "cuda"}))
    stream, seed, _, _ = study.source({}, dict(method="iid", seed=study.SEED), 11)
    identity = study.expected_case("L", seed, math_mode=math_mode)
    row = dict(order="APF", offset=11)
    for k in "APF":
        r = row[k] = _trial() if k == "P" else dict(variant=k, dispatch=_dispatch([5_000_000]))
        if k == "A":
            r["dispatch"] = _auto(False)
        r.update(
            stream=stream,
            weight=1.0,
            case=identity,
            transport_seconds=2.0,
            final_seconds=1.0,
            primary_scores=scores.tolist(),
            transport_ranges=[[0, 512]],
            eta=0.2,
            hit_frac=1.0,
            n_segments=5_000_000,
            monitor=_auto(True),
            recovery=dict(_recovery_path="device_spectrum"),
            sampling=sampling,
        )
        values = {**fields}
        if k == "P":
            values["brem_omission_bound"] = np.zeros(3814)
        driver.write_output(tmp_path / f"11-{k}.npz", values, r)
        path = tmp_path / f"11-{k}.json"
        path.write_text(driver.dump(r))
        r.update(seconds=4.0, inputs="all transport inputs")
        r["metadata_sha256"] = driver.file_sha256(path)

    def audit():
        return study.audit_pair(tmp_path, row, "L", 11, "B", math_mode=math_mode)

    result = audit()
    assert result["status"] == "max_electrons"
    if math_mode == "fast":
        with pytest.raises(ValueError, match="mismatched source"):
            study.audit_pair(tmp_path, row, "L", 11, "B")
    with pytest.raises(ValueError, match="mismatched source"):
        study.audit_pair(tmp_path, row, "L", 10, "B")
    with pytest.raises(ValueError, match="incomplete attempts"):
        study.audit_requests(tmp_path, [row], "L", "B")
    (tmp_path / "11-P.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact digest"):
        audit()
    (tmp_path / "11-F.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata digest"):
        audit()


@pytest.mark.parametrize("band", [False, True])
def test_requested_auto_alone_does_not_prove_execution(band):
    dispatch = _auto(band)
    study.check_auto(dispatch, band=band)
    for key, value in (("p0_launches", 0), ("refusals", {"workload": 1}), ("p0_baseline_tiles", 1)):
        with pytest.raises(ValueError, match="production auto"):
            study.check_auto({**dispatch, key: value}, band=band)


def _split_trial(rows):
    r = _trial(rows=rows)
    r["setup"]["blocks"] *= 2
    for group in (r["setup"]["hits"], r["certificate"], r["pruning"]["counts"]["brem"]):
        for k in group:
            group[k] *= 2
    r["pruning"]["admissions"]["brem"]["admitted"] = 2
    r["pruning"]["dielectric_brem_calls"] *= 2
    r["dispatch"] = _dispatch([b[3] for b in r["setup"]["blocks"]])
    r["n_segments"] *= 2
    return r


def test_electron_partition_charges_additions_across_population_blocks():
    r = _split_trial(128 * 65536)
    p = np.ones(3814)
    study.certified_interval(p, 1e-9 * p, r)
    r["n_segments"] -= 1
    with pytest.raises(ValueError, match="population"):
        study.certified_interval(p, 1e-9 * p, r)
    with pytest.raises(ValueError, match="tile budget"):
        study.certified_interval(p, 1e-9 * p, _split_trial(128 * 65536 + 1))


@pytest.mark.parametrize("resource", ["host", "device"])
def test_streamed_route_leaves_an_admission_record_before_any_final_score(
    tmp_path, monkeypatch, resource
):
    import json

    from checks import absorption_pruning_requests_1939 as driver
    from pyrite.montecarlo.runner.adaptive import STREAMED_ROUTE_KEY
    from pyrite.montecarlo.runner.host_admission import StreamedAdaptiveRoute

    def route(case, *, transport_core, keep_segments_on_device):
        assert keep_segments_on_device == (resource == "device")
        assert case.get("math") == "fast"
        # Use the byte counts from the Radeon warmup probe (job 26120).
        switch = StreamedAdaptiveRoute(759, 2_938_686_835, 2_407_193_396, resource)
        return driver.case_driver._spectrum_with_recovery(case, {STREAMED_ROUTE_KEY: switch}, False)

    monkeypatch.setattr(driver, "sync", lambda: None)
    monkeypatch.setattr(driver.runner, "run_case", route)
    tables = driver.case_table_markers(
        driver.tungsten_slab(512, energy_keV=1000.0, thickness_ang=1e7)
    )
    row = dict(order="AFP", offset=30)
    with pytest.raises(ValueError, match="stream"), driver.attempt(tmp_path, row, "A"):
        driver.request(
            tmp_path,
            "total",
            30,
            "A",
            "B",
            tables,
            math_mode="fast",
            keep_segments_on_device=resource == "device",
        )
    failure = json.loads((tmp_path / "attempts.jsonl").read_text().splitlines()[-1])
    assert failure["status"] == "failed"
    assert all(x in failure["error"] for x in (resource, "2938686835", "2407193396", "759"))
    assert not list(tmp_path.glob("*.npz"))


def test_failed_arm_cannot_disappear_from_an_otherwise_complete_archive(tmp_path):
    from checks import absorption_pruning_requests_1939 as driver

    row = dict(order="A", offset=0)
    with driver.attempt(tmp_path, row, "A"):
        row["A"] = dict(seconds=1.0)
    driver.append_round(tmp_path, row)
    assert study.read_rows(tmp_path) == [row]
    with (
        pytest.raises(RuntimeError, match="abort"),
        driver.attempt(tmp_path, dict(order="F", offset=1), "F"),
    ):
        raise RuntimeError("abort")
    with pytest.raises(ValueError, match=r"offset 1, arm F.*abort"):
        study.read_rows(tmp_path)


def test_first_warmup_failure_is_reported_before_looking_for_completed_rounds(tmp_path):
    from checks import absorption_pruning_requests_1939 as driver

    with (
        pytest.raises(ValueError, match="streamed"),
        driver.attempt(tmp_path, dict(order="AFP", offset=30), "A"),
    ):
        raise ValueError("streamed")
    with pytest.raises(ValueError, match=r"offset 30, arm A.*streamed"):
        study.read_rows(tmp_path)


def test_early_stop_uses_the_realized_original_primary_prefix():
    from pyrite.montecarlo.runner.adaptive import run_stopping_rule

    scores = np.ones(512)
    sampling = run_stopping_rule(
        study.policy("total"), lambda a, b, _: {"brem": scores[a:b]}, chunk=512
    )
    n = sampling["realized_electrons"]
    assert n < 512
    row = dict(
        sampling=sampling, primary_scores=scores.tolist(), transport_ranges=[[0, 512], [0, n]]
    )
    study.replay_prefix(row, "total")
    row["primary_scores"][3] = 0.2
    with pytest.raises(ValueError, match="stop or statistics"):
        study.replay_prefix(row, "total")
    row["transport_ranges"].pop()
    with pytest.raises(ValueError, match="prefix replay"):
        study.replay_prefix(row, "total")


def test_retained_prefix_needs_a_matching_device_copy_instead_of_a_second_transport():
    scores = np.ones(512)
    sampling = study.run_stopping_rule(
        study.policy("total"), lambda a, b, _: {"brem": scores[a:b]}, chunk=512
    )
    n = sampling["realized_electrons"]
    assert 0 < n < 512
    row = dict(
        sampling=sampling,
        primary_scores=scores.tolist(),
        transport_ranges=[[0, 512]],
        n_segments=2 * n,
    )
    with pytest.raises(ValueError, match="prefix replay"):
        study.replay_prefix(row, "total")
    receipt = dict(primaries=512, segments=1024, kept_primaries=n, kept_segments=2 * n)
    row["prefix_reuse"] = receipt
    study.replay_prefix(row, "total")
    for change in (
        dict(transport_ranges=[[0, 512], [0, n]]),
        dict(primary_scores=scores[:n].tolist()),
        dict(prefix_reuse={**receipt, "primaries": 511}),
        dict(prefix_reuse={**receipt, "kept_primaries": n - 1}),
        dict(prefix_reuse={**receipt, "kept_segments": 2 * n - 1}),
        dict(prefix_reuse={**receipt, "segments": 2 * n}),
        dict(prefix_reuse={**receipt, "segments": 2 * n + 512 - n - 1}),
        dict(prefix_reuse=None),
    ):
        with pytest.raises(ValueError, match="prefix"):
            study.replay_prefix({**row, **change}, "total")


def test_reference_case_identity_is_independent_of_ambient_fast_math(monkeypatch):
    from checks import absorption_pruning_requests_1939 as driver

    monkeypatch.setenv("PYRITE_MATH", "reproducible")
    expected = study.expected_case("total", 11)
    monkeypatch.setenv("PYRITE_MATH", "fast")
    assert study.expected_case("total", 11) == expected
    case = driver.tungsten_slab(512, energy_keV=1000.0, thickness_ang=1e7)
    case["adaptive_precision"] = study.policy("total").to_dict()
    tables = driver.case_table_markers(case)
    assert driver.case_content_key(case, xsgen_tables=tables) == expected
    fast = driver.tungsten_slab(512, energy_keV=1000.0, thickness_ang=1e7, math_mode="fast")
    fast["adaptive_precision"] = case["adaptive_precision"]
    key = driver.case_content_key(fast, xsgen_tables=tables)
    assert key == study.expected_case("total", 11, math_mode="fast") != expected


def test_repeat_must_use_the_selected_layout_and_registered_streams(tmp_path, monkeypatch):
    import json

    original = dict(backend="rocm", device="GPU", tables={}, lock="lock", cupy="c", numpy="n")
    reference = study.CALIBRATION_MANIFESTS["rocm"]
    pins = dict(
        **original,
        reference=reference,
        revision=study.REPEAT_REVISION,
        offsets={"total": 30, "L": 40},
        seed=study.SEED,
        layout="B",
    )
    (tmp_path / "pinned.env").write_text(f"CODE_SHA={study.REPEAT_REVISION}\n")
    (tmp_path / "job.sbatch").write_text("sample resident job")
    key = study.file_sha256(tmp_path / "job.sbatch")
    monkeypatch.setitem(study.REPEAT_BATCHES, key, (30, True))
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(pins))
    assert study.repeat_plan(tmp_path, original, reference, "B") == (pins, True)
    (tmp_path / "pinned.env").write_text("CODE_SHA=one CODE_SHA=two")
    with pytest.raises(ValueError, match="ambiguous deployment"):
        study.repeat_plan(tmp_path, original, reference, "B")
    (tmp_path / "pinned.env").write_text(f"export CODE_SHA={study.REPEAT_REVISION}\n")
    with pytest.raises(ValueError, match="repeat controls"):
        study.repeat_plan(tmp_path, original, reference, "C")
    for field, value in (
        ("device", "other"),
        ("reference", "other"),
        ("offsets", {"total": 0, "L": 10}),
        ("seed", study.SEED + 1),
        ("layout", "C"),
    ):
        path.write_text(json.dumps({**pins, field: value}))
        with pytest.raises(ValueError, match="repeat controls"):
            study.repeat_plan(tmp_path, original, reference, "B")
    path.write_text(json.dumps({**pins, "reference": "other"}))
    with pytest.raises(ValueError, match="repeat controls"):
        study.repeat_plan(tmp_path, original, "other", "B")
    (tmp_path / "job.sbatch").write_text("unknown")
    with pytest.raises(ValueError, match="repeat batch"):
        study.repeat_plan(tmp_path, original, reference, "B")


def test_resident_repeat_requires_one_device_receipt_per_scored_arm(tmp_path):
    log = tmp_path / "run.log"
    row = dict(order="AP", A=dict(n_segments=12), P=dict(n_segments=12))
    one = "RESIDENT 12 96 4096\n"
    log.write_text("total 30\n")
    study.check_placement(log, [row], False)
    log.write_text(one * 2)
    study.check_placement(log, [row], True)
    with pytest.raises(ValueError, match="placement"):
        study.check_placement(log, [row], False)
    for bad in ("", one * 2, "RESIDENT 11 88 4096\n", "RESIDENT 12 48 4096\n"):
        log.write_text(one + bad)
        with pytest.raises(ValueError, match="placement"):
            study.check_placement(log, [row], True)


def test_throughput_trace_binds_block_counts_to_headroom_and_scored_rows(tmp_path):
    import json

    path = tmp_path / "run.log"
    block = ["final", 8, 10_240, 1]
    monitored = [["monitor", 12, 10_240, 2], ["monitor", 12, 13_000, 1]]
    record = [*monitored, block, block]
    row = dict(
        order="A",
        A=dict(
            n_segments=8,
            transport_ranges=[[0, 6], [0, 4]],
            monitor={"compound_refusals": {"element_count": 2}},
            dispatch={"compound_refusals": {"element_count": 1}},
        ),
    )

    def write(trace, policy="throughput"):
        path.write_text(f"POLICY {policy} 20480 0.85 16\nBLOCKS {json.dumps(trace)}\n")

    write(record)
    study.check_block_trace(path, [row])
    write(record, "balanced")
    with pytest.raises(ValueError, match="policy"):
        study.check_block_trace(path, [row])
    for bad in (
        record[:-1],
        [*monitored, ["final", 9, 10240, 1], block],
        [*monitored, ["final", 8, 7000, 1], block],
        [["monitor", 12, 10240, 1], *record[1:]],
        [["monitor", 13, 10240, 2], *record[1:]],
        [*monitored, block, ["final", 8, 7000, 2]],
        [*monitored, ["final", 8, 21000, 1], block],
    ):
        write(bad)
        with pytest.raises(ValueError, match="block"):
            study.check_block_trace(path, [row])
    write(record)
    with pytest.raises(ValueError, match="block"):
        study.check_block_trace(path, [row, row])
    row["A"]["transport_ranges"].pop()
    with pytest.raises(ValueError, match="block"):
        study.check_block_trace(path, [row])
    row["A"]["prefix_reuse"] = dict(primaries=6, segments=12, kept_primaries=4, kept_segments=8)
    study.check_block_trace(path, [row])
    row["A"]["prefix_reuse"]["segments"] = 13
    with pytest.raises(ValueError, match="block"):
        study.check_block_trace(path, [row])


def test_throughput_counts_full_retry_after_a_partially_captured_sweep(tmp_path):
    import json

    path = tmp_path / "run.log"
    monitor = ["monitor", 8, 10240, 1]
    final = ["final", 8, 10240, 1]
    blocks = [monitor] * 2 + [final] * 4
    path.write_text(f"POLICY throughput 20480 0.85 16\nBLOCKS {json.dumps(blocks)}\n")
    arm = dict(
        variant="B",
        n_segments=8,
        transport_ranges=[[0, 512]],
        monitor={"compound_refusals": {"element_count": 1}},
        dispatch={"compound_refusals": {"element_count": 3}},
        fallback="certificate refused",
        fallback_dispatch={"compound_refusals": {"element_count": 1}},
    )
    study.check_block_trace(path, [dict(order="P", P=arm)])
    arm["fallback_dispatch"]["compound_refusals"]["element_count"] = 2
    with pytest.raises(ValueError, match="blocks"):
        study.check_block_trace(path, [dict(order="P", P=arm)])


def test_host_trace_binds_clocks_to_arms_and_counts_the_fallback(tmp_path):
    import json

    path = tmp_path / "host.jsonl"
    row = dict(order="P", offset=42, A=dict(warnings=[]), P=dict(warnings=[], fallback="refused"))
    stamps = [dict.fromkeys(study.HOST_FIELDS, i) for i in range(5)]
    phases = {
        k: dict.fromkeys(study.HOST_FIELDS, n)
        for k, n in (("before_final", 1), ("final", 2), ("after_final", 1))
    }
    record = dict(arm="P", offset=42, stamps=stamps, phases=phases)
    path.write_text(json.dumps(record))
    study.check_host_trace(path, [row])
    for change in (
        {"arm": "A"},
        {"offset": 43},
        {"stamps": stamps[:4]},
        {"phases": {**phases, "final": phases["before_final"]}},
    ):
        path.write_text(json.dumps({**record, **change}))
        with pytest.raises(ValueError, match="host trace"):
            study.check_host_trace(path, [row])
    path.write_text(json.dumps(record))
    row["P"]["warnings"] = ["additional warning"]
    with pytest.raises(ValueError, match="warnings"):
        study.check_host_trace(path, [row])
