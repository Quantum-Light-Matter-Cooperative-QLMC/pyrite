"""Audit a W scalar-monitor replay on one pinned device (#1939).

One original-primary IID population per request, paired across arms. Only
the final score changes. The single-layer FP64 interval is conditional on
the assumptions in absorption_pruning_intervals_1939.fp64_box. The separate
comparison with production auto is empirical. Statistics-limited outputs
stay in the timing denominator. This engineering experiment estimates
neither coverage nor time to reliable precision.

Validation: absorption-pruning-escape-bound
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from checks.absorption_pruning_intervals_1939 import bands, check_dispatch, fp64_box, timing
from pyrite._absorption_pruning import AbsorptionPruning
from pyrite._util.hashing import canonical_json_bytes, canonical_json_digest, file_sha256
from pyrite.montecarlo.runner.adaptive import run_stopping_rule, without_wall_clock
from scripts.reliable_precision.spectral_readback import check_omission, read_fields
from scripts.reliable_precision.worker import FIELDS, source

SEED = 19396301
FROZEN = "62f5bc551763bac11c85d1e6912511ea6219fa3a0dc26df0d2bca0a95d1f1072"
GRID = "92254ebc199349eec92d16d11b69870a492d485c2642b6c6f779cdd01bcee151"
TABLES = "9b27e61b698a5605e1a11d0e779caad63bbd1daed6a53508836dd74377221dc8"
BANDS = {
    "total": (100, 1000000),
    "soft": (100, 10000),
    "L": (8210, 12210),
    "K": (67530, 71530),
    "hard": (100000, 800000),
    "tail": (800000, 1000000),
}
STANDARD = (*range(512, 3814, 512), 3814)
# Chosen from the seed-11 work census only, never from the timed requests.
FITTED = (512, 1024, 1536, 2048, 2336, 2480, 2608, 2752, 2864, 3312, 3814)
VARIANTS = {"P": (False, None), "C": (True, None), "L": (False, FITTED), "B": (True, FITTED)}
LAYOUT_ORDERS = ("PCBL", "CLPB", "LBCP", "BPLC") * 2
ORDERS = ("APF", "PFA", "FAP", "PAF", "AFP", "FPA", "APF", "PFA")
START = {"total": 0, "L": 10}
OUTPUT = (*FIELDS, "brem")
THROUGHPUT = {
    "7dd041f6dc797c3b3da5fbdb8f76c3dc001b68e7fbdd609c26d9674eeefea7aa": 0,
    "bb17dd3632b44f152b57019de5c7d467f1d5e641b8bebdf7f43709b1b46287ce": 30,
}
# Script SHA-256 -> (offset from START, keep_segments_on_device). The
# placement is outside the scientific case key. Never infer it from timing.
REPEAT_BATCHES = {
    "47db10e2b915b550d987f03fcb0b01bf9c7b75f24df3bf2c50352a20f1578d25": (30, False),
    "059f470759f6282383bdd19617b9136449523f193692d9536028e2edb9f038e9": (30, True),
    "15775a0d4fdb4ceb281057f9e9522481e59fc06ace7030850101b25e9714bcb9": (0, True),
    **{batch: (offset, True) for batch, offset in THROUGHPUT.items()},
}
CALIBRATION_MANIFESTS = {
    "cuda": "43ff577b3e6d53425bca57192ef859618095482b77f200af24feff15be71b542",
    "rocm": "890c70e67ce20cfa564b1facb9e89b3bb35dc5a433c2a31a1ebf2fbb7ff005c3",
}
REPEAT_REVISION = "aacb9aacbd39736b16fcacdae2fb51959ce3770e"
HOST_FIELDS = (
    "wall",
    "utime",
    "stime",
    "minflt",
    "majflt",
    "inblock",
    "oublock",
    "nvcsw",
    "nivcsw",
)


def certified_interval(p, c, row):
    """Decide on P alone. Do not read an analog spectrum to choose fallback."""
    reuse, stops = VARIANTS[row["variant"]]
    setup = row["setup"]
    blocks = setup["blocks"]
    widths = np.diff((0, *(stops or STANDARD))).tolist()
    groups, partial = divmod(len(blocks), len(widths))
    if (
        p.shape != (3814,)
        or not groups
        or partial
        or [b[0] for b in blocks] != widths * groups
        or not setup["reuse"]
        or setup["reuse_certificate"] != reuse
        or tuple(setup["photon_stops"] or ()) != (stops or ())
    ):
        raise ValueError("unexpected photon partition")
    # capture.spectrum has checked each ordered axis. Within a population
    # block a node belongs to exactly one slice. The score then adds the
    # population blocks, whose primary normalization is shared. Per term
    # the deepest path has at most max(tiles) + groups - 1 additions, bounded
    # by the sum of raw tile counts since every other group has >=1 tile.
    # A segment can cross an escape-face boundary. Count it once for
    # transport coverage, then count every affine piece for the kernel.
    populations = blocks[:: len(widths)]
    raw = [b[2] for b in populations]
    kept = [b[3] for b in blocks]
    if (
        any(
            type(r) is not int or type(s) is not int or not 0 < s <= r for _, s, r, _ in populations
        )
        or sum((r + 65535) // 65536 for r in raw) > 256
        or sum(b[1] for b in populations) != row["n_segments"]
        or any(
            block[1:3] != populations[i // len(widths)][1:3] or block[3] > block[2]
            for i, block in enumerate(blocks)
        )
    ):
        raise ValueError("population evidence disagrees with the FP64 tile budget")
    n = len(blocks)
    counts = dict(
        calls=n,
        items=len(widths) * sum(raw),
        kept=sum(kept),
        pairs=p.size * sum(raw),
        kept_pairs=sum(w * k for w, _, _, k in blocks),
    )
    pruning = row["pruning"]
    builds = row["certificate"]["table_builds"]
    if (
        pruning["policy"] != AbsorptionPruning(threshold=1e-9).to_dict()
        or pruning["admissions"] != {"brem": {"admitted": groups, "refused": 0}}
        or pruning["bypasses"]
        or pruning["dielectric_brem_calls"] != n
        or pruning["counts"] != {"brem": counts}
        or not 1 <= builds <= groups
        or row["certificate"]
        != dict(calls=n, elements=n, pieces=counts["items"], table_builds=builds)
        or any(setup["hits"].get(key) != n - groups for key in ("rows", "geometry", "coverage"))
        or any(
            setup["hits"].get(key, 0) != (n - groups if reuse else 0)
            for key in ("certificate_pieces", "certificate_brackets:W")
        )
    ):
        raise ValueError("incomplete pruning, setup or certificate evidence")
    low, high = fp64_box(p, c, row["dispatch"], block_rows=kept)
    if np.any(np.maximum(p - low, high - p) > 1e-6 * np.maximum(p, 1e-9 * p.max())):
        raise ValueError("conditional FP64 radius exceeds retained allowance")
    return low, high


def check_auto(dispatch, *, band):
    """The requested mode alone cannot establish what actually launched."""
    n = dispatch["launches"]
    if not (
        0
        < n
        == dispatch["p0_launches"]
        == dispatch["p0_attenuation_launches"]
        == dispatch["escape_geometry"]["single"]
        and dispatch["spectrum_launches"] == (0 if band else n)
        and dispatch["band_launches"] == (n if band else 0)
        and dispatch["p0_attenuation"]
        and dispatch["p0_coefficients"] == "slope"
        and not dispatch["p0_baseline_tiles"]
        and not dispatch["refusals"]
    ):
        raise ValueError("unexpected production auto dispatch")


def compare_sampling(left, right):
    """Compare the persisted record. A live policy's tuples become JSON arrays."""
    if canonical_json_bytes(without_wall_clock(left)) != canonical_json_bytes(
        without_wall_clock(right)
    ):
        raise ValueError("adaptive monitor or realized prefix changed")


def choose_layout(records, rejected):
    """Choose once on the archived transport. No tuning on adaptive runs."""
    if len(records) != 8 or "P" in rejected:
        raise ValueError("missing calibration or invalid original finalist")
    baseline = np.array([r["P"] for r in records])
    if not np.all(np.isfinite(baseline) & (baseline > 0)):
        raise ValueError("invalid baseline times")
    reductions = {"P": 0.0}
    for label in ("C", "L", "B"):
        if label in rejected:
            continue
        times = np.array([r[label] for r in records])
        if not np.all(np.isfinite(times) & (times > 0)):
            raise ValueError("invalid calibration times")
        reduction = float(np.median(1 - times / baseline))
        if reduction >= 0.05 and np.count_nonzero(times < baseline) >= 7:
            reductions[label] = reduction
    return max(reductions, key=reductions.get)


def check_output(values):
    """Both output axes are identical on this fixture, including guard nodes."""
    axis = values["E_grid_brem"]
    if (
        axis.dtype != np.float64
        or hashlib.sha256(axis.tobytes()).hexdigest() != GRID
        or not np.array_equal(values["E_grid"], axis)
        or any(values[k].shape != (3814,) or not np.isfinite(values[k]).all() for k in OUTPUT)
        or np.any(values["brem_wide"] < 0)
        or not np.array_equal(values["brem"], values["brem_wide"])
    ):
        raise ValueError("unexpected tungsten axis or invalid final output")
    return bands(axis, [values["brem_wide"]], BANDS)[0]


def audit_score(row, values, auto, full, raw):
    """Compare independent A and F only after the live decision and clock stop."""
    p, a, f = (x["brem_wide"] for x in (values, auto, full))
    for other in (auto, full):
        if "brem_omission_bound" in other:
            raise ValueError("unpruned control supplied an omission bound")
        if any(not np.array_equal(other[k], values[k]) for k in ("spec", "spec_characteristic")):
            raise ValueError("non-continuum spectrum changed")
    allowance = 1e-6 * np.maximum(p, 1e-9 * a.max()) + 1e-12 * a.max()
    if not a.max() > 0 or np.any(np.abs(a - p) > allowance):
        raise ValueError("auto difference exceeds allowance")
    ratios = dict(auto_gate=float(np.max(np.abs(a - p) / allowance)))
    if row.get("fallback"):
        check_dispatch(row["fallback_dispatch"])
        if (
            row["fallback_dispatch"]["scored_rows"] != raw
            or not np.array_equal(p, f)
            or "brem_omission_bound" in values
        ):
            raise ValueError("same-prefix fallback differs from independent FP64")
        return ratios
    low, high = certified_interval(p, values["brem_omission_bound"], row)
    if row["pruning"]["counts"]["brem"]["pairs"] != raw * p.size:
        raise ValueError("raw row count disagrees with independent FP64")
    for other in (auto, full):
        check_omission(other, values)
    if np.any((f < low) | (f > high)):
        raise ValueError("FP64 outside the conditional interval")
    lo, hi, y = bands(values["E_grid_brem"], [low, high, f], BANDS)
    if np.any((y < lo) | (y > hi)):
        raise ValueError("FP64 band outside the conditional interval")
    ratios["radius"] = float(
        np.max(np.maximum(p - low, high - p) / (1e-6 * np.maximum(p, 1e-9 * p.max())))
    )
    return ratios


def checked_fields(root, name, row):
    fields = read_fields(root / f"{name}.npz", row["sha256"])
    if not np.array_equal(check_output(fields), row["bands"]):
        raise ValueError("reported band output changed")
    return fields


def audit_calibration(root, rounds):
    """Use one frozen transport. Cache parity is bitwise for each layout."""
    if [r["order"] for r in rounds] != ["AFPCLB", *LAYOUT_ORDERS]:
        raise ValueError("expected warmup and two complete calibration cycles")
    warm = rounds[0]
    check_auto(warm["A"]["dispatch"], band=False)
    check_dispatch(warm["F"]["dispatch"])
    raw = warm["F"]["dispatch"]["scored_rows"]
    if warm["A"]["dispatch"]["scored_rows"] != raw:
        raise ValueError("calibration rows differ")
    auto, full = (checked_fields(root, f"0-{k}", warm[k]) for k in "AF")
    rejected, hashes, audits = {}, {}, []
    for i, row in enumerate(rounds):
        output = {}
        for k in VARIANTS:
            data = row[k]
            if data["variant"] != k:
                raise ValueError("mislabeled layout")
            output[k] = checked_fields(root, f"{i}-{k}", data)
            try:
                ratios = audit_score(data, output[k], auto, full, raw)
                if data.get("fallback"):
                    rejected.setdefault(k, data["fallback"])
                audits.append(dict(round=i, variant=k, **ratios))
                digest = hashlib.sha256(output[k]["brem_wide"].tobytes()).hexdigest()
                if hashes.setdefault(k, digest) != digest:
                    raise ValueError("repeated frozen spectrum changed")
            except (ValueError, FloatingPointError) as error:
                rejected.setdefault(k, str(error))
        for base, cached in (("P", "C"), ("L", "B")):
            if (
                base in rejected
                or not np.array_equal(output[base]["brem_wide"], output[cached]["brem_wide"])
                or any(
                    row[base][field] != row[cached][field]
                    for field in ("pruning", "dispatch", "warnings")
                )
                or row[base]["setup"]["blocks"] != row[cached]["setup"]["blocks"]
            ):
                rejected.setdefault(cached, "unverified same-layout cache parity")
    times = [{k: r[k]["seconds"] for k in VARIANTS} for r in rounds[1:]]
    baseline = np.array([r["P"] for r in times])
    summary = {}
    for k in VARIANTS:
        t = np.array([r[k] for r in times])
        summary[k] = dict(
            median=float(np.median(t)),
            wins=int(np.sum(t < baseline)),
            reduction=float(np.median(1 - t / baseline)),
        )
    return dict(
        selected=choose_layout(times, rejected), rejected=rejected, timing=summary, audits=audits
    )


def policy(window):
    from pyrite.config import AdaptiveSampling

    return AdaptiveSampling(
        target_rse=0.05,
        min_histories=128,
        max_histories=512,
        observables=("brem",),
        band_eV=BANDS[window],
    )


def check_monitor(record, window):
    from pyrite.montecarlo.runner.adaptive import decision_points

    requested = policy(window)
    looks = list(
        decision_points(requested.min_histories, requested.max_histories, requested.decision_growth)
    )
    n = record["realized_electrons"]
    active = record["statistics"]["brem"]
    limited = record["statistics_limited"]
    if (
        canonical_json_digest(record["precision"]) != canonical_json_digest(requested.to_dict())
        or record["transport_core"] != "cuda"
        or record["observables"] != ["brem"]
        or record["band_eV"] != list(BANDS[window])
        or n not in looks
        or record["checks"] != looks.index(n) + 1
        or n != record["realized_electrons_brem"]
        or n != active["n_electrons"]
        or record["stop_reason"] != ("max_electrons" if limited else "converged")
        or (limited and n != requested.max_histories)
        or active["monitored_only"]
        or active["independent_unit"] != "original_primary_history"
        or active["variance_guard"]["state"] != "bypassed"
        or active["requested_variance_guard_pass"] is not None
        or active["current_stop_rule_pass"] != (not limited)
        or all(active["passes"].values()) == limited
    ):
        raise ValueError("incorrect primary-monitor policy, realized count or status")


def check_reuse(receipt, cap, n, segments):
    """Each complete midpoint history has at least one row, including discarded ones."""
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {"primaries", "segments", "kept_primaries", "kept_segments"}
        or any(type(size) is not int for size in receipt.values())
        or not 0 < n < cap
        or receipt["primaries"] != cap
        or receipt["kept_primaries"] != n
        or receipt["kept_segments"] != segments
        or segments < n
        or receipt["segments"] - segments < cap - n
    ):
        raise ValueError("invalid retained prefix evidence")


def replay_prefix(row, window):
    """Replay the scalar decision from the original unpruned primary scores."""
    settings = policy(window)
    cap = settings.max_histories
    n = row["sampling"]["realized_electrons"]
    scores = np.asarray(row["primary_scores"], dtype=float)
    expected = [[0, cap]]
    if "prefix_reuse" in row:
        check_reuse(row["prefix_reuse"], cap, n, row["n_segments"])
    elif n < cap:
        expected.append([0, n])
    if (
        scores.shape != (cap,)
        or not np.all(np.isfinite(scores) & (scores >= 0))
        or row["transport_ranges"] != expected
    ):
        raise ValueError("unexpected monitor population or prefix replay")
    replay = run_stopping_rule(
        settings, lambda start, stop, _: {"brem": scores[start:stop]}, chunk=cap
    )
    recorded = without_wall_clock(row["sampling"])
    if (
        any(recorded[k] != replay[k] for k in ("checks", "realized_electrons", "stop_reason"))
        or recorded["statistics"]["brem"] != without_wall_clock(replay)["statistics"]["brem"]
    ):
        raise ValueError("original-primary replay changed the stop or statistics")


def expected_case(window, seed, *, math_mode="reproducible"):
    """Rebuild the public adaptive request independently of the benchmark caller."""
    import pyrite as pr
    from pyrite.api import build_case
    from pyrite.campaign.profiles import case_content_key
    from pyrite.montecarlo.runner.case_tables import case_table_markers

    scene = pr.Scene(
        pr.Beam(1000.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "tungsten",
            1e7,
            tilt_deg=10.0,
            tilt_azim_deg=100.0,
            footprint=pr.geometry.Footprint(5, 5),
        ),
        pr.Detector(),
    )
    case = dict(
        build_case(
            scene,
            pr.Numerics(
                seed=seed,
                sampling=policy(window),
                execution=pr.config.KernelTuning(math=math_mode),
            ),
            physics=pr.Physics(cxr_source="none"),
        )
    )
    tables = case_table_markers(case)
    if canonical_json_digest(tables) != TABLES:
        raise ValueError("replay tables changed")
    return case_content_key(case, xsgen_tables=tables)


def audit_pair(root, row, window, offset, variant, *, math_mode="reproducible"):
    if row["offset"] != offset:
        raise ValueError("mismatched source offset")
    stream, seed, _, weight = source({}, dict(method="iid", seed=SEED), offset)
    identity = expected_case(window, seed, math_mode=math_mode)
    output = {}
    for k in "AFP":
        r = row[k]
        metadata = root / f"{offset}-{k}.json"
        if file_sha256(metadata) != r["metadata_sha256"]:
            raise ValueError("request metadata digest mismatch")
        saved = json.loads(metadata.read_text())
        outside = {
            "seconds",
            "metadata_sha256",
            "inputs",
            "max_rss_kib",
            "device_used_bytes",
            "pool_bytes",
            "warnings",
        }
        if canonical_json_digest(saved) != canonical_json_digest(
            {key: value for key, value in r.items() if key not in outside}
        ):
            raise ValueError("request metadata changed")
        if (
            not 0 < r["transport_seconds"] + r["final_seconds"] <= r["seconds"]
            or min(r["transport_seconds"], r["final_seconds"]) <= 0
        ):
            raise ValueError("invalid request phase times")
        if (
            r["stream"] != stream
            or r["weight"] != weight
            or r["case"] != identity
            or r["inputs"] != row["A"]["inputs"]
            or r["monitor"] != row["A"]["monitor"]
            or r.get("prefix_reuse", ()) != row["A"].get("prefix_reuse", ())
            or any(
                r[key] != row["A"][key]
                for key in ("eta", "hit_frac", "n_segments", "transport_ranges", "primary_scores")
            )
            or r["variant"] != (variant if k == "P" else k)
            or r["recovery"]["_recovery_path"] != "device_spectrum"
        ):
            raise ValueError("mismatched source, rows, policy or monitor dispatch")
        check_auto(r["monitor"], band=True)
        compare_sampling(row["A"]["sampling"], r["sampling"])
        output[k] = checked_fields(root, f"{offset}-{k}", r)
    sampling = row["A"]["sampling"]
    check_monitor(sampling, window)
    replay_prefix(row["A"], window)
    check_dispatch(row["F"]["dispatch"])
    raw = row["F"]["dispatch"]["scored_rows"]
    check_auto(row["A"]["dispatch"], band=False)
    if row["A"]["dispatch"]["scored_rows"] != raw or raw < row["F"]["n_segments"]:
        raise ValueError("expected matching unpruned production auto and FP64 rows")
    ratios = audit_score(row["P"], output["P"], output["A"], output["F"], raw)
    return dict(
        offset=offset,
        realized=sampling["realized_electrons"],
        transported=sum(stop - start for start, stop in row["A"]["transport_ranges"]),
        status=sampling["stop_reason"],
        relative_se=sampling["statistics"]["brem"]["relative_se"],
        fallback=row["P"].get("fallback"),
        band_delta={
            k: (np.array(row["P"]["bands"]) - np.array(row[k]["bands"])).tolist() for k in "AF"
        },
        **ratios,
    )


def audit_requests(root, rows, window, variant, *, first=None, math_mode="reproducible"):
    if first is None:
        first = START[window]
    if [r["order"] for r in rows] != ["AFP", *ORDERS] or [r["offset"] for r in rows] != list(
        range(first, first + 9)
    ):
        raise ValueError("incomplete attempts or changed order")
    audits = [audit_pair(root, r, window, r["offset"], variant, math_mode=math_mode) for r in rows]
    measured = audits[1:]
    return dict(
        attempts=measured,
        warmup=audits[0],
        capped=sum(r["status"] == "max_electrons" for r in measured),
        fallbacks=sum(bool(r["fallback"]) for r in measured),
        **timing(rows[1:]),
    )


def read_rows(root):
    events = [json.loads(line) for line in (root / "attempts.jsonl").read_text().splitlines()]
    for event in events:
        if event["status"] == "failed":
            raise ValueError(
                f"{root.name} failed at offset {event['offset']}, arm {event['arm']} "
                f"({event['error']})"
            )
    rows = [json.loads(line) for line in (root / "rounds.jsonl").read_text().splitlines()]
    expected = []
    for row in rows:
        for arm in row["order"]:
            event = dict(offset=row["offset"], order=row["order"], arm=arm)
            expected.extend(
                [
                    dict(**event, status="started"),
                    dict(**event, status="completed", seconds=row[arm]["seconds"]),
                ]
            )
    if events != expected:
        raise ValueError("failed, incomplete or unaccounted attempt")
    return rows


def deployed_revision(root):
    """Read the recorded deployment variable as data."""
    fields = (root / "pinned.env").read_text().split()
    revisions = [s.removeprefix("CODE_SHA=") for s in fields if s.startswith("CODE_SHA=")]
    if len(revisions) != 1 or not revisions[0]:
        raise ValueError("missing or ambiguous deployment revision")
    return revisions[0]


def repeat_plan(root, original, reference, selected):
    """Bind the repeat to the original calibration and the submitted batch."""
    batch = file_sha256(root / "job.sbatch")
    if batch not in REPEAT_BATCHES:
        raise ValueError("unknown repeat batch")
    shift, resident = REPEAT_BATCHES[batch]
    pins = json.loads((root / "pins.json").read_text())
    expected = {k: original[k] for k in ("backend", "device", "tables", "lock", "cupy", "numpy")}
    expected.update(
        reference=reference,
        revision=deployed_revision(root),
        layout=selected,
        offsets={window: start + shift for window, start in START.items()},
        seed=SEED,
    )
    if (
        pins != expected
        or reference != CALIBRATION_MANIFESTS[original["backend"]]
        or selected != "B"
        or pins["revision"] != REPEAT_REVISION
    ):
        raise ValueError("repeat controls differ from calibration or batch")
    return pins, resident


def check_placement(log, rows, resident):
    """The device worker checks L_ang after the clock, before releasing the rows."""
    receipts = []
    for line in log.read_text().splitlines():
        if line.startswith("RESIDENT "):
            _, count, size, headroom = line.split()
            if int(headroom) < 0:
                raise ValueError("negative placement headroom")
            receipts.append((int(count), int(size)))
    counts = [row[k]["n_segments"] for row in rows for k in row["order"]] if resident else []
    if receipts != [(n, n * 8) for n in counts]:
        raise ValueError("segment placement receipts differ from requests")


def read_block_trace(log):
    """Read all throughput decisions in request order, including warmups."""
    lines = log.read_text().splitlines()
    policy = [line.split() for line in lines if line.startswith("POLICY ")]
    if (
        len(policy) != 1
        or len(policy[0]) != 5
        or policy[0][1] != "throughput"
        or not abs(float(policy[0][3]) - 0.85) <= 1e-9
        or policy[0][4] != "16"
    ):
        raise ValueError("incorrect throughput policy")
    budget = int(policy[0][2])
    records = [json.loads(line[7:]) for line in lines if line.startswith("BLOCKS ")]
    return budget, records


def check_block_trace(log, rows):
    """Verify the separate RTX throughput experiment without replaying its wrapper."""
    from pyrite.montecarlo.runner.electron_blocks import electron_block_count

    budget, records = read_block_trace(log)
    arms = [row[k] for row in rows for k in row["order"]]
    if len(records) != len(arms):
        raise ValueError("incomplete electron block trace")
    for record, arm in zip(records, arms, strict=True):
        # Continuum monitor, diagnostic characteristic band, then characteristic
        # and continuum on the retained prefix. Fallback repeats the final pair.
        phases = ["monitor", "monitor"] + ["final", "final"] * (2 if arm.get("fallback") else 1)
        n = arm["n_segments"]
        # One launch can now supply both a full monitor and a shorter final prefix.
        monitored = arm["prefix_reuse"]["segments"] if "prefix_reuse" in arm else n
        if (
            any(len(r) != 4 for r in record)
            or [r[0] for r in record] != phases
            or record[0][1] != record[1][1]
            or (len(arm["transport_ranges"]) == 1 and record[0][1] != monitored)
        ):
            raise ValueError("missing block decisions")
        for phase, size, available, blocks in record:
            if (
                not 0 < available <= budget
                or (size < n if phase == "monitor" else size != n)
                or electron_block_count(size, available, 1024) != blocks
            ):
                raise ValueError("electron block count, rows or budget changed")
        # Single-element W hits one compound refusal per call, including
        # each photon slice on the certified route.
        # A refusal can interrupt the first sweep. Check the completed
        # unpruned retry against its own admission instead.
        retry = bool(arm.get("fallback"))
        completed = arm["fallback_dispatch" if retry else "dispatch"]
        slices = len(FITTED) if arm.get("variant") == "B" and not retry else 1
        if (
            record[0][3] != arm["monitor"]["compound_refusals"]["element_count"]
            or record[-1][3] * slices != completed["compound_refusals"]["element_count"]
        ):
            raise ValueError("electron blocks disagree with the launched W calls")


def check_host_trace(path, rows):
    """Check the original sync boundaries, including both final scores on refusal."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    arms = ((row, k) for row in rows for k in row["order"])
    for record, (row, k) in zip(records, arms, strict=True):
        if row[k]["warnings"] != row["A"]["warnings"]:
            raise ValueError("paired warnings differ")
        stamps = record["stamps"]
        if (
            record["arm"] != k
            or record["offset"] != row["offset"]
            or len(stamps) != 4 + int(bool(row[k].get("fallback")))
        ):
            raise ValueError("host trace differs from request sequence")
        for name, start, end in (("before_final", 0, 1), ("final", 1, -2), ("after_final", -2, -1)):
            delta = {field: stamps[end][field] - stamps[start][field] for field in HOST_FIELDS}
            if delta != record["phases"][name] or not all(
                np.isfinite(value) and value >= 0 for value in delta.values()
            ):
                raise ValueError("host trace phase differs from recorded counters")


def check_repeat_files(root, files, pins, resident, rows):
    """A batch writes a manifest even on failure. Require both successful exits."""
    required = {
        Path(name)
        for name in (
            "pins.json",
            "pinned.env",
            "job.sbatch",
            "reference.sha256",
            "run.log",
            "usage.txt",
            "audit.log",
            "summary.json",
        )
    }
    for w, rounds in rows.items():
        required.update(Path(w) / f"{key}.jsonl" for key in ("attempts", "rounds", "host"))
        required.update(
            Path(w) / f"{row['offset']}-{k}.{ext}"
            for row in rounds
            for k in row["order"]
            for ext in ("npz", "json")
        )
    verified = f"Verified {pins['backend']} {pins['layout']}"
    if (
        not required.issubset(files)
        or not (root / "usage.txt").read_text().strip().endswith("Exit status: 0")
        or any(
            verified not in (root / log).read_text().splitlines()
            for log in ("run.log", "audit.log")
        )
    ):
        raise ValueError("incomplete repeat archive or unsuccessful worker audit")
    driver = (
        "58032b98f4876eb8566fcbec0df8334305afb6bb366f1b472fe055952d5dad67"
        if pins["offsets"] == START
        else "2f2bf78d761a457b02fa1abfb4c610e5a329a6e16a6573856a81d34152d114d7"
    )
    wrapper = "c16db8a19ec94c4a50626ac9bf4dad6ad946cbcd1b024f6bd20f8c6a08380a57"
    if (
        files.get(Path("repeat.py")) != driver
        or files.get(Path("resrun.py")) != (wrapper if resident else None)
        or files.get(Path("engineering.json"))
        != "62a787d4e62d112728979b896d1411bd1ef1094d19d28c9dd78f7386f86cf243"
        or (root / "reference.sha256").read_text().split()[:1] != [pins["reference"]]
    ):
        raise ValueError("unexpected repeat worker or input")


def replay_repeat(root, original, reference, selected):
    """Read the recorded outputs without importing or executing archived workers."""
    from checks.absorption_pruning_reference_1939 import verify_manifest

    verify_manifest(reference)
    files = verify_manifest(root / "SHA256SUMS")
    pins, resident = repeat_plan(root, original, file_sha256(reference), selected)
    rows = {w: read_rows(root / w) for w in START}
    check_repeat_files(root, files, pins, resident, rows)
    ordered = rows["total"] + rows["L"]
    check_placement(root / "run.log", ordered, resident)
    throughput = files[Path("job.sbatch")] in THROUGHPUT
    if throughput:
        if (
            pins["backend"] != "cuda"
            or files.get(Path("counts.py"))
            != "ee2534b54bf91dae57e7b5fdc62f10ca1a87fbbe4e70bd31c0ccd91085fcea47"
            or files.get(Path("blocks.sha256"))
            != "01f991c2ad9da6e2c54fdbec41ea5b7effa779af1718e2615c15d1c0fd9b1c36"
        ):
            raise ValueError("unrecognized throughput experiment")
        check_block_trace(root / "run.log", ordered)
    for w, rounds in rows.items():
        check_host_trace(root / w / "host.jsonl", rounds)
    requests = {
        w: audit_requests(root / w, rows[w], w, selected, first=pins["offsets"][w]) for w in START
    }
    report = dict(
        backend=pins["backend"], revision=pins["revision"], selected=selected, requests=requests
    )
    if report != json.loads((root / "summary.json").read_text()):
        raise ValueError("repeat summary differs from the checked requests")
    return dict(
        **report,
        offsets=pins["offsets"],
        keep_segments_on_device=resident,
        resource_policy="throughput" if throughput else "auto",
    )


def replay(root, *, repeat=None):
    pins = json.loads((root / "pins.json").read_text())
    if (
        canonical_json_digest(pins["tables"]) != TABLES
        or pins["frozen"] != FROZEN
        or pins["backend"] not in ("cuda", "rocm")
        or pins["revision"] != deployed_revision(root)
    ):
        raise ValueError("unexpected device, table identity or deployment")
    calibration = audit_calibration(root / "layout", read_rows(root / "layout"))
    if repeat is not None:
        return replay_repeat(repeat, pins, root / "SHA256SUMS", calibration["selected"])
    requests = {
        name: audit_requests(root / name, read_rows(root / name), name, calibration["selected"])
        for name in START
    }
    return dict(
        backend=pins["backend"],
        revision=pins["revision"],
        calibration=calibration,
        requests=requests,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original archive with layout calibration")
    parser.add_argument(
        "--repeat", type=Path, help="audit a frozen repeat against that calibration"
    )
    args = parser.parse_args()
    try:
        result = replay(args.archive, repeat=args.repeat)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Archive audit failed ({exc})\n")
