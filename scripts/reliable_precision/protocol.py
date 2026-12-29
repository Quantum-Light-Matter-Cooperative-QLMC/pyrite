"""Seal a paired-realization run and its reservation of worker-generated streams."""

import json
from pathlib import Path

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite._util.io import atomic_write_text
from pyrite.perf._reliable_precision import freeze_reliable_precision
from pyrite.perf._reliable_replicates import INTERVAL, VARIANCE, freeze_realization_campaign

from .timing import freeze_contrast

INPUTS = ("config", "policy", "reference", "scales", "exclusions", "device")


def read_json(path):
    return json.loads(path.read_text())


def save(path, payload):
    atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def input_digests(bundle):
    return {name: file_sha256(bundle / f"{name}.json") for name in INPUTS}


def archive_inputs(bundle, root):
    destination = root / "inputs"
    for name in INPUTS:
        source = bundle / f"{name}.json"
        atomic_write_text(destination / source.name, source.read_bytes().decode("utf-8"))
    return destination


def harness_digests():
    here = Path(__file__).parent
    files = [*here.glob("*.py"), here / "launch.sbatch"]
    return {path.name: file_sha256(path) for path in sorted(files)}


def reserve_streams(worker, config, exclusions):
    offsets_seen, streams_seen = set(), set()
    continuations = set(map(str, exclusions))
    reservations = {}
    for arm, settings in config["arms"].items():
        starts = settings["campaign_starts"]
        if isinstance(starts, dict):
            first, stride, count = (starts[key] for key in ("first", "stride", "count"))
            starts = [first + stride * index for index in range(count)]
        plan = {
            str(index): list(range(first, first + settings["looks"][-1]))
            for index, first in enumerate(starts)
        }
        batches = {"warmup": [settings["warmup_offset"]], **plan}
        streams = {}
        for name, offsets in batches.items():
            rows = worker("streams", arm=arm, offsets=offsets)
            if len(rows) != len(offsets) or any(offset in offsets_seen for offset in offsets):
                raise ValueError(f"invalid or reused offsets for {arm}/{name}")
            offsets_seen.update(offsets)
            for row in rows:
                if row["entry"] in streams_seen or row["continuation"] in continuations:
                    raise ValueError(f"reused stream for {arm}/{name}")
                streams_seen.add(row["entry"])
                continuations.add(row["continuation"])
            streams[name] = rows
        reservations[arm] = dict(plan=plan, streams=streams)
    return reservations


def targets(config, arm, reference, scales, digests):
    calibration = dict(zip(scales["observables"], scales["independent_scales"], strict=True))
    transfer = canonical_json_digest(config["scoring"])
    return {
        name: dict(
            population="spectrum",
            units="photons/sr per incident draw",
            independent_unit=arm["unit"],
            interval_estimator=INTERVAL,
            variance_estimator=VARIANCE,
            absolute_target=config["relative_target"] * calibration[name],
            calibration_scale=calibration[name],
            calibration_sha256=scales["inputs_sha256"],
            certificate_evidence_sha256=transfer,
            variance_target=config["variance_target"],
            min_realizations=config["min_realizations"],
            max_centered_variance_share=config["max_centered_variance_share"],
            reference=dict(
                interval=reference["observations"][name]["interval"],
                evidence_sha256=digests["reference"],
            ),
        )
        for name in config["observables"]
    }


def declare(worker, bundle, runtime):
    digests = input_digests(bundle)
    config, policy, reference, scales, exclusions, device = [
        read_json(bundle / f"{name}.json") for name in INPUTS
    ]
    if not config["arms"] or any(
        not name or not all(char.isascii() and (char.isalnum() or char in "-_") for char in name)
        for name in config["arms"]
    ):
        raise ValueError("declare at least one filesystem-safe arm name")
    if reference["policy"]["source_policy_sha256"] != digests["policy"]:
        raise ValueError("reference used a different numerical policy")
    requirements = config.get("reference_requirements")
    if requirements is not None and (
        reference["reference_status"] != requirements["status"]
        or reference["complete"] != requirements["complete"]
        or any(
            reference["observations"][name]["half_width_percent_of_shared_scale"]
            > requirements["max_half_width_percent"]
            for name in config["observables"]
        )
    ):
        raise ValueError(
            "reference differs from the declared precision and completion requirements"
        )
    excluded = [
        *exclusions,
        *policy["seeds"].values(),
        *reference["policy"]["continuation_seeds"].values(),
    ]
    reservations = reserve_streams(worker, config, excluded)
    scripts = harness_digests()
    requests = {
        key: policy[key] for key in ("revision", "tables", "scene", "precision", "normalization")
    }
    contracts = {}
    for arm, settings in config["arms"].items():
        streams = reservations[arm]["streams"]
        request = dict(
            **requests,
            runtime=dict(
                **runtime,
                device=device,
                scorer=policy["runtime"],
                scorer_lock=policy["lock_sha256"],
            ),
            scripts=scripts,
            inputs=digests,
            source=dict(
                arm=arm,
                fixture=config["fixture"],
                warmup_offset=settings["warmup_offset"],
                warmup_stream=streams["warmup"][0],
            ),
            route=f"{config['backend']} paired additive scoring",
            grid=dict(line=policy["line_grid_sha256"], brem=policy["brem_grid_sha256"]),
            reflections=policy["hkl_sha256"],
            matched_sample_policy=config["scoring"],
            observable_readback=config["observables"],
        )
        contracts[arm] = freeze_reliable_precision(
            request=request,
            observables=targets(config, settings, reference, scales, digests),
            campaigns={
                name: freeze_realization_campaign(
                    scene=request["scene"],
                    arm=arm,
                    unit=settings["unit"],
                    draws=settings["draws"],
                    streams=rows,
                )
                for name, rows in streams.items()
                if name != "warmup"
            },
            looks=[{"spectrum": count} for count in settings["looks"]],
            budget_s=config["budget_s"] * config["cap_scale"],
            coverage=config["coverage"],
            confirmation=config.get("confirmation"),
            timing_boundary=dict(
                start="before recurring case setup",
                stop="after matched checkpoint and validated output write",
                synchronized=True,
                included_phases=["setup", "transport", "scoring", "reduction", "output"],
                excluded_phases=["warmup"],
                diagnostics_excluded=["memory telemetry", "diagnostic persistence"],
            ),
        )
    if input_digests(bundle) != digests:
        raise ValueError("inputs changed while sealing")
    inventory = dict(
        schema="pyrite.reliable-precision-run.v1",
        inputs=digests,
        scripts=scripts,
        contracts=contracts,
        plan={arm: row["plan"] for arm, row in reservations.items()},
        streams_sha256=canonical_json_digest(reservations),
        reference_process_s=reference["process_wall_s"],
    )
    if "timing_contrast" in config:
        inventory["timing_contrast"] = freeze_contrast(config["timing_contrast"], contracts)
    return {**inventory, "sha256": canonical_json_digest(inventory)}


def open_seal(root):
    seal = read_json(root / "seal.json")
    payload = {key: value for key, value in seal.items() if key != "sha256"}
    if seal["schema"] != "pyrite.reliable-precision-run.v1" or seal[
        "sha256"
    ] != canonical_json_digest(payload):
        raise ValueError("invalid confirmation seal")
    return seal
