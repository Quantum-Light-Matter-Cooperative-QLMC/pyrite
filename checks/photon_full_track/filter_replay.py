"""Replay the #2063 named-filter comparison from paired history-block counts.

Source: the contiguous electron benchmark's block estimator, applied to
an exact matched pruning of the photon trees in each independent block.
Equal exposure includes all zero-score primaries. With target feedback alone
the tagged increment is zero. Validation: photon-named-filter-feedback
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from annihilation_escape import _load, _write
from compare import _gate, _mean_se
from filter_feedback import BLOCKS, EDGES_EV, SAMPLES, SCHEMA, macro, verify_paths

from pyrite._util.hashing import canonical_json_digest, file_sha256

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "named-filter-results"
PROTOCOL_SHA256 = "5e0dc802d77fc27a771ceffcb9b53b60a239899193d1231cc537f4705cafe9f2"
FIELDS = ("all", "control", "target_only", "filter_only", "mixed", "filter_peak")


def _scores(counts, engine):
    """Validate each block independently. A target-only hit stays in control."""
    n = BLOCKS if engine == "geant4" else 1
    sums = {key: np.asarray(counts[key]) for key in FIELDS}
    for x in sums.values():
        if (
            x.shape != (n,)
            or x.dtype.kind not in ("iu" if engine == "geant4" else "iuf")
            or not np.isfinite(x).all()
            or np.any(x < 0)
        ):
            raise ValueError("invalid history block counts")
    tagged = sums["filter_only"] + sums["mixed"]
    if (
        np.any(sums["control"] < sums["target_only"])
        or np.any(sums["filter_peak"] > tagged + 1e-12 * tagged)
        or not np.allclose(sums["all"], sums["control"] + tagged, rtol=1e-11, atol=0)
    ):
        raise ValueError("inconsistent paired control or filter partition")
    # Add exclusive tagged weights to avoid cancellation of small differences.
    return dict(**sums, filter_feedback=tagged)


def _verify_pyrite(row, expected):
    provenance = row["provenance"]
    identity = {
        k: v
        for k, v in provenance.items()
        if k not in ("observation_identity_digest", "normalization", "limitations")
    }
    digest = provenance["observation_identity_digest"]
    source = provenance["source_identity_digest"]
    if canonical_json_digest(identity) != digest or not re.fullmatch("[0-9a-f]{64}", source):
        raise ValueError("invalid production identity")
    proposal = provenance["proposal"]
    if (
        proposal["seed"] != row["seed"]
        or proposal["n_samples"] != row["events"] * SAMPLES
        or tuple(provenance["energy_bin_edges_eV"]) != EDGES_EV
    ):
        raise ValueError("unexpected production proposal or binning")
    # The only per-shard differences are the seed and the two identities.
    common = dict(provenance, proposal={k: v for k, v in proposal.items() if k != "seed"})
    del common["source_identity_digest"], common["observation_identity_digest"]
    if common != expected:
        raise ValueError("production settings, tables or filter changed")


def _verify_reference(row):
    expected = macro(row["events"], row["seed"], not row["veto"])
    if hashlib.sha256(expected.encode()).hexdigest() != row["macro_sha256"] or not re.fullmatch(
        "[0-9a-f]{64}", row["log_sha256"]
    ):
        raise ValueError("wrong Geant4 commands or missing raw log digest")


def _measure(engine, rows, protocol):
    """Estimate photons per incident electron and their sampling errors.

    Use the equal-exposure block estimator of the contiguous benchmark
    (#2048, Estimator and decisions). A zero-score block still contributes
    its full incident count. Validation: photon-named-filter-feedback
    """
    spec = protocol[engine]
    rows = sorted(rows, key=lambda row: row["seed"])
    required = range(spec["first_seed"], spec["first_seed"] + spec["shards"])
    if [r["seed"] for r in rows] != list(required):
        raise ValueError(f"missing, duplicate or unexpected {engine} seeds")
    samples = []
    for row in rows:
        if (
            row["engine"] != engine
            or row["schema"] != SCHEMA
            or row["veto"] is not False
            or row["events"] != spec["events"]
        ):
            raise ValueError("wrong engine, schema, arm or exposure")
        if engine == "geant4":
            _verify_reference(row)
        else:
            _verify_pyrite(row, spec["identity"])
        samples.append(_scores(row["counts"], engine))
    digests = {
        r["log_sha256"] if engine == "geant4" else r["provenance"]["source_identity_digest"]
        for r in rows
    }
    if len(digests) != len(rows):
        raise ValueError("repeated raw log or production source")
    data = {key: np.concatenate([s[key] for s in samples]) for key in samples[0]}
    size, rem = divmod(spec["events"], spec["blocks_per_shard"])
    if rem or size == 0 or len(data["all"]) != len(rows) * spec["blocks_per_shard"]:
        raise ValueError("incomplete history blocks")
    sizes = np.full(len(data["all"]), size)
    values = {key: _mean_se(scores, sizes) for key, scores in data.items()}

    def coverage(field, width):
        a = np.asarray([r[field] for r in rows])
        if a.shape != (len(rows), width) or a.dtype.kind not in "iu" or np.any(a < 0):
            raise ValueError(f"invalid {field}")
        return a.sum(axis=0).tolist()

    births = coverage("births", 4)
    crossings = coverage("crossings", 2)
    signal = data["filter_feedback"]
    # A birth in one independent run cannot explain a tagged hit in another.
    supported = all(
        (any(row["births"][2:]) or not scores["filter_feedback"].any())
        and (any(row["births"][:2]) or not (scores["target_only"].any() or scores["mixed"].any()))
        for row, scores in zip(rows, samples, strict=True)
    )
    return dict(
        events=int(sizes.sum()),
        blocks=int(sizes.size),
        nonzero_blocks=int(np.count_nonzero(signal)),
        tagged_sum=signal.sum().item(),
        births=births,
        crossings=crossings,
        coverage=supported and all(births) and all(crossings) and bool(data["target_only"].any()),
        estimates=values,
    )


def compare(pyrite, geant4, protocol):
    """Test the paired aperture increment with independent engine streams.

    Source: #2048, Estimator and decisions. Compare independent block means
    in photons per incident electron for a static, linear shower. Use the
    redistributed-yield allowance or three combined errors, whichever is
    larger. With only target-born feedback the increment must be zero and
    cannot qualify by agreement. Validation: photon-named-filter-feedback
    """
    p = _measure("pyrite", pyrite, protocol)
    g = _measure("geant4", geant4, protocol)
    pair = [s["estimates"]["filter_feedback"] for s in (p, g)]
    decision = protocol["decision"]
    threshold = decision["minimum_significance_exclusive"]
    sensitivity = all(se > 0 and mean > threshold * se for mean, se in pair)
    coverage = (
        p["coverage"]
        and g["coverage"]
        and g["tagged_sum"] >= decision["minimum_geant4_tagged_hits"]
    )
    gate = _gate(*pair, decision["relative_tolerance"])
    return dict(
        units=decision["units"],
        pyrite=p,
        geant4=g,
        coverage=coverage,
        sensitivity=sensitivity,
        gate=gate,
        pass_=coverage and sensitivity and gate["pass_"],
    )


def verify_setup(setup, protocol):
    """Use independently transported negative controls as an attribution check."""
    verify_paths(setup["paths"])
    for engine in ("pyrite", "geant4"):
        full = setup[engine]
        veto = setup[engine + "-veto"]
        for row, is_veto in ((full, False), (veto, True)):
            arm = engine + ("-veto" if is_veto else "")
            if (
                row["engine"] != engine
                or row["schema"] != SCHEMA
                or row["veto"] is not is_veto
                or row["events"] != protocol[engine]["events"]
                or row["seed"] != protocol["setup"]["seeds"][arm]
            ):
                raise ValueError("wrong control scene or exposure")
            if engine == "pyrite":
                _verify_pyrite(row, protocol[engine]["identity"])
            else:
                _verify_reference(row)
                if row["log_sha256"] != setup["raw_sha256"][arm + ".log.gz"]:
                    raise ValueError("mismatched control log")
            data = _scores(row["counts"], engine)
            if not row["births"][2] or not data["target_only"].any():
                raise ValueError("missing filter births or target-only control signal")
            if is_veto and data["filter_feedback"].any():
                raise ValueError("contaminated veto arm")
            if not is_veto and not data["filter_feedback"].any():
                raise ValueError("missing filter signal in full setup arm")
    if not setup["pyrite"]["verified_untagged"]:
        raise ValueError("missing uninstrumented aperture parity")
    if setup["pyrite"]["provenance"] != setup["pyrite-veto"]["provenance"]:
        raise ValueError("PyRITE control did not reuse the production source")
    control = setup["pyrite"]["counts"]["control"]
    if not np.allclose(control, setup["pyrite-veto"]["counts"]["all"], atol=0, rtol=1e-11):
        raise ValueError("paired control disagrees with physical PyRITE veto")
    if setup["pyrite"]["counts"]["target_only"] != setup["pyrite-veto"]["counts"]["target_only"]:
        raise ValueError("lost target-only feedback in PyRITE veto")


def read_protocol():
    """Check the preregistration and independent setup before reading the holdout."""
    path = RESULTS / "protocol.json"
    if file_sha256(path) != PROTOCOL_SHA256:
        raise ValueError("changed named-filter protocol")
    protocol = _load(path)
    setup = RESULTS / "setup.json.gz"
    if file_sha256(setup) != protocol["setup"]["evidence_sha256"]:
        raise ValueError("changed setup evidence")
    verify_setup(_load(setup), protocol)
    return protocol


def _collect(directory, engine, protocol):
    """Check each transferred file and bind each retained reduction to its raw log."""
    spec = protocol[engine]
    dirs = sorted(directory.glob("shard-*"))
    if [d.name for d in dirs] != [f"shard-{i:04d}" for i in range(spec["shards"])]:
        raise ValueError("missing or unexpected shard directories")
    rows = []
    manifests = hashlib.sha256()
    seconds, peak = [], []
    for i, d in enumerate(dirs):
        path = d / f"{engine}.json.gz"
        row = _load(path)
        if (d / "revision").read_text().strip() != protocol["acquisition"]["revision"]:
            raise ValueError("wrong deployed revision")
        if row["seed"] != spec["first_seed"] + i:
            raise ValueError("seed does not match shard")
        resources = d / f"{engine}.resources"
        expected = {f.name: file_sha256(f) for f in (d / "revision", path, resources)}
        if engine == "geant4":
            expected["geant4.mac"] = file_sha256(d / "geant4.mac")
            expected["geant4.log.gz"] = row["log_sha256"]
            if expected["geant4.mac"] != row["macro_sha256"]:
                raise ValueError("mismatched macro")
            log = d / "geant4.log.gz"
            if log.exists() and file_sha256(log) != row["log_sha256"]:
                raise ValueError("mismatched Geant4 log")
        manifest = (d / "SHA256SUMS").read_bytes()
        if sorted(manifest.decode().splitlines()) != sorted(
            f"{h}  {k}" for k, h in expected.items()
        ):
            raise ValueError(f"bad capture checksums in {d}")
        manifests.update(manifest)
        elapsed, rss = resources.read_text().split()
        seconds.append(float(elapsed))
        peak.append(int(rss))
        rows.append(dict(row, capture_sha256=expected[path.name]))
    return rows, dict(
        array_job=int(directory.name),
        joined_manifests_sha256=manifests.hexdigest(),
        summed_score_seconds=round(sum(seconds), 2),
        maximum_rss_KiB=max(peak),
    )


def collect(pyrite_dir, geant4_dir, output):
    """Write a new compact replay bundle from two complete, verified job directories."""
    protocol = read_protocol()
    p, p_manifest = _collect(pyrite_dir, "pyrite", protocol)
    g, g_manifest = _collect(geant4_dir, "geant4", protocol)
    report = compare(p, g, protocol)
    output.mkdir(parents=True, exist_ok=False)
    for engine, rows in (("pyrite", p), ("geant4", g)):
        _write(output / f"{engine}.json.gz", {"rows": rows})
    (output / "report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    provenance = dict(
        protocol_sha256=PROTOCOL_SHA256,
        pyrite=p_manifest,
        geant4=g_manifest,
        files_sha256={
            name: file_sha256(output / name)
            for name in ("pyrite.json.gz", "geant4.json.gz", "report.json")
        },
    )
    (output / "provenance.json").write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
    return report


def _same_report(computed, recorded):
    """Allow floating reduction roundoff only, with no absolute floor at zero."""
    if isinstance(computed, dict):
        return (
            isinstance(recorded, dict)
            and computed.keys() == recorded.keys()
            and all(_same_report(v, recorded[k]) for k, v in computed.items())
        )
    if isinstance(computed, (list, tuple)):
        return (
            isinstance(recorded, list)
            and len(computed) == len(recorded)
            and all(_same_report(c, r) for c, r in zip(computed, recorded, strict=True))
        )
    if isinstance(computed, float):
        return isinstance(recorded, float) and math.isclose(computed, recorded, rel_tol=1e-12)
    return type(computed) is type(recorded) and computed == recorded


def replay(directory=RESULTS):
    """Validate hashes, repeat both reductions and check the entire recorded report."""
    protocol = read_protocol()
    meta = _load(directory / "provenance.json")
    if meta["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("evidence from a different protocol")
    for name in ("pyrite.json.gz", "geant4.json.gz", "report.json"):
        if file_sha256(directory / name) != meta["files_sha256"][name]:
            raise ValueError(f"changed evidence: {name}")
    p, g = (_load(directory / f"{engine}.json.gz")["rows"] for engine in ("pyrite", "geant4"))
    report = compare(p, g, protocol)
    if not _same_report(report, _load(directory / "report.json")):
        raise ValueError("replay does not match recorded report")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=2, type=Path, metavar=("PYRITE_DIR", "GEANT4_DIR"))
    parser.add_argument("--output", type=Path, help="new destination for --collect")
    args = parser.parse_args()
    if bool(args.collect) != bool(args.output):
        parser.error("use --collect with --output, or neither for the pinned replay")
    report = collect(*args.collect, args.output) if args.collect else replay()
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
