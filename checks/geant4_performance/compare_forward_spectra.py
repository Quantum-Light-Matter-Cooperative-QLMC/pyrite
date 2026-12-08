"""Measure and plot two #1660 workload D pilot spectra on shared energy bins."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from geant4_spectral import MANIFEST, load_shard
from spectral_tally import N_AGG, SPECTRAL_FIELDS, STRIDE, check_identity, merge_tallies, summarize

from pyrite._util.hashing import file_sha256
from pyrite.perf.benchmark_matrix import load_spectral_manifest
from pyrite.perf.comparison import resolve_spectral_request
from pyrite.perf.precision import primary_moments

HERE = Path(__file__).resolve().parent
SCENES = ("spectral-v1-tungsten-300kev-tr0.1-0deg", "spectral-v1-silicon-1000kev-tr0.1-0deg")


def read_json(path):
    return json.loads(path.read_text())


def run_script(script, log, *args, env=None):
    print(f"Running {script} → {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(
            [sys.executable, str(HERE / script), *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"{script} exited {result.returncode}; see {log}")


def run_pyrite(directory, request, histories, seed):
    request_path = directory / "request.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    edges_path = directory / "edges-eV.json"
    edges_path.write_text(json.dumps([1e3 * edge for edge in request["fine_edges_keV"]]) + "\n")
    capture = directory / "tracks"
    replay = directory / "pyrite.json"
    env = {
        **os.environ,
        "PYRITE_MC_BACKEND": "cpu",
        "PYRITE_FP64": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    }
    run_script(
        "pyrite_bench.py",
        directory / "pyrite-capture.log",
        request["scene"]["id"],
        "--forward-request",
        request_path,
        "--histories",
        histories,
        "--seed",
        seed,
        "--transport-core",
        "per-electron",
        "--transport-precision",
        "fp64",
        "--block",
        8,
        "--warmup-histories",
        1,
        "--capture-only",
        "--capture-tracks",
        capture,
        "--output",
        directory / "pyrite-capture.json",
        env=env,
    )
    run_script(
        "replay_cone.py",
        directory / "pyrite-replay.log",
        capture,
        "--workload",
        "D",
        "--bin-edges",
        edges_path,
        "--half-angle-deg",
        request["acceptance"]["half_angle_deg"],
        "--score-floor-ev",
        1e3 * request["score_floor_keV"],
        "--escape-angular-frame",
        "electron-relative",
        "--angular-order",
        6,
        "--energy-order",
        4,
        "--output",
        replay,
        env=env,
    )


def pyrite_spectrum(path, request):
    record = read_json(path)
    rule = record["spectral_rule"]
    edges = np.asarray(request["fine_edges_keV"])
    if (
        record["capture_metadata"]["forward_request"] != request
        or record["real_dtype"] != "float64"
        or record["physics_fallbacks"]
        or rule["workload"] != "D"
        or rule["half_angle_deg"] != request["acceptance"]["half_angle_deg"]
        or rule["score_floor_eV"] != 1e3 * request["score_floor_keV"]
        or not np.array_equal(rule["bin_edges_eV"], 1e3 * edges)
    ):
        raise ValueError(f"{path}: PyRITE replay does not match the escape request")
    scores_path = path.with_suffix(".npz")
    if file_sha256(scores_path) != record["raw_scores_sha256"]:
        raise ValueError(f"{scores_path}: score checksum mismatch")
    n = record["histories"]
    with np.load(scores_path) as scores:
        fine = scores["escape_photons"]
        if fine.shape != (n, edges.size - 1) or not np.array_equal(
            scores["primary_ids"], np.arange(n)
        ):
            raise ValueError(f"{path}: incomplete PyRITE score population")
    coarse = fine.reshape(n, -1, STRIDE).sum(axis=2)
    return (
        coarse.mean(axis=0),
        coarse.std(axis=0, ddof=1) / np.sqrt(n),
        dict(histories=n, total=primary_moments(coarse.sum(axis=1)), records=[str(path)]),
    )


def geant4_spectrum(paths, request):
    tallies = []
    for path in paths:
        record = read_json(path)
        if (
            record["request_sha256"] != request["request_sha256"]
            or record["shard"]["request_sha256"] != request["request_sha256"]
            or record["bounds"]["runtime"]["brems_angular"]["generator"] != "AngularGen2BS"
        ):
            raise ValueError(f"{path}: Geant4 record does not match the 2BS escape request")
        tally = load_shard(path)
        check_identity(tally)
        header = tally["header"]
        if (
            header["workload"] != "D"
            or header["floor_keV"] != request["score_floor_keV"]
            or header["min_cosine"] != request["acceptance"]["min_cosine"]
            or not np.array_equal(header["edges_keV"], request["fine_edges_keV"])
        ):
            raise ValueError(f"{path}: Geant4 tally settings differ from the request")
        tallies.append(tally)

    if any(tally["build_identity"] != tallies[0]["build_identity"] for tally in tallies):
        raise ValueError("Geant4 shards use different builds or data")
    tally = merge_tallies(tallies) if len(tallies) > 1 else tallies[0]
    summary = summarize(tally)
    field = SPECTRAL_FIELDS.index("escape_count")
    means = summary["fine_mean"][field].reshape(-1, STRIDE).sum(axis=1)
    # Use the exact coarse score covariance. Fine bins from one primary can covary.
    first = N_AGG + field * means.size
    coarse_variance = np.diag(summary["cov_mean"])[first : first + means.size]
    return (
        means,
        np.sqrt(np.maximum(coarse_variance, 0)),
        dict(
            histories=summary["n"],
            total=summary["aggregates"]["escape_count"],
            records=[str(path) for path in paths],
        ),
    )


def measure(directory, request, args, archived, index):
    if not args.plot_only:
        directory.mkdir()
        if not archived:
            output = directory / "geant4.json"
            run_script(
                "geant4_spectral.py",
                directory / "geant4.log",
                "run",
                request["scene"]["id"],
                "--workload",
                request["workload"],
                "--arm",
                request["arm"],
                "--width",
                request["geometry"]["width_x_mm"],
                "--half-angle",
                request["acceptance"]["half_angle_deg"],
                "--floor",
                request["score_floor_keV"],
                "--histories",
                args.geant4_histories,
                "--warmup",
                0,
                "--threads",
                args.threads,
                "--seed",
                args.seed + 2 * index + 1,
                "--purpose",
                "pilot",
                "--executable",
                args.geant4_executable,
                "--output",
                output,
            )
    paths = archived or [directory / "geant4.json"]
    geant4 = geant4_spectrum(paths, request)
    if not args.plot_only:
        run_pyrite(directory, request, args.pyrite_histories, args.seed + 2 * index)
    return geant4, pyrite_spectrum(directory / "pyrite.json", request)


def plot(output, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(11.5, 5.1), layout="constrained")
    fig.suptitle("Forward bremsstrahlung escape · PyRITE vs Geant4", fontsize=17, weight="bold")
    rows = []
    for axis, (request, geant4, pyrite) in zip(axes, results, strict=True):
        scene = request["scene"]
        edges = np.asarray(request["fine_edges_keV"])[::STRIDE]
        widths = np.diff(edges)
        centers = np.sqrt(edges[:-1] * edges[1:])
        for name, color, (means, se, info) in (
            ("PyRITE", "#006A80", pyrite),
            ("Geant4 2BS", "#B74421", geant4),
        ):
            density, error = means / widths, se / widths
            label = f"{name}  ·  {info['histories']:,} electrons"
            occupied = density > 0
            if name == "PyRITE":
                axis.stairs(
                    np.where(occupied, density, np.nan),
                    edges,
                    baseline=None,
                    color=color,
                    linewidth=1.8,
                    label=label,
                )
                low = np.where(density > error, density - error, np.nan)
                high = density + error
                axis.fill_between(
                    edges,
                    np.r_[low, low[-1]],
                    np.r_[high, high[-1]],
                    step="post",
                    color=color,
                    alpha=0.22,
                    linewidth=0,
                )
            else:
                positive_lower = (density > error) & ~np.isclose(density, error, atol=0)
                lower_error = np.where(positive_lower, error, 0)
                axis.errorbar(
                    centers[occupied],
                    density[occupied],
                    yerr=(lower_error[occupied], error[occupied]),
                    fmt="o",
                    color=color,
                    markersize=3.5,
                    capsize=2,
                    label=label,
                )
            rows.extend(
                (scene["id"], name, info["histories"], lo, hi, value, err)
                for lo, hi, value, err in zip(edges[:-1], edges[1:], density, error, strict=True)
            )
        element = scene["composition"][0]["element"]
        axis.set_title(
            f"{element} · {scene['energy_keV']:,} keV beam · {scene['thickness_um']:.2f} µm slab"
        )
        axis.set(
            xscale="log",
            yscale="log",
            xlim=(request["score_floor_keV"], edges[-1]),
            xlabel="Photon energy (keV)",
        )
        axis.grid(alpha=0.20)
        axis.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("Photons per incident electron per keV")
    fig.supxlabel(
        "Pilot samples · 30° half-angle · 10 keV floor · ±1 primary-level SE · positive values shown",
        fontsize=10,
    )
    fig.savefig(output / "spectra.png", dpi=180)
    plt.close(fig)
    with (output / "spectra.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "scene",
                "engine",
                "histories",
                "low_keV",
                "high_keV",
                "photons_per_primary_per_keV",
                "standard_error",
            )
        )
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--geant4-executable", type=Path, help="Geant4 11.4.2 Release+MT g4bench")
    source.add_argument(
        "--geant4-record", type=Path, nargs="+", help="existing shards for both scenes"
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="reuse measurements in the output directory"
    )
    parser.add_argument(
        "--pyrite-histories",
        type=int,
        default=48,
        help="PyRITE electrons per scene (default: %(default)s)",
    )
    parser.add_argument(
        "--geant4-histories",
        type=int,
        default=500_000,
        help="Geant4 electrons per scene (default: %(default)s)",
    )
    parser.add_argument("--threads", type=int, default=2, help="Geant4 worker count")
    parser.add_argument("--seed", type=int, default=166_600)
    args = parser.parse_args()
    if not (args.plot_only or args.geant4_executable or args.geant4_record):
        parser.error("measuring requires --geant4-executable or --geant4-record")
    if min(args.pyrite_histories, args.geant4_histories) < 2 or args.threads < 1:
        parser.error("need at least two histories per engine and one Geant4 thread")
    if not 1 <= args.seed < 2**31 - 1_000_004:
        parser.error("--seed out of range for the separate Geant4 streams")
    if args.geant4_executable:
        args.geant4_executable = args.geant4_executable.resolve(strict=True)
    archives = {scene: [] for scene in SCENES}
    for path in args.geant4_record or ():
        scene = read_json(path)["case"]
        if scene not in archives:
            parser.error(f"{path}: unexpected scene {scene}")
        archives[scene].append(path.resolve())
    if args.geant4_record and not all(archives.values()):
        parser.error("--geant4-record requires at least one shard for each scene")
    manifest = load_spectral_manifest(MANIFEST)
    if not args.plot_only:
        args.output.mkdir(parents=True)
    results = []
    for index, scene in enumerate(SCENES):
        request = resolve_spectral_request(
            manifest, scene, "D", "ss", half_angle_deg=30, width_mm=10, score_floor_keV=10
        )
        geant4, pyrite = measure(args.output / scene, request, args, archives[scene], index)
        results.append((request, geant4, pyrite))
    plot(args.output, results)
    summary = [
        {"request": request, "geant4": geant4[2], "pyrite": pyrite[2]}
        for request, geant4, pyrite in results
    ]
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output / "spectra.png")


if __name__ == "__main__":
    main()
