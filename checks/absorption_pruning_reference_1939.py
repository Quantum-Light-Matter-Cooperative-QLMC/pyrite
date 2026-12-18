"""Read back one complete, fixed-budget #1939 independent FP64 reference.

Run with the independent-v1 archive and backend. Never estimate a reference
from a partial job array. A passing reference is only an input to #1938.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256
from pyrite.perf._reliable_replicates import _statistic
from scripts.reliable_precision.spectral_readback import integrate, read_fields

SEAL = "789d37cd380bbef4d271460655b11b95c323e0f38ece85f4ce2fca9a89e953a5"


def verify_manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        key = Path(name)
        if key.is_absolute() or ".." in key.parts or key in entries:
            raise ValueError("invalid archive path")
        if file_sha256(path.parent / key) != digest:
            raise ValueError(f"checksum mismatch for {key}")
        entries[key] = digest
    return entries


def summarize(matrix, scales, cfg):
    """Simultaneous Bonferroni intervals at the single predetermined budget."""
    count = cfg["size"] * cfg["blocks"]
    names = list(cfg["bands"])
    if matrix.shape != (count, len(names)) or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("expected the complete nonnegative reference")
    alpha = (1 - cfg["coverage"]) / len(names)
    settings = cfg["confirmation"]
    target = dict(
        min_realizations=count, max_centered_variance_share=settings["max_centered_variance_share"]
    )
    observations = {}
    for name, x in zip(names, matrix.T, strict=True):
        if not np.isfinite(scales[name]) or scales[name] <= 0:
            raise ValueError("invalid scale")
        result = _statistic(x, target, alpha)
        center, width = result["interval_center"], result["half_width"]
        percent = None if width is None else 100 * width / scales[name]
        passed = bool(
            percent is not None
            and percent <= cfg["max_percent"]
            and result["tail_pass"]
            and result["variance_statistic"] <= settings["variance_target"]
        )
        observations[name] = dict(
            **result,
            interval=None if width is None else [center - width, center + width],
            half_width_percent_of_shared_scale=percent,
            passed=passed,
        )
    return dict(
        complete=count,
        observations=observations,
        reference_status="passed"
        if all(o["passed"] for o in observations.values())
        else "inconclusive",
    )


def read_unit(folder, row, offset, stream, cfg, entries):
    if row["offset"] != offset or row["stream"] != stream or row["draws"] != cfg["draws"]:
        raise ValueError("wrong stream, population or offset")
    stats = row["dispatch"]
    launches = stats["launches"]
    if (
        stats["refusals"]
        or stats["p0_attenuation"]
        or stats["p0_coefficients"]
        or stats["threads"] != 128
        or stats["row_tile"] != 65536
        or stats["p0_launches"]
        or stats["mixed_attenuation"]
        or stats["mixed_cells"]
        or stats["compound_launches"]
        or stats["node_split"] != 1
        or not 0 < launches <= 256
        or launches != stats["spectrum_launches"]
        or launches != stats["escape_geometry"]["single"]
    ):
        raise ValueError("unexpected reference dispatch")
    path = Path("data") / f"{offset}-output.npz"
    if row["sha256"] != {"output": entries[path]}:
        raise ValueError("unmatched artifact receipt")
    fields = read_fields(folder / path, entries[path])
    for key in ("E_grid", "E_grid_brem"):
        if hashlib.sha256(fields[key].tobytes()).hexdigest() != cfg["warm"]["receipt"][key]:
            raise ValueError("changed reference grid")
    y = fields["brem_wide"]
    grid = fields["E_grid_brem"]
    if (
        y.shape != grid.shape
        or (y < 0).any()
        or not np.any(y > 0)
        or "brem_omission_bound" in fields
    ):
        raise ValueError("expected unpruned continuum")
    values = [integrate(grid, y, *band, "trapezoid") for band in cfg["bands"].values()]
    np.testing.assert_allclose(values, [row["bands"][k] for k in cfg["bands"]], rtol=1e-12, atol=0)
    return values


def audit(root, backend):
    manifest = root / "inputs.sha256"
    if file_sha256(manifest) != SEAL:
        raise ValueError("unrecognized reference design")
    verify_manifest(manifest)
    cfg = json.loads((root / f"{backend}.json").read_text())
    streams = json.loads((root / f"{backend}-streams.json").read_text())
    frozen = json.loads((root / "scales.json").read_text())
    scales = dict(zip(frozen["observables"], frozen["independent_scales"], strict=True))
    excluded = set(json.loads((root / "exclusions.json").read_text()))
    seeds = {str(i): s["continuation"] for i, s in enumerate(streams)}
    if (
        len(streams) != cfg["blocks"] * cfg["size"]
        or len(set(seeds.values())) != len(streams)
        or excluded.intersection(seeds.values())
    ):
        raise ValueError("invalid reference reservation")
    folders = [root / backend / f"block-{i}" for i in range(cfg["blocks"])]
    if not all(
        (f / "complete").is_file() and (f / "complete").read_text() == SEAL for f in folders
    ):
        raise ValueError("incomplete reference")
    values = []
    elapsed = 0.0
    manifests = []
    warmup = root / backend / "block--1"
    warm_files = verify_manifest(warmup / "SHA256SUMS")
    warm_pins = json.loads((warmup / "pins.json").read_text())
    if (
        Path("pins.json") not in warm_files
        or warm_pins["seal"] != SEAL
        or warm_pins["block"] != -1
        or warm_pins["revision"] != cfg["revision"]
        or f"backend='{backend}'" not in warm_pins["device"]
    ):
        raise ValueError("wrong warmup deployment")
    identity = {k: warm_pins[k] for k in ("device", "table", "table_key")}
    catalog = warm_files[Path("catalog.sha256")]
    for block, folder in enumerate(folders):
        entries = verify_manifest(folder / "SHA256SUMS")
        if (
            not {
                Path(name) for name in ("pins.json", "complete", "records.jsonl", "catalog.sha256")
            }
            <= entries.keys()
        ):
            raise ValueError("incomplete block manifest")
        manifests.append(file_sha256(folder / "SHA256SUMS"))
        pins = json.loads((folder / "pins.json").read_text())
        if pins["seal"] != SEAL or pins["revision"] != cfg["revision"] or pins["block"] != block:
            raise ValueError("wrong deployment or block")
        if entries[Path("catalog.sha256")] != catalog or any(
            pins[k] != v for k, v in identity.items()
        ):
            raise ValueError("device, catalog or W table changed")
        warm = read_fields(folder / "warm/100-output.npz", entries[Path("warm/100-output.npz")])
        if (
            hashlib.sha256(warm["brem_wide"].tobytes()).hexdigest()
            != cfg["warm"]["receipt"]["brem_wide"]
        ):
            raise ValueError("changed warmup")
        rows = (folder / "records.jsonl").read_text().splitlines()
        if len(rows) != cfg["size"]:
            raise ValueError("wrong block size")
        for line in rows:
            row = json.loads(line)
            i = len(values)
            values.append(read_unit(folder, row, i, streams[i], cfg, entries))
            if not np.isfinite(row["elapsed"]) or row["elapsed"] <= 0:
                raise ValueError("invalid acquisition time")
            elapsed += row["elapsed"]
    return dict(
        **summarize(np.array(values), scales, cfg),
        backend=backend,
        seal=SEAL,
        identity=dict(**identity, catalog_sha256=catalog),
        block_manifests=manifests,
        acquisition_seconds=elapsed,
        continuation_seeds=seeds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    args = parser.parse_args()
    report = audit(args.archive, args.backend)
    print(json.dumps(report, allow_nan=False, indent=2))
    if report["reference_status"] != "passed":
        raise SystemExit(1)
