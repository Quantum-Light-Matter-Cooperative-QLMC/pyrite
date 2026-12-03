"""Expand the frozen #510 matrix or the #1660 forward spectral contract."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from pyrite.perf.benchmark_matrix import (
    RANGE_COLUMNS,
    SPECTRAL_ENERGIES_KEV,
    SPECTRAL_MATRIX_SCHEMA,
    coverage_table,
    expand_matrix,
    expand_spectral_scenes,
    parse_range_table,
)
from pyrite.perf.comparison import cone_solid_angle, spectral_edges_keV

HERE = Path(__file__).parent
REPO = HERE.parents[1]
LEGACY_SPEC = HERE / "matrix-spec.json"
FORWARD_SPEC = HERE / "forward-spectral-spec-v1.json"
FORWARD_MATRIX = REPO / "checks/geant4_performance/forward-spectral-v1.json"


def estar_to_csv(text):
    """Keep ESTAR text-output columns 1 (MeV) and 5 (CSDA range, g/cm^2).

    Only the full seven-column table is accepted: omitting a stopping-power
    column would silently shift CSDA range out of column 5.
    """
    if "CSDA" not in text:
        raise ValueError("ESTAR text has no CSDA column header")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(RANGE_COLUMNS)
    for line in text.splitlines():
        fields = line.split()
        try:
            [float(v) for v in fields]
        except ValueError:
            continue
        if not fields:
            continue
        if len(fields) != 7:
            raise ValueError(f"ESTAR row needs all seven columns, space-delimited: {line!r}")
        writer.writerow([fields[0], fields[4]])
    return out.getvalue()


def pinned_estar_ranges(spec, spec_dir):
    """Return ``MATERIAL=PATH`` items for the spec's committed ESTAR files."""
    files = spec["range_source"].get("estar_files", {})
    return [f"{material}={spec_dir / path}" for material, path in files.items()]


def build_forward_spectral():
    """Build the campaign contract from the pinned design and ESTAR bytes."""
    raw_spec = FORWARD_SPEC.read_bytes()
    spec = json.loads(raw_spec)
    raw_materials = LEGACY_SPEC.read_bytes()
    materials = json.loads(raw_materials)
    estar_files = materials["range_source"]["estar_files"]
    sources, ranges = {}, {}
    for key, expected in spec["pinned_estar_input_sha256"].items():
        path = (HERE / estar_files[key]).resolve()
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"changed pinned ESTAR input for {key}: {path}")
        table = parse_range_table(estar_to_csv(raw.decode("utf-8")))
        ranges[key] = table
        sources[key] = {
            "path": path.relative_to(REPO).as_posix(),
            "input_sha256": expected,
            "canonical_csv_sha256": table["sha256"],
        }
    cases = expand_spectral_scenes(materials, ranges)
    acceptances = {}
    for angle in spec["pilot"]["screen_half_angles_deg"]:
        radians = math.radians(angle)
        acceptances[str(angle)] = {
            "axis": [0, 0, 1],
            "half_angle_deg": angle,
            "min_cosine": 0.0 if angle == 90 else math.cos(radians),
            "solid_angle_sr": 2 * math.pi if angle == 90 else cone_solid_angle(radians),
        }
    return {
        "schema": SPECTRAL_MATRIX_SCHEMA,
        "spec_sha256": hashlib.sha256(raw_spec).hexdigest(),
        "legacy_material_spec_sha256": hashlib.sha256(raw_materials).hexdigest(),
        "range_sources": sources,
        **spec,
        "n_cases": len(cases),
        "cases": cases,
        "fine_edges_keV": {str(e): spectral_edges_keV(e) for e in SPECTRAL_ENERGIES_KEV},
        "forward_acceptances": acceptances,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument(
        "--forward-spectral", action="store_true", help="build the pinned #1660 contract"
    )
    parser.add_argument(
        "--range",
        action="append",
        default=[],
        metavar="MATERIAL=PATH",
        help="pinned CSDA-range CSV, or raw ESTAR text with --estar; "
        "default: the spec's committed ESTAR files",
    )
    parser.add_argument("--estar", action="store_true", help="range files are ESTAR text output")
    parser.add_argument(
        "--audit-pyrite", action="store_true", help="audit local PyRITE source tables"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.audit_pyrite and not (args.forward_spectral and args.output):
        parser.error("--audit-pyrite requires --forward-spectral and an explicit --output")
    if args.forward_spectral:
        if args.spec or args.range or args.estar:
            parser.error("--forward-spectral uses only the committed design and ESTAR pins")
        matrix = build_forward_spectral()
        output = args.output or FORWARD_MATRIX
        if args.audit_pyrite:
            from pyrite.perf._benchmark_tables import spectral_table_audit

            audit = spectral_table_audit(matrix)
            output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
            print(f"{audit['status']} PyRITE table audit -> {output}")
            return
        output.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
        print(f"{matrix['n_cases']} forward spectral candidates -> {output}")
        return
    args.spec = args.spec or LEGACY_SPEC
    args.output = args.output or HERE / "matrix.json"
    spec_bytes = args.spec.read_bytes()
    spec = json.loads(spec_bytes)
    estar = args.estar or not args.range
    items = args.range or pinned_estar_ranges(spec, args.spec.parent)
    ranges, sources = {}, {}
    for item in items:
        material, _, path = item.partition("=")
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8")
        table = parse_range_table(estar_to_csv(text) if estar else text)
        ranges[material] = table
        sources[material] = {
            "path": Path(path).resolve().relative_to(REPO).as_posix(),
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "canonical_csv_sha256": table["sha256"],
        }
    cases = expand_matrix(spec, ranges)
    ids = {case["id"] for case in cases}
    missing = [i for i in spec["interaction_checks"]["angle_x_thickness"] if i not in ids]
    if missing:
        raise SystemExit(f"interaction checks name unknown cases: {missing}")
    matrix = {
        "schema": "pyrite.equal-precision.matrix.v1",
        "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "range_sources": sources,
        "detector_frame": spec["detector_frame"],
        "n_cases": len(cases),
        "status_counts": {
            s: sum(c["status"] == s for c in cases) for s in sorted({c["status"] for c in cases})
        },
        "coverage": coverage_table(cases),
        "cases": cases,
    }
    args.output.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases -> {args.output} {matrix['status_counts']}")


if __name__ == "__main__":
    main()
