"""Run selected ledger checks and archive *unreviewed* dated evidence (#344).

This orchestrates the existing ``pyrite-dev validation-records`` collector,
not a new physics verdict. ``--publish`` is an explicit maintainer operation;
scheduled jobs only upload the isolated output as an artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pyrite.devtools.validation_ledger import (
    parse_ledger_parts,
    render_status_summary,
    write_or_check,
)
from pyrite.validation.check_records import (
    CHECK_LEDGER_IDS,
    ValidationRecord,
    current_revision,
    read_record_file,
    read_records,
    verdict_for_exit,
    write_records,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_MATH = "reproducible"
# Deliberately small and non-interactive. Other checks may require a compiler,
# independent oracle, heavyweight transport, stored golden, or GPU hardware.
DEFAULT_CPU_CHECKS = (
    # These producers return nonzero on a failed scientific comparison. Do not
    # include report-only diagnostics: exit 0 there does not establish a pass.
    "checks/brem_angular_comparison.py",
    "checks/transition_radiation_omission.py",
    "checks/longitudinal_coherence_regimes.py",
    "checks/shell_ionization_comparison.py",
    "checks/dans_diffraction_oracle.py",
    "checks/xraylib_cascade_oracle.py",
    "checks/channeling_modulated_emission.py",
)


# Entry-point review establishes exit-code gates for these exact invocations.
# A canonical claim association alone is not publication eligibility. Keep
# argument-bearing capture/reduction modes and report-only diagnostics out.
CPU_RECIPES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(DEFAULT_CPU_CHECKS, ()),
    "checks/brem_source_comparison.py": ("--download",),
    "checks/shell_ionization_comparison.py": ("--download",),
    "checks/dans_diffraction_oracle.py": (),
    "checks/xraylib_cascade_oracle.py": (),
    "checks/quantum_decoherence_budget.py": (),
    "checks/channeling_modulated_emission.py": (),
    "checks/multilayer_validation_check.py": (),
    "checks/multilayer_slice3_check.py": (),
    "checks/channeling_handoff.py": (),
    "checks/mosaic_mc_check.py": (),
    # Full ensemble only: --quick cannot meet the 1% convergence gate.
    "checks/shell_secondary_transport_observables.py": (),
}


def validate_recipes(checks: list[str]) -> None:
    """Fail before execution/publication unless each invocation has a gate."""
    if len(set(checks)) != len(checks):
        raise ValueError("each CPU recipe may run only once per refresh")
    for check in checks:
        if check not in CPU_RECIPES or not CHECK_LEDGER_IDS.get(check):
            raise ValueError(f"no reviewed CPU recipe for {check}; see checks/README.md")


def selected_checks(requested: list[str], *, all_mapped: bool) -> list[str]:
    """Resolve names against the canonical mapping; never execute arbitrary paths."""
    selected = (
        sorted(path for path, ids in CHECK_LEDGER_IDS.items() if ids)
        if all_mapped
        else list(DEFAULT_CPU_CHECKS)
    )
    for raw in requested:
        path = Path(raw).as_posix()
        if not path.startswith("checks/") or path not in CHECK_LEDGER_IDS:
            raise ValueError(f"not a mapped check: {raw}")
        if path not in selected:
            selected.append(path)
    return selected


def summarize(exit_codes: dict[str, int], records_dir: Path, revision: str):
    """Validate the files against the actual invocations before preview or publication."""
    rows = []
    validated: dict[str, tuple[ValidationRecord, ...]] = {}
    for check, code in exit_codes.items():
        path = records_dir / f"{Path(check).stem}.jsonl"
        verdict = verdict_for_exit(code)
        try:
            if code == 2:
                # The interpreter and argparse also exit 2 on invocation errors.
                # Reviewed producers print one of these markers on an actual skip.
                log = records_dir.parent / f"{path.stem}.log"
                with log.open(encoding="utf-8") as stream:
                    if not any(line.startswith(("SKIP:", "RESULT: SKIP")) for line in stream):
                        raise ValueError(f"exit 2 without an explicit skip for {check}")
            records = read_record_file(path)
            if sorted(r.ledger_id for r in records) != sorted(CHECK_LEDGER_IDS[check]) or any(
                r.check != check or r.revision != revision or r.verdict != verdict for r in records
            ):
                raise ValueError(f"incomplete or mismatched records for {check}")
        except (OSError, ValueError) as exc:
            rows.append({"check": check, "verdict": "fail", "error": str(exc)})
            continue
        validated[path.name] = records
        rows.append({"check": check, "claims": list(CHECK_LEDGER_IDS[check]), "verdict": verdict})
    expected_files = {f"{Path(check).stem}.jsonl" for check in exit_codes}
    for path in sorted(records_dir.glob("*.jsonl")):
        if path.name not in expected_files:
            rows.append({"check": path.name, "verdict": "fail", "error": "unexpected record file"})
    return rows, validated


def refresh(
    checks: list[str], output_dir: Path, *, publish: bool = False, repo: Path = ROOT
) -> int:
    """Execute all selected producers, preserving failures and a status snapshot."""
    validate_recipes(checks)
    ledger = repo / "docs" / "validation" / "physics-validation-ledger.md"
    if not ledger.is_file():
        raise ValueError(f"ledger input is required before refresh: {ledger}")
    entries = parse_ledger_parts(ledger)
    output_dir.mkdir(parents=True, exist_ok=False)
    records_dir = output_dir / "records"
    records_dir.mkdir()
    revision = current_revision()
    exit_codes = {}
    commands: list[dict[str, object]] = []
    for check in checks:
        print(f"=== validation: {check}", flush=True)
        command = [
            sys.executable,
            "-m",
            "pyrite._dev",
            "validation-records",
            "--output-dir",
            str(records_dir.resolve()),
            "--",
            check,
            *CPU_RECIPES[check],
        ]
        env = {**os.environ, "PYRITE_MC_BACKEND": "cpu", "PYRITE_MATH": REFERENCE_MATH}
        env.pop("PYRITE_TEST_BACKEND", None)
        log_file = output_dir / f"{Path(check).stem}.log"
        started = time.monotonic()
        with log_file.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                command,
                cwd=repo,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        exit_codes[check] = completed.returncode
        print(f"  exit {completed.returncode} (log: {log_file})", flush=True)
        if verdict_for_exit(completed.returncode) == "fail":
            print(log_file.read_text(encoding="utf-8")[-4000:], file=sys.stderr)
        commands.append(
            {
                "check": check,
                "args": list(CPU_RECIPES[check]),
                "exit_code": completed.returncode,
                "elapsed_seconds": time.monotonic() - started,
                "log": log_file.name,
            }
        )
    rows, validated = summarize(exit_codes, records_dir, revision)
    status = int(any(row["verdict"] == "fail" for row in rows))
    historical = read_records(ledger.with_name("check-records"))
    current = [record for records in validated.values() for record in records]
    (output_dir / "status-summary.md").write_text(
        render_status_summary(entries, (*historical, *current)),
        encoding="utf-8",
    )
    report = {
        "schema": 1,
        "revision": revision,
        "math": REFERENCE_MATH,
        "recorded_at": datetime.now(UTC).isoformat(),
        "checks": rows,
        "commands": commands,
        "result": "fail" if status else "pass_or_skip",
        "publication": "unreviewed; artifact only",
    }
    manifest = output_dir / "manifest.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if publish:
        # Failed runs are never promoted into tracked evidence by automation.
        if status:
            raise RuntimeError("cannot publish a failed refresh")
        destination = ledger.with_name("check-records")
        for name, records in validated.items():
            write_records(destination / name, list(records))
        write_or_check(ledger, check=False)
        report["publication"] = "maintainer-published"
        manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--check", action="append", default=[], help="extra reviewed CPU recipe path"
    )
    parser.add_argument(
        "--all-mapped",
        action="store_true",
        help="request all mapped producers (refused until every recipe is reviewed)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="maintainer-only: copy evidence into tracked ledger and regenerate",
    )
    args = parser.parse_args(argv)
    if args.all_mapped and args.publish:
        parser.error(
            "--all-mapped includes diagnostic producers without scientific failure gates; "
            "review verdicts before publishing evidence"
        )
    try:
        selected = selected_checks(args.check, all_mapped=args.all_mapped)
        return refresh(selected, args.output_dir, publish=args.publish)
    except (ValueError, RuntimeError) as exc:
        print(f"validation refresh: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
