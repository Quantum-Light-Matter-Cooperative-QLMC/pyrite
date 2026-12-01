"""Rerun the CLEO RTX 5080 precision benchmark at 5,000 primaries."""

import argparse
import json
from pathlib import Path

from precision_score import RETRY_REPEATS, TARGET_RSE, measure
from precision_transport import BLOCK, POLICY, make_case, request

from pyrite.validation.check_records import current_revision

HISTORIES = 5000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    case = make_case()
    if case["bremsstrahlung_model"] != "bremslib":
        raise ValueError("this benchmark requires BremsLib")
    request(case, 1000104, 1, POLICY)
    report = dict(
        revision=current_revision(),
        scene="w-1MeV-100um",
        observable="escaping BremsLib yield >=10 keV at 90 degrees",
        target_rse=TARGET_RSE,
        block_histories=BLOCK,
        warmup_histories=BLOCK,
        policy=POLICY.to_dict(),
        stages=[dict(histories=HISTORIES, repeats=[])],
        status="pending",
    )
    repeats = report["stages"][0]["repeats"]
    for seed in RETRY_REPEATS:
        repeats.append(measure(case, seed, HISTORIES // BLOCK))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["status"] = "met" if all(row["rse"] <= TARGET_RSE for row in repeats) else "unmet"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
