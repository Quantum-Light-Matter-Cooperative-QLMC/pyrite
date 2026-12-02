"""Prepare the point-spot variant of the maintained #1595 fixture before any worker submission.

Run with the same explicit launch environment as thread_pipeline_native.py.
This checks real case lowering and scientific table availability, not full
transport or GPU parity. No jobs, checkpoints, or scheduler changes.
"""

import json
import runpy
from pathlib import Path

from pyrite.montecarlo.runner._thread_admission import prepare_thread_table_pins


def main():
    root = Path(__file__).resolve().parents[1]
    build = runpy.run_path(str(root / "checks/streamed_scoring_memory.py"))["_case"]
    cases = [
        build("hopg", 16, 30.0, 1e4, seed, point_spot=True, fixed_reflections=True)
        for seed in (1, 2)
    ]
    pins = prepare_thread_table_pins(cases)
    if pins.count != 6:
        raise RuntimeError(f"expected six prepared table entries, got {pins.count}")
    print(json.dumps({"cases": len(cases), "pinned_tables": pins.count, "prepared": True}))


if __name__ == "__main__":
    main()
