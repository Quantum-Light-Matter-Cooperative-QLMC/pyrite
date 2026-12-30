"""Render the checked-in paired GPU measurements as a self-contained HTML file."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent


def read_rows(name):
    """Read one JSON object per measurement without depending on the GPU runtime."""
    with (HERE / "data" / f"{name}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def render():
    tables = (
        "rotated",
        "paired",
        "main",
        "sensitivity",
        "repeatability",
        "admission",
        "axis-admission",
        "t400",
        "replication",
        "timing-noise",
        "grid-scan",
        "continuum",
        "continuum-kernel",
        "pool-cadence",
        "case-batches",
        "quickstart-seeds",
        "series",
    )
    rows = {name: read_rows(name) for name in tables}
    with (HERE / "data" / "wings.csv").open(encoding="utf-8", newline="") as stream:
        rows["wings"] = list(csv.DictReader(stream))
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = (HERE / "explore.html.in").read_text(encoding="utf-8")
    return template.replace("{{DATA}}", payload)


if __name__ == "__main__":
    print(render())
