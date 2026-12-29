"""Build a self-contained, offline reader from the audit tables on stdout."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
METHODS = [
    ("poly_{s}", "Polynomial, full support"),
    ("{s}_100", "100 rad, original sine"),
    ("poly100_{s}", "100 rad, polynomial"),
    ("protected_{s}", "100 rad, phase check"),
    ("outer_{s}", "100 rad, both checks"),
    ("{s}_25", "25 rad, original sine"),
    ("poly25_{s}", "25 rad, polynomial"),
]
FLOORS = ("0", "1e-06", "0.0001", "0.001", "0.01", "0.1")


def read_table(name):
    with (HERE / "data" / f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def observations(timings):
    cost = {r["experiment"]: r for r in timings}
    errors = {
        (r["experiment"], r["signal"], r["blur_fwhm_eV"]): r for r in read_table("coarse-errors")
    }

    def record(row):
        levels = [
            [
                float(row["max_" + floor]) * 100,
                float(row["eV_" + floor]),
                int(row["over_pct_" + floor]),
                int(row["n_" + floor]),
            ]
            for floor in FLOORS
        ]
        return [float(row["integral_bias"]) * 1e6, levels]

    def option(scene, pattern, name):
        key = "optin_" + pattern.format(s=scene)
        return dict(
            label=name,
            a=float(cost[key]["base_ms"]),
            b=float(cost[key]["trial_ms"]),
            records=[
                record(errors[key, signal, blur])
                for signal in ("line", "line_with_continuum")
                for blur in ("0", "130")
            ],
        )

    return {
        scene: [option(scene, pattern, name) for pattern, name in METHODS]
        for scene in ("h", "s", "m", "ha")
    }


def render():
    standard = read_table("production-checks") + read_table("standard-production")
    fast = read_table("fast-production") + read_table("fast-math")
    timings = []
    for track, group in (("standard", standard), ("fast", fast)):
        for row in group:
            timings.append(
                dict(track=track, **{k: v for k, v in row.items() if not k.endswith("_samples_ms")})
            )
    payload = dict(observations=observations(fast), timings=timings)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (HERE / "explore.html.in").read_text(encoding="utf-8").replace("{{DATA}}", data)


if __name__ == "__main__":
    print(render())
