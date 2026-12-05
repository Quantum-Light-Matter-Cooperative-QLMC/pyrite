"""Float32 versus FP64 line-spectrum distortion as a function of spacing/ulp.

Evidence for the #101 tolerance-derived window floor ``spacing >= ulp(E_max)/rtol``.
Everything but the backend floating-point width is held fixed: one transport is
pickled once (``transport``), the production line reduction
(:meth:`pyrite.energy_grid.convergence_case.CaseLadder.lines`) is evaluated on
the same uniform windows in an FP64 process and in a float32 process
(``evaluate``), and ``compare`` reports the deviation of yield, centroid,
dominant-line FWHM (#110 physical-energy crossings), and the pointwise
lineshape against ``spacing / ulp``.

``REAL`` is fixed when :mod:`pyrite._backend` is imported, so each precision is
its own process. Float32 exists only on a GPU backend, which makes this remote
work (``python -m pyrite.energy_grid.convergence_job start-precision``).

Float32 ulp is constant on each binade ``[2**k, 2**(k+1))`` eV: every node of a
window inside ``[8192, 16384)`` has the 10 keV ulp (``2**-10`` eV) and every node
inside ``[16384, 32768)`` the 20 keV ulp (``2**-9`` eV). Windows therefore sit on
the strongest line inside each binade rather than at a literal 10 or 20 keV,
where a case may carry no line at all.

A measurement instrument only: no kernel, default, or floor changes here.

Validation: line-grid-sinc-convergence
"""

import argparse
import json
import math
import pickle
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from .._util.kernel_backend import kernel_backend, native_rounding_verified
from .convergence import lineshape_deviation, segment_fingerprint

PAYLOAD_SCHEMA = 1
DEFAULT_SPACING_OVER_ULP = (8.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
DEFAULT_WINDOW_EV = 200.0
DEFAULT_BANDS = ((8192.0, 16384.0), (16384.0, 32768.0))
#: Locator grid for the strongest in-band window; it only places the window.
LOCATOR_STEP_EV = 2.0
#: A top node and spacing that are exact float32 ulp multiples make every node
#: exactly representable, which hides the cast jitter a production ``linspace``
#: carries. The default grid is moved off that lattice by an irrational fraction
#: of an ulp and an irrational relative stretch of the spacing.
LATTICE_TOP_OFFSET_ULPS = 0.3819660112501051
LATTICE_SPACING_STRETCH = 1.0 / (1000.0 * np.pi)
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def float32_ulp(energy_eV: float) -> float:
    """Float32 unit in the last place at ``energy_eV``, in eV."""
    # NumPy owns casts of arrays and float32 overflow/invalid diagnostics.
    if (
        kernel_backend() == "rust"
        and type(energy_eV) in (float, int, np.float32, np.float64)
        and abs(energy_eV) < _FLOAT32_MAX
    ):
        from pyrite import _native

        return _native.grids_energy_float32_ulp(energy_eV)
    return float(np.spacing(np.float32(energy_eV)))


def ulp_window_grid(
    top_eV: float, spacing_over_ulp: float, window_eV: float, *, off_lattice: bool = True
) -> np.ndarray:
    """Production-style ``linspace`` whose spacing is ``spacing_over_ulp`` float32 ulps.

    The interval count is the nearest integer to ``window_eV / spacing`` (at least
    2). With ``off_lattice`` (default) the top node sits
    :data:`LATTICE_TOP_OFFSET_ULPS` ulps above ``top_eV`` and the spacing is
    stretched by :data:`LATTICE_SPACING_STRETCH`, so nodes are generically not
    float32-representable; without it the nodes lie exactly on the ulp lattice.
    """
    ulp = float32_ulp(top_eV)
    step = float(spacing_over_ulp) * ulp
    top = float(top_eV)
    if off_lattice:
        step *= 1.0 + LATTICE_SPACING_STRETCH
        top += LATTICE_TOP_OFFSET_ULPS * ulp
    intervals = max(int(round(float(window_eV) / step)), 2)
    # The twin receives a float64 top, which must preserve its float32 cast.
    if (
        kernel_backend() == "rust"
        and type(top_eV) in (float, int, np.float32, np.float64)
        and intervals <= 2**53
    ):
        from pyrite import _native

        return _native.grids_energy_ulp_window_grid(
            float(top_eV), float(spacing_over_ulp), float(window_eV), off_lattice=bool(off_lattice)
        )
    return np.linspace(top - intervals * step, top, intervals + 1)


def cast_statistics(E_grid_eV: object, dtype=np.float32) -> dict[str, float]:
    """How a float64 grid's nodes and steps move when cast to ``dtype``."""
    E = np.asarray(E_grid_eV, dtype=float)
    resolved = np.dtype(dtype)
    # NumPy handles other dtype protocols and empty or multidimensional reductions.
    if (
        kernel_backend() == "rust"
        and native_rounding_verified("numpy_signed_zero")
        and E.ndim == 1
        and E.size >= 2
        and resolved.type in (np.float32, np.float64)
        and "raise" not in np.geterr().values()
    ):
        from pyrite import _native

        return _native.grids_energy_cast_statistics(np.require(E, requirements="A"), resolved)
    cast = E.astype(resolved).astype(float)
    spacing = float(np.diff(E).max())
    steps = np.diff(cast)
    return {
        "spacing_eV": spacing,
        "spacing_over_ulp": spacing / float(np.spacing(resolved.type(E.max()))),
        "collapsed_intervals": int(np.count_nonzero(steps <= 0.0)),
        "min_cast_step_over_spacing": float(steps.min() / spacing),
        "max_cast_step_over_spacing": float(steps.max() / spacing),
        "max_node_shift_over_spacing": float(np.abs(cast - E).max() / spacing),
    }


def locate_windows(
    lines_fn, bands: Sequence[tuple[float, float]], window_eV: float
) -> list[dict[str, float]]:
    """Top energy of the ``window_eV`` window with the most line yield in each binade.

    Candidate windows overlap by half and are each evaluated on their own coarse
    grid, exactly as the measurement evaluates them. That matters: the line
    kernel culls segments whose resonance misses the requested grid, so a
    band-wide locator can report far sinc tails where a narrow window holds no
    line at all.
    """
    windows = []
    width = float(window_eV)
    margin = 10.0  # keeps the widest-spacing, off-lattice window inside the binade
    for low, high in bands:
        tops = np.arange(low + width + margin, high - margin, 0.5 * width)
        if tops.size == 0:
            raise ValueError(f"window {width:g} eV does not fit in band [{low:g}, {high:g})")
        best = None
        for top in tops:
            grid = np.arange(top - width, top + 0.5 * LOCATOR_STEP_EV, LOCATOR_STEP_EV)
            density = np.asarray(lines_fn(grid), dtype=float)
            integral = float(np.trapezoid(density, grid))
            if integral > 0.0 and (best is None or integral > best[0]):
                best = (integral, float(top), float(grid[int(np.argmax(density))]))
        if best is None:
            raise SystemExit(
                f"no CXR line density in [{low:g}, {high:g}) eV for this case; choose a case "
                "whose lines reach this float32 binade"
            )
        integral, top, peak = best
        windows.append(
            {
                "band_low_eV": float(low),
                "band_high_eV": float(high),
                "peak_eV": peak,
                "top_eV": top,
                "ulp_eV": float32_ulp(top),
                "window_integral": integral,
            }
        )
    return windows


def cmd_transport(args: argparse.Namespace) -> int:
    from .convergence_case import CaseLadder, build_ladder_case

    case = build_ladder_case(
        args.material,
        args.energy,
        args.tilt,
        args.azimuth,
        thickness_ang=args.thickness,
        n_electrons=args.ne,
        seed=args.seed,
    )
    ladder = CaseLadder(case)
    bands: list[tuple[float, float]] = []
    for item in (value for value in args.bands.split(",") if value):
        low, high = item.split(":")
        bands.append((float(low), float(high)))
    windows = locate_windows(ladder.lines, bands, args.window)
    payload = {
        "schema": PAYLOAD_SCHEMA,
        "case": case,
        "transport": ladder.transport,
        "fingerprint": ladder.fingerprint,
        "transport_wall_s": ladder.transport_wall_s,
        "window_eV": float(args.window),
        "windows": windows,
    }
    with Path(args.out).open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({"fingerprint": ladder.fingerprint, "windows": windows}, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .._backend import BACKEND, REAL
    from .convergence_case import CaseLadder

    real = np.dtype(REAL).name
    if args.expect_dtype and real != args.expect_dtype:
        raise SystemExit(
            f"backend REAL is {real} on {BACKEND.name}, expected {args.expect_dtype}; "
            "float32 needs a GPU backend without PYRITE_FP64=1"
        )
    with Path(args.payload).open("rb") as stream:
        payload = pickle.load(stream)  # noqa: S301 - our own measurement artifact
    if payload.get("schema") != PAYLOAD_SCHEMA:
        raise SystemExit(f"{args.payload} is not a schema-{PAYLOAD_SCHEMA} precision payload")
    ladder = CaseLadder(payload["case"], transport=payload["transport"])
    if segment_fingerprint(ladder.segments) != payload["fingerprint"]:
        raise SystemExit("pickled segments do not match their stored fingerprint")
    ratios = [float(value) for value in args.ratios.split(",") if value]
    arrays: dict[str, np.ndarray] = {}
    rows = []
    for w, window in enumerate(payload["windows"]):
        for k, ratio in enumerate(ratios):
            grid = ulp_window_grid(window["top_eV"], ratio, payload["window_eV"])
            started = time.perf_counter()
            line = ladder.lines(grid)
            wall = time.perf_counter() - started
            arrays[f"E_{w}_{k}"] = grid
            arrays[f"line_{w}_{k}"] = line
            rows.append({"window": w, "ratio": ratio, "n_points": int(grid.size), "wall_s": wall})
    meta = {
        "real": real,
        "backend": BACKEND.name,
        "device": BACKEND.device.name,
        "fingerprint": payload["fingerprint"],
        "windows": payload["windows"],
        "ratios": ratios,
        "rows": rows,
        "device_peak_mib": BACKEND.allocator_stats().get("peak_mib"),
    }
    # Named arrays only; ``allow_pickle`` stays at its keyword default and the
    # loader reads with ``allow_pickle=False``.
    arrays["meta"] = np.array(json.dumps(meta))
    cast(Any, np.savez)(args.out, **arrays)
    print(json.dumps({"real": real, "backend": BACKEND.name, "rows": rows}, indent=2))
    return 0


def _load_evaluation(path: str | Path) -> tuple[dict[str, Any], Mapping[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta"])), data


def _loglog_slope(ratios: Sequence[float], values: Sequence[float]) -> float:
    # Unequal sequences keep Python's directional strict-zip error.
    if (
        kernel_backend() == "rust"
        and _native_log_sequence(ratios)
        and _native_log_sequence(values)
        and len(ratios) == len(values)
        and "raise" not in np.geterr().values()
    ):
        from pyrite import _native

        return _native.grids_energy_loglog_slope(ratios, values)
    points = [
        (math.log(r), math.log(abs(v)))
        for r, v in zip(ratios, values, strict=True)
        if math.isfinite(v) and v != 0.0
    ]
    if len(points) < 2:
        return float("nan")
    x, y = np.array(points).T
    return float(np.polyfit(x, y, 1)[0])


def _native_log_sequence(values):
    # The binding eagerly converts all samples to float64, including discarded pairs.
    if type(values) is np.ndarray:
        return values.ndim == 1 and values.dtype.kind in "fiu" and values.dtype.itemsize <= 8
    return type(values) in (list, tuple) and all(
        type(value) in (float, np.float32, np.float64)
        or (type(value) is int and value.bit_length() < 1024)
        for value in values
    )


def compare(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    require_precision_pair: bool = True,
) -> dict[str, Any]:
    """Tabulate candidate-versus-reference deviation per window and spacing/ulp."""
    ref_meta, ref = _load_evaluation(reference_path)
    cand_meta, cand = _load_evaluation(candidate_path)
    if require_precision_pair and (ref_meta["real"], cand_meta["real"]) != ("float64", "float32"):
        raise SystemExit(
            f"expected float64 reference and float32 candidate, got "
            f"{ref_meta['real']} and {cand_meta['real']}"
        )
    if ref_meta["fingerprint"] != cand_meta["fingerprint"]:
        raise SystemExit("reference and candidate were evaluated on different transports")
    if ref_meta["ratios"] != cand_meta["ratios"] or ref_meta["windows"] != cand_meta["windows"]:
        raise SystemExit("reference and candidate used different windows or ratios")
    rows = []
    for w, window in enumerate(ref_meta["windows"]):
        for k, ratio in enumerate(ref_meta["ratios"]):
            grid = np.asarray(ref[f"E_{w}_{k}"], dtype=float)
            if not np.array_equal(grid, cand[f"E_{w}_{k}"]):
                raise SystemExit(f"window {w} ratio {ratio:g}: grids differ")
            reference, candidate = ref[f"line_{w}_{k}"], cand[f"line_{w}_{k}"]
            nominal = lineshape_deviation(grid, reference, candidate)
            cast_grid = grid.astype(np.float32).astype(float)
            on_cast = lineshape_deviation(grid, reference, candidate, candidate_E_grid_eV=cast_grid)
            rows.append(
                {
                    "window": w,
                    "top_eV": window["top_eV"],
                    "ulp_eV": window["ulp_eV"],
                    "ratio": ratio,
                    **cast_statistics(grid),
                    **nominal,
                    "centroid_shift_over_ulp": nominal["centroid_shift_eV"] / window["ulp_eV"],
                    "yield_rel_cast_coordinates": on_cast["yield_rel"],
                    "fwhm_rel_cast_coordinates": on_cast["fwhm_rel"],
                    "reference_wall_s": ref_meta["rows"][w * len(ref_meta["ratios"]) + k]["wall_s"],
                    "candidate_wall_s": cand_meta["rows"][w * len(ref_meta["ratios"]) + k][
                        "wall_s"
                    ],
                }
            )
    slopes = {}
    for w in range(len(ref_meta["windows"])):
        window_rows = [row for row in rows if row["window"] == w]
        ratios = [row["ratio"] for row in window_rows]
        slopes[str(w)] = {
            name: _loglog_slope(ratios, [row[name] for row in window_rows])
            for name in ("yield_rel", "fwhm_rel", "max_pointwise_rel", "centroid_shift_eV")
        }
    return {
        "reference": {
            key: ref_meta[key] for key in ("real", "backend", "device", "device_peak_mib")
        },
        "candidate": {
            key: cand_meta[key] for key in ("real", "backend", "device", "device_peak_mib")
        },
        "fingerprint": ref_meta["fingerprint"],
        "windows": ref_meta["windows"],
        "rows": rows,
        "loglog_slope_vs_spacing_over_ulp": slopes,
    }


def cmd_compare(args: argparse.Namespace) -> int:
    report = compare(args.reference, args.candidate)
    Path(args.json_out).write_text(json.dumps(report, indent=2))
    header = "window  top_eV   h/ulp  yield_rel  cent_shift/ulp  fwhm_rel  max_pointwise  collapsed"
    print(header)
    for row in report["rows"]:
        print(
            f"{row['window']:>6} {row['top_eV']:>8.1f} {row['ratio']:>7g} "
            f"{row['yield_rel']:>10.3e} {row['centroid_shift_over_ulp']:>15.3e} "
            f"{row['fwhm_rel']:>9.3e} {row['max_pointwise_rel']:>14.3e} "
            f"{row['collapsed_intervals']:>10d}"
        )
    print(json.dumps(report["loglog_slope_vs_spacing_over_ulp"], indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    transport = commands.add_parser("transport", help="transport once and pickle the segments")
    transport.add_argument("--material", default="wse2")
    transport.add_argument("--energy", type=float, default=300.0)
    transport.add_argument("--tilt", type=float, default=5.0)
    transport.add_argument("--azimuth", type=float, default=95.0)
    transport.add_argument("--thickness", type=float, default=1.0e6)
    transport.add_argument("--ne", type=int, default=200)
    transport.add_argument("--seed", type=int, default=0)
    transport.add_argument(
        "--bands", default=",".join(f"{low:g}:{high:g}" for low, high in DEFAULT_BANDS)
    )
    transport.add_argument("--window", type=float, default=DEFAULT_WINDOW_EV)
    transport.add_argument("--out", required=True)
    evaluate = commands.add_parser("evaluate", help="evaluate lines on every window and ratio")
    evaluate.add_argument("--payload", required=True)
    evaluate.add_argument(
        "--ratios", default=",".join(f"{value:g}" for value in DEFAULT_SPACING_OVER_ULP)
    )
    evaluate.add_argument("--expect-dtype", choices=("float32", "float64"), default=None)
    evaluate.add_argument("--out", required=True)
    comparison = commands.add_parser("compare", help="float32 versus FP64 deviation table")
    comparison.add_argument("--reference", required=True)
    comparison.add_argument("--candidate", required=True)
    comparison.add_argument("--json-out", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = {"transport": cmd_transport, "evaluate": cmd_evaluate, "compare": cmd_compare}
    return handler[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
