"""Population-local support for Fourier CXR bin-mean reductions: reassessment (#1572).

Usage:
  population_support_fourier_1572.py capture MATERIAL E0_KEV TILT_DEG HISTORIES OUT_DIR
  population_support_fourier_1572.py census OUT_DIR
  population_support_fourier_1572.py bench OUT_DIR [REPEATS]

``capture`` resolves one case of the ``PROFILE`` catalog profile (default
``cleo_sub``; profile, beam and detector come from the user config directory)
as ``pyrite run`` does, fixes its population at ``HISTORIES`` and runs it once
through ``run_cases``. Every bin-mean flush is synchronized and timed at the
``reduce_supported_bins`` seam (the integration point of the #1565 prototype),
so the record holds the whole-case wall and the full-axis reduction share.
Up to ``CAPTURE`` (default 4) flushes, every ``CAPTURE_EVERY``-th (default 1),
are saved as ``flush-<i>.npz`` (FP64 ``E_res``/``a_width``/``weight``, the
exact ``edges`` and ``inv_width``, the resolved ``method`` and Fourier axis).

``census`` is host-only: for each saved flush and tolerance in ``TOLS``
(default ``1e-3,1e-4,1e-6``) it runs ``plan_prefix`` on the exact common edges
and states what a prefix could save on the Fourier route: bins, period ``P``
and FFT length of the full and prefix axis (``fourier_period`` at the
production residual tolerance, so the image bound is unchanged), which
clearance term sets ``P``, and the per-line mode-count proxy ``sum P / W``.

``bench`` replays the saved flushes on the device: certification wall
(``plan_prefix`` on CuPy arrays), full-axis reduction with the captured
method, and the prefix reduction (Fourier: the same ``c0, h`` axis with the
prefix bin count; segmented: ``uniform_runs`` of the prefix edges; near/far:
the prototype route). It records CUDA-synchronized walls (median of
``REPEATS``), CuPy pool bytes held after each arm, and against the full-axis
spectrum: max |difference| / peak, the largest omitted tail bin / peak, the
total relative difference, the largest relative error over bins above
``1e-3`` of the peak (``max_rel_above_milli_peak``), and the height ratio and position of the strongest
features (``scipy.signal.find_peaks``). Record: ``bench.json``.

Remote only for ``capture``/``bench`` (GPU). Engineering evidence; no
physics-validation claim.
"""

import dataclasses
import json
import os
import runpy
import sys
import time
from pathlib import Path

import numpy as np

PROFILE = os.environ.get("PROFILE", "cleo_sub")
CAPTURE = int(os.environ.get("CAPTURE", "4"))
CAPTURE_EVERY = int(os.environ.get("CAPTURE_EVERY", "1"))
TOLS = tuple(float(t) for t in os.environ.get("TOLS", "1e-3,1e-4,1e-6").split(","))
os.environ["PROFILE"] = PROFILE
_FEATURES = 8


def _cp():
    import cupy

    return cupy


def _sync():
    _cp().cuda.Device().synchronize()


def _gpu():
    cp = _cp()
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _write(path, record):
    Path(path).write_text(json.dumps(record, indent=1, default=str))


def _axis_json(method, axis):
    if axis is None:
        return None
    if method == "segmented":
        return [[int(s), int(t), None if a is None else list(a)] for s, t, a in axis]
    return list(axis)


def _axis_load(method, text):
    raw = json.loads(text)
    if raw is None:
        return None
    if method == "segmented":
        return tuple((s, t, None if a is None else (a[0], a[1], int(a[2]))) for s, t, a in raw)
    return (raw[0], raw[1], int(raw[2]))


# --------------------------------------------------------------------- capture


def capture(material, e0_kev, tilt_deg, histories, out_dir):
    from pyrite.montecarlo.runner.scheduling import run_cases
    from pyrite.montecarlo.spectrum.cxr import _population_support as ps
    from pyrite.runs import scan

    helper = runpy.run_path(str(Path(__file__).with_name("adaptive_block_size_1252.py")))
    n = int(histories)
    resolved = scan._resolved_run

    def fixed(args, mat):
        settings, sweep, identity, stem = resolved(args, mat)
        brem = (
            {"brem_min_histories": n, "brem_max_histories": n}
            if getattr(settings.precision, "brem_max_histories", None) is not None
            else {}
        )
        precision = dataclasses.replace(
            settings.precision, min_histories=n, max_histories=n, pilot_histories=None, **brem
        )
        return dataclasses.replace(settings, precision=precision), sweep, identity, stem

    scan._resolved_run = fixed
    case, _, _ = helper["profile_case"](material, float(e0_kev), float(tilt_deg), "auto")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    calls, saved = [], []
    real = ps.reduce_supported_bins

    def timed(reduce, e, a, w, edges, inv_width, *, out, method, fourier_axis):
        cp = _cp()
        _sync()
        t0 = time.perf_counter()
        res = real(
            reduce, e, a, w, edges, inv_width, out=out, method=method, fourier_axis=fourier_axis
        )
        _sync()
        calls.append(
            dict(
                lines=int(e.size),
                bins=int(inv_width.size),
                method=method,
                s=time.perf_counter() - t0,
            )
        )
        if len(saved) < CAPTURE and len(calls) % CAPTURE_EVERY == 1 % CAPTURE_EVERY:
            path = Path(out_dir) / f"flush-{len(saved)}.npz"
            np.savez(
                path,
                E_res=cp.asnumpy(cp.asarray(e, dtype=cp.float64)),
                a_width=cp.asnumpy(cp.asarray(a, dtype=cp.float64)),
                weight=cp.asnumpy(cp.asarray(w, dtype=cp.float64)),
                edges=cp.asnumpy(cp.asarray(edges, dtype=cp.float64)),
                inv_width=cp.asnumpy(cp.asarray(inv_width, dtype=cp.float64)),
                method=method,
                axis=json.dumps(_axis_json(method, fourier_axis)),
            )
            saved.append(str(path))
        return res

    ps.reduce_supported_bins = timed
    timings, error = [], None
    t0 = time.perf_counter()
    try:
        run_cases([case], max_workers=0, progress=False, on_timing=timings.append)
    except Exception as exc:  # record failure as evidence
        error = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - t0
    record = dict(
        issue=1572,
        code_sha=os.environ.get("PROBE_SHA"),
        gpu=_gpu(),
        profile=PROFILE,
        material=material,
        E0_keV=float(e0_kev),
        tilt_deg=float(tilt_deg),
        histories=n,
        error=error,
        wall_s=wall,
        reduce_calls=len(calls),
        reduce_s=sum(c["s"] for c in calls),
        methods=sorted({c["method"] for c in calls}),
        calls=calls,
        saved=saved,
        timings=timings,
    )
    _write(out / "capture.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("calls", "timings")}))


# ---------------------------------------------------------------------- census


def _load(path):
    z = np.load(path, allow_pickle=False)
    method = str(z["method"])
    return dict(
        e=z["E_res"],
        a=z["a_width"],
        w=z["weight"],
        edges=z["edges"],
        inv=z["inv_width"],
        method=method,
        axis=_axis_load(method, str(z["axis"])),
    )


def _fourier_axes(f, bins):
    """Uniform Fourier (sub-)axes a ``bins``-bin prefix of the captured axis would use."""
    from pyrite.montecarlo.spectrum.cxr._fourier_host import uniform_runs

    if f["method"] == "fourier":
        c0, h, _ = f["axis"]
        return [(c0, h, bins)]
    if f["method"] == "segmented":
        return [r[2] for r in uniform_runs(f["edges"][: bins + 1]) if r[2] is not None]
    return []


def _period_row(e, a, axes):
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import (
        FOURIER_RESIDUAL_TOL,
        FOURIER_SPAN_PAD,
        fourier_period,
    )

    if not axes:
        return None
    # Segmented runs share one transform at the largest run period (#1392).
    rows = [fourier_period(e, a, c0, h, n) for c0, h, n in axes]
    n_fft, period, span = max(rows, key=lambda r: r[1])
    h = min(ax[1] for ax in axes)
    span_term = FOURIER_SPAN_PAD * (span + 0.5 * h)
    width_term = (np.pi / float(a.min())) / np.sqrt(6.0 * FOURIER_RESIDUAL_TOL)
    return dict(
        n_fft=int(n_fft),
        period_eV=float(period),
        span_eV=float(span),
        clearance="span" if span_term >= width_term else "width",
        mode_proxy=float(np.sum(period * a / np.pi)),
    )


def census(out_dir):
    from pyrite.montecarlo.spectrum.cxr._population_support import plan_prefix

    out = Path(out_dir)
    rows = []
    for path in sorted(out.glob("flush-*.npz")):
        f = _load(path)
        keep = f["w"] != 0.0
        e, a = f["e"][keep], f["a"][keep]
        n = f["inv"].size
        full = _period_row(e, a, _fourier_axes(f, n))
        row = dict(
            flush=path.name,
            method=f["method"],
            lines=int(f["e"].size),
            bins=int(n),
            axis_eV=[float(f["edges"][0]), float(f["edges"][-1])],
            centers_eV=[float(e.min()), float(e.max())] if e.size else None,
            top_center_fraction=(
                float((e.max() - f["edges"][0]) / (f["edges"][-1] - f["edges"][0]))
                if e.size
                else None
            ),
            full=full,
            tols=[],
        )
        for tol in TOLS:
            t0 = time.perf_counter()
            plan = plan_prefix(f["e"], f["a"], f["w"], f["edges"], tol, xp=np)
            cert_s = time.perf_counter() - t0
            pre = _period_row(e, a, _fourier_axes(f, plan.bins)) if plan.bins < n else full
            row["tols"].append(
                dict(
                    tol=tol,
                    bins=plan.bins,
                    reason=plan.reason,
                    bound=plan.relative_bound,
                    host_cert_s=cert_s,
                    prefix=pre,
                    period_ratio=(pre["period_eV"] / full["period_eV"]) if full and pre else None,
                    mode_ratio=(pre["mode_proxy"] / full["mode_proxy"]) if full and pre else None,
                )
            )
        rows.append(row)
        print(json.dumps(row))
    _write(
        out / "census.json",
        dict(issue=1572, code_sha=os.environ.get("PROBE_SHA"), tols=TOLS, rows=rows),
    )


# ----------------------------------------------------------------------- bench


def _features(full, prefix):
    from scipy.signal import find_peaks

    peak = float(full.max())
    if not peak > 0.0:
        return []
    idx, props = find_peaks(full, prominence=1e-3 * peak)
    order = idx[np.argsort(props["prominences"])[::-1][:_FEATURES]]
    rows = []
    for k in sorted(order.tolist()):
        lo, hi = max(k - 3, 0), min(k + 4, prefix.size)
        j = lo + int(np.argmax(prefix[lo:hi])) if hi > lo else -1
        rows.append(
            dict(
                bin=k,
                height=float(full[k] / peak),
                height_ratio=float(prefix[k] / full[k]) if full[k] else None,
                prefix_peak_shift=(j - k) if j >= 0 else None,
            )
        )
    return rows


def _compare(full, prefix, stop):
    peak = float(np.max(np.abs(full)))
    diff = np.abs(prefix - full)
    tail = full[stop:]
    strong = full > 1e-3 * peak
    rel = diff[strong] / full[strong]
    return dict(
        max_abs_over_peak=float(diff.max() / peak),
        omitted_tail_max_over_peak=float(tail.max() / peak) if tail.size else 0.0,
        total_rel=float((prefix.sum() - full.sum()) / full.sum()),
        max_rel_above_milli_peak=float(rel.max()) if rel.size else 0.0,
        features=_features(full, prefix),
    )


def _timed(fn, repeats):
    cp = _cp()
    pool = cp.get_default_memory_pool()
    walls, res = [], None
    for _ in range(repeats + 1):  # first call warms plans and kernels
        pool.free_all_blocks()
        _sync()
        t0 = time.perf_counter()
        res = fn()
        _sync()
        walls.append(time.perf_counter() - t0)
    return res, float(np.median(walls[1:])), int(pool.total_bytes())


def _prefix_route(f, stop, cp):
    from pyrite.montecarlo.spectrum.cxr._fourier_host import uniform_runs

    edges = f["edges"][: stop + 1]
    if f["method"] == "fourier":
        c0, h, _ = f["axis"]
        return "fourier", (c0, h, stop)
    if f["method"] == "segmented":
        runs = tuple(uniform_runs(edges))
        if any(r[2] is not None for r in runs):
            return "segmented", runs
        return "auto", None
    return f["method"], None


def bench(out_dir, repeats=3):
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import run_bin_mean_reduction_kernel
    from pyrite.montecarlo.spectrum.cxr._population_support import plan_prefix

    cp = _cp()
    out = Path(out_dir)
    repeats = int(repeats)
    rows = []
    for path in sorted(out.glob("flush-*.npz")):
        f = _load(path)
        e, a, w = (cp.asarray(f[k]) for k in ("e", "a", "w"))
        edges, inv = cp.asarray(f["edges"]), cp.asarray(f["inv"])
        n = int(inv.size)

        def reduce(stop, method, axis, e=e, a=a, w=w, edges=edges, inv=inv):
            spec = cp.zeros(stop, dtype=cp.float64)
            run_bin_mean_reduction_kernel(
                e, a, w, edges[: stop + 1], inv[:stop], out=spec, method=method, fourier_axis=axis
            )
            return spec

        full, full_s, full_bytes = _timed(lambda: reduce(n, f["method"], f["axis"]), repeats)
        full = cp.asnumpy(full)
        row = dict(
            flush=path.name,
            method=f["method"],
            lines=int(f["e"].size),
            bins=n,
            full_s=full_s,
            full_pool_bytes=full_bytes,
            tols=[],
        )
        for tol in TOLS:
            plan, cert_s, _ = _timed(
                lambda tol=tol: plan_prefix(e, a, w, edges, tol, xp=cp), repeats
            )
            entry = dict(
                tol=tol,
                bins=plan.bins,
                reason=plan.reason,
                bound=plan.relative_bound,
                cert_s=cert_s,
            )
            if plan.bins < n:
                method, axis = _prefix_route(f, plan.bins, cp)
                spec, pre_s, pre_bytes = _timed(
                    lambda m=method, ax=axis, s=plan.bins: reduce(s, m, ax), repeats
                )
                padded = np.zeros(n)
                padded[: plan.bins] = cp.asnumpy(spec)
                entry.update(
                    prefix_method=method,
                    prefix_s=pre_s,
                    prefix_pool_bytes=pre_bytes,
                    net_saving_s=full_s - pre_s - cert_s,
                    **_compare(full, padded, plan.bins),
                )
            else:
                entry.update(net_saving_s=-cert_s)
            row["tols"].append(entry)
        rows.append(row)
        print(json.dumps(row))
    _write(
        out / "bench.json",
        dict(
            issue=1572,
            code_sha=os.environ.get("PROBE_SHA"),
            gpu=_gpu(),
            repeats=repeats,
            tols=TOLS,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"capture": capture, "census": census, "bench": bench}[cmd](*rest)
