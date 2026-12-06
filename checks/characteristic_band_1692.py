"""Attribute characteristic primary-band (adaptive monitor) scoring (#1692; fixtures shared with #1691).

Usage:
  characteristic_band_1692.py adaptive OUT --fixture NAME [--repeats R] [--arms production,direct]
  characteristic_band_1692.py frozen CAPTURE OUT [--repeats R]
  characteristic_band_1692.py qualify CAPTURE OUT
  characteristic_band_1692.py window CAPTURE ARM            (one profiled call; run under nsys/rocprofv3)
  characteristic_band_1692.py counts PROFILE_DIR            (launch/copy/sync counts of one window)

Every adaptive run measures characteristic per transport block as a monitored
diagnostic (#1456): ``mc_characteristic_spectrum(..., _electron_band_eV=...)``
returns per-primary band yields. That band route forms the grouped weighted
rows, multiplies them by the line band masses and reduces them per primary with
``ordered_bincount`` once per (chunk, line group); the spectrum route takes the
fused one-launch kernel (#1455) instead.

``FIXTURES`` are scalar scenes (material, thickness, beam energy, tilt) and
adaptive policies importable by sibling studies (#1691):
``runpy.run_path("checks/characteristic_band_1692.py")["FIXTURES"]`` and
``scene(name)``.

``adaptive`` runs one fixture end to end through :func:`pyrite.simulate`: a
cold production run (compilation, tables), then ``--repeats`` warm runs per arm
in alternating order. Every ``runner.mc_characteristic_spectrum`` call is timed
(it already ends in a host readback, so the timer adds no synchronization) and
classified as band or spectrum. Arm ``direct`` replaces only the band route
with :func:`direct_band_yields`; spectra, histories and stop decisions must be
bitwise equal to ``production`` (characteristic is diagnostic-only by default),
and the characteristic statistics agree to FP64 rounding. The cold production
run saves the largest band call (segments and keywords) to ``OUT.capture.pkl``.

``frozen`` replays a capture warm, alternating arms: ``spectrum`` (production
fused grid scoring of the same rows), ``band`` (production band route),
``direct`` (candidate, CuPy only) and ``staged`` (intrusive: the band route with
a device synchronization at each stage seam: ``entry``, ``tables``, ``clip``
(cutoff clip), ``row_gather``, ``escape_paths``, ``preparation`` (cached line
data), ``line_setup``,
``interp`` (shell interpolation), ``contraction`` (escape-depth and
shell-to-line GEMMs), ``attenuation`` (weighted transmission), ``band_mass``
(row band mass), ``reduction`` (``ordered_bincount``)). It records the
device pool high-water per arm, bitwise reruns, the candidate's per-primary
differences, and the refusal/decline behavior of every route.

``qualify`` adds synthetic channeling flux weights to a bounded Au/W prefix
and partitions its rows into two components with shared primary IDs. It
checks score additivity and component covariance for the ordered reduction.

``window`` runs one warm call of an arm inside
:func:`pyrite._gpu_phases.capture_window`; ``counts`` reads the Nsight Systems
SQLite export or rocprofv3 CSV directory of that run.

Candidate (feasibility only, never promoted here): one launch per chunk
computes each row's band mass ``sum_j m_j y_rj`` in FP64 (lines in order) with
the #1455 per-row arithmetic, and one ordered reduction per call sums rows per
primary. Results differ from the grouped route at FP64 rounding (summation
grouping), are run-to-run deterministic, and need a model decision before any
promotion. Engineering evidence; no physics-validation claim. Remote GPU only.
"""

import argparse
import contextlib
import hashlib
import json
import os
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Heavy-element fixtures score no CXR (``cxr_source="none"``) and stop on brem
# alone: their crystal CXR spectrum took >50 min per CUDA run (job 17582), and
# the characteristic share is largest without CXR. ``physics`` overrides
# apply where shell-soft-hard has no conduction-band data; ``policy`` entries
# override ``POLICY``.
_HEAVY = dict(
    physics=dict(inelastic_model="continuous", straggling=True, cxr_source="none"),
    policy=dict(
        observables=("brem",),
        target_rse=0.02,
        min_histories=500,
        max_histories=50_000,
        brem_target_rse=None,
        brem_max_histories=None,
    ),
)
FIXTURES = {
    # Heavy elements: many L/M lines, the band route's widest line groups.
    "au-thick": dict(
        material="au", thickness_ang=100_000.0, energy_keV=100.0, tilt_deg=45.0, **_HEAVY
    ),
    "w-thick": dict(
        material="tungsten", thickness_ang=100_000.0, energy_keV=100.0, tilt_deg=45.0, **_HEAVY
    ),
    # Medium Z, K lines only.
    "cu": dict(
        material="cu",
        thickness_ang=50_000.0,
        energy_keV=30.0,
        tilt_deg=45.0,
        physics=dict(inelastic_model="continuous", straggling=True),
        policy=dict(max_histories=100_000),
    ),
    # Light compound: B and N K lines.
    "hbn": dict(material="hbn", thickness_ang=50_000.0, energy_keV=30.0, tilt_deg=45.0),
    # Layered: MoS2 film on SiO2/Si (three absorbers, four emitting elements).
    "mos2-layered": dict(
        material="mos2-on-sio2-si",
        thickness_ang=None,
        energy_keV=30.0,
        tilt_deg=45.0,
        policy=dict(max_histories=50_000),
    ),
}
POLICY = dict(
    target_rse=0.02,
    min_histories=2000,
    max_histories=200_000,
    observables=("cxr", "brem"),
    brem_target_rse=0.05,
    brem_max_histories=50_000,
)
SEED = 1692


def fixture_policy(name, **policy):
    """``POLICY`` with the fixture's and the caller's overrides."""
    return {**POLICY, **FIXTURES[name].get("policy", {}), **policy}


def scene(name, **policy):
    """The fixture's scalar scene with the adaptive policy (``POLICY`` overrides)."""
    import pyrite as pr

    spec = FIXTURES[name]
    slab_kwargs = dict(tilt_deg=spec["tilt_deg"], footprint=pr.geometry.Footprint(1.0, 1.0))
    if spec["thickness_ang"] is not None:
        slab_kwargs["thickness_ang"] = spec["thickness_ang"]
    sampling = pr.config.AdaptiveSampling(**fixture_policy(name, **policy))
    return pr.Scene(
        pr.Beam(
            energy_keV=spec["energy_keV"],
            transverse=pr.beams.Spot(),
            longitudinal=pr.beams.PointBunch(),
        ),
        pr.geometry.Slab(spec["material"], **slab_kwargs),
        pr.Detector(observation_angle_deg=135.0),
        physics=pr.Physics(**spec.get("physics", {})),
        numerics=pr.Numerics(sampling=sampling, seed=SEED),
    )


# --------------------------------------------------------------------------- candidate

_DIRECT_KERNEL = r"""
extern "C" __global__ void characteristic_row_band(
    const REAL_T* seg_E, const double* path_cm, const double* path_start,
    const double* path_end, const double* weight, const REAL_T* table_E,
    const REAL_T* table_sigma, const long long* offset, const double* response,
    const double* mu, const double* mass, const int n_shell, const int n_layer,
    const int n_line, const int has_weight, const long long start,
    const long long rows, double* row_mass
) {
    const long long local = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= rows) { return; }
    const long long r = start + local;
    double shell[MAX_SHELLS];
    const REAL_T xv = seg_E[r] * (REAL_T)1.0e3;
    const double path = path_cm[r];
    for (int s = 0; s < n_shell; ++s) {
        const long long o = offset[s];
        double value = _shell_interp(xv, &table_E[o], &table_sigma[o], offset[s + 1] - o);
        if (has_weight) { value = value * weight[r * n_shell + s]; }
        shell[s] = value;
    }
    double total = 0.0;
    for (int j = 0; j < n_line; ++j) {
        const double m = mass[j];
        if (m == 0.0) { continue; }
        double sigma = 0.0;
        for (int s = 0; s < n_shell; ++s) {
            sigma = sigma + shell[s] * response[(long long)s * n_line + j];
        }
        double t0 = 0.0;
        double t1 = 0.0;
        for (int k = 0; k < n_layer; ++k) {
            const double mk = mu[(long long)k * n_line + j];
            t0 = t0 + path_start[r * n_layer + k] * mk;
            t1 = t1 + path_end[r * n_layer + k] * mk;
        }
        total = total + _line_yield(t0, t1, path, sigma) * m;
    }
    row_mass[local] = total;
}
"""
_DIRECT_CACHE = {}
DIRECT_DECLINES = []


def _direct_kernel(cp, real):
    from pyrite._backend import exact_rawkernel_options
    from pyrite.montecarlo.spectrum import _characteristic_chunk_kernel as fused

    key = (id(cp), real)
    if key not in _DIRECT_CACHE:
        helpers = fused.SOURCE.split('extern "C"')[0]
        defines = f"#define MAX_SHELLS {fused.MAX_SHELLS}\n#define REAL_T {real}\n"
        _DIRECT_CACHE[key] = cp.RawKernel(
            defines + helpers + _DIRECT_KERNEL,
            "characteristic_row_band",
            options=exact_rawkernel_options(cp),
        )
    return _DIRECT_CACHE[key]


def direct_band_yields(
    seg_E,
    seg_L,
    path_start,
    path_end,
    *,
    chunk,
    number_density_ang3,
    packed_shells,
    response,
    mu_by_line,
    shell_weight,
    history_band,
):
    """Candidate: per-row FP64 band mass per chunk, one ordered primary reduction.

    Returns ``True`` after adding into ``history_band``'s totals, ``None`` to decline.
    """
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum import _characteristic_chunk_kernel as fused
    from pyrite.montecarlo.spectrum._ordered_bincount import ordered_bincount

    def decline(reason):
        DIRECT_DECLINES.append(reason)

    if getattr(xp, "__name__", "") != "cupy":
        return decline("not CuPy")
    if packed_shells is None or packed_shells[0] is None:
        return decline("no packed shell tables")
    if seg_E.dtype not in fused._REAL_TYPES or packed_shells[0].dtype != seg_E.dtype:
        return decline("shell table dtype differs from segment energies")
    n_shell, n_line = (int(n) for n in response.shape)
    if n_shell > fused.MAX_SHELLS or n_shell != int(packed_shells[2].size) - 1:
        return decline(f"{n_shell} shells exceed MAX_SHELLS")
    ids, mass, totals = history_band
    path_cm = fused._f64(fused.path_lengths(seg_L, number_density_ang3))
    start, end = fused._f64(path_start), fused._f64(path_end)
    weight = None if shell_weight is None else fused._f64(shell_weight)
    mass = fused._f64(mass)
    mu, response = fused._f64(mu_by_line), fused._f64(response)
    table_E, table_sigma, offset = packed_shells
    kernel = _direct_kernel(xp, fused._REAL_TYPES[seg_E.dtype])
    seg_E = xp.ascontiguousarray(seg_E)
    n_rows = int(seg_E.size)
    row_mass = xp.empty(n_rows, dtype=np.float64)
    block = 256
    for first in range(0, n_rows, chunk):
        rows = min(chunk, n_rows - first)
        kernel(
            (-(-rows // block),),
            (block,),
            (
                seg_E,
                path_cm,
                start,
                end,
                path_cm if weight is None else weight,
                table_E,
                table_sigma,
                offset,
                response,
                mu,
                mass,
                np.int32(n_shell),
                np.int32(int(mu.shape[0])),
                np.int32(n_line),
                np.int32(weight is not None),
                np.int64(first),
                np.int64(rows),
                row_mass[first:],
            ),
        )
    totals += ordered_bincount(ids, row_mass, minlength=totals.size)
    return True


@contextlib.contextmanager
def direct_route():
    """Swap the band branch of ``_accumulate_line_yields`` for the candidate."""
    from pyrite.montecarlo.spectrum import characteristic

    original = characteristic._accumulate_line_yields

    def accumulate(
        table,
        response,
        mu_by_line,
        seg_E,
        seg_L,
        path_start,
        path_end,
        *,
        chunk,
        number_density_ang3,
        shell_tables=None,
        packed_shells=None,
        shell_weight=None,
        history_band=None,
    ):
        if history_band is not None:
            done = direct_band_yields(
                seg_E,
                seg_L,
                path_start,
                path_end,
                chunk=chunk,
                number_density_ang3=number_density_ang3,
                packed_shells=packed_shells,
                response=response,
                mu_by_line=mu_by_line,
                shell_weight=shell_weight,
                history_band=history_band,
            )
            if done:
                from pyrite._backend import xp

                return xp.zeros(int(response.shape[1]), dtype=xp.float64)
        return original(
            table,
            response,
            mu_by_line,
            seg_E,
            seg_L,
            path_start,
            path_end,
            chunk=chunk,
            number_density_ang3=number_density_ang3,
            shell_tables=shell_tables,
            packed_shells=packed_shells,
            shell_weight=shell_weight,
            history_band=history_band,
        )

    characteristic._accumulate_line_yields = accumulate
    try:
        yield
    finally:
        characteristic._accumulate_line_yields = original


# --------------------------------------------------------------------------- helpers


def ignored(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "check-ignore", "--quiet", str(path)], check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        if not os.environ.get("PROBE_ALLOW_UNIGNORED"):
            raise SystemExit(
                f"{path} is not gitignored (set PROBE_ALLOW_UNIGNORED=1 off-repo)"
            ) from error


def source_pin():
    stamp = Path(".pyrite-sync")
    if stamp.exists():
        values = dict(
            line.split(": ", 1) for line in stamp.read_text().splitlines() if ": " in line
        )
        return {"code_revision": values.get("code_revision"), "dirty": values.get("code_dirty")}
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"], capture_output=True, text=True
    ).stdout
    return {"code_revision": sha.strip(), "dirty": bool(dirty.strip())}


def environment():
    from pyrite._backend import REAL, xp

    info = dict(
        source=source_pin(),
        backend=getattr(xp, "__name__", str(xp)),
        real=np.dtype(REAL).name,
        python=sys.version.split()[0],
        env={
            k: os.environ.get(k)
            for k in (
                "PYRITE_MC_BACKEND",
                "PYRITE_FP64",
                "PYRITE_CATALOG",
                "PYRITE_GPU_VENDOR",
                "SLURM_JOB_ID",
                "SLURMD_NODENAME",
                "PYRITE_MC_CHARACTERISTIC_KERNEL",
            )
        },
    )
    if info["backend"] == "cupy":
        props = xp.cuda.runtime.getDeviceProperties(0)
        name = props["name"]
        info.update(
            device=name.decode() if isinstance(name, bytes) else str(name),
            hip=bool(xp.cuda.runtime.is_hip),
            cupy=xp.__version__,
            runtime=xp.cuda.runtime.runtimeGetVersion(),
        )
    return info


def sync():
    from pyrite._backend import xp

    if getattr(xp, "__name__", "") == "cupy":
        xp.cuda.Device().synchronize()


def pool_reset():
    from pyrite._backend import xp

    if getattr(xp, "__name__", "") == "cupy":
        xp.get_default_memory_pool().free_all_blocks()


def pool_bytes():
    from pyrite._backend import xp

    if getattr(xp, "__name__", "") == "cupy":
        return int(xp.get_default_memory_pool().total_bytes())
    return None


def to_host(value):
    from pyrite._backend import _to_cpu

    if isinstance(value, dict):
        return {k: to_host(v) for k, v in value.items()}
    if isinstance(value, list | tuple) and not isinstance(value, str):
        return type(value)(to_host(v) for v in value)
    if hasattr(value, "__cuda_array_interface__") or type(value).__module__.startswith("cupy"):
        return np.asarray(_to_cpu(value))
    return value


def digest(array):
    if array is None:
        return None
    array = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


def summary_stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(
        median=float(np.median(values)),
        min=float(values.min()),
        max=float(values.max()),
        n=int(values.size),
        values=values.tolist(),
    )


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=str) + "\n")


# --------------------------------------------------------------------------- adaptive


class CallTimer:
    """Time every ``runner.mc_characteristic_spectrum`` call; capture the largest band call."""

    def __init__(self):
        self.calls = []
        self.capture = None
        self.spectrum_kwargs = None
        self.capturing = False

    def install(self):
        from pyrite.montecarlo import runner

        self.runner = runner
        self.original = runner.mc_characteristic_spectrum

        def timed(segments, E_grid_eV, *args, **kwargs):
            band = kwargs.get("_electron_band_eV") is not None
            rows = int(np.asarray(segments["L_ang"].shape[0]))
            start = time.perf_counter()
            out = self.original(segments, E_grid_eV, *args, **kwargs)
            wall = time.perf_counter() - start  # the call ends in a host readback
            self.calls.append(("band" if band else "spectrum", rows, wall))
            if self.capturing:
                keep = {k: v for k, v in kwargs.items() if k != "_table_cache"}
                if band and (self.capture is None or rows > self.capture["rows"]):
                    self.capture = dict(
                        rows=rows,
                        segments=to_host(dict(segments)),
                        E_grid_eV=np.asarray(E_grid_eV),
                        args=to_host(args),
                        kwargs=to_host(keep),
                        result=np.asarray(to_host(out)),
                    )
                if not band and self.spectrum_kwargs is None:
                    self.spectrum_kwargs = dict(
                        E_grid_eV=np.asarray(E_grid_eV), kwargs=to_host(keep)
                    )
            return out

        runner.mc_characteristic_spectrum = timed

    def take(self):
        calls, self.calls = self.calls, []
        out = {}
        for kind in ("band", "spectrum"):
            picked = [c for c in calls if c[0] == kind]
            out[kind] = dict(
                calls=len(picked),
                rows=int(sum(c[1] for c in picked)),
                wall_s=float(sum(c[2] for c in picked)),
            )
        return out


def _adaptive_record(result):
    """Stop decisions, histories and per-observable statistics (``adaptive_sampling``)."""
    record = getattr(result.provenance, "adaptive_sampling", None)
    return None if record is None else json.loads(json.dumps(record, default=_jsonable))


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else f"<array {value.shape}>"
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _spectra(result):
    out = {
        "cxr_incoherent": result.cxr.incoherent,
        "brem": result.brem,
        "characteristic": result.characteristic,
    }
    arrays = {}
    for name, value in out.items():
        if value is None:
            continue
        arrays[name] = np.asarray(value.density, dtype=np.float64)
    return arrays


def adaptive(args):
    import pyrite as pr

    out = Path(args.out)
    ignored(out.with_suffix(".json"))
    timer = CallTimer()
    timer.install()
    arms = args.arms.split(",")
    overrides = {}
    if args.max_histories:
        base = fixture_policy(args.fixture)
        overrides = dict(
            max_histories=args.max_histories,
            min_histories=min(base["min_histories"], args.max_histories),
        )
        if base["brem_max_histories"] is not None:
            overrides["brem_max_histories"] = min(base["brem_max_histories"], args.max_histories)
    if args.target_rse is not None:
        overrides["target_rse"] = args.target_rse
    if args.observables:
        # ``characteristic`` opts the band into the brem prefix's stop decision (#1456).
        # A leading "+" appends to the fixture's observables.
        if args.observables.startswith("+"):
            base = fixture_policy(args.fixture)["observables"]
            overrides["observables"] = (*base, *args.observables[1:].split(","))
        else:
            overrides["observables"] = tuple(args.observables.split(","))
    report = dict(
        fixture=args.fixture,
        spec=FIXTURES[args.fixture],
        policy=fixture_policy(args.fixture, **overrides),
        seed=SEED,
        environment=environment(),
        arms=arms,
        runs=[],
    )
    write_json(out.with_suffix(".json"), report)
    arrays = {}

    def run(arm, label, capture=False):
        timer.capturing = capture
        pool_reset()
        context = direct_route() if arm == "direct" else contextlib.nullcontext()
        DIRECT_DECLINES.clear()
        start = time.perf_counter()
        with context:
            result = pr.simulate(scene(args.fixture, **overrides))
        sync()
        wall = time.perf_counter() - start
        timer.capturing = False
        spectra = _spectra(result)
        for name, value in spectra.items():
            arrays[f"{label}.{name}"] = value
        entry = dict(
            arm=arm,
            label=label,
            wall_s=wall,
            characteristic_calls=timer.take(),
            pool_total_bytes_after=pool_bytes(),
            direct_declines=sorted(set(DIRECT_DECLINES)),
            spectra={k: digest(v) for k, v in spectra.items()},
            adaptive=_adaptive_record(result),
            peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        report["runs"].append(entry)
        write_json(out.with_suffix(".json"), report)
        print(
            json.dumps({k: entry[k] for k in ("arm", "label", "wall_s", "characteristic_calls")}),
            flush=True,
        )
        return entry

    run("production", "cold", capture=True)
    if timer.capture is not None:
        timer.capture["spectrum"] = timer.spectrum_kwargs
        timer.capture["fixture"] = args.fixture
        timer.capture["environment"] = report["environment"]
        path = out.with_suffix(".capture.pkl")
        path.write_bytes(pickle.dumps(timer.capture, protocol=5))
        report["capture"] = dict(
            path=str(path),
            rows=timer.capture["rows"],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        if "direct" in arms:
            # Compile the candidate outside the timed runs (the cold run warmed production).
            capture = dict(
                timer.capture, device_segments=_device_segments(timer.capture["segments"])
            )
            start = time.perf_counter()
            _arm_call(capture, "direct", {"direct": {}})()
            sync()
            report["direct_warmup_s"] = time.perf_counter() - start
    for repeat in range(args.repeats):
        order = arms if repeat % 2 == 0 else arms[::-1]
        for arm in order:
            run(arm, f"{arm}.{repeat}")
    # Parity: every warm run against the first warm production run.
    reference = next(r for r in report["runs"] if r["label"] == "production.0")
    parity = {}
    for entry in report["runs"]:
        diffs = {}
        for name in reference["spectra"]:
            a = arrays[f"production.0.{name}"]
            b = arrays.get(f"{entry['label']}.{name}")
            if b is None:
                continue
            diffs[name] = dict(
                bitwise=bool(np.array_equal(a, b)),
                max_rel=float(np.max(np.abs(b - a) / np.maximum(np.abs(a), 1e-300)))
                if a.size
                else 0.0,
            )
        parity[entry["label"]] = diffs
    report["parity_vs_production0"] = parity
    for arm in arms:
        warm = [r for r in report["runs"] if r["arm"] == arm and r["label"] != "cold"]
        report.setdefault("summary", {})[arm] = dict(
            wall_s=summary_stats([r["wall_s"] for r in warm]),
            band_s=summary_stats([r["characteristic_calls"]["band"]["wall_s"] for r in warm]),
            spectrum_s=summary_stats(
                [r["characteristic_calls"]["spectrum"]["wall_s"] for r in warm]
            ),
        )
    np.savez(out.with_suffix(".npz"), **arrays)
    write_json(out.with_suffix(".json"), report)


# --------------------------------------------------------------------------- frozen


def load_capture(path):
    capture = pickle.loads(Path(path).read_bytes())
    return capture


def _device_segments(segments):
    """Rows on the scoring device, as the resident CUDA runner passes them."""
    from pyrite._backend import xp

    if getattr(xp, "__name__", "") != "cupy":
        return segments
    return {
        k: (
            xp.asarray(v)
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.dtype.kind in "fiub"
            else v
        )
        for k, v in segments.items()
    }


class StageClock:
    """Synchronized seams inside the band route (intrusive attribution only)."""

    def __init__(self):
        self.totals = {}
        self.mark = None
        self.state = "entry"

    def tick(self, finished, next_state):
        sync()
        now = time.perf_counter()
        if self.mark is not None:
            self.totals[finished] = self.totals.get(finished, 0.0) + now - self.mark
        self.mark = now
        self.state = next_state


@contextlib.contextmanager
def staged_route(clock):
    """Wrap the band route's helpers with synchronized stage seams.

    Each wrapped helper is one stage; the time between two helpers is
    attributed to the inline work after the previous one (``after``). After a
    reduction the next line group's GEMMs (and the FP64 totals add) follow, so
    they count as ``contraction``; jobs 17580-17594 label that span
    ``between_groups``.
    """
    from pyrite.montecarlo.spectrum import _characteristic_fused as fused_mod
    from pyrite.montecarlo.spectrum import characteristic

    seams = (  # (module, attribute, stage, inline work that follows it)
        (characteristic, "_scoring_tables_and_cutoff", "tables", "clip_setup"),
        (characteristic, "_clip_segments_to_cutoff", "clip", "row_gather"),
        (characteristic, "segment_escape_paths", "escape_paths", "line_setup"),
        (characteristic, "_prepared_lines_cached", "preparation", "line_setup"),
        (characteristic, "_interpolate_shell_cross_sections", "interp", "contraction"),
        (fused_mod, "weighted_transmission", "attenuation", "band_mass"),
        (characteristic, "ordered_bincount", "reduction", "contraction"),
    )
    saved = [(module, name, getattr(module, name)) for module, name, _s, _a in seams]

    def wrap(original, stage, after):
        def seam(*a, **k):
            clock.tick(clock.state, stage)
            value = original(*a, **k)
            clock.tick(stage, after)
            return value

        return seam

    for (module, name, stage, after), (_m, _n, original) in zip(seams, saved, strict=True):
        setattr(module, name, wrap(original, stage, after))
    try:
        yield
    finally:
        for module, name, original in saved:
            setattr(module, name, original)


def _arm_call(capture, arm, cache):
    from pyrite.montecarlo.spectrum import characteristic

    segments = capture["device_segments"]
    kwargs = dict(capture["kwargs"], _table_cache=cache[arm])
    if arm == "spectrum":
        spec = capture["spectrum"]
        kwargs = dict(spec["kwargs"], _table_cache=cache[arm])
        kwargs.pop("_electron_band_eV", None)
        return lambda: characteristic.mc_characteristic_spectrum(
            segments, spec["E_grid_eV"], *capture["args"], **kwargs
        )
    if arm == "direct":

        def call():
            with direct_route():
                return characteristic.mc_characteristic_spectrum(
                    segments, capture["E_grid_eV"], *capture["args"], **kwargs
                )

        return call
    if arm == "staged":

        def call():
            clock = StageClock()
            capture["clock"] = clock
            with staged_route(clock):
                clock.tick("idle", "entry")
                value = characteristic.mc_characteristic_spectrum(
                    segments, capture["E_grid_eV"], *capture["args"], **kwargs
                )
                clock.tick(clock.state, "done")
            return value

        return call
    return lambda: characteristic.mc_characteristic_spectrum(
        segments, capture["E_grid_eV"], *capture["args"], **kwargs
    )


def _arms(capture):
    from pyrite._backend import xp

    arms = ["band", "spectrum", "staged"]
    if getattr(xp, "__name__", "") == "cupy":
        arms.insert(1, "direct")
    if capture.get("spectrum") is None:
        arms.remove("spectrum")
    return arms


def _route_census(capture, cache):
    """Which internal routes each arm takes: fused kernel accept/decline, bincount route."""
    from pyrite.montecarlo.spectrum import _characteristic_chunk_kernel as chunk_mod
    from pyrite.montecarlo.spectrum import _ordered_bincount as ob

    census = {}
    original_fused = chunk_mod.chunk_line_yields
    original_route = ob._route
    for arm in _arms(capture):
        if arm == "staged":
            continue
        seen = dict(fused_accepted=0, fused_declined=0, bincount_host=0, bincount_device=0)

        def fused(*a, seen=seen, **k):
            value = original_fused(*a, **k)
            seen["fused_accepted" if value is not None else "fused_declined"] += 1
            return value

        def route(*a, seen=seen, **k):
            value = original_route(*a, **k)
            seen[f"bincount_{value}"] += 1
            return value

        chunk_mod.chunk_line_yields = fused
        ob._route = route
        try:
            _arm_call(capture, arm, cache)()
        finally:
            chunk_mod.chunk_line_yields = original_fused
            ob._route = original_route
        census[arm] = seen
    return census


def _refusals(capture):
    """Exercise documented refusals and route declines on the captured rows."""
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum import _characteristic_chunk_kernel as chunk_mod
    from pyrite.montecarlo.spectrum import characteristic

    segments = capture["device_segments"]
    out = {}
    for label, change in (
        ("E_cut_below_1keV", {"E_cut_keV": 0.5}),
        ("electron_limit_zero", {"electron_limit": 0}),
        ("chunk_zero", {"chunk": 0}),
    ):
        kwargs = {**capture["kwargs"], **change}
        try:
            characteristic.mc_characteristic_spectrum(
                segments, capture["E_grid_eV"], *capture["args"], **kwargs
            )
            out[label] = "accepted"
        except ValueError as error:
            out[label] = f"ValueError: {error}"
    # The fused spectrum kernel never takes the band route; the candidate
    # declines off CuPy and above MAX_SHELLS.
    out["band_route_skips_fused_kernel"] = "history_band gates the fused route (characteristic.py)"
    if getattr(xp, "__name__", "") == "cupy":
        DIRECT_DECLINES.clear()
        response = xp.zeros((chunk_mod.MAX_SHELLS + 1, 2))
        packed = (
            xp.zeros(1, dtype=xp.float32),
            xp.zeros(1, dtype=xp.float32),
            xp.zeros(chunk_mod.MAX_SHELLS + 2, dtype=xp.int64),
        )
        direct_band_yields(
            xp.zeros(1, xp.float32),
            xp.zeros(1, xp.float32),
            None,
            None,
            chunk=1,
            number_density_ang3=1.0,
            packed_shells=packed,
            response=response,
            mu_by_line=None,
            shell_weight=None,
            history_band=None,
        )
        out["direct_declines_over_max_shells"] = list(DIRECT_DECLINES)
    else:
        DIRECT_DECLINES.clear()
        direct_band_yields(
            None,
            None,
            None,
            None,
            chunk=1,
            number_density_ang3=1.0,
            packed_shells=None,
            response=None,
            mu_by_line=None,
            shell_weight=None,
            history_band=None,
        )
        out["direct_declines_off_cupy"] = list(DIRECT_DECLINES)
    return out


def _host_chunks(capture):
    """On the CPU, re-chunk each arm as the CPU runner would (captures carry device chunks)."""
    from pyrite._backend import xp
    from pyrite.montecarlo.runner import stage_chunks

    if getattr(xp, "__name__", "") == "cupy":
        return
    entries = [(capture["kwargs"], capture["E_grid_eV"])]
    if capture.get("spectrum") is not None:
        entries.append((capture["spectrum"]["kwargs"], capture["spectrum"]["E_grid_eV"]))
    for kwargs, grid in entries:
        bins = int(np.asarray(grid).size)
        kwargs["chunk"] = stage_chunks._admit_chunk(stage_chunks._adaptive_chunk(bins), bins)


def qualify(args):
    """Check weighted scoring and covariance on synthetic same-primary components."""
    from pyrite._backend import REAL, xp

    if xp.__name__ != "cupy":
        raise ValueError("qualification requires the CuPy candidate")
    out = Path(args.out)
    ignored(out.with_suffix(".json"))
    capture = load_capture(args.capture)
    atomic_number = {"au-thick": 79, "w-thick": 74}[capture["fixture"]]
    segments = capture["segments"]
    ids = segments["elec_id"]
    primaries = min(256, int(capture["kwargs"].get("electron_limit") or segments["Ne"]))
    selected = np.flatnonzero(ids < primaries)
    captures = {}
    for name, rows in (("all", selected), ("even", selected[::2]), ("odd", selected[1::2])):
        subset = {
            key: value[rows]
            if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == ids.size
            else value
            for key, value in segments.items()
        }
        # These synthetic weights enter via the production channeling-flux columns.
        subset["channeling_flux_keys"] = (f"{atomic_number}:K", f"{atomic_number}:L3")
        subset["channeling_flux"] = np.column_stack(
            (0.25 + (rows % 17) / 8, 0.5 + (rows % 13) / 6)
        ).astype(REAL)
        captures[name] = dict(
            capture,
            device_segments=_device_segments(subset),
            kwargs=dict(capture["kwargs"], electron_limit=primaries),
        )

    results = {}
    with Path(args.capture).open("rb") as stream:
        capture_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        fixture=capture["fixture"],
        capture_sha256=capture_digest,
        environment=environment(),
        rows=int(selected.size),
        primaries=primaries,
    )
    unweighted = dict(captures["all"])
    unweighted["device_segments"] = {
        key: value
        for key, value in captures["all"]["device_segments"].items()
        if key not in {"channeling_flux", "channeling_flux_keys"}
    }
    control = np.asarray(to_host(_arm_call(unweighted, "band", {"band": {}})()))
    results["unweighted_total"] = control
    for arm in ("band", "direct"):
        DIRECT_DECLINES.clear()
        cache = {arm: {}}
        all_call = _arm_call(captures["all"], arm, cache)
        total = np.asarray(to_host(all_call()))
        even, odd = (
            np.asarray(to_host(_arm_call(captures[name], arm, cache)())) for name in ("even", "odd")
        )
        np.testing.assert_allclose(total, even + odd, rtol=2e-12, atol=0)
        results.update({f"{arm}_total": total, f"{arm}_even": even, f"{arm}_odd": odd})
        report[arm] = dict(
            bitwise_repeat=bool(np.array_equal(total, to_host(all_call()))),
            covariance=float(np.cov(even, odd)[0, 1]),
            declines=sorted(set(DIRECT_DECLINES)),
        )
    np.savez(out.with_suffix(".npz"), **results)
    write_json(out.with_suffix(".json"), report)
    assert not np.array_equal(control, results["band_total"])
    assert report["band"]["covariance"] != 0
    assert not report["direct"]["declines"], report["direct"]["declines"]
    for name in ("total", "even", "odd"):
        np.testing.assert_allclose(
            results[f"direct_{name}"], results[f"band_{name}"], rtol=2e-12, atol=0
        )
    np.testing.assert_allclose(
        report["direct"]["covariance"], report["band"]["covariance"], rtol=2e-12, atol=0
    )
    assert all(report[arm]["bitwise_repeat"] for arm in ("band", "direct"))


def cascade(args):
    """Compare band arms on real primary and descendant tracks in silicon."""
    import pyrite as pr
    from pyrite import api
    from pyrite._backend import xp
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.cxr import _SEG_ARRAYS

    out = Path(args.out)
    ignored(out.with_suffix(".json"))
    n = args.histories
    scene = pr.Scene(
        pr.Beam(energy_keV=150.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "silicon", thickness_ang=2e5, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)
        ),
        pr.Detector(observation_angle_deg=135.0),
        physics=pr.Physics(cxr_source="none", secondary_threshold_eV=2000.0),
        numerics=pr.Numerics(
            sampling=pr.config.FixedSampling(cxr_histories=n, brem_histories=n), seed=SEED
        ),
    )
    case = api.build_case(scene)
    transport = runner._transport_case(case, transport_core="per-electron")
    segments = transport["segs"]
    generation = np.asarray(to_host(segments["generation"]))
    ids = np.asarray(to_host(segments["elec_id"]))
    tracks = segments["secondary_tracks"]
    np.testing.assert_array_equal(ids, tracks["electron_id"][to_host(segments["track_id"])])
    track_counts = segments["secondaries"]["tracks_per_generation"]
    assert len(track_counts) > 1 and track_counts[0] == n, track_counts
    _, _, _, direction, groove = runner._case_geometry(case)
    band = (1400.0, 2100.0)
    grid = np.array(band)
    populations = {"total": segments}
    for name, mask in (("primary", generation == 0), ("descendant", generation > 0)):
        populations[name] = {
            key: value[mask] if key in _SEG_ARRAYS and value is not None else value
            for key, value in segments.items()
        }

    report = dict(
        environment=environment(),
        histories=n,
        seed=SEED,
        band_eV=band,
        tracks_per_generation=track_counts,
        rows=int(ids.size),
        descendant_rows=int(np.count_nonzero(generation)),
    )
    arrays = {}
    arms = ("band", "direct") if xp.__name__ == "cupy" else ("band",)
    for arm in arms:
        DIRECT_DECLINES.clear()
        context = direct_route() if arm == "direct" else contextlib.nullcontext()
        cache = {}

        def score(rows, cache=cache):
            return runner._characteristic_from_segments(
                rows,
                grid,
                case,
                direction,
                case.get("abs_layers"),
                groove=groove,
                Ne=n,
                table_cache=cache,
                electron_band_eV=band,
            )

        with context:
            values = {name: np.asarray(to_host(score(rows))) for name, rows in populations.items()}
            repeated = np.asarray(to_host(score(segments)))
        arrays.update({f"{arm}_{name}": value for name, value in values.items()})
        covariance = float(np.cov(values["primary"], values["descendant"])[0, 1])
        report[arm] = dict(
            covariance=covariance,
            bitwise_repeat=bool(np.array_equal(repeated, values["total"])),
            declines=sorted(set(DIRECT_DECLINES)),
            nonzero_descendant_primaries=int(np.count_nonzero(values["descendant"])),
        )
    np.savez(out.with_suffix(".npz"), **arrays)
    write_json(out.with_suffix(".json"), report)
    for arm in arms:
        primary, descendant, total = (
            arrays[f"{arm}_{k}"] for k in ("primary", "descendant", "total")
        )
        assert report[arm]["bitwise_repeat"] and not report[arm]["declines"], report[arm]
        assert report[arm]["covariance"] != 0
        np.testing.assert_allclose(total, primary + descendant, rtol=2e-12, atol=0)
    if "direct" in arms:
        for name in populations:
            np.testing.assert_allclose(
                arrays[f"direct_{name}"], arrays[f"band_{name}"], rtol=2e-12, atol=0
            )
        np.testing.assert_allclose(
            report["direct"]["covariance"], report["band"]["covariance"], rtol=2e-12, atol=0
        )


def frozen(args):
    import tracemalloc

    out = Path(args.out)
    ignored(out.with_suffix(".json"))
    capture = load_capture(args.capture)
    capture["device_segments"] = _device_segments(capture["segments"])
    _host_chunks(capture)
    seg = capture["segments"]
    report = dict(
        capture=str(args.capture),
        capture_sha256=hashlib.sha256(Path(args.capture).read_bytes()).hexdigest(),
        fixture=capture.get("fixture"),
        rows=capture["rows"],
        primaries=int(capture["kwargs"].get("electron_limit") or seg.get("Ne")),
        chunk=capture["kwargs"].get("chunk"),
        environment=environment(),
        capture_environment=capture.get("environment"),
        repeats=args.repeats,
        protocol="cold call per arm, then alternating synchronized warm repeats (pool kept); "
        "separate empty-pool memory pass per arm",
    )
    arms = _arms(capture)
    report["arms"] = arms
    cache = {arm: {} for arm in arms}
    calls = {arm: _arm_call(capture, arm, cache) for arm in arms}
    cold, results, times, peaks, rerun = {}, {}, {arm: [] for arm in arms}, {}, {}
    for arm in arms:
        sync()
        start = time.perf_counter()
        results[arm] = np.asarray(to_host(calls[arm]()))
        sync()
        cold[arm] = time.perf_counter() - start
    stages = []
    for repeat in range(args.repeats):
        for arm in arms if repeat % 2 == 0 else arms[::-1]:
            # The warm pool is kept, as in production; memory is a separate pass.
            sync()
            start = time.perf_counter()
            value = np.asarray(to_host(calls[arm]()))
            sync()
            times[arm].append(time.perf_counter() - start)
            rerun[arm] = rerun.get(arm, True) and bool(np.array_equal(value, results[arm]))
            if arm == "staged":
                stages.append(dict(capture["clock"].totals))
    for arm in arms:  # pool high-water of one call from an empty pool
        pool_reset()
        calls[arm]()
        sync()
        peaks[arm] = pool_bytes() or 0
    report["cold_s"] = cold
    report["warm_s"] = {arm: summary_stats(v) for arm, v in times.items()}
    report["pool_high_water_bytes"] = peaks if pool_bytes() is not None else None
    report["rerun_bitwise"] = rerun
    report["stages_s"] = {
        key: summary_stats([s.get(key, 0.0) for s in stages])
        for key in sorted({k for s in stages for k in s})
    }
    band = results["band"]
    report["band"] = dict(
        sum=float(band.sum()), nonzero=int(np.count_nonzero(band)), size=int(band.size)
    )
    report["capture_result_bitwise"] = bool(np.array_equal(band, capture["result"]))
    for arm in ("direct", "staged"):
        if arm in results:
            value = results[arm]
            scale = np.maximum(np.abs(band), 1e-300)
            report[f"{arm}_vs_band"] = dict(
                bitwise=bool(np.array_equal(value, band)),
                max_rel=float(np.max(np.abs(value - band) / scale)),
                sum_rel=float(abs(value.sum() - band.sum()) / max(abs(band.sum()), 1e-300)),
                second_moment_rel=float(
                    abs(value @ value - band @ band) / max(band @ band, 1e-300)
                ),
            )
    if "spectrum" in results:
        report["spectrum"] = dict(
            sum=float(results["spectrum"].sum()), size=int(results["spectrum"].size)
        )
    report["routes"] = _route_census(capture, cache)
    report["refusals"] = _refusals(capture)
    if getattr(__import__("pyrite._backend", fromlist=["xp"]).xp, "__name__", "") != "cupy":
        # CPU memory: traced NumPy allocation peak of one call per arm.
        report["host_traced_peak_bytes"] = {}
        for arm in arms:
            tracemalloc.start()
            calls[arm]()
            report["host_traced_peak_bytes"][arm] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
    report["peak_host_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.savez(out.with_suffix(".npz"), **{f"{k}": v for k, v in results.items()})
    write_json(out.with_suffix(".json"), report)
    print(
        json.dumps({k: report[k] for k in ("fixture", "rows", "warm_s", "stages_s")}, default=str)[
            :4000
        ],
        flush=True,
    )


# --------------------------------------------------------------------------- profiling


def window(args):
    from pyrite._gpu_phases import capture_window

    capture = load_capture(args.capture)
    capture["device_segments"] = _device_segments(capture["segments"])
    call = _arm_call(capture, args.arm, {args.arm: {}})
    kernel = {"spectrum": "characteristic_chunk_yield", "direct": "characteristic_row_band"}.get(
        args.arm, "pyrite_ordered_bincount"
    )
    from pyrite._gpu_phases import phase

    def score():
        with phase(f"char1692.{args.arm}", kernel=kernel):
            call()

    report = capture_window(score, reps=1, warmup=1, kernels=[kernel], synchronize=sync)
    print(json.dumps(dict(arm=args.arm, wall_s=report.wall_s, kernels=report.kernels)))


def counts(args):
    root = Path(args.profile_dir)
    sqlite = sorted(root.glob("**/*.sqlite"))
    if sqlite:
        from pyrite.perf.gpu_capture.nsys import summarize_sqlite

        summary = summarize_sqlite(sqlite[0])
        kernels = summary["kernels"]
        api = summary["cuda_api"]
        result = dict(
            tool="nsys",
            kernel_launches=sum(k.get("launches", k.get("count", 0)) for k in kernels)
            if isinstance(kernels, list)
            else None,
            kernels=kernels,
            memcpy=summary["memcpy"],
            synchronization=summary["synchronization"],
            api_calls={a["name"]: a["calls"] for a in api} if isinstance(api, list) else api,
        )
    else:
        result = _rocprof_counts(root)
    print(json.dumps(result, indent=1, default=str))


def _rocprof_counts(root):
    """Kernels, HIP copies and synchronizing HIP calls inside ``capture.window``."""
    import csv
    from collections import Counter

    from pyrite._gpu_phases import CAPTURE_WINDOW_RANGE

    def rows(pattern):
        for path in sorted(root.glob(f"**/*{pattern}")):
            with open(path, newline="") as handle:
                yield from csv.DictReader(handle)

    windows = [
        (int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
        for r in rows("marker_api_trace.csv")
        if r.get("Function") == CAPTURE_WINDOW_RANGE
    ]

    def inside(r):
        s = int(r["Start_Timestamp"])
        return any(lo <= s <= hi for lo, hi in windows)

    kernels = Counter(r["Kernel_Name"][:80] for r in rows("kernel_trace.csv") if inside(r))
    api = Counter(r["Function"] for r in rows("hip_api_trace.csv") if inside(r))
    copies = Counter(r.get("Direction", "copy") for r in rows("memory_copy_trace.csv") if inside(r))
    return dict(
        tool="rocprofv3",
        windows=len(windows),
        kernel_launches=sum(kernels.values()),
        kernels=dict(kernels.most_common()),
        memory_copies=dict(copies),
        hip_copies={k: v for k, v in api.items() if "Memcpy" in k},
        hip_sync={k: v for k, v in api.items() if "Synchronize" in k},
        hip_api=dict(api.most_common(40)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("adaptive")
    a.add_argument("out")
    a.add_argument("--fixture", choices=sorted(FIXTURES), required=True)
    a.add_argument("--repeats", type=int, default=2)
    a.add_argument("--arms", default="production,direct")
    a.add_argument("--max-histories", type=int, default=None, help="smoke-test cap")
    a.add_argument("--target-rse", type=float, default=None)
    a.add_argument("--observables", default=None, help="e.g. cxr,brem,characteristic")
    a.set_defaults(func=adaptive)
    f = sub.add_parser("frozen")
    f.add_argument("capture")
    f.add_argument("out")
    f.add_argument("--repeats", type=int, default=5)
    f.set_defaults(func=frozen)
    q = sub.add_parser("qualify")
    q.add_argument("capture")
    q.add_argument("out")
    q.set_defaults(func=qualify)
    cascade_parser = sub.add_parser("cascade")
    cascade_parser.add_argument("out")
    cascade_parser.add_argument("--histories", type=int, default=64)
    cascade_parser.set_defaults(func=cascade)
    w = sub.add_parser("window")
    w.add_argument("capture")
    w.add_argument("arm", choices=("band", "spectrum", "direct"))
    w.set_defaults(func=window)
    c = sub.add_parser("counts")
    c.add_argument("profile_dir")
    c.set_defaults(func=counts)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
