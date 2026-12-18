"""PyRITE arms of the matched-bounds Geant4 benchmark (#821).

Physics matches ``scenes.json`` bounds and the Geant4 app's electron-only
constructor: ELSEPA single scattering, Kawrakow atomic-electron deflection
(Geant4: DPWA scattering-power correction), SBETHE continuous collision
stopping without straggling or delta rays, coupled BremsLib soft/hard
radiation at 1 keV, 10 keV electron cutoff, first-exit termination. No
PXR/CBS, characteristic or secondary transport is requested.

The transport schedule is the production default (``auto``: bounded
continuation, which never replays a history). The full-history fallback is
also made replay-free: initial segment capacity exceeds the longest observed
track and the probe batch is disabled, so no capacity overflow recomputes a
history. Launched versus retained rows are recorded to prove it.

One process measures one (scene, seed): imports and tables, a complete
same-workload warmup at ``seed + 1000000`` (the first, cold request; full size
unless ``--warmup-histories`` shortens it, as time-to-precision runs do, to at
least one block) and the measured request. Each request runs fixed history blocks and reduces each block
to per-primary scores inside the timer, as the Geant4 app scores in its event
loop. CUDA is synchronized at both ends of every timed request.

With a matched forward request, ``--population`` and ``--population-shard``
derive the history count and seed from a frozen #1665 shard. The measured
request reduces ordered score blocks and writes ``<output stem>.primary.json``.
"""

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import resource
import sys
import time
from dataclasses import replace
from functools import cache
from itertools import pairwise
from pathlib import Path

START = time.perf_counter()

import numpy as np  # noqa: E402 - include import in startup timing

HERE = Path(__file__).parent
BANDS = (
    ("photons_1_10keV", 1e3, 1e4),
    ("photons_10_50keV", 1e4, 5e4),
    ("photons_50_100keV", 5e4, 1e5),
    ("photons_ge100keV", 1e5, math.inf),
)


CONE_BANDS = ("10_50kev", "50_100kev", "ge100kev")
# Catalog keys that carry shell oscillator data (the scenes key W by its SBETHE table).
SHELL_MATERIALS = {"Si": "silicon", "W": "tungsten"}
# Exit-distribution bins (#894). The top edges sit above 1 so a value at 1 is kept.
COSINE_EDGES = (0.0, 0.5, 0.9, 0.99, 1.0000000001)
ENERGY_FRACTION_EDGES = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0000000001)
# These CXR-package helpers provide shared row selection and geometry to the
# bremsstrahlung estimator. They compute no PXR/CBS amplitude or line.
SHARED_GEOMETRY = {
    "pyrite.montecarlo.spectrum.cxr._cutoff_clip._background_population_limit",
    "pyrite.montecarlo.spectrum.cxr._cutoff_clip._clip_segments_to_cutoff",
    "pyrite.montecarlo.spectrum.cxr._kernels._observation_direction",
    "pyrite.montecarlo.spectrum.cxr._kernels._validate_groove_escape_direction",
    "pyrite.montecarlo.spectrum.cxr._packed_rows.full_population",
}


def forbidden(module, name):
    """True for a PXR/CBS or line-scorer computation (import scaffolding excluded)."""
    if name.startswith("<") or name[:1].isupper() or name in {"__annotate__", "__create_fn__"}:
        return False
    crystal = module.startswith(
        ("pyrite.montecarlo.spectrum.cxr", "pyrite.montecarlo.spectrum.lines")
    )
    return crystal and f"{module}.{name}" not in SHARED_GEOMETRY


def cone_axis(cone):
    import numpy as np

    c = math.radians(cone["center_deg"])
    return np.array([math.sin(c), 0.0, math.cos(c)])


class DevicePeakSampler:
    """Sample device-wide used VRAM (total minus free) on a background thread.

    An upper bound on this process's peak: it includes the CUDA context and any
    other process on the card, and misses spikes shorter than the interval.
    """

    def __init__(self, cp, interval_s=0.05):
        import threading

        self.cp, self.interval_s, self.peak, self.samples = cp, interval_s, 0, 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        free, total = self.cp.cuda.runtime.memGetInfo()
        self.peak = max(self.peak, int(total - free))
        self.samples += 1

    def run(self):
        while not self.stop_event.wait(self.interval_s):
            self.sample()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        return dict(
            peak_device_used_bytes=self.peak,
            samples=self.samples,
            interval_s=self.interval_s,
            method="cudaMemGetInfo total-free, sampled; device-wide upper bound incl. "
            "CUDA context and other processes; misses sub-interval spikes",
        )


class GpuTelemetry:
    """Coarse NVML/AMD SMI device telemetry beside the timed requests.

    Samples utilization, power, clocks, temperature and device memory on a
    background thread into ``<output>.gpu.ndjson``, then summarizes each named
    wall-clock window (cold and warm request) with mean/max and integrated
    energy. Opens no CUDA context and touches no transport state.
    """

    def __init__(self, cp, path, interval_s):
        from pyrite.perf.gpu_capture import telemetry

        self.telemetry, self.path, self.interval_s = telemetry, Path(path), interval_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        if getattr(cp.cuda.runtime, "is_hip", False):
            self.device, self.selection = telemetry.AmdSmi(), "amd-smi single visible device"
        else:
            try:
                bus = cp.cuda.Device().pci_bus_id
            except Exception:  # noqa: BLE001 - telemetry must not fail the timed run
                bus = None
            self.device = telemetry.Nvml(pci_bus_id=bus)
            self.selection = f"NVML PCI bus {bus}" if bus else "NVML index 0 (no PCI bus id)"
        self.windows = {}
        self.sampler = telemetry.Sampler(self.path, interval_s, self.device)
        self.sampler.__enter__()

    @contextlib.contextmanager
    def window(self, name):
        start = time.time()
        try:
            yield
        finally:
            self.windows[name] = (start, time.time())

    def finish(self):
        self.sampler.__exit__(None, None, None)
        return dict(
            path=self.path.name,
            interval_s=self.interval_s,
            samples=self.sampler.samples,
            device=self.device.metadata(),
            device_selection=self.selection,
            method="driver-sampled utilization, power, clocks, temperature and device "
            "memory; coarse, misses sub-interval spikes; energy integrates power",
            windows={
                name: self.telemetry.summarize_window(self.path, start, stop)
                for name, (start, stop) in self.windows.items()
            },
        )


def discrete_cone_scores(r, n, cone):
    """Sampled hard photons >= 10 keV entering the cone at creation, per primary."""
    import numpy as np

    from pyrite.perf.precision import grouped_scores

    ids = np.asarray(r["electron_id"], dtype=np.int64)
    k = np.asarray(r["hard_radiative_k_eV"], dtype=np.float64)
    hit = np.zeros(k.size, dtype=bool)
    m = k >= 1e4
    d = np.asarray(r["hard_radiative_direction"], dtype=np.float64)[m]
    hit[m] = d @ cone_axis(cone) >= math.cos(math.radians(cone["half_angle_deg"]))
    out = {}
    for name, lo, hi in zip(CONE_BANDS, (1e4, 5e4, 1e5), (5e4, 1e5, math.inf), strict=True):
        sel = hit & (k >= lo) & (k < hi)
        out[f"cone_source_photons_{name}"] = grouped_scores(ids[sel], np.ones(sel.sum()), n)
    out["cone_source_photons_ge10kev"] = sum(out[f"cone_source_photons_{b}"] for b in CONE_BANDS)
    return out


def continuous_cone_scores(r, n, cone, ctx):
    """Production weighted per-segment estimator integrated over the cone.

    Every value is :func:`mc_coupled_brem_spectrum` (BremsLib DDCS by track
    length, per-electron band weights) toward each quadrature direction, with
    unit transmission (photons at creation, as the discrete arms score them).
    ``ctx["mode"]``: ``adaptive`` refines the angular/energy order until the
    primary sums and sums of squares change by ``rtol``; ``fixed`` evaluates
    once at ``ctx["order"]``; ``point`` evaluates the cone axis only, times
    the cone solid angle (production point-detector convention).
    An explicit ``ctx["energy_order"]`` freezes energy quadrature independently
    for fixed/point accuracy studies; omission preserves the coupled rule.

    ``ctx["tally"] == "absorbing"`` (#1601) scores the narrow-beam escaping
    yield instead: the slab attenuates each ray along its exact exit path
    (faces or the finite footprint's sides). A cone that crosses the slab
    plane must be centred on it (``+x``) and uses :func:`slab_split_cone_rule`,
    since the exit face changes at ``n_z = 0``; any other cone stays on one
    side and keeps :func:`cone_rule`.
    """
    import numpy as np

    from pyrite.montecarlo.spectrum.brem_events import _score_coupled_brem_bands
    from pyrite.perf.comparison import (
        cone_rule,
        cone_solid_angle,
        converged_cone_scores,
        slab_split_cone_rule,
    )
    from pyrite.perf.detector_scoring import ENERGY_NODES_PER_ORDER, band_panels, band_rule

    comp, e0 = ctx["composition"], ctx["energy_keV"]
    absorbing = ctx.get("tally") == "absorbing"
    layers = [(0.0, ctx["thickness_ang"], comp if absorbing else [(el, 0.0) for el, _ in comp])]
    bands = [
        band_panels(lo, min(hi, e0), ctx["edges"]) if lo < e0 else None
        for lo, hi in ((10.0, 50.0), (50.0, 100.0), (100.0, math.inf))
    ]

    def f(directions, order):
        out = np.zeros((directions.shape[0], n, len(bands)))
        energy_order = ctx.get("energy_order") or order
        rules = [
            None if p is None else band_rule(p, ENERGY_NODES_PER_ORDER * energy_order)
            for p in bands
        ]
        for i, n_hat in enumerate(directions):
            out[i] = _score_coupled_brem_bands(
                r,
                rules,
                cutoff_eV=ctx["cutoff_eV"],
                bremslib_tables=ctx["brem"],
                composition=comp,
                n_hat=n_hat,
                layers=layers,
                chunk=ctx["chunk"],
                unit_transmission=not absorbing,
            )
        return out

    axis = cone_axis(cone)
    half = math.radians(cone["half_angle_deg"])
    crosses = abs(cone["center_deg"] - 90.0) < cone["half_angle_deg"]
    if absorbing and (
        ctx["mode"] == "point" or (crosses and not np.allclose(axis, [1.0, 0.0, 0.0]))
    ):
        raise ValueError(
            "the absorbing tally integrates its cone; one crossing the slab plane must be centred on it"
        )
    rule = None
    if absorbing and crosses:
        rule = lambda order: slab_split_cone_rule(half, order, order)  # noqa: E731
    if ctx["mode"] == "adaptive":
        res = converged_cone_scores(
            f,
            axis,
            half,
            rtol=ctx["rtol"],
            exact_zero=[p is None for p in bands],
            max_order=32,
            rule=rule,
        )
        if not res["converged"]:
            raise RuntimeError(f"cone quadrature unconverged at order {res['order']}")
        ctx["orders"].append(res["order"])
        values = res["scores"]
    elif ctx["mode"] == "fixed":
        dirs, weights = (
            rule(ctx["order"]) if rule else cone_rule(axis, half, ctx["order"], 2 * ctx["order"])
        )
        values = np.tensordot(weights, f(dirs, ctx["order"]), axes=1)
    else:
        values = f(axis[None, :], ctx["order"])[0] * cone_solid_angle(half)
    stage = "escape" if absorbing else "source"
    out = {f"cone_{stage}_photons_{b}": values[:, j] for j, b in enumerate(CONE_BANDS)}
    out[f"cone_{stage}_photons_ge10kev"] = values.sum(axis=1)
    return out


def check_forward_stages(rule):
    """Reject a rule that cannot score its workload, before any transport."""
    from pyrite.perf.detector_scoring import effective_photon_endpoint, validate_escape_route

    workload = rule.get("workload", "CD")
    escape_frame = rule.get("escape_angular_frame", "lab")
    validate_escape_route(rule.get("escape_route", "legacy"), workload, escape_frame)
    tile = rule.get("escape_angle_tile")
    if "D" in workload and escape_frame == "lab" and (type(tile) is not int or tile <= 0):
        raise ValueError("the forward request requires a positive integer escape_angle_tile")
    effective_photon_endpoint(
        rule["photon_endpoint"], workload, rule["source_angular_frame"], escape_frame
    )


def forward_replay_rule(path, *, request_sha256=None):
    """Reuse a spectral replay rule for a timed request on newly transported tracks."""
    from pyrite.perf.detector_scoring import spectral_bin_edges

    raw = path.read_bytes()
    record = json.loads(raw)
    if record.get("schema") != "pyrite.geant4-performance.spectral-replay.v1":
        raise ValueError("--forward-rule requires a spectral replay JSON result")
    if "request_sha256" in record and record["request_sha256"] != request_sha256:
        raise ValueError("forward replay rule is bound to a different spectral request")
    settings = record["spectral_rule"]
    if (
        settings.get("source_angular_frame") != "electron-relative"
        or settings.get("center_deg") != 0.0
        or not 0 < settings.get("half_angle_deg", 0.0) <= 90
    ):
        raise ValueError("the forward request requires electron-relative C about the incident beam")
    relative_escape = settings.get("escape_angular_frame", "lab") == "electron-relative"
    names = ["angular_order", "energy_order", "photon_tile", "chunk"]
    if relative_escape and settings.get("survival_order") is not None:
        names.append("survival_order")
    for name in names:
        if type(settings.get(name)) is not int or settings[name] <= 0:
            raise ValueError(f"the forward request requires a positive integer {name}")
    # Replay records written before the endpoint option used the shared rule.
    endpoint = settings.get("photon_endpoint", "shared")
    if endpoint not in ("shared", "row-clipped"):
        raise ValueError("the forward request requires a shared or row-clipped photon endpoint")
    edges = spectral_bin_edges(settings["bin_edges_eV"])
    rule = {**settings, "bin_edges_eV": edges.tolist(), "photon_endpoint": endpoint}
    check_forward_stages(rule)
    return rule, hashlib.sha256(raw).hexdigest()


def load_forward_request(path, scene_id):
    """Read a digest-pinned C or D request produced by the shared resolver."""
    from pyrite._util.hashing import canonical_json_digest

    request = json.loads(path.read_text())
    payload = {key: value for key, value in request.items() if key != "request_sha256"}
    if (
        request.get("schema") != "pyrite.forward-spectral.request.v1"
        or request.get("request_sha256") != canonical_json_digest(payload)
        or request.get("workload") not in ("C", "D")
        or request["scene"]["id"] != scene_id
    ):
        raise ValueError("forward request schema, digest, workload or scene mismatch")
    geometry = request["geometry"]
    beam = geometry["beam"]
    composition = request["scene"]["composition"]
    acceptance = request["acceptance"]
    if (
        geometry["shape"] != "box"
        or geometry["exterior"] != "vacuum"
        or geometry["center_xy_mm"] != [0, 0]
        or geometry["z_min_mm"] != 0.0
        or geometry["z_max_mm"] != request["scene"]["thickness_um"] / 1e3
        or geometry["width_x_mm"] != geometry["width_y_mm"]
        or not 0 < geometry["width_x_mm"] < math.inf
        or beam["direction"] != [0, 0, 1]
        or beam["entrance_xy_mm"] != [0, 0]
        or beam["particle"] != "electron"
        or beam["distribution"] != "monoenergetic-pencil"
        or beam["energy_keV"] != request["scene"]["energy_keV"]
        or len(composition) != 1
        or composition[0]["element"] not in ("Si", "W")
        or acceptance["axis"] != [0, 0, 1]
        or not 0 < acceptance["half_angle_deg"] <= 90
    ):
        raise ValueError("forward request needs a uniform Si/W box and a +z pencil beam")
    physics = request["physics"]
    pyrite = request["engines"]["pyrite"]
    if (
        physics["termination"] != "first slab exit or electron tracking cutoff"
        or physics["coupled_radiative_loss"] is not True
        or any(
            physics[name]
            for name in (
                "collisional_straggling",
                "charged_secondary_transport",
                "secondary_emission_scores",
                "atomic_relaxation",
                "pxr",
                "cbs",
            )
        )
        or pyrite["stopping"] != "SBETHE"
        or pyrite["radiative"] != "bremslib-soft-hard"
        or pyrite["fallbacks_allowed"] is not False
        or request["elastic"]["pyrite_model"] != "elsepa"
        or request["arm"] not in ("ss", "mixed-msc")
    ):
        raise ValueError("unsupported PyRITE transport physics in forward request")
    return request


def forward_scene_inputs(request, legacy_scenes):
    """Use the declared geometry and composition, with legacy row estimates for scheduling."""
    source = request["scene"]
    material = source["composition"][0]
    element = material["element"]
    scene = dict(
        source,
        material=element,
        rows_per_history=max(
            row["rows_per_history"] for row in legacy_scenes if row["material"] == element
        ),
        max_steps=400_000,
    )
    return scene, [(element, float(material["number_density_ang3"]))]


def forward_workload(workload, population):
    """Allow paired source diagnostics on D without changing timing workloads."""
    stages = {name.split("_", 1)[0] for name in population["fine"]}
    if workload == "D" and population["role"] == "numerical" and stages == {"source", "escape"}:
        return "CD"
    if stages != {{"C": "source", "D": "escape"}[workload]}:
        raise ValueError("frozen fine fields do not match this request's workload")
    return workload


def frozen_forward_shard(args, request, forward):
    """Validate the population and bind the requested transport to its shard."""
    from pyrite.perf._spectral_primary import (
        ReplayShardReducer,
        _open,
        admit_populations,
        pyrite_seed,
    )

    if (args.population is None) != (args.population_shard is None):
        raise ValueError("--population and --population-shard go together")
    if args.population is None:
        if args.histories is None or args.seed is None:
            raise ValueError("--histories and --seed are required without --population")
        if args.purpose is not None:
            raise ValueError("--purpose requires --population")
        return None
    if request is None or forward is None:
        raise ValueError("--population needs --forward-request and --forward-rule")
    population = json.loads(args.population.read_text())
    pop = _open(population)
    admit_populations(population, engine="pyrite")
    if pop["scene"] != request["request_sha256"]:
        raise ValueError("frozen population scene is not this request's digest")
    if args.purpose is not None and args.purpose != pop["role"]:
        raise ValueError("purpose differs from the frozen population role")
    forward["workload"] = forward_workload(request["workload"], pop)
    shard = next((row for row in pop["shards"] if row["id"] == args.population_shard), None)
    if shard is None:
        raise ValueError("unknown frozen shard")
    if args.warmup_histories > shard["count"]:
        raise ValueError("warm-up histories exceed the frozen shard's RNG reservation")
    seed = pyrite_seed(pop["namespace"], shard["stream"])
    for key, value in (("histories", shard["count"]), ("seed", seed)):
        given = getattr(args, key)
        if given is not None and given != value:
            raise ValueError(f"--{key} differs from the frozen shard")
        setattr(args, key, value)
    return ReplayShardReducer(
        population,
        shard["id"],
        bin_edges_eV=[1e3 * edge for edge in request["fine_edges_keV"]],
        seed=seed,
    )


def forward_block_scores(r, n, ctx, settings, max_rows):
    """Retain paired per-primary bins, independent of the bounded row grouping."""
    import numpy as np

    from pyrite.perf.detector_scoring import replay_cone_spectrum

    outputs = {}
    for first, count, rows in electron_groups(r, n, max_rows):
        scores = replay_cone_spectrum(
            rows,
            composition=ctx["composition"],
            energy_keV=ctx["energy_keV"],
            bremslib_tables=ctx["brem"],
            **settings,
        )
        for key, values in scores.items():
            if key not in outputs:
                outputs[key] = np.empty((n, values.shape[1]), dtype=np.float64)
            outputs[key][first : first + count] = values
    return outputs


def spectrum_grids(args, mat, composition, energy_keV):
    """Diagnostic continuum grids by label: uniform steps and refined geometric counts.

    ``uniform-<step>eV`` is ``step, 2 step, ... < E0`` (production ``E_grid_brem``
    uses 25 eV). ``geometric-<n>`` is :func:`refined_continuum_grid`: ``n``
    log-spaced nodes from the medium's continuum floor to ``E0``, plus the
    anchor pairs at absorption edges and the kinematic endpoint
    (``Validation: continuum-node-refinement``).
    """
    import numpy as np

    from pyrite.energy_grid.refine import refined_continuum_grid
    from pyrite.materials import MediumSpec

    e0 = 1e3 * energy_keV
    medium = MediumSpec(mat["catalog_key"], tuple(composition))
    grids = {f"uniform-{s:g}eV": np.arange(s, e0, s) for s in args.spectrum_step_ev}
    for n in args.spectrum_geometric_nodes:
        grids[f"geometric-{n}"] = np.asarray(
            refined_continuum_grid(medium, e0, n, endpoint_eV=e0), dtype=float
        )
    return grids


def grid_spectrum(r, grid, cone, ctx):
    """Production continuum toward the cone axis on ``grid`` [eV].

    Spectral-grid sensitivity diagnostic (#821 -> #278): the same
    :func:`mc_coupled_brem_spectrum` call and runner chunk policy a production
    case uses for ``E_grid_brem``, with unit transmission like the cone arms.
    Returns the density [photons / eV / sr / electron] and the segment chunk.
    """
    import numpy as np

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum

    dense = runner._EEDL_BREM_DENSE_INTERMEDIATES
    chunk = runner._admit_chunk(
        runner._RESOURCE_POLICY.brem_chunk
        or runner._adaptive_chunk(grid.size, intermediates=dense),
        grid.size,
        intermediates=dense,
    )
    v = mc_coupled_brem_spectrum(
        r,
        grid,
        cutoff_eV=ctx["cutoff_eV"],
        bremslib_tables=ctx["brem"],
        composition=ctx["composition"],
        n_hat=cone_axis(cone),
        layers=[(0.0, ctx["thickness_ang"], [(el, 0.0) for el, _ in ctx["composition"]])],
        chunk=chunk,
    )
    return (v.get() if hasattr(v, "get") else np.asarray(v)), chunk


def band_integral(nodes, density, lo, hi, weight=None):
    """Piecewise-linear integral of ``density`` (times ``weight``) over ``[lo, hi]``."""
    import numpy as np

    hi = min(hi, nodes[-1])
    if hi <= lo:
        return 0.0
    inner = (nodes > lo) & (nodes < hi)
    x = np.concatenate([[lo], nodes[inner], [hi]])
    y = np.interp(x, nodes, density)
    return float(np.trapezoid(y * (x if weight == "energy" else 1.0), x))


def grid_summary(g, nodes, histories, cone):
    """Time, size, cone-band yields and >=10 keV centroid (point convention)."""
    from pyrite.perf.comparison import cone_solid_angle

    density = g["density_sum"] / histories
    omega = cone_solid_angle(math.radians(cone["half_angle_deg"]))
    bands = {
        name: band_integral(nodes, density, lo, hi) * omega
        for name, lo, hi in (
            ("10_50kev", 1e4, 5e4),
            ("50_100kev", 5e4, 1e5),
            ("ge100kev", 1e5, math.inf),
        )
    }
    total = sum(bands.values())
    first = band_integral(nodes, density, 1e4, math.inf, weight="energy") * omega
    return dict(
        seconds=g["seconds"],
        nodes=int(nodes.size),
        chunks=sorted(g["chunks"]),
        cone_point_yield_per_primary=bands,
        cone_point_yield_ge10kev_per_primary=total,
        centroid_ge10kev_eV=first / total if total else None,
    )


def scene_block(scene, block_rows, max_block):
    """Histories per block from a retained-row budget (GPU fill vs memory).

    Larger blocks keep more continuation lanes busy and shorten each block's
    sparse tail; the retained rows of one block stay on the device (staging)
    and then in host RAM, so the row budget is the memory bound.
    """
    return max(1, min(int(max_block), int(block_rows) // int(scene["rows_per_history"])))


def balanced_blocks(histories, block):
    """``(offset, n)`` for near-equal blocks of at most ``block`` histories.

    Avoids a small trailing block: a short pass underfills the GPU (and, before
    #889, ``auto`` sent passes under 1000 histories to full-history). Per-
    electron random streams follow the global electron index, so the split
    does not change results.
    """
    count = -(-int(histories) // int(block))
    base, extra = divmod(int(histories), count)
    offset = 0
    for i in range(count):
        n = base + (i < extra)
        yield offset, n
        offset += n


#: Row-sink flush budget of the default CUDA continuous route (#1998). Job 22584
#: (RTX 5080, Si 3 MeV / 1 mm, 11,657-history blocks): 2048 and 4096 MiB tie
#: (76.3 vs 76.4 s warm); 2048 peaks at 12.8 GB of device use instead of 16.1.
DEFAULT_FLUSH_MIB = 2048
#: Generation of the packed source-band arithmetic and launch policy (#2040).
CONE_BAND_SCORING_MODEL = "cuda-fp32-packed-source-bands-v2"


def _direct_block(args, scene, request):
    """Measured four-slot populations for thin W targets (#2073, #2123).

    The full-row estimate would drain a separate tail every 4210 histories.
    Keep the ordinary budget outside the measured range. Peak device use
    was below 5 GiB; require 8 GiB available including pool headroom.
    """
    if not (
        request is not None
        and args.discrete_direct_rows == 4
        and args.device_staging
        and args.transport_precision == "fp64"
        and args.scratch_mib >= 4096
        and request["arm"] == "ss"
        and request["score_floor_keV"] >= 10
        and scene["material"] == "W"
        and scene["angle_deg"] == 0
        and scene["t_over_r"] <= 0.1
        and scene["energy_keV"] <= 10_000
    ):
        return None
    import cupy as cp

    free, total = cp.cuda.runtime.memGetInfo()
    if min(free, total * args.pool_fraction) < 8 * 1024**3:
        return None
    if scene["energy_keV"] <= 300:
        return 3_845_091
    # King 23957: one large pass saved 3.23 s over two half-size passes.
    # Keep the smaller measured population for the 4 GiB scratch budget.
    return 1_703_936 if args.scratch_mib >= 8192 else 851_968


def resolve_block(args, scene, spec, request=None):
    """Use larger passes when direct emission or a row sink limits retention."""
    if args.block:
        return args.block
    if not args.block_rows:
        direct = _direct_block(args, scene, request)
        if direct is not None:
            return direct
    ordinary = scene_block(
        scene, args.block_rows or spec["block_rows"], spec["max_block_histories"]
    )
    if (
        not args.block_rows
        and not args.tables_only
        and args.flush_mib == DEFAULT_FLUSH_MIB
        and args.cone_mode == "point"
        and args.transport_precision == "mixed"
        and args.rows_per_round == 1024
        and args.scratch_mib == 4096
        and args.pool_fraction >= 0.85
    ):
        import cupy as cp

        # The 16 GiB RTX 5080 exposed 15.92 GiB total and 14.60 GiB free
        # to a fresh CUDA context on the benchmark node (#2004).
        free, total = cp.cuda.runtime.memGetInfo()
        if total >= 15 * 1024**3 and free >= 14 * 1024**3:
            # Bound both per-history state and estimated work by the two
            # measured sink envelopes (#2004). Denser tracks use the smaller
            # envelope. No material, energy or scene identifier is required.
            rows = scene["rows_per_history"]
            if rows <= 5490:
                return 328_495
            return max(ordinary, scene_block(scene, 42_951 * 8320, 42_951))
    return ordinary


def resolve_rounds(args, scene):
    """Choose physical launch limits independently of the four output slots."""
    if args.rows_per_round is not None or args.discrete_tail_rows is not None:
        rows = 256 if args.rows_per_round is None else args.rows_per_round
        return rows, args.discrete_tail_rows
    # #2123: on large high-energy passes, reduce synchronizations without
    # paying the divergence cost of running 4096 steps in the dense rounds.
    if (
        args.discrete_direct_rows == 4
        and args.device_staging
        and args.transport_precision == "fp64"
        and min(args.histories, args.block) >= 262_144
        and scene["energy_keV"] >= 10_000
    ):
        return 1024, 4096
    return 256, None


def resolve_device_rows(args):
    """``(device_segments, flush_mib)`` from the ``auto``/``on``/``off`` and MiB controls.

    The row sink needs CUDA rows scored by the continuous estimator only:
    capture, forward replay and spectrum grids read whole blocks. ``auto``
    turns device rows on exactly there, and an unset ``--flush-mib`` then
    flushes at :data:`DEFAULT_FLUSH_MIB`; elsewhere blocks stay whole.
    """
    sink_ok = (
        args.transport_core == "cuda"
        and args.estimator == "continuous"
        and args.capture_tracks is None
        and not args.capture_only
        and args.forward_request is None
        and args.forward_rule is None
        and not args.spectrum_step_ev
        and not args.spectrum_geometric_nodes
    )
    device = args.device_segments == "on" or (args.device_segments == "auto" and sink_ok)
    if device and args.transport_core != "cuda":
        raise ValueError("--device-segments requires --transport-core cuda")
    flush = args.flush_mib
    if flush is None:
        flush = DEFAULT_FLUSH_MIB if device and sink_ok else 0
    if flush < 0 or (flush and not (device and sink_ok)):
        raise ValueError(
            "--flush-mib needs device segments and the continuous estimator, "
            "without capture, forward replay or spectrum grids"
        )
    return device, flush


def _band_request(run_request):
    """Record actual routes without influencing the scorer's choices."""
    from pyrite.montecarlo.spectrum._brem_primary_bands import _count_band_tiles

    def request(*args, **kwargs):
        with _count_band_tiles() as tiles:
            scores, wall, transport, work = run_request(*args, **kwargs)
        if any(count for route, count in tiles.items() if route != "fallback"):
            work["cone_band_tiles"] = tiles
        return scores, wall, transport, work

    return request


def _is_device(value):
    """Whether ``value`` is a CUDA device array (CuPy) rather than host data."""
    return hasattr(value, "__cuda_array_interface__")


def _array_module(value):
    if _is_device(value):
        import cupy as cp

        return cp
    return np


def _host(value):
    """Host NumPy view or copy of a host or device array (same dtype and order)."""
    return value.get() if _is_device(value) else np.asarray(value)


def _host_rows(value, rows):
    """``value[rows]`` on the host; a device array is gathered before the copy."""
    if _is_device(value):
        import cupy as cp

        return value[cp.asarray(rows)].get()
    return np.asarray(value)[rows]


def host_segments(r):
    """Host copy of a block for host-only consumers; host blocks pass through."""
    if not any(_is_device(v) for v in r.values()):
        return r
    return {k: _host(v) if _is_device(v) else v for k, v in r.items()}


def electron_groups(r, n, max_rows):
    """Split a block's rows into contiguous electron ranges of at most ``max_rows`` rows.

    Yields ``(first, count, segments)`` with ``elec_id`` rebased to the range and
    every per-row field restricted to it, so the continuous estimator's whole-block
    temporaries stay inside VRAM independently of the transport block size.

    Device-resident (CuPy) rows stay on the device: grouping, the stable
    sort and every field restriction run there, and only the ``n + 1`` group
    offsets cross to the host. Host fields of a device block are indexed
    with a host copy of the same permutation, so both layouts select the
    same rows in the same order.
    """
    import numpy as np

    eid = r["elec_id"]
    xp = _array_module(eid)
    if xp is np:
        eid = np.asarray(eid)
    rows = eid.size
    # Both argsorts are stable (CuPy sorts are always stable).
    order = None if bool(xp.all(eid[1:] >= eid[:-1])) else xp.argsort(eid, kind="stable")
    sorted_eid = eid if order is None else eid[order]
    starts = _host(xp.searchsorted(sorted_eid, xp.arange(n + 1)))
    host_order = None
    first = 0
    while first < n:
        last = int(np.searchsorted(starts, starts[first] + max_rows, side="right")) - 1
        last = min(max(last, first + 1), n)
        lo, hi = int(starts[first]), int(starts[last])
        pick = slice(lo, hi) if order is None else order[lo:hi]
        sub = {}
        for k, v in r.items():
            if not (getattr(v, "shape", ()) and v.shape[0] == rows):
                sub[k] = v
            elif xp is np or _is_device(v) or order is None:
                sub[k] = (v if _is_device(v) else np.asarray(v))[pick]
            else:
                if host_order is None:
                    host_order = _host(order)
                sub[k] = np.asarray(v)[host_order[lo:hi]]
        sub["elec_id"] = sorted_eid[lo:hi] - first
        sub["Ne"] = last - first
        yield first, last - first, sub
        first = last


def _count_events_and_path(ids, events, lengths_ang, n, kinds):
    counts = np.zeros((n, kinds), dtype=np.float64)
    path_um = np.zeros(n, dtype=np.float64)
    for row in range(ids.size):
        primary = int(ids[row])
        event = int(events[row])
        if primary < 0 or primary >= n or event < 0 or event >= kinds:
            raise ValueError("invalid primary ids or event kinds")
        length_um = np.float64(lengths_ang[row]) / 1e4
        if not np.isfinite(length_um):
            raise ValueError("invalid primary ids, scores or incident population")
        counts[primary, event] += 1.0
        path_um[primary] += length_um
    return counts, path_um


@cache
def _block_tally_kernel():
    from numba import njit

    return njit(_count_events_and_path)


_PATH_SUM_SOURCE = r"""
extern "C" __global__ void path_sum(
    const long long* order, const long long* starts, const {real}* length_ang,
    double* path_um, const long long n)
{{
    long long primary = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (primary >= n) return;
    double total = path_um[primary];  // zero, or the earlier flushes' sum
    for (long long j = starts[primary]; j < starts[primary + 1]; ++j) {{
        total += (double)length_ang[order[j]] / 1e4;
    }}
    path_um[primary] = total;
}}
"""


@cache
def _path_sum_kernel(real):
    import cupy as cp

    return cp.RawKernel(_PATH_SUM_SOURCE.format(real=real), "path_sum")


def _device_block_tally(ids, events, lengths_ang, n, kinds, totals=None):
    """Device twin of :func:`_count_events_and_path`, equal bit for bit; device arrays.

    Counts are exact integers. Each primary's path is summed by one thread
    over its rows in original order (a stable sort keeps that order), with
    the same FP64 widening and division as the host loop. ``totals`` (the
    ``(counts, path_um)`` of earlier row-sink flushes, #1998) is updated in
    place: counts add exactly and each path sum continues from its total, so
    a primary's rows split over in-order flushes sum as one block would.
    """
    import cupy as cp

    real = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}[lengths_ang.dtype]
    if bool(((ids < 0) | (ids >= n) | (events < 0) | (events >= kinds)).any()) or not bool(
        cp.isfinite(lengths_ang).all()
    ):
        raise ValueError("invalid primary ids or event kinds")
    keys = ids.astype(cp.int64)
    flat = keys * kinds + events.astype(cp.int64)
    counts = cp.bincount(flat, minlength=n * kinds).astype(cp.float64).reshape(n, kinds)
    order = cp.argsort(keys)  # stable
    starts = cp.searchsorted(keys[order], cp.arange(n + 1, dtype=cp.int64))
    if totals is None:
        totals = cp.zeros((n, kinds), dtype=cp.float64), cp.zeros(n, dtype=cp.float64)
    cumulative, path_um = totals
    cumulative += counts
    lengths = cp.ascontiguousarray(lengths_ang)
    threads = 128
    _path_sum_kernel(real)(
        ((n + threads - 1) // threads,),
        (threads,),
        (order.astype(cp.int64), starts.astype(cp.int64), lengths, path_um, cp.int64(n)),
    )
    return cumulative, path_um


def _event_rows(events, code):
    """Host indices of rows ending in ``code``, in row order."""
    if _is_device(events):
        import cupy as cp

        # CuPy refuses IntEnum operands; the plain code compares identically.
        return cp.flatnonzero(events == int(code)).get()
    return np.flatnonzero(events == code)


def _check_rows(ids, ev, lengths, n):
    if n < 1 or ids.ndim != 1 or ev.shape != ids.shape or lengths.shape != ids.shape:
        raise ValueError("invalid primary ids, scores or incident population")


def block_rows(r):
    """Host copies of the few rows :func:`scores_from_tallies` reads besides the tallies.

    Exit rows (primary, FP32 exit energy, exit direction cosine) per exit
    face and photon rows (primary, FP64 energy) at or above the lowest band,
    each in row order. Concatenating these over in-order row-sink flushes
    keeps every primary's rows in order, so the scores stay bitwise.
    """
    from pyrite.montecarlo.transport.events import SegmentEvent as EventKind

    ids, ev = r["electron_id"], r["event_kind"]
    out = {}
    for code in (EventKind.EXIT_BOTTOM, EventKind.EXIT_TOP):
        rows = _event_rows(ev, code)
        out[code] = (
            _host_rows(ids, rows),
            _host_rows(r["E_end_keV"], rows),
            _host_rows(r["v_hat"], rows)[:, 2],
        )
    k, photon = _photon_rows(r["hard_radiative_k_eV"], BANDS[0][1])
    out["photon"] = (_host_rows(ids, photon), k)
    return out


def concat_block_rows(parts):
    """One :func:`block_rows` record from several flushes', in flush order."""
    return {
        key: tuple(np.concatenate([p[key][i] for p in parts]) for i in range(len(parts[0][key])))
        for key in parts[0]
    }


def block_scores(r, n, e0_keV):
    """Count events and sum track lengths together in original row order."""
    from pyrite.montecarlo.transport.events import SegmentEvent as EventKind

    # A device-resident block tallies on the device and copies back only
    # per-primary results and the selected exit and photon rows.
    ids, ev, lengths = (
        v if _is_device(v) else np.asarray(v)
        for v in (r["electron_id"], r["event_kind"], r["L_ang"])
    )
    _check_rows(ids, ev, lengths, n)
    if _is_device(ids):
        counts, path_um = _device_block_tally(ids, ev, lengths, n, max(EventKind) + 1)
        counts, path_um = counts.get(), path_um.get()
    else:
        counts, path_um = _block_tally_kernel()(ids, ev, lengths, n, max(EventKind) + 1)
    return scores_from_tallies(counts, path_um, block_rows(r), n, e0_keV)


def scores_from_tallies(counts, path_um, rows, n, e0_keV):
    """Per-primary block scores from event counts, path sums and :func:`block_rows`."""
    from pyrite.montecarlo.transport.events import SegmentEvent as EventKind
    from pyrite.perf.precision import grouped_scores

    out = {
        name: counts[:, code]
        for name, code in [
            ("backscattered", EventKind.EXIT_TOP),
            ("transmitted", EventKind.EXIT_BOTTOM),
            ("side_exited", EventKind.EXIT_SIDE),
            ("stopped", EventKind.CUTOFF),
        ]
    }
    terminal = out["backscattered"] + out["transmitted"] + out["side_exited"] + out["stopped"]
    if not np.all(terminal == 1.0):
        raise RuntimeError("every primary needs exactly one terminal row")
    exit_ids, exit_energy, _mu = rows[EventKind.EXIT_BOTTOM]
    out["transmitted_energy_keV"] = grouped_scores(exit_ids, exit_energy, n)
    k_ids, k = rows["photon"]
    for name, lo, hi in BANDS:
        m = (k >= lo) & (k < hi)
        out[name] = grouped_scores(k_ids[m], np.ones(m.sum()), n)
    m = k >= 1e4
    out["photon_keV_ge10keV"] = grouped_scores(k_ids[m], k[m] / 1e3, n)
    out["path_um"] = path_um
    out["rows"] = counts.sum(axis=1)
    for name, code in [
        ("rows_elastic", EventKind.ELASTIC),
        ("rows_substep", EventKind.SUBSTEP),
        ("rows_hard_radiative", EventKind.HARD_RADIATIVE),
        ("rows_hard_inelastic", EventKind.HARD_INELASTIC),
        ("rows_soft_hinge", EventKind.SOFT_HINGE),
        ("rows_delta", EventKind.DELTA),
    ]:
        out[name] = counts[:, code]
    out |= exit_distribution_scores(rows, n, e0_keV)
    return out


def _photon_rows(k_eV, low_eV):
    """FP64 photon energies ``>= low_eV`` and their row indices, in row order.

    Widening precedes the comparison on either layout, so a device block
    selects exactly the rows the host comparison does.
    """
    if _is_device(k_eV):
        import cupy as cp

        k_all = k_eV.astype(cp.float64)
        photon = cp.flatnonzero(k_all >= low_eV)
        return k_all[photon].get(), photon.get()
    k_all = np.asarray(k_eV, dtype=np.float64)
    photon = np.flatnonzero(k_all >= low_eV)
    return k_all[photon], photon


def exit_distribution_scores(rows, n, e0_keV):
    """Per-primary exit-distribution indicators (#894): cosine and energy-fraction bins.

    Exit energy is binned as a fraction of the beam energy, so every scene shares
    the bin definitions. Cosine edges follow the #838 equivalence study; a
    backscattered electron's cosine is taken against the outward normal.
    ``rows`` is a :func:`block_rows` record.
    """
    import numpy as np

    from pyrite.montecarlo.transport.events import SegmentEvent as EventKind
    from pyrite.perf.precision import grouped_scores

    out = {}
    for prefix, code, sign in [
        ("transmitted", EventKind.EXIT_BOTTOM, 1.0),
        ("backscattered", EventKind.EXIT_TOP, -1.0),
    ]:
        sub, energy_keV, mu_z = rows[code]
        mu = sign * mu_z.astype(np.float64)
        energy = energy_keV.astype(np.float64) / float(e0_keV)
        for index, (low, high) in enumerate(pairwise(COSINE_EDGES)):
            sel = (mu >= low) & (mu < high)
            out[f"{prefix}_mu_bin_{index}"] = grouped_scores(sub[sel], np.ones(sel.sum()), n)
        for index, (low, high) in enumerate(pairwise(ENERGY_FRACTION_EDGES)):
            sel = (energy >= low) & (energy < high)
            out[f"{prefix}_energy_bin_{index}"] = grouped_scores(sub[sel], np.ones(sel.sum()), n)
    return out


class FlushedBlock:
    """Row sink that scores one device-resident block flush by flush (#1998).

    Each flush tallies events and continues the path sums on the device,
    keeps its exit and photon rows (:func:`block_rows`) and adds the
    continuous cone scores of its rows. Transport flushes in order per
    primary, so :meth:`finish` returns :func:`block_scores` bit for bit; the
    cone sums regroup by flush and agree to rounding. ``seconds`` is the
    synchronized wall time spent in the sink.
    """

    def __init__(self, n, e0_keV, cone_scorer=None, sync=lambda: None):
        self.n, self.e0_keV, self.cone_scorer, self.sync = n, e0_keV, cone_scorer, sync
        self.totals, self.parts, self.cone = None, [], None
        self.rows = self.flushes = 0
        self.seconds = 0.0

    def __call__(self, r):
        from pyrite.montecarlo.transport.events import SegmentEvent as EventKind

        self.sync()
        t0 = time.perf_counter()
        ids, ev, lengths = r["electron_id"], r["event_kind"], r["L_ang"]
        _check_rows(ids, ev, lengths, self.n)
        self.totals = _device_block_tally(ids, ev, lengths, self.n, max(EventKind) + 1, self.totals)
        self.parts.append(block_rows(r))
        if self.cone_scorer is not None:
            scores = self.cone_scorer(r, self.n)
            if self.cone is None:
                self.cone = scores
            else:
                for key, value in scores.items():
                    self.cone[key] += value
        self.rows += int(ids.size)
        self.flushes += 1
        self.sync()
        self.seconds += time.perf_counter() - t0

    def finish(self):
        """The block's per-primary scores; a block without flushes has no rows."""
        if not self.parts:
            raise RuntimeError("the row sink received no rows")
        counts, path_um = (a.get() for a in self.totals)
        rows = concat_block_rows(self.parts)
        out = scores_from_tallies(counts, path_um, rows, self.n, self.e0_keV)
        return out | (self.cone or {})


class Messages(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def numerical_bounds(nominal, energy_keV, electron_cutoff_keV=None, radiative_cutoff_eV=None):
    """Invocation-local cutoffs; scoring bands retain their frozen thresholds."""
    bounds = dict(nominal)
    if electron_cutoff_keV is not None:
        bounds["electron_cutoff_keV"] = electron_cutoff_keV
    if radiative_cutoff_eV is not None:
        bounds["hard_photon_cutoff_eV"] = radiative_cutoff_eV
    electron, radiative = bounds["electron_cutoff_keV"], bounds["hard_photon_cutoff_eV"]
    if not (
        math.isfinite(electron)
        and 0 < electron < energy_keV
        and math.isfinite(radiative)
        and 0 < radiative < energy_keV * 1e3
    ):
        raise ValueError(
            "electron and radiative cutoffs must be finite, positive and below beam energy"
        )
    return bounds


def numerical_moment_policy(level, mode):
    """Frozen L0..L3 diagnostic budgets; no change to the nominal timing arm."""
    if level is None:
        return None
    if level not in range(4) or mode != "table":
        raise ValueError("--moment-level 0..3 requires --radiative-moments table")
    from pyrite.montecarlo.transport.radiative_moments import MomentPolicy

    scale = 2**level
    nominal = MomentPolicy()
    return MomentPolicy(
        rtol=nominal.rtol / scale,
        atol=tuple(value / scale for value in nominal.atol),
        max_nodes=nominal.max_nodes,
        held_out_count=nominal.held_out_count,
    )


def numerical_study(args, bounds, nominal):
    """Exclude new numerical settings from the frozen nominal timing plan."""
    return (
        args.accuracy_only
        or bounds != nominal
        or args.elsepa_level != 0
        or bool(args.elsepa_table)
        or args.sbethe_table is not None
        or args.radiative_moments != "table"
        or args.moment_level is not None
        or args.max_de_frac != 0.05
        or args.mixed_c1 is not None
        or args.inelastic_cutoff_ev is not None
        or args.transport_precision != "mixed"
        or args.transport_core != "cuda"
        or args.cone_order != 8
        or getattr(args, "cone_energy_order", None) is not None
        or getattr(args, "capture_tracks", None) is not None
        or args.cone_rtol != 1e-3
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--histories", type=int)
    parser.add_argument("--population", type=Path, help="frozen spectral primary population")
    parser.add_argument("--population-shard", help="shard ID in --population")
    parser.add_argument("--purpose", help="role of the frozen population")
    parser.add_argument(
        "--block",
        type=int,
        default=0,
        help="histories per block; 0: memory-checked block for direct emission or a streaming point cone, else "
        "block_rows / the scene's rows_per_history, capped at max_block_histories (scenes.json)",
    )
    parser.add_argument(
        "--block-rows", type=int, default=0, help="retained-row budget per block; 0: scenes.json"
    )
    parser.add_argument(
        "--rows-per-round",
        type=int,
        help="fixed physical quantum (default 256, or 1024 then 4096 for large direct 10 MeV passes)",
    )
    parser.add_argument("--device-staging", action="store_true")
    parser.add_argument(
        "--device-segments",
        nargs="?",
        choices=["auto", "on", "off"],
        const="on",
        default="auto",
        help="keep each block's transport rows on the GPU for scoring (#1993); host-only "
        "arms receive a host copy. auto (default): on for CUDA continuous scoring without "
        "capture, forward replay or spectrum grids (#1998); bare flag: on",
    )
    parser.add_argument(
        "--flush-mib",
        type=int,
        default=None,
        help="with device segments and the continuous estimator: score each block's "
        "retained rows whenever they reach this many MiB on the GPU, then continue the "
        f"same electrons (#1998). Default {DEFAULT_FLUSH_MIB} where supported; 0 keeps "
        "whole blocks",
    )
    parser.add_argument(
        "--pool-release",
        choices=["block", "request"],
        default="block",
        help="release cached CuPy pool blocks before each block's scoring, "
        "or only between requests (#1993)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--warmup-histories",
        type=int,
        default=0,
        help="cold warmup request size; 0: --histories, -1: one block",
    )
    parser.add_argument("--max-de-frac", type=float, default=0.05)
    parser.add_argument("--electron-cutoff-kev", type=float, default=None)
    parser.add_argument("--radiative-cutoff-ev", type=float, default=None)
    parser.add_argument("--elsepa-level", type=int, choices=range(4), default=0)
    parser.add_argument("--elsepa-table", type=Path, action="append", default=[])
    parser.add_argument("--sbethe-table", type=Path, default=None)
    parser.add_argument("--radiative-moments", choices=["table", "exact"], default="table")
    parser.add_argument("--moment-level", type=int, choices=range(4), default=None)
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument(
        "--forward-rule", type=Path, help="spectral replay JSON to measure a fresh forward request"
    )
    parser.add_argument(
        "--forward-request", type=Path, help="resolved #1660 C or D request for the chosen scene"
    )
    parser.add_argument("--forward-discrete", action="store_true", help="unit-weight D photons")
    parser.add_argument(
        "--discrete-diagnostics",
        action="store_true",
        help="collect terminal and paired yield moments",
    )
    parser.add_argument(
        "--discrete-add-angle",
        type=float,
        action="append",
        default=[],
        help="additional cone half-angle in degrees, scored on the same primaries",
    )
    parser.add_argument(
        "--discrete-split-draws",
        type=int,
        default=0,
        help="uniform-in-cone directions per sampled photon and cone (0: analog)",
    )
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument(
        "--discrete-retain-all",
        action="store_true",
        help="keep the full electron rows for a sparse-retention timing or parity control",
    )
    retention.add_argument(
        "--completion-angles",
        choices=["auto", "host", "device"],
        default="auto",
        help="where forward discrete scoring samples BremsLib polar angles; auto uses the "
        "device on CuPy backends (#2082)",
    )
    parser.add_argument(
        "--discrete-direct-rows",
        type=int,
        metavar="SLOTS",
        help="emit photon and terminal rows directly with this many slots per active history",
    )
    parser.add_argument(
        "--discrete-tail-rows",
        type=int,
        help="physical row quantum for underfilled direct-emission rounds (#2123)",
    )
    parser.add_argument(
        "--forward-pool",
        choices=["clear", "persistent"],
        default="clear",
        help="CUDA pool retention between forward request blocks",
    )
    parser.add_argument(
        "--forward-score-max-bytes",
        type=int,
        default=512 * 1024**2,
        help="host score storage ceiling for a forward request",
    )
    parser.add_argument(
        "--capture-tracks",
        type=Path,
        default=None,
        help="accuracy-only whole-primary source-cone capture; new directory required",
    )
    parser.add_argument(
        "--capture-only",
        action="store_true",
        help="prepare whole-primary tracks for spectral replay without cone scoring",
    )
    parser.add_argument(
        "--capture-max-bytes",
        type=int,
        default=512 * 1024**2,
        help="total track-payload byte ceiling; exceeding it fails without truncation",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="write checked table provenance without importing CUDA or running histories",
    )
    parser.add_argument("--scratch-mib", type=int, default=4096)
    parser.add_argument("--seg-capacity", type=int, default=16384)
    parser.add_argument(
        "--probe-electrons",
        type=int,
        default=0,
        help="full-history first-batch probe; production default is 1024 (#825)",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="0: scene's")
    parser.add_argument(
        "--estimator",
        choices=["discrete", "continuous"],
        default="discrete",
        help="cone yield from sampled hard photons, or the weighted per-segment estimator",
    )
    parser.add_argument("--cone-mode", choices=["adaptive", "fixed", "point"], default="adaptive")
    parser.add_argument("--cone-order", type=int, default=8)
    parser.add_argument(
        "--cone-energy-order",
        type=int,
        choices=(4, 8, 16, 32),
        default=None,
        help="accuracy-only independent energy order; 2*q nodes per edge-split panel; fixed/point only",
    )
    parser.add_argument("--cone-rtol", type=float, default=1e-3)
    parser.add_argument("--chunk", type=int, default=20000, help="segments per estimator chunk")
    parser.add_argument(
        "--score-rows",
        type=int,
        default=20_000_000,
        help="continuous estimator: max rows per electron group",
    )
    parser.add_argument(
        "--kernel",
        choices=["default", "specialized", "monolithic"],
        default="default",
        help="CUDA transport kernel selection where the build supports it (#827)",
    )
    parser.add_argument(
        "--transport-core",
        choices=["cuda", "per-electron"],
        default="cuda",
        help="exact transport core; per-electron is the CPU core sharing the CUDA core's "
        "per-electron streams (discrete scoring, forward scoring or track capture in FP64)",
    )
    parser.add_argument(
        "--transport-precision",
        choices=["fp64", "mixed"],
        default="mixed",
        help="exact CUDA kernel precision (#838); mixed (the library default since #873) is "
        "FP32 tables/sampling",
    )
    parser.add_argument(
        "--mixed-c1",
        type=float,
        default=None,
        help="run transport_mode='mixed' at this C1 (#894); needs --mixed-c2",
    )
    parser.add_argument("--mixed-c2", type=float, default=None)
    parser.add_argument("--mixed-max-step-um", type=float, default=None)
    parser.add_argument(
        "--inelastic-cutoff-ev",
        type=float,
        default=None,
        help="use shell-soft-hard inelastic transport at this cutoff instead of the "
        "matched-bounds continuous stopping (#894 default-physics family)",
    )
    parser.add_argument(
        "--gpu-telemetry-interval",
        type=float,
        default=0.2,
        help="seconds between NVML/AMD SMI device samples on GPU runs (utilization, power, "
        "clocks, memory) summarized per timed request; 0 disables",
    )
    parser.add_argument(
        "--pool-fraction", type=float, default=0.85, help="CuPy pool limit, fraction of VRAM"
    )
    parser.add_argument(
        "--spectrum-step-ev",
        type=float,
        action="append",
        default=[],
        help="also time the production continuum on this uniform grid step (repeatable; "
        "excluded from the request timings)",
    )
    parser.add_argument(
        "--spectrum-geometric-nodes",
        type=int,
        action="append",
        default=[],
        help="also time the production continuum on the refined geometric grid with this "
        "baseline node count (repeatable; excluded from the request timings)",
    )
    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="skip the untimed PXR/CBS call-profiler request (timing sweeps only)",
    )
    parser.add_argument(
        "--cprofile",
        type=Path,
        default=None,
        help="write a cProfile dump of the warm request (#825 host-phase attribution)",
    )
    parser.add_argument(
        "--tally",
        choices=("source", "absorbing"),
        default="source",
        help="source: cone yield at creation, unit transmission (#821); absorbing: "
        "narrow-beam escaping yield over the #1601 absorbing_cone",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tally == "absorbing" and (args.forward_request or args.forward_rule):
        parser.error(
            "--tally absorbing cannot be combined with --forward-request or --forward-rule"
        )
    initial_rows = 256 if args.rows_per_round is None else args.rows_per_round
    if args.discrete_tail_rows is not None and (
        args.discrete_direct_rows is None
        or not args.discrete_direct_rows <= initial_rows <= args.discrete_tail_rows <= 2**31 - 1
    ):
        parser.error(
            "--discrete-tail-rows requires direct slots <= rows per round <= tail <= int32 max"
        )
    if args.discrete_direct_rows is not None and args.discrete_direct_rows <= 0:
        parser.error("--discrete-direct-rows requires a positive capacity")
    if args.forward_discrete:
        if (
            args.forward_request is None
            or args.forward_rule is not None
            or args.transport_core != "cuda"
            or args.estimator != "discrete"
            or args.capture_tracks is not None
            or args.tables_only
            or args.population is not None
            or args.spectrum_step_ev
            or args.spectrum_geometric_nodes
            or args.discrete_split_draws < 0
            or (args.discrete_direct_rows is not None and args.discrete_split_draws)
            or any(not 0 < angle <= 90 for angle in args.discrete_add_angle)
        ):
            parser.error(
                "--forward-discrete requires a D request and ordinary discrete CUDA transport"
            )
        args.device_segments = "on"
    elif (
        args.discrete_diagnostics
        or args.discrete_add_angle
        or args.discrete_retain_all
        or args.discrete_split_draws
        or args.discrete_direct_rows is not None
    ):
        parser.error("discrete angle and retention controls need --forward-discrete")
    forward_request = None
    if args.forward_request is not None:
        if args.forward_rule is None and not (
            args.capture_only or args.tables_only or args.forward_discrete
        ):
            parser.error("--forward-request needs --forward-rule, --capture-only or --tables-only")
        if any(
            value is not None
            for value in (
                args.electron_cutoff_kev,
                args.radiative_cutoff_ev,
                args.mixed_c1,
                args.mixed_c2,
                args.mixed_max_step_um,
                args.inelastic_cutoff_ev,
            )
        ):
            parser.error("--forward-request supplies its own cutoff and scattering controls")
        forward_request = load_forward_request(args.forward_request, args.scene)
        if args.forward_discrete and forward_request["workload"] != "D":
            parser.error("--forward-discrete needs workload D")
    forward = None
    forward_rule_sha256 = None
    if args.forward_rule is not None:
        if (
            args.capture_tracks is not None
            or args.tables_only
            or args.no_audit
            or args.spectrum_step_ev
            or args.spectrum_geometric_nodes
            or args.transport_precision != "fp64"
            or args.score_rows <= 0
        ):
            parser.error(
                "--forward-rule needs audited FP64 transport and excludes capture and grids"
            )
        request_sha256 = None if forward_request is None else forward_request["request_sha256"]
        forward, forward_rule_sha256 = forward_replay_rule(
            args.forward_rule, request_sha256=request_sha256
        )
    try:
        reducer = frozen_forward_shard(args, forward_request, forward)
    except ValueError as error:
        parser.error(str(error))
    if args.capture_only and (
        args.capture_tracks is None
        or args.spectrum_step_ev
        or args.spectrum_geometric_nodes
        or args.cone_energy_order is not None
    ):
        parser.error("--capture-only needs --capture-tracks and excludes spectral diagnostics")
    if args.capture_tracks is not None and (
        (args.estimator != "continuous" and not args.capture_only)
        or args.tables_only
        or args.no_audit
        or args.capture_max_bytes <= 0
        or args.capture_tracks.exists()
        or args.histories < 2
        or args.score_rows <= 0
    ):
        parser.error(
            "--capture-tracks requires continuous or capture-only mode, "
            "an audit, a new directory and a positive byte ceiling"
        )
    if args.transport_core != "cuda" and (
        args.transport_precision != "fp64"
        or (args.estimator != "discrete" and not args.capture_only and forward is None)
        or args.kernel != "default"
        or (args.capture_tracks is not None and not args.capture_only)
        or args.spectrum_geometric_nodes
        or args.spectrum_step_ev
    ):
        parser.error(
            "--transport-core per-electron supports discrete or forward FP64 scoring or capture, "
            "without CUDA kernels or spectrum grids"
        )
    try:
        args.device_segments, args.flush_mib = resolve_device_rows(args)
    except ValueError as error:
        parser.error(str(error))
    if args.tally == "absorbing" and (
        args.estimator != "continuous"
        or args.cone_mode == "point"
        or args.spectrum_geometric_nodes
        or args.spectrum_step_ev
    ):
        parser.error(
            "--tally absorbing needs the continuous estimator with adaptive or fixed cone "
            "quadrature and no unit-transmission spectrum grids"
        )
    if args.cone_energy_order is not None and (
        args.estimator != "continuous" or args.cone_mode == "adaptive" or args.tables_only
    ):
        parser.error(
            "--cone-energy-order requires continuous fixed/point scoring, without --tables-only"
        )
    moment_policy = numerical_moment_policy(args.moment_level, args.radiative_moments)
    from dataclasses import asdict

    moment_policy_record = None if moment_policy is None else asdict(moment_policy)
    spec = json.loads((HERE / "scenes.json").read_text())
    # #1013 precision-only anchors are run here but are not Geant4 benchmark scenes.
    scenes = spec["scenes"] + spec.get("precision_scenes", [])
    if forward_request is None:
        scene = next(s for s in scenes if s["id"] == args.scene)
        mat = spec["materials"][scene["material"]]
        comp = [(scene["material"], mat["number_density_ang3"])]
    else:
        scene, comp = forward_scene_inputs(forward_request, scenes)
        mat = spec["materials"][scene["material"]]
        physics = forward_request["physics"]
        pyrite = forward_request["engines"]["pyrite"]
        args.electron_cutoff_kev = physics["electron_tracking_cutoff_keV"]
        args.radiative_cutoff_ev = pyrite["hard_soft_separator_keV"] * 1e3
        args.max_de_frac = pyrite["max_fractional_energy_loss_per_step"]
        if forward_request["arm"] == "mixed-msc":
            elastic = forward_request["elastic"]
            args.mixed_c1 = elastic["pyrite_mixed_c1"]
            args.mixed_c2 = elastic["pyrite_mixed_c2"]
            args.mixed_max_step_um = elastic["pyrite_mixed_max_step_um"]
    bounds = numerical_bounds(
        spec["bounds"], scene["energy_keV"], args.electron_cutoff_kev, args.radiative_cutoff_ev
    )
    if forward_request is not None:
        bounds["width_mm"] = forward_request["geometry"]["width_x_mm"]
        if forward is not None:
            forward.update(
                bin_edges_eV=[1e3 * edge for edge in forward_request["fine_edges_keV"]],
                score_floor_eV=1e3 * forward_request["score_floor_keV"],
                half_angle_deg=forward_request["acceptance"]["half_angle_deg"],
                workload=forward_request["workload"] if reducer is None else forward["workload"],
            )
            try:
                check_forward_stages(forward)
            except ValueError as error:
                parser.error(f"--forward-rule cannot score this request: {error}")
    args.block = resolve_block(args, scene, spec, forward_request)
    args.rows_per_round, args.discrete_tail_rows = resolve_rounds(args, scene)
    args.block_rows = args.block_rows or spec["block_rows"]
    args.max_steps = args.max_steps or scene["max_steps"]
    if forward is not None:
        edges = forward["bin_edges_eV"]
        max_histories = max(args.histories, args.warmup_histories)
        max_block = min(args.block, max_histories)
        if edges[-1] != 1e3 * scene["energy_keV"]:
            parser.error("forward replay bins must end at this scene's incident energy")
        bins = len(edges) - 1
        score_bytes = 32 * (max_histories + 3 * max_block) * bins
        if reducer is not None:
            from pyrite.perf._spectral_primary import TOP

            exact = len(reducer.population["exact"])
            width = exact + len(reducer.population["fine"]) * bins
            score_bytes = 32 * max_block * bins + 8 * (
                (8 * max_block + 8 * TOP + 16) * width + 6 * exact**2
            )
        if score_bytes > args.forward_score_max_bytes:
            parser.error("forward request score storage exceeds byte ceiling")
        backend = "cuda" if args.transport_core == "cuda" else "cpu"
        if os.environ.get("PYRITE_MC_BACKEND") != backend or os.environ.get("PYRITE_FP64") != "1":
            parser.error(f"forward timing needs PYRITE_MC_BACKEND={backend} and PYRITE_FP64=1")
        if backend == "cpu" and args.forward_pool != "clear":
            parser.error("forward pool retention applies only to CUDA")

    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
    from pyrite.xsgen.sbethe.catalog import resolve_composition_table

    entries = resolve_layer_tables(comp)
    stopping = resolve_composition_table(mat["catalog_key"], comp)
    brem = load_bremsstrahlung_tables([scene["material"]])
    from pyrite.perf._benchmark_tables import (
        benchmark_table_audit,
        select_elastic_tables,
        select_stopping_table,
    )

    discrete = None
    if args.forward_discrete:
        from discrete_forward import DiagnosticForward, DiscreteForward

        scorer = DiagnosticForward if args.discrete_diagnostics else DiscreteForward
        discrete = scorer(
            forward_request,
            args.discrete_add_angle,
            comp,
            brem,
            args.discrete_split_draws,
            angles=None if args.completion_angles == "auto" else args.completion_angles,
        )

    entries = select_elastic_tables(entries, args.elsepa_level, args.elsepa_table)
    stopping = select_stopping_table(stopping, args.sbethe_table)
    table_audit = benchmark_table_audit(
        entries, stopping, brem, bounds["electron_cutoff_keV"], float(scene["energy_keV"])
    )
    if args.tables_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                dict(
                    schema="pyrite.benchmark-table-audit.v1",
                    purpose="accuracy-only",
                    scene=scene,
                    bounds=bounds,
                    **({"forward_request": forward_request} if forward_request is not None else {}),
                    tables=table_audit,
                    moment_policy=moment_policy_record,
                    numerical_gate="unmeasured",
                ),
                indent=1,
                allow_nan=False,
            )
            + "\n"
        )
        return

    cp = None
    if args.transport_core == "cuda":
        import cupy as cp

    @cache
    def device_name():
        if cp is not None:
            return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        models = [
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ]
        return f"cpu {models[0] if models else 'unknown'}; {os.cpu_count()} logical"

    provenance = None
    if forward is not None and "PYRITE_SPECTRAL_RUNTIME_SHA256" in os.environ:
        from benchmark_pilot import hardware_evidence, spectral_runtime_provenance

        provenance = spectral_runtime_provenance()
        if cp is not None:
            hardware = hardware_evidence(
                dict(
                    hardware=os.environ["PYRITE_SPECTRAL_GPU_CLASS"],
                    resources=dict(cpus=provenance["affinity_threads"]),
                )
            )
            provenance["gpu"] = {k: v for k, v in hardware["gpu"].items() if k != "visible"}

    def sync():
        if cp is not None:
            cp.cuda.Device().synchronize()

    if discrete is not None:
        discrete.sync = sync  # synchronized scoring phases (#2082)

    def free(*, request=False):
        # "block" keeps the historical release before every block's scoring;
        # "request" keeps the cache warm across blocks and releases between requests.
        if pool is None or (args.pool_release == "request") != request:
            return
        if forward is None or args.forward_pool == "clear":
            pool.free_all_blocks()

    # WSL2/WDDM pages device memory to host instead of failing an allocation
    # past physical VRAM, which silently slows scoring several-fold. Keep the
    # pool below VRAM so CuPy recycles its cache first.
    if args.kernel != "default":
        from pyrite.montecarlo.transport import _jit_launch

        if not hasattr(_jit_launch, "_SPECIALIZE_TRANSPORT_KERNEL"):
            raise RuntimeError("--kernel needs a build with per-configuration kernels (#827)")
        _jit_launch._SPECIALIZE_TRANSPORT_KERNEL = args.kernel == "specialized"
    pool = vram = None
    if cp is not None:
        pool = cp.get_default_memory_pool()
        pool.set_limit(fraction=args.pool_fraction)
        vram = DevicePeakSampler(cp)
    gpu = None
    if cp is not None and args.gpu_telemetry_interval > 0:
        gpu = GpuTelemetry(cp, args.output.with_suffix(".gpu.ndjson"), args.gpu_telemetry_interval)
    idle = contextlib.nullcontext
    import numpy as np

    from pyrite._util.hashing import file_sha256
    from pyrite.montecarlo.transport import TransportLUTConfig
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
    from pyrite.montecarlo.transport.batching import (
        DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG,
        PerElectronTransportConfig,
    )
    from pyrite.perf.precision import primary_moments

    rounds = {}

    def on_round(info):
        if info.get("phase") == "round":
            rounds["launches"] += 1
            rounds["launched_rows"] += int(info.get("rows", 0))
            rounds["peak_row_scratch_bytes"] = max(
                rounds["peak_row_scratch_bytes"], info["scratch_bytes"]
            )
        elif info.get("phase") == "assembly":
            rounds["assembly"].append(dict(info))

    default = DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
    from pyrite.montecarlo.transport.continuation import TransportContinuationConfig

    config = PerElectronTransportConfig(
        seg_capacity=args.seg_capacity,
        scratch_budget_bytes=args.scratch_mib * 1024**2,
        probe_electrons=args.probe_electrons,
        max_batch=default.max_batch,
        schedule=default.schedule or "auto",
        continuation=TransportContinuationConfig(
            rows_per_round=args.rows_per_round,
            device_staging=args.device_staging,
            on_round=on_round,
            _photon_score_floor_eV=(
                discrete.floor_eV if discrete is not None and not args.discrete_retain_all else None
            ),
            _photon_rows_per_history=args.discrete_direct_rows,
            _photon_tail_rows=args.discrete_tail_rows,
        ),
    )
    log = Messages()
    for name in ("pyrite.montecarlo.transport.continuation",):
        logging.getLogger(name).addHandler(log)
        logging.getLogger(name).setLevel(logging.INFO)
    kwargs = dict(
        E0_keV=float(scene["energy_keV"]),
        composition=comp,
        thickness_ang=scene["thickness_um"] * 1e4,
        crystal_width_mm=bounds["width_mm"],
        crystal_height_mm=bounds["width_mm"],
        beam_dir=np.array([0.0, 0.0, 1.0]),
        E_cut_keV=float(bounds["electron_cutoff_keV"]),
        energy_model="midpoint",
        max_dE_frac=args.max_de_frac,
        max_steps=args.max_steps,
        elastic_model="elsepa",
        elastic_tables=[[dict(e.arrays) for e in entries]],
        stopping_tables=[stopping.arrays()],
        atomic_electron_deflection="kawrakow",
        straggling=False,
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=float(bounds["hard_photon_cutoff_eV"]),
        bremslib_tables=brem,
        radiative_moments=args.radiative_moments,
        _radiative_moment_policy=moment_policy,
        transport_core=args.transport_core,
        transport_precision=args.transport_precision,
        per_electron_config=config,
        # ELSEPA bypasses the LUT anyway; explicit so `auto` cannot fall back on it.
        transport_lut_config=TransportLUTConfig(enabled=False),
        keep_segments_on_device=args.device_segments,
        _complete_hard_photons=discrete is None,
    )
    if (args.mixed_c1 is None) != (args.mixed_c2 is None):
        parser.error("--mixed-c1 and --mixed-c2 go together")
    if args.mixed_c1 is not None:
        from pyrite._mixed_elastic_policy import MixedElasticParameters

        kwargs["mixed_elastic"] = MixedElasticParameters(
            args.mixed_c1, args.mixed_c2, args.mixed_max_step_um
        )
    if args.inelastic_cutoff_ev is not None:
        kwargs |= dict(
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=args.inelastic_cutoff_ev,
            inelastic_materials=[SHELL_MATERIALS[scene["material"]]],
        )
    from pyrite.perf.detector_scoring import absorption_edges_keV

    cone = (
        json.loads((HERE / "absorbing-cone.json").read_text())
        if args.tally == "absorbing"
        else spec["cone"]
    )
    if forward_request is not None:
        cone = dict(center_deg=0.0, half_angle_deg=forward_request["acceptance"]["half_angle_deg"])
    ctx = dict(
        tally=args.tally,
        mode=args.cone_mode,
        order=args.cone_order,
        energy_order=args.cone_energy_order,
        rtol=args.cone_rtol,
        chunk=args.chunk,
        composition=comp,
        energy_keV=float(scene["energy_keV"]),
        thickness_ang=scene["thickness_um"] * 1e4,
        cutoff_eV=float(bounds["hard_photon_cutoff_eV"]),
        brem=brem,
        edges=absorption_edges_keV(comp),
        orders=[],
    )
    tables_s = time.perf_counter() - START

    last_grids = {}
    grid_nodes = spectrum_grids(args, mat, comp, float(scene["energy_keV"]))

    def cone_block(r, n):
        """Continuous cone scores of a block's (or flush's) rows, per primary."""
        parts = [
            (first, continuous_cone_scores(sub, count, cone, ctx))
            for first, count, sub in electron_groups(r, n, args.score_rows)
        ]
        out = {}
        for key in parts[0][1]:
            v = np.empty(n)
            for first, part in parts:
                v[first : first + part[key].size] = part[key]
            out[key] = v
        return out

    def flushed_block(n):
        """A block's row sink and transport arguments; ``(None, kwargs)`` without one."""
        if not args.flush_mib:
            return None, kwargs
        sink = FlushedBlock(n, kwargs["E0_keV"], cone_block, sync)
        cont = replace(
            config.continuation, staging_budget_bytes=args.flush_mib * 1024**2, _row_sink=sink
        )
        # Photon directions are drawn in whole-block row order; no score here reads them.
        block_kwargs = kwargs | dict(
            per_electron_config=replace(config, continuation=cont), _complete_hard_photons=False
        )
        return sink, block_kwargs

    def request(seed, histories, capture=None, *, primary=None):
        # Optional study instrumentation supplied by a runpy caller (#895).
        # The ordinary benchmark creates no events or timing proxies.
        kernel_events = globals().get("STUDY_KERNEL_EVENTS")
        if kernel_events is not None:
            kernel_events.clear()
        scores = {}
        moment_identities = {}
        retained = 0
        rounds.update(launched_rows=0, launches=0, assembly=[], peak_row_scratch_bytes=0)
        flushes = []
        log.messages.clear()
        free(request=True)
        sync()
        t0 = time.perf_counter()
        if discrete is not None:
            discrete.start(seed)
        transport_s = scoring_s = 0.0
        grids = {label: dict(seconds=0.0, density_sum=None, chunks=set()) for label in grid_nodes}
        for offset, n in balanced_blocks(histories, args.block):
            sink, block_kwargs = flushed_block(n)
            t1 = time.perf_counter()
            r = simulate_trajectories(**block_kwargs, Ne=n, seed=seed, _electron_start=offset)
            sync()
            # Flush scoring runs inside the transport call; book it as scoring.
            sink_s = 0.0 if sink is None else sink.seconds
            transport_s += time.perf_counter() - t1 - sink_s
            if moment_policy is not None:
                identity = r["radiative"]
                moment_identities[identity["moment_table_sha256"]] = {
                    key: value for key, value in identity.items() if key.startswith("moment_")
                }
            retained += int(r["event_kind"].size) if sink is None else sink.rows
            t2 = time.perf_counter() - sink_s
            free()
            if sink is not None:
                block = sink.finish()
                flushes.append(sink.flushes)
            elif reducer is not None or discrete is not None:
                block = {}
            else:
                block = block_scores(r, n, kwargs["E0_keV"])
            if capture is not None:
                for first, count, sub in electron_groups(host_segments(r), n, args.score_rows):
                    capture.append(sub, offset + first, count)
            if forward is not None:
                block.update(
                    forward_block_scores(host_segments(r), n, ctx, forward, args.score_rows)
                )
            elif not args.capture_only and args.estimator == "continuous":
                if sink is None:  # a row sink scored the cone flush by flush
                    block |= cone_block(r, n)
            elif discrete is not None:
                discrete.block(r, offset, n)
            elif not args.capture_only:
                block |= discrete_cone_scores(host_segments(r), n, cone)
            sync()
            scoring_s += time.perf_counter() - t2
            for label, g in grids.items():
                free()
                t3 = time.perf_counter()
                density, chunk = grid_spectrum(r, grid_nodes[label], cone, ctx)
                sync()
                g["seconds"] += time.perf_counter() - t3
                weighted = n * density
                g["density_sum"] = (
                    weighted if g["density_sum"] is None else g["density_sum"] + weighted
                )
                g["chunks"].add(int(chunk))
            if primary is not None:
                primary.append(offset, n, block)
            if reducer is None:
                for key, v in block.items():
                    if key not in scores:
                        scores[key] = np.empty((histories, *v.shape[1:]), dtype=np.float64)
                    scores[key][offset : offset + n] = v
            del r
        sync()
        grid_s = sum(g["seconds"] for g in grids.values())
        # The grid diagnostic stays outside the arm's request time.
        wall = time.perf_counter() - t0 - grid_s
        work = dict(
            rounds,
            retained_rows=retained,
            flushes_per_block=flushes,
            scoring_s=scoring_s,
            schedule=sorted({m for m in log.messages if "schedule" in m}),
        )
        if moment_policy is not None:
            work["radiative_moment_tables"] = list(moment_identities.values())
        if kernel_events is not None:
            work.update(kernel_events.summary())
        if grids:
            work["grid_spectra"] = {
                label: grid_summary(g, grid_nodes[label], histories, cone)
                for label, g in grids.items()
            }
            last_grids.clear()
            for label, g in grids.items():
                last_grids[f"density_{label}"] = g["density_sum"] / histories
                last_grids[f"nodes_{label}"] = grid_nodes[label]
        return scores, wall, transport_s, work

    request = _band_request(request)

    from pyrite.perf._spectral_primary import (
        PYRITE_AUDIT_MAX,
        PYRITE_AUDIT_SEED_OFFSET,
        WARMUP_SEED_OFFSET,
    )

    warmup = args.warmup_histories or args.histories
    if warmup < 0:
        warmup = min(args.histories, args.block)
    with gpu.window("cold_request") if gpu else idle():
        cold_scores, cold_s, cold_transport_s, cold_work = request(
            args.seed + WARMUP_SEED_OFFSET, warmup
        )
    del cold_scores
    # Untimed audit request: fail on any PXR/CBS or line-scorer computation.
    calls = set()

    def audit(frame, event, _arg):
        if event == "call":
            module = frame.f_globals.get("__name__", "") or ""
            if forbidden(module, frame.f_code.co_name):
                calls.add(f"{module}.{frame.f_code.co_name}")

    if not args.no_audit:
        sys.setprofile(audit)
        try:
            request(args.seed + PYRITE_AUDIT_SEED_OFFSET, min(args.histories, PYRITE_AUDIT_MAX))
        finally:
            sys.setprofile(None)
    if calls:
        raise RuntimeError(f"PXR/CBS or line computation executed: {sorted(calls)}")
    capture = None
    if args.capture_tracks is not None:
        from pyrite.perf._track_capture import TrackCapture, source_fingerprint

        capture = TrackCapture(
            args.capture_tracks,
            args.histories,
            dict(
                scene=scene,
                bounds=bounds,
                **({"forward_request": forward_request} if forward_request is not None else {}),
                table_audit=table_audit,
                cone=cone,
                context={k: v for k, v in ctx.items() if k not in ("brem", "orders")},
                seed=args.seed,
                transport_arguments={
                    k: kwargs[k]
                    for k in (
                        "E0_keV",
                        "composition",
                        "thickness_ang",
                        "crystal_width_mm",
                        "crystal_height_mm",
                        "beam_dir",
                        "E_cut_keV",
                        "energy_model",
                        "max_dE_frac",
                        "max_steps",
                        "elastic_model",
                        "atomic_electron_deflection",
                        "straggling",
                        "radiative_model",
                        "radiative_cutoff_eV",
                        "radiative_moments",
                        "transport_core",
                        "transport_precision",
                        "inelastic_model",
                        "inelastic_cutoff_eV",
                        "inelastic_materials",
                    )
                    if k in kwargs
                },
                primary_rng_mapping="seed plus global _electron_start; scorer replay only",
                transport_precision=args.transport_precision,
                transport_algorithm=("ss" if args.mixed_c1 is None else "mixed"),
                transport_controls=dict(
                    kernel=args.kernel,
                    max_dE_frac=args.max_de_frac,
                    mixed_c1=args.mixed_c1,
                    mixed_c2=args.mixed_c2,
                    mixed_max_step_um=args.mixed_max_step_um,
                    radiative_moments=args.radiative_moments,
                    moment_policy=moment_policy_record,
                ),
                pyrite_python_source_sha256=source_fingerprint(),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                pxr_cbs_audit="passed on separate audit request; no_audit=false",
            ),
            args.capture_max_bytes,
        )
    profiler = None
    if args.cprofile is not None:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
    with gpu.window("warm_request") if gpu else idle():
        scores, warm_s, warm_transport_s, work = request(
            args.seed, args.histories, capture=capture, primary=reducer
        )
    if profiler is not None:
        profiler.disable()
        args.cprofile.parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(args.cprofile)
    # Only continuation rounds report rows; an auto full-history tail pass
    # (Ne below the continuation minimum) retains rows no round launched.
    # A replay launches more rows than are retained, so the bound still holds.
    full_tail = any("full-history" in m for m in work["schedule"])
    launched, retained = work["launched_rows"], work["retained_rows"]
    sparse = discrete is not None and not args.discrete_retain_all
    expected_rows = (
        launched >= retained
        if sparse
        else launched <= retained and (full_tail or launched == retained)
    )
    if work["launches"] and not expected_rows:
        raise RuntimeError(f"replayed rows detected: {work}")
    capture_record = None if capture is None else capture.finish()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    npz = args.output.with_suffix(".npz")
    if reducer is None and discrete is None:
        np.savez_compressed(npz, **scores)
    if last_grids:
        np.savez_compressed(args.output.with_suffix(".grid.npz"), **last_grids)
    record = dict(
        schema="pyrite.geant4-performance.sample.v1",
        engine="pyrite-cuda" if cp is not None else "pyrite-cpu",
        estimator=args.estimator,
        tally=args.tally,
        cone=cone,
        cone_scoring=dict(
            mode=args.cone_mode if args.estimator == "continuous" else "sampled-photons",
            order=args.cone_order,
            energy_order=args.cone_energy_order,
            rtol=args.cone_rtol,
            chunk=args.chunk,
            adaptive_orders=ctx["orders"],
            **(
                {"band_scoring_model": CONE_BAND_SCORING_MODEL} if "cone_band_tiles" in work else {}
            ),
        ),
        audit=dict(
            forbidden="pyrite.montecarlo.spectrum.{cxr,lines} computations",
            calls=[],
            skipped=bool(args.no_audit),
        ),
        scene=scene,
        bounds=bounds,
        table_audit=table_audit,
        histories=args.histories,
        warmup_histories=warmup,
        block=args.block,
        block_rows=args.block_rows,
        seed=args.seed,
        controls=dict(
            max_dE_frac=args.max_de_frac,
            electron_cutoff_keV=bounds["electron_cutoff_keV"],
            radiative_cutoff_eV=bounds["hard_photon_cutoff_eV"],
            elsepa_level=args.elsepa_level,
            scratch_mib=args.scratch_mib,
            seg_capacity=args.seg_capacity,
            probe_electrons=args.probe_electrons,
            max_steps=args.max_steps,
            schedule=config.schedule,
            rows_per_round=args.rows_per_round,
            device_staging=args.device_staging,
            device_segments=args.device_segments,
            flush_mib=args.flush_mib,
            pool_release=args.pool_release,
            radiative_moments=args.radiative_moments,
            moment_level=args.moment_level,
            moment_policy=moment_policy_record,
            pool_fraction=args.pool_fraction,
            score_rows=args.score_rows,
            kernel=args.kernel,
            transport_core=args.transport_core,
            transport_precision=args.transport_precision,
            mixed_c1=args.mixed_c1,
            mixed_c2=args.mixed_c2,
            mixed_max_step_um=args.mixed_max_step_um,
            inelastic_cutoff_eV=args.inelastic_cutoff_ev,
            kernel_threads=config.kernel_threads,
            spectrum_step_eV=args.spectrum_step_ev,
            spectrum_geometric_nodes=args.spectrum_geometric_nodes,
        ),
        timings_s=dict(
            imports_and_tables=tables_s,
            cold_request=cold_s,
            cold_transport=cold_transport_s,
            warm_request=warm_s,
            warm_transport=warm_transport_s,
            process_total=time.perf_counter() - START,
        ),
        work=dict(cold=cold_work, warm=work),
        tables=dict(
            sbethe=stopping.key,
            sbethe_digest=stopping.digest,
            bremslib=brem[scene["material"]].key,
            elsepa=[t.key for e in entries for t in e.tables],
        ),
        device=device_name(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        vram_telemetry=None if vram is None else vram.finish(),
        gpu_telemetry=None if gpu is None else gpu.finish(),
        environment={
            k: os.environ.get(k) for k in ("PYRITE_MC_BACKEND", "PYRITE_MC_TRANSPORT_SCHEDULE")
        },
        observables={
            k: primary_moments(v)
            if v.ndim == 1
            else {
                "total": primary_moments(v.sum(axis=1)),
                "bins": [primary_moments(column) for column in v.T],
            }
            for k, v in scores.items()
        },
    )
    if numerical_study(args, bounds, spec["bounds"]):
        record["purpose"] = "accuracy-only"
    if capture_record is not None:
        record["track_capture"] = dict(manifest_sha256=capture_record["manifest_sha256"])
    if args.capture_only:
        record.update(
            schema="pyrite.geant4-performance.capture-sample.v1",
            estimator="capture-only",
            cone_scoring=None,
            timing_comparison_eligible=False,
        )
    if forward is not None:
        if provenance is not None:
            record["runtime_provenance"] = provenance
        record.update(
            schema="pyrite.geant4-performance.forward-sample.v1",
            estimator="forward-continuous",
            purpose="forward-timing",
            cone=dict(center_deg=0.0, half_angle_deg=forward["half_angle_deg"]),
            cone_scoring=forward,
            forward_pool=args.forward_pool,
            forward_rule_sha256=forward_rule_sha256,
            timing_comparison_eligible=False,
        )
    if forward_request is not None:
        record["forward_request"] = forward_request
    if discrete is not None:
        if discrete.n != args.histories:
            raise RuntimeError("discrete score population did not match the transport")
        if args.discrete_diagnostics:
            record["timing_comparison_eligible"] = False
        retention = "photon-and-terminal" if sparse else "all"
        if args.discrete_direct_rows is not None:
            retention = "direct-photon-and-terminal"
        record.update(
            schema="pyrite.forward-discrete.d.v2",
            estimator="forward-discrete-split" if args.discrete_split_draws else "forward-discrete",
            row_retention=retention,
            direct_rows_per_history=args.discrete_direct_rows,
            direct_max_batch=config.max_batch,
            direct_tail_rows=args.discrete_tail_rows,
            purpose="profiling",
            discrete_forward=discrete.record(),
            discrete_scoring_profile=discrete.profile(),
        )
    elif reducer is None:
        record["raw_scores_sha256"] = file_sha256(npz)
    else:
        from pyrite._util.io import atomic_write_text

        primary_path = args.output.with_suffix(".primary.json")
        evidence = reducer.finish()
        atomic_write_text(primary_path, json.dumps(evidence, allow_nan=False) + "\n")
        record.update(
            purpose=reducer.population["role"],
            primary_evidence=dict(
                path=primary_path.name,
                population_sha256=reducer.population["sha256"],
                shard=reducer.shard["id"],
                namespace=reducer.population["namespace"],
                sha256=file_sha256(primary_path),
            ),
        )
        if record["purpose"] in ("tuning", "profiling", "confirmation") and profiler is None:
            from pyrite.perf._spectral_resources import warm_request_boundary

            record["timing_boundary"] = warm_request_boundary("pyrite")
    args.output.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "timings_s": record["timings_s"],
                "work": record["work"]["warm"],
            }
        )
    )


if __name__ == "__main__":
    main()
