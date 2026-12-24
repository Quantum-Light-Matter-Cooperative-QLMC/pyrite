"""Fixed-budget pilot of orientation draws coordinated across primaries (#1899).

Check-only: alternative draws replace the uniforms of the history roll and the
mosaic lattice shift. The Gaussian quantile, within-primary rank-1 lattice,
1/K weights, row gathering and line physics stay the production ones.

Schemes: ``iid`` (production counters), ``rollmid`` and ``rolljit`` (one roll
stratum per primary, midpoint or jittered, tilt still iid) and ``sobol``
(roll and both tilt shifts from one scrambled Sobol sequence at the global
primary ID). Every primary is marginally uniform under iid, rolljit and
sobol. Primaries of one coordinated run are dependent, so uncertainty comes
only from whole runs with fresh transport and a fresh scramble.

``tails``     frozen paths, orientations shared by all primaries: variance
              split into orientation main effect, path effect and interaction,
              plus dense panels on the largest and on random primaries.
``spectra``   fresh transport per seed, all arms and population prefixes.
``live``      whole streamed runs with their own automatic line grid and guards.
``summarize`` replicate variances, whole-spectrum bootstrap, guard passes.
``ladder``    deviation from the finest iid K on the same frozen paths.
``attribute`` variance-gain ceilings and path or orientation origin of tails.

Run as ``python -m checks.orientation_draws_1899 MODE ...`` from the checkout.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

NAMESPACE = 0x189900
SCHEMES = ("iid", "rollmid", "rolljit", "sobol")
_HALF_CELL = 2.0**-53
TALLY_LIMIT_BYTES = 128 << 20


# --- draws -----------------------------------------------------------------


@lru_cache(maxsize=16)
def coordinated_uniforms(scheme, seed, count):
    """Rows ``(roll, tilt x shift, tilt y shift)`` of a fixed budget; NaN keeps production.

    Row ``i`` belongs to global primary ``i`` whatever the scoring blocks. A
    Sobol prefix does not depend on ``count``; the strata of the one-dimensional
    schemes do.
    """
    root = np.random.SeedSequence(int(seed), spawn_key=(NAMESPACE, SCHEMES.index(scheme)))
    if scheme == "sobol":
        from scipy.stats import qmc

        engine = qmc.Sobol(d=3, scramble=True, bits=52, rng=np.random.default_rng(root))
        # Cell midpoints keep the dyadic strata and stay inside (0, 1).
        rows = engine.random_base2(int(np.ceil(np.log2(max(count, 2)))))[:count] + _HALF_CELL
    elif scheme in ("rollmid", "rolljit"):
        rng = np.random.default_rng(root)
        rows = np.full((count, 3), np.nan)
        offset = 0.5 if scheme == "rollmid" else rng.random(count)
        rows[:, 0] = (rng.permutation(count) + offset) / count
    else:
        raise ValueError(f"no coordinated uniforms for scheme {scheme!r}")
    rows.flags.writeable = False
    return rows


@contextmanager
def injected(uniforms):
    """Replace roll and lattice-shift uniforms by ``uniforms(seed, ids) -> (n, 3)``."""
    from pyrite.montecarlo.spectrum.cxr import _mosaic_sampled as mosaic
    from pyrite.montecarlo.spectrum.cxr._fiber_history import SECTOR_RAD, HistoryRollSeed

    rolls, tilts, shifts = HistoryRollSeed.for_ids, mosaic.history_tilts, mosaic._history_shifts

    def for_ids(self, ids):
        u = uniforms(self.seed, np.asarray(ids))[:, 0]
        return rolls(self, ids) if np.isnan(u).any() else SECTOR_RAD * u

    def history_tilts(seed, ids, fwhm_rad, draws):
        def history_shifts(root, wanted):
            u = uniforms(seed, wanted)[:, 1:]
            return shifts(root, wanted) if np.isnan(u).any() else u

        with patch.object(mosaic, "_history_shifts", history_shifts):
            return tilts(seed, ids, fwhm_rad, draws)

    with (
        patch.object(HistoryRollSeed, "for_ids", for_ids),
        patch.object(mosaic, "history_tilts", history_tilts),
    ):
        yield


@contextmanager
def scheme_draws(scheme, count):
    if scheme == "iid":
        yield
        return
    with injected(lambda seed, ids: coordinated_uniforms(scheme, seed, count)[ids]):
        yield


def shared_orientation(row):
    """Every primary gets one orientation: a common roll and lattice shift."""
    return injected(lambda _seed, ids: np.broadcast_to(np.asarray(row), (len(ids), 3)))


# --- statistics ------------------------------------------------------------


def score_stats(x):
    """Mean, relative SE and VOV + 1/n over primaries (columns are observables)."""
    n = x.shape[0]
    mean = x.mean(axis=0)
    d = x - mean
    m2, m4 = (d**2).sum(axis=0), (d**4).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(
            mean=mean, rse=np.sqrt(m2 / (n * (n - 1.0))) / mean, vov=np.where(m2 > 0, m4 / m2**2, 0)
        )


class VarianceSplit:
    """Per-primary variance under orientations shared by all primaries.

    ``X(path, o) = mean + A(path) + B(o) + C(path, o)``. Stratifying or
    scrambling ``o`` across independent paths can remove only ``var B``, so
    ``1 / (1 - var B / var X)`` bounds its variance gain at any budget.

    Unbiased for independent panel points. The scrambled panels of ``tails``
    inflate ``var B`` and ``var C`` by at most ``1 / (panel - 1)`` (1.6% at 64).
    """

    def __init__(self):
        self.n = 0
        self.means, self.total, self.square = [], 0.0, 0.0

    def add(self, x):
        self.n = x.shape[0]
        self.means.append(x.mean(axis=0))
        self.total = self.total + x
        self.square = self.square + x**2

    def result(self):
        p, n = len(self.means), self.n
        conditional = self.total / p
        within = (self.square / p - conditional**2) * p / (p - 1)  # var over o, per path
        across = conditional.var(axis=0, ddof=1)
        between = np.var(self.means, axis=0, ddof=1)
        orientation = within.mean(axis=0)  # var B + var C
        main = (between - orientation / n) * n / (n - 1)
        # A shared orientation shifts every path alike, so only C / p remains here.
        path = across - (orientation - main) / p
        return dict(
            main_effect=main,
            path_effect=path,
            interaction=orientation - main,
            total=path + orientation,
            conditional=conditional,
        )


def rank_overlap(a, b, top):
    """Fraction of the ``top`` largest entries shared by two score vectors."""
    return len(np.intersect1d(np.argsort(a)[-top:], np.argsort(b)[-top:])) / top


def shape(grid, density):
    """Yield, centroid, peak and dominant FWHM on a uniform bin-mean axis."""
    from pyrite.energy_grid.bandwidth_check import _dominant_fwhm_eV

    total = density.sum()
    return dict(
        band_yield=float(total * (grid[1] - grid[0])),
        centroid=float(density @ grid / total),
        peak=float(density.max()),
        fwhm=float(_dominant_fwhm_eV(grid, density)),
    )


# --- scenes ----------------------------------------------------------------


@dataclass
class Scene:
    """One retained transport and its production line scorer."""

    name: str
    case: dict
    tp: dict
    grid: np.ndarray
    transport_s: float

    def __post_init__(self):
        from pyrite.montecarlo import runner
        from pyrite.montecarlo.runner.electron_blocks import _electron_ids

        self.segs = runner._segments_on_device(self.tp["segs"])
        self.ids = np.asarray(_electron_ids(self.segs))
        self.count = int(self.tp["Ne_lines"])
        self.basal = None
        if self.case.get("cxr_fiber"):
            from pyrite.montecarlo.runner.fiber_emission import (
                FIBER_BATCH_CASE_KEY,
                FIBER_CASE_KEY,
                fiber_domain,
            )

            domain = fiber_domain(self.case)
            self.basal = {
                k: v
                for k, v in self.case.items()
                if k not in (FIBER_CASE_KEY, FIBER_BATCH_CASE_KEY)
            }
            self.basal.update(
                hkl_list=[h for h in domain.hkls if tuple(h[:2]) == (0, 0)],
                B_ang2=domain._thermal_lookup().__getitem__,
            )
            if self.basal.get("beam_uvw") is None and self.basal.get("surface_hkl") is None:
                self.basal["surface_hkl"] = (0, 0, 1)

    def select(self, keep):
        """Rows with ``keep``; original IDs and denominators are unchanged."""
        from pyrite.montecarlo.runner.electron_blocks import _take
        from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS

        rows = np.flatnonzero(keep)
        out = dict(self.segs)
        out.update({key: _take(out[key], rows) for key in _SEG_ARRAYS if key in out})
        return out

    def prefix(self, count):
        """Rows of the first ``count`` primaries, which are their own population."""
        if count == self.count:
            return self.segs
        return {**self.select(self.ids < count), "Ne": count}

    def compact(self, cohort):
        """Cohort rows renumbered ``0..len(cohort) - 1``, so tallies hold the cohort alone.

        Valid only under a shared orientation: other draws are keyed by the
        global ID that the renumbering discards. ``cohort`` is sorted.
        """
        from pyrite._backend import xp

        keep = np.isin(self.ids, cohort)
        local = np.searchsorted(cohort, self.ids[keep])
        out = {**self.select(keep), "Ne": len(cohort)}
        for key in ("elec_id", "electron_id"):
            if key in out:
                out[key] = xp.asarray(local, dtype=out[key].dtype)
        return out

    def _score(self, segs, seed, draws, count, *, basal=False, audit=None):
        from checks.fiber_randomized_rolls import _host, _sync
        from pyrite.montecarlo import runner

        case = dict(self.basal if basal else self.case, seed=int(seed), mosaic_mc_nodes=int(draws))
        _sync()
        started = perf_counter()
        value = runner._cxr_for_segments(
            segs,
            self.grid,
            case,
            self.tp["n_hat"],
            case.get("abs_layers"),
            self.tp.get("groove"),
            Ne=count,
            truncation_audit=audit,
        )
        _sync()
        return _host(value), perf_counter() - started

    def spectrum(self, segs, seed, draws, count, *, basal=False):
        return self._score(segs, seed, draws, count, basal=basal)

    def scores(self, segs, seed, draws, count, bands):
        """``(primaries, 1 + bands)`` exact line masses; column 0 is the whole line mass."""
        from checks.fiber_randomized_rolls import _host

        # The device tally refuses outputs above 128 MiB, so large populations
        # score their bands in groups; the draws repeat exactly.
        group = max(1, TALLY_LIMIT_BYTES // (8 * count))
        columns = []
        for start in range(0, len(bands), group):
            audit = {
                "start_eV": float(self.grid[0]),
                "stop_eV": float(self.grid[-1]),
                "n_electrons": count,
                "mass_only": True,
                "spectral_bands_eV": tuple(bands[start : start + group]),
            }
            self._score(segs, seed, draws, count, audit=audit)
            if not columns:
                columns.append(_host(audit["electron_mass"]).reshape(1, -1))
            columns.append(_host(audit["electron_spectral_mass"]))
        return np.concatenate(columns).T.astype(np.float64)


def _hopg30_case(histories, seed, grid):
    """#1207 HOPG scene: 2 um, 45/180 deg, catalog mosaic, the #1142 baseline transport."""
    from checks.defaults_spectral_gate_642 import mosaic_mc_case
    from pyrite._energy_grid_encoding import encode_energy_grid
    from pyrite.energy_grid.convergence_case import build_ladder_case

    case = build_ladder_case(
        "hopg", 30.0, 45, 180, thickness_ang=20000.0, n_electrons=histories, seed=int(seed)
    )
    case.pop("line_grid_policy", None)
    carrier = encode_energy_grid(np.linspace(grid[0], grid[-1], 3168))
    case.update(
        E_grid=carrier,
        E_grid_line=carrier,
        emission="incoherent",
        transport_mode="single-scattering",
        transport_precision="fp64",
        max_dE_frac=0.0,
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        straggling=False,
        elastic_model="elsepa",
        bremsstrahlung_model="bremslib",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1000.0,
        atomic_electron_deflection="kawrakow",
    )
    return dict(mosaic_mc_case(case, 1, "history"), line_quadrature="bin-mean")


def _fiber300_case(histories, seed, grid):
    """#1549 HOPG scene: 500 nm, 15/180 deg, joint history roll and tilt."""
    from dataclasses import replace

    from checks.fiber_randomized_rolls import _case
    from pyrite.montecarlo.runner.fiber_emission import validate_fiber_case
    from pyrite.montecarlo.spectrum.cxr.fiber import FiberCXRModel

    args = SimpleNamespace(
        energy=300.0,
        thick_nm=500.0,
        tilt=15.0,
        tilt_azim=180.0,
        theta=45.0,
        cutoff=8.0,
        batch=256,
        reference=2,
        mosaic=True,
        mosaic_nodes=1,
        mosaic_route="mc",
        histories=histories,
        transport_seed=seed,
    )
    case = _case(args, grid)
    model = FiberCXRModel.from_case_record(case["cxr_fiber"], reflection_batch_size=args.batch)
    model = replace(model, numerics=replace(model.numerics, roll_sampling="history"))
    case = dict(case, cxr_fiber=model.case_record(), mosaic_mc_sampling="history")
    validate_fiber_case(case)
    return case


#: Scene -> (case builder, line axis step [eV], axis range [eV]).
SCENES = {
    "hopg30": (_hopg30_case, 0.1875, (500.0, 10000.0)),
    "fiber300": (_fiber300_case, 1.0, (50.0, 13000.0)),
}


def build_scene(name, histories, seed, core="auto"):
    from checks.fiber_randomized_rolls import _sync
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.oom import _ensure_pool_limit

    builder, step, (start, stop) = SCENES[name]
    grid = np.arange(start + step / 2, stop, step)
    case = builder(histories, seed, grid)
    _ensure_pool_limit()
    _sync()
    started = perf_counter()
    tp = runner._transport_case(case, transport_core=core)
    _sync()
    return Scene(name, case, tp, grid, perf_counter() - started)


def band_edges(width):
    """Adjacent bands over the 500-1500 eV window of the #1549 guards."""
    edges = np.arange(500.0, 1500.0 + width / 2, width)
    return tuple((float(a), float(b)) for a, b in zip(edges[:-1], edges[1:], strict=True))


# --- runs ------------------------------------------------------------------


def _stamp():
    from pyrite._backend import BACKEND, REAL

    return dict(
        git_sha=os.environ.get("CODE_SHA", "unknown"),
        job=os.environ.get("SLURM_JOB_ID"),
        backend=BACKEND.name,
        device=str(BACKEND.device),
        dtype=np.dtype(REAL).name,
    )


def _write(out, name, record, arrays):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **arrays)
    text = json.dumps(record, default=lambda v: v.tolist(), indent=1)
    (out / f"{name}.json").write_text(text + "\n")


def panel(count, seed):
    """One scrambled Sobol panel of orientations, all shared by every primary."""
    return coordinated_uniforms("sobol", seed, count)


def tails(a):
    """Variance split and tail attribution on one frozen population per seed."""
    bands = band_edges(a.band_width)
    for seed in a.seeds:
        scene = build_scene(a.scene, a.histories, seed, a.core)
        n = scene.count
        single = scene.scores(scene.segs, seed, a.draws, n, bands)
        split = VarianceSplit()
        started = perf_counter()
        for row in panel(a.panel, seed + 7_000_000):
            with shared_orientation(row):
                split.add(scene.scores(scene.segs, seed, a.draws, n, bands))
        panel_s = perf_counter() - started
        parts = split.result()
        conditional = parts.pop("conditional")
        order = np.argsort(single[:, 0])
        rng = np.random.default_rng([seed, NAMESPACE])
        control = np.sort(rng.choice(order[: -a.cohort], a.control, replace=False))
        top = np.sort(order[-a.cohort :])
        # The conditional leaders catch paths a single unlucky draw hides.
        leaders = np.sort(np.argsort(conditional[:, 0])[-a.cohort :])
        cohort = np.unique(np.concatenate((top, control, leaders)))
        rows = scene.compact(cohort)
        dense_started = perf_counter()
        dense = {}
        for size in a.dense:
            for replicate in (0, 1):
                values = []
                for row in panel(size, seed + 8_000_000 + 1000 * replicate + size):
                    with shared_orientation(row):
                        part = scene.scores(rows, seed, a.draws, len(cohort), bands)
                    values.append(part.astype(np.float32))
                dense[f"dense{size}_{replicate}"] = np.asarray(values)[:, :, 0]
                dense[f"dense{size}_{replicate}_bandmean"] = np.mean(values, axis=0)
        record = dict(
            mode="tails",
            scene=a.scene,
            seed=seed,
            histories=n,
            draws=a.draws,
            panel=a.panel,
            bands_eV=bands,
            rows=int(scene.ids.size),
            transport_s=scene.transport_s,
            panel_s=panel_s,
            dense_s=perf_counter() - dense_started,
            variance=parts,
            single=score_stats(single),
            conditional=score_stats(conditional),
            **_stamp(),
        )
        arrays = dict(
            single=single.astype(np.float32),
            conditional=conditional.astype(np.float32),
            top=top,
            control=control,
            leaders=leaders,
            cohort=cohort,
            **dense,
        )
        _write(a.out, f"tails-{a.scene}-k{a.draws}-s{seed}", record, arrays)
        share = parts["main_effect"][0] / parts["total"][0]
        line = dict(seed=seed, main_share=share, panel_s=panel_s, dense_s=record["dense_s"])
        print(json.dumps(line), flush=True)


def parse_arm(text):
    """``SCHEME:K:N[:REPLICATES]``."""
    scheme, draws, count, *rest = text.split(":")
    if scheme not in SCHEMES or len(rest) > 1:
        raise argparse.ArgumentTypeError(f"bad arm {text!r}")
    return scheme, int(draws), int(count), int(rest[0]) if rest else 1


def spectra(a):
    """Every arm on each fresh transport; arms share paths, never scrambles."""
    bands = band_edges(a.band_width)
    histories = max(arm[2] for arm in a.arms)
    warmed = False
    for seed in a.seeds:
        scene = build_scene(a.scene, histories, seed, a.core)
        if not warmed:  # compile both routes outside every timed arm
            scene.spectrum(scene.segs, seed, 1, histories)
            warmed = True
        record = dict(
            mode="spectra",
            scene=a.scene,
            seed=seed,
            histories=histories,
            bands_eV=bands,
            transport_s=scene.transport_s,
            rows=int(scene.ids.size),
            arms={},
            **_stamp(),
        )
        arrays = {"grid": scene.grid}
        for index, (scheme, draws, count, replicates) in enumerate(a.arms):
            segs = scene.prefix(count)
            for replicate in range(replicates):
                # Production uses the case seed; replicate 0 of iid is that draw.
                draw_seed = seed + 1_000_003 * replicate
                if scheme != "iid":
                    draw_seed += 500_000_003 + 7919 * index
                with scheme_draws(scheme, count):
                    density, seconds = scene.spectrum(segs, draw_seed, draws, count)
                    basal = (
                        scene.spectrum(segs, draw_seed, draws, count, basal=True)[0]
                        if scene.basal
                        else None
                    )
                    scores = (
                        scene.scores(segs, draw_seed, draws, count, bands) if a.scores else None
                    )
                if not np.isfinite(density).all():
                    raise RuntimeError("nonfinite spectrum")
                name = f"{scheme}-k{draws}-n{count}-r{replicate}"
                arrays[name] = density
                if basal is not None:
                    arrays[name + "-basal"] = basal
                record["arms"][name] = dict(
                    seconds=seconds,
                    draw_seed=draw_seed,
                    metrics=shape(scene.grid, density),
                    primaries=None if scores is None else score_stats(scores),
                )
        _write(a.out, f"spectra-{a.scene}-s{seed}", record, arrays)
        print(json.dumps(dict(seed=seed, transport_s=scene.transport_s)), flush=True)


@contextmanager
def recorded_ids(seen):
    """Collect the primary IDs whose rolls the run draws, to prove injection reached it."""
    from pyrite.montecarlo.spectrum.cxr._fiber_history import HistoryRollSeed

    rolls = HistoryRollSeed.for_ids

    def for_ids(self, ids):
        seen.update(np.asarray(ids).tolist())
        return rolls(self, ids)

    with patch.object(HistoryRollSeed, "for_ids", for_ids):
        yield


def live(a):
    """Fixed-count #1549 runs end to end; arms share transport, each sizes its own grid."""
    from checks.fiber_history_automatic_bench import build_case
    from checks.fiber_randomized_rolls import _host, _sync
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    def run(scheme, seed, count):
        settings = SimpleNamespace(
            arm="joint", energy=300.0, thick_nm=500.0, tilt=15.0, tilt_azim=180.0, theta=45.0,
            cutoff=8.0, batch=256, roll_nodes=128, draws=1, rse=0.01, seed=seed, min_histories=count,
            max_histories=count, brem_rse=0.01, brem_min=min(128, count), brem_max=min(1024, count),
            spectral_bands=band_edges(a.band_width), spectral_resolution=None,
            spectral_range=None, vov_consecutive_checks=None, tail_primary_count=None,
        )  # fmt: skip
        case, seen = build_case(settings), set()
        _sync()
        started = perf_counter()
        with (
            patch.object(cxr_grid, "_cached_policy_grid", return_value=None),
            patch.object(cxr_grid, "store_coordinates"),
            scheme_draws(scheme, count),
            recorded_ids(seen),
        ):
            output = run_case_streamed(case, a.block, transport_core="per-electron")
        _sync()
        return output, perf_counter() - started, seen

    run("iid", a.seeds[0], a.block)  # compile outside every timed arm
    for index, seed in enumerate(a.seeds):
        record = dict(mode="live", seed=seed, histories=a.histories, arms={}, **_stamp())
        arrays = {}
        # Alternate the order so drift cannot favour one arm.
        for scheme in a.schemes if index % 2 == 0 else a.schemes[::-1]:
            output, seconds, seen = run(scheme, seed, a.histories)
            grid, line = _host(output["E_grid"]), _host(output["spec"])
            if not np.isfinite(line).all():
                raise RuntimeError("nonfinite spectrum")
            if any(np.array_equal(line, v) for k, v in arrays.items() if k.endswith("-line")):
                raise RuntimeError("two schemes gave one spectrum: the draws were not injected")
            arrays |= {f"{scheme}-grid": grid, f"{scheme}-line": line}
            stats = output["adaptive_sampling"]
            record["arms"][scheme] = dict(
                wall_s=seconds,
                points=int(grid.size),
                line_yield=float(np.trapezoid(line, grid)),
                primaries_drawn=len(seen),
                adaptive=stats,
                grid_pass=output.get("_streamed_line_grid_pass"),
                grid_resolved=output.get("line_grid_resolved"),
            )
            line_out = dict(
                seed=seed, scheme=scheme, wall_s=seconds, points=int(grid.size),
                n=stats["realized_electrons"], stop=stats["stop_reason"], drawn=len(seen),
            )  # fmt: skip
            print(json.dumps(line_out, default=str), flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out / f"live-s{seed}.npz", **arrays)
        text = json.dumps(record, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
        (a.out / f"live-s{seed}.json").write_text(text + "\n")


# --- summary ---------------------------------------------------------------


def _band_yields(grid, spectra_rows, bands):
    step = grid[1] - grid[0]
    left, right = grid - step / 2, grid + step / 2
    overlap = [np.clip(np.minimum(right, b) - np.maximum(left, a), 0, None) for a, b in bands]
    return spectra_rows @ np.asarray(overlap).T


def bootstrap_ratio(a, b, *, resamples=4000, seed=1899):
    """Paired-seed percentile interval of ``var(a) / var(b)`` per column."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(a), (resamples, len(a)))
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = a[pick].var(axis=1, ddof=1) / b[pick].var(axis=1, ddof=1)
        point = a.var(axis=0, ddof=1) / b.var(axis=0, ddof=1)
    return point, np.nanpercentile(draws, [2.5, 97.5], axis=0)


def bootstrap_shape(grid, rows, *, resamples=400, seed=1899):
    """SE of the shape of the mean spectrum, resampling whole-run spectra."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        weights = np.bincount(rng.integers(0, len(rows), len(rows)), minlength=len(rows))
        draws.append(list(shape(grid, weights @ rows / len(rows)).values()))
    return dict(zip(shape(grid, rows[0]), np.std(draws, axis=0, ddof=1).tolist(), strict=True))


def load_arms(directory):
    """``{arm: rows by seed}`` using replicate 0, with records in seed order."""
    records = sorted(
        (json.loads(p.read_text()) | {"path": p} for p in directory.glob("spectra-*.json")),
        key=lambda r: r["seed"],
    )
    if len({r["seed"] for r in records}) != len(records) or len(records) < 2:
        raise ValueError("need at least two distinct live seeds in one directory")
    if len({(r["scene"], r["git_sha"], r["backend"], tuple(r["arms"])) for r in records}) != 1:
        raise ValueError("records mix scenes, revisions, backends or arms")
    data = [dict(np.load(r["path"].with_suffix(".npz"))) for r in records]
    return records, data


def summarize(a):
    records, data = load_arms(a.directory)
    grid = data[0]["grid"]
    bands = records[0]["bands_eV"]
    names = [name for name in records[0]["arms"] if name.endswith("-r0")]
    report = dict(
        scene=records[0]["scene"],
        backend=records[0]["backend"],
        git_sha=records[0]["git_sha"],
        seeds=[r["seed"] for r in records],
        transport_s=[r["transport_s"] for r in records],
        arms={},
    )
    observables = {}
    for name in names:
        rows = np.stack([d[name] for d in data])
        metric = np.array([list(r["arms"][name]["metrics"].values()) for r in records])
        yields = _band_yields(grid, rows, bands)
        observables[name] = np.concatenate((metric, yields), axis=1)
        entry = dict(
            metrics_mean=metric.mean(axis=0),
            metrics_sd=metric.std(axis=0, ddof=1),
            mean_spectrum=shape(grid, rows.mean(axis=0)),
            mean_spectrum_se=bootstrap_shape(grid, rows),
            band_relative_sd=yields.std(axis=0, ddof=1) / yields.mean(axis=0),
            scoring_s=[r["arms"][name]["seconds"] for r in records],
        )
        if name + "-basal" in data[0]:
            basal = np.stack([d[name + "-basal"] for d in data])
            for label, part in (("basal", basal), ("nonbasal", rows - basal)):
                mass = part.sum(axis=1) * (grid[1] - grid[0])
                observables[name] = np.column_stack((observables[name], mass))
                entry[label] = dict(mean=mass.mean(), relative_sd=mass.std(ddof=1) / mass.mean())
        primaries = [r["arms"][name]["primaries"] for r in records]
        if primaries[0] is not None:
            vov = np.array([p["vov"] for p in primaries])
            entry["vov_guard_pass"] = dict(
                whole=float(np.mean(vov[:, 0] <= 0.01)),
                all_bands=float(np.mean((vov <= 0.01).all(1))),
            )
            # What an iid error bar would claim, against the replicate scatter.
            entry["iid_rse_whole"] = float(np.mean([p["rse"][0] for p in primaries]))
        report["arms"][name] = entry
    labels = ["band_yield", "centroid", "peak", "fwhm"] + [f"{lo:g}:{hi:g}" for lo, hi in bands]
    labels += ["basal", "nonbasal"][: observables[names[0]].shape[1] - len(labels)]
    report["variance_ratio"] = {}
    for name in names:
        scheme, rest = name.split("-", 1)
        base = f"iid-{rest}"
        if scheme == "iid" or base not in observables:
            continue
        point, interval = bootstrap_ratio(observables[base], observables[name])
        report["variance_ratio"][name] = {
            label: [point[i], *interval[:, i]] for i, label in enumerate(labels)
        }
    text = json.dumps(report, default=lambda v: v.tolist(), indent=1)
    (a.directory / "summary.json").write_text(text + "\n")
    print(text)


#: #1143 margins on yield, centroid, peak and FWHM, in :func:`shape` order.
MARGINS = np.array([1e-3, 1e-3, 1e-2, 1e-2])


def ladder(a):
    """Frozen-path deviation of every scramble from the finest iid K at the same budget."""
    records, data = load_arms(a.directory)
    grid = data[0]["grid"]
    parsed = {}
    for name in records[0]["arms"]:
        scheme, draws, count, replicate = name.split("-")
        parsed[name] = (scheme, int(draws[1:]), int(count[1:]), int(replicate[1:]))
    report = {}
    for count in sorted({v[2] for v in parsed.values()}):
        finest = max(v[1] for v in parsed.values() if v[0] == "iid" and v[2] == count)
        chosen = [k for k, v in parsed.items() if v[:3] == ("iid", finest, count)]
        refs = [
            np.array(list(shape(grid, np.mean([d[k] for k in chosen], axis=0)).values()))
            for d in data
        ]
        for arm in sorted({v[:2] for v in parsed.values() if v[2] == count} - {("iid", finest)}):
            names = [k for k, v in parsed.items() if v[:2] == arm and v[2] == count]
            # (seed, scramble, observable); scrambles of one seed share paths.
            dev = np.array(
                [
                    [list(r["arms"][k]["metrics"].values()) for k in names] / ref - 1.0
                    for r, ref in zip(records, refs, strict=True)
                ]
            )
            by_seed = dev.mean(axis=1)
            report[f"{arm[0]}-k{arm[1]}-n{count}"] = dict(
                reference=f"iid-k{finest} x{len(chosen)}",
                bias=by_seed.mean(axis=0),
                bias_se=by_seed.std(axis=0, ddof=1) / np.sqrt(len(by_seed)),
                rms=np.sqrt((dev**2).mean(axis=(0, 1))),
                worst=np.abs(dev).max(axis=(0, 1)),
                margin_pass=float(np.mean((np.abs(dev) <= MARGINS).all(axis=2))),
                runs=int(dev.shape[0] * dev.shape[1]),
                seconds=float(np.median([r["arms"][k]["seconds"] for r in records for k in names])),
            )
    text = json.dumps(report, default=lambda v: v.tolist(), indent=1)
    (a.directory / "ladder.json").write_text(text + "\n")
    print(text)


def attribute_tail(data, top):
    """Is the largest single-draw score a property of the path or of its draw?"""
    cohort = data["cohort"]
    leaders = np.isin(cohort, data["top"])
    control = np.isin(cohort, data["control"])
    single = data["single"][cohort, 0].astype(float)
    sizes = sorted({int(k[5:].split("_")[0]) for k in data if k.startswith("dense")})
    out = {}
    for size in sizes:
        halves = [data[f"dense{size}_{r}"].astype(float) for r in (0, 1)]
        means = [h.mean(axis=0) for h in halves]
        mean = (means[0] + means[1]) / 2
        spread = np.sqrt((halves[0].var(axis=0, ddof=1) + halves[1].var(axis=0, ddof=1)) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[size] = dict(
                top_conditional_over_single=np.median(mean[leaders] / single[leaders]),
                top_orientation_cv=np.median(spread[leaders] / mean[leaders]),
                control_orientation_cv=np.nanmedian(spread[control] / mean[control]),
                top_conditional_over_control=mean[leaders].mean() / mean[control].mean(),
                rank_overlap_between_panels=rank_overlap(*means, top),
                rank_overlap_with_single=rank_overlap(mean, single, top),
                panel_disagreement=np.median(np.abs(means[0] - means[1])[leaders] / mean[leaders]),
            )
    return out


def attribute(a):
    report = {}
    for path in sorted(a.directory.glob("tails-*.json")):
        record = json.loads(path.read_text())
        parts = {k: np.array(v) for k, v in record["variance"].items()}
        share = parts["main_effect"] / parts["total"]
        report[path.stem] = dict(
            histories=record["histories"],
            main_share=share,
            path_share=parts["path_effect"] / parts["total"],
            variance_gain_ceiling=1.0 / (1.0 - np.clip(share, 0.0, 1.0)),
            vov_single=record["single"]["vov"],
            vov_conditional=record["conditional"]["vov"],
            tail=attribute_tail(dict(np.load(path.with_suffix(".npz"))), a.top),
        )
    if not report:
        raise ValueError("no tails records in this directory")
    text = json.dumps(report, default=lambda v: v.tolist(), indent=1)
    (a.directory / "attribution.json").write_text(text + "\n")
    print(text)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("tails", tails), ("spectra", spectra)):
        p = commands.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--scene", choices=SCENES, required=True)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--band-width", type=float, default=50.0)
        p.add_argument("--core", default="auto")
        p.add_argument("--out", type=Path, required=True)
        if name == "tails":
            p.add_argument("--histories", type=int, default=65536)
            p.add_argument("--draws", type=int, default=1)
            p.add_argument("--panel", type=int, default=64)
            p.add_argument("--cohort", type=int, default=64)
            p.add_argument("--control", type=int, default=256)
            p.add_argument("--dense", type=int, nargs="*", default=[64, 256, 1024])
        else:
            p.add_argument("--arms", type=parse_arm, nargs="+", required=True)
            p.add_argument("--scores", action="store_true")
    p = commands.add_parser("live")
    p.set_defaults(run=live)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--histories", type=int, default=65536)
    p.add_argument("--block", type=int, default=8192)
    p.add_argument("--schemes", choices=SCHEMES, nargs="+", default=["iid", "sobol"])
    p.add_argument("--band-width", type=float, default=50.0)
    p.add_argument("--out", type=Path, required=True)
    for name, run in (("summarize", summarize), ("ladder", ladder), ("attribute", attribute)):
        p = commands.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("directory", type=Path)
        if name == "attribute":
            p.add_argument("--top", type=int, default=16)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
