"""Campaign route of the opt-in full-fiber HOPG CXR domain (#1483).

A case carrying ``cxr_fiber`` (the resolved :class:`FiberCXRModel` record)
scores its lines over the model's full reciprocal domain, averaged as
intensities over the roll quadrature, and radiates its continuum from
BremsLib tables with exactly that domain's lattice share removed. Both
seams are the ones every basal case uses (``_cxr_for_segments`` and
:func:`.lattice_share.layer_emission_tables`), so a fiber case reaches the
same kernels as :func:`pyrite.montecarlo.spectrum.cxr.fiber_case.score_fiber_case`.

The case's own ``hkl_list`` (the catalog's basal families) still names the
reflections of Bragg-diffracted bremsstrahlung and Kossel terms, as the
explicit ``n_families`` set does for basal cases.

Validation: cxr-fiber-intensity-average
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..progress_spans import steps
from . import electron_blocks
from .oom import _register_evictable

#: Case key of the resolved fiber model record (scientific identity).
FIBER_CASE_KEY = "cxr_fiber"
#: Execution-only case key: reflections per coupling-table batch.
FIBER_BATCH_CASE_KEY = "cxr_fiber_batch_size"

_DOMAINS: dict[str, Any] = {}


def is_fiber_case(case: Mapping[str, Any]) -> bool:
    """Whether ``case`` scores the full-fiber domain."""
    return case.get(FIBER_CASE_KEY) is not None


def fiber_domain(case: Mapping[str, Any]):
    """The prepared :class:`FiberReflectionSet` of a fiber ``case`` (cached)."""
    from ..spectrum.cxr.fiber import FiberCXRModel

    record = case[FIBER_CASE_KEY]
    batch = case.get(FIBER_BATCH_CASE_KEY)
    key = json.dumps([record, batch], sort_keys=True)
    domain = _DOMAINS.get(key)
    if domain is None:
        if len(_DOMAINS) >= 8:
            _DOMAINS.clear()
        domain = _DOMAINS[key] = FiberCXRModel.from_case_record(
            record, reflection_batch_size=batch
        ).prepare()
    return domain


def _refusal(case: Mapping[str, Any]) -> str | None:
    """Why a fiber ``case`` leaves the supported envelope, or ``None``."""
    checks = (
        (case.get("crystal") != "hopg", "requires the HOPG crystal"),
        (case.get("bremsstrahlung_model") != "bremslib", "requires the BremsLib continuum"),
        (case.get("coherent_emission"), "supports incoherent emission only"),
        (case.get("temporal_profile"), "does not support temporal profiles"),
        (case.get("reflection_selection") is not None, "owns its reflection domain"),
        (case.get("line_quadrature") != "bin-mean", "scores bin-mean lines"),
        ((case.get("line_grid_policy") or {}).get("windows"), "does not support feature windows"),
        (case.get("channeling") not in (None, "off"), "requires ordinary Born-line transport"),
        (case.get("transport_mode") == "mixed", "requires ordinary Born-line transport"),
        (case.get("transition_radiation") is not None, "does not support transition radiation"),
        (case.get("photon_transport") is not None, "does not support photon transport"),
        (case.get("layer_radiators") is not None, "requires a single slab"),
        (case.get("abs_layers") is not None, "requires a single slab"),
        (case.get("groove_spacing_ang") is not None, "requires a flat slab"),
        (
            case.get("mosaic_mc_sampling") is not None
            and not (
                case.get("mosaic_mc_sampling") == "history"
                and isinstance(case.get(FIBER_CASE_KEY), Mapping)
                and case[FIBER_CASE_KEY].get("roll_sampling") == "history"
            ),
            "requires deterministic mosaic quadrature unless fiber roll_sampling='history'",
        ),
        # The analytic width takes psi from the basal ``hkl_list`` (store_result).
        (case.get("mosaic_fwhm_rad") is not None, "requires mosaic_route='mc' for mosaicity"),
        (case.get("cxr_source") == "none", "needs CXR lines"),
        (case.get("sinc_cutoff") is not None, "does not support a sinc cutoff"),
        (case.get("_brem_lattice_share", True) is False, "keeps the matched continuum"),
    )
    for refused, reason in checks:
        if refused:
            return reason
    for key in ("beam_uvw", "surface_hkl"):
        axis = case.get(key)
        if axis is not None and (list(axis[:2]) != [0, 0] or axis[2] <= 0):
            return "requires the positive c axis along the sample normal"
    return None


def _validate_history_case(case):
    """Guard the supported incoherent history-roll campaign envelope."""
    from ..spectrum.cxr._fiber_history import HistoryRollSeed

    if case.get("_diagnostic_line_grid") is not None:
        raise ValueError("history fiber sampling does not support diagnostic line grids")
    if case.get("recip_miscut_rad") is not None and case["recip_miscut_rad"][0] != 0:
        raise ValueError("history fiber sampling does not support reciprocal miscut")
    HistoryRollSeed(case["seed"])
    if case.get("mosaic_mc_sampling") is not None:
        import math
        from numbers import Integral

        fwhm = case.get("mosaic_mc_fwhm_rad")
        draws = case.get("mosaic_mc_nodes", 1)
        if (
            case["mosaic_mc_sampling"] != "history"
            or fwhm is None
            or not math.isfinite(fwhm)
            or fwhm <= 0
            or isinstance(draws, bool)
            or not isinstance(draws, Integral)
            or draws < 1
        ):
            raise ValueError(
                "sampled fiber mosaic requires positive FWHM and a positive draw count"
            )


def validate_fiber_case(case: Mapping[str, Any]) -> None:
    """Refuse a fiber case outside the qualified envelope; normalize nothing.

    Validation: cxr-fiber-intensity-average
    """
    from ..spectrum.cxr.fiber import FiberCXRModel

    batch = case.get(FIBER_BATCH_CASE_KEY)
    if not is_fiber_case(case):
        if batch is not None:
            raise ValueError(f"{FIBER_BATCH_CASE_KEY} requires {FIBER_CASE_KEY}")
        return
    if (reason := _refusal(case)) is not None:
        raise ValueError(f"full-fiber CXR {reason} (#1483)")
    if case.get("cone_split") is not None or case.get("line_roulette") is not None:
        from ..._line_roulette import validate_fiber_reduction

        validate_fiber_reduction(case)
    model = FiberCXRModel.from_case_record(case[FIBER_CASE_KEY], reflection_batch_size=batch)
    if model.numerics.roll_sampling == "history":
        _validate_history_case(case)


#: Caller audit settings each roll call's own audit shares.
_AUDIT_SETTINGS = (
    "start_eV",
    "stop_eV",
    "band_eV",
    "ceiling_eV",
    "extension_stops_eV",
    "n_electrons",
    "mass_only",
    "tail_lattice_eV",
    "_orientation_primary_offset",
    "spectral_bands_eV",
)
#: Un-normalized audit sums, linear in line weight; folded at the roll weight.
_AUDIT_SUMS = (
    "line_mass",
    "mass_above",
    "mass_below",
    "band_mass",
    "mass_above_extension",
    "electron_mass",
    "electron_spectral_mass",
)


def _roll_audit(caller):
    """A fresh audit for one roll call, sharing the caller's settings."""
    if caller is None:
        return None
    if caller.get("attribute") is not None:
        raise ValueError("full-fiber CXR does not support line attribution")
    audit = {key: caller[key] for key in _AUDIT_SETTINGS if key in caller}
    if "collect" in caller:
        # Host collection: the caller's chunks and every roll's stay on one side.
        caller["device_bytes"] = None
        audit["collect"] = []
    return audit


def _fold_roll_audit(caller, audit, weight):
    """Add one roll call's audit to ``caller`` at its quadrature ``weight``.

    Every sum, the per-electron masses and each collected line's coefficient
    are linear in the line weight, so the folded audit is that of the
    roll-averaged spectrum the same calls score (#1489).

    Validation: cxr-fiber-intensity-average
    """
    for key in _AUDIT_SUMS:
        if key in audit:
            existing = caller.get(key)
            value = weight * audit[key]
            caller[key] = value if existing is None else existing + value
    if "tail_summary" in audit:
        from ..spectrum._lattice_tail import merge_tail

        # The coefficient was roll-weighted before forming each line mass.
        caller["tail_summary"] = merge_tail(caller.get("tail_summary"), audit["tail_summary"])
    if weight == 1.0 and "collect" in audit:
        caller["collect"].extend(audit["collect"])
    elif "collect" in audit:
        caller["collect"].extend(
            (energy, width, weight * coefficient) for energy, width, coefficient in audit["collect"]
        )


class FiberTableCache(dict):
    """Coupling tables of one fiber case's (roll, batch) calls, within a byte budget (#1509).

    The batched route keys each table set on the roll azimuth and the batch's
    reflections, so entries never mix orientations. Insertion stops once
    ``budget`` bytes are held: every block visits the rolls in the same order,
    so least-recently-used eviction would miss on every call of a cyclic scan
    larger than the budget, while keeping the first sets hits each one.

    On a CUDA or ROCm device the sets are also held to
    :data:`FIBER_TABLE_DEVICE_SHARE` of the pool headroom, and a recognized
    device OOM drops them all for the rest of the run (:meth:`evict`).
    """

    def __init__(self, budget: int) -> None:
        super().__init__()
        self.budget = int(budget)
        self.nbytes = 0
        _register_evictable(self)

    def __setitem__(self, key, tables) -> None:
        size = sum(int(getattr(table, "nbytes", 0)) for table in tables)
        if key in self or self.nbytes + size > self._limit(size):
            return
        super().__setitem__(key, tables)
        self.nbytes += size

    def _limit(self, size: int) -> int:
        """Bytes the cache may hold now that a ``size``-byte set has been built."""
        headroom = electron_blocks.device_headroom_bytes()
        if headroom is None:
            return self.budget
        # Headroom already excludes the held sets and the one just built.
        share = FIBER_TABLE_DEVICE_SHARE * (headroom + self.nbytes + size)
        return min(self.budget, int(share))

    def evict(self) -> None:
        """Drop every set and keep none from now on: the device needs the memory."""
        self.budget = 0
        self.clear()
        self.nbytes = 0


#: Coupling-table bytes one fiber case keeps across streamed blocks (#1509).
#: The #1490 scene holds about 14 MiB per (roll, batch) at cutoff 6 and 32 rolls.
FIBER_TABLE_CACHE_BYTES = 512 * 2**20
#: Most of the device pool headroom those tables may take; block rows and
#: scoring scratch need the rest.
FIBER_TABLE_DEVICE_SHARE = 0.125
_TABLES_KEY = "fiber-tables"
_HISTORY_PASS_TABLES: ContextVar[FiberTableCache | None] = ContextVar(
    "fiber_history_pass_tables", default=None
)


@contextmanager
def history_pass_tables(case):
    """Share content-keyed nonbasal coupling tables over one streamed case.

    Never retain line populations or orientation rows. Exact mesh keys in
    history_coupling_tables prevent reuse when the output axis changes.
    """
    active = (
        os.environ.get("PYRITE_HISTORY_PASS_CACHE") == "1"
        and (case.get(FIBER_CASE_KEY) or {}).get("roll_sampling") == "history"
    )
    cache = FiberTableCache(FIBER_TABLE_CACHE_BYTES) if active else None
    token = _HISTORY_PASS_TABLES.set(cache)
    try:
        yield cache
    finally:
        _HISTORY_PASS_TABLES.reset(token)
        if cache is not None:
            cache.evict()


def _history_pass_cache(tables):
    cache = _HISTORY_PASS_TABLES.get()
    return tables if cache is None else cache


def streamed_table_cache(case: Mapping[str, Any]) -> dict:
    """A streamed scorer's table cache: fiber cases opt into :class:`FiberTableCache`.

    Only a cache that outlives one :func:`fiber_lines` call is reused, so the
    retained route (one call per case) keeps none. Its host peak memory still
    rose with #1509: the shared bin-mean line queue holds up to
    ``HOST_FOURIER_FLUSH_LINES`` lines before it reduces them.
    """
    return {_TABLES_KEY: FiberTableCache(FIBER_TABLE_CACHE_BYTES)} if is_fiber_case(case) else {}


def _fiber_tables(table_cache):
    """The caller's opted-in fiber table cache, or ``None``."""
    return None if table_cache is None else table_cache.get(_TABLES_KEY)


def fiber_lines(
    segs, E_grid, case, n_hat, abs_layers, groove, Ne=None, extras=(), table_cache=None
):
    """Roll-averaged incoherent line density of a fiber ``case`` on ``E_grid``.

    Each roll node and reflection batch is one ordinary basal-route call with
    the domain's rows and per-reflection projected B. A streamed scorer's
    ``table_cache`` (:func:`streamed_table_cache`) keeps their coupling tables
    within :data:`FIBER_TABLE_CACHE_BYTES`, so later blocks reuse them. On the host their
    bin-mean lines are reduced once per call of this function, not once per
    roll and batch (:meth:`.FiberReflectionSet._average`, #1509). ``extras`` are the caller's
    ``(coherent, truncation_audit, temporal, coefficient_capture)``. A
    truncation audit (line-grid resolution's collected population, or the
    spectrum phase's edge sums) is accumulated over every roll node and batch
    at the roll weight (1 basal, ``1/N`` otherwise), so it describes the
    roll-averaged spectrum (#1489). For fixed-count roulette the same
    normalized average defines each primary's screening mass. Keeping all
    primaries recovers the unthinned spectrum at those orientations.
    Temporal profiles and coefficient capture are refused.

    Validation: cxr-fiber-intensity-average
    Validation: line-grid-resonance-bandwidth
    Validation: line-scoring-roulette
    """
    import numpy as np

    from .. import runner
    from ..spectrum.cxr.fiber import _validate_scoring

    coherent, audit, *unsupported = (*extras, None, None, None, None)[:4]
    if coherent or (coherent is None and case.get("coherent_emission")):
        raise ValueError("full-fiber CXR supports incoherent emission only")
    if any(value is not None for value in unsupported):
        raise ValueError("full-fiber CXR does not support temporal profiles or capture")
    phi0 = float(case.get("azimuth_rad", 0.0))
    _validate_scoring(
        phi0, dict(beam_uvw=case.get("beam_uvw"), surface_hkl=case.get("surface_hkl"))
    )
    domain = fiber_domain(case)
    lookup = domain._thermal_lookup()
    base = {k: v for k, v in case.items() if k not in (FIBER_CASE_KEY, FIBER_BATCH_CASE_KEY)}
    if base.get("beam_uvw") is None and base.get("surface_hkl") is None:
        base["surface_hkl"] = (0, 0, 1)
    grid = np.asarray(E_grid, dtype=float)
    tables = _fiber_tables(table_cache)
    if domain.model.numerics.roll_sampling == "history":
        _validate_history_case(case)
        # The emission adapter scores copies separately at their stratum
        # weight. Pass only this primary population to the native roll scorer.
        if case.get("cone_split") is not None and segs.get("cone_split") is not None:
            segs = {k: v for k, v in segs.items() if k != "cone_split"}
        return _history_lines(
            segs, grid, case, base, domain, n_hat, abs_layers, groove, Ne, tables, audit
        )
    import sys
    from time import perf_counter

    from ..._backend import _to_cpu

    tail_stops = None if audit is None else audit.get("tail_lattice_eV")
    call_index = 0
    if tail_stops is not None:
        basal = sum(h[:2] == (0, 0) for h in domain.hkls)
        batch = int(domain.model.reflection_batch_size)
        total_calls = -(-basal // batch) + int(domain.model.azimuth_count) * (
            -(-(len(domain.hkls) - basal) // batch)
        )
    else:
        total_calls = 0

    def score(hkls, phi, weight):
        nonlocal call_index
        part = _roll_audit(audit)
        if part is not None and "tail_lattice_eV" in part:
            part["tail_roll_weight"] = weight
        started = perf_counter()
        if tail_stops is not None:
            call_index += 1
            print(
                f"line-grid #1527: roll/batch {call_index}/{total_calls} started "
                f"rows={segs['L_ang'].shape[0]} candidates={len(tail_stops)}",
                file=sys.stderr,
                flush=True,
            )
        value = runner._cxr_for_segments(
            segs,
            grid,
            dict(base, hkl_list=list(hkls), B_ang2=lookup.__getitem__, azimuth_rad=phi),
            n_hat,
            abs_layers,
            groove,
            coherent=False,
            Ne=Ne,
            table_cache=tables,
            truncation_audit=part,
        )
        if part is not None:
            _fold_roll_audit(audit, part, weight)
        if tail_stops is not None:
            summary = None if part is None else part.get("tail_summary")
            if summary is not None:
                _to_cpu(summary.sums)  # synchronize only the small summary
            print(
                f"line-grid #1527: roll/batch {call_index}/{total_calls} returned "
                f"wall_s={perf_counter() - started:.3f}",
                file=sys.stderr,
                flush=True,
            )
        return value

    return domain._average(score, grid.shape, phi0, weighted=True)


def _history_lines(segs, grid, case, base, domain, n_hat, abs_layers, groove, Ne, tables, audit):
    """One scalar basal pass and one native pass per nonbasal reflection batch.

    Reuse the usual runner's electron-aligned device admission and normalization.
    Keep each call's bin queue private so a retried GPU block cannot leave
    already queued contributions in an outer shared sink. Stage the audit
    across all reflection batches and publish only after they all succeed.
    Mosaic weights are already applied by the native reflection accumulator;
    there is no additional roll or mosaic normalization here.
    """
    import numpy as np

    from .. import runner
    from ..spectrum.cxr._fiber_history import HistoryRollSeed
    from ..spectrum.cxr._history_population import history_population_scope
    from ..spectrum.cxr.fiber import _checked

    roll_seed = HistoryRollSeed(case["seed"])
    lookup = domain._thermal_lookup()
    basal = [h for h in domain.hkls if h[:2] == (0, 0)]
    other = [h for h in domain.hkls if h[:2] != (0, 0)]
    batch = domain.model.reflection_batch_size
    total = np.zeros(grid.shape, dtype=np.float64)
    staged = _roll_audit(audit)
    passes = [
        (hkls[start : start + batch], sampled)
        for hkls, sampled in ((basal, False), (other, True))
        for start in range(0, len(hkls), batch)
    ]
    progress = steps(len(passes), "history pass")
    with history_population_scope():
        for index, (hkls, sampled) in enumerate(passes):
            part = dict(base, hkl_list=hkls, B_ang2=lookup.__getitem__)
            if sampled:
                part["_fiber_history_rolls"] = roll_seed
            with progress.item(index):
                value = runner._cxr_for_segments(
                    segs,
                    grid,
                    part,
                    n_hat,
                    abs_layers,
                    groove,
                    coherent=False,
                    Ne=Ne,
                    table_cache=_history_pass_cache(tables) if sampled else tables,
                    truncation_audit=staged,
                )
            total += _checked(value, grid.shape)
    if staged is not None:
        _fold_roll_audit(audit, staged, 1.0)
    return total


def fiber_emission_tables(case, layer, composition, tables):
    """BremsLib ``tables`` with the fiber domain's lattice share removed.

    Same contract as :func:`.lattice_share.layer_emission_tables`. Electrons
    below ``E_cut_lines_keV`` keep the full continuum.

    Validation: cxr-fiber-intensity-average
    """
    if tables is None:
        raise ValueError("full-fiber CXR requires BremsLib continuum tables")
    if layer not in (None, 0):
        raise ValueError("full-fiber CXR requires a single slab")
    from .lattice_share import _CACHE, _CACHE_LIMIT

    floor = float(case.get("E_cut_lines_keV", 5.0))
    ceiling = float(case["E0_keV"])  # range-checked against the kernel, so keyed
    key = (
        "fiber",
        json.dumps(case[FIBER_CASE_KEY], sort_keys=True),
        layer,
        tuple((str(el), float(n)) for el, n in composition),
        tuple(sorted((el, t.key, t.digest) for el, t in tables.items())),
        floor,
        ceiling,
    )
    cached = _CACHE.get(key)
    if cached is None:
        domain = fiber_domain(case)
        out, correction = domain.corrected_bremslib_tables(
            tables, composition, E_cut_keV=floor, max_energy_keV=ceiling
        )
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        cached = _CACHE[key] = (
            out,
            dict(
                layer=layer,
                corrected=True,
                crystal=case["crystal"],
                reflections=len(domain.hkls),
                line_cutoff_keV=floor,
                **correction,
            ),
        )
    return cached
