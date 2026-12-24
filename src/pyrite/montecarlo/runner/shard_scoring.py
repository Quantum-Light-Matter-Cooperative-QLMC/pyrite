"""Shard-summed spectra: every history shard scores its own electrons (#1395).

Under #1387 the shards of one case transport in parallel, but the join scores
the whole population in one process. The line, characteristic and continuum
estimators are track-length sums over whole electrons normalized by fixed
counts (:class:`.streamed_scoring.BlockSpectrumScorer`), so once the
population-wide choices are frozen, each shard can score its own rows and the
spectra add. A case reduced this way runs in three steps:

1. **Plan** (:func:`resolve_shard_plan`). The population-wide choices, made
   once from the stored shard rows in electron order: the ``line_grid_policy``
   axis (streamed grid evidence, :mod:`.streamed_line_grid`) and the automatic
   reflection selection on the counter-addressed prefix
   (:mod:`.streamed_selection`). Only shards that reach into the selection
   prefix are read for it.
2. **Score** (:func:`score_history_shard`). One scorer per shard against the
   frozen plan; its additive state (:meth:`~.streamed_scoring.BlockSpectrumScorer.partial`)
   is the shard's spectrum payload, keyed by the plan digest.
3. **Merge** (:func:`merge_shard_spectra`). The partials are absorbed in shard
   order and finalized once (two-beam diffraction, truncation audit, records).

Numerical contract: the result is the streamed route's (:func:`.streamed_scoring.run_case_streamed`)
with ``block_electrons = shard_electrons``, bit for bit, because each shard
commits one block and the merge adds the blocks in the same order. It is
deterministic for a fixed shard size and differs from the joined route
(``run_case`` or the #1387 join) in floating-point summation order and, for
``bin-mean`` lines on the Fourier reduction, in that reduction's per-batch
approximation (within its ``cxr-line-fourier-reduction`` bounds; see
``docs/repo-design/compute/history-shards.md``). The
two population-wide transport steps the join redoes (bunch-centroid timing,
hard-photon direction completion) are skipped, as streaming skips them: no
eligible estimator reads them. A marked ``reduction="shard-sum"`` realization
records the shard size, so these numbers never share an identity with the
joined ones.

Supported cases: those live streaming supports (``streaming_refusal(live=True)``)
on the per-electron core with a fixed electron count, without line roulette.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._cxr_grid_policy import CxrGridToleranceError
from .history_shards import SHARD_TRANSPORT_CORE

#: Private output key recording how a shard-summed result was reduced.
SHARD_SCORING_KEY = "_shard_scoring"
_PLAN_SCHEMA = b"pyrite.shard-scoring-plan.v1\x00"


@dataclass(frozen=True)
class ShardScoringPlan:
    """The population-wide choices every shard scores against.

    ``E_grid`` is the final line axis, ``grid_record``/``grid_pass`` the policy
    grid's provenance (``None`` for an explicit grid), ``selection`` the
    automatic reflection selection's ``(pruned_case, record)`` (``None`` when
    the case selects nothing), and ``digest`` a SHA-256 over the axis and the
    selection that shard payloads carry.
    """

    E_grid: np.ndarray
    grid_record: dict | None
    grid_pass: dict | None
    selection: tuple[dict, dict] | None
    digest: str


def shard_scoring_refusal(case: Mapping[str, Any]) -> str | None:
    """Why ``case`` cannot be scored shard by shard, or ``None``."""
    from .streamed_scoring import streaming_refusal

    if case.get("adaptive_precision") is not None:
        return "shard-summed scoring needs a fixed electron count"
    if case.get("line_roulette") is not None:
        return "line roulette keeps per-electron line state across the population"
    return streaming_refusal(case, live=True)


def refuse_shard_scoring(case: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` before any work when ``case`` cannot be shard-scored."""
    reason = shard_scoring_refusal(case)
    if reason is not None:
        raise ValueError(f"cannot score this case shard by shard: {reason}")


def resolve_shard_plan(
    case: Mapping[str, Any],
    shards: Callable[[], Iterable[Mapping[str, Any]]],
    *,
    distribute: Callable[[list], AbstractContextManager] | None = None,
) -> ShardScoringPlan:
    """Freeze ``case``'s line axis and reflection selection from its shard rows.

    ``shards()`` yields the stored shard rows in electron order; it is called
    once per population pass (the grid pass reads every shard, the selection
    only those that start inside its prefix), so it may load lazily.

    ``distribute(held)``, when given, returns a context in which the
    selection's per-shard pilot scoring runs elsewhere
    (:func:`.part_map.part_mapper`); its results come back in shard order, so
    the plan is the in-process one bit for bit.

    Validation: reflection-yield-tolerance-selector
    """
    from .artifacts import _case_geometry

    refuse_shard_scoring(case)
    E_grid, _, _, n_hat, groove = _case_geometry(case)
    record = grid_pass = None
    if case.get("line_grid_policy") is not None:
        from .streamed_line_grid import resolve_streamed_line_grid

        def feed(consumer):
            for rows in shards():
                consumer(rows)

        E_grid, record, grid_pass = resolve_streamed_line_grid(
            case, None, transport_core=SHARD_TRANSPORT_CORE, n_hat=n_hat, groove=groove, feed=feed
        )
    return _plan_on_axis(case, shards, E_grid, record, grid_pass, distribute)


def extend_shard_plan(
    case: Mapping[str, Any],
    shards: Callable[[], Iterable[Mapping[str, Any]]],
    plan: ShardScoringPlan,
    refusal: CxrGridToleranceError,
    *,
    distribute: Callable[[list], AbstractContextManager] | None = None,
) -> ShardScoringPlan:
    """Extend a refused default bandwidth using the retained history shards (#1243).

    Resolve the wider axis from the same rows and rerun automatic selection
    on its prefix: neither the old selected set nor the old partial spectra
    is valid on the new axis. Explicit bandwidths still raise their refusal.
    """
    from .artifacts import _case_geometry
    from .streamed_line_grid import streamed_fallback_grid

    _, _, _, n_hat, groove = _case_geometry(case)

    def feed(consumer):
        for rows in shards():
            consumer(rows)

    E_grid, record, grid_pass = streamed_fallback_grid(
        case,
        refusal,
        plan.grid_record,
        None,
        transport_core=SHARD_TRANSPORT_CORE,
        n_hat=n_hat,
        groove=groove,
        feed=feed,
    )
    if not float(E_grid[-1]) > float(plan.E_grid[-1]):
        raise refusal from None
    return _plan_on_axis(case, shards, E_grid, record, grid_pass, distribute)


def _plan_on_axis(case, shards, E_grid, record, grid_pass, distribute):
    """Freeze selection and identity on this particular scoring axis."""
    from .streamed_selection import _select_on_blocks, automatic_selection

    selection = None
    if automatic_selection(case):
        inputs = _inputs(case, E_grid)
        from .reflection_cutoff import SELECTION_ROWS

        held = _prefix_shards(shards(), _selection_prefix(case), SELECTION_ROWS)
        with nullcontext() if distribute is None else distribute(held):
            selection = _select_on_blocks(case, inputs, held, SELECTION_ROWS)
    return ShardScoringPlan(E_grid, record, grid_pass, selection, _plan_digest(E_grid, selection))


def score_history_shard(
    case: Mapping[str, Any], rows: Mapping[str, Any], plan: ShardScoringPlan
) -> dict[str, Any]:
    """Score one shard's rows against ``plan``; return its additive spectrum payload.

    The payload holds the scorer's :meth:`~.streamed_scoring.BlockSpectrumScorer.partial`
    state, the shard's line-coverage records and transport counts, and the
    plan digest. Coverage warnings are left to the merge.
    """
    from ..spectrum.cxr._coverage import collect_line_data_coverage
    from .block_transport import _ADDITIVE_COUNTS
    from .oom import _ensure_pool_limit

    refuse_shard_scoring(case)
    _ensure_pool_limit()
    scorer = _scorer(case, plan)
    scorer.report_block_work = False
    _share_case_tables(scorer, plan)
    with collect_line_data_coverage(warn=False) as coverage:
        scorer.add(rows)
    partial = scorer.partial()
    partial.update(
        coverage=list(coverage),
        counts={key: int(rows[key]) for key in _ADDITIVE_COUNTS if key in rows},
        plan=plan.digest,
    )
    return partial


def merge_shard_spectra(
    case: Mapping[str, Any], plan: ShardScoringPlan, partials: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The case's spectrum-phase output from its shard payloads, in electron order.

    Every payload must carry ``plan``'s digest. Totals, audits and depth
    weights add in the given order; line-coverage records are concatenated
    and warned about once.

    Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation
    """
    from ..spectrum.cxr._coverage import collect_line_data_coverage, publish_line_data_coverage

    if not partials:
        raise ValueError("no shard spectra to merge")
    stale = [i for i, partial in enumerate(partials) if partial["plan"] != plan.digest]
    if stale:
        raise ValueError(f"shard spectra {stale} were scored against another plan")
    scorer = _scorer(case, plan)
    counts: dict[str, int] = {}
    for partial in partials:
        scorer.absorb(partial)
        for key, value in partial["counts"].items():
            counts[key] = counts.get(key, 0) + int(value)
    with collect_line_data_coverage() as coverage:
        for partial in partials:
            for entry in partial["coverage"]:
                publish_line_data_coverage(entry)
    return _finish_shard_spectra(scorer, plan, counts, coverage, len(partials))


def _finish_shard_spectra(scorer, plan, counts, coverage, shards):
    """Finalize either a retained or an incrementally folded set of partials."""
    out = scorer.result(
        Ne=counts["Ne"],
        n_backscattered=counts.get("n_backscattered", 0),
        n_missed=counts.get("n_missed", 0),
        line_coverage=coverage,
        diagnostic_grid=plan.grid_record,
    )
    out[SHARD_SCORING_KEY] = {
        "plan_digest": plan.digest,
        "shards": shards,
        "grid_pass": plan.grid_pass,
    }
    return out


def run_case_shard_scored(
    case,
    shard_electrons: int | None = None,
    *,
    shards: Sequence[Mapping[str, Any]] | None = None,
    transport_core: str = SHARD_TRANSPORT_CORE,
    record_timing=False,
) -> dict[str, Any]:
    """In-process shard-summed run: transport, plan, score and merge every shard.

    ``shard_electrons`` defaults to the case's ``reduction="shard-sum"``
    realization; ``shards`` (as :func:`.history_shards.transport_history_shard`
    returned them, in electron order) skips transport. The result is what
    the Dask executor produces for the same marked case.
    """
    from ..._device_constants import case_constants_scope
    from ..realization import case_scoring
    from .history_shards import refuse_unshardable, shard_ranges, transport_history_shard
    from .timing import phase_clock
    from .transport_options import _spectrum_stage_start, _spectrum_work

    if case_scoring(case) == "mixed-gpu":
        raise ValueError("mixed-gpu scoring requires ShardedDaskExecutor")
    size = _shard_size(case, shard_electrons)
    refuse_shard_scoring(case)
    core = refuse_unshardable(case, transport_core)
    clock = phase_clock(record_timing)
    transport_started = clock() if shards is None else None
    # One case scope: shards reuse staged tables and line preparations (#2012).
    with scoring_scope(case), case_constants_scope():
        if shards is None:
            shards = [
                transport_history_shard(case, start, stop, transport_core=core)
                for start, stop in shard_ranges(case, size)
            ]

        retained = shards

        def read_shards():
            return iter(retained)

        spectrum_started = clock()
        _spectrum_stage_start("shard grid preparation")
        plan = resolve_shard_plan(case, read_shards)
        setup_seconds = clock() - spectrum_started
        while True:
            partials = []
            for rows in retained:
                _spectrum_work("shard scoring", len(partials), "shards")
                partials.append(score_history_shard(case, rows, plan))
            try:
                _spectrum_stage_start("shard reduction")
                reduction_started = clock()
                out = merge_shard_spectra(case, plan, partials)
            except CxrGridToleranceError as refusal:
                # Do not retain old-axis partials during another grid/score pass.
                partials.clear()
                refusal.__traceback__ = None
                _spectrum_stage_start("shard grid extension")
                setup_started = clock()
                plan = extend_shard_plan(case, read_shards, plan, refusal)
                setup_seconds += clock() - setup_started
            else:
                break
    if record_timing:
        finished = clock()
        out["_t_spectrum"] = finished - spectrum_started
        out["_t_spectrum_setup"] = setup_seconds
        out["_t_reduction"] = finished - reduction_started
        if transport_started is not None:
            out["_t_transport"] = spectrum_started - transport_started
            out["_transport_histories"] = sum(shard["Ne"] for shard in retained)
    return out


def _shard_size(case, shard_electrons):
    from ..realization import case_reduction

    realization = case_reduction(case)
    if realization is None:
        if shard_electrons is None:
            raise ValueError("shard_electrons is required for an unmarked case")
        return int(shard_electrons)
    if shard_electrons is not None and int(shard_electrons) != realization.shard_electrons:
        raise ValueError(
            f"shard_electrons={shard_electrons} conflicts with the case's shard-sum "
            f"realization ({realization.shard_electrons})"
        )
    size = realization.shard_electrons
    assert size is not None  # a shard-sum realization always records its size
    return size


def route_shard_sum(run_case):
    """Route a ``reduction="shard-sum"`` case's ``run_case`` here: its realization fixes the shards.

    Joined scoring would store joined numbers under the shard-sum identity.
    """
    from functools import wraps

    @wraps(run_case)
    def routed(case, *args, **kwargs):
        from .. import runner
        from ..realization import case_reduction

        if case_reduction(case) is None:
            return run_case(case, *args, **kwargs)
        if kwargs.get("finite_screen") is not None:
            raise ValueError("finite_screen requires joined histories, not shard-sum")
        if len(args) > 1 or any(
            kwargs.get(key) is not None for key in ("observation_directions", "trajectory_capture")
        ):
            raise ValueError("a shard-sum realization has no directions or trajectory capture")
        core = kwargs.get("transport_core", "auto")
        core = SHARD_TRANSPORT_CORE if core == "auto" else core
        record_timing = args[0] if args else kwargs.get("record_timing", False)
        return run_case_shard_scored(
            case, transport_core=core, record_timing=runner._TIMING or record_timing
        )

    return routed


def scoring_scope(case):
    """The spectrum backend of a marked case's realization; CPU when unmarked."""
    from ..realization import case_realization, realization_context
    from .history_shards import _unmarked_cpu_scope

    return (
        realization_context(case) if case_realization(case) is not None else _unmarked_cpu_scope()
    )


def _inputs(case, E_grid) -> dict[str, Any]:
    from .artifacts import _case_geometry

    _, E_brem, _, n_hat, groove = _case_geometry(case)
    return dict(
        E_grid=E_grid,
        E_brem=E_brem,
        n_hat=n_hat,
        groove=groove,
        Ne_lines=case["Ne"],
        Ne_brem=case["Ne_brem"],
    )


def _scorer(case, plan: ShardScoringPlan):
    from .streamed_scoring import BlockSpectrumScorer

    return BlockSpectrumScorer(case, _inputs(case, plan.E_grid), selection=plan.selection)


def _share_case_tables(scorer, plan: ShardScoringPlan) -> None:
    """Give ``scorer`` the case's table cache for ``plan`` when a case scope is open.

    The streamed route keeps one scorer, and so one table cache, for all of a
    case's blocks; shards scored inside one :func:`.._device_constants.case_constants_scope`
    share the cache the same way (#2012). Keyed by the plan digest, so an
    extended axis never reads the old axis's tables.
    """
    from ..._device_constants import active_case_constants

    scope = active_case_constants()
    if scope is not None:
        scorer.table_cache = scope.table_cache(
            ("shard-scorer-tables", plan.digest), lambda: scorer.table_cache
        )


def _selection_prefix(case) -> int:
    """Electrons the automatic selection reads at most (``PrefixSelectingScorer.prefix``)."""
    from .reflection_cutoff import SELECTION_HISTORIES

    return min(max(int(case["Ne"]), int(case["Ne_brem"])), SELECTION_HISTORIES)


def _prefix_shards(shards: Iterable[Mapping[str, Any]], prefix: int, rows: int) -> list:
    """The leading shards :class:`.streamed_selection.PrefixSelectingScorer` would hold.

    It holds blocks until one reaches an electron at or past the history cap
    ``prefix``, or the held rows reach the row budget ``rows`` (#1368), and
    selects on all of them (their summed ``Ne`` is the selection header's).
    """
    from .cone_split_strata import has_copy_rows
    from .electron_blocks import _electron_ids, family_row_counts

    held, count = [], 0
    for block in shards:
        ids = _electron_ids(block)
        if ids.size == 0 and not has_copy_rows(block):
            continue
        held.append(block)
        count += int(family_row_counts(block, prefix).sum())
        if (ids.size and int(ids.max()) >= prefix) or count >= rows:
            break
    return held


def _plan_digest(E_grid, selection) -> str:
    """SHA-256 of what shards score against: the axis and the selected reflection set.

    The grid record is provenance only, and carries operational telemetry (its
    speed-cache ``hit``/``miss``) that differs between processes.
    """
    digest = hashlib.sha256(_PLAN_SCHEMA)
    digest.update(np.ascontiguousarray(E_grid, dtype=np.float64).tobytes())
    if selection is not None:
        pruned, chosen = selection
        layers = pruned.get("layer_radiators") or []
        hkls = [pruned.get("hkl_list")] + [
            None if layer is None else layer.get("hkl_list") for layer in layers
        ]
        digest.update(_canonical({"hkls": hkls, "record": chosen}).encode())
    return digest.hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=_plain, separators=(",", ":"))


def _plain(value):
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    if isinstance(value, tuple | set | frozenset):
        return list(value)
    return repr(value)
