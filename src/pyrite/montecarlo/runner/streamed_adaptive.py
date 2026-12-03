"""Streamed adaptive cases scored from the monitored pass (#1280, #1397).

An adaptive case streams through its monitored adaptive transport
(:func:`.block_transport.transport_monitored_blocks`). The stopping monitor
reads each chunk; a chunk containing a stop or brem freeze is replayed on its
prefix ``[start, cut)``; an energy-range replay restarts at electron 0. The
chunks the driver keeps are exactly the realized population, so a sink fed
those chunks sees what the fixed case at the realized ``(Ne, Ne_brem)``
transports. Two routes (:func:`adaptive_route`):

- ``single`` (explicit grid): the monitored pass scores its kept chunks. The
  realized counts are unknown until the stop, so blocks are scored at a
  provisional power-of-two count ``L >= max_histories``: every estimator's
  electron filter passes every kept row, and its ``sum / L`` is exact. At the
  stop the totals are renormalized by ``L / Ne`` and ``L / Ne_brem``
  (:meth:`.streamed_scoring.BlockSpectrumScorer.result`). A chunk past the
  brem freeze scores lines only. One transport.
- ``measure`` (``line_grid_policy``, cascades, line roulette, or
  :data:`MONITORED_PASS` off): the #1280 measure-only pass, then the fixed
  streamed route with its own grid pass: two or three transports. Folding
  the policy grid's evidence into the monitored pass was measured slower
  than its separate grid pass on an RTX 5080 (#1397, jobs 15587-15598).
- ``predicted`` (#1461): a ``measure`` case whose only reason is its policy
  grid, run in integer blocks without block restart. If the realized-pair
  memo (:mod:`.adaptive_pair_memo`) predicts the pair and the speed cache
  holds that pair's grid, the monitored pass scores its kept chunks on that
  grid at the predicted fixed counts. Chunks are capped at the fixed route's
  block boundaries (``chunk_bound``) and joined into exactly its blocks, so
  the scorer, its truncation audit and any prefix selection see the fixed
  route's blocks. At the stop the realized pair must equal the prediction.
  If it does not, or the axis's truncation audit refuses, the fixed route
  runs as under ``measure``, one scoring pass more. One transport on a hit.
  ``_adaptive_route["pair_memo"]`` reports ``hit``, ``miss`` (no memo entry),
  ``grid-miss`` (no cached grid), ``mismatch``, ``refused`` (this run or an
  earlier one; later runs do not predict) or ``off``.

Every sink commits a kept chunk once: a fresh sink state per pass
(``begin_pass``), and a scoring allocator OOM rolls the sink back and
rescores a host copy of the chunk (:func:`commit_once`).
"""

from collections.abc import Mapping
from contextlib import nullcontext
from numbers import Integral
from typing import Any

#: Score explicit-grid cases in the monitored pass (#1397).
#: ``False`` keeps the #1280 measure-only route: a same-revision A/B arm.
MONITORED_PASS = True


def provisional_count(limit: int) -> int:
    """The smallest power of two at or above ``limit`` (and at least 1)."""
    return 1 << max(int(limit) - 1, 0).bit_length()


def adaptive_route(case: Mapping[str, Any]) -> str:
    """``"single"`` or ``"measure"`` for an adaptive ``case`` (module doc)."""
    if not MONITORED_PASS or case.get("secondary_threshold_eV") is not None:
        return "measure"  # cascades keep their #1240 route
    if case.get("line_roulette") is not None:
        return "measure"  # the roulette sizes per-primary state by the population
    if case.get("line_grid_policy") is not None:
        return "measure"  # the grid needs the whole population (#1001)
    return "single"


def commit_once(add, block, owner=None) -> None:
    """``add(block)`` once; a device allocator OOM rolls ``owner`` back and adds host rows.

    ``owner`` (optional) has ``snapshot()``/``restore(state)``.
    """
    from ..._backend import is_device_array
    from .. import runner
    from .oom import _drop_traceback_locals
    from .pool import _admit_host_segments
    from .recovery import _host_block

    state = None if owner is None else owner.snapshot()
    try:
        add(block)
        return
    except Exception as error:
        if not runner._is_gpu_oom(error) or not is_device_array(block.get("L_ang")):
            raise
        _drop_traceback_locals(error)
        error.__traceback__ = None
    if owner is not None:
        owner.restore(state)
    runner.BACKEND.release_memory()
    _admit_host_segments()
    host = _host_block(block)
    del block
    runner.BACKEND.release_memory()
    add(host)


def _merge_chunks(blocks: list):
    """Join ``blocks``; a device allocator OOM joins host copies of them instead.

    The chunks and their joined copy are resident together during the join,
    which :func:`commit_once` does not cover. ``blocks`` is rewritten in place
    on the fallback, so the device chunks are released before the host join.
    """
    from ..._backend import is_device_array
    from .. import runner
    from .block_transport import merge_electron_blocks
    from .oom import _drop_traceback_locals
    from .pool import _admit_host_segments
    from .recovery import _host_block

    try:
        return merge_electron_blocks(blocks)
    except Exception as error:
        device = any(is_device_array(block.get("L_ang")) for block in blocks)
        if not runner._is_gpu_oom(error) or not device:
            raise
        _drop_traceback_locals(error)
        error.__traceback__ = None
    runner.BACKEND.release_memory()
    _admit_host_segments()
    for index, block in enumerate(blocks):
        blocks[index] = _host_block(block)
    del block
    runner.BACKEND.release_memory()
    return merge_electron_blocks(blocks)


def _fixed_template(case, limit):
    """The requested case as a fixed case at ``limit`` electrons of both populations."""
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    fixed.update(Ne=int(limit), Ne_brem=int(limit))
    return fixed


def _max_histories(case) -> int:
    from .adaptive import Precision

    return int(Precision.from_dict(case["adaptive_precision"]).max_histories)


class MonitoredScoringSink:
    """Score the monitored pass's kept chunks at a provisional count (``single``).

    Adaptive chunks are small (:class:`.stream_sizing.AdaptiveChunkPlan`), and
    scoring each one alone cost more than the transport the single pass saves
    (#1397, RTX 5080 job 15605). With an integer ``block_electrons`` the kept
    chunks are therefore joined (:func:`.block_transport.merge_electron_blocks`,
    the retained route's join) into blocks of at least that many electrons
    before :meth:`add`. A joined block never straddles the brem freeze: the
    buffer is scored first when the next chunk lies on the other side. A
    memory-sized run (:class:`.stream_sizing.MemoryBlockSizer`) has no fixed
    span and scores each chunk alone.

    ``coverage`` (the run's line-data-coverage list, when set) is cleared at
    each pass: an energy-range replay discards the earlier pass's scorer, so
    its records must not count twice.
    """

    def __init__(self, case, limit, block_electrons=None):
        from .artifacts import _case_geometry

        self.count = provisional_count(limit)
        self.case = _fixed_template(case, self.count)
        E_grid, E_brem, _, n_hat, groove = _case_geometry(self.case)
        self.inputs = dict(E_grid=E_grid, E_brem=E_brem, n_hat=n_hat, groove=groove)
        self.span = int(block_electrons) if isinstance(block_electrons, Integral) else None
        self.coverage: list | None = None
        self.scorer: Any = None
        self.passes = 0
        self._monitor: Any = None
        self._buffer: list = []
        self._buffered = self._seen = 0
        self._buffer_lines_only = False

    def begin_pass(self, monitor) -> None:
        from .streamed_selection import block_scorer

        def brem_stop():
            return getattr(monitor, "brem_count", None)

        inputs = dict(
            self.inputs,
            Ne_lines=self.count,
            Ne_brem=self.count,
            provisional=True,
            brem_stop=brem_stop,
        )
        self.scorer = block_scorer(self.case, inputs)
        self.passes += 1
        self._monitor = monitor
        self._buffer, self._buffered, self._seen = [], 0, 0
        if self.coverage is not None:
            self.coverage.clear()

    def __call__(self, block) -> None:
        if self.span is None:
            commit_once(self.scorer.add, block, self.scorer)
            return
        start = self._seen
        self._seen += int(block["Ne"])
        frozen = getattr(self._monitor, "brem_count", None)
        lines_only = frozen is not None and start >= frozen
        if self._buffer and lines_only != self._buffer_lines_only:
            self.finish()
        self._buffer.append(block)
        self._buffered += int(block["Ne"])
        self._buffer_lines_only = lines_only
        if self._buffered >= self.span:
            self.finish()

    def finish(self) -> None:
        """Score the buffered chunks as one block (the pass's last, short one at the stop)."""
        from .block_transport import merge_electron_blocks

        if not self._buffer:
            return
        block = merge_electron_blocks(self._buffer)
        self._buffer, self._buffered = [], 0
        commit_once(self.scorer.add, block, self.scorer)

    def result(self, realized, counts, line_coverage) -> dict[str, Any]:
        from .streamed_selection import PrefixSelectingScorer

        population = (int(realized["Ne"]), int(realized["Ne_brem"]))
        kwargs = dict(
            Ne=int(counts["Ne"]),
            n_backscattered=int(counts["n_backscattered"]),
            n_missed=int(counts["n_missed"]),
            line_coverage=line_coverage,
            population=population,
        )
        if isinstance(self.scorer, PrefixSelectingScorer):
            kwargs["realized_case"] = realized
        return self.scorer.result(**kwargs)


class PredictedScoringSink:
    """Score the monitored pass's kept chunks as the fixed route's blocks (``predicted``).

    ``fixed`` is the requested case at the predicted ``(Ne, Ne_brem)`` and
    ``E_grid``/``grid_record`` its cached policy grid. The fixed route scores
    ``[0, n)``, ``n = max(Ne, Ne_brem)``, in blocks ``[kB, (k + 1)B)`` of the
    integer ``block_electrons`` ``B``. :meth:`chunk_bound` keeps every
    monitored chunk inside one of those blocks, and :meth:`__call__` joins a
    block's chunks (:func:`.block_transport.merge_electron_blocks`) before
    scoring it. Chunks past ``n`` (a realized count above the prediction) are
    dropped; that run is a mismatch and rescored.
    """

    def __init__(self, fixed, E_grid, grid_record, block_electrons):
        from .artifacts import _case_geometry

        self.case, self.grid_record = fixed, grid_record
        _, E_brem, _, n_hat, groove = _case_geometry(fixed)
        self.inputs = dict(
            E_grid=E_grid,
            E_brem=E_brem,
            n_hat=n_hat,
            groove=groove,
            Ne_lines=int(fixed["Ne"]),
            Ne_brem=int(fixed["Ne_brem"]),
        )
        self.span = int(block_electrons)
        self.n = max(self.inputs["Ne_lines"], self.inputs["Ne_brem"])
        self.coverage: list | None = None
        self.scorer: Any = None
        self.passes = 0
        self._buffer: list = []
        self._seen = 0

    def begin_pass(self, monitor) -> None:
        from .streamed_selection import block_scorer

        del monitor  # exact counts: no provisional brem freeze to read
        self.scorer = block_scorer(self.case, self.inputs)
        self.passes += 1
        self._buffer, self._seen = [], 0
        if self.coverage is not None:
            self.coverage.clear()

    def chunk_bound(self, start: int) -> int:
        """The end of the fixed-route block holding electron ``start``."""
        if start >= self.n:
            return start + self.span
        return min((start // self.span + 1) * self.span, self.n)

    @property
    def complete(self) -> bool:
        """Whether exactly the fixed route's ``[0, n)`` has been scored."""
        return self._seen == self.n and not self._buffer

    def __call__(self, block) -> None:
        start = self._seen
        self._seen += int(block["Ne"])
        if start >= self.n:
            return
        self._buffer.append(block)
        if self._seen % self.span == 0 or self._seen == self.n:
            self._flush()

    def _flush(self) -> None:
        from ..spectrum.cxr._coverage import collect_line_data_coverage

        blocks, self._buffer = self._buffer, []
        block = blocks[0] if len(blocks) == 1 else _merge_chunks(blocks)
        del blocks

        def add(rows):
            # One transactional collector per attempt, as the fixed route.
            with collect_line_data_coverage():
                self.scorer.add(rows)

        commit_once(add, block, self.scorer)

    def result(self, counts, line_coverage) -> dict[str, Any]:
        return self.scorer.result(
            Ne=int(counts["Ne"]),
            n_backscattered=int(counts["n_backscattered"]),
            n_missed=int(counts["n_missed"]),
            line_coverage=line_coverage,
            diagnostic_grid=self.grid_record,
        )


class _MeasureOnly:
    """The #1280 measure-only sink: keeps nothing, counts the monitored passes."""

    def __init__(self):
        self.passes = 0

    def begin_pass(self, monitor) -> None:
        self.passes += 1

    def __call__(self, block) -> None:
        del block


def _monitored_pass(case, transport_core, sink, block_electrons):
    """Run the monitored adaptive transport into ``sink``; the realized fixed case and record.

    Validation: adaptive-sample-size-stopping
    """
    from . import _transport_case
    from .stream_checkpoint import SnapshotState, checkpoint_pass

    owner = SnapshotState(lambda: sink.passes, lambda state: setattr(sink, "passes", state))
    with checkpoint_pass(case, "adaptive", owner):
        tp = _transport_case(
            case,
            transport_core=transport_core,
            keep_segments_on_device=True,
            block_consumer=sink,
            block_electrons=block_electrons,
        )
    sampling = dict(tp["adaptive_sampling"])
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    fixed.update(Ne=int(tp["Ne_lines"]), Ne_brem=int(tp["Ne_brem"]))
    return fixed, sampling, tp


def run_adaptive_streamed(case, block_electrons, *, transport_core="auto", spill=None):
    """Stream an adaptive ``case`` on its :func:`adaptive_route` (module doc).

    Returns :func:`.streamed_scoring.run_case_streamed`'s output, with the
    monitor's ``adaptive_sampling`` and ``_adaptive_route`` naming the route
    and its transport count.

    Validation: adaptive-sample-size-stopping
    """
    from .recovery import RECOVERY_KEYS
    from .streamed_scoring import score_fixed_streamed

    route, memo = adaptive_route(case), None
    if route == "single":
        from ..spectrum.cxr._coverage import collect_line_data_coverage
        from .oom import _ensure_pool_limit

        _ensure_pool_limit()
        sink = MonitoredScoringSink(case, _max_histories(case), block_electrons)
        sized = not isinstance(block_electrons, Integral)
        # Same scoped allocator cap as the fixed streamed route.
        with (
            block_electrons.pool_limit() if sized else nullcontext(),
            collect_line_data_coverage() as line_coverage,
        ):
            sink.coverage = line_coverage
            fixed, sampling, tp = _monitored_pass(case, transport_core, sink, block_electrons)
            sink.finish()
        out = sink.result(fixed, tp["segs"], line_coverage)
        out.update({key: tp[key] for key in RECOVERY_KEYS if key in tp})
        transports = sink.passes
    else:
        memo = _memo_state(case, block_electrons, transport_core)
        out = None
        if isinstance(memo, tuple):
            route = "predicted"
            out, fixed, sampling, transports, memo = _predicted_pass(
                case, transport_core, block_electrons, *memo
            )
        else:
            sink = _MeasureOnly()
            fixed, sampling, tp = _monitored_pass(case, transport_core, sink, block_electrons)
            transports = sink.passes
        if out is None:
            out = score_fixed_streamed(
                fixed, block_electrons, transport_core=sampling["transport_core"], spill=spill
            )
            transports += _fixed_transports(out)
        if memo is not None:
            from .adaptive_pair_memo import record_pair

            record_pair(
                case, transport_core, fixed["Ne"], fixed["Ne_brem"], refused=memo == "refused"
            )
    from .adaptive_roulette import reconcile_roulette_precision

    out["adaptive_sampling"] = reconcile_roulette_precision(sampling, out, case=case)
    out["_adaptive_route"] = {
        "route": "streamed",
        "scoring": route,
        # Full-population transports; each energy-range replay is a pass.
        "transports": transports,
    }
    if memo is not None:
        out["_adaptive_route"]["pair_memo"] = memo
    return out


def _fixed_transports(out) -> int:
    """Transports :func:`.streamed_scoring.score_fixed_streamed` ran for ``out``."""
    grid_pass = out.get("_streamed_line_grid_pass") or {}
    return (
        1
        + grid_pass.get("grid_transports", bool(grid_pass.get("transported")))
        # A refused default axis reruns its passes on the extension (#1243).
        + grid_pass.get("fallback_transports", 0)
    )


def _memo_state(case, block_electrons, transport_core):
    """The ``predicted`` route's ``(fixed, E_grid, grid_record)``, or its memo state.

    ``None`` when the case is outside the memo (not a policy-grid-only
    ``measure`` case); else ``"off"`` (memory-sized blocks or block restart),
    ``"refused"`` (an earlier run's audit refused the predicted axis),
    ``"miss"`` or ``"grid-miss"``.
    """
    from .stream_checkpoint import checkpointing

    if (
        adaptive_route(case) != "measure"
        or not MONITORED_PASS
        or case.get("line_grid_policy") is None
        # Cascades and line roulette stay on ``measure`` whatever their grid.
        or case.get("secondary_threshold_eV") is not None
        or case.get("line_roulette") is not None
        or case.get("cone_split") is not None
    ):
        return None
    if not isinstance(block_electrons, Integral) or checkpointing():
        return "off"
    from .adaptive_pair_memo import axis_refused, predicted_pair
    from .cxr_grid import cached_policy_cxr_grid

    if axis_refused(case, transport_core):
        return "refused"
    pair = predicted_pair(case, transport_core)
    if pair is None:
        return "miss"
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    fixed.update(Ne=pair[0], Ne_brem=pair[1])
    hit = cached_policy_cxr_grid(fixed)
    return "grid-miss" if hit is None else (fixed, *hit)


def _predicted_pass(case, transport_core, block_electrons, predicted, E_grid, grid_record):
    """Score the monitored pass on the predicted grid: ``(out, fixed, sampling, transports, memo)``.

    ``out`` is ``None`` on a mismatch or truncation refusal; the caller then
    scores the realized ``fixed`` case on the fixed route.

    Validation: adaptive-sample-size-stopping
    """
    from ..._cxr_grid_policy import CxrGridToleranceError
    from ..spectrum.cxr._coverage import collect_line_data_coverage
    from .oom import _ensure_pool_limit
    from .recovery import RECOVERY_KEYS

    _ensure_pool_limit()
    sink = PredictedScoringSink(predicted, E_grid, grid_record, block_electrons)
    out, memo = None, "mismatch"
    with collect_line_data_coverage() as line_coverage:
        sink.coverage = line_coverage
        fixed, sampling, tp = _monitored_pass(case, transport_core, sink, block_electrons)
        pair = (fixed["Ne"], fixed["Ne_brem"])
        if pair == (predicted["Ne"], predicted["Ne_brem"]) and sink.complete:
            try:
                out, memo = sink.result(tp["segs"], line_coverage), "hit"
            except CxrGridToleranceError:
                memo = "refused"  # the fixed route extends the axis (#1243)
        if out is None:
            line_coverage.clear()  # the rescore publishes its own records
    if out is not None:
        out["_streamed_line_grid_pass"] = {
            "transported": False,
            "evidence_bytes": 0,
            "spilled": False,
            "spill_peak_bytes": 0,
            "fallback_transports": 0,
        }
        out.update({key: tp[key] for key in RECOVERY_KEYS if key in tp})
    return out, fixed, sampling, sink.passes, memo
