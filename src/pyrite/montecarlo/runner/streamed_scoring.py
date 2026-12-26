"""Additive spectrum scoring over whole-electron blocks (#186, #611).

:class:`BlockSpectrumScorer` sums the incoherent line, characteristic,
continuum and per-history transition-radiation estimators over disjoint
whole-electron row blocks. Each is a track-length sum normalized by a fixed
electron count, so blocks add; only the floating-point summation order differs
from scoring the joined population. Artifact replay
(:func:`.artifacts.stream_spectrum_from_artifact`) feeds it blocks read from
disk; :func:`run_case_streamed` feeds it live transport blocks and keeps none of
them, so peak memory follows the block size rather than the electron count.

Live streaming skips the two population-wide host steps of the joined block
path (:func:`.block_transport.finalize_population_fields`): bunch-centroid
timing, because every eligible estimator is invariant to a per-electron time
offset (it is a common phase inside one electron's flight groups), and the
re-completion of hard-photon directions, which no eligible estimator reads.

Secondary, pair and positron cascades stream too (#923): their RNG is
lineage-addressed, so a primary block runs each history's whole cascade
exactly as the joined run does. Pair cascades still complete hard-photon
directions inside each block, since conversion consumes them.
"""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter
from typing import Any, Literal

import numpy as np

from ..._device_access import guard_runner_entry
from ..._physics_fallback import FallbackAudit
from .absorption_pruning import (
    copy_sink,
    final_continuum_pruning,
    final_lines,
    line_pruning_session,
    merge_sinks,
    new_sink,
    pruning_output,
)
from .fallbacks import measure_block_fallbacks

#: Case keys whose spectra need every segment at once. A measured reflection
#: selection (#1173) measures shell yields over every segment before it stops.
#: Full-fiber CXR (#1483) streams (#1490): its roll-averaged lines
#: (:func:`.fiber_emission.fiber_lines`) and matched continuum
#: (:func:`.fiber_emission.fiber_emission_tables`) are linear in electrons and
#: reached through the same line and continuum seams as the retained route.
STREAM_REFUSED_KEYS = (
    "coherent_emission",
    "cxr_stokes",
    "temporal_profile",
    "photon_transport",
    "reflection_selection",
)

#: Further case keys live streaming refuses (#611): the diagnostic line-grid
#: derivation, the channeling zone join, GDF beams, and transition radiation
#: (electron-block transport refuses it; artifact replay still streams it).
#: Cascades stream since #923; non-windowed ``line_grid_policy`` grids since
#: #1001; adaptive electron counts since #1280 (:func:`adaptive_refusal`).
LIVE_STREAM_REFUSED_KEYS = (
    "transition_radiation",
    "_diagnostic_line_grid",
    "channeling",
    "gdf_source",
)


def adaptive_refusal(case: Mapping[str, Any]) -> str | None:
    """Why an adaptive ``case`` keeps the retained route, or ``None`` (#1280).

    Streamed adaptive scoring is the fixed case at the realized pair. Automatic
    reflection selection streams on the electron prefix (#1281,
    :mod:`.streamed_selection`); per-bin batch means read every realized
    segment and keep the retained route.
    """
    precision = case.get("adaptive_precision")
    if precision is None:
        return None
    if precision.get("batch_means_band_eV") is not None:
        return "adaptive batch means need every segment at once"
    return None


def _streaming_case(case: Mapping[str, Any]) -> Mapping[str, Any]:
    """``case`` without its automatic selection, which the streamed scorer applies."""
    if (case.get("reflection_selection") or {}).get("automatic"):
        return {key: value for key, value in case.items() if key != "reflection_selection"}
    return case


def _split_streaming_refusal(case: Mapping[str, Any], *, live: bool) -> str | None:
    """Validate combined split-primary roulette streaming admission."""
    if case.get("cone_split") is not None and case.get("line_roulette") is not None:
        from ..._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette

        try:
            policy = LineRoulette.from_dict(case["line_roulette"])
            if policy.model != SPLIT_ROULETTE_MODEL:
                return "cone_split requires split-primary line roulette"
            policy.validate_case(case)
        except (TypeError, ValueError) as error:
            return str(error)
        if not live:
            return "split-primary line roulette: artifact replay is not qualified"
    return None


def streaming_refusal(case: Mapping[str, Any], *, live: bool = False) -> str | None:
    """Why ``case`` cannot be scored in whole-electron blocks, or ``None``."""
    if case.get("cherenkov") is not None:
        return "cherenkov needs complete joined histories"
    if (reason := _split_streaming_refusal(case, live=live)) is not None:
        return reason
    if case.get("reflection_selection") is not None and case.get("line_roulette") is not None:
        if case.get("adaptive_precision") is not None:
            return "reflection selection with line roulette requires fixed counts"
        if case.get("mosaic_mc_sampling") is not None:
            return "reflection selection with line roulette refuses sampled mosaic"
    if case.get("entry_sampling") is not None:
        return "entry-sampling scramble batch means need every segment at once"
    for key in STREAM_REFUSED_KEYS:
        if key == "reflection_selection" and (case.get(key) or {}).get("automatic"):
            continue
        if case.get(key):
            return f"{key} needs every segment at once"
    transition = case.get("transition_radiation")
    if transition is not None and transition["coherence"] == "bunch":
        return "bunch transition radiation needs every history at once"
    if live:
        for key in LIVE_STREAM_REFUSED_KEYS:
            if case.get(key) is not None:
                return f"{key} is not supported by live streamed scoring"
        if (reason := adaptive_refusal(case)) is not None:
            return reason
        from .streamed_line_grid import policy_streaming_refusal

        return policy_streaming_refusal(case)
    return None


class BlockSpectrumScorer:
    """Accumulate one case's additive spectra over whole-electron blocks.

    ``inputs`` holds the spectrum inputs: ``E_grid`` (final), ``E_brem``,
    ``n_hat``, ``groove``, ``Ne_lines`` and ``Ne_brem``. Every block passed to
    :meth:`add` must hold complete electrons with global electron indices;
    rows of electrons at or past an estimator's population are ignored by that
    estimator, exactly as in the joined scoring.

    ``selection`` (``(pruned_case, record)``, #1281) scores the lines of an
    automatic selection's set in admitted reflection chunks, and the continuum
    with that set's lattice share removed, as the retained route does.
    """

    def __init__(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
        selection: tuple[Mapping[str, Any], dict] | None = None,
    ):
        from .cxr_grid import cxr_truncation_audit
        from .dtr_emission import dtr_scoring_case
        from .emission_adapters import select_emission
        from .lattice_share import continuum_case
        from .line_roulette import line_screen_for
        from .stream_sizing import ScoringBatchTuner
        from .streamed_recovery import EscapeScoringRecovery, RowScoringRecovery

        case = dtr_scoring_case(case, inputs["E_grid"], inputs["n_hat"])
        self.case = _streaming_case(case)
        self.selection = None if selection is None else selection[1]
        self.line_case = self.case if selection is None else _streaming_case(selection[0])
        # The continuum removes the selected set's lattice share, as retained does.
        self.brem_case = (
            self.case
            if selection is None
            else continuum_case(case, self.selection, pruned_case=selection[0])
        )
        case = self.case
        self.fallbacks = FallbackAudit(
            case.get("allow_physics_fallback", False), case.get("physics_fallbacks", ())
        )
        target = inputs.get("segment_target")
        self.tuner = ScoringBatchTuner.for_backend() if target == "auto" else None
        self.segment_target = target
        self.row_recovery = RowScoringRecovery()
        self.escape_recovery = EscapeScoringRecovery()
        self._restage_continuum = False
        self.emission = select_emission(case)
        self.emission.preflight(case, streaming=True)
        self.E_grid, self.E_brem = inputs["E_grid"], inputs["E_brem"]
        self.n_hat, self.groove = inputs["n_hat"], inputs["groove"]
        self.Ne_lines, self.Ne_brem = inputs["Ne_lines"], inputs["Ne_brem"]
        self.audit = cxr_truncation_audit(case, self.E_grid, n_electrons=self.Ne_lines)
        self.line_screen = line_screen_for(case, self.Ne_lines)
        from .fiber_emission import streamed_table_cache

        self.table_cache: dict = streamed_table_cache(case)
        from .diffracted_brem import DiffractedDepthAccumulator

        self.diffracted = DiffractedDepthAccumulator(case, self.E_grid, self.n_hat)
        from .cone_split_strata import SplitTally

        self.split = SplitTally(case) if case.get("cone_split") is not None else None
        self.pruning = new_sink()
        self.totals: tuple | None = None
        self.n_segments = 0
        self.report_block_work = True
        self.n_layers = 1
        # Single-pass adaptive scoring (#1397): ``Ne_lines``/``Ne_brem`` are a
        # provisional power-of-two count, and ``brem_stop()`` the brem freeze.
        self.provisional = bool(inputs.get("provisional", False))
        self._brem_stop = inputs.get("brem_stop")
        if self.provisional and (self.audit is not None or self.line_screen is not None):
            # Both size per-electron state by the line population; only an
            # explicit grid (no audit) and analog lines score provisionally.
            raise ValueError("provisional scoring needs an explicit grid and analog lines")

    @measure_block_fallbacks
    def add(self, segs: Mapping[str, Any]) -> None:
        """Score one whole-electron block and add it to the running totals.

        Validation: diffracted-characteristic-radiation
        """
        from .transport_options import _spectrum_work

        if self.report_block_work:
            _spectrum_work("block scoring", self.n_segments, "segment rows")
        target = (self.tuner.chosen or self.tuner.seed) if self.tuner else self.segment_target
        if target and len(segs["L_ang"]) > target:
            self._score_batches(segs, target)
            return
        if self.line_screen is not None and self.line_screen.split_primary:
            from .split_line_roulette import split_stream_transaction

            with split_stream_transaction(self, segs):
                self._add(segs)
        else:
            self._add(segs)

    def _score_batches(self, segs, target):
        from .electron_blocks import iter_sized_electron_blocks

        # A failed later slice can trigger replay of the entire transport block.
        state = self.snapshot()
        tuner = self.tuner if len(segs["L_ang"]) >= 2 * target else None

        def batch_rows():
            return tuner.target if tuner is not None else target

        try:
            for part in iter_sized_electron_blocks(segs, batch_rows):
                if tuner is None or tuner.chosen:
                    self._add(part)
                    continue
                start = perf_counter()
                self._add(part)
                tuner = tuner.observe(len(part["L_ang"]), perf_counter() - start)
            if tuner is not None:
                self.tuner = tuner
        except Exception:
            self.restore(state)
            raise

    def _add(self, segs: Mapping[str, Any]) -> None:
        from . import _segments_on_device
        from .cone_split_strata import has_copy_rows
        from .emission_adapters import EmissionBatch
        from .streamed_recovery import stage_continuum_rows

        rows = int(segs["L_ang"].shape[0])
        if rows == 0 and not has_copy_rows(segs):
            # A missed/killed block still belongs to the split transport tally.
            if self.split is not None:
                self.split.add(segs)
            return
        self.n_layers = int(segs.get("n_layers", 1))
        case = self.case
        lines_only = self._past_brem_freeze(segs)
        block = _segments_on_device(segs)
        batch = EmissionBatch(
            block,
            self.E_grid,
            case,
            self.n_hat,
            case.get("abs_layers"),
            self.groove,
            electron_limit=self.Ne_lines,
            table_cache=self.table_cache,
            truncation_audit=self.audit,
            line_screen=self.line_screen,
        )
        brem_batch = replace(batch, electron_limit=self.Ne_brem)
        spec = self._lines(batch, source_rows=segs)
        if lines_only:
            # A whole block past the brem freeze adds nothing to the brem
            # population: its estimators would score zero rows (#1397).
            self._commit(
                (
                    spec,
                    np.zeros(self.E_grid.shape),
                    np.zeros(self.E_brem.shape),
                    np.zeros(self.E_grid.shape),
                ),
                segs,
                rows,
            )
            return
        # Diffracted brem (#1166) and Kossel lines (#1176) are track-length sums
        # over a fixed electron count: blocks add their depth weights, and the
        # two-beam mode is solved once in :meth:`result`.
        self.diffracted.add(block, self.Ne_brem)
        characteristic = self.row_recovery.evaluate(
            self.emission.characteristic, brem_batch, "spec_characteristic"
        )
        brem = None
        fallback_snapshot = self.fallbacks.snapshot()
        if not self._restage_continuum:
            from .. import runner
            from .oom import _drop_traceback_locals

            try:
                with final_continuum_pruning(case, self.pruning):
                    brem = self.emission.continuum.evaluate(
                        replace(
                            brem_batch,
                            case=self.brem_case,
                            energy_eV=self.E_brem,
                            segments={**block, "_stream_escape_recovery": self.escape_recovery},
                        ),
                        "brem_wide",
                    ).values
            except Exception as error:
                if not runner._is_gpu_oom(error):
                    raise
                _drop_traceback_locals(error)
                error.__traceback__ = None
                self.fallbacks.restore(fallback_snapshot)
                self._restage_continuum = True
        if self._restage_continuum:
            # Drop line staging before retrying BremsLib's full-background
            # interpolation state; do not change the continuum reduction order.
            from .. import runner

            del batch, brem_batch, block
            from ..._device_constants import drop_case_constants

            drop_case_constants()
            runner.BACKEND.release_memory()
            continuum = EmissionBatch(
                {
                    **stage_continuum_rows(segs, self.Ne_brem),
                    "_stream_escape_recovery": self.escape_recovery,
                },
                self.E_brem,
                self.brem_case,
                self.n_hat,
                case.get("abs_layers"),
                self.groove,
                electron_limit=self.Ne_brem,
            )
            with final_continuum_pruning(case, self.pruning):
                brem = self.emission.continuum.evaluate(continuum, "brem_wide").values
        self._commit((spec, characteristic, brem, self._transition(segs)), segs, rows)

    def _commit(self, parts, segs, rows) -> None:
        if self.totals is None:  # FP64 block sums, like the retained route (#1313)
            self.totals = tuple(np.asarray(part, dtype=np.float64) for part in parts)
        else:
            self.totals = tuple(
                total + part for total, part in zip(self.totals, parts, strict=True)
            )
        self.n_segments += rows
        if self.split is not None and segs is not None:
            self.split.add(segs)  # after the block's totals: a retry never double-counts

    def _past_brem_freeze(self, segs) -> bool:
        """Whether every electron of a provisional block lies past the brem freeze.

        Monitored chunks never straddle the freeze: one containing it is
        replayed on its prefix (:func:`.block_transport.transport_monitored_blocks`).
        """
        frozen = None if self._brem_stop is None else self._brem_stop()
        if frozen is None:
            return False
        from ..._backend import _to_cpu

        record = segs.get("cone_split")
        if record is not None:
            first = int(record["electron_start"])
            last = first + int(segs["Ne"]) - 1
        else:
            ids = segs["elec_id"]
            first, last = int(_to_cpu(ids.min())), int(_to_cpu(ids.max()))
        if last < frozen:
            return False
        if first < frozen:
            raise RuntimeError(f"streamed block [{first}, {last}] straddles the brem freeze")
        return True

    def snapshot(self):
        """State :meth:`restore` rolls a failed :meth:`add` back to (#1397 commit-once)."""
        from .electron_blocks import snapshot_audit

        diffracted = self.diffracted
        return (
            self.totals,
            self.n_segments,
            self.n_layers,
            snapshot_audit(self.audit),
            (
                diffracted.dbr,
                {key: list(line) for key, line in diffracted.lines.items()},
                diffracted.edges,
            ),
            self.fallbacks.snapshot(),
            None if self.split is None else self.split.snapshot(),
            copy_sink(self.pruning),
            self.tuner,
        )

    def restore(self, state) -> None:
        """Undo every :meth:`add` since ``state`` (:meth:`snapshot`).

        A durable state saved before #1568 has no pruning record; its run
        cannot have opted in, so it restores an empty one.
        """
        from .electron_blocks import restore_audit

        state = tuple(state)
        if len(state) > 8:
            self.tuner = state[8]
        pruning = state[7] if len(state) > 7 else new_sink()
        totals, segments, layers, audit, diffracted, fallbacks, split = state[:7]
        self.pruning = copy_sink(pruning)
        self.totals, self.n_segments, self.n_layers = totals, segments, layers
        restore_audit(self.audit, audit)
        self.diffracted.dbr, self.diffracted.lines, self.diffracted.edges = diffracted
        self.fallbacks.restore(fallbacks)
        if self.split is not None:
            self.split.restore(split)

    def partial(self) -> dict[str, Any]:
        """This scorer's additive state on the host, for another scorer's :meth:`absorb`.

        A history shard (#1395) scores its electron range with its own scorer
        and ships this; the merge absorbs the shards in electron order.
        """
        from .electron_blocks import audit_sums

        diffracted = self.diffracted
        return dict(
            totals=self.totals,
            n_segments=self.n_segments,
            n_layers=self.n_layers,
            audit=audit_sums(self.audit),
            diffracted=(
                diffracted.dbr,
                {key: list(line) for key, line in diffracted.lines.items()},
                diffracted.edges,
            ),
            fallbacks=self.fallbacks.snapshot(),
            split=None if self.split is None else self.split.snapshot(),
            absorption_pruning=copy_sink(self.pruning),
        )

    def absorb(self, partial: Mapping[str, Any]) -> None:
        """Add a :meth:`partial` of a later, disjoint electron range.

        Totals add exactly as :meth:`add` commits a block, so absorbing
        one-block partials in order equals streaming those blocks bit for bit.
        """
        from .electron_blocks import merge_audit

        if partial["totals"] is not None:
            self._commit(partial["totals"], None, int(partial["n_segments"]))
            self.n_layers = int(partial["n_layers"])
        merge_audit(self.audit, partial["audit"])
        self.diffracted.absorb(*partial["diffracted"])
        self.fallbacks.absorb(partial["fallbacks"])
        if self.split is not None and partial.get("split") is not None:
            self.split.absorb(partial["split"])
        if partial.get("absorption_pruning") is not None:
            merge_sinks(self.pruning, partial["absorption_pruning"])

    def _renormalize(self, realized):
        """``x -> x * L / realized`` for the provisional count ``L`` (exact ``x * L``)."""
        provisional = float(self.Ne_lines)
        return lambda values: np.asarray(values, dtype=np.float64) * provisional / realized

    def _lines(self, batch, *, source_rows):
        """The block's incoherent lines; a selected set scores in admitted chunks.

        Both routes return host arrays, like the other block totals: the
        result adds host diffracted spectra to them (#1281, CUDA job 13652).
        """
        if self.selection is None:
            batch = _fixed_prism_batch(batch, source_rows)
            with line_pruning_session(self.case, self.pruning), final_lines():
                return self.emission.cxr.evaluate(batch, "spec").values
        from .reflection_cutoff import _selected_spectrum, roulette_selected_spectrum

        if batch.line_screen is not None:
            return roulette_selected_spectrum(self.line_case, batch, self.selection)
        evaluate = self.emission.cxr.evaluate
        # Selection finished on its prefix before the blocks: this score is final.
        with line_pruning_session(self.case, self.pruning), final_lines():
            return _selected_spectrum(
                self.line_case,
                lambda pilot: evaluate(replace(batch, case=pilot, table_cache={}), "spec").values,
                self.E_grid,
            )

    def _transition(self, segs):
        """Per-history TR of one block, normalized by ``Ne_brem``; zeros when off."""
        if self.case.get("transition_radiation") is None:
            # Off: skip the optical-response import (optional dependencies).
            return np.zeros(self.E_grid.shape)
        from .transition_emission import block_transition_spectrum

        return block_transition_spectrum(self.case, segs, self.E_grid, self.n_hat, self.Ne_brem)

    def result(
        self,
        *,
        Ne: int,
        n_backscattered: int,
        n_missed: int,
        line_coverage,
        diagnostic_grid=None,
        population=None,
    ) -> dict[str, Any]:
        """The spectrum-phase output from the accumulated totals and counts.

        ``population`` (``(Ne_lines, Ne_brem)``, provisional scoring only,
        #1397) renormalizes the provisional power-of-two count to the realized
        one: blocks were scored as ``sum / L``, exactly, so ``x * L / Ne``
        differs from scoring by ``Ne`` only in the final rounding.

        Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation,
        adaptive-sample-size-stopping
        """
        from .cxr_grid import check_cxr_truncation
        from .transport_options import _spectrum_stage_start

        _spectrum_stage_start("block reduction")

        case, E_grid, E_brem = self.case, self.E_grid, self.E_brem
        if self.totals is None:  # no segment at all: every estimator is zero
            spec, spec_characteristic = np.zeros(E_grid.shape), np.zeros(E_grid.shape)
            brem_wide, spec_transition = np.zeros(E_brem.shape), None
        else:
            spec, spec_characteristic, brem_wide, spec_transition = self.totals
        dbr, kossel = self.diffracted.spectra()
        if population is not None:
            lines, brem = (self._renormalize(int(n)) for n in population)
            spec, dbr, kossel = lines(spec), brem(dbr), brem(kossel)
            spec_characteristic, brem_wide = brem(spec_characteristic), brem(brem_wide)
            spec_transition = None if spec_transition is None else brem(spec_transition)
        spec, spec_characteristic = spec + dbr, spec_characteristic + kossel
        truncation = None if self.audit is None else check_cxr_truncation(case, self.audit)
        out = dict(
            line_data_coverage=line_coverage,
            E_grid=E_grid,
            spec=spec,
            spec_characteristic=spec_characteristic,
            brem=np.interp(E_grid, E_brem, brem_wide),
            E_grid_brem=E_brem,
            brem_wide=brem_wide,
            eta=n_backscattered / Ne,
            hit_frac=1.0 - n_missed / Ne,
            n_segments=self.n_segments,
            crystal=case["crystal"],
            E0_keV=case["E0_keV"],
        )
        if self.tuner is not None:
            out["_stream_scoring_tuning"] = dict(
                rows=self.tuner.chosen or self.tuner.seed, samples=len(self.tuner.costs)
            )
        if case.get("channeling") is not None:
            from .channeling_emission import rescore_channeling_spectrum

            # CR is one deterministic ensemble source per case, never a block sum.
            out["spec_channeling"] = rescore_channeling_spectrum(case, E_grid, self.n_hat)
        if case.get("transition_radiation") is not None:
            out["spec_transition"] = (
                np.zeros(E_grid.shape) if spec_transition is None else spec_transition
            )
        if diagnostic_grid is not None:
            out["line_grid_diagnostic"] = diagnostic_grid
            if case.get("line_grid_policy") is not None:
                out["line_grid_resolved"] = (
                    diagnostic_grid
                    if truncation is None
                    else {**diagnostic_grid, "truncation_audit": truncation}
                )
        if self.line_screen is not None:
            out["line_roulette"] = self.line_screen.record()
        if self.split is not None:
            out["cone_split"] = self.split.record()
        from .lattice_share import lattice_share_outputs

        out.update(lattice_share_outputs(self.brem_case, self.n_layers))
        out.update(pruning_output(case, self.pruning))
        if self.selection is not None:
            out["reflection_selection"] = self.selection
        if events := self.fallbacks.events():
            out["physics_fallbacks"] = events
        if (isolation := self.case.get("photon_reflection_isolation")) is not None:
            out["photon_reflection_isolation"] = isolation
        return out


def _fixed_prism_batch(batch, source_rows):
    """Use the fused query only for resident, fixed-grid CXR line blocks."""
    from .. import runner

    if runner.BACKEND.name != "cuda" or not runner.BACKEND.is_array(source_rows["L_ang"]):
        return batch
    case = batch.case
    segments = batch.segments
    if (
        batch.abs_layers is not None
        or batch.groove is not None
        or batch.truncation_audit is not None
        or batch.line_screen is not None
        or segments.get("_stream_escape_recovery") is not None
        or segments.get("crystal_width_ang") is None
        or segments.get("crystal_height_ang") is None
        or any(
            case.get(key) is not None
            for key in ("line_grid_policy", "reflection_selection", "cxr_fiber", "cone_split")
        )
    ):
        return batch
    from ..spectrum._prism_exit_cuda import blocked_prism_exit

    return replace(batch, segments={**segments, "_cxr_prism_exit": blocked_prism_exit})


@guard_runner_entry
def run_case_streamed(
    case,
    block_electrons: Any,
    *,
    transport_core: str = "auto",
    spill: Any = None,
    checkpoint_dir: Any = None,
    segment_target: int | Literal["auto"] | None = None,
) -> dict[str, Any]:
    """Opt-in live streamed form of :func:`.run_case` for additive spectra (#611).

    Transports ``[0, max(Ne, Ne_brem))`` in electron blocks of
    ``block_electrons`` (a count, or a :class:`.stream_sizing.MemoryBlockSizer`)
    and scores and releases each block as soon as it finishes. Fixed-count
    lockstep uses whole canonical RNG blocks up to the requested limit, with
    a possible short tail. A ``line_grid_policy`` grid is first
    resolved by a transport pass of its own
    (:func:`.streamed_line_grid.resolve_streamed_line_grid`, spilling under
    ``spill``, a :class:`.line_grid_spill.GridSpillPolicy` or ``None`` for its
    default) unless the speed cache holds it. The spectra equal :func:`.run_case`'s up to
    floating-point summation order; transport counts are exact. Cases outside
    :func:`streaming_refusal` (``live=True``) raise ``ValueError`` before any
    transport.

    An adaptive case (#1280, #1397) runs the monitored adaptive transport
    first (:func:`.streamed_adaptive.run_adaptive_streamed`). With an explicit
    grid the monitored pass scores its kept chunks and no other transport
    runs. Otherwise (a ``line_grid_policy`` grid, a cascade or line roulette)
    the pass only measures, and the fixed case at the realized ``(Ne,
    Ne_brem)`` streams as above, with its own grid pass. Counter-addressed
    streams make that the population the retained adaptive route scores;
    ``adaptive_sampling`` is the monitor's record.

    ``segment_target`` subdivides final scoring into whole-history batches
    independently of transport. ``"auto"`` times completed batches and chooses
    a target per run. It requires fixed counts without cone splitting
    or line roulette. The checkpoint commit unit remains a transport block.

    ``checkpoint_dir`` enables private block restart; the environment variable
    ``PYRITE_STREAM_CHECKPOINT_DIR`` supplies its default. Repeating the same
    request resumes committed blocks of the adaptive, bounded-grid and scoring
    passes. Successful completion removes partial state. Currently requires
    fixed reflections, a grid needing no individual lines, and a policy grid
    for adaptive cases. Line-scoring roulette and cascades are refused.
    Use a trusted local directory for restart state. See the streamed-scoring design.

    Validation: adaptive-sample-size-stopping
    """
    if segment_target is not None:
        if segment_target != "auto" and (type(segment_target) is not int or segment_target <= 0):
            raise ValueError("stream_block_segments must be a positive integer or auto")
        if any(
            case.get(k) is not None for k in ("adaptive_precision", "line_roulette", "cone_split")
        ):
            raise ValueError(
                "stream_block_segments requires fixed counts without roulette or cone splitting"
            )

    reason = streaming_refusal(case, live=True)
    if reason is not None:
        raise ValueError(f"cannot stream this case's spectra: {reason}")
    from ..realization import effective_core_pin
    from .fiber_emission import history_pass_tables
    from .stream_checkpoint import checkpoint_run

    with (
        checkpoint_run(
            case, block_electrons, effective_core_pin() or transport_core, checkpoint_dir
        ),
        history_pass_tables(case),
    ):
        if case.get("adaptive_precision") is not None:
            from .streamed_adaptive import run_adaptive_streamed

            return run_adaptive_streamed(
                case, block_electrons, transport_core=transport_core, spill=spill
            )
        return score_fixed_streamed(
            case,
            block_electrons,
            transport_core=transport_core,
            spill=spill,
            segment_target=segment_target,
        )


def score_fixed_streamed(case, block_electrons, *, transport_core, spill=None, segment_target=None):
    """Stream a fixed-count ``case`` (the fixed route of :func:`run_case_streamed`).

    A defaulted ``resonance-population`` axis that its audit refuses is
    extended as on the retained route (#1243): the streamed pair of passes
    reruns on the fallback axis, which is resolved from its own grid pass
    because no transport is kept. Stable RNG addresses give each rerun
    the same histories, so the result is the retained route's rescore up to
    summation order. Each extension costs up to two transports, recorded as
    ``_streamed_line_grid_pass["fallback_transports"]``.

    Validation: adaptive-sample-size-stopping, line-grid-resonance-bandwidth
    """
    from ..._cxr_grid_policy import CxrGridToleranceError
    from .artifacts import _case_geometry
    from .oom import _ensure_pool_limit

    E_grid, E_brem, _, n_hat, groove = _case_geometry(case)
    grid_record = grid_pass = None
    # Same allocator cap as the joined spectrum phase.
    _ensure_pool_limit()

    sized = not isinstance(block_electrons, int)
    with block_electrons.pool_limit() if sized else nullcontext():
        grid_options = dict(transport_core=transport_core, n_hat=n_hat, groove=groove, spill=spill)
        if case.get("line_grid_policy") is not None:
            from .streamed_line_grid import resolve_streamed_line_grid

            # Pass 1 of 2: the grid needs the whole line population (#1001).
            E_grid, grid_record, grid_pass = resolve_streamed_line_grid(
                case, block_electrons, **grid_options
            )
        fallback_transports = 0
        while True:
            inputs = dict(
                E_grid=E_grid,
                E_brem=E_brem,
                n_hat=n_hat,
                groove=groove,
                segment_target=segment_target,
                Ne_lines=case["Ne"],
                Ne_brem=case["Ne_brem"],
            )
            try:
                out, tp = _score_streamed_pass(
                    case, inputs, block_electrons, transport_core, grid_record
                )
                break
            except CxrGridToleranceError as refusal:
                from .streamed_line_grid import streamed_fallback_grid

                stop = float(E_grid[-1])
                E_grid, grid_record, fallback_pass = streamed_fallback_grid(
                    case, refusal, grid_record, block_electrons, **grid_options
                )
                if not float(E_grid[-1]) > stop:
                    raise refusal from None
                fallback_transports += 1 + int(
                    fallback_pass.get("grid_transports", bool(fallback_pass["transported"]))
                )
    if grid_pass is not None:
        out["_streamed_line_grid_pass"] = {
            **grid_pass,
            "fallback_transports": fallback_transports,
        }
    from .recovery import RECOVERY_KEYS

    out.update({key: tp[key] for key in RECOVERY_KEYS if key in tp})
    return out


def _score_streamed_pass(case, inputs, block_electrons, transport_core, grid_record):
    """One scoring transport on ``inputs["E_grid"]``: ``(out, tp)``.

    Raises :class:`~pyrite._cxr_grid_policy.CxrGridToleranceError` when the
    axis's truncation audit refuses it.
    """
    from ..._device_constants import case_constants_scope
    from ..spectrum.cxr._coverage import collect_line_data_coverage
    from . import _announce_transport_pass, _transport_case
    from .stream_checkpoint import SnapshotState, checkpoint_pass
    from .streamed_selection import block_scorer

    scorer = block_scorer(case, inputs)
    _announce_transport_pass("scoring")
    with collect_line_data_coverage() as line_coverage:

        def restore(state):
            scorer.restore(state[0])
            line_coverage[:] = state[1]

        owner = SnapshotState(lambda: (scorer.snapshot(), line_coverage), restore)
        # Immutable scoring inputs stay staged for the pass, not per block (#2012).
        identity = (case, inputs["E_grid"], inputs.get("segment_target"))
        with case_constants_scope(), checkpoint_pass(identity, "scoring", owner):
            tp = _transport_case(
                case,
                transport_core=transport_core,
                block_electrons=block_electrons,
                block_consumer=scorer.add,
                keep_segments_on_device=True,
            )
    counts = tp["segs"]
    out = scorer.result(
        Ne=int(counts["Ne"]),
        n_backscattered=int(counts["n_backscattered"]),
        n_missed=int(counts["n_missed"]),
        line_coverage=line_coverage,
        diagnostic_grid=grid_record,
    )
    return out, tp
