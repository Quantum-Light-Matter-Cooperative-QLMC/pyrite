"""Exact-mass roulette over primary histories for incoherent line scoring (#879).

Each primary's line mass ``m_i = sum w pi / a_w`` comes from a pass with no grid
reduction. That pass also fills the truncation audit, so line-yield statistics
and guards stay analog. The pilot's masses fix one threshold, then every later
primary is scored surely or with probability ``floor`` and weight ``1/floor``,
from a uniform keyed only on the case seed and primary ID. A primary with no
surviving line has zero contribution everywhere and is skipped. The strata reuse
the production scorers unchanged, so CPU, CUDA and every route share one estimator.

Validation: line-scoring-roulette
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import sqrt
from typing import Any

import numpy as np

from ..._backend import _to_cpu
from ..._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette, reference_roulette_band
from ..spectrum.cxr._kernels import _SEG_ARRAYS
from .electron_blocks import _electron_ids, _take

_DRAW_SALT = np.uint64(0x4C494E45524F554C)  # "LINEROUL": apart from transport streams
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
#: Audit sums a screen pass adds to the caller's truncation audit.
_AUDIT_SUMS = (
    "line_mass",
    "mass_above",
    "mass_below",
    "electron_mass",
    "mass_above_extension",
    "band_mass",
)
#: Caller audit settings a screen pass shares: lines up to the ceiling are
#: charged, and the extension ladder is summed (#1243).
_AUDIT_SETTINGS = ("ceiling_eV", "extension_stops_eV", "band_eV")


def roulette_uniforms(seed: int, primaries) -> np.ndarray:
    """Uniforms in ``[0, 1)`` keyed on (seed, primary), for any block or order.

    Validation: line-scoring-roulette
    """
    ids = np.asarray(primaries, dtype=np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        state = np.uint64(seed & 0xFFFFFFFFFFFFFFFF) ^ _DRAW_SALT
        x = state + _GOLDEN * (ids + np.uint64(1))
        x = (x ^ (x >> np.uint64(30))) * _MIX1
        x = (x ^ (x >> np.uint64(27))) * _MIX2
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) * 2.0**-53


def _rows_of(segments: Mapping[str, Any], rows: np.ndarray) -> dict[str, Any]:
    """Whole-primary rows; original IDs and scalar normalization stay unchanged."""
    view = dict(segments)
    for field in _SEG_ARRAYS:
        if field in view:
            view[field] = _take(view[field], rows)
    return view


class LineScreen:
    """One line population's masses, threshold and draws, across all its blocks.

    Blocks must hold whole primaries in ascending ID order, as transport and
    replay produce them. Rescoring a block after an allocation retry overwrites
    that block's per-primary state with the same values.

    Validation: line-scoring-roulette
    """

    def __init__(self, case: Mapping[str, Any], n_electrons: int):
        self.policy = LineRoulette.from_dict(case["line_roulette"])
        self.policy.validate_case(case)
        self.split_primary = self.policy.model == SPLIT_ROULETTE_MODEL
        if self.split_primary and case.get("cone_split") is None:
            raise ValueError("split-primary line roulette requires cone_split")
        if case.get("cone_split") is not None and not self.split_primary:
            raise ValueError("cone_split requires split-primary line roulette")
        if case.get("reflection_selection") is not None:
            if case.get("adaptive_precision") is not None:
                raise ValueError("reflection selection with line roulette requires fixed counts")
            if case.get("mosaic_mc_sampling") is not None:
                raise ValueError("reflection selection with line roulette refuses sampled mosaic")
        self.seed = int(case["seed"])
        self.n = int(n_electrons)
        self.mass = np.zeros(self.n)
        self.probability = np.ones(self.n)
        self.kept = np.zeros(self.n, dtype=bool)
        self.rows = np.zeros(self.n, dtype=np.int64)
        self.threshold: float | None = None
        self._grid = None
        self._tables: dict = {}
        self.reference_band = reference_roulette_band(case)
        self.production_mass = None if self.reference_band is None else np.zeros(self.n)
        self._production_grid: np.ndarray | None = None

    def _screen(
        self,
        batch,
        audit_band,
        caller=None,
        *,
        table_cache=None,
        screen_grid=None,
        n_electrons=None,
    ) -> dict[str, Any]:
        from .. import runner

        n_electrons = self.n if n_electrons is None else n_electrons
        if screen_grid is None:
            if self._grid is None:
                # The batched table cache keys on this array's identity.
                self._grid = np.array(audit_band, dtype=float)
            screen_grid = self._grid
        audit = {
            "start_eV": audit_band[0],
            "stop_eV": audit_band[1],
            "n_electrons": n_electrons,
            "mass_only": True,
        }
        if caller is not None:
            audit.update({key: caller[key] for key in _AUDIT_SETTINGS if key in caller})
        with np.errstate(over="ignore", divide="ignore"):
            runner._cxr_for_segments(
                batch.segments,
                screen_grid,
                batch.case,
                batch.n_hat,
                batch.abs_layers,
                batch.groove,
                coherent=False,
                Ne=n_electrons,
                table_cache=self._tables if table_cache is None else table_cache,
                truncation_audit=audit,
            )
        return audit

    def _resolve_threshold(self) -> None:
        pilot = self.mass[: self.policy.pilot_histories]
        self.threshold = float(np.quantile(pilot, 1.0 - self.policy.keep_fraction))

    def _select(self, primaries: np.ndarray) -> None:
        """Set each primary's probability and draw, given its exact mass."""
        policy = self.policy
        later = primaries[primaries >= policy.pilot_histories]
        if later.size and self.threshold is None:
            self._resolve_threshold()
        self.probability[primaries] = 1.0
        # A zero reference mass is not proof of a zero production contribution:
        # tabulation and resonance windows can differ. Keep it surely in v2.
        self.kept[primaries] = (
            True if self.reference_band is not None else self.mass[primaries] > 0.0
        )
        if not later.size:
            return
        low = later[(self.mass[later] > 0.0) & (self.mass[later] < self.threshold)]
        self.probability[low] = policy.floor
        self.kept[low] = roulette_uniforms(self.seed, low) < policy.floor

    def score(self, batch) -> np.ndarray:
        """The reweighted line spectrum of one block of whole primaries."""
        if batch.case.get("reflection_selection") is not None:
            raise ValueError(
                "line roulette with reflection selection needs selected production parts"
            )
        return self.score_parts(batch, (batch.case,))

    def score_parts(self, batch, cases: Iterable[Mapping[str, Any]]) -> np.ndarray:
        """Screen all additive line parts before selecting any primary.

        The parts must partition one incoherent line tally on the same rows,
        grid and normalization. Each primary has one draw shared by all parts.
        Call once per whole-primary block, not once per reflection chunk.
        The selection reference, grid resolution and monitor remain analog.
        """
        parts = tuple(cases)
        if not parts:
            raise ValueError("line roulette requires at least one line part")
        if self.split_primary:
            from .split_line_roulette import score_split_block

            if len(parts) != 1 or parts[0] is not batch.case:
                raise ValueError("split-primary line roulette requires one native line domain")
            return score_split_block(self, batch)
        # The original single-case path can reuse its coupling tables. Separate
        # reflection chunks use bounded, local caches, as selection does.
        single = len(parts) == 1 and parts[0] is batch.case
        grid = np.asarray(_to_cpu(batch.energy_eV), dtype=float)
        caller = batch.truncation_audit
        band = (
            (caller["start_eV"], caller["stop_eV"])
            if caller is not None
            else (float(grid[0]), float(grid[-1]))
        )
        ids = np.asarray(_electron_ids(batch.segments))
        in_population = ids < self.n
        primaries, counts = np.unique(ids[in_population], return_counts=True)
        audit = self._measure_block(batch, parts, band, caller, primaries, single=single)
        self.rows[primaries] = counts
        self._select(primaries)
        spectrum = self._score_selected(batch, parts, ids, in_population, single=single)
        # Do not commit the analog audit before all selected parts succeed.
        # An allocation retry must not charge a failed attempt a second time.
        if caller is not None:
            for key in _AUDIT_SUMS:
                if key in audit and (key != "electron_mass" or "n_electrons" in caller):
                    caller[key] = caller.get(key, 0.0) + audit[key]
        return np.zeros(grid.shape) if spectrum is None else spectrum

    @staticmethod
    def _store_masses(destination, primaries, audit):
        masses = audit.get("electron_mass")
        destination[primaries] = (
            0.0 if masses is None else np.asarray(_to_cpu(masses), dtype=float)[primaries]
        )

    def _measure_block(self, batch, parts, band, caller, primaries, *, single):
        """Return only the production audit, never merge the reference sums into it."""
        if self.reference_band is None:
            audit = self._screen_parts(batch, parts, band, caller, single=single)
            self._store_masses(self.mass, primaries, audit)
            return audit
        if not single or self.production_mass is None:
            raise ValueError("reference-band line roulette requires a single fixed line domain")
        reference = self._screen(batch, self.reference_band)
        self._store_masses(self.mass, primaries, reference)
        if self._production_grid is None:
            self._production_grid = np.array(band, dtype=float)
        elif tuple(self._production_grid) != tuple(band):
            raise ValueError(
                "reference-band line roulette needs a fresh screen after axis extension"
            )
        audit = self._screen(
            batch,
            band,
            caller,
            screen_grid=self._production_grid,
            table_cache={},
        )
        self._store_masses(self.production_mass, primaries, audit)
        return audit

    def _scoring_audit(self, batch):
        """Match the analog production keep window, without changing its audit."""
        caller = batch.truncation_audit
        if caller is None or (self.reference_band is None and "ceiling_eV" not in caller):
            return {}
        # Both estimator models must honor the production ceiling keep window.
        # Each weighted stratum gets a private audit, never committed to caller.
        return {
            "truncation_audit": {
                key: caller[key] for key in ("start_eV", "stop_eV", "ceiling_eV") if key in caller
            }
        }

    def _screen_parts(self, batch, parts, band, caller, *, single):
        if single:
            return self._screen(batch, band, caller)
        total = {}
        for case in parts:
            audit = self._screen(replace(batch, case=case), band, caller, table_cache={})
            for key in _AUDIT_SUMS:
                if key in audit:
                    total[key] = total.get(key, 0.0) + audit[key]
        return total

    def _score_selected(self, batch, parts, ids, in_population, *, single):
        from .. import runner

        strata = []
        for weight, members in (
            (1.0, self.kept & (self.probability == 1.0)),
            (1.0 / self.policy.floor, self.kept & (self.probability < 1.0)),
        ):
            rows = np.flatnonzero(in_population & members[np.minimum(ids, self.n - 1)])
            if rows.size:
                strata.append((weight, rows))
        spectrum = None
        for case in parts:
            tables = batch.table_cache if single else {}
            for weight, rows in strata:
                part = runner._cxr_for_segments(
                    _rows_of(batch.segments, rows),
                    batch.energy_eV,
                    case,
                    batch.n_hat,
                    batch.abs_layers,
                    batch.groove,
                    coherent=False,
                    Ne=self.n,
                    table_cache=tables,
                    **self._scoring_audit(batch),
                )
                part = part if weight == 1.0 else part * weight
                spectrum = part if spectrum is None else spectrum + part
        return spectrum

    def _mass_uncertainty(self, total: float, added: float, masses=None) -> dict[str, float | None]:
        """Estimated whole-profile mass RSEs, relative to the analog mass.

        For independent primary histories, Var(sum m_i) is estimated by N
        times their sample variance. The exact conditional roulette variance
        adds to this by the law of total variance. These are plug-in
        diagnostics, not a stopping rule or a per-bin error; they are not
        a coverage guarantee under adaptive stopping.
        """
        masses = self.mass if masses is None else masses
        analog = float(self.n * np.var(masses, ddof=1)) if self.n > 1 else None
        return {
            "analog_mass_variance": analog,
            "mass_rse_analog": None if total <= 0 or analog is None else sqrt(analog) / total,
            "mass_rse_roulette": None if total <= 0 else sqrt(added) / total,
            "mass_rse_combined": (
                None if total <= 0 or analog is None else sqrt(analog + added) / total
            ),
        }

    def _production_record(self) -> dict[str, Any]:
        """Production masses evaluated with the reference decisions, not a new draw."""
        masses = self.production_mass
        if masses is None:
            return {}
        culled = self.probability < 1.0
        total = float(masses.sum())
        added = float((1.0 / self.probability[culled] - 1.0) @ masses[culled] ** 2)
        return {
            "scoring_band_eV": (
                None if self._production_grid is None else self._production_grid.tolist()
            ),
            "production_line_mass_analog": total,
            "production_line_mass_estimate": float(
                masses[self.kept] @ (1.0 / self.probability[self.kept])
            ),
            "production_added_mass_variance": added,
            **{
                f"production_{key}": value
                for key, value in self._mass_uncertainty(total, added, masses).items()
            },
        }

    def record(self) -> dict[str, Any]:
        """Provenance and the conditional variance of the summed line mass.

        Whole-profile masses sum photons/sr over incident primaries, including
        profile tails beyond the axis. Both analog and added variances are
        in (photons/sr)^2. Divide by N^2 for the variance of a per-primary mean.
        """
        culled = self.probability < 1.0
        estimate = float(self.mass[self.kept] @ (1.0 / self.probability[self.kept]))
        total = float(self.mass.sum())
        added = float((1.0 / self.probability[culled] - 1.0) @ self.mass[culled] ** 2)
        return {
            **self.policy.to_dict(),
            "threshold": self.threshold,
            "screen_band_eV": None if self._grid is None else self._grid.tolist(),
            "primaries": self.n,
            "primaries_scored": int(self.kept.sum()),
            "primaries_at_floor": int(culled.sum()),
            "primaries_zero_mass": int(np.count_nonzero(self.mass == 0.0)),
            "rows": int(self.rows.sum()),
            "rows_scored": int(self.rows[self.kept].sum()),
            "line_mass_analog": total,
            "mass_units": "photons/sr",
            "mass_normalization": "whole-profile sum over incident primaries",
            "line_mass_estimate": estimate,
            "added_mass_variance": added,
            **self._mass_uncertainty(total, added),
            **self._production_record(),
        }


def line_screen_for(case: Mapping[str, Any], n_electrons: int) -> LineScreen | None:
    """The case's screen, else ``None``: analog scoring takes the unchanged path."""
    if case.get("line_roulette") is None:
        return None
    return LineScreen(case, n_electrons)


__all__ = ["LineScreen", "line_screen_for", "roulette_uniforms"]
