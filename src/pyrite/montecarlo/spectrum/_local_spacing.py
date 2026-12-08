"""Rasterize per-resonance spacing requests before feature-window planning."""

from typing import Any

import numpy as np

from ..._cxr_grid_policy import CxrGridToleranceError, shape_spacing_factor
from ..._cxr_windows import FeatureSeed

LOCAL_SPACING_SOURCE = "pxr-local"


def plan_local_spacing(
    blocks,
    *,
    start_eV: float,
    stop_eV: float,
    floor_spacing_eV: float,
    max_spacing_eV: float,
    halo_limit: float,
    bin_eV: float = 100.0,
    core_widths: float,
    core_fraction: float,
    shape_rtol: float | None = None,
    grading_cap_eV: float | None = None,
) -> tuple[list[FeatureSeed], dict[str, Any]]:
    """Energy-dependent spacing: fine only where narrow lines resonate.

    Each line narrower than ``max_spacing_eV`` needs nodes no farther apart
    than its first-zero width ``w`` (``h <= pi / a_w`` integrates its
    ``sinc**2`` exactly on a uniform grid, ledger row ``line-grid-sinc-convergence``),
    but only within a halo ``D = w / (pi**2 halo_limit)``: beyond each edge the
    line keeps at most ``halo_limit`` of its mass, ``2 halo_limit`` in total
    (:func:`sincsq_upper_tail_bound`),
    which is all a coarser sampling there can misplace. Required spacings are
    quantised to ``floor_spacing_eV * 2**k``, with ``floor_spacing_eV`` the
    case's global sinc-Nyquist step, so lines the global rule already lets alias
    (their weight is inside its aliased-weight budget) are held to that floor
    rather than refined further. Bins of ``bin_eV`` take the finest level any
    overlapping halo asks for; runs of equal level become one seed each.

    A spacing join inside a line's core breaks the uniform-grid exactness: at
    ``h ~ w`` its error decays only like ``w / (2 pi**2 d)`` with the distance
    ``d`` to the join, and a population concentrated near one join exceeds the
    1e-3 intrinsic-source budget (fresh-context verification, #192). So every
    line narrower than twice the backbone -- including those wider than it,
    which get no halo -- also asks for ``h <= w / 2`` within ``core_widths * w``
    of its resonance. That lowers node-quadrature join error but bounds no join
    term (joins between finer levels remain inside a core), so the policy
    requires ``bin-mean`` quadrature, whose bin means telescope to the exact
    integral at any spacing.

    Assumptions: no weighting beyond the population itself -- every
    sub-backbone line is resolved within its halo, so this is at least as fine
    as the uniform step around every line that step resolves. The required
    ``bin-mean`` quadrature makes integrated yield independent of the axis;
    line-shape effects are measured on identical trajectories
    (:func:`pyrite.energy_grid.bandwidth_check.shape_and_counts`).

    Limiting case: one line of width ``w`` gives one window of spacing
    ``<= w`` spanning ``E_res +- D``, rounded out to bins, on the backbone.

    The private bin-mean prototype uses the isolated-line shape factor for
    each core instead of the global quantile floor. The refined core spans at
    most two first-zero widths per side. It keeps Nyquist spacing
    in the surrounding halo and uses the finest request wherever cores
    overlap. The shape factor supplies a sampling target for this experiment.

    Returns ``(seeds, summary)``.

    Validation: line-grid-resonance-local-spacing
    Validation: line-grid-sinc-shape-spacing
    """
    floor = float(floor_spacing_eV)
    backbone = float(max_spacing_eV)
    if not 0.0 < floor:
        raise ValueError("floor_spacing_eV must be positive")
    if not 0.0 < float(halo_limit) < 1.0:
        raise ValueError("halo_limit must lie in (0, 1)")
    if not (0.0 < float(core_fraction) and 0.0 < float(core_widths)):
        raise ValueError("core_fraction and core_widths must be positive")
    start, stop = float(start_eV), float(stop_eV)
    if shape_rtol is not None:
        core_fraction = shape_spacing_factor(shape_rtol)
        core_widths = min(core_widths, 2.0)
        # Quantize down on a fixed dyadic ladder so a tighter tolerance can
        # never coarsen a core request. Bound the planning raster for wide bands.
        floor = np.ldexp(backbone, -48)
        bin_eV = max(min(bin_eV, 10.0), (stop - start) / 65_536)
    levels = [floor * 2.0**k for k in range(64) if floor * 2.0**k < backbone]
    summary: dict[str, Any] = {
        "floor_spacing_eV": floor,
        "max_spacing_eV": backbone,
        "halo_limit": float(halo_limit),
        "bin_eV": float(bin_eV),
        "core_widths": float(core_widths),
        "core_fraction": float(core_fraction),
        "narrow_lines": 0,
        "cored_lines": 0,
    }
    if not levels:
        return [], {**summary, "windows": 0}
    n_bins = int(np.ceil((stop - start) / float(bin_eV)))
    coverage = np.zeros((len(levels), n_bins + 1), dtype=np.int64)
    core_coverage = np.zeros(n_bins + 1, dtype=np.int64) if shape_rtol is not None else None
    grading_coverage = np.zeros(n_bins + 1, dtype=np.int64) if grading_cap_eV is not None else None

    def indices(energy, reach):
        first = np.clip(np.floor((energy - reach - start) / bin_eV), 0, n_bins).astype(np.int64)
        last = np.clip(np.ceil((energy + reach - start) / bin_eV), 0, n_bins).astype(np.int64)
        return first, last

    def cover(energy, spacing, reach, overlap=None):
        first, last = indices(energy, reach)
        inside = last > first
        first, last, spacing = first[inside], last[inside], spacing[inside]
        if shape_rtol is not None and np.any(spacing < floor):
            raise CxrGridToleranceError(
                "prototype line spacing falls below the dyadic planning range"
            )
        level = np.floor(np.log2(np.maximum(spacing, floor) / floor)).astype(np.int64)
        level = np.clip(level, 0, len(levels) - 1)
        np.add.at(coverage, (level, first), 1)
        np.add.at(coverage, (level, last), -1)
        if overlap is not None:
            np.add.at(overlap, first, 1)
            np.add.at(overlap, last, -1)

    for energy_block, weight_block, width_block in blocks:
        finite = np.isfinite(energy_block) & np.isfinite(width_block)
        if shape_rtol is not None:
            finite &= (width_block > 0.0) & (weight_block > 0.0) & np.isfinite(weight_block)
        narrow = finite & (width_block < backbone)
        if narrow.any():
            width = width_block[narrow]
            summary["narrow_lines"] += int(width.size)
            cover(energy_block[narrow], width, width / (np.pi**2 * float(halo_limit)))
        cored = finite & (float(core_fraction) * width_block < backbone)
        if cored.any():
            width = width_block[cored]
            summary["cored_lines"] += int(width.size)
            cover(
                energy_block[cored],
                float(core_fraction) * width,
                float(core_widths) * width,
                core_coverage,
            )
        if grading_coverage is not None and grading_cap_eV is not None:
            # These cores need no refinement on the backbone, but the
            # wider graded steps would exceed their per-line target.
            core_step = float(core_fraction) * width_block
            guard = finite & (core_step >= backbone) & (core_step < grading_cap_eV)
            first, last = indices(energy_block[guard], float(core_widths) * width_block[guard])
            np.add.at(grading_coverage, first, 1)
            np.add.at(grading_coverage, last, -1)
    summary.update(
        _local_core_coverage(start, stop, bin_eV, shape_rtol, core_coverage, grading_coverage)
    )
    if summary["narrow_lines"] == 0 and summary["cored_lines"] == 0:
        return [], {**summary, "windows": 0}
    seeds = _local_spacing_runs(start, stop, bin_eV, levels, coverage)
    return seeds, {**summary, "windows": len(seeds), "levels_eV": levels}


def _local_core_coverage(start, stop, bin_eV, shape_rtol, core_coverage, grading_coverage):
    """Report overlap and pack the regions to shield from backbone grading."""
    record = {}
    if core_coverage is not None:
        overlap = np.cumsum(core_coverage[:-1])
        record.update(
            shape_rtol=shape_rtol,
            core_bins=int(np.count_nonzero(overlap)),
            overlapping_core_bins=int(np.count_nonzero(overlap > 1)),
            max_core_overlap=int(overlap.max(initial=0)),
        )
    if grading_coverage is not None:
        guarded = np.cumsum(grading_coverage[:-1]) > 0
        ends = np.flatnonzero(np.diff(np.r_[False, guarded, False]))
        record["protected_eV"] = [
            (float(start + lo * bin_eV), min(stop, float(start + hi * bin_eV)))
            for lo, hi in zip(ends[::2], ends[1::2], strict=True)
        ]
    return record


def _local_spacing_runs(start, stop, bin_eV, levels, coverage):
    """Take the finest covering request per raster cell, then pack equal runs."""
    n_bins = coverage.shape[1] - 1
    required = np.full(n_bins, len(levels), dtype=np.int64)
    for k, differences in enumerate(coverage):
        covered = np.cumsum(differences[:-1]) > 0
        required[covered & (required > k)] = k
    seeds = []
    index = 0
    while index < n_bins:
        k = int(required[index])
        run = index
        while run < n_bins and required[run] == k:
            run += 1
        if k < len(levels):
            lo = start + index * bin_eV
            hi = min(stop, start + run * bin_eV)
            seeds.append(
                FeatureSeed(
                    source=LOCAL_SPACING_SOURCE,
                    label=f"{lo:.0f}-{hi:.0f} eV",
                    centre_eV=lo,
                    below_eV=0.0,
                    above_eV=hi - lo,
                    spacing_eV=levels[k],
                )
            )
        index = run
    return seeds
