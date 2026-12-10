"""Post-scoring spectral batch means over contiguous incident-primary ranges.

Validation: adaptive-sample-size-stopping
"""

from typing import Any

import numpy as np

from ..._backend import _to_cpu
from ..._precision import Precision
from ..spectrum.cxr._kernels import _SEG_ARRAYS
from .electron_blocks import _take


def _electron_rows(segments, start: int, stop: int):
    """Rows of electrons ``[start, stop)``; ids, scalars and per-electron fields kept."""
    key = "electron_id" if "electron_id" in segments else "elec_id"
    ids = np.asarray(_to_cpu(segments[key]))
    view = dict(segments)
    if ids.size and bool(np.all(ids[1:] >= ids[:-1])):
        rows: Any = slice(*np.searchsorted(ids, [start, stop], side="left"))
    else:
        rows = np.flatnonzero((ids >= start) & (ids < stop))
    for field in _SEG_ARRAYS:
        if field in view:
            view[field] = _take(view[field], rows)
    if view.get("cone_split") is not None:
        # Fold only this range's primaries' copies (#379).
        view["cone_split"] = {**view["cone_split"], "parent_range": (start, stop)}
    return view


#: Batches of the realized run for per-bin batch means (#1253).
BATCH_MEANS_BATCHES = 20


def batch_spans(n: int, batches: int = BATCH_MEANS_BATCHES) -> list[tuple[int, int]]:
    """``min(batches, n)`` contiguous electron ranges of sizes ``floor`` or ``ceil(n / K)``."""
    k = min(int(batches), int(n))
    bounds = [b * n // k for b in range(k + 1)] if k else [0]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def _batch_summary(energies, batches, sizes):
    """Weighted batch means: ``S = sum (n_b / n) S_b``, ``se^2 = sum n_b (S_b - S)^2 / ((K - 1) n)``.

    Equal ``n_b = n / K`` gives the textbook ``s(S_b) / sqrt(K)``.

    Validation: adaptive-sample-size-stopping
    """
    values = np.asarray(batches, dtype=float)
    weights = np.asarray(sizes, dtype=float)
    n, k = float(weights.sum()), len(sizes)
    mean = (weights[:, None] * values).sum(axis=0) / n
    if k >= 2:
        spread = (weights[:, None] * (values - mean) ** 2).sum(axis=0) / (k - 1)
        se = np.sqrt(spread / n)
    else:
        se = np.full(mean.shape, np.nan)
    return _summary(energies, mean, se)


def _summary(energies, mean, se):
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(mean > 0.0, se / np.abs(mean), np.nan)
    finite = rel[np.isfinite(rel)]
    return {
        "E_eV": energies,
        "mean": mean,
        "standard_error": se,
        "relative_se": rel,
        "max_relative_se": float(finite.max()) if finite.size else None,
    }


def scored_batches(
    case,
    transport,
    cxr_spans,
    brem_spans,
    *,
    characteristic=False,
    diffracted=False,
    table_cache=None,
):
    """Each span's own per-electron ``spec`` and ``brem_wide`` on the final grids.

    Spans are contiguous incident-primary ranges of the realized ``Ne`` and
    ``Ne_brem`` populations, scored by the production emission adapters. With
    ``characteristic``, a third list scores ``spec_characteristic`` on the
    line grid over the brem spans (its population is the brem prefix). With
    ``diffracted``, a final list scores the case's diffracted bremsstrahlung on
    the line grid over the brem spans. A shared ``table_cache`` builds the line tables once for every span, not per span.

    Validation: adaptive-sample-size-stopping
    """
    from .emission_adapters import EmissionBatch, select_emission

    emission = select_emission(case)
    emission.preflight(case, streaming=True)
    segs = transport["segs"]
    n, n_brem = int(segs["Ne"]), int(transport["Ne_brem"])
    E_grid, E_brem = np.asarray(transport["E_grid"]), np.asarray(transport["E_brem"])
    abs_layers = case.get("abs_layers")

    def batch(start, stop, energies, limit):
        return EmissionBatch(
            _electron_rows(segs, start, stop),
            energies,
            case,
            transport["n_hat"],
            abs_layers,
            transport.get("groove"),
            electron_limit=limit,
            table_cache=table_cache,
        )

    cxr_batches, brem_batches = [], []
    for start, stop in cxr_spans:
        # Normalized by n; n / n_b turns it into this batch's own mean.
        line = emission.cxr.evaluate(batch(start, stop, E_grid, n), "spec").values
        cxr_batches.append(np.asarray(_to_cpu(line)) * n / (stop - start))
    for start, stop in brem_spans:
        brem = emission.continuum.evaluate(batch(start, stop, E_brem, n_brem), "brem_wide").values
        brem_batches.append(np.asarray(_to_cpu(brem)) * n_brem / (stop - start))
    out = [cxr_batches, brem_batches]
    if characteristic:
        lines = []
        for start, stop in brem_spans:
            values = emission.characteristic.evaluate(
                batch(start, stop, E_grid, n_brem), "spec_characteristic"
            ).values
            lines.append(np.asarray(_to_cpu(values)) * n_brem / (stop - start))
        out.append(lines)
    if diffracted:
        from .diffracted_brem import case_diffracted_brem

        dbr_batches = []
        for start, stop in brem_spans:
            rows = _electron_rows(segs, start, stop)
            dbr = case_diffracted_brem(case, rows, E_grid, transport["n_hat"], n_brem)
            dbr_batches.append(np.asarray(_to_cpu(dbr)) * n_brem / (stop - start))
        out.append(dbr_batches)
    return tuple(out)


def batch_means(case, transport, settings: Precision) -> dict[str, Any]:
    """Per-bin batch-means standard errors of ``spec`` and ``brem_wide`` in a band.

    The realized ``Ne`` (and, separately, ``Ne_brem``) electrons are split into
    :data:`BATCH_MEANS_BATCHES` contiguous batches of near-equal size,
    independent of how they were transported. Each batch's own line and brem
    spectra on the final grids, normalized per electron, give a weighted
    batch-means standard error of the run's spectrum in each bin. ``spec`` also
    holds the diffracted bremsstrahlung of the ``Ne_brem`` population: its
    batch mean is added, and its standard error added linearly, an upper bound
    because the two terms share primaries. Reported
    after the final reduction; never used to stop, since the line grid is
    unknown while transport runs. After a measured reflection selection the
    caller passes the selected case, so batches score the production set.

    Validation: adaptive-sample-size-stopping
    """
    if settings.batch_means_band_eV is None:
        raise ValueError("batch means need settings.batch_means_band_eV")
    start_eV, stop_eV = settings.batch_means_band_eV
    n, n_brem = int(transport["segs"]["Ne"]), int(transport["Ne_brem"])
    E_grid, E_brem = np.asarray(transport["E_grid"]), np.asarray(transport["E_brem"])
    cxr_bins = (E_grid >= start_eV) & (E_grid <= stop_eV)
    brem_bins = (E_brem >= start_eV) & (E_brem <= stop_eV)
    cxr_spans, brem_spans = batch_spans(n), batch_spans(n_brem)
    cxr_batches, brem_batches, dbr_batches = scored_batches(
        case, transport, cxr_spans, brem_spans, diffracted=True
    )
    cxr_batches = [values[cxr_bins] for values in cxr_batches]
    brem_batches = [values[brem_bins] for values in brem_batches]
    dbr_batches = [values[cxr_bins] for values in dbr_batches]
    spec = _batch_summary(E_grid[cxr_bins], cxr_batches, [b - a for a, b in cxr_spans])
    dbr = _batch_summary(E_grid[cxr_bins], dbr_batches, [b - a for a, b in brem_spans])
    if np.any(dbr["mean"]):
        error = spec["standard_error"] + dbr["standard_error"]
        spec = _summary(spec["E_eV"], spec["mean"] + dbr["mean"], error)
    return {
        "band_eV": [float(start_eV), float(stop_eV)],
        "n_batches": len(cxr_spans),
        **({"n_batches_brem": len(brem_spans)} if settings.brem_target_rse is not None else {}),
        "spec": spec,
        "brem_wide": _batch_summary(
            E_brem[brem_bins], brem_batches, [b - a for a, b in brem_spans]
        ),
    }
