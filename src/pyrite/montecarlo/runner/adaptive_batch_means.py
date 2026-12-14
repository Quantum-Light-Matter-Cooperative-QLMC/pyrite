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
    case, transport, cxr_spans, brem_spans, *, extra=(), diffracted_case=None, table_cache=None
) -> dict[str, list]:
    """Each span's own per-electron spectra on the final grids, by component.

    Spans are contiguous incident-primary ranges of the realized ``Ne`` and
    ``Ne_brem`` populations, scored by the production emission adapters.
    ``spec`` (line grid, ``cxr_spans``) and ``brem_wide`` (brem grid,
    ``brem_spans``) are always scored. ``extra`` adds line-grid components of
    the brem population over ``brem_spans``: ``spec_characteristic``,
    ``diffracted_brem`` (added to the reported ``spec``) and
    ``diffracted_characteristic`` (the Kossel term of ``spec_characteristic``).
    The diffracted terms score ``diffracted_case`` (default ``case``): the
    production spectrum scores them on the unselected case, so callers that
    pass a reflection-selected ``case`` pass the original here. A shared
    ``table_cache`` builds the line tables once for every span.

    Validation: adaptive-sample-size-stopping
    """
    from .diffracted_brem import case_diffracted_brem, case_diffracted_characteristic
    from .emission_adapters import EmissionBatch, select_emission

    emission = select_emission(case)
    emission.preflight(case, streaming=True)
    segs = transport["segs"]
    n, n_brem = int(segs["Ne"]), int(transport["Ne_brem"])
    E_grid, E_brem = np.asarray(transport["E_grid"]), np.asarray(transport["E_brem"])
    n_hat, abs_layers = transport["n_hat"], case.get("abs_layers")
    dcase = case if diffracted_case is None else diffracted_case

    def batch(start, stop, energies, limit):
        return EmissionBatch(
            _electron_rows(segs, start, stop),
            energies,
            case,
            n_hat,
            abs_layers,
            transport.get("groove"),
            electron_limit=limit,
            table_cache=table_cache,
        )

    scorers = {
        "spec": lambda a, b: emission.cxr.evaluate(batch(a, b, E_grid, n), "spec").values,
        "brem_wide": lambda a, b: (
            emission.continuum.evaluate(batch(a, b, E_brem, n_brem), "brem_wide").values
        ),
        "spec_characteristic": lambda a, b: (
            emission.characteristic.evaluate(
                batch(a, b, E_grid, n_brem), "spec_characteristic"
            ).values
        ),
        "diffracted_brem": lambda a, b: case_diffracted_brem(
            dcase, _electron_rows(segs, a, b), E_grid, n_hat, n_brem
        ),
        "diffracted_characteristic": lambda a, b: case_diffracted_characteristic(
            dcase, _electron_rows(segs, a, b), E_grid, n_hat, n_brem
        ),
    }
    out = {}
    for key in ("spec", "brem_wide", *extra):
        spans, total = (cxr_spans, n) if key == "spec" else (brem_spans, n_brem)
        # Normalized by the population; total / n_b turns it into this batch's own mean.
        out[key] = [np.asarray(_to_cpu(scorers[key](a, b))) * total / (b - a) for a, b in spans]
    return out


def batch_means(case, transport, settings: Precision, *, diffracted_case=None) -> dict[str, Any]:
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
    caller passes the selected case, so batches score the production set, and
    the unselected ``diffracted_case`` its diffracted brem is scored on.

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
    scored = scored_batches(
        case,
        transport,
        cxr_spans,
        brem_spans,
        extra=("diffracted_brem",),
        diffracted_case=diffracted_case,
    )
    cxr_batches = [values[cxr_bins] for values in scored["spec"]]
    brem_batches = [values[brem_bins] for values in scored["brem_wide"]]
    dbr_batches = [values[cxr_bins] for values in scored["diffracted_brem"]]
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
