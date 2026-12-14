"""Whole-scramble standard errors for scrambled Sobol entrance runs (#1898).

Primaries inside one scramble share a randomized point set, so their values
are dependent and per-electron variances misstate the error. Independent
scrambles are exchangeable unbiased replicates. Grouping consecutive whole
scrambles into contiguous batches and scoring each batch with the production
emission adapters gives the batch-means standard error of every bin.

Validation: beam-phase-space-injection
"""

from typing import Any

import numpy as np

from ..._backend import _to_cpu
from ..._entry_sampling import EntrySampling
from .adaptive_batch_means import BATCH_MEANS_BATCHES, _batch_summary, _summary, scored_batches


def scramble_spans(n: int, scramble_size: int, batches: int = BATCH_MEANS_BATCHES):
    """Contiguous electron ranges of whole scrambles, ``min(batches, n / size)`` of them.

    Validation: beam-phase-space-injection
    """
    if n % scramble_size:
        raise ValueError("entry-sampled populations are whole scrambles")
    scrambles = n // scramble_size
    k = min(int(batches), scrambles)
    bounds = [b * scrambles // k * scramble_size for b in range(k + 1)]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def attach_entry_sampling(case, transport, output) -> None:
    """Attach the entrance record and its whole-scramble batch means to ``output``.

    Scored after the final reduction on the final grids; after a measured
    reflection selection, batches score the production reflection set.

    Validation: beam-phase-space-injection
    """
    record = case.get("entry_sampling")
    if record is None:
        return
    from .fiber_emission import streamed_table_cache
    from .lattice_share import selected_case

    policy = EntrySampling.from_dict(record)
    size = policy.scramble_size
    # The line population is the Ne prefix and the brem/characteristic one the
    # Ne_brem prefix of one transported population.
    n, n_brem = int(case["Ne"]), int(case["Ne_brem"])
    cxr_spans, brem_spans = scramble_spans(n, size), scramble_spans(n_brem, size)
    scored = selected_case(case, output.get("reflection_selection"))
    extra = ("spec_characteristic", "diffracted_brem", "diffracted_characteristic")
    # Diffracted terms score the unselected case, as the production spectrum does.
    parts = scored_batches(
        scored,
        transport,
        cxr_spans,
        brem_spans,
        extra=extra,
        diffracted_case=case,
        table_cache=streamed_table_cache(scored),  # one table build for all spans
    )
    E_grid, E_brem = np.asarray(transport["E_grid"]), np.asarray(transport["E_brem"])
    brem_sizes = [b - a for a, b in brem_spans]
    # The Kossel term shares the characteristic lines' spans: one batch mean of the sum.
    kossel = zip(parts["spec_characteristic"], parts["diffracted_characteristic"], strict=True)
    lines = [a + b for a, b in kossel]
    spec, spec_dof = _line_summary(E_grid, parts, cxr_spans, brem_spans)
    summary: dict[str, Any] = {
        "n_batches": len(cxr_spans),
        "n_batches_brem": len(brem_spans),
        # Studentize with t quantiles on these degrees of freedom, not 1.96.
        "degrees_of_freedom": spec_dof,
        "degrees_of_freedom_brem": len(brem_spans) - 1,
        "spec": spec,
        "brem_wide": _batch_summary(E_brem, parts["brem_wide"], brem_sizes),
        "spec_characteristic": _batch_summary(E_grid, lines, brem_sizes),
    }
    for key in ("spec", "brem_wide", "spec_characteristic"):
        # Diagnostic: how far the batch mean misses the reported array, e.g.
        # when a measured reflection selection changes a scored term.
        reported = np.asarray(_to_cpu(output[key]), dtype=float)
        peak = float(np.max(np.abs(reported))) if reported.size else 0.0
        missing = float(np.max(np.abs(reported - summary[key]["mean"]))) if peak else 0.0
        summary[key]["unscored_max_relative"] = missing / peak if peak else 0.0
    output["entry_sampling"] = {
        **policy.to_dict(),
        "scrambles": n // size,
        "scrambles_brem": n_brem // size,
        "batch_means": summary,
    }


def _line_summary(E_grid, parts, cxr_spans, brem_spans):
    """Batch means of ``spec`` including its diffracted brem, and their degrees of freedom.

    Diffracted brem is scored on the ``Ne_brem`` population. When the line and
    brem spans coincide, each batch's sum is one whole-scramble replicate and
    the estimator is exact on ``K - 1`` degrees of freedom. Otherwise the two
    batch means add and their standard errors add linearly, as in the IID
    batch means: conservative for the variance in expectation (the terms
    share primaries), studentized on ``min(K, K_brem) - 1`` (§8.5).

    Validation: beam-phase-space-injection
    """
    cxr, dbr = parts["spec"], parts["diffracted_brem"]
    dof = len(cxr_spans) - 1
    if cxr_spans == brem_spans:
        sums = [a + b for a, b in zip(cxr, dbr, strict=True)]
        return _batch_summary(E_grid, sums, [b - a for a, b in cxr_spans]), dof
    spec = _batch_summary(E_grid, cxr, [b - a for a, b in cxr_spans])
    if not any(np.any(values) for values in dbr):
        return spec, dof
    extra = _batch_summary(E_grid, dbr, [b - a for a, b in brem_spans])
    error = spec["standard_error"] + extra["standard_error"]
    dof = min(len(cxr_spans), len(brem_spans)) - 1
    return _summary(E_grid, spec["mean"] + extra["mean"], error), dof
