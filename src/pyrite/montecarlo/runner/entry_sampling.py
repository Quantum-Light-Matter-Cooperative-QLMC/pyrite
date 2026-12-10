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
from .adaptive_batch_means import BATCH_MEANS_BATCHES, _batch_summary, scored_batches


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
    from .lattice_share import selected_case

    policy = EntrySampling.from_dict(record)
    size = policy.scramble_size
    # The line population is the Ne prefix and the brem/characteristic one the
    # Ne_brem prefix of one transported population.
    n, n_brem = int(case["Ne"]), int(case["Ne_brem"])
    cxr_spans, brem_spans = scramble_spans(n, size), scramble_spans(n_brem, size)
    scored = selected_case(case, output.get("reflection_selection"))
    cxr, brem, lines = scored_batches(scored, transport, cxr_spans, brem_spans, characteristic=True)
    E_grid, E_brem = np.asarray(transport["E_grid"]), np.asarray(transport["E_brem"])
    summary: dict[str, Any] = {
        "n_batches": len(cxr_spans),
        "n_batches_brem": len(brem_spans),
        # Studentize with t quantiles on K - 1 degrees of freedom, not 1.96.
        "degrees_of_freedom": len(cxr_spans) - 1,
        "degrees_of_freedom_brem": len(brem_spans) - 1,
        "spec": _batch_summary(E_grid, cxr, [b - a for a, b in cxr_spans]),
        "brem_wide": _batch_summary(E_brem, brem, [b - a for a, b in brem_spans]),
        "spec_characteristic": _batch_summary(E_grid, lines, [b - a for a, b in brem_spans]),
    }
    for key in ("spec", "brem_wide", "spec_characteristic"):
        # Batches score no diffracted brem (in ``spec``) or Kossel lines (in
        # ``spec_characteristic``): report how far the batch mean misses the
        # reported array, so an error bar that omits those terms is visible.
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
