"""Primary-history moments for opt-in cross-engine performance studies."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def primary_moments(values: ArrayLike) -> dict[str, int | float | str | None]:
    """Return raw moments and sample-mean SE, including zero-score primaries.

    ``values`` contains one finite score per independent incident primary.
    A zero sample variance is reported but never qualifies a precision target.
    For zero nonzero scores, give the exact one-sided 95% upper bound on the
    probability that an independent primary scores nonzero, not on its yield.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("need at least two finite independent primary scores")
    n = int(values.size)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(n))
    return {
        "n": n,
        "sum": float(values.sum()),
        "sum_squares": float(np.dot(values, values)),
        "mean": mean,
        "se": se,
        "nonzero": int(np.count_nonzero(values)),
        "rse": se / abs(mean) if mean != 0 and se > 0 else None,
        "precision_status": "estimable" if mean != 0 and se > 0 else "unresolved",
        "nonzero_probability_upper95_if_zero": (
            -math.expm1(math.log(0.05) / n) if np.count_nonzero(values) == 0 else None
        ),
    }


def grouped_scores(
    primary_ids: ArrayLike, scores: ArrayLike, n_primaries: int
) -> NDArray[np.float64]:
    """Sum correlated emissions/segments within primaries, preserving misses."""
    ids = np.asarray(primary_ids)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        n_primaries < 1
        or ids.ndim != 1
        or scores.shape != ids.shape
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 0)
        or np.any(ids >= n_primaries)
        or not np.all(np.isfinite(scores))
    ):
        raise ValueError("invalid primary ids, scores or incident population")
    return np.bincount(ids, weights=scores, minlength=n_primaries)


def freeze_spectral_core(pilots, *, yield_field, energy_field, groups, coverage=0.95):
    """Freeze the union of yield- and energy-covering groups across pilot arms.

    Groups are a predeclared complete partition into contiguous half-open bin
    intervals. Intervals may merge sparse neighbors and use the frozen energy
    edges verbatim, including the two outer endpoints.
    """
    from ._spectral_primary import _open, _sealed, admit_populations

    populations = [_open(record)["population"] for record in pilots]
    admit_populations(*populations)
    if not populations or not 0 < coverage <= 1:
        raise ValueError("independent pilots and a valid coverage target are required")
    first = populations[0]
    bounds = _core_partition(groups, len(first["edges_keV"]) - 1)
    fields = yield_field, energy_field
    coverage_rows = [_pilot_group_shares(rec, first, fields, bounds) for rec in pilots]
    selected = set()
    for row in coverage_rows:
        for values in row.values():
            order = np.argsort(-values, kind="stable")
            cumulative = np.cumsum(values[order])
            count = int(np.searchsorted(cumulative, coverage)) + 1
            selected.update(map(int, order[:count]))
    core = sorted(selected)
    return _sealed(
        dict(
            scene=first["scene"],
            edges_keV=first["edges_keV"],
            fine=first["fine"],
            exact=first["exact"],
            projections=first["projections"],
            yield_field=yield_field,
            energy_field=energy_field,
            coverage=coverage,
            groups=[list(group) for group in bounds],
            core=core,
            pilot_digests=[rec["sha256"] for rec in pilots],
            coverage_achieved=[
                {field: float(values[core].sum()) for field, values in row.items()}
                for row in coverage_rows
            ],
        )
    )


def _core_partition(groups, bins):
    bounds = [tuple(group) for group in groups]
    if (
        not bounds
        or bounds[0][0] != 0
        or bounds[-1][1] != bins
        or any(type(lo) is not int or type(hi) is not int or lo >= hi for lo, hi in bounds)
        or any(left[1] != right[0] for left, right in zip(bounds, bounds[1:], strict=False))
    ):
        raise ValueError("groups must partition the frozen fine bins")
    return bounds


def _pilot_group_shares(record, first, fields, bounds):
    pop = record["population"]
    if record["status"] != "ok" or pop["role"] != "pilot":
        raise ValueError("core selection requires completed independent pilots")
    if any(
        pop[key] != first[key] for key in ("scene", "edges_keV", "exact", "fine", "projections")
    ):
        raise ValueError("pilot scene or declared score layout differs")
    row = {}
    for field in fields:
        vector = np.asarray(record["moments"]["mean"])[_fine_slice(pop, field)]
        values = np.array([vector[lo:hi].sum() for lo, hi in bounds])
        if values.sum() <= 0:
            raise ValueError(f"pilot coverage is unresolved for {field}")
        row[field] = values / values.sum()
    return row


def _fine_slice(population, field):
    bins = len(population["edges_keV"]) - 1
    start = len(population["exact"]) + population["fine"].index(field) * bins
    return slice(start, start + bins)


def _integrated(population, field):
    """Index of the exact field declared as ``field`` over every fine bin."""
    bins = len(population["edges_keV"]) - 1
    names = [
        name
        for name, row in population["projections"].items()
        if row["fine"] == field and row["bins"] == [0, bins]
    ]
    if len(names) != 1:
        raise ValueError(f"need one exact full-range projection of {field}")
    return population["exact"].index(names[0])


def _metrics(population, core, targets):
    """Indices of exact scalars and linear projections of the fine vector."""
    for name in ("integrated", "spectrum", "core"):
        if name not in targets:
            raise ValueError(f"missing precision target {name}")
    if set(targets) - {"integrated", "spectrum", "core", "energy", "energy_spectrum"}:
        raise ValueError("unknown spectral precision target")
    metrics = [
        ("integrated", "integrated", _integrated(population, core["yield_field"])),
        ("spectrum", "spectrum", _fine_slice(population, core["yield_field"])),
    ]
    offset = metrics[-1][2].start
    for i in core["core"]:
        lo, hi = core["groups"][i]
        metrics.append((f"core:{lo}:{hi}", "core", slice(offset + lo, offset + hi)))
    if "energy" in targets:
        metrics.append(("energy", "energy", _integrated(population, core["energy_field"])))
    if "energy_spectrum" in targets:
        metrics.append(
            ("energy_spectrum", "energy_spectrum", _fine_slice(population, core["energy_field"]))
        )
    return metrics


def _metric_sample(means, variances, batches, n_batch, label, index, pilot_alpha):
    part = means[index]
    sample = batches[:, index]
    variance = variances[index]
    if label.startswith("core:") and len(part) > 1:
        # A merged bin's fluctuations include fine off-diagonal covariance.
        # Use the independent sums of the same batch vectors.
        part, sample = part.sum(), sample.sum(axis=1)
        variance = n_batch * np.var(sample, axis=0, ddof=1)
    norm = float(np.linalg.norm(part))
    if pilot_alpha is not None:
        from scipy.stats import chi2

        df = len(batches) - 1
        # Simultaneous component variance bounds under the batch normal
        # approximation. Means remain plug-in pilot forecasts.
        batch_var = n_batch * np.var(sample, axis=0, ddof=1)
        divisor = chi2.ppf(pilot_alpha / np.size(batch_var), df)
        variance = np.maximum(variance, batch_var * df / divisor)
        # Equal batch means (up to summation rounding) give no variance bound.
        degenerate = np.sqrt(batch_var / n_batch) <= 1e-9 * np.abs(np.mean(sample, axis=0))
        if np.any(degenerate & (np.asarray(part) > 0)):
            return None
    trace = float(np.sum(variance))
    return trace / norm**2 if norm > 0 and trace > 0 else None


def spectral_precision(evidence, core, targets, *, pilot_alpha=None, elapsed_s=None):
    """Return achieved RSE or pilot N targets using batch variance upper bounds.

    The chi-square bound assumes approximately normal IID batch means.
    The fine spectral norm uses the trace, so its variance requires only
    marginal variances. A merged core group uses the variance of batch sums.
    A zero observation or zero estimated variance leaves a target unresolved.
    """
    from ._spectral_primary import _open, population_statistics

    _open(evidence)
    core = _open(core)
    pop = evidence["population"]
    _open(pop)
    if any(pop[key] != core[key] for key in ("scene", "edges_keV", "fine", "exact", "projections")):
        raise ValueError("evidence and frozen core layouts differ")
    if evidence["status"] != "ok":
        return dict(status=evidence["status"], reason=evidence["reason"], metrics={})
    if pilot_alpha is not None and (
        not 0 < pilot_alpha < 1
        or pop["role"] != "pilot"
        or evidence["sha256"] not in core["pilot_digests"]
    ):
        raise ValueError("population sizing requires a declared core pilot and valid alpha")
    stats = population_statistics(evidence, elapsed_s=elapsed_s)
    batch_sizes = {row["n"] for row in evidence["batches"]}
    batches = np.asarray([row["mean"] for row in evidence["batches"]])
    if len(batch_sizes) != 1 or len(batches) < 3:
        return dict(
            status="unresolved", reason="need at least three equal independent batches", metrics={}
        )
    metrics = _precision_metrics(
        _metrics(pop, core, targets),
        targets,
        stats,
        batches,
        next(iter(batch_sizes)),
        pilot_alpha,
    )
    valid = all(row["rse"] is not None for row in metrics.values())
    passed = valid and all(row["rse"] <= row["target"] for row in metrics.values())
    status = "forecast" if pilot_alpha is not None else "met" if passed else "unmet"
    return dict(
        status=status if valid else "unresolved",
        metrics=metrics,
        diagnostics=stats["diagnostics"],
        n=stats["n"],
    )


def _precision_metrics(definitions, targets, stats, batches, batch_n, confidence_alpha):
    for target in targets.values():
        if not math.isfinite(target) or not 0 < target < 1:
            raise ValueError("invalid relative precision target")
    alpha = confidence_alpha / len(definitions) if confidence_alpha is not None else None
    metrics = {}
    for label, target, index in definitions:
        coefficient = _metric_sample(
            stats["mean"],
            stats["variance_mean"] * stats["n"],
            batches,
            batch_n,
            label,
            index,
            alpha,
        )
        eps = targets[target]
        metrics[label] = dict(
            target=eps,
            variance_coefficient=coefficient,
            rse=math.sqrt(coefficient / stats["n"]) if coefficient is not None else None,
            required_n=math.ceil(coefficient / eps**2) if coefficient is not None else None,
        )
    return metrics
