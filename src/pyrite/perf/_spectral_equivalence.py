"""Predeclared comparisons of independent incident-primary populations."""

import math

import numpy as np
from scipy.stats import t

from ._spectral_primary import _open, _sealed, admit_populations, population_statistics
from .precision import _fine_slice


def freeze_spectral_comparison(left, right, tests, *, alpha=0.05):
    """Bind test margins, support bounds and confirmation populations before scoring.

    Linear contrasts use declared exact fields. Ratios use two exact fields
    and their within-history covariance. Bounded L1/TV tests use fine-bin
    score supports. Structural zero tests assert a physical zero, with exact
    fields named by the caller. Margins are absolute and use the test's units.
    """
    admit_populations(left, right)
    if (
        not 0 < alpha < 1
        or not tests
        or left["role"] != "confirmation"
        or right["role"] != "confirmation"
        or left["arm"] == right["arm"]
        or any(left[k] != right[k] for k in ("scene", "exact", "fine", "edges_keV", "projections"))
    ):
        raise ValueError("test plan requires independent, aligned confirmation arms")
    if len({test["id"] for test in tests}) != len(tests):
        raise ValueError("duplicate spectral test ID")
    for test in tests:
        _validate_test(test, left)
    return _sealed(dict(left=left["sha256"], right=right["sha256"], tests=tests, alpha=alpha))


def _validate_test(test, population):
    kind = test["kind"]
    exact, fine = population["exact"], population["fine"]
    if kind == "exact-zero":
        if test["field"] not in exact:
            raise ValueError("structural zero requires a declared exact field")
        return
    if not math.isfinite(test["margin"]) or test["margin"] <= 0:
        raise ValueError("spectral margins must be physically positive and finite")
    if kind == "linear":
        weights = test["weights"]
        if (
            not weights
            or set(weights) - set(exact)
            or not all(math.isfinite(value) for value in weights.values())
            or not any(weights.values())
        ):
            raise ValueError("nonzero linear contrast must use declared exact fields")
    elif kind == "ratio":
        if not {test["numerator"], test["denominator"]} <= set(exact):
            raise ValueError("ratio requires declared exact fields")
    elif kind in {"l1", "tv"}:
        support = np.asarray(test["support"], dtype=float)
        if (
            test["field"] not in fine
            or support.shape != (len(population["edges_keV"]) - 1,)
            or not np.isfinite(support).all()
            or np.any(support < 0)
            or not np.any(support > 0)
        ):
            raise ValueError("distance tests require a physical upper score bound per fine bin")
    else:
        raise ValueError("unknown spectral test")


def _contrast(test, fields, stats):
    means = stats["mean"][: len(fields)]
    covariance = stats["covariance_mean"]
    if test["kind"] == "linear":
        weights = np.asarray([test["weights"].get(field, 0) for field in fields])
        value = float(weights @ means)
    else:
        numerator = fields.index(test["numerator"])
        denominator = fields.index(test["denominator"])
        denom = means[denominator]
        # A weak denominator invalidates the linearization.
        if denom <= 0 or denom <= 5 * math.sqrt(covariance[denominator, denominator]):
            return None
        value = float(means[numerator] / denom)
        weights = np.zeros(len(fields))
        weights[numerator] += 1 / denom
        weights[denominator] -= value / denom
    variance = max(0.0, float(weights @ covariance @ weights))
    return value, variance


def _residual(test, fields, left, right, alpha):
    a, b = _contrast(test, fields, left), _contrast(test, fields, right)
    if a is None or b is None or a[1] == 0 or b[1] == 0:
        return dict(status="unresolved", reason="zero variance or weak ratio denominator")
    d, v = a[0] - b[0], a[1] + b[1]
    df = 1 / ((a[1] / v) ** 2 / (left["n"] - 1) + (b[1] / v) ** 2 / (right["n"] - 1))
    se = math.sqrt(v)
    radius = float(t.ppf(1 - alpha, df) * se)
    lo, hi = d - radius, d + radius
    margin = test["margin"]
    passed = lo > -margin and hi < margin
    disagreed = lo > margin or hi < -margin
    return dict(
        status="equivalent" if passed else "disagreement" if disagreed else "unresolved",
        residual=d,
        interval=[lo, hi],
        se=se,
        df=df,
        margin=margin,
        arm_estimates=[a[0], b[0]],
        method="Welch TOST" if test["kind"] == "linear" else "delta-method Welch TOST",
    )


def _bounded_box(evidence, index, support, alpha):
    """Simultaneous finite-sample Hoeffding intervals for one spectrum."""
    moments = evidence["moments"]
    if np.any(np.asarray(moments["top"])[-1, index] > support):
        raise ValueError("observed primary score exceeds its predeclared support")
    means = np.asarray(moments["mean"])[index]
    radius = support * math.sqrt(math.log(4 * len(support) / alpha) / (2 * moments["n"]))
    return means, np.maximum(0.0, means - radius), np.minimum(support, means + radius)


def _normalize_box(lo, hi):
    # Optimize a bin's share over the box by setting that bin to one end
    # and the sum of every other bin to the opposite end.
    denom_lo = lo + (hi.sum() - hi)
    denom_hi = hi + (lo.sum() - lo)
    return lo / denom_lo, hi / denom_hi


def _distance(test, left, right, alpha):
    index = _fine_slice(left["population"], test["field"])
    support = np.asarray(test["support"], dtype=float)
    a, alo, ahi = _bounded_box(left, index, support, alpha)
    b, blo, bhi = _bounded_box(right, index, support, alpha)
    scale = 1.0
    if test["kind"] == "tv":
        if min(alo.sum(), blo.sum()) <= 0:
            return dict(status="unresolved", reason="denominator includes zero")
        a, b = a / a.sum(), b / b.sum()
        alo, ahi = _normalize_box(alo, ahi)
        blo, bhi = _normalize_box(blo, bhi)
        scale = 0.5
    lo, hi = alo - bhi, ahi - blo
    lower = float(scale * np.maximum(0.0, np.maximum(lo, -hi)).sum())
    upper = float(scale * np.maximum(abs(lo), abs(hi)).sum())
    if test["kind"] == "tv":
        upper = min(1.0, upper)
    margin = test["margin"]
    # Bound the distance of the true means directly, including the positive
    # finite-sample bias of the plug-in absolute residuals.
    status = "equivalent" if upper < margin else "disagreement" if lower > margin else "unresolved"
    return dict(
        status=status,
        estimate=float(scale * abs(a - b).sum()),
        interval=[lower, upper],
        method="simultaneous bounded-primary intervals",
        margin=margin,
    )


def _evaluate(test, left, right, stats, alpha):
    fields = left["population"]["exact"]
    if test["kind"] in {"l1", "tv"}:
        return _distance(test, left, right, alpha)
    if test["kind"] == "exact-zero":
        index = fields.index(test["field"])
        zero = all(ev["moments"]["zeros"][index] == ev["moments"]["n"] for ev in (left, right))
        return dict(status="exact-zero" if zero else "disagreement")
    return _residual(test, fields, *stats, alpha)


def spectral_equivalence(plan, left, right):
    """Evaluate the fixed tests once, retaining every result and failure."""
    plan = _open(plan)
    for name, evidence in (("left", left), ("right", right)):
        if _open(evidence)["population"]["sha256"] != plan[name]:
            raise ValueError("evidence does not match frozen confirmation population")
    incomplete = {
        side: dict(status=ev["status"], reason=ev["reason"])
        for side, ev in (("left", left), ("right", right))
        if ev["status"] != "ok"
    }
    if incomplete:
        return {test["id"]: dict(status="unqualified", arms=incomplete) for test in plan["tests"]}
    stats = population_statistics(left), population_statistics(right)
    alpha = plan["alpha"] / (2 * len(plan["tests"]))
    return {test["id"]: _evaluate(test, left, right, stats, alpha) for test in plan["tests"]}
