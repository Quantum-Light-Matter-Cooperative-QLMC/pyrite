"""Estimate relative exposure from a fixed PyRITE prediction and Poisson counts.

Run from the checkout with
`pixi run --locked -e inference python docs/examples/count_inference.py`.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import gamma

INJECTED_SCALE = 1.25


def synthetic_pair():
    """Use the 16 × 16 ideal counter's cached 500–4000 eV reporting window."""
    cache = Path(__file__).with_name("data") / "detector_observations.json"
    output = json.loads(cache.read_text(encoding="utf-8"))["output"]
    expected = np.asarray(output["expected"], dtype=float)
    if expected.shape != (16, 16) or output["measured_edges_eV"] != [500, 4000]:
        raise ValueError("expected the 16 × 16 single-window detector example")
    observed = np.random.default_rng(2195).poisson(INJECTED_SCALE * expected)
    return expected, observed


def fit_exposure(expected, observed):
    """Sample the scale of fixed expected counts for a matching integer image.

    Both arrays must use the same pixel order, response, components and
    reporting window. A scale of one corresponds to the prediction's exposure.
    """
    if np.iscomplexobj(expected):
        raise ValueError("expected counts must be real")
    expected = np.asarray(expected, dtype=float)
    observed = np.asarray(observed)
    if expected.ndim != 2 or expected.shape != observed.shape:
        raise ValueError("expected and observed must be matching 2-D images")
    if not np.isfinite(expected).all() or np.any(expected < 0) or not np.any(expected > 0):
        raise ValueError("expected counts must be finite, nonnegative and have a positive total")
    if observed.dtype.kind not in "iu" or np.any(observed < 0) or np.any(observed > 2**63 - 1):
        raise ValueError("observed counts must be nonnegative integers that fit in int64")
    active = expected > 0
    if np.any(observed[~active] != 0):
        raise ValueError("observed events in a pixel with zero expected counts")

    import pymc as pm

    # Zero-rate pixels with no events have likelihood one for every scale.
    with pm.Model():
        scale = pm.Gamma("scale", alpha=2, beta=2)
        pm.Poisson("counts", mu=scale * expected[active], observed=observed[active])
        trace = pm.sample(
            step=pm.Slice(),
            draws=2000,
            tune=500,
            chains=4,
            cores=1,
            random_seed=42,
            progressbar=False,
        )
    return trace.posterior["scale"].values


def main():
    expected, observed = synthetic_pair()
    draws = fit_exposure(expected, observed)
    # The Poisson likelihood is proportional to s**sum(y) exp(-s sum(mu)).
    # SciPy parameterizes the Gamma by scale, the reciprocal of PyMC's rate.
    reference = gamma(a=2 + observed.sum(), scale=1 / (2 + expected.sum()))
    low, high = np.quantile(draws, [0.025, 0.975])
    print(f"Baseline expectation {expected.sum():.2f} counts, observed {observed.sum()}")
    print(f"Injected relative exposure {INJECTED_SCALE}")
    print(f"PyMC mean {draws.mean():.4f}, central 95% interval [{low:.4f}, {high:.4f}]")
    print(f"Exact posterior mean {reference.mean():.4f}, SD {reference.std():.4f}")


if __name__ == "__main__":
    main()
