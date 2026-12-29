"""Stress-test adaptive stopping on a finite distribution of primary masses.

Run on CPU with one whole-profile mass per primary from a completed screen.
Pass a raw NPY vector or the NPZ archive from a screen (``mass``) or timed
pair (``primary_mass``). Use the original masses, including rejected histories.
Set the pilot, keep fraction and floor to reproduce the policy of interest.
A trial samples with replacement, then feeds the same
ordered masses to the analog and roulette monitors. The reference is the
mean of the discrete distribution, including any rare histories a prefix
missed. Production roulette draws enter only after the stop. The diagnostic
1.96 SE interval has no sequential coverage guarantee.

No transport or spectra. Selection and grid are frozen upstream. This does
not admit adaptive reflection selection or measure unseen population tails.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pyrite._line_roulette import LineRoulette
from pyrite._precision import Precision
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.runner.adaptive import RunningMoments, StoppingMonitor
from pyrite.montecarlo.runner.line_roulette import LineScreen


def trial(masses, settings, policy, seed):
    """Stop on analog histories, then score only the realized prefix."""
    monitor = StoppingMonitor(
        settings, lambda start, stop, _: {"cxr": masses[start:stop]}, roulette_policy=policy
    )
    monitor.on_block(0, len(masses), None)
    if not monitor.should_stop(len(masses)):
        raise ValueError("trial ended before a stopping decision")
    record = monitor.record()
    n = record["realized_electrons"]
    status = record["statistics"]["cxr"]
    prefix = masses[:n]
    scores = prefix
    if policy is not None:
        screen = LineScreen({"line_roulette": policy.to_dict(), "seed": seed}, n)
        screen.mass[:] = prefix
        screen._select(np.arange(n))
        scores = prefix * screen.kept / screen.probability
        # Verify the folded monitor against a single production screen.
        production = screen.record()
        np.testing.assert_allclose(
            status["roulette_added_mass_variance"],
            production["added_mass_variance"],
            rtol=1e-12,
            atol=0,
        )
        combined = production["mass_rse_combined"]
        if combined is None:
            np.testing.assert_equal(status["relative_se"], None)
        else:
            np.testing.assert_allclose(status["relative_se"], combined, rtol=1e-12, atol=1e-15)

    # Use the analog mean to recover absolute SE even on a draw that
    # loses most of the signal. Never divide by the weighted realization.
    moments = RunningMoments()
    moments.add_block(scores)
    vov = moments.variance_of_variance()
    return {
        "count": n,
        "converged": not record["statistics_limited"],
        "estimate": float(scores.mean()),
        "se": float(prefix.mean() * status["relative_se"])
        if status["relative_se"] is not None
        else None,
        "maximum": float(prefix.max()),
        "scored_vov_pass": vov is not None and vov + 1 / n <= settings.max_variance_of_variance,
    }


def summarize(trials, population):
    """Keep budget exhaustion and zero standard errors visible."""
    reference = float(population.mean())
    maximum = float(population.max())
    report = {}
    for label, converged in (("converged", True), ("limited", False)):
        group = [row for row in trials if row["converged"] == converged]
        report[label] = {"count": len(group)}
        if not group:
            continue
        delta = np.array([row["estimate"] for row in group]) - reference
        se = np.array([row["se"] for row in group], dtype=float)
        report[label].update(
            histories_q05_q50_q95=np.quantile(
                [row["count"] for row in group], [0.05, 0.5, 0.95]
            ).tolist(),
            missed_maximum=sum(row["maximum"] < maximum for row in group),
            scored_vov_failures=sum(not row["scored_vov_pass"] for row in group),
            relative_bias=float(delta.mean() / reference),
            relative_rmse=float(np.sqrt(np.mean(delta**2)) / reference),
            rms_se_over_reference=float(np.sqrt(np.mean(se**2)) / reference)
            if np.isfinite(se).all()
            else None,
            undefined_se=int(np.count_nonzero(~np.isfinite(se))),
            within_1_96_se=int(np.count_nonzero(np.abs(delta) <= 1.96 * se)),
        )
    return report


def replay(mass, settings, policy, *, repeats, seed):
    """Use separate random streams for sampling the population and choosing draw keys."""
    mass = np.asarray(mass, dtype=float)
    if (
        mass.ndim != 1
        or mass.size < 2
        or not np.isfinite(mass).all()
        or mass.min() < 0
        or not mass.max()
    ):
        raise ValueError("need a finite nonnegative mass vector with positive signal")
    if repeats < 1:
        raise ValueError("need at least one trial")
    source, keys = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    analog, roulette = [], []
    for _ in range(repeats):
        sample = source.choice(mass, settings.max_histories)
        key = int(keys.integers(2**63))
        analog.append(trial(sample, settings, None, key))
        roulette.append(trial(sample, settings, policy, key))
    return dict(
        empirical_mean=float(mass.mean()),
        population_size=mass.size,
        maximum_share=float(mass.max() / mass.sum()),
        repeats=repeats,
        seed=seed,
        precision=settings.to_dict(),
        policy=policy.to_dict(),
        analog=summarize(analog, mass),
        roulette=summarize(roulette, mass),
        roulette_stopped_later=sum(
            r["count"] > a["count"] for a, r in zip(analog, roulette, strict=True)
        ),
    )


def _load_mass(path):
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.ndarray):
        return data
    with data:
        keys = [name for name in ("mass", "primary_mass") if name in data]
        if len(keys) != 1:
            raise ValueError("need exactly one of mass or primary_mass in the archive")
        return data[keys[0]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population", type=Path)
    parser.add_argument("--seed", type=int, default=1534, help="resampling seed")
    parser.add_argument("--repeats", type=int, default=512)
    parser.add_argument("--minimum", type=int, default=100)
    parser.add_argument("--maximum", type=int, default=8192)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--pilot", type=int, default=16, help="surely scored prefix length")
    parser.add_argument("--keep", type=float, default=0.25, help="upper pilot fraction")
    parser.add_argument("--floor", type=float, default=0.25, help="low-mass retention probability")
    args = parser.parse_args(argv)
    settings = Precision(
        target_rse=args.target, min_histories=args.minimum, max_histories=args.maximum
    )
    policy = LineRoulette(keep_fraction=args.keep, floor=args.floor, pilot_histories=args.pilot)
    result = replay(
        _load_mass(args.population), settings, policy, repeats=args.repeats, seed=args.seed
    )
    result.update(
        code_sha=os.environ.get("CODE_SHA"), population_sha256=file_sha256(args.population)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
