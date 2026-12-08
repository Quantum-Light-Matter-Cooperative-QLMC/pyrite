"""Fixed-grid CXR residual pilot on the native retained and streamed scorer seams."""

import argparse
import json
from copy import copy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyrite._backend import _to_cpu
from pyrite._cone_splitting import ConeSplitting
from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import line_roulette, split_line_roulette, streamed_scoring
from pyrite.montecarlo.runner.electron_blocks import _electron_ids


class ResidualScreen(line_roulette.LineScreen):
    """Replace the pilot's spectrum only, retaining the physical mass audit.

    Validation: cxr-line-roulette-spectral-residual
    """

    def __init__(self, case, n_electrons, shape, audit=None):
        super().__init__(case, n_electrons)
        self.shape = shape
        self.audit = audit

    def _select(self, primaries):
        # The prediction uses the production support, including weighted copies.
        # Freeze these masses before the native counter-addressed draw.
        production_mass = self.mass if self.production_mass is None else self.production_mass
        mass = production_mass[primaries]
        super()._select(primaries)
        stochastic = self.probability[primaries] < 1.0
        self.stochastic = primaries[stochastic]
        retained = self.kept[primaries] & stochastic
        self.correction = (
            mass[stochastic].sum() - mass[retained].sum() / self.policy.floor
        ) / self.n

    def score_parts(self, batch, cases):
        parts = tuple(cases)
        score = super().score_parts(batch, parts)
        if self.audit is not None and self.stochastic.size:
            self._audit_families(batch, parts)
        # With a fixed shape Z_i = mass_i * shape, sum its coefficients before
        # multiplying by the full grid. Only stochastic families need a term.
        # Leave signed estimates intact, including in empty/weak bins.
        return np.asarray(_to_cpu(score), dtype=float) + self.correction * self.shape

    def _audit_families(self, batch, parts):
        # Untimed diagnostic only. Fine-score every stochastic family on its
        # native support using one keep at p=1, even if its actual draw skipped.
        single = copy(self)
        single.probability = np.ones(self.n)
        single.kept = np.zeros(self.n, dtype=bool)
        ids = np.asarray(_electron_ids(batch.segments))
        populations = (
            tuple(split_line_roulette._populations(batch, self.n)) if self.split_primary else ()
        )
        mass = self.mass if self.production_mass is None else self.production_mass
        for primary in self.stochastic:
            single.kept[primary] = True
            if self.split_primary:
                fine = sum(
                    split_line_roulette._score_population(single, batch, population)
                    for population in populations
                )
            else:
                fine = single._score_selected(batch, parts, ids, ids < self.n, single=True)
            single.kept[primary] = False
            self.audit[int(primary)] = (
                self.probability[primary],
                self.n * np.asarray(_to_cpu(fine), dtype=float),
                float(mass[primary]),
            )

    def record(self):
        data = super().record()
        # The whole-line functional is known exactly from the independent
        # screen. It is distinct from the integral on the finite output axis.
        data.update(line_mass_estimate=data["line_mass_analog"], added_mass_variance=0.0)
        data.update(
            mass_rse_combined=data["mass_rse_analog"],
            mass_rse_roulette=0.0 if data["line_mass_analog"] > 0 else None,
        )
        if self.production_mass is not None:
            data.update(
                production_line_mass_estimate=data["production_line_mass_analog"],
                production_added_mass_variance=0.0,
                production_mass_rse_combined=data["production_mass_rse_analog"],
                production_mass_rse_roulette=(
                    0.0 if data["production_line_mass_analog"] > 0 else None
                ),
            )
        return data


def frozen_shape(grid, spectrum):
    # Average over coarse logarithmic energy bands to avoid fitting the pilot's
    # narrow lines. Normalize with the same finite-axis measure used below.
    bands = np.geomspace(grid[0], grid[-1], 129)
    area = np.concatenate(([0.0], np.cumsum(np.diff(grid) * (spectrum[:-1] + spectrum[1:]) / 2)))
    density = np.diff(np.interp(bands, grid, area)) / np.diff(bands)
    shape = np.interp(grid, np.sqrt(bands[:-1] * bands[1:]), density)
    norm = np.trapezoid(shape, grid)
    if not np.isfinite(norm) or norm <= 0 or np.any(shape < 0):
        raise ValueError("pilot must provide a finite nonnegative shape with positive mass")
    shape = shape / norm
    shape.flags.writeable = False
    return shape


def line_metrics(grid, score):
    peak = int(np.argmax(score))
    half = score[peak] / 2
    below = np.flatnonzero(score < half)
    left, right = below[below < peak], below[below > peak]
    width = None
    if left.size and right.size:
        lo, hi = int(left[-1]), int(right[0])
        lower = np.interp(half, score[lo : lo + 2], grid[lo : lo + 2])
        upper = np.interp(half, score[hi - 1 : hi + 1][::-1], grid[hi - 1 : hi + 1][::-1])
        width = float(upper - lower)
    total = float(np.trapezoid(score, grid))
    return dict(
        integral=total,
        centroid_eV=float(np.trapezoid(score * grid, grid) / total) if total > 0 else None,
        peak_eV=float(grid[peak]),
        peak_height=float(score[peak]),
        fwhm_eV=width,
        negative_bins=int(np.count_nonzero(score < 0)),
    )


def comparison(reference, baseline, candidate, walls, *, near_zero_target=None):
    # The inputs are matched whole-primary block sums with the same denominator.
    target = reference.sum(axis=0)
    peak = target.max()
    base_se = baseline.std(axis=0, ddof=1) * np.sqrt(len(baseline))
    new_se = candidate.std(axis=0, ddof=1) * np.sqrt(len(candidate))
    new_equal_wall_se = new_se * np.sqrt(walls[1] / walls[0])
    disagreement = np.abs(candidate.sum(axis=0) - target)
    summary = {}
    for label, mask in {
        "supported": target >= 0.001 * peak,
        "weak": (target >= 0.001 * peak) & (target < 0.01 * peak),
        "near_zero": target < 0.001 * peak,
    }.items():
        ratios = mask & (base_se > 0)
        se_ratio = _quantiles(new_equal_wall_se[ratios] / base_se[ratios])
        summary[label] = {
            "binwise_fom_gain_q50": None
            if se_ratio is None or se_ratio[0] == 0
            else se_ratio[0] ** -2,
            "bins": int(mask.sum()),
            "ratio_bins": int(ratios.sum()),
            "equal_wall_se_ratio_q50_q95": se_ratio,
            "absolute_error_q50_q95": _quantiles(disagreement[mask]),
            "absolute_equal_wall_se_q50_q95": _quantiles(new_equal_wall_se[mask]),
        }
    if near_zero_target is not None:
        near_zero = target < 0.001 * peak
        summary["near_zero"].update(
            absolute_target=near_zero_target,
            bins_above_absolute_target=int(
                np.count_nonzero(disagreement[near_zero] > near_zero_target)
            ),
        )
    return summary


def _quantiles(values):
    return np.quantile(values, [0.5, 0.95]).tolist() if values.size else None


def conditional_summary(audit, grid, shape, histories, out):
    if not audit:
        return {"stochastic_families": 0}
    ids = sorted(audit)
    probabilities, fine, masses = zip(*(audit[i] for i in ids), strict=True)
    probabilities = np.asarray(probabilities)
    fine = np.stack(fine)
    residual = fine - np.asarray(masses)[:, None] * shape
    inverse = 1 / probabilities - 1
    fourth = probabilities * inverse**4 + (1 - probabilities)
    # Independent draws per family. The fourth moment of a sum additionally
    # includes six times each distinct pair of variances.
    per_family_second = inverse[:, None] * residual**2
    second = per_family_second.sum(axis=0)
    mean_fourth = fourth @ residual**4 + 3 * (second**2 - (per_family_second**2).sum(axis=0))
    np.savez(
        out / "conditional.npz",
        primary=ids,
        probability=probabilities,
        fine=fine,
        prediction_mass=masses,
        incumbent_variance=(inverse @ fine**2) / histories**2,
        residual_variance=second / histories**2,
        residual_fourth_centered_moment=mean_fourth / histories**4,
    )
    tail = np.trapezoid(np.abs(residual), grid, axis=1)
    return {
        "stochastic_families": len(ids),
        "absolute_residual_l1_q50_q95": _quantiles(tail),
        "absolute_residual_l1_max": float(tail.max()),
        "negative_residual_bins": int(np.count_nonzero(residual < 0)),
    }


def run_arm(args, grid, histories, shape, family, label, *, capture):
    import line_roulette_blocks_879 as blocks

    native_case = blocks._case
    transport = runner._transport_case
    decision = None
    audit = {} if args.conditional_audit else None
    row_counts = np.zeros(2, dtype=np.int64)

    def build_case(settings, axis, seed, count, arm):
        case = native_case(settings, axis, seed, count, arm)
        case["Ne_brem"] = min(case["Ne_brem"], count)
        if family == "weighted":
            # Split-primary roulette requires one native reflection domain.
            case.pop("reflection_selection", None)
            case["cone_split"] = ConeSplitting(
                cone_factor=8.0, min_energy_fraction=0.4, target_weight=3.125e-5
            ).to_dict()
            if arm is not None:
                case["line_roulette"] = LineRoulette(
                    keep_fraction=arm[0],
                    floor=arm[1],
                    pilot_histories=args.pilot,
                    model=SPLIT_ROULETTE_MODEL,
                ).to_dict()
        return case

    def staged_transport(*positional, **keywords):
        if family == "weighted":
            keywords["keep_segments_on_device"] = False
        return transport(*positional, **keywords)

    add = streamed_scoring.BlockSpectrumScorer.add

    def count_rows(scorer, segments):
        value = add(scorer, segments)
        row_counts[0] += segments["L_ang"].size
        split = segments.get("cone_split")
        if split and split["copies"] is not None:
            row_counts[1] += split["copies"]["L_ang"].size
        return value

    def capture_record(screen):
        nonlocal decision
        if capture:
            decision = np.stack((screen.probability, screen.kept))
        return record(screen)

    model = ResidualScreen if label == "residual" else line_roulette.LineScreen
    record = model.record
    factory = (
        (lambda case, n: model(case, n, shape, audit))
        if label == "residual"
        else line_roulette.line_screen_for
    )
    arm = None if label == "fine" else (0.05, 0.02)
    with (
        patch.object(blocks, "_case", build_case),
        patch.object(runner, "_transport_case", staged_transport),
        patch.object(streamed_scoring.BlockSpectrumScorer, "add", count_rows),
        patch.object(line_roulette, "line_screen_for", factory),
        patch.object(model, "record", capture_record),
    ):
        summary, spectra = blocks._run(args, grid, histories, arm, label if capture else None)
    summary.update(primary_rows=int(row_counts[0]), descendant_rows=int(row_counts[1]))
    if capture and decision is not None:
        np.save(args.out / f"{label}-decisions.npy", decision)
    if audit is not None:
        summary["conditional"] = conditional_summary(audit, grid, shape, histories, args.out)
    return summary, spectra, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--pilot-spectrum", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=("analog", "weighted"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(190001, 190002))
    parser.add_argument("--histories", type=int, default=65536)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--pilot-histories", type=int, default=4096)
    parser.add_argument(
        "--conditional-audit",
        action="store_true",
        help="untimed exact per-family conditional moments for a small frozen cohort",
    )
    options = parser.parse_args()
    if options.conditional_audit and options.histories > 128:
        parser.error("conditional audit fine-scores every stochastic family, so cap it at 128")
    if len(set(options.seeds)) != len(options.seeds) or 138501 in options.seeds:
        parser.error("use distinct evaluation seeds disjoint from the archived shape fit")
    if options.histories % options.block or options.histories <= options.pilot_histories:
        parser.error("histories must be whole blocks and exceed the roulette prefix")
    grid = np.load(options.grid)
    fit_started = perf_counter()
    pilot = np.load(options.pilot_spectrum)
    shape = frozen_shape(grid, pilot)
    near_zero_target = float(pilot.max() * 0.001)
    fit_wall_s = perf_counter() - fit_started
    options.out.mkdir(parents=True, exist_ok=True)
    np.save(options.out / "shape.npy", shape)
    settings = {key: str(value) for key, value in vars(options).items()}
    settings["archived_shape_fit_wall_s"] = fit_wall_s
    (options.out / "settings.json").write_text(json.dumps(settings, indent=2))
    args = SimpleNamespace(
        material="hbn",
        energy=5000.0,
        thickness=1e7,
        tilt=10.0,
        azimuth=100.0,
        brem_electrons=512,
        pilot=options.pilot_histories,
        core="cuda",
        block=options.block,
        conditional_audit=options.conditional_audit,
    )
    if options.conditional_audit:
        for seed in options.seeds:
            args.seed, args.out = seed, options.out / str(seed)
            args.out.mkdir(exist_ok=True)
            audit, _, _ = run_arm(
                args, grid, options.histories, shape, options.family, "residual", capture=False
            )
            (args.out / "conditional.json").write_text(json.dumps(audit["conditional"], indent=2))
        return

    labels = ("fine", "roulette", "residual")
    args.seed, args.out = 190000, options.out
    for label in labels:
        # Warm past the pilot to exercise stochastic strata and the correction.
        warm = ((args.pilot // args.block) + 1) * args.block
        print(f"warm-up {options.family} {label}", flush=True)
        run_arm(args, grid, warm, shape, options.family, label, capture=False)
    for index, seed in enumerate(options.seeds):
        args.seed, args.out = seed, options.out / str(seed)
        args.out.mkdir(exist_ok=True)
        runs, spectra, decisions = {}, {}, {}
        for label in labels[index % 3 :] + labels[: index % 3]:
            print(f"begin {options.family} {seed} {label}", flush=True)
            runs[label], spectra[label], decisions[label] = run_arm(
                args, grid, options.histories, shape, options.family, label, capture=True
            )
            runs[label]["shape_metrics"] = line_metrics(grid, spectra[label].sum(axis=0))
            (args.out / f"{label}.json").write_text(json.dumps(runs[label], indent=2))
            print(f"done {options.family} {seed} {label} {runs[label]['wall_s']:.3f}s", flush=True)
        np.testing.assert_array_equal(decisions["roulette"], decisions["residual"])
        report = {
            label: comparison(
                spectra["fine"],
                spectra["roulette"],
                spectra[label],
                (runs["roulette"]["wall_s"], runs[label]["wall_s"]),
                near_zero_target=near_zero_target,
            )
            for label in labels
        }
        (args.out / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
