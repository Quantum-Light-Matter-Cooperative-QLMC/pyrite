"""Screen post-ELSEPA suffix replay on the fixed #1385 hard-brem monitor.

Use on pinned CUDA FP64 with a locked runtime-nvidia environment. The first
eligible elastic endpoint closes its physical flight, so the exact kernel
resamples all three optical depths on the next flight. Explicit launches
resume from that endpoint with fresh streams. The #1385 fixture uses coupled
BremsLib energy loss and a track-length score, with no charged cascade.

The screen conditions on the *analog outgoing* direction. It measures how
much variance repeated continuations at that direction can remove. Angular
stratification would also change the variance across outgoing directions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyrite._backend import BACKEND, REAL
from pyrite._precision import Precision
from pyrite.montecarlo.runner import case_driver
from pyrite.montecarlo.runner.adaptive import case_measure
from pyrite.montecarlo.runner.artifacts import _case_geometry
from pyrite.montecarlo.runner.line_roulette import _rows_of
from pyrite.montecarlo.runner.step_budget import retry_step_budget
from pyrite.montecarlo.transport.cone_split import _COPY_BEAM_ARGS
from pyrite.montecarlo.transport.events import EVENT_ELASTIC
from pyrite.montecarlo.transport.kinematics import stream_keys
from pyrite.montecarlo.transport.secondaries import LaunchState, SecondaryPass, _radiative_keys

_BAND = (5e6, 20e6)
_ENERGY_KEV = 29_999.0
_MIN_ENERGY_KEV = 0.4 * _ENERGY_KEV
# Partitioning changes the order of the nonnegative FP64 reductions over
# rows and bins. Allow several rounding operations per transport row at the
# 400,000-step ceiling, and retain the observed discrepancy in the report.
_ADDITIVITY_RTOL = 1e-9
_REPLICATES = 4
_REPLAY_SEED_OFFSET = 1_902_000


def first_collisions(rows, min_energy_keV):
    """Return root IDs and their first eligible row-end indices, in root order."""
    ids = rows["electron_id"]
    if np.any(ids[1:] < ids[:-1]):
        raise ValueError("the replay screen needs ordered, uncascaded primary rows")
    candidates = np.flatnonzero(
        (rows["event_kind"] == EVENT_ELASTIC) & (rows["E_end_keV"] >= min_energy_keV)
    )
    parent, first = np.unique(ids[candidates], return_index=True)
    event = candidates[first]
    if event.size and (event[-1] == ids.size - 1 or np.any(ids[event + 1] != parent)):
        raise RuntimeError("an eligible elastic endpoint has no outgoing transport row")
    return parent, event


def split_rows(rows, roots, events):
    """Partition each primary after its selected event, keeping root normalization."""
    end = np.full(rows["Ne"], rows["L_ang"].size, dtype=np.int64)
    end[roots] = events
    keep = np.arange(rows["L_ang"].size) <= end[rows["electron_id"]]
    return _rows_of(rows, np.flatnonzero(keep)), _rows_of(rows, np.flatnonzero(~keep))


def _replay_launch(rows, roots, events, keys):
    end = rows["r_mid"][events] + 0.5 * rows["L_ang"][events, None] * rows["v_hat"][events]
    return LaunchState(
        end,
        rows["v_hat"][events + 1],
        rows["E_end_keV"][events],
        rows["t_end_ang"][events],
        rows["initial_t0_ang"][roots],
        keys,
        _radiative_keys(keys),
    )


def _replay(simulate, args, kwargs, rows, roots, events, streams):
    cutoffs = kwargs["E_cut_by_electrons"]
    energy_range = kwargs.get("_energy_range_keV") or (float(np.min(cutoffs)), args[0])
    replay = dict(kwargs, **_COPY_BEAM_ARGS)
    replay.update(
        E_cut_by_electrons=np.asarray(cutoffs)[roots],
        _electron_start=0,
        _energy_range_keV=energy_range,
        _complete_hard_photons=False,
    )
    replay.pop("max_steps")
    launch = _replay_launch(rows, roots, events, streams)
    return retry_step_budget(
        simulate,
        args[0],
        roots.size,
        args[2],
        **replay,
        _secondary=SecondaryPass(launch, energy_range, 0, lineage=True),
    )


def summarize(prefix, suffix, triggered, replays, analog_s, replay_s):
    """Variance decomposition with the finite-replicate correction for state means."""
    total = prefix + suffix
    within = float(replays[triggered].var(axis=1, ddof=1).sum() / total.size)
    conditional = prefix + replays.mean(axis=1)
    between = float(conditional.var(ddof=1) - within / replays.shape[1])
    original_variance = float(total.var(ddof=1))
    base_mean = float(total.mean())
    ranks = np.sort(total)
    square = np.square(total).sum()
    difference = conditional - total
    report = {
        "roots": total.size,
        "trigger_fraction": float(triggered.mean()),
        "before_trigger_yield_fraction": float(prefix.sum() / total.sum()),
        "analog_mean": base_mean,
        "analog_max_family_share": float(ranks[-1] / total.sum()),
        "analog_ess": float(total.sum() ** 2 / square),
        "analog_s": analog_s,
        "analog_variance": original_variance,
        "within_state_variance": within,
        "between_prefix_and_outgoing_state_variance": between,
        "replay_minus_analog_mean": float(difference.mean()),
        "replay_minus_analog_se": float(difference.std(ddof=1) / np.sqrt(total.size)),
        "equal_weight": {},
    }
    for m in (2, 4):
        split = prefix + replays[:, :m].mean(axis=1)
        variance = float(split.var(ddof=1))
        projected_s = analog_s + sum(replay_s[: m - 1])
        report["equal_weight"][str(m)] = {
            "variance": variance,
            "variance_ratio_analog_over_split": original_variance / variance if variance else None,
            "projected_s": projected_s,
            "projected_fom_ratio": original_variance * analog_s / (variance * projected_s)
            if variance
            else None,
        }
    return report


def _run(angle, seed, histories, block_size):
    from detector_cone_fom_379 import build

    args = SimpleNamespace(
        material="hbn", energy_keV=_ENERGY_KEV, thickness_ang=1e7, tilt=10.0, azimuth=100.0
    )
    case = build(args, histories, seed, False)
    case["theta_obs_rad"] = np.deg2rad(angle)
    if case.get("energy_model") != "midpoint" or case.get("elastic_model", "elsepa") != "elsepa":
        raise RuntimeError("the pilot requires exact midpoint ELSEPA rows")
    if case.get("mixed_elastic") or any(
        case.get(key)
        for key in ("secondary_threshold_eV", "pair_production_model", "positron_transport")
    ):
        raise RuntimeError(
            "the #1385 benchmark uses detailed elastic transport and no charged cascade"
        )
    _, grid, beam, detector, _ = _case_geometry(case)
    np.testing.assert_allclose(np.dot(beam, detector), np.cos(np.deg2rad(angle)), atol=1e-12)
    if not grid[0] <= _BAND[0] < _BAND[1] <= grid[-1]:
        raise RuntimeError("the scoring grid does not cover the replay band")
    settings = Precision(
        target_rse=0.1,
        min_histories=histories,
        max_histories=histories,
        observables=("brem",),
        band_eV=_BAND,
    )
    measure = case_measure(case, settings)
    simulate = case_driver.simulate_trajectories
    prefix = np.zeros(histories)
    suffix = np.zeros(histories)
    triggered = np.zeros(histories, dtype=bool)
    replays = np.zeros((histories, _REPLICATES))
    replay_s = np.zeros(_REPLICATES)
    replay_rows = np.zeros(_REPLICATES, dtype=np.int64)
    states = []
    analog_s = 0.0
    analog_rows = 0
    max_partition_error = 0.0

    def capture(*call_args, **call_kwargs):
        nonlocal analog_s, analog_rows, max_partition_error
        start = int(call_kwargs.get("_electron_start") or 0)
        size = call_args[1]
        window = slice(start, start + size)
        started = perf_counter()
        rows = simulate(*call_args, **call_kwargs)
        total = measure(0, size, rows)["brem"]
        analog_s += perf_counter() - started
        analog_rows += rows["L_ang"].size
        roots, events = first_collisions(rows, _MIN_ENERGY_KEV)
        if not roots.size:
            prefix[window] = total
            return rows
        pre, post = split_rows(rows, roots, events)
        prefix[window] = measure(0, size, pre)["brem"]
        suffix[window] = measure(0, size, post)["brem"]
        recombined = prefix[window] + suffix[window]
        np.testing.assert_allclose(recombined, total, rtol=_ADDITIVITY_RTOL, atol=0)
        positive = total > 0
        relative_error = np.abs(recombined[positive] - total[positive]) / total[positive]
        max_partition_error = max(max_partition_error, float(relative_error.max(initial=0)))
        parent = start + roots
        triggered[parent] = True
        for replicate in range(_REPLICATES):
            streams = stream_keys(
                _REPLAY_SEED_OFFSET + _REPLICATES * seed + replicate, size, start=start
            )[roots]
            started = perf_counter()
            continuations = _replay(simulate, call_args, call_kwargs, rows, roots, events, streams)
            replays[parent, replicate] = measure(0, roots.size, continuations)["brem"]
            replay_s[replicate] += perf_counter() - started
            replay_rows[replicate] += continuations["L_ang"].size
        launch = _replay_launch(rows, roots, events, np.zeros(roots.size, dtype=np.uint64))
        states.append(
            np.column_stack(
                (
                    parent,
                    rows["flight_id"][events],
                    launch.E_keV,
                    launch.r_ang,
                    launch.v_hat,
                    launch.v_hat @ detector,
                    launch.t_ang,
                )
            )
        )
        return rows

    with patch.object(case_driver, "simulate_trajectories", capture):
        case_driver._transport_case(
            case,
            transport_core="cuda",
            block_electrons=block_size,
            block_consumer=lambda _: None,
            engine_options={"transport_precision": "fp64", "_complete_hard_photons": False},
        )
    if len(states) == 0 or np.sum(prefix + suffix) <= 0.0:
        raise RuntimeError("the sample contains no eligible states or no scored yield")
    report = summarize(prefix, suffix, triggered, replays, analog_s, replay_s)
    report.update(
        analog_rows=analog_rows,
        replay_rows=replay_rows.tolist(),
        replay_s=replay_s.tolist(),
        max_partition_relative_error=max_partition_error,
    )
    return report, dict(
        prefix=prefix,
        suffix=suffix,
        triggered=triggered,
        replays=replays,
        states=np.concatenate(states),
        detector=detector,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=int, choices=(15, 90), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--histories", type=int, default=8192)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if BACKEND.name != "cuda" or np.dtype(REAL) != np.float64:
        parser.error("set PYRITE_MC_BACKEND=cuda and PYRITE_FP64=1")
    if args.histories < 2 or args.block < 1 or not 0 <= args.seed < 100_000_000:
        parser.error("expected histories >= 2, block >= 1 and a nonnegative study seed below 1e8")
    args.out.mkdir(parents=True, exist_ok=True)
    _run(args.angle, 190200, 64, min(64, args.block))
    summary, arrays = _run(args.angle, args.seed, args.histories, args.block)
    summary.update(
        revision=os.environ.get("CODE_SHA"),
        angle_deg=args.angle,
        seed=args.seed,
        block=args.block,
        band_eV=_BAND,
        min_energy_keV=_MIN_ENERGY_KEV,
        launch_replicates=_REPLICATES,
        state_columns=[
            "root",
            "flight",
            "E_keV",
            "x_ang",
            "y_ang",
            "depth_ang",
            "ux",
            "uy",
            "uz",
            "detector_cos",
            "clock_ang",
        ],
    )
    np.savez(args.out / "families.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
