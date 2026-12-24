"""Shared CUDA transport for #1533. Run in a dedicated process, without scoring.

At fixed cone and energy gate the primary kill and each proposed direction
are independent of target weight. Reuse the production event and ladder
draws and transport the union of surviving (root, flight) pairs once.
The temporary slot codes must never reach a spectrum scorer.
"""

import json
import time
from functools import cache
from unittest.mock import patch

import numpy as np

# (survivors, maximum survivors per root, weighted seconds), jobs 21853 and 23585.
REFERENCE = {
    153307: [(26, 3, 97.178779), (15, 2, 63.574024)],
    153308: [(25, 4, 105.534041), (15, 2, 67.817147)],
    153309: [(23, 3, 86.101904), (7, 2, 53.067116)],
    168901: [(37, 4, 137.541533), (28, 4, 108.143452)],
    153323: [(2009, 885, 85.327454)],
}


def policy_for(seed, arm):
    from pyrite._cone_splitting import ConeSplitting

    stress = seed == 153323
    return ConeSplitting(
        cone_factor=6.0 if stress else 8.0,
        min_energy_fraction=0.4,
        angle_scale=1.0,
        target_weight=1.95313e-6 if stress else (3.125e-5, 6.25e-5)[arm],
        max_copies_per_electron=2048 if stress else 1024,
    )


def case_for(seed, arm=0, n=None):
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    stress = seed == 153323
    n = n or (2048 if stress else 32)
    sweep = material_sweep(
        "hbn",
        thickness_ang=1e7,
        energy_keV=10000 if stress else 5000,
        tilt_deg=10.0,
        tilt_azim_deg=100.0,
    )
    options = {"cxr_source": "none"} if stress else {}
    case = dict(build_cases(sweep, n_electrons=n, n_electrons_brem=n, **options)[0])
    policy = policy_for(seed, arm)
    policy.validate_case(case)
    return dict(case, seed=seed, cone_split=policy.to_dict())


@cache
def shared_variant(switches, precision, *, photon_rows, path_statistics):
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_cone_split import _cone_ladder, _cone_split_event
    from pyrite.montecarlo.transport._jit_kernel_variants import _bind_transport_kernel

    @jit.rawkernel(device=True)
    def shared(
        dx,
        dy,
        dz,
        nx,
        ny,
        nz,
        cos_c,
        sin_c,
        target,
        scale,
        key,
        energy,
        cdf,
        pdf,
        mu,
        n_mu,
        guide,
        cells,
        row,
        fraction,
    ):
        made, x, y, z, w = _cone_split_event(
            dx,
            dy,
            dz,
            nx,
            ny,
            nz,
            cos_c,
            sin_c,
            target,
            scale,
            key,
            energy,
            cdf,
            pdf,
            mu,
            n_mu,
            guide,
            cells,
            row,
            fraction,
        )
        # Bits 2/3 mark proposals before the cap, bits 0/1 ladder survivors.
        code = np.float64(0.0)
        if made:
            rung = _cone_ladder(w, key)
            if rung < np.float64(0.0):
                return True, x, y, z, rung
            code = np.float64(4.0)
            if rung > np.float64(0.0):
                code += np.float64(1.0)
        if target == np.float64(1.95313e-6):  # single #23585 stress control
            return made, x, y, z, code
        other, a, b, c, v = _cone_split_event(
            dx,
            dy,
            dz,
            nx,
            ny,
            nz,
            cos_c,
            sin_c,
            target * np.float64(2.0),
            scale,
            key,
            energy,
            cdf,
            pdf,
            mu,
            n_mu,
            guide,
            cells,
            row,
            fraction,
        )
        if other:
            rung = _cone_ladder(v, key)
            if rung < np.float64(0.0):
                return True, a, b, c, rung
            code += np.float64(8.0)
            if rung > np.float64(0.0):
                code += np.float64(2.0)
            return True, a, b, c, code
        return made, x, y, z, code

    constants = {name: np.int32(value) for name, value in switches._asdict().items()}
    return _bind_transport_kernel(
        dict(
            constants,
            photon_rows_on=np.int32(photon_rows),
            path_statistics_on=np.int32(path_statistics),
            _cone_split_event=shared,
        ),
        precision,
    )


def decode(parent, codes, n):
    """Count both queues, including proposals rejected by the ladder."""
    if not np.isin(codes, [4, 5, 8, 10, 12, 13, 14, 15]).all():
        raise ValueError("invalid shared cone slot")
    masks = codes.astype(int)
    proposals = [np.bincount(parent[masks & bit != 0], minlength=n) for bit in (4, 8)]
    return proposals, masks & 3


def families(block, proposals, shared):
    record = block["cone_split"]
    start = record["electron_start"]
    n = len(record["killed"])
    primary = np.bincount(np.asarray(block["elec_id"]) - start, minlength=n)
    parent = record["parent"]
    copies = record["copies"]
    rows = (
        np.zeros(len(parent), dtype=int)
        if copies is None
        else np.bincount(copies["elec_id"], minlength=len(parent))
    )
    result = []
    for i, proposed in enumerate(proposals):
        kept = record["weight"].astype(int) & (1 << i) != 0 if shared else slice(None)
        survivors = np.bincount(parent[kept], minlength=n)
        descendants = np.zeros(n, dtype=int)
        np.add.at(descendants, parent[kept], rows[kept])
        result.append(np.stack((proposed, survivors, primary, descendants), axis=1))
    return np.stack(result)


def transport(case, shared):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.transport import _jit_launch
    from pyrite.montecarlo.transport.cone_split import _ConeSplitPass

    variant = _jit_launch.transport_kernel_variant
    collect = _ConeSplitPass.collect_device
    allocate = _ConeSplitPass.device_args
    pending = []
    blocks = []

    def select(switches, *args, **kwargs):
        factory = shared_variant if shared and switches.cone_on else variant
        return factory(switches, *args, **kwargs)

    def slots(self, xp, n, steps):
        args = allocate(self, xp, n, steps)
        if shared:
            args[1][8] = 0  # ladder applied separately for each candidate
        return args

    def capture(self, xp, args, n):
        cap, _, count, _, values, _ = args
        counts = xp.asnumpy(count)
        if shared:
            parent, indices = self._occupied_slots(counts, int(cap), n)
            idx = xp.asarray(indices)
            proposals, masks = decode(parent, xp.asnumpy(values[idx, 8]), n)
            values[idx, 8] = xp.asarray(masks)
            pending.append(proposals)
        else:
            pending.append([counts])
        return collect(self, xp, args, n)

    def consume(block):
        blocks.append(families(block, pending.pop(0), shared))

    started = time.perf_counter()
    with (
        patch.object(_jit_launch, "transport_kernel_variant", select),
        patch.object(_ConeSplitPass, "device_args", slots),
        patch.object(_ConeSplitPass, "collect_device", capture),
    ):
        runner._transport_case(
            case, transport_core="cuda", block_electrons=128, block_consumer=consume
        )
    BACKEND.synchronize()
    data = np.concatenate(blocks, axis=1)
    if pending or data.shape[1] != case["Ne"]:
        raise RuntimeError("incomplete root coverage")
    return data, time.perf_counter() - started


def measure(seed):
    expected = REFERENCE[seed]

    case = case_for(seed)
    data, wall = transport(case, True)
    arms = []
    for i, (total, peak, seconds) in enumerate(expected):
        candidate = case_for(seed, i)
        actual, check_s = transport(candidate, False)
        proposed, kept, primary, rows = data[i].T
        arms.append(
            dict(
                policy=candidate["cone_split"],
                weighted_s=seconds,
                replay_s=check_s,
                mismatched_roots=int(np.any(data[i] != actual[0], axis=1).sum()),
                historical_match=bool(
                    kept.sum() == total
                    and kept.max() == peak
                    and (seed != 153323 or proposed.max() == 1192)
                ),
                copies=int(kept.sum()),
                peak=int(kept.max()),
                proposal_peak=int(proposed.max()),
                rows=int((primary + rows).sum()),
                peak_rows=int((primary + rows).max()),
                screen=data[i].tolist(),
                replay=actual[0].tolist(),
            )
        )
    return dict(
        seed=seed,
        screen_s=wall,
        arms=arms,
        columns=["proposals", "survivors", "primary_rows", "copy_rows"],
    )


def _verify_arm(seed, index, arm):
    total, peak, seconds = REFERENCE[seed][index]
    stress = seed == 153323
    counts = np.asarray(arm["screen"])
    replay = np.asarray(arm["replay"])
    if (
        counts.shape != (2048 if stress else 32, 4)
        or counts.dtype.kind not in "iu"
        or replay.dtype.kind not in "iu"
        or not np.array_equal(counts, replay)
        or np.any(counts < 0)
        or np.any(counts[:, 1] > counts[:, 0])
    ):
        raise ValueError(f"invalid root replay for {seed} arm {index}")
    proposals, kept, primary, copies = counts.T
    rows = primary + copies
    if (
        arm["mismatched_roots"] != 0
        or arm["historical_match"] is not True
        or arm["weighted_s"] != seconds
        or arm["policy"] != policy_for(seed, index).to_dict()
        or not total == arm["copies"] == kept.sum()
        or not peak == arm["peak"] == kept.max()
        or arm["proposal_peak"] != proposals.max()
        or (stress and proposals.max() != 1192)
        or arm["rows"] != rows.sum()
        or arm["peak_rows"] != rows.max()
    ):
        raise ValueError(f"calibration failed for {seed} arm {index}")
    return int(rows.sum())


def summarize(results):
    """Recompute the frozen gate from raw roots before ranking the paired arms."""
    if [r["seed"] for r in results] != list(REFERENCE):
        raise ValueError("missing, duplicated or out-of-order calibration seeds")
    costs = [0, 0]
    elapsed = 0.0
    for result in results:
        seed = result["seed"]
        arms = result["arms"]
        wall = result["screen_s"]
        if (
            result["columns"] != ["proposals", "survivors", "primary_rows", "copy_rows"]
            or len(arms) != len(REFERENCE[seed])
            or not np.isfinite(wall)
            or wall <= 0
        ):
            raise ValueError(f"invalid calibration record for {seed}")
        for index, arm in enumerate(arms):
            rows = _verify_arm(seed, index, arm)
            if len(arms) == 2:
                costs[index] += rows
        if len(arms) == 2:
            low, high = (np.asarray(arm["screen"]) for arm in arms)
            if not np.array_equal(low[:, 2], high[:, 2]):
                raise ValueError(f"unmatched primary rows for {seed}")
            elapsed += wall
    winner = int(np.argmin(costs))
    avoided = sum(ref[1 - winner][2] for ref in REFERENCE.values() if len(ref) == 2)
    return dict(
        finalist=results[0]["arms"][winner]["policy"],
        rows=costs,
        historical_avoided_s=avoided,
        paired_screen_s=elapsed,
        retrospective_net_s=avoided - elapsed,
    )


def matched_replay(weights, stress):
    """Read job 25554 JSONL files in 21853, 23585 order. No CUDA required."""
    results = []
    for path, code, size in ((weights, "75354bf1bf55", 4), (stress, "11a341f9a951", 1)):
        warm, *records = map(json.loads, path.read_text().splitlines())
        if (
            warm["code"] != code
            or len(records) != size
            or warm["device"] != "NVIDIA GeForce RTX 5080"
        ):
            raise ValueError(f"unexpected calibration deployment for {path}")
        results.extend(records)
    return summarize(results)


# Full-scoring job 24104. Bind each weight to its exact independent receipt.
HOLDOUT_SHA256 = {
    3.125e-5: "9ffad37b4e2959af4f42306ecdedb98464a9848fd2dbef3c2fb9fbe9976acac8",
    6.25e-5: "3d881735da33dbc7996c65b950c6518c614981659ca67a6e00872062a916a873",
}


def weighted_veto(weight, receipt):
    """Replay the #1533 CXR veto. A lower bound can reject, never qualify."""
    from hashlib import sha256

    raw = receipt.read_bytes()
    if sha256(raw).hexdigest() != HOLDOUT_SHA256.get(weight):
        raise ValueError("wrong job 24104 receipt for finalist")
    data = json.loads(raw)
    seed = data["seed"]
    if seed in REFERENCE or seed != 168902 or data["settings"]["target_weight"] != weight:
        raise ValueError("expected independent finalist scoring")
    audit = data["records"]["line_grid_resolved"]["truncation_audit"]
    stats = audit.get("cxr_yield_statistics", {})
    n = stats.get("n_electrons")
    r = stats.get("relative_se", np.nan)
    h = stats.get("max_electron_share", np.nan)
    if n != 512 or not (0 < r <= 1 and 1 / n <= h <= 1):
        raise ValueError("invalid family diagnostics")
    # The largest family supplies fraction f of centered squared deviations.
    # Equal division of the remainder minimizes the sum of squared fractions.
    moment = (n - 1) * r * r / n
    f = (h - 1 / n) ** 2 / moment
    ess = 1 / (moment + 1 / n)
    lower = f**2 + (1 - f) ** 2 / (n - 1) - 1 / n
    gates = dict(
        rse=r <= 0.1,
        ess=ess >= 100,
        max_share=h <= 0.05,
        vov_lower_bound=lower <= 0.01,
        upper_edge=audit["upper_fraction_bound"] <= audit["truncation_limit"],
    )
    return dict(
        seed=seed,
        roots=n,
        rse=r,
        ess=ess,
        max_share=h,
        vov_lower_bound=lower,
        failed=[name for name, passed in gates.items() if not passed],
    )


def replay_decision(weights, stress, receipt):
    """Rank only calibrated arms, then apply the independent, veto-only audit."""
    result = matched_replay(weights, stress)
    holdout = weighted_veto(result["finalist"]["target_weight"], receipt)
    return dict(
        **result, holdout=holdout, confirmation="rejected" if holdout["failed"] else "unresolved"
    )


if __name__ == "__main__":
    from pyrite._backend import BACKEND

    print(
        json.dumps(
            dict(
                device=BACKEND.device.name,
                warmup_s=[transport(case_for(168901, n=2), mode)[1] for mode in (False, True)],
            )
        ),
        flush=True,
    )
    results = []
    for seed in REFERENCE:
        result = measure(seed)
        print(json.dumps(result), flush=True)
        results.append(result)
    try:
        print(json.dumps(summarize(results)))
    except ValueError as error:
        raise SystemExit(f"{error}, no finalist") from error
