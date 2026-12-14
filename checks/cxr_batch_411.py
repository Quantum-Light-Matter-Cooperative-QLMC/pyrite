"""CPU-only escaped CXR experiment. Run pixi run --locked python -m checks.cxr_batch_411."""

from time import perf_counter

import numpy as np

from checks import cxr_flight_sampling_411 as flight
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import sincsq_tail
from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS


def pack(histories):
    """Join identical h-BN fixtures. Keep both primary and unique row labels."""
    counts = [flight._check_rows(h) for h in histories]
    batch = dict(histories[0])
    for key in _SEG_ARRAYS:
        if key in batch:
            batch[key] = np.concatenate([h[key] for h in histories])
    owners = np.repeat(np.arange(len(counts)), counts)
    batch.update(Ne=len(counts), elec_id=owners, electron_id=owners)
    # The unnormalized per-flight audit indexes one contiguous sequence.
    slots = dict(batch, Ne=1, flight_id=np.arange(len(owners)))
    return batch, slots, np.cumsum([0, *counts])


def plans(slots, edges, directions, omega):
    raw = flight.pilot_weights(slots, directions, omega)
    return [
        flight.normalize_proposal(raw[a:b], omega)
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]


def quantiles(centers, widths, u):
    """Vectorized inversion of the truncated sinc-squared CDF on bin edges."""
    x0 = (flight.BAND[0] - centers) / widths
    base = sincsq_tail(x0)

    def integral(edge):
        x = (edge - centers) / widths
        return sincsq_tail(x) - base + ((x0 < 0) & (x >= 0))

    target = u * integral(flight.BAND[1])
    lo = np.zeros(len(u), dtype=int)
    hi = np.full_like(lo, len(flight.ENERGY))
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        above = integral(flight.BAND[0] + 0.25 * mid) > target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return lo


def lines(slots, indices, direction):
    """Collect all combined lines with draw IDs, even for repeated flights."""
    rows = {k: v[indices] if k in _SEG_ARRAYS else v for k, v in slots.items()}
    ids = np.arange(len(indices))
    rows.update(Ne=len(ids), elec_id=ids, electron_id=ids)
    audit = {"collect": [], "attribute": {"top": np.iinfo(np.int32).max}}
    flight.mc_cxr_spectrum(
        rows, np.array(flight.BAND), **flight.PARAMS, n_hat=direction, truncation_audit=audit
    )
    records = [r["lines_by_mass"] for r in audit.get("attribution", [])]
    if sum(len(r["electron"]) for r in records) != sum(len(c[0]) for c in audit["collect"]):
        raise ValueError("missing line ownership")
    return records


def draw_pairs(distributions, edges, seeds, count, repeat):
    pairs = []
    for offset, q, seed in zip(edges[:-1], distributions, seeds, strict=True):
        rng = np.random.Generator(np.random.Philox([int(seed), repeat, 411]))
        i, j = np.unravel_index(rng.choice(q.size, size=count, p=q.ravel()), q.shape)
        pairs.append((i + offset, j, q[i, j], rng.random(count), rng.random(count)))
    return tuple(np.concatenate(column) for column in zip(*pairs, strict=True))


def score(slots, directions, omega, pairs):
    """One group per occupied direction. Zero-mass draws retain zero weight."""
    ids, j, q, u, v = pairs
    parts = []
    for key in np.unique(j):
        draw = np.flatnonzero(j == key)
        for r in lines(slots, ids[draw], directions[key]):
            parts.append((draw[r["electron"]], r["E_res_eV"], r["width_eV"], r["weight"]))
    bins = np.full(len(ids), -1, dtype=int)
    weights = np.zeros(len(ids))
    if not parts:
        return bins, weights
    owner, center, width, w = (np.concatenate(c) for c in zip(*parts, strict=True))
    if not (np.isfinite([center, width, w]).all() and np.all(width > 0) and np.all(w >= 0)):
        raise ValueError("invalid resonance coefficients")
    masses = flight.line_band_masses(np.pi / width, center, w, *flight.BAND)
    if not np.all(np.isfinite(masses)):
        raise ValueError("invalid integrated mass")
    order = np.argsort(owner, kind="stable")
    unique, starts, sizes = np.unique(owner[order], return_index=True, return_counts=True)
    # Local CDF per draw avoids loss of weak lines against a large batch total.
    matrix = np.zeros((len(unique), sizes.max()))
    matrix[
        np.repeat(np.arange(len(unique)), sizes), np.arange(len(order)) - np.repeat(starts, sizes)
    ] = masses[order]
    cdf = matrix.cumsum(axis=1)
    total = cdf[:, -1]
    live = total > 0
    keep = unique[live]
    target = np.minimum(u[keep] * total[live], np.nextafter(total[live], 0))
    selected = order[starts[live] + (cdf[live] <= target[:, None]).sum(axis=1)]
    bins[keep] = quantiles(center[selected], width[selected], v[keep])
    weights[keep] = total[live] * omega[j[keep]] / q[keep]
    return bins, weights


def check_replay(histories, seeds, directions, omega):
    """Changing primary order must preserve each seeded mark."""

    def replay(group, keys):
        _, slots, edges = pack(group)
        qs = plans(slots, edges, directions, omega)
        pairs = draw_pairs(qs, edges, keys, 48, 77)
        bins, weights = score(slots, directions, omega, pairs)
        local = pairs[0] - np.repeat(edges[:-1], 48)
        return [x.reshape(len(keys), 48) for x in (local, pairs[1], bins, weights)]

    forward = replay(histories, seeds)
    reverse = replay(histories[::-1], seeds[::-1])
    for left, right in zip(forward, reverse, strict=True):
        np.testing.assert_array_equal(left, right[::-1])


def benchmark(seeds):
    print("primary seeds", seeds[0], seeds[-1])
    histories = [flight.prefix(None, seed=s) for s in seeds]
    batch, slots, edges = pack(histories)
    directions, omega = flight.sphere(8)
    exact = np.array([flight.flight_masses(slots, n) for n in directions]).T * omega
    truth = np.add.reduceat(exact.sum(axis=1), edges[:-1])
    refvar = truth.var(ddof=1)
    print("mean, primary CV", truth.mean(), np.sqrt(refvar) / truth.mean())
    times = {n: [] for n in (0, 12, 24, 48, 96, 192)}
    for repeat in range(6):
        for count in np.roll(list(times), repeat):
            start = perf_counter()
            if count == 0:
                direct = flight.direct_band(batch, directions, omega)
                elapsed = perf_counter() - start
                np.testing.assert_allclose(direct, exact.sum(axis=0), rtol=1e-10, atol=0)
            else:
                qs = plans(slots, edges, directions, omega)
                pairs = draw_pairs(qs, edges, seeds, count, repeat)
                setup = perf_counter() - start
                bins, w = score(slots, directions, omega, pairs)
                estimate = w.reshape(len(seeds), count).mean(axis=1)
                elapsed = perf_counter() - start
                ids, j, q, *_ = pairs
                np.testing.assert_allclose(w * q, exact[ids, j], rtol=1e-10, atol=0)
                assert np.array_equal(bins >= 0, w > 0)
                print(count, repeat, "setup", setup, "elapsed", elapsed, "mean", estimate.mean())
            if repeat:
                times[count].append(elapsed)
    check_replay(histories, seeds, directions, omega)
    noise = np.mean(
        [
            np.sum((exact[a:b] - y * q) ** 2 / q)
            for a, b, y, q in zip(edges[:-1], edges[1:], truth, qs, strict=True)
        ]
    )
    for n, t in times.items():
        ratio = refvar / (refvar + noise / n) if n else 1.0
        print(
            n,
            "median range",
            np.median(t),
            min(t),
            max(t),
            "variance ratio",
            ratio,
            "FOM",
            ratio * np.median(times[0]) / np.median(t),
        )


if __name__ == "__main__":
    for start_seed in (421, 437):
        benchmark(np.arange(start_seed, start_seed + 16))
