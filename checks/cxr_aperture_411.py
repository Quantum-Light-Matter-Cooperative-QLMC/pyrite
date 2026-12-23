"""CPU angular acceptance study for #411. Run pixi run --locked python -m checks.cxr_aperture_411."""

import argparse
from time import perf_counter

import numpy as np

from checks import cxr_batch_411 as batch
from checks import cxr_flight_sampling_411 as flight
from checks.cxr_filter_first_collision_411 import disk_cone_bounds_rad
from pyrite.montecarlo.geometry import sample_to_lab_R

# Each annulus ends on a measurement boundary. The last ring covers the hemisphere
# facing away from the detector.
AREAS = (0.0066, 0.066, 0.66, 2 * np.pi, 4 * np.pi)
ORDERS = ((1, 4), (2, 4), (2, 10), (4, 9), (5, 12))
DRAWS = 48
SLAB_RADIUS_MM = np.linalg.norm([0.5, 0.5, 0.0004605])


def grid(refinement=1, *, areas=AREAS, orders=ORDERS, polar_deg=119):
    """Nested cones at a lab polar angle in degrees, lab azimuth zero, returned in sample axes."""
    theta = np.deg2rad(polar_deg)
    rotation = sample_to_lab_R(*np.deg2rad([17, 130]))
    axis = np.array([np.sin(theta), 0, np.cos(theta)])
    tangent = np.array([np.cos(theta), 0, -np.sin(theta)])
    nodes = []
    weights = []
    stops = []
    low = 0.0
    for high, (radial, azimuth) in zip(areas, orders, strict=True):
        x, w = np.polynomial.legendre.leggauss(radial * refinement)
        phi = (np.arange(azimuth * refinement) + 0.5) * 2 * np.pi / (azimuth * refinement)
        mu = 1 - (low + (high - low) * (1 + x) / 2) / (2 * np.pi)
        ring = np.cos(phi[:, None]) * tangent + np.sin(phi[:, None]) * [0, 1, 0]
        rays = mu[:, None, None] * axis + np.sqrt(1 - mu**2)[:, None, None] * ring
        nodes.append(rays.reshape(-1, 3) @ rotation)
        weights.append(np.repeat(w, len(phi)) * (high - low) / (2 * len(phi)))
        stops.append(sum(len(a) for a in weights))
        low = high
    return np.vstack(nodes), np.concatenate(weights), stops


def variance_ratio(mass, edges, plans, stop):
    """Variance ratio and mean hit probability for this proposal and cone."""
    means = []
    noise = []
    hits = []
    for a, b, q in zip(edges[:-1], edges[1:], plans, strict=True):
        m = mass[a:b, :stop]
        y = m.sum()
        means.append(y)
        inside = q[:, :stop]
        hits.append(inside.sum())
        # The zero response outside the cone still contributes to variance.
        noise.append(((m - y * inside) ** 2 / inside).sum() + y * y * q[:, stop:].sum())
    v = np.var(means, ddof=1)
    return v / (v + np.mean(noise) / DRAWS), np.mean(hits)


def sample(slots, edges, seeds, d, w, repeat):
    qs = batch.plans(slots, edges, d, w)
    pairs = batch.draw_pairs(qs, edges, seeds, DRAWS, repeat)
    bins, weights = batch.score(slots, d, w, pairs)
    return qs, pairs, bins, weights


def resolution_check(rows, slots, edges, seeds, fine):
    """Change the node budget independently of the solid angle."""
    for index in (1, 2):
        area = AREAS[index]
        for rule in ((1, 4), (2, 6), (4, 8)):
            d, w, _ = grid(areas=[area], orders=[rule])
            mass = np.array([flight.flight_masses(slots, n) for n in d]).T * w
            direct_times = []
            sampled_times = []
            for repeat in range(6):
                for targeted in (repeat % 2, 1 - repeat % 2):
                    start = perf_counter()
                    if targeted:
                        qs, pairs, _, weights = sample(slots, edges, seeds, d, w, repeat)
                        estimate = weights.reshape(len(seeds), DRAWS).mean(axis=1)
                        elapsed = perf_counter() - start
                        ids, j, q, *_ = pairs
                        np.testing.assert_allclose(weights * q, mass[ids, j], rtol=1e-10, atol=0)
                        assert np.isfinite(estimate).all()
                        sampled_times.append(elapsed)
                    else:
                        direct = flight.direct_band(rows, d, w).sum()
                        direct_times.append(perf_counter() - start)
                        np.testing.assert_allclose(direct, mass.sum(), rtol=1e-10, atol=0)
            ratio, _ = variance_ratio(mass, edges, qs, len(w))
            print(
                "fixed",
                area,
                len(w),
                "coarse/fine",
                direct / fine[index],
                "FOM",
                ratio * np.median(direct_times[1:]) / np.median(sampled_times[1:]),
                "direct",
                np.round(np.array(direct_times[1:]) * 1000, 2),
                "targeted",
                np.round(np.array(sampled_times[1:]) * 1000, 2),
            )


def benchmark(seeds):
    histories = [flight.prefix(None, seed=s) for s in seeds]
    rows, slots, edges = batch.pack(histories)
    d, w, stops = grid()
    mass = np.array([flight.flight_masses(slots, n) for n in d]).T * w
    refined, wr, ends = grid(2)
    fine = flight.direct_band(rows, refined, wr).cumsum()[np.array(ends) - 1]
    truth = mass.sum(axis=0).cumsum()[np.array(stops) - 1]
    print(
        "seeds",
        seeds[0],
        seeds[-1],
        "mean photons",
        truth / len(seeds),
        "coarse/fine",
        truth / fine,
    )
    times = {n: [] for n in (*stops, *[-s for s in stops])}
    proposals = {}
    for repeat in range(6):
        for arm in np.roll(list(times), 3 * repeat):
            stop = abs(arm)
            start = perf_counter()
            if arm > 0:
                direct = flight.direct_band(rows, d[:stop], w[:stop]).sum()
                elapsed = perf_counter() - start
                np.testing.assert_allclose(direct, mass[:, :stop].sum(), rtol=1e-10, atol=0)
            else:
                qs, pairs, bins, weights = sample(slots, edges, seeds, d[:stop], w[:stop], repeat)
                ids, j, q, *_ = pairs
                tallies = []
                for cut in stops if stop == len(w) else [stop]:
                    tallies.append(
                        np.where(j < cut, weights, 0).reshape(len(seeds), DRAWS).mean(axis=1)
                    )
                elapsed = perf_counter() - start
                assert np.all(np.diff(tallies, axis=0) >= 0) and np.isfinite(tallies).all()
                np.testing.assert_allclose(weights * q, mass[ids, j], rtol=1e-10, atol=0)
                assert np.array_equal(bins >= 0, weights > 0)
                proposals[stop] = qs
            if repeat:
                times[arm].append(elapsed)
    for area, stop in zip(AREAS, stops, strict=True):
        direct = np.median(times[stop])
        print("sr", area, "nodes", stop, "direct", np.round(np.array(times[stop]) * 1000, 2))
        for label, key in (("hits", len(w)), ("targeted", stop)):
            ratio, acceptance = variance_ratio(mass, edges, proposals[key], stop)
            sampled = np.median(times[-key])
            print(
                label,
                "P",
                acceptance,
                "Vratio",
                ratio,
                "FOM",
                ratio * direct / sampled,
                "ms",
                np.round(np.array(times[-key]) * 1000, 2),
            )

    resolution_check(rows, slots, edges, seeds, fine)


def support_grid(support_mm, refinement, polar_deg=119):
    """Partition the guaranteed, central and possible vacuum caps for a rotated disk."""
    inner, outer = disk_cone_bounds_rad(2.922, 20, support_mm)
    angles = [inner, np.arctan2(2.922, 20), outer]
    areas = 2 * np.pi * (1 - np.cos(angles))
    unique, inverse = np.unique(areas, return_inverse=True)
    d, w, stops = grid(refinement, areas=unique, orders=[(2, 6)] * len(unique), polar_deg=polar_deg)
    return d, w, np.asarray(stops)[inverse]


def cap_totals(mass, weights, stops):
    """Integrate per-primary band photons/sr over nested caps, retaining primary pairing."""
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("expected finite nonnegative angular mass")
    return np.cumsum(mass * weights, axis=1)[:, stops - 1]


def support_study():
    """Condition on a centered support ball without assigning any exit positions."""
    seeds = np.arange(421, 453)
    rows, slots, edges = batch.pack([flight.prefix(None, seed=s) for s in seeds])
    for support in (0.01, 0.05, SLAB_RADIUS_MM):
        for refinement in (1, 2):
            d, w, stops = support_grid(support, refinement)
            mass = np.array([flight.flight_masses(slots, n) for n in d]).T
            totals = cap_totals(np.add.reduceat(mass, edges[:-1], axis=0), w, stops)
            direct = flight.direct_band(rows, d, w).cumsum()[stops - 1]
            np.testing.assert_allclose(totals.sum(axis=0), direct, rtol=1e-10, atol=0)
            # Difference within each primary before estimating uncertainty.
            annulus = totals[:, 2] - totals[:, 0]
            values = np.column_stack((totals, annulus))
            print("support mm", support, "nodes", len(w), "inner center outer annulus")
            print(
                "mean",
                values.mean(axis=0),
                "SE",
                values.std(axis=0, ddof=1) / np.sqrt(len(seeds)),
                flush=True,
            )


def cone_bands(rows, angle, refinement, area=0.066):
    """Per-primary photons in five adjacent 250 eV bands for one angular cone."""
    directions, weights, _ = grid(refinement, areas=[area], orders=[(2, 6)], polar_deg=angle)
    return band_caps(rows, directions, weights, [len(weights)])[0]


def band_caps(rows, directions, weights, stops):
    """Accumulate nested cones in one pass, preserving primary and band axes."""
    caps = {}
    bands = [(lo, lo + 250) for lo in range(250, 1500, 250)]
    totals = np.zeros((rows["Ne"], len(bands)))
    for index, (direction, weight) in enumerate(zip(directions, weights, strict=True), 1):
        audit = dict(
            mass_only=True,
            band_eV=flight.BAND,
            start_eV=flight.BAND[0],
            stop_eV=flight.BAND[1],
            spectral_bands_eV=bands,
            n_electrons=rows["Ne"],
        )
        # As in flight_masses, ignore overflow in the unused edge-bound diagnostic.
        with np.errstate(over="ignore"):
            flight.mc_cxr_spectrum(
                rows,
                np.array(flight.BAND),
                **flight.PARAMS,
                n_hat=direction,
                truncation_audit=audit,
            )
        mass = audit.get("electron_spectral_mass", np.zeros_like(totals.T))
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError("invalid angular mass")
        np.testing.assert_allclose(mass.sum(), audit.get("band_mass", 0.0), rtol=1e-10, atol=0)
        totals += weight * mass.T
        if index in stops:
            caps[index] = totals.copy()
    return np.stack([caps[stop] for stop in stops])


def tolerance_study():
    """Test a 1% center-count tolerance on the two fixed held-out axes."""
    rows = batch.pack([flight.prefix(None, seed=s) for s in range(453, 485)])[0]
    for angle in (119, 165):
        for support in (0.010, 0.015):
            for refinement in (1, 2):
                d, w, stops = support_grid(support, refinement, angle)
                inner, center, outer = band_caps(rows, d, w, stops)
                print("angle, support mm, refinement", angle, support, refinement)
                scale = np.append(center.mean(axis=0), center.sum(axis=1).mean())
                print("center", scale)
                for side, a, b in (("loss", center, inner), ("gain", outer, center)):
                    delta, _ = paired_difference(a, b)
                    margin, se = paired_difference(a - b, 0.01 * center)
                    print(
                        side, "percent", 100 * delta / scale, "excess", margin, "SE", se, flush=True
                    )


def weakest(scan):
    """Select by training mean over all five bands at fixed acceptance."""
    return min(scan, key=lambda angle: scan[angle].sum(axis=1).mean())


def paired_difference(candidate, reference):
    """Candidate minus reference for each band and their sum, paired by primary."""
    delta = candidate - reference
    values = np.column_stack((delta, delta.sum(axis=1)))
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))


def weak_direct_study():
    """Freeze the low-yield angle before scoring any held-out histories."""

    def histories(start):
        return batch.pack([flight.prefix(None, seed=s) for s in range(start, start + 16)])[0]

    train = histories(421)
    scan = {angle: cone_bands(train, angle, 1) for angle in range(15, 180, 15)}
    angle = weakest(scan)
    print("training means", {a: float(m.sum(axis=1).mean()) for a, m in scan.items()})
    print("selected polar angle", angle, flush=True)
    inner, outer = disk_cone_bounds_rad(2.922, 20, SLAB_RADIUS_MM)
    small, large = 2 * np.pi * (1 - np.cos([inner, outer]))
    for start in (453, 469):
        rows = histories(start)
        for refinement in (1, 2):
            candidate = cone_bands(rows, angle, refinement)
            reference = cone_bands(rows, 119, refinement)
            print("first seed, refinement", start, refinement)
            for label, values in (("selected", candidate), ("119", reference)):
                print(label, values.mean(axis=0), "total", values.sum(axis=1).mean())
            delta, se = paired_difference(candidate, reference)
            print("difference by band and total", delta, "paired SE", se)
            possible = cone_bands(rows, angle, refinement, large)
            guaranteed = cone_bands(rows, 119, refinement, small)
            gap, error = paired_difference(possible, guaranteed)
            print(
                "outer selected, inner 119",
                possible.sum(axis=1).mean(),
                guaranteed.sum(axis=1).mean(),
                "gap",
                gap,
                "SE",
                error,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--weak-direct", action="store_true", help="scan and test a low-yield cone")
    modes.add_argument(
        "--support", action="store_true", help="bound vacuum counts by source extent"
    )
    modes.add_argument(
        "--tolerance", action="store_true", help="test 1% vacuum disk bounds by band"
    )
    args = parser.parse_args()
    if args.weak_direct:
        weak_direct_study()
    elif args.tolerance:
        tolerance_study()
    elif args.support:
        support_study()
    else:
        for first in (421, 437):
            benchmark(np.arange(first, first + 16))
