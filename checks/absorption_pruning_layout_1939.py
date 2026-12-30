"""Reconstruct the eleven photon slices of the frozen #1939 tungsten calibration.

This CPU work model uses one absorber, positive incident energies in keV,
grid nodes in eV and a path length in Å per affine piece. It counts pairs
without evaluating a new spectrum or timing a scorer. The optional fast-grid
diagnostic applies the refinement rule to existing unpruned node values.
"""

import argparse
import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.spectrum._brem_fast_grid import _refine, sample_indices
from pyrite.montecarlo.spectrum._escape_pruning import piece_keep

POPULATION = "6cd3538e7b93c7aa9b75aa95f656378800638ff3034ce4edaf4cab0b5838a0c2"


class Slice(NamedTuple):
    retained: int
    cells: int
    supported: int

    @property
    def cost(self):
        """Hundredths of the original work unit, including staging and unsupported pairs."""
        return 100 * self.supported + 7 * (self.cells - self.supported) + 1200 * self.retained


def _retained(sorted_paths, minimum):
    """Find the first dropped piece using the actual rounded screen, including ties."""
    mu = np.array([[minimum]])

    def dropped(path):
        point = np.array([[path]])
        return not piece_keep(point, point, mu, 1e-9)[0]

    return bisect_left(sorted_paths, True, key=dropped)


def price_slices(grid, mu, energy, path, *, stride=16, width=512):
    """Count each allowed slice without materializing a piece-by-node matrix."""
    # The production screen conservatively retains nonfinite depths. Such
    # pieces would break the monotone cut used by this particular census.
    if (
        any(
            a.ndim != 1
            or not a.size
            or a.dtype != np.float64
            or not np.all(np.isfinite(a) & (a >= 0))
            for a in (grid, mu, energy, path)
        )
        or grid.shape != mu.shape
        or energy.shape != path.shape
        or grid[0] <= 0
        or np.any(np.diff(grid) <= 0)
        or energy.min() <= 0
        or not math.isfinite(1000 * float(energy.max()))
        or not math.isfinite(float(mu.max()) * float(path.max()))
        or stride <= 0
        or width <= 0
    ):
        raise ValueError("invalid single-layer calibration population")

    bounds = [*range(0, len(grid), stride), len(grid)]
    groups = defaultdict(list)
    for j, a in enumerate(bounds[:-1]):
        minima = np.minimum.accumulate(mu[a : a + width])
        for b in bounds[j + 1 :]:
            if b - a > width:
                break
            groups[minima[b - a - 1]].append((a, b))

    # A lower attenuation minimum can only keep more pieces. Add each
    # piece to the histogram once, at its last supported photon count.
    order = np.argsort(path)
    paths = path[order]
    tips = np.searchsorted(grid, 1000 * energy[order], side="right")
    hist = np.zeros(len(grid) + 1, dtype=np.int64)
    previous = 0
    prices = {}
    for minimum in sorted(groups, reverse=True):
        retained = _retained(paths, minimum)
        hist += np.bincount(tips[previous:retained], minlength=len(hist))
        previous = retained
        # Node i receives a pair iff the supported prefix contains > i nodes.
        active = np.cumsum(hist[:0:-1])[::-1]
        prefix = np.concatenate(([0], np.cumsum(active)))
        for a, b in groups[minimum]:
            prices[a, b] = Slice(retained, (b - a) * retained, int(prefix[b] - prefix[a]))
    return prices


def fit(prices, nodes, blocks):
    """Least cost for exactly this many slices, breaking ties by earlier cuts."""
    best = {0: (0, ())}
    for _ in range(blocks):
        following = {}
        for (a, b), item in prices.items():
            if a in best:
                cost, ends = best[a]
                candidate = (cost + item.cost, (*ends, b))
                if b not in following or candidate < following[b]:
                    following[b] = candidate
        best = following
    if nodes not in best:
        raise ValueError("no complete photon partition")
    return best[nodes][1]


def describe(prices, stops):
    items = [prices[a, b] for a, b in zip((0, *stops[:-1]), stops, strict=True)]
    return dict(
        stops=stops,
        retained=[item.retained for item in items],
        staged=sum(item.retained for item in items),
        cells=sum(item.cells for item in items),
        supported=sum(item.supported for item in items),
        cost_hundredths=sum(item.cost for item in items),
    )


def check_sweeps(layouts, rows, pieces):
    """Check every slice against the independently recorded GPU compaction counts."""
    for row in rows:
        for arm, key in (("P", "standard"), ("C", "standard"), ("L", "fitted"), ("B", "fitted")):
            info = row[arm]
            expected = layouts[key]
            stops = expected["stops"]
            blocks = [
                [b - a, info["n_segments"], pieces, count]
                for a, b, count in zip((0, *stops[:-1]), stops, expected["retained"], strict=True)
            ]
            if info["setup"]["blocks"] != blocks:
                raise ValueError("device compaction differs from the calibration census")


def fast_grid_work(grid, mu, energy, spectrum):
    """Price the single-layer sampling rules even if the device would decline.

    Use the original auto values at sampled nodes. The count after refinement
    is conditional on those values, not a prediction of the adaptive dispatch.
    """
    ends = np.searchsorted(grid, 1000.0 * energy, side="right")
    hist = np.bincount(ends, minlength=len(grid) + 1)
    # A cutoff with j supported nodes keeps j-1 and j when they exist.
    adjacent = np.flatnonzero(hist[1:] + hist[:-1])
    initial = np.union1d(adjacent, sample_indices(grid, mu[None, :]))
    extra = _refine(grid, initial, spectrum[initial])
    direct = np.union1d(initial, extra)
    support = np.cumsum(hist[:0:-1])[::-1]
    steps = np.diff(grid)
    return dict(
        nodes=len(grid),
        spacing_ratio=float(steps.max() / steps.min()),
        cutoff_nodes=len(adjacent),
        initial_nodes=len(initial),
        refined_nodes=len(direct),
        supported_pairs=int(support.sum()),
        initial_pairs=int(support[initial].sum()),
        refined_pairs=int(support[direct].sum()),
    )


def replay(population, archives=(), *, fast_grid=False):
    """Fail if the pinned calibration generates different boundaries."""
    if file_sha256(population) != POPULATION:
        raise ValueError("unregistered tungsten calibration")
    from checks import absorption_pruning_adaptive_1939 as study
    from checks.absorption_pruning_reference_1939 import verify_manifest

    with np.load(population, allow_pickle=False) as data:
        grid, paths = data["grid"], data["path"]
        mu, energy = data["mu"], data["energy"]
        prices = price_slices(grid, mu, energy, paths)
    stops = fit(prices, len(grid), 11)
    if stops != study.FITTED:
        raise ValueError("calibration no longer reproduces the frozen photon partition")
    uniform = (*range(256, len(grid), 256), len(grid))
    layouts = dict(
        standard=describe(prices, study.STANDARD),
        uniform_256=describe(prices, uniform),
        fitted=describe(prices, stops),
    )
    checked = []
    diagnostics = {}
    for folder in archives:
        manifest = folder / "SHA256SUMS"
        if file_sha256(manifest) not in study.CALIBRATION_MANIFESTS.values():
            raise ValueError("unknown device calibration")
        verify_manifest(manifest)
        rows = study.read_rows(folder / "layout")
        check_sweeps(layouts, rows, len(paths))
        if fast_grid:
            auto = study.checked_fields(folder / "layout", "0-A", rows[0]["A"])
            if not np.array_equal(auto["E_grid_brem"], grid):
                raise ValueError("calibration grid changed")
            diagnostics[folder.name] = fast_grid_work(grid, mu, energy, auto["brem_wide"])
        checked.append(folder.name)
    if fast_grid:
        if not diagnostics:
            raise ValueError("fast-grid counts require a calibration archive")
        layouts["fast_grid"] = diagnostics
    return dict(**layouts, checked=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population", type=Path, help="population.npz from QLMC job 26084")
    parser.add_argument(
        "archives", type=Path, nargs="*", help="original device calibration archives"
    )
    parser.add_argument(
        "--fast-grid", action="store_true", help="count direct nodes using archived auto spectra"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(replay(args.population, args.archives, fast_grid=args.fast_grid), indent=2)
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Layout replay failed ({exc})\n")
