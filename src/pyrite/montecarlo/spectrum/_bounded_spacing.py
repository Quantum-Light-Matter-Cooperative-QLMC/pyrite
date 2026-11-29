"""Bounded two-pass FP64 weighted width selection (#1527).

The caller must replay identical valid sample pairs in the same row order.
This component deliberately refuses ambiguous quantiles rather than relaxing
sinc_spacing_from_samples' numerical contract. No transport or spill policy is
selected here. State consists only of fixed histograms and an admitted bracket.
"""

from dataclasses import dataclass

import numpy as np

PREFIX_BITS = 16
BRACKET_CAP = 65_536
_CHUNK_ROWS = 65_536


class SpacingRefusal(ValueError):
    """The bounded selector cannot certify a result within its budget."""


def _pairs(width, weight):
    if (
        width.ndim != 1
        or width.shape != weight.shape
        or width.dtype != np.float64
        or weight.dtype != np.float64
    ):
        raise SpacingRefusal("bounded spacing requires paired FP64 arrays")
    for start in range(0, width.size, _CHUNK_ROWS):
        w = width[start : start + _CHUNK_ROWS]
        t = weight[start : start + _CHUNK_ROWS]
        if not (np.all(np.isfinite(w) & (w > 0)) and np.all(np.isfinite(t) & (t > 0))):
            raise SpacingRefusal("bounded spacing requires finite positive pairs")
        yield w, t


def _keys(width, bits):
    return (width.view(np.uint64) >> (64 - bits)).astype(np.intp)


@dataclass(frozen=True)
class SpacingBracket:
    bits: int
    rows: int
    lower: int
    upper: int
    kept: int
    total: float
    target_low: float
    target_high: float


class WidthHistogram:
    """Accumulate positive FP64 width prefixes and weights in bounded memory.

    The two arrays and row count are sufficient for a block checkpoint. A
    caller should publish a checkpoint only after the corresponding transport
    block has committed successfully.
    """

    def __init__(self, bits=PREFIX_BITS):
        if not 12 <= bits <= 20:
            raise ValueError("spacing prefix must be between 12 and 20 bits")
        self.bits = bits
        self.mass = np.zeros(1 << bits, dtype=np.float64)
        self.counts = np.zeros(1 << bits, dtype=np.int64)
        self.rows = 0

    @property
    def nbytes(self):
        return self.mass.nbytes + self.counts.nbytes

    def add(self, width, weight):
        for w, t in _pairs(width, weight):
            keys = _keys(w, self.bits)
            self.mass += np.bincount(keys, weights=t, minlength=self.mass.size)
            self.counts += np.bincount(keys, minlength=self.counts.size)
            self.rows += w.size

    def snapshot(self):
        """Independent, bounded, host-only state for the restart codec."""
        return self.bits, self.rows, self.mass.copy(), self.counts.copy()

    @classmethod
    def restore(cls, state):
        bits, rows, mass, counts = state
        obj = cls(bits)
        obj.rows = rows
        obj.mass[:] = mass
        obj.counts[:] = counts
        return obj

    def bracket(self, limit, *, cap=BRACKET_CAP):
        if not 0.0 < limit < 1.0 or cap < 1:
            raise SpacingRefusal("bounded spacing requires a positive limit and row cap")
        if not self.rows:
            raise SpacingRefusal("empty spacing population")
        occupied = np.flatnonzero(self.counts)
        cumulative = np.cumsum(self.mass[occupied])
        total = float(cumulative[-1])
        low, high = _target_band(total, limit, self.rows)
        if high > total:
            raise SpacingRefusal("rounding band reaches the end of the population")
        lower, upper = map(int, occupied[np.searchsorted(cumulative, [low, high])])
        kept = int(self.counts[lower : upper + 1].sum())
        if kept > cap:
            raise SpacingRefusal(f"spacing bracket has {kept} rows (cap {cap})")
        return SpacingBracket(self.bits, self.rows, lower, upper, kept, total, low, high)


def _target_band(total, limit, rows):
    """Outward band covering old stable-sort and both bounded-pass sums.

    For nonnegative normal finite totals, sequential addition has relative
    error bounded by gamma_k = ku/(1-ku), u=eps/2. Each histogram prefix or
    replay prefix has at most 4*n+8 additions along any contributing path:
    per-chunk sum, chunk accumulation, occupied-bin prefix, and final add.
    The old sorted prefix/total and multiplication by limit fit this bound
    too. Comparing an approximate prefix with an approximate target may thus
    involve four such relative errors. The factor below exceeds their product
    bounds for the admitted n*u range; nextafter rounds the band outwards.
    Refuse underflow/overflow-sensitive targets or excessive error instead of
    making a certification claim outside those assumptions.
    """
    info = np.finfo(np.float64)
    target = float(limit * total)
    margin = 32 * (rows + 4) * info.eps
    if not np.isfinite(total) or target < 2 * info.tiny or margin >= 0.01:
        raise SpacingRefusal("spacing rounding band outside admitted range")
    low = float(np.nextafter(target * (1 - margin), -np.inf))
    high = float(np.nextafter(target * (1 + margin), np.inf))
    return low, high


class BracketSamples:
    """Replay only the admitted width interval; count and sum the lower tail."""

    def __init__(self, plan):
        self.plan = plan
        self.width = np.empty(plan.kept, dtype=np.float64)
        self.weight = np.empty(plan.kept, dtype=np.float64)
        self.cursor = 0
        self.seen = 0
        self.below = 0.0

    @property
    def nbytes(self):
        return self.width.nbytes + self.weight.nbytes

    def add(self, width, weight):
        plan = self.plan
        for w, t in _pairs(width, weight):
            key = _keys(w, plan.bits)
            inside = (key >= plan.lower) & (key <= plan.upper)
            end = self.cursor + int(inside.sum())
            if end > plan.kept or self.seen + w.size > plan.rows:
                raise SpacingRefusal("spacing replay population grew")
            self.width[self.cursor : end] = w[inside]
            self.weight[self.cursor : end] = t[inside]
            self.cursor = end
            self.seen += w.size
            self.below += float(t.sum(where=key < plan.lower, dtype=np.float64))

    def snapshot(self):
        """Save only initialized entries, never uninitialized buffer contents."""
        return (
            self.plan,
            self.seen,
            self.below,
            self.width[: self.cursor].copy(),
            self.weight[: self.cursor].copy(),
        )

    @classmethod
    def restore(cls, state):
        plan, seen, below, width, weight = state
        obj = cls(plan)
        obj.cursor = width.size
        obj.seen = seen
        obj.below = below
        obj.width[: obj.cursor] = width
        obj.weight[: obj.cursor] = weight
        return obj

    def resolve(self):
        """Return the stable-sort width, aliased fraction and row count, or refuse.

        Require both rounding-band endpoints to select the same width. In
        particular, do not use a near-width tolerance where a large tied
        weight could make the reported alias fraction discontinuous.
        """
        plan = self.plan
        if self.cursor != plan.kept or self.seen != plan.rows:
            raise SpacingRefusal("spacing replay population changed")
        order = np.argsort(self.width, kind="stable")
        width, weight = self.width[order], self.weight[order]
        cumulative = self.below + np.cumsum(weight)
        if self.below >= plan.target_low or cumulative[-1] < plan.target_high:
            raise SpacingRefusal("spacing rounding band escaped bracket")
        lo, hi = np.searchsorted(cumulative, [plan.target_low, plan.target_high])
        if width[lo] != width[hi]:
            raise SpacingRefusal("spacing rounding band contains distinct widths")
        value = float(width[lo])
        below = int(np.searchsorted(width, value, side="left"))
        alias = (self.below + float(weight[:below].sum())) / plan.total
        return value, alias, plan.rows


def _next_sorted_batch(replay, rows, cap, after_width, after_row):
    seen = 0
    widths = np.empty(0, dtype=np.float64)
    weights = np.empty(0, dtype=np.float64)
    indices = np.empty(0, dtype=np.int64)

    def consume(width, weight):
        nonlocal seen, widths, weights, indices
        for w, t in _pairs(width, weight):
            index = np.arange(seen, seen + w.size, dtype=np.int64)
            seen += w.size
            later = (w > after_width) | ((w == after_width) & (index > after_row))
            widths = np.concatenate((widths, w[later]))
            weights = np.concatenate((weights, t[later]))
            indices = np.concatenate((indices, index[later]))
            order = np.lexsort((indices, widths))[:cap]
            widths, weights, indices = widths[order], weights[order], indices[order]

    replay(consume)
    if seen != rows or widths.size != cap:
        raise SpacingRefusal("exact spacing replay population changed")
    return widths, weights, indices[-1]


def _sorted_replay_batches(replay, rows, cap):
    """Yield the next fixed-size stable-sort batch after each full replay."""
    after_width, after_row = 0.0, -1
    for remaining in range(rows, 0, -cap):
        width, weight, after_row = _next_sorted_batch(
            replay, rows, min(remaining, cap), after_width, after_row
        )
        after_width = width[-1]
        yield width, weight


def _continue_sum(total, weight):
    # Seed cumsum before the first addition to reproduce the stable-sort order.
    return np.cumsum(np.concatenate(([total], weight)))[1:]


def exact_spacing_by_replay(replay, rows, limit, *, cap=BRACKET_CAP):
    """Return the stable-sort width using fixed-size batches and repeated replay.

    The first traversal obtains the stable-sort total. The second stops at the
    crossing. Equal widths retain source order via their original row indices.
    The alias fraction uses the sequential prefix sum, with the usual
    summation-order rounding relative to the retained pairwise sum.
    """
    if rows < 1 or cap < 1 or not 0 <= limit < 1:
        raise SpacingRefusal("exact spacing replay needs rows, a positive cap and a valid limit")
    total = 0.0
    for _, weight in _sorted_replay_batches(replay, rows, cap):
        total = float(_continue_sum(total, weight)[-1])
    if not np.isfinite(total):
        raise SpacingRefusal("exact spacing replay weight overflow")

    target = limit * total
    prefix = below_last_width = last_width = 0.0
    for width, weight in _sorted_replay_batches(replay, rows, cap):
        cumulative = _continue_sum(prefix, weight)
        crossing = int(np.searchsorted(cumulative, target))
        if crossing < width.size:
            value = float(width[crossing])
            first = int(np.searchsorted(width, value))
            below = float(cumulative[first - 1]) if first else prefix
            return value, (below_last_width if value == last_width else below) / total, rows
        value = float(width[-1])
        if value != last_width:
            first = int(np.searchsorted(width, value))
            below_last_width = float(cumulative[first - 1]) if first else prefix
            last_width = value
        prefix = float(cumulative[-1])
    raise SpacingRefusal("exact spacing replay did not reproduce the quantile crossing")
