"""Piecewise Chebyshev evaluation of smooth near-line and analytic tail intervals.

The window endpoints are hard boundaries. Each output block is owned by
a fixed subset of rows or the original reducer. No interpolant spans a cutoff.
"""

from copy import copy
from unittest.mock import patch

import numba
import numpy as np
from numba import njit, prange

from pyrite._math_mode import active_math_mode
from pyrite.montecarlo.spectrum.cxr import _node_window as nw

from .coarse import ORIGINAL, sine

PLANNER = nw.row_window_plan
REDUCER = nw._window_reducer
# order, minimum block, maximum phase span, far width/distance, short sine, phase cutoff
MODES = {
    "tight": (24, 64, 4.0, 0.5, False, 100.0),
    "medium": (12, 32, 4.0, 0.5, False, 100.0),
    "medium_poly": (12, 32, 4.0, 0.5, True, 100.0),
    "wide": (12, 32, 8.0, 1.0, False, 100.0),
    "low": (8, 16, 4.0, 0.5, False, 100.0),
    "low_poly": (8, 16, 4.0, 0.5, True, 100.0),
    "mid50": (12, 32, 4.0, 0.5, False, 50.0),
    "mid25": (12, 32, 4.0, 0.5, False, 25.0),
    "low25": (8, 16, 4.0, 1.0, True, 25.0),
    "low12": (8, 16, 4.0, 1.0, True, 12.5),
}


@njit(inline="always", cache=True)
def sinc(x, short):
    if short:
        return sine(x)
    return nw._window_sinc2(x)


@njit(cache=True, fastmath={"contract"}, inline="always")
def interval(
    leaf,
    span,
    ratio,
    short,
    start,
    stop,
    centre,
    a,
    w,
    nd,
    m2,
    m3,
    m4,
    grid,
    delta,
    x,
    tree,
    sums,
    totals,
    tail,
):
    # Decompose the half-open interval into aligned power-of-two blocks.
    # Direct sums on fragments shorter than one leaf.
    N = len(x)
    p = start
    while p < stop:
        width = (p & -p) if p else leaf * (len(tree) // 2)
        while width >= leaf:
            if p + width <= stop:
                if tail:
                    if (width - 1) <= ratio * min(abs(p - nd), abs(p + width - 1 - nd)):
                        break
                elif (width - 1) * a * delta <= span:
                    break
            width //= 2
        if width < leaf:
            h = min(stop, p + leaf - p % leaf)
            if tail:
                for j in range(p, h):
                    sums[j] += w * nw._tail_value(m2, m3, m4, (j - nd) * delta)
            else:
                for j in range(p, h):
                    sums[j] += w * sinc(a * (grid[j] - centre), short)
            totals[1 if tail else 0] += h - p
            p = h
            continue
        row = (len(tree) // 2 * leaf + p) // width
        if tail:
            for j in range(N):
                dist = (p - nd) + (width - 1) * x[j]
                tree[row, j] += w * nw._tail_value(m2, m3, m4, dist * delta)
        else:
            for j in range(N):
                e = grid[p] + (width - 1) * delta * x[j]
                tree[row, j] += w * sinc(a * (e - centre), short)
        totals[1 if tail else 0] += N
        p += width


@njit(cache=True, fastmath={"contract"})
def fill(
    leaf, span, ratio, short, ids, centres, a, weights, g, node, lo, hi, mu, step, t, tree, sums
):
    totals = np.zeros(2, np.int64)
    for i in ids:
        c = centres[i]
        wt = weights[0, i]
        slope = a[i]
        m2, m3, m4 = mu[0, i], mu[1, i], mu[2, i]
        interval(
            leaf,
            span,
            ratio,
            short,
            lo[i],
            hi[i] + 1,
            c,
            slope,
            wt,
            node[i],
            m2,
            m3,
            m4,
            g,
            step,
            t,
            tree,
            sums,
            totals,
            False,
        )
        interval(
            leaf,
            span,
            ratio,
            short,
            0,
            lo[i],
            c,
            slope,
            wt,
            node[i],
            m2,
            m3,
            m4,
            g,
            step,
            t,
            tree,
            sums,
            totals,
            True,
        )
        interval(
            leaf,
            span,
            ratio,
            short,
            hi[i] + 1,
            len(g),
            c,
            slope,
            wt,
            node[i],
            m2,
            m3,
            m4,
            g,
            step,
            t,
            tree,
            sums,
            totals,
            True,
        )
    return totals


def compress(
    fill_fn, N, leaf, span, ratio, short, ids, centres, a, weights, g, node, lo, hi, mu, step
):
    angle = np.pi * (np.arange(N) + 0.5) / N
    t = 0.5 - 0.5 * np.cos(angle)
    b = np.sin(angle) * (-1.0) ** np.arange(N)

    def transfer(x):
        d = x[None, :] - t[:, None]
        u = b[:, None] / d
        return u / u.sum(axis=0, keepdims=True)

    leaves = 1 << int(np.ceil(np.log2(len(g) / leaf)))
    tree = np.zeros((leaves * 2, N))
    dense = np.zeros_like(g)
    nf = fill_fn(
        leaf,
        span,
        ratio,
        short,
        ids,
        centres,
        a,
        weights,
        g,
        node,
        lo,
        hi,
        mu,
        step,
        t,
        tree,
        dense,
    )
    width = leaves * leaf
    first = 1
    while width > leaf:
        left = t * ((width // 2 - 1) / (width - 1))
        stepper = transfer(np.r_[left, 1.0 - left[::-1]])
        tree[first * 2 : first * 4] += (tree[first : 2 * first] @ stepper).reshape(-1, N)
        width //= 2
        first *= 2
    dense += (tree[leaves:] @ transfer(np.linspace(0.0, 1.0, leaf))).ravel()[: len(g)]
    return dense, nf


class FastTree:
    def __init__(self, params, fill_fn=fill):
        self.fill_fn = fill_fn
        self.params = params
        self.calls = []

    def reducer(self):
        N, leaf, span, ratio, short, _xc = self.params
        baseline = REDUCER()

        def compute(centres, a, weights, g, node, lo, hi, mode, mu, step, bounds, out):
            if (
                active_math_mode() != "fast"
                or len(weights) != 1
                or len(g) < 4096
                or not np.allclose(g, g[0] + step * np.arange(len(g)), rtol=0, atol=2.0e-11)
            ):
                return baseline(centres, a, weights, g, node, lo, hi, mode, mu, step, bounds, out)
            admit = (mode != 2) & (hi >= lo) & (a > 0) & (a * step * (leaf - 1) <= span)
            phase = a * np.maximum(
                abs(g[lo.clip(0, len(g) - 1)] - centres), abs(g[hi.clip(0, len(g) - 1)] - centres)
            )
            ids = np.flatnonzero(admit & (phase < nw.VECTOR_SIN_LIMIT))
            selected = mode.copy()
            selected[ids] = 2
            if len(ids) < len(mode):
                baseline(centres, a, weights, g, node, lo, hi, selected, mu, step, bounds, out)
            dense, nf = compress(
                self.fill_fn,
                N,
                leaf,
                span,
                ratio,
                short,
                ids,
                centres,
                a,
                weights,
                g,
                node,
                lo,
                hi,
                mu,
                step,
            )
            out[0, 0] += dense
            # The production caller reads the mode again only to
            # deposit tails. Converted rows already include their own tails.
            mode[ids] = 1
            cells = np.maximum(0, hi - lo + 1)
            self.calls.append(
                dict(
                    n=len(g),
                    rows=len(a),
                    eligible=len(ids),
                    old_sinc=cells.sum(),
                    new_sinc=cells.sum() - cells[ids].sum() + nf[0],
                    tail_evals=nf[1],
                )
            )
            return None

        return compute

    def plan(self, tail, c, a):
        if (
            not tail.resolved_only
            or active_math_mode() != "fast"
            or tail.x_c != 100.0
            or tail._dep.shape[0] != 1
            or tail.n < 4096
        ):
            return PLANNER(tail, c, a)
        temp = copy(tail)
        temp.x_c = self.params[-1]
        return PLANNER(temp, c, a)

    def accumulate(self, c, a, weights, g, targets, tail, target_ids):
        def default():
            return ORIGINAL(c, a, weights, g, targets, tail, target_ids)

        if (
            active_math_mode() != "fast"
            or not isinstance(tail, nw.NodeTail)
            or not tail.resolved_only
            or tail.x_c != 100.0
            or tail._dep.shape[0] != 1
            or len(g) < 4096
            or len(weights) != 1
            or len(targets) != 1
            or not len(c)
            or np.any(weights[0] < 0)
            or not np.isfinite(weights[0]).all()
        ):
            return default()
        with (
            patch.object(nw, "_window_reducer", self.reducer),
            patch.object(nw, "row_window_plan", self.plan),
        ):
            return default()


PARTS = 8


@njit(cache=True, parallel=True)
def split(
    leaf, span, ratio, short, ids, c, a, w, g, node, lo, hi, mu, step, t, trees, sums, cost, owners
):
    for i in prange(PARTS):
        start = i * len(ids) // PARTS
        stop = (i + 1) * len(ids) // PARTS
        owners[i] = numba.get_thread_id()
        cost[i] = fill(
            leaf,
            span,
            ratio,
            short,
            ids[start:stop],
            c,
            a,
            w,
            g,
            node,
            lo,
            hi,
            mu,
            step,
            t,
            trees[i],
            sums[i],
        )


class Parallel:
    def __init__(self):
        self.workers = []
        self.temporary = []

    def fill(self, *args):
        *params, tree, y = args
        buf = np.zeros((PARTS, *tree.shape))
        sums = np.zeros((PARTS, *y.shape))
        cost = np.zeros((PARTS, 2), dtype=np.int64)
        workers = np.zeros(PARTS, dtype=np.int64)
        split(*params, buf, sums, cost, workers)
        for k in range(PARTS):
            tree += buf[k]
            y += sums[k]
        self.workers.append(len(set(workers)))
        self.temporary.append(buf.nbytes + sums.nbytes)
        return cost.sum(axis=0)
