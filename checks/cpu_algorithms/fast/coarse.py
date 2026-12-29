"""One-pass CPU prototype for short, uniform, incoherent fast-mode grids.

Compute each support and near sum, deposit the three tail moments, then
reuse PyRITE's original tail convolution. Ordered partial sums are independent
of thread count. Use only in the audit fixtures with a single nonnegative target.
"""

import numpy as np
from numba import njit, prange

from pyrite._math_mode import active_math_mode
from pyrite.montecarlo.spectrum.cxr import _node_window as nw

ORIGINAL = nw.accumulate_sincsq_windowed
GROUPS = 32


def coefficients():
    # Interpolate sin(sqrt(t))/sqrt(t) in t on [0,pi²/4] at four Chebyshev roots.
    z = np.pi**2 / 8 * (1 + np.cos(np.pi * (np.arange(4) + 0.5) / 4))
    return tuple(np.polynomial.polynomial.polyfit(z, np.sinc(np.sqrt(z) / np.pi), 3))


C0, C1, C2, C3 = coefficients()


@njit(inline="always", cache=True)
def sine(y):
    """Approximate sinc² after phase reduction. Only used in the opt-in arm."""
    # |y| < 1e5 in admitted calls. FMA allowed, no reassociation.
    if y == 0.0:
        return 1.0
    d = y - np.rint(y * (1.0 / np.pi)) * np.pi
    z = d * d
    r = (d / y) * (C0 + z * (C1 + z * (C2 + z * C3)))
    return r * r


@njit(inline="always", cache=True)
def accumulate(v, g, table, lo, hi, nd, c, a, w, m2, m3, m4, short, convolved):
    # table holds reciprocals of nonzero node separations.
    near = g[lo:hi]
    dst = v[lo:hi]
    if convolved:
        inv = table[len(table) // 2 + lo - nd : len(table) // 2 + hi - nd]
        for j in range(near.size):
            z = a * (near[j] - c)
            q = sine(z) if short else nw._window_sinc2(z)
            h = inv[j]
            dst[j] += w * (q - (m2 + (m3 + m4 * h) * h) * h * h)
    else:
        for j in range(near.size):
            z = a * (near[j] - c)
            q = sine(z) if short else nw._window_sinc2(z)
            dst[j] += w * q


@njit(cache=True, parallel=True, fastmath={"contract"}, error_model="numpy")
def compute(c, a, w, g, d, table, x, short, cut, parts, dep, counts):
    G = parts.shape[0]
    n = len(g)
    for k in prange(G):
        v = parts[k]
        total = 0
        full = 0
        fast = 0
        for i in range(len(c) * k // G, len(c) * (k + 1) // G):
            p = int(np.rint((c[i] - g[0]) / d))
            eps = c[i] - (g[0] + p * d)
            aw = a[i]
            # x<0 disables the relaxed-wing approximation entirely.
            unresolved = aw * d > np.pi / 4
            width = x if unresolved and x > 0 else 100.0
            reach = (abs(eps) + width / aw) / d
            radius = int(np.ceil(min(2.0**52, reach)))
            lo = max(0, min(n, p - radius))
            hi = max(0, min(n, p + radius + 1))
            if (unresolved and x < 0) or (hi - lo >= cut * n):
                accumulate(v, g, table, 0, n, p, c[i], aw, w[i], 0.0, 0.0, 0.0, short, False)
                total += n
                full += 1
            else:
                m2 = 0.5 / (aw * aw)
                m3 = 2.0 * eps * m2
                m4 = 3.0 * eps * eps * m2
                if hi > lo:
                    accumulate(v, g, table, lo, hi, p, c[i], aw, w[i], m2, m3, m4, short, True)
                    total += hi - lo
                dep[k, 0, p + n] += w[i] * m2
                dep[k, 1, p + n] += w[i] * m3
                dep[k, 2, p + n] += w[i] * m4
                fast += 1
        counts[k, 0] = total
        counts[k, 1] = full
        counts[k, 2] = fast


class Packed:
    def __init__(self, x=100.0, short=False, cut=0.25):
        self.x = float(x)
        self.short = short
        self.cut = cut
        self.calls = []
        self.fallbacks = []

    def accumulate(self, c, a, weights, g, targets, tail, target_ids):
        if not isinstance(tail, nw.NodeTail) or not len(c) or not len(g):
            return ORIGINAL(c, a, weights, g, targets, tail, target_ids)

        def fallback():
            self.fallbacks.append(len(c))
            return ORIGINAL(c, a, weights, g, targets, tail, target_ids)

        if (
            active_math_mode() != "fast"
            or not tail.resolved_only
            or tail.x_c != 100.0
            or not (32 <= len(g) <= 2048)
            or len(weights) != 1
            or len(targets) != 1
            or len(c) < 512
            or tail._dep.shape[0] != 1
        ):
            return fallback()
        n = len(g)
        d = tail.step
        w = weights[0]
        if not all(q.dtype == np.float64 and np.isfinite(q).all() for q in (g, c, a, w)):
            return fallback()
        if np.min(a) < 1.0e-100 or np.min(w) < 0.0:
            return fallback()
        ok = (
            (c >= g[0] - (n - 0.5) * d)
            & (c <= g[0] + (2 * n - 1.5) * d)
            & (a * np.maximum(abs(g[0] - c), abs(g[-1] - c)) < nw.VECTOR_SIN_LIMIT)
        )
        rejected = 0
        if not np.all(ok):
            if ok.sum() < 512:
                return fallback()
            rejected = len(c) - ok.sum()
            ORIGINAL(c[~ok], a[~ok], [w[~ok]], g, targets, tail, target_ids)
            c, a, w = c[ok], a[ok], w[ok]
        p = np.arange(-2 * n, 2 * n + 1) * d
        inverse = np.zeros_like(p)
        np.divide(1.0, p, out=inverse, where=p != 0.0)
        parts = np.zeros((GROUPS, n))
        dep = np.zeros((GROUPS, 3, 3 * n))
        counts = np.zeros((GROUPS, 3), dtype=np.int64)
        compute(c, a, w, g, d, inverse, self.x, self.short, self.cut, parts, dep, counts)
        targets[0][:] += parts.sum(0)
        tail._dep[target_ids[0]] += dep.sum(0)
        cells, full, conv = counts.sum(0)
        self.calls.append(
            dict(
                rows=len(c),
                rejected=rejected,
                n=n,
                cells=cells,
                full=full,
                conv=conv,
                temp_bytes=parts.nbytes + dep.nbytes,
            )
        )
        return None


class Guarded(Packed):
    """Keep near-repeating phases and off-grid centers on direct support."""

    def __init__(self, x=100.0, limit=0.5, outer=False):
        super().__init__(x, True)
        self.direct = Packed(-1.0, True)
        self.limit = limit
        self.outer = outer
        self.guards = []

    def accumulate(self, c, a, weights, g, targets, tail, target_ids):
        if (
            active_math_mode() != "fast"
            or not isinstance(tail, nw.NodeTail)
            or not tail.resolved_only
            or tail.x_c != 100.0
            or len(weights) != 1
            or len(targets) != 1
            or tail._dep.shape[0] != 1
            or len(c) < 512
            or not (32 <= len(g) <= 2048)
            or np.any(weights[0] < 0.0)
            or not np.all(a > 0.0)
        ):
            return ORIGINAL(c, a, weights, g, targets, tail, target_ids)
        step = tail.step
        ph = a * step
        p = (c - tail.E0) / step
        radius = np.ceil(np.abs(p - np.rint(p)) + self.x / ph)
        near = (ph > np.pi / 4) & (
            np.abs(ph - np.rint(ph / np.pi) * np.pi) * (radius + 1.0) < self.limit
        )
        if self.outer:
            near |= (ph > np.pi / 4) & ((c < g[0]) | (c > g[-1]))
        self.guards.append(dict(total=len(c), guarded=np.count_nonzero(near)))
        if near.any():
            self.direct.accumulate(
                c[near], a[near], [weights[0][near]], g, targets, tail, target_ids
            )
        if np.any(~near):
            return super().accumulate(
                c[~near], a[~near], [weights[0][~near]], g, targets, tail, target_ids
            )
        return None
