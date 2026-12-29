"""Thinning the photon grid for covered CPU continuum calls. Diagnostic only.
Retain the original energy axis, correct every local electron cutoff, and
compute both sides of steep opacity steps. Never patch band or monitor calls.
"""

from unittest.mock import patch

import numpy as np
from numba import njit

from pyrite._math_mode import active_math_mode
from pyrite.montecarlo.spectrum import _brem_cpu_fused as b

ENGINE = b._spectrum_photon_tiles


@njit(inline="always", cache=True)
def cell(r, j, rows, w, E, m, t):
    e = E[j]
    red = b._reduced(r, e, rows)
    if red < 0:
        return 0.0
    q = b._transmission(r, j, rows, m)
    supp = b._suppression(e, rows[8][r], t[2])
    s = 0.0
    for a in range(len(w)):
        knot = b._lower_node(red, t[0][a])
        s += w[a, r] * ((b._cross_section(a, r, e, red, rows, t, knot) * supp) * q)
    return s


@njit(cache=True)
def restore(y, idx, rows, w, E, m, t, fix):
    # Interpolate k*y vs k. Remove a row from interpolation across its cutoff
    # and add its actual interior samples. Endpoints stay directly sampled.
    coarse = E[idx]
    z = np.empty_like(E)
    cost = 0
    for i in range(len(idx) - 1):
        left = idx[i]
        right = idx[i + 1]
        z[left] = y[i]
        for j in range(left + 1, right):
            beta = (E[j] - E[left]) / (E[right] - E[left])
            z[j] = ((1.0 - beta) * E[left] * y[i] + beta * E[right] * y[i + 1]) / E[j]
    z[idx[-1]] = y[-1]
    if fix:
        for r in range(w.shape[1]):
            cutoff = rows[0][r]
            p = np.searchsorted(coarse, cutoff, side="right") - 1
            if p < 0 or p == len(idx) - 1:
                continue
            left = idx[p]
            right = idx[p + 1]
            if right == left + 1:
                continue
            origin = cell(r, left, rows, w, E, m, t) * E[left] / (E[right] - E[left])
            cost += 1
            for j in range(left + 1, right):
                z[j] -= origin * (E[right] - E[j]) / E[j]
                if E[j] <= cutoff:
                    z[j] += cell(r, j, rows, w, E, m, t)
                    cost += 1
    return z, cost


def steep(E, m):
    # Detect jumps relative to the local photon step for every absorbing layer.
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.diff(np.log(np.maximum(m, 1.0e-300)), axis=1) / np.diff(np.log(E))
        kink = abs(np.diff(s, axis=1)) > 1.0
    return np.unique(
        np.r_[
            np.flatnonzero(np.any(abs(s) > 5.0, axis=0)), np.flatnonzero(np.any(kink, axis=0)) + 1
        ]
    )


def smooth_below_cutoffs(E, ids, sampled, z, lowest):
    # Four-point Lagrange interpolation of log(k*y) against log(k).
    # Only stencils with all rows active and similar node spacings.
    idx = np.searchsorted(ids, np.arange(len(E)), side="right") - 1
    candidate = np.flatnonzero((idx >= 1) & (idx + 2 < len(ids)) & (E < lowest))
    if not len(candidate):
        return 0
    intervals = idx[candidate]
    stencil = intervals[:, None] + np.arange(-1, 3)[None, :]
    loc = ids[stencil]
    x = np.log(E[loc])
    d = np.diff(x, axis=1)
    ok = (
        (E[loc[:, -1]] < lowest)
        & (d.max(axis=1) < 1.5 * d.min(axis=1))
        & (sampled[stencil].min(axis=1) > 0.0)
        & (candidate != loc[:, 1])
    )
    if not np.any(ok):
        return 0
    mid = candidate[ok]
    X = x[ok]
    log_values = np.log(E[loc[ok]] * sampled[stencil[ok]])
    r = np.zeros(len(mid))
    for j in range(4):
        L = np.ones(len(mid))
        for i in range(4):
            if i != j:
                L *= (np.log(E[mid]) - X[:, i]) / (X[:, j] - X[:, i])
        r += L * log_values[:, j]
    z[mid] = np.exp(r) / E[mid]
    return len(mid)


class Thin:
    def __init__(self, stride=8, edges=True, fix=True, smooth=False, anchors=False, refine=0.0):
        self.stride = stride
        self.edges = edges
        self.fix = fix
        self.calls = []
        self.smooth = smooth
        self.anchors = anchors
        self.refine = refine

    def photon(self, rows, w, E, m, t, p, out):
        if (
            active_math_mode() != "fast"
            or p != 0
            or len(E) < 512
            or np.any(E <= 0.0)
            or not np.all(np.diff(E) > 0.0)
            or np.any(w < 0.0)
            or not np.isfinite(m).all()
        ):
            return ENGINE(rows, w, E, m, t, p, out)
        jumps = steep(E, m)
        extra = np.array([], dtype=np.int64)
        if self.edges:
            extra = (jumps[:, None] + np.arange(-1, 3)[None, :]).clip(0, len(E) - 1).ravel()
        if self.smooth:
            # Include the rapidly varying upper endpoint and a halo of each step.
            border = np.flatnonzero(E >= 0.95 * rows[0].max())
            halo = (jumps[:, None] + np.arange(-self.stride, self.stride + 2)[None, :]).clip(
                0, len(E) - 1
            )
            extra = np.r_[extra, halo.ravel(), border]
        if self.anchors:
            locations = (
                np.unique(t[0])[:, None] * np.quantile(rows[0], [0.25, 0.5, 0.75])[None, :]
            ).ravel()
            near = np.searchsorted(E, locations)
            extra = np.r_[
                extra, (near[:, None] + np.arange(-1, 2)[None, :]).clip(0, len(E) - 1).ravel()
            ]
        ids = np.unique(np.r_[np.arange(0, len(E), self.stride), extra, len(E) - 1])
        values = np.zeros(len(ids))
        ENGINE(rows, w, E[ids], np.ascontiguousarray(m[:, ids]), t, 0, values)
        z, repair = restore(values, ids, rows, w, E, m, t, self.fix)
        smoothed = smooth_below_cutoffs(E, ids, values, z, rows[0].min()) if self.smooth else 0
        z[E > np.max(rows[0])] = 0.0
        if not np.isfinite(z).all() or np.any(z < 0.0):
            return ENGINE(rows, w, E, m, t, p, out)
        peaks = np.array([], dtype=np.int64)
        if self.refine and z.max() > 0.0:
            peaks = np.setdiff1d(
                np.flatnonzero(z >= (1.0 - self.refine) * z.max()), ids, assume_unique=True
            )
            if peaks.size:
                exact = np.zeros(len(peaks))
                ENGINE(rows, w, E[peaks], np.ascontiguousarray(m[:, peaks]), t, 0, exact)
                z[peaks] = exact
        out += z
        self.calls.append(
            dict(
                n=len(E),
                cubic=smoothed,
                peaks=peaks,
                used=len(ids) + len(peaks),
                rows=len(rows[0]),
                base_cells=np.searchsorted(E, rows[0], side="right").sum(),
                trial_cells=np.searchsorted(E[ids], rows[0], side="right").sum()
                + np.searchsorted(E[peaks], rows[0], side="right").sum()
                + repair,
                repair=repair,
                sharp_bins=jumps,
                sharp_energies_eV=E[jumps],
                evaluated=ids,
            )
        )
        return None

    def context(self):
        return patch.object(b, "_spectrum_photon_tiles", self.photon)


REFINE = {
    "focus8": (8, True, True, False, False, 0.005),
    "focus16": (16, True, True, True, False, 0.005),
    "knots_focus16": (16, True, True, True, True, 0.005),
}
