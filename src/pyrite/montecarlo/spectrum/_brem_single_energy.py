"""Direction-resolved BremsLib cells for one Bragg energy per reflection.

Only two adjacent reduced-energy knots contribute at each incident row.
Apply the same angular, reduced-energy and log-incident-energy interpolations
as the dense continuum, in that order. The last knot is row-specific.

Validation: bremslib-angular-model, diffracted-bremsstrahlung
"""

from functools import cache

import numpy as np

from ..._gpu_phases import phase
from .brem_bremslib import (
    _MB_CM2,
    _angular_brackets,
    _physical_cells,
    _reduced_fraction,
    _table_namespace,
)


def _same_brackets(first, second):
    return (
        first.table.minimum_incident_energy_keV == second.table.minimum_incident_energy_keV
        and first.table.maximum_incident_energy_keV == second.table.maximum_incident_energy_keV
        and np.array_equal(first.log_incident_energy, second.log_incident_energy)
        and np.array_equal(first.theta_rad, second.theta_rad)
    )


def _numpy_cells(staged, brackets, photon):
    T, available, row, fraction, cell, weight = brackets
    real = T.dtype.type
    reduced = photon / np.maximum(T * real(1.0e3), real(1.0e-30))
    index = np.searchsorted(staged.inner_reduced_energy, reduced, side="right")
    nominal = staged.nominal_reduced_energy
    x0, x1 = nominal[index], nominal[index + 1]
    table = staged.scaled_ddcs_mb_sr
    right = cell + 1

    def at_angle(r, k):
        left = table[r, cell, k]
        return left + weight[:, 0] * (table[r, right, k] - left)

    def along(r):
        f = _reduced_fraction(staged, staged.top_reduced_energy[r], reduced, index, x0, x1)
        v0 = at_angle(r, index)
        return v0 + f * (at_angle(r, index + 1) - v0)

    lower = along(row)
    scaled = lower + fraction * (along(row + 1) - lower)
    cells = _physical_cells(staged, scaled, photon, reduced, 1.0)
    return available, real(4.0 * np.pi) * cells[:, None]


@cache
def _cuda_kernel():
    import cupy

    # Keep log and acos in CuPy and disable contraction only in the interpolator.
    return cupy.ElementwiseKernel(
        "T t, T log_t, T theta, T k, T z, T mb, T four_pi, T min_t, T max_t, "
        "raw T logs, raw T angles, raw T top, raw T nominal, raw T ddcs, int64 nt, int64 na, int64 nr",
        "bool available, T value",
        r"""
        available = (t >= min_t && t <= max_t);
        auto clip = [](T x) { return x < T(0) ? T(0) : x > T(1) ? T(1) : x; };
        // Right-sided search, clamped to the first and last intervals.
        auto bracket = [](const auto &grid, long long n, T x) {
            long long lo = 0, hi = n - 2;
            while (lo < hi) {
                const long long mid = (hi + lo) / 2;
                if (x < grid[mid+1]) hi = mid; else lo = mid + 1;
            }
            return lo;
        };
        const T reduced = k / max(t * T(1.e3), T(1.e-30));
        const long long r = bracket(logs, nt, log_t);
        const long long a = bracket(angles, na, theta);
        const long long j = bracket(nominal, nr, reduced);
        const T ft = clip((log_t - logs[r]) / (logs[r+1] - logs[r]));
        const T w = clip((theta - angles[a]) / (angles[a+1] - angles[a]));
        auto along = [&](long long row) {
            const long long b = (row * na + a) * nr + j;
            const T left = ddcs[b] + w * (ddcs[b+nr] - ddcs[b]);
            const T right = ddcs[b+1] + w * (ddcs[b+nr+1] - ddcs[b+1]);
            const T end = (j == nr - 2) ? top[row] : nominal[j+1];
            const T f = clip((reduced - nominal[j]) / (end - nominal[j]));
            return left + f * (right - left);
        };
        const T lo = along(r);
        const T scaled = lo + ft * (along(r+1) - lo);
        value = (k > T(0) && reduced <= T(1))
              ? four_pi * (scaled * mb * z * z / max(k, T(1.e-30))) : T(0);
        """,
        "pyrite_bremslib_single_energy",
        options=("--fmad=false",),
    )


def single_energy_evaluator(staged, T_keV, cosine, energy_eV):
    """Return an element scorer for just these rows, direction and photon energy.

    Each call returns the table coverage mask and the same (rows, 1) cells
    as ``_bremslib_cells`` at zero plasma energy in cm².
    """
    from ._brem_angular_gather import _ACTIVE as gather_experiment

    first = next(iter(staged.values()))
    xp, real = _table_namespace(first)
    photon = xp.asarray(energy_eV, dtype=real)
    experimental = gather_experiment.get() is not None
    if xp is np and not experimental:
        common = _angular_brackets(first, T_keV, cosine)

        def numpy_cells(table):
            if table is first or _same_brackets(first, table):
                return _numpy_cells(table, common, photon)
            return _numpy_cells(table, _angular_brackets(table, T_keV, cosine), photon)

        return numpy_cells
    if getattr(xp, "__name__", "") == "cupy" and not xp.cuda.runtime.is_hip and not experimental:
        T = xp.asarray(T_keV, dtype=real)
        cosine = xp.asarray(cosine, dtype=xp.float64)
        theta = xp.asarray(xp.arccos(xp.clip(cosine, -1.0, 1.0)), dtype=real)
        log_T = xp.log(xp.maximum(T, real(1.0e-30)))

        def cuda_cells(s):
            with phase("brems.single_energy", kernel="pyrite_bremslib_single_energy"):
                available, values = _cuda_kernel()(
                    T,
                    log_T,
                    theta,
                    photon,
                    real(s.table.atomic_number),
                    real(_MB_CM2),
                    real(4.0 * np.pi),
                    real(s.table.minimum_incident_energy_keV),
                    real(s.table.maximum_incident_energy_keV),
                    s.log_incident_energy,
                    s.theta_rad,
                    s.top_reduced_energy,
                    s.nominal_reduced_energy,
                    s.scaled_ddcs_mb_sr,
                    *map(np.int64, s.scaled_ddcs_mb_sr.shape),
                )
            return available, values[:, None]

        return cuda_cells

    def portable_cells(s):
        from .brem import _bremslib_cells

        state, cells = _bremslib_cells(s, T_keV, cosine, energy_eV, 0.0, 1.0)
        return state.available, cells

    return portable_cells
