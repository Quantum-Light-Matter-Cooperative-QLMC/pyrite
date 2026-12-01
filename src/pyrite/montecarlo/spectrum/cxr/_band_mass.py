"""Closed-form in-band mass of finite-time ``sinc^2`` lines (#1326).

A line ``w sinc^2(a (E - E_res) / pi)`` holds the energy mass
``w (pi / a) [F(x_hi) - F(x_lo)]`` inside ``[E_lo, E_hi]``, with
``x = a (E - E_res) / pi`` and ``F`` the antiderivative of ``sinc^2``
(:mod:`._bin_quadrature`). Through the tail complement ``R = F - s / 2`` this
is ``w (pi / a) [R(x_hi) - R(x_lo) + 1{x_lo < 0 <= x_hi}]``, with no
cancellation between numbers near ``+-1/2``.

Bin means that tile ``[E_lo, E_hi]`` sum to the same number: the bins'
integrals telescope, and the only difference is the far-envelope
replacement of the production route (at most ``1.2e-5`` of a line's mass,
``sinc-bin-far-envelope``). The reflection selector therefore reads a shell's
in-band yield off its line arrays instead of reducing them onto bins.

Validation: sinc-bin-integration
"""

import numpy as np

from ...._backend import REAL, _to_cpu, exact_rawkernel_options, xp
from ._bin_quadrature import SINCSQ_BIN_PREAMBLE, sincsq_tail

__all__ = [
    "BAND_ONLY_KEYS",
    "band_only_device_audit",
    "sincsq_band_mass",
    "sincsq_band_mass_units",
]

#: Host block size in lines, bounding the float64 temporaries.
_HOST_BLOCK_LINES = 1 << 20

_BAND_MASS_PREAMBLE = r"""
static __device__ double pyrite_band_interval_mass(
    double whole, double x_lo, double x_hi, double tail_lo, double tail_hi
) {
    double frac = tail_hi - tail_lo;
    if (x_lo < 0.0 && x_hi >= 0.0) {
        frac += 1.0;
    }
    return whole * frac;
}

static __device__ double pyrite_band_line_mass(
    double e_r, double w, double a, double lo, double hi
) {
    const double whole = w * (PYRITE_PI / a);
    if (!(isfinite(whole) && whole > 0.0)) {
        return 0.0;
    }
    const double x_lo = a * (lo - e_r) / PYRITE_PI;
    const double x_hi = a * (hi - e_r) / PYRITE_PI;
    return pyrite_band_interval_mass(
        whole, x_lo, x_hi, pyrite_sincsq_tail(x_lo), pyrite_sincsq_tail(x_hi));
}
"""

_KERNEL: dict = {}
_MASKED_KERNEL: dict = {}


def _host_band_mass(a_width, E_res, weight, start_eV, stop_eV) -> float:
    total = 0.0
    for i in range(0, a_width.size, _HOST_BLOCK_LINES):
        block = slice(i, i + _HOST_BLOCK_LINES)
        a = np.asarray(_to_cpu(a_width[block]), dtype=np.float64)
        e = np.asarray(_to_cpu(E_res[block]), dtype=np.float64)
        w = np.asarray(_to_cpu(weight[block]), dtype=np.float64)
        whole = w * (np.pi / a)
        ok = np.isfinite(whole) & (whole > 0.0)
        if not ok.any():
            continue
        a, e, whole = a[ok], e[ok], whole[ok]
        x_lo = a * (start_eV - e) / np.pi
        x_hi = a * (stop_eV - e) / np.pi
        frac = sincsq_tail(x_hi) - sincsq_tail(x_lo) + ((x_lo < 0.0) & (x_hi >= 0.0))
        total += float(np.sum(whole * frac))
    return total


def _device_kernel(cp):
    # Elementwise per-line masses then the backend ``sum``: a scalar-output
    # ``ReductionKernel`` runs one thread block, which made the band audit
    # several times the line generation it measures (#1326 qlmc timers).
    kernel = _KERNEL.get(id(cp))
    if kernel is None:
        kernel = _KERNEL[id(cp)] = cp.ElementwiseKernel(
            "T e_r, T w, T a, float64 lo, float64 hi",
            "float64 mass",
            "mass = pyrite_band_line_mass((double)e_r, (double)w, (double)a, lo, hi)",
            "pyrite_band_line_mass_kernel",
            preamble=SINCSQ_BIN_PREAMBLE + _BAND_MASS_PREAMBLE,
            options=exact_rawkernel_options(cp),
        )
    return kernel


def _masked_kernel(cp):
    # The ``good`` mask folds in as a zero, so the block needs no compaction
    # and no device-to-host size read (#1588).
    kernel = _MASKED_KERNEL.get(id(cp))
    if kernel is None:
        kernel = _MASKED_KERNEL[id(cp)] = cp.ElementwiseKernel(
            "T e_r, T w, T a, bool good, float64 lo, float64 hi",
            "float64 mass",
            "mass = good ? pyrite_band_line_mass((double)e_r, (double)w, (double)a, lo, hi) : 0.0",
            "pyrite_band_line_mass_masked_kernel",
            preamble=SINCSQ_BIN_PREAMBLE + _BAND_MASS_PREAMBLE,
            options=exact_rawkernel_options(cp),
        )
    return kernel


def _host_masked_masses(a_width, E_res, weight, good, start_eV, stop_eV):
    a, e, w, ok = (
        np.asarray(_to_cpu(x)) for x in np.broadcast_arrays(a_width, E_res, weight, good)
    )
    a, e, w = (x.astype(np.float64) for x in (a, e, w))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        whole = w * (np.pi / a)
        ok = ok & np.isfinite(whole) & (whole > 0.0)
        x_lo = a * (start_eV - e) / np.pi
        x_hi = a * (stop_eV - e) / np.pi
        frac = sincsq_tail(np.where(ok, x_hi, 0.0)) - sincsq_tail(np.where(ok, x_lo, 0.0))
        frac = frac + ((x_lo < 0.0) & (x_hi >= 0.0))
    return np.where(ok, whole * frac, 0.0)


def sincsq_band_mass_units(a_width, E_res, weight, good, start_eV, stop_eV, unit_rows):
    """In-band ``sinc^2`` mass of the ``good`` lines on a ``(rows, N_g)`` grid.

    The mask-folding twin of :func:`sincsq_band_mass` for the batched route's
    band-only audit (#1588): masked lines contribute zero, so the grid is never
    compacted. Each ``unit_rows``-row reduction unit is summed on its own and
    the units are added in order, so the result does not depend on how many
    units one launch spans. It equals the compacted sum to FP64 rounding.
    On a device array the result stays on the device.

    Validation: sinc-bin-integration
    """
    if not 0.0 <= float(start_eV) < float(stop_eV):
        raise ValueError("band must satisfy 0 <= start < stop")
    if getattr(xp, "__name__", "") == "cupy" and isinstance(weight, xp.ndarray):
        e, w, a = (xp.asarray(x, dtype=REAL) for x in (E_res, weight, a_width))
        masses = _masked_kernel(xp)(e, w, a, good, float(start_eV), float(stop_eV))
        total = xp.zeros((), dtype=xp.float64)
    else:
        masses = _host_masked_masses(a_width, E_res, weight, good, float(start_eV), float(stop_eV))
        total = np.float64(0.0)
    for r0 in range(0, masses.shape[0], int(unit_rows)):
        total = total + masses[r0 : r0 + int(unit_rows)].sum(dtype=np.float64)
    return total


def sincsq_band_mass(a_width, E_res, weight, start_eV: float, stop_eV: float):
    """Sum of the lines' ``sinc^2`` energy mass inside ``[start_eV, stop_eV]``.

    ``weight * (pi / a_width) [F(x_hi) - F(x_lo)]`` per line, summed in FP64.
    Lines whose whole mass ``weight * pi / a_width`` is not finite and
    positive add nothing. On a device array the sum stays on the device (a
    0-d FP64 array, the backend's deterministic ``sum``); on the host a ``float``.

    Validation: sinc-bin-integration
    """
    if not 0.0 <= float(start_eV) < float(stop_eV):
        raise ValueError("band must satisfy 0 <= start < stop")
    if getattr(xp, "__name__", "") == "cupy" and isinstance(a_width, xp.ndarray):
        if a_width.size == 0:
            return xp.zeros((), dtype=xp.float64)
        e, w, a = (xp.asarray(x, dtype=REAL) for x in (E_res, weight, a_width))
        masses = _device_kernel(xp)(e, w, a, float(start_eV), float(stop_eV))
        return masses.sum(dtype=xp.float64)
    a, e, w = (np.asarray(_to_cpu(x)).reshape(-1) for x in (a_width, E_res, weight))
    return _host_band_mass(a, e, w, float(start_eV), float(stop_eV))


BAND_ONLY_KEYS = frozenset({"band_eV", "mass_only", "band_mass"})


def band_only_device_audit(audit):
    """Whether ``audit`` only sums in-band line mass on a CuPy device (#1588).

    The reflection selector's ``mass_score`` pass records nothing but
    ``band_mass``, so the batched route's blocks fold the line mask into a
    device sum (:func:`sincsq_band_mass_units`) instead of compacting the survivors, a
    device-to-host wait per block. Without compaction every pair's mass is
    elementwise, so these blocks also group whole reduction units per launch
    like the fused FP32 reduction.

    Validation: line-scoring-roulette
    """
    return (
        audit is not None
        and audit.get("mass_only", False)
        and "band_eV" in audit
        and set(audit) <= BAND_ONLY_KEYS
        and getattr(xp, "__name__", "") == "cupy"
    )
