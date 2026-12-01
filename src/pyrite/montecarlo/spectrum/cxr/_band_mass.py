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
    "sincsq_band_mass_masked",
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


def _prefix_kernel(cp):
    # Thread ``i`` scores the ``i``-th surviving line through its source index;
    # threads past the device-held survivor count exit, so whole warps beyond
    # the compacted prefix cost nothing and no host read sizes the launch (#1588).
    kernel = _MASKED_KERNEL.get(id(cp))
    if kernel is None:
        kernel = _MASKED_KERNEL[id(cp)] = cp.ElementwiseKernel(
            "int64 src, raw int64 count, raw T e_r, raw T w, raw T a, float64 lo, float64 hi",
            "float64 mass",
            "mass = i < count[0] ? pyrite_band_line_mass("
            "(double)e_r[src], (double)w[src], (double)a[src], lo, hi) : 0.0",
            "pyrite_band_line_mass_prefix_kernel",
            preamble=SINCSQ_BIN_PREAMBLE + _BAND_MASS_PREAMBLE,
            options=exact_rawkernel_options(cp),
        )
    return kernel


def sincsq_band_mass_masked(a_width, E_res, weight, good, start_eV, stop_eV):
    """In-band ``sinc^2`` mass of the ``good`` lines of a broadcastable grid.

    The batched route's band-only audit (#1588) calls this in place of
    ``flatnonzero`` compaction, which waits on the host for each block's
    survivor count. On a device the survivors are compacted by an inclusive
    scan of ``good`` into a full-length index buffer (survivors first, in
    flattened order) and the survivor count stays on the device; the line
    masses are then summed over that buffer, zero past the count. The sum
    equals :func:`sincsq_band_mass` of the compacted lines to FP64 rounding
    and stays on the device. On the host it is that compacted sum.

    Validation: sinc-bin-integration
    """
    if not 0.0 <= float(start_eV) < float(stop_eV):
        raise ValueError("band must satisfy 0 <= start < stop")
    if not (getattr(xp, "__name__", "") == "cupy" and isinstance(weight, xp.ndarray)):
        a, e, w, ok = (np.asarray(_to_cpu(x)) for x in (a_width, E_res, weight, good))
        a, e, w, ok = np.broadcast_arrays(a, e, w, ok)
        return sincsq_band_mass(a[ok], e[ok], w[ok], start_eV, stop_eV)
    a, e, w, ok = xp.broadcast_arrays(a_width, E_res, weight, good)
    flat = [xp.ascontiguousarray(x, dtype=REAL).reshape(-1) for x in (e, w, a)]
    keep = ok.reshape(-1)
    n = keep.size
    if n == 0:
        return xp.zeros((), dtype=xp.float64)
    rank = xp.cumsum(keep, dtype=xp.int64)  # survivors up to and including i
    count = rank[-1:]  # device-held survivor count, never read back
    src = xp.zeros(n + 1, dtype=xp.int64)  # slot n absorbs the non-survivors
    src[xp.where(keep, rank - 1, n)] = xp.arange(n, dtype=xp.int64)
    masses = _prefix_kernel(xp)(src[:n], count, *flat, float(start_eV), float(stop_eV))
    return masses.sum(dtype=xp.float64)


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
    ``band_mass``, so the batched route's blocks sum it with
    :func:`sincsq_band_mass_masked`, which compacts on the device, instead of
    gathering the survivors after ``flatnonzero``, a device-to-host wait per
    block.

    Validation: line-scoring-roulette
    """
    return (
        audit is not None
        and audit.get("mass_only", False)
        and "band_eV" in audit
        and set(audit) <= BAND_ONLY_KEYS
        and getattr(xp, "__name__", "") == "cupy"
    )
