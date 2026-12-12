"""Fused CUDA finite-prism queries and host-fed scoring pieces (#2008, #2013)."""

from functools import cache

import numpy as np

from ..._device_constants import active_case_constants
from ..geometry import first_prism_exit, validate_transverse_dimensions
from ..transport._scorer_host_claims import scorer_host_claims_active

_COORD_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))

# Match geometry.first_prism_exit's subtraction and division in the coordinate
# dtype, and its X_MIN .. Z_MAX order (including ties and absent candidates).
_BODY = """
const T inf = T(__int_as_float(0x7f800000));
const T values[6] = {
    dx < 0.0f ? (xlo - x) / T(dx) : inf,
    dx > 0.0f ? (xhi - x) / T(dx) : inf,
    dy < 0.0f ? (ylo - y) / T(dy) : inf,
    dy > 0.0f ? (yhi - y) / T(dy) : inf,
    dz < 0.0f ? (zlo - z) / T(dz) : inf,
    dz > 0.0f ? (zhi - z) / T(dz) : inf,
};
distance = values[0];
face = 0;
#pragma unroll
for (int k = 1; k < 6; ++k) {
    if (!isnan(distance) && (isnan(values[k]) || values[k] < distance)) {
        distance = values[k];
        face = k;
    }
}
"""


@cache
def _kernel(cp):
    return cp.ElementwiseKernel(
        "T x, T y, T z, D dx, D dy, D dz, T xlo, T xhi, T ylo, T yhi, T zlo, T zhi",
        "T distance, int64 face",
        _BODY,
        options=("--fmad=false", "--prec-div=true"),
        name="pyrite_blocked_cxr_prism_exit",
    )


def _host_scorer():
    return scorer_host_claims_active() and active_case_constants() is not None


def _fused_prism_eligible(segments, n_hat, xp):
    return (
        getattr(xp, "__name__", None) == "cupy"
        and not xp.cuda.runtime.is_hip
        and "_cxr_prism_exit" not in segments
        and segments.get("crystal_width_ang") is not None
        and segments.get("crystal_height_ang") is not None
        and isinstance(n_hat, np.ndarray)
        and n_hat.shape == (3,)
        and np.isfinite(n_hat).all()
    )


def host_fed_prism(segments, n_hat, xp):
    """Use the #2013 CUDA route only inside a host-fed scorer reservation."""
    return _fused_prism_eligible(segments, n_hat, xp) and _host_scorer()


def fused_box_prism(segments, n_hat, xp):
    """Use the fused box escape kernel for host-fed or CUDA-resident segments.

    Resident rows (``r_mid``, ``v_hat`` and ``L_ang`` already device arrays)
    take the same bit-identical kernel as host-fed rows (#2013).
    """
    if not _fused_prism_eligible(segments, n_hat, xp):
        return False
    resident = all(isinstance(segments.get(k), xp.ndarray) for k in ("r_mid", "v_hat", "L_ang"))
    return resident or _host_scorer()


def blocked_prism_exit(r, d, *, z_min_ang, z_max_ang, width_ang, height_ang, xp):
    """Dispatch the measured CUDA shape and precision, with the array fallback."""
    if not (
        xp.__name__ == "cupy"
        and not xp.cuda.runtime.is_hip
        and isinstance(r, xp.ndarray)
        and isinstance(d, xp.ndarray)
        and r.ndim == 2
        and r.shape[1] == 3
        and d.shape == (3,)
        and (d.dtype == np.dtype(np.float32) or (d.dtype == r.dtype and _host_scorer()))
        and r.dtype in _COORD_DTYPES
        and width_ang is not None
        and height_ang is not None
    ):
        return first_prism_exit(
            r,
            d,
            z_min_ang=z_min_ang,
            z_max_ang=z_max_ang,
            width_ang=width_ang,
            height_ang=height_ang,
            xp=xp,
        )

    width, height = validate_transverse_dimensions(width_ang, height_ang, unit="Ang")
    assert width is not None and height is not None
    cast = r.dtype.type
    return _kernel(xp)(
        r[:, 0],
        r[:, 1],
        r[:, 2],
        d[0],
        d[1],
        d[2],
        cast(-0.5 * width),
        cast(0.5 * width),
        cast(-0.5 * height),
        cast(0.5 * height),
        cast(z_min_ang),
        cast(z_max_ang),
    )


# A bare box has at most three face pairs. Sort their crossings per thread,
# keeping even crossings between two non-nearest faces: dropping those would
# change the piece population, hence the floating-point reduction order.
# The coordinates and cuts are FP64. Only the direction for the quarter-point
# exit queries is rounded to REAL, exactly as in _escape_paths_at.
_BOX_SOURCE = r"""
extern "C" __global__ void pyrite_box_pieces(
    const double *mid, const double *velocity, const double *length,
    long long count, int slots, double fx, double fy, double fz,
    double nx, double ny, double nz, double dx, double dy, double dz, double *pieces)
{
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double face[3] = {fx, fy, fz};
    const double ray[3] = {nx, ny, nz};
    const double rounded[3] = {dx, dy, dz};
    double r0[3], delta[3], d0[3], d1[3];
    double cut[5] = {0., 1., 1., 1., 1.};
    int next = 1;
    for (int k = 0; k < 3; ++k) {
        const double offset = (0.5 * length[i]) * velocity[3*i + k];
        r0[k] = mid[3*i + k] - offset;
        const double r1 = mid[3*i + k] + offset;
        delta[k] = r1 - r0[k];
        if (fabs(ray[k]) <= 1.e-12) continue;
        d0[k] = (face[k] - r0[k]) / ray[k];
        d1[k] = (face[k] - r1) / ray[k];
        for (int j = 0; j < k; ++j) {
            if (fabs(ray[j]) <= 1.e-12) continue;
            const double a = d0[j] - d0[k], b = d1[j] - d1[k];
            const double den = a - b;
            const double t = a / (den == 0. ? 1. : den);  // _cut_at_zero
            if (t > 0. && t < 1.) {
                int h = next++;
                while (h > 1 && cut[h-1] > t) {
                    cut[h] = cut[h-1];
                    --h;
                }
                cut[h] = t;
            }
        }
    }
    const long long pitch = count * slots;
    for (int p = 0; p < slots; ++p) {
        const long long row = i * slots + p;
        const double width = cut[p+1] - cut[p];
        pieces[row] = width;
        if (width <= 1.e-12) continue;
        double samples[2];
        for (int q = 0; q < 2; ++q) {
            const double t = cut[p] + (q == 0 ? 0.25 : 0.75) * width;
            double best = __longlong_as_double(0x7ff0000000000000LL);
            for (int k = 0; k < 3; ++k) {
                // The direction threshold is for cuts only. Even a grazing
                // ray can exit through a face close to the emission point.
                if (rounded[k] == 0.) continue;
                const double pos = r0[k] + t * delta[k];
                const double distance = (face[k] - pos) / rounded[k];
                if (distance < best || isnan(distance)) best = distance;
            }
            samples[q] = best <= 0. ? 0. : best;
        }
        const double start = 1.5 * samples[0] - 0.5 * samples[1];
        const double end = 1.5 * samples[1] - 0.5 * samples[0];
        pieces[pitch + row] = start <= 0. ? 0. : start;
        pieces[2 * pitch + row] = end <= 0. ? 0. : end;
    }
}
"""


@cache
def _box_kernel(cp):
    return cp.RawKernel(
        _BOX_SOURCE, "pyrite_box_pieces", options=("--fmad=false", "--prec-div=true")
    )


def box_escape_paths(cp, mid, velocity, length, n_hat, real, segments):
    """Compute and compact the ordered pieces of a finite single slab (#2013).

    One row-major compaction across all three outputs, with no device sort
    or per-face arrays. Pass both directions as kernel arguments, so neither
    quarter-point query uploads a host array. Validation: segment-escape-average
    """
    width, height = validate_transverse_dimensions(
        segments["crystal_width_ang"], segments["crystal_height_ang"], unit="Ang"
    )
    assert width is not None and height is not None
    nx, ny, nz = np.asarray(n_hat, dtype=np.float64)
    faces = (
        np.float64(0.5 * width if nx > 0 else -0.5 * width),
        np.float64(0.5 * height if ny > 0 else -0.5 * height),
        np.float64(segments["thickness_ang"] if nz > 0 else 0.0),
    )
    axes = sum(abs(float(v)) > 1.0e-12 for v in (nx, ny, nz))
    slots = 1 + axes * (axes - 1) // 2
    count = int(length.size)
    if length.ndim != 1 or mid.shape != (count, 3) or velocity.shape != (count, 3):
        raise ValueError("finite-prism scoring requires one midpoint and direction per length")
    pieces = cp.empty((3, count * slots), dtype=np.float64)
    if count:
        args = (
            cp.ascontiguousarray(mid),
            cp.ascontiguousarray(velocity),
            cp.ascontiguousarray(length),
            np.int64(count),
            np.int32(slots),
            *faces,
            nx,
            ny,
            nz,
            *np.asarray(n_hat, dtype=real).astype(np.float64),
            pieces,
        )
        _box_kernel(cp)(((count + 127) // 128,), (128,), args)
    if slots == 1 or not count:
        owner = cp.arange(count)
    else:
        keep = cp.flatnonzero(pieces[0] > 1.0e-12)
        owner = keep // slots
        pieces = cp.take(pieces, keep, axis=1)
    return owner, pieces[0], pieces[1, :, None], pieces[2, :, None]
