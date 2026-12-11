"""One CUDA launch for the finite-prism query in blocked CXR preparation (#2008)."""

from functools import cache

import numpy as np

from ..geometry import first_prism_exit, validate_transverse_dimensions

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
        "T x, T y, T z, float32 dx, float32 dy, float32 dz, T xlo, T xhi, "
        "T ylo, T yhi, T zlo, T zhi",
        "T distance, int64 face",
        _BODY,
        options=("--fmad=false", "--prec-div=true"),
        name="pyrite_blocked_cxr_prism_exit",
    )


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
        and d.dtype == np.dtype(np.float32)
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


# One thread per already-compacted piece. Keep the array path's FP64
# interpolation and separate multiply/add rounding, even for FP32 scoring.
_ESCAPE_PREAMBLE = (
    """
__device__ double clipped_escape(double value) {
    return value > 0.0 || isnan(value) ? value : 0.0;
}
__device__ double escape_at(
    double x, double y, double z, float dx, float dy, float dz,
    double xlo, double xhi, double ylo, double yhi, double zlo, double zhi
) {
    using T = double;
    double distance;
    int face;
"""
    + _BODY
    + """
    return clipped_escape(distance);
}
"""
)

_ESCAPE_BODY = """
const long long offset = 3 * row;
const double x = start[offset], y = start[offset + 1], z = start[offset + 2];
const double vx = end[offset] - x, vy = end[offset + 1] - y, vz = end[offset + 2] - z;
const double q = left + 0.25 * fraction;
const double tq = left + 0.75 * fraction;
const double quarter = escape_at(x + q * vx, y + q * vy, z + q * vz,
                                 dx, dy, dz, xlo, xhi, ylo, yhi, 0.0, zhi);
const double three_quarter = escape_at(x + tq * vx, y + tq * vy, z + tq * vz,
                                       dx, dy, dz, xlo, xhi, ylo, yhi, 0.0, zhi);
path0 = clipped_escape(1.5 * quarter - 0.5 * three_quarter);
path1 = clipped_escape(1.5 * three_quarter - 0.5 * quarter);
"""


@cache
def _escape_kernel(cp):
    return cp.ElementwiseKernel(
        "raw float64 start, raw float64 end, int64 row, float64 left, float64 fraction, "
        "float32 dx, float32 dy, float32 dz, float64 xlo, float64 xhi, "
        "float64 ylo, float64 yhi, float64 zhi",
        "float64 path0, float64 path1",
        _ESCAPE_BODY,
        preamble=_ESCAPE_PREAMBLE,
        options=("--fmad=false", "--prec-div=true"),
        name="pyrite_blocked_cxr_escape_endpoints",
    )


def blocked_escape_endpoints(r0, r1, owner, left, fraction, direction, segments, cp):
    """Extrapolate the ordered finite-prism pieces in one CUDA launch."""
    width, height = validate_transverse_dimensions(
        segments["crystal_width_ang"], segments["crystal_height_ang"], unit="Ang"
    )
    assert width is not None and height is not None
    paths = _escape_kernel(cp)(
        r0,
        r1,
        owner,
        left,
        fraction,
        direction[0],
        direction[1],
        direction[2],
        np.float64(-0.5 * width),
        np.float64(0.5 * width),
        np.float64(-0.5 * height),
        np.float64(0.5 * height),
        np.float64(segments["thickness_ang"]),
    )
    return paths[0][:, None], paths[1][:, None]
