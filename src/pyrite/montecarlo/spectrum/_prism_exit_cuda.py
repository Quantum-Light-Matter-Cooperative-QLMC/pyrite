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
