"""Opt-in fused CUDA geometry for history fiber scoring (engineering experiment).

One thread per represented primary, not per segment. Preserve the float64
orientation arithmetic and the existing downstream REAL cast/gather. The
unfused NumPy/CuPy implementation remains the reference and default.
"""

import os
from functools import lru_cache

import numpy as np

from ...._backend import BACKEND, xp


def history_geometry_route():
    """Backend-qualified implementation identity for grid and restart caches."""
    if BACKEND.name == "cuda" and os.environ.get("PYRITE_FUSED_HISTORY_GEOMETRY") == "1":
        return "cuda-fused-v1"
    return "reference"


@lru_cache(maxsize=1)
def _kernel():
    # All orientation math stays in double precision. Disable FMA contraction
    # to keep the rounding envelope of the separate array expressions small.
    return xp.ElementwiseKernel(
        "raw float64 c, raw float64 s, float64 gx, float64 gy, float64 gz, raw float64 n, "
        "raw float64 matrix, raw float64 kx, raw float64 ky, "
        "raw float64 sa, raw float64 omc, int32 mode",
        "raw float64 G, raw float64 ES, raw float64 EP",
        r"""
        double x = c[i] * gx - s[i] * gy;
        double y = s[i] * gx + c[i] * gy;
        double z = gz;
        if (mode == 1) {
            const double tx = matrix[0]*x + matrix[1]*y + matrix[2]*z;
            const double ty = matrix[3]*x + matrix[4]*y + matrix[5]*z;
            z = matrix[6]*x + matrix[7]*y + matrix[8]*z;
            x = tx; y = ty;
        } else if (mode == 2) {
            const double a = kx[i], b = ky[i];
            const double qx = b*z, qy = -a*z, qz = -b*x + a*y;
            const double rx = b*qz, ry = -a*qz, rz = -b*qx + a*qy;
            x = x + sa[i]*qx + omc[i]*rx;
            y = y + sa[i]*qy + omc[i]*ry;
            z = z + sa[i]*qz + omc[i]*rz;
        }
        const double nx = n[0], ny = n[1], nz = n[2];
        double ex = ny*z - nz*y;
        double ey = nz*x - nx*z;
        double ez = nx*y - ny*x;
        double en = sqrt(ex*ex + ey*ey + ez*ez);
        if (en < 1e-12) {
            ex = -nz; ey = 0.; ez = nx;
            en = sqrt(ex*ex + ez*ez);
            if (en < 1e-12) {
                ex = 0.; ey = nz; ez = -ny;
                en = sqrt(ey*ey + ez*ez);
            }
        }
        ex /= en; ey /= en; ez /= en;
        double px = ey*nz - ez*ny;
        double py = ez*nx - ex*nz;
        double pz = ex*ny - ey*nx;
        const double pn = sqrt(px*px + py*py + pz*pz);
        const size_t j = 3 * i;
        G[j] = x; G[j+1] = y; G[j+2] = z;
        ES[j] = ex; ES[j+1] = ey; ES[j+2] = ez;
        EP[j] = px/pn; EP[j+1] = py/pn; EP[j+2] = pz/pn;
        """,
        "pyrite_history_geometry_f64_v1",
        options=("--fmad=false",),
    )


def fused_history_geometry(g, c, s, n_hat, *, mosaic=None, terms=None):
    """Return float64 (g, sigma, pi) rows, in R_m R_z order, on CUDA."""
    # The unused raw inputs alias c: the kernel never indexes them in that mode.
    if terms is not None:
        mode = 2
        kx, ky, sa, omc = terms
    else:
        mode = 0 if mosaic is None else 1
        kx = ky = sa = omc = c
    matrix = c if mosaic is None else xp.ascontiguousarray(mosaic, dtype=np.float64)
    out = tuple(xp.empty((c.size, 3), dtype=np.float64) for _ in range(3))
    if c.size:
        _kernel()(
            c,
            s,
            np.float64(g[0]),
            np.float64(g[1]),
            np.float64(g[2]),
            n_hat,
            matrix,
            kx,
            ky,
            sa,
            omc,
            np.int32(mode),
            *out,
            size=c.size,
        )
    return out
