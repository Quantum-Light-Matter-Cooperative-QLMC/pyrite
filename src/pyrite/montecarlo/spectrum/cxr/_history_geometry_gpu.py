"""Opt-in fused CUDA geometry for history fiber scoring (engineering experiment).

One thread per represented primary, not per segment. Preserve the float64
orientation arithmetic and the existing downstream REAL cast/gather. The
unfused NumPy/CuPy implementation remains the reference and default.
"""

import os
from functools import lru_cache

import numpy as np

from ...._backend import BACKEND, exact_rawkernel_options, xp


def history_gpu_available():
    return BACKEND.name == "cuda" or (
        BACKEND.name == "rocm" and os.environ.get("PYRITE_HISTORY_EXPERIMENTAL_ROCM") == "1"
    )


def history_geometry_route():
    """Backend-qualified implementation identity for grid and restart caches."""
    if history_gpu_available() and os.environ.get("PYRITE_FUSED_HISTORY_GEOMETRY") == "1":
        stage = os.environ.get("PYRITE_HISTORY_GPU_STAGE", "geometry")
        if stage == "geometry":
            return f"{BACKEND.name}-fused-v1"
        if stage not in ("gather", "reuse", "batch"):
            raise ValueError(f"unknown history GPU stage: {stage}")
        return f"{BACKEND.name}-fused-{stage}-v1"
    return "reference"


def history_stage_route():
    """Canonical internal stage label; execution identity retains actual backend."""
    return history_geometry_route().replace("rocm-fused-", "cuda-fused-")


_GEOMETRY_CODE = r"""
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
"""


@lru_cache(maxsize=1)
def _kernel():
    # All orientation math stays in double precision. Disable FMA contraction
    # to keep the rounding envelope of the separate array expressions small.
    return xp.ElementwiseKernel(
        "raw float64 c, raw float64 s, float64 gx, float64 gy, float64 gz, raw float64 n, "
        "raw float64 matrix, raw float64 kx, raw float64 ky, "
        "raw float64 sa, raw float64 omc, int32 mode",
        "raw float64 G, raw float64 ES, raw float64 EP",
        _GEOMETRY_CODE,
        "pyrite_history_geometry_f64_v1",
        options=exact_rawkernel_options(xp),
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


@lru_cache(maxsize=1)
def _batch_kernel():
    body = _GEOMETRY_CODE
    for name in ("c", "s", "kx", "ky", "sa", "omc"):
        body = body.replace(f"{name}[i]", f"{name}[h]")
    prefix = r"""
    const size_t h = i / n_g;
    const size_t r = 3 * (i % n_g);
    const double gx = vectors[r], gy = vectors[r+1], gz = vectors[r+2];
    const int mode = 2;
    """
    return xp.ElementwiseKernel(
        "raw float64 vectors, raw float64 c, raw float64 s, raw float64 n, "
        "raw float64 matrix, raw float64 kx, raw float64 ky, "
        "raw float64 sa, raw float64 omc, int32 n_g",
        "raw float64 G, raw float64 ES, raw float64 EP",
        prefix + body,
        "pyrite_history_geometry_batch_f64_v1",
        options=exact_rawkernel_options(xp),
    )


def batched_history_geometry(vectors, c, s, n_hat, terms):
    """One launch per bounded tile, in (primary, reflection, xyz) order."""
    vectors = xp.ascontiguousarray(xp.asarray(vectors, dtype=np.float64))
    shape = (c.size, vectors.shape[0], 3)
    out = tuple(xp.empty(shape, dtype=np.float64) for _ in range(3))
    count = c.size * vectors.shape[0]
    if count:
        _batch_kernel()(
            vectors,
            c,
            s,
            n_hat,
            c,
            *terms,
            np.int32(vectors.shape[0]),
            *out,
            size=count,
        )
    return out


@lru_cache(maxsize=1)
def _gather_kernel():
    return xp.ElementwiseKernel(
        "raw float64 gh, raw float64 esh, raw float64 eph, raw int64 rows, raw T n, int32 ng",
        "raw T G, raw T ES, raw T EP, raw T NDG, raw T GES, raw T GEP",
        r"""
        const size_t h = (size_t)rows[i / ng];
        const size_t j = 3 * (h * ng + i % ng);
        const size_t k = 3 * i;
        const T x = (T)gh[j], y = (T)gh[j+1], z = (T)gh[j+2];
        const T sx = (T)esh[j], sy = (T)esh[j+1], sz = (T)esh[j+2];
        const T px = (T)eph[j], py = (T)eph[j+1], pz = (T)eph[j+2];
        G[k] = x; G[k+1] = y; G[k+2] = z;
        ES[k] = sx; ES[k+1] = sy; ES[k+2] = sz;
        EP[k] = px; EP[k+1] = py; EP[k+2] = pz;
        NDG[i] = (x*n[0] + y*n[1]) + z*n[2];
        GES[i] = (x*sx + y*sy) + z*sz;
        GEP[i] = (x*px + y*py) + z*pz;
        """,
        "pyrite_history_geometry_gather_v1",
        options=exact_rawkernel_options(xp),
    )


def fused_history_gather(geometry, rows, n_hat_d):
    """Gather, narrow to scoring dtype and contract in one CUDA launch.

    Cast before the contractions, as in the old path. Single-reflection
    inputs keep the old (segment, xyz) and (segment,) output shapes.
    """
    single = geometry[0].ndim == 2
    ng = 1 if single else geometry[0].shape[1]
    shape = (rows.size, ng)
    rows = xp.ascontiguousarray(rows, dtype=np.int64)
    dtype = n_hat_d.dtype
    vectors = tuple(xp.empty((*shape, 3), dtype=dtype) for _ in range(3))
    dots = tuple(xp.empty(shape, dtype=dtype) for _ in range(3))
    if rows.size:
        _gather_kernel()(
            *geometry, rows, n_hat_d, np.int32(ng), *vectors, *dots, size=rows.size * ng
        )
    if single:
        return (*(a[:, 0, :] for a in vectors), *(a[:, 0] for a in dots))
    return (*vectors, *dots)
