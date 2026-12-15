"""CuPy (CUDA/HIP) binary64 polar sampling for hard-photon completion (#2082).

One thread inverts one photon's linear-in-theta BremsLib angular CDF. The host
forms the incident, reduced-energy and node brackets exactly as the host path
does, plus every photon-independent cosine, sine and cell-geometry factor. The
kernel then repeats the host's node interpolation, cell masses, sequential
cumulative sum, side-``right`` cell search and 52 bisections with contraction
off. Only ``cos``/``sin`` of the bisection midpoints come from device libm, so
angles agree with the host to rounding, not bitwise.
"""

from functools import cache

import numpy as np

_SOURCE = r"""
extern "C" __device__ double node_ddcs(
    const double* table, long long angles, long long ratios,
    long long row, long long index, double fraction, double lower_f, double upper_f,
    double scale_factor, double Z, double divisor, bool physical,
    const long long* cell, const double* weight, long long j)
{
    if (!physical) return 0.0;
    const long long c = cell[j];
    const double w = weight[j];
    double v[2];
    for (int r = 0; r < 2; ++r) {
        const double* base = table + ((row + r) * ratios + index) * angles;
        const double l0 = base[c], r0 = base[c + 1];
        const double l1 = base[angles + c], r1 = base[angles + c + 1];
        const double a = l0 + w * (r0 - l0);
        const double b = l1 + w * (r1 - l1);
        const double f = r == 0 ? lower_f : upper_f;
        v[r] = a + f * (b - a);
    }
    const double scaled = v[0] + fraction * (v[1] - v[0]);
    return scaled * scale_factor * Z * Z / divisor;
}

extern "C" __global__ void pyrite_bremslib_polar(
    const double* table, long long angles, long long ratios,
    const long long* row, const long long* index, const double* fraction,
    const double* lower_f, const double* upper_f, const double* divisor,
    const bool* physical, double scale_factor, double Z,
    const long long* cell, const double* weight,
    const double* theta, const double* cos_theta, const double* sin_theta,
    const double* widths, const double* mass_a, const double* mass_b,
    const double* uniform, long long n, double two_pi, double* polar)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long cells = angles - 1;
    const long long rw = row[i], ix = index[i];
    const double fr = fraction[i], lf = lower_f[i], uf = upper_f[i], dv = divisor[i];
    const bool ph = physical[i];
#define DDCS(j) node_ddcs(table, angles, ratios, rw, ix, fr, lf, uf, scale_factor, Z, dv, ph, \
                          cell, weight, (j))
    // Pass 1: the sequential cumulative mass, as np.cumsum.
    double total = 0.0, left = DDCS(0);
    for (long long j = 0; j < cells; ++j) {
        const double right = DDCS(j + 1);
        total = total + two_pi * (left * mass_a[j] + (right - left) / widths[j] * mass_b[j]);
        left = right;
    }
    if (!isfinite(total) || total <= 0.0) { polar[i] = nan(""); return; }
    double target = uniform[i] * total;
    // Pass 2: count of cumulative values <= target (side='right'), all cells.
    long long count = 0;
    double cumulative = 0.0;
    left = DDCS(0);
    for (long long j = 0; j < cells; ++j) {
        const double right = DDCS(j + 1);
        cumulative = cumulative + two_pi * (left * mass_a[j] + (right - left) / widths[j] * mass_b[j]);
        count += cumulative <= target;
        left = right;
    }
    const long long k = count < cells - 1 ? count : cells - 1;
    // Pass 3: cumulative mass before cell k.
    cumulative = 0.0;
    left = DDCS(0);
    for (long long j = 0; j < k; ++j) {
        const double right = DDCS(j + 1);
        cumulative = cumulative + two_pi * (left * mass_a[j] + (right - left) / widths[j] * mass_b[j]);
        left = right;
    }
    if (k > 0) target -= cumulative;
    const double dl = DDCS(k), dr = DDCS(k + 1);
#undef DDCS
    const double lt = theta[k], width = widths[k], cl = cos_theta[k], sl = sin_theta[k];
    double low = theta[k], high = theta[k + 1];
    for (int step = 0; step < 52; ++step) {
        const double mid = 0.5 * (low + high);
        const double cm = cos(mid);
        const double partial = two_pi * (
            dl * (cl - cm) + (dr - dl) / width * (sin(mid) - sl - (mid - lt) * cm));
        if (partial < target) low = mid; else high = mid;
    }
    polar[i] = 0.5 * (low + high);
}
"""

# Photons per launch; bounds the host bracket arrays and device inputs.
_LAUNCH_PHOTONS = 1 << 20


@cache
def _kernel(cp):
    from ..._backend import exact_rawkernel_options

    return cp.RawKernel(_SOURCE, "pyrite_bremslib_polar", options=exact_rawkernel_options(cp))


def device_bremslib_polar(staged, incident_eV, photon_eV, angle_uniform, theta, *, threads=128):
    """Polar emission angles [rad] of one element's photons, as host binary64.

    ``staged`` is a NumPy binary64 staging of the element table; inputs follow
    ``_bremslib_polar_chunk``. Raises the host error when a photon has no
    positive angular integral.

    Validation: bremslib-radiative-partition, bremslib-angular-model
    """
    from ..._backend import select_cupy_backend
    from .hard_radiative import _bremslib_node_brackets

    cp = select_cupy_backend().xp
    theta = np.asarray(theta, dtype=np.float64)
    widths = np.diff(theta)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    a_cos, b_cos = cos_theta[:-1], cos_theta[1:]
    mass_a = a_cos - b_cos
    mass_b = sin_theta[1:] - sin_theta[:-1] - widths * b_cos
    table = np.ascontiguousarray(staged.table.scaled_ddcs_mb_sr, dtype=np.float64)
    _, ratios, angles = table.shape
    device = {
        name: cp.asarray(value)
        for name, value in dict(
            table=table,
            theta=theta,
            cos_theta=cos_theta,
            sin_theta=sin_theta,
            widths=widths,
            mass_a=mass_a,
            mass_b=mass_b,
        ).items()
    }
    out = np.empty(np.size(photon_eV))
    for start in range(0, out.size, _LAUNCH_PHOTONS):
        part = slice(start, start + _LAUNCH_PHOTONS)
        b = _bremslib_node_brackets(staged, incident_eV[part] / 1e3, photon_eV[part], theta)
        n = b.row.size
        inputs = [
            cp.asarray(np.ascontiguousarray(value, dtype=dtype))
            for value, dtype in (
                (b.row, np.int64),
                (b.index, np.int64),
                (b.fraction, np.float64),
                (b.lower_fraction, np.float64),
                (b.upper_fraction, np.float64),
                (b.divisor, np.float64),
                (b.physical, np.bool_),
            )
        ]
        polar = cp.empty(n, dtype=cp.float64)
        _kernel(cp)(
            ((n + threads - 1) // threads,),
            (threads,),
            (
                device["table"],
                np.int64(angles),
                np.int64(ratios),
                *inputs,
                np.float64(b.factor),
                np.float64(b.Z),
                cp.asarray(np.asarray(b.cell, dtype=np.int64)),
                cp.asarray(np.asarray(b.weight, dtype=np.float64)),
                device["theta"],
                device["cos_theta"],
                device["sin_theta"],
                device["widths"],
                device["mass_a"],
                device["mass_b"],
                cp.asarray(np.ascontiguousarray(angle_uniform[part], dtype=np.float64)),
                np.int64(n),
                np.float64(2.0 * np.pi),
                polar,
            ),
        )
        out[part] = cp.asnumpy(polar)
    if np.any(np.isnan(out)):
        raise ValueError("BremsLib DDCS has no positive angular integral")
    return out
