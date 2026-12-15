"""Single-launch CuPy twins of the batched line route's elementwise chains.

Each segment block of the batched route used to run ~200 CuPy calls, most of
them one operation over the ``(n_block, N_g)`` pair grid. On a fast GPU the
~10 us of host time per call, not the device, bounded the route (#906); in
FP64 the same ~4-8 us launches made up two thirds of the device time of
reflection selection (#1588). Every kernel here replays one such chain in its
original order, with each operation an explicit round-to-nearest intrinsic of
the working dtype (float32 or float64, ``_DTYPE_PREAMBLE``), compiled with
contraction off (:func:`exact_rawkernel_options`: HIP spells these intrinsics
as plain operators, which ``-ffp-contract=fast`` would fuse) so no compiler
can contract a multiply-add, and with Python-scalar operands rounded to
that dtype as CuPy's elementwise calls do. The results are therefore
bit-for-bit those of the chain they replace; no new validation debt. Every
entry point returns ``None`` off a CuPy float32/float64 path with one shared
dtype, and the caller then runs its original chain.

Bracketing follows ``cupy.searchsorted(side="left")`` on an ascending grid and
the ``clip(idx, 1, n - 1)`` of ``_kernels._interp_index``; ``maximum`` and
``minimum`` propagate NaN as CuPy's float loops do.
"""

import numpy as np

from ...._backend import exact_rawkernel_options, xp

_PREAMBLE = r"""
// cupy.maximum / cupy.minimum float loops: NaN in either operand wins.
__device__ __forceinline__ pyreal _max_nan(pyreal a, pyreal b) {
    return (isnan(a) | isnan(b)) ? _nan_real() : P_FMAX(a, b);
}
__device__ __forceinline__ pyreal _min_nan(pyreal a, pyreal b) {
    return (isnan(a) | isnan(b)) ? _nan_real() : P_FMIN(a, b);
}

// cupy.searchsorted(bins, x, side="left") on ascending bins, then
// clip(., 1, n - 1) as in _kernels._interp_index.
__device__ long long _bracket(const pyreal* bins, long long n, pyreal x) {
    long long y;
    if (isnan(x)) {
        y = n;
        while (y > 0 && isnan(bins[y - 1])) {
            --y;
        }
    } else if (x > bins[n - 1]) {
        y = n;
    } else {
        long long left = 0;
        long long right = n - 1;
        while (left < right) {
            const long long m = left + (right - left) / 2;
            if (bins[m] < x) {
                left = m + 1;
            } else {
                right = m;
            }
        }
        y = right;
    }
    return y < 1 ? 1 : (y > n - 1 ? n - 1 : y);
}

// _interp_index blend fraction and _interp_gather1d of table f.
__device__ __forceinline__ pyreal _gather1d(
    const pyreal* grid, const pyreal* f, long long n, long long idx, pyreal x) {
    const pyreal x0 = grid[idx - 1];
    const pyreal frac = P_DIV(P_SUB(x, x0), P_SUB(grid[idx], x0));
    const pyreal f0 = f[idx - 1];
    pyreal y = P_ADD(f0, P_MUL(frac, P_SUB(f[idx], f0)));
    y = (x <= grid[0]) ? f[0] : y;
    y = (x >= grid[n - 1]) ? f[n - 1] : y;
    return y;
}
"""

# Per-dtype spellings of the round-to-nearest operations the bodies use. Each
# ``P_*`` op is the exact IEEE operation of one CuPy elementwise call on that
# dtype, so a body replays its chain bit for bit in float32 and float64 alike.
_DTYPE_PREAMBLE = {
    np.dtype(np.float32): r"""
typedef float pyreal;
#define P_LIT(x) x##f
#define P_ADD __fadd_rn
#define P_SUB __fsub_rn
#define P_MUL __fmul_rn
#define P_DIV __fdiv_rn
#define P_SQRT __fsqrt_rn
#define P_LOG1P log1pf
#define P_EXPM1 expm1f
#define P_EXP expf
#define P_FABS fabsf
#define P_FMAX fmaxf
#define P_FMIN fminf
__device__ __forceinline__ pyreal _nan_real() { return __int_as_float(0x7fc00000); }
""",
    np.dtype(np.float64): r"""
typedef double pyreal;
#define P_LIT(x) x
#define P_ADD __dadd_rn
#define P_SUB __dsub_rn
#define P_MUL __dmul_rn
#define P_DIV __ddiv_rn
#define P_SQRT __dsqrt_rn
#define P_LOG1P log1p
#define P_EXPM1 expm1
#define P_EXP exp
#define P_FABS fabs
#define P_FMAX fmax
#define P_FMIN fmin
__device__ __forceinline__ pyreal _nan_real() {
    return __longlong_as_double(0x7ff8000000000000LL);
}
""",
}

_KERNELS = {}
_TRIAL_ROOT_HINT = False
_TRIAL_LOG_SPAN = False


def _kernel(name, dtype, in_params, out_params, body):
    """Compile once per process and dtype; ``None`` without CuPy elementwise kernels.

    ``float32`` in the parameter lists names the working dtype ``dtype``.
    """
    key = (name, dtype)
    if key not in _KERNELS:
        factory = getattr(xp, "ElementwiseKernel", None)
        _KERNELS[key] = (
            None
            if factory is None
            else factory(
                in_params.replace("float32", dtype.name),
                out_params.replace("float32", dtype.name),
                body,
                f"pyrite_cxr_{name}_{dtype.name}",
                preamble=_DTYPE_PREAMBLE[dtype] + _PREAMBLE,
                options=exact_rawkernel_options(xp),
            )
        )
    return _KERNELS[key]


def _real_dtype(*arrays):
    """The shared float32/float64 dtype of CuPy ``arrays``, else ``None``."""
    if getattr(xp, "__name__", "") != "cupy":
        return None
    if not all(isinstance(a, xp.ndarray) for a in arrays):
        return None
    dtypes = {a.dtype for a in arrays}
    if len(dtypes) != 1:
        return None
    (dtype,) = dtypes
    return dtype if dtype in _DTYPE_PREAMBLE else None


# ``_kernels._in_medium_kinematics``: three fixed-point passes of
# E = hbarc (v.g / denom), delta = interp(E), denom = denom_vac - delta v.grad,
# then the convergence and critical-angle guards.
_IN_MEDIUM_BODY = r"""
pyreal denom = denom_vac;
pyreal previous = denom;
pyreal d = P_LIT(0.0);
for (int pass = 0; pass < 3; ++pass) {
    const pyreal E = P_MUL(hbarc, P_DIV(v_dot_g, denom));
    const long long idx = _bracket(&E_tab[0], n_tab, E);
    d = _gather1d(&E_tab[0], &delta_tab[0], n_tab, idx, E);
    previous = denom;
    denom = P_SUB(denom_vac, P_MUL(d, v_dot_grad));
}
bool settled = P_FABS(P_SUB(denom, previous)) <= P_MUL(rtol, P_FABS(denom));
if (use_grad2) {
    settled = settled & (P_MUL(P_MUL(P_LIT(2.0), P_FABS(d)), grad2) < P_LIT(1.0));
}
denom_out = settled ? denom : _nan_real();
delta_out = d;
"""

_IN_MEDIUM_HINT_BODY = _IN_MEDIUM_BODY.replace(
    "for (int pass",
    "long long idx = 1;\nfor (int pass",
).replace(
    "const long long idx = _bracket(&E_tab[0], n_tab, E);",
    """if (pass == 0 || !(E_tab[idx - 1] < E && E <= E_tab[idx])) {
        idx = _bracket(&E_tab[0], n_tab, E);
    }""",
)


def in_medium_root(denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, E_tab, *, hbarc, rtol):
    """Fused ``_in_medium_kinematics`` with a supplied ``v_dot_grad``.

    Returns ``(denom, delta)`` broadcast over the operands, or ``None``.
    """
    use_grad2 = grad2 is not None
    if grad2 is None:
        grad2 = denom_vac
    dtype = _real_dtype(denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, E_tab)
    if dtype is None:
        return None
    kernel = _kernel(
        "in_medium_root_hint" if _TRIAL_ROOT_HINT else "in_medium_root",
        dtype,
        "float32 denom_vac, float32 v_dot_g, float32 v_dot_grad, float32 grad2, "
        "raw float32 delta_tab, raw float32 E_tab, int64 n_tab, float32 hbarc, "
        "float32 rtol, bool use_grad2",
        "float32 denom_out, float32 delta_out",
        _IN_MEDIUM_HINT_BODY if _TRIAL_ROOT_HINT else _IN_MEDIUM_BODY,
    )
    if kernel is None:
        return None
    return kernel(
        denom_vac,
        v_dot_g,
        v_dot_grad,
        grad2,
        xp.ascontiguousarray(delta_tab),
        xp.ascontiguousarray(E_tab),
        np.int64(E_tab.size),
        dtype.type(hbarc),
        dtype.type(rtol),
        bool(use_grad2),
    )


# ``_batched._batched_block`` after ``_cxr_kin_core``: refracted |k|, E_res,
# the spectral keep mask, then ``_interp_index`` and ``_log_interp_fraction``.
_LINE_BRACKET_BODY = r"""
const pyreal one_minus = P_SUB(P_LIT(1.0), P_MUL(P_LIT(2.0), delta));
const pyreal radicand = (grad2 == P_LIT(0.0))
    ? P_LIT(1.0) : P_ADD(one_minus, P_MUL(P_MUL(delta, delta), grad2));
k_mag = P_MUL(omega_res, P_SQRT(radicand));
const pyreal E = P_MUL(hbarc, omega_res);
E_res = E;
keep = cxr_electron & (E > lo_keep) & (E > P_LIT(10.0)) & (E < hi_keep);
const long long n = n_tab;
const long long ix = _bracket(&E_tab[0], n, E);
const pyreal x0 = E_tab[ix - 1];
const pyreal x1 = E_tab[ix];
idx = ix;
frac = P_DIV(P_SUB(E, x0), P_SUB(x1, x0));
below = E <= E_tab[0];
above = E >= E_tab[n - 1];
"""

_LINE_LOG_FRAC_BODY = r"""
const pyreal bounded = _min_nan(_max_nan(E, x0), x1);
log_frac = P_DIV(
    P_LOG1P(P_DIV(P_SUB(bounded, x0), x0)),
    P_LOG1P(P_DIV(P_SUB(x1, x0), x0)));
"""


_LINE_LOG_SPAN_BODY = _LINE_LOG_FRAC_BODY.replace(
    "P_LOG1P(P_DIV(P_SUB(x1, x0), x0)));", "log_span[ix - 1]);"
)


def line_log_span(E_tab):
    """Precompute denominators with the bracket kernel's working-dtype operations."""
    dtype = _real_dtype(E_tab)
    if dtype is None:
        return None
    kernel = _kernel(
        "line_log_span",
        dtype,
        "float32 x0, float32 x1",
        "float32 span",
        "span = P_LOG1P(P_DIV(P_SUB(x1, x0), x0));",
    )
    return kernel(E_tab[:-1], E_tab[1:])


def line_bracket(
    omega_res,
    delta,
    grad2,
    cxr_electron,
    E_tab,
    *,
    hbarc,
    lo_keep,
    hi_keep,
    log_span=None,
    slab_mu=True,
):
    """Fused ``k_mag``, ``E_res``, keep mask and shared interpolation bracket.

    Returns ``(k_mag, E_res, keep, idx, frac, log_frac, below, above)`` or ``None``.
    """
    dtype = _real_dtype(omega_res, delta, grad2, E_tab)
    if dtype is None or cxr_electron.dtype != np.bool_:
        return None
    params = (
        "float32 omega_res, float32 delta, float32 grad2, bool cxr_electron, "
        "raw float32 E_tab, int64 n_tab, float32 hbarc, float32 lo_keep, float32 hi_keep"
    )
    outputs = "float32 k_mag, float32 E_res, bool keep, int64 idx, float32 frac"
    body, name = _LINE_BRACKET_BODY, "line_bracket"
    if not slab_mu:
        log_span = None
        name = "line_bracket_couplings"
    elif log_span is not None:
        params += ", raw float32 log_span"
        body += _LINE_LOG_SPAN_BODY
        name = "line_bracket_span"
    else:
        body += _LINE_LOG_FRAC_BODY
    if slab_mu:
        outputs += ", float32 log_frac"
    kernel = _kernel(name, dtype, params, outputs + ", bool below, bool above", body)
    if kernel is None:
        return None
    result = kernel(
        omega_res,
        delta,
        grad2,
        cxr_electron,
        xp.ascontiguousarray(E_tab),
        np.int64(E_tab.size),
        dtype.type(hbarc),
        dtype.type(lo_keep),
        dtype.type(hi_keep),
        *((log_span,) if log_span is not None else ()),
    )
    if not slab_mu:
        return (*result[:-2], None, *result[-2:])
    return result


# ``_batched._batched_incoherent_block``, one polarization: v.e and the
# refracted k_eff.e = omega delta (grad L . e).
_POLARIZATION_BODY = r"""
v_dot_e = P_ADD(P_ADD(P_MUL(vx, ex), P_MUL(vy, ey)), P_MUL(vz, ez));
k_dot_e = P_MUL(
    P_MUL(omega_res, delta),
    P_ADD(P_ADD(P_MUL(g0, ex), P_MUL(g1, ey)), P_MUL(g2, ez)));
"""


def polarization_terms(vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta):
    """Fused ``(v.e, k_eff.e)`` for one polarization, or ``None``."""
    dtype = _real_dtype(vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta)
    if dtype is None:
        return None
    kernel = _kernel(
        "polarization_terms",
        dtype,
        "float32 vx, float32 vy, float32 vz, float32 ex, float32 ey, float32 ez, "
        "float32 g0, float32 g1, float32 g2, float32 omega_res, float32 delta",
        "float32 v_dot_e, float32 k_dot_e",
        _POLARIZATION_BODY,
    )
    if kernel is None:
        return None
    return kernel(vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta)


# ``segment_escape.piece_mean_transmission`` for one layer, times the piece
# fraction: sum_p frac_p mean_transmission(path_start_p mu, path_end_p mu).
_TRANSMISSION_BODY = r"""
const long long row = i / n_g;
pyreal total = P_LIT(0.0);
for (long long p = 0; p < n_pieces; ++p) {
    const long long at = row * n_pieces + p;
    const pyreal tau_start = P_MUL(path_start[at], mu);
    const pyreal tau_end = P_MUL(path_end[at], mu);
    const pyreal lo = _min_nan(tau_start, tau_end);
    const pyreal d = P_FABS(P_SUB(tau_end, tau_start));
    const bool steep = d > P_LIT(1.0e-4);
    const pyreal safe = steep ? d : P_LIT(1.0);
    const pyreal ratio = steep
        ? P_DIV(-P_EXPM1(-safe), safe)
        : P_ADD(P_SUB(P_LIT(1.0), P_MUL(P_LIT(0.5), d)), P_DIV(P_MUL(d, d), P_LIT(6.0)));
    const pyreal term = P_MUL(fraction[at], P_MUL(P_EXP(-lo), ratio));
    total = (p == 0) ? term : P_ADD(total, term);
}
T_abs = P_MUL(total, piece_fraction);
"""


def piece_transmission(fraction, path_start, path_end, mu, piece_fraction):
    """Fused single-layer piece-mean transmission times ``piece_fraction``.

    ``fraction`` is ``(N, P)``, ``path_*`` ``(N, P, 1)``, ``mu`` ``(N, M)`` and
    ``piece_fraction`` ``(N, 1)``. Returns ``(N, M)`` or ``None`` (also for a
    layered absorber or a piece-free row set).
    """
    if path_start.ndim != 3 or path_start.shape[2] != 1 or fraction.shape[1] == 0:
        return None
    dtype = _real_dtype(fraction, path_start, path_end, mu, piece_fraction)
    if dtype is None:
        return None
    kernel = _kernel(
        "piece_transmission",
        dtype,
        "raw float32 fraction, raw float32 path_start, raw float32 path_end, float32 mu, "
        "float32 piece_fraction, int64 n_g, int64 n_pieces",
        "float32 T_abs",
        _TRANSMISSION_BODY,
    )
    if kernel is None:
        return None
    return kernel(
        xp.ascontiguousarray(fraction),
        xp.ascontiguousarray(path_start),
        xp.ascontiguousarray(path_end),
        mu,
        piece_fraction,
        np.int64(mu.shape[-1]),
        np.int64(fraction.shape[1]),
    )


# ``_batched._batched_incoherent_block`` after ``_cxr_weight_core``: the sinc
# half-width, the mosaic-weighted line weight, and the surviving-line mask.
_LINE_WEIGHT_BODY = r"""
a_width = P_MUL(P_DIV(P_MUL(denom, t_L), two_hbarc), P_LIT(1.0));
const pyreal w = P_MUL(P_MUL(pref, A2), WM);
weight = w;
good = keep & isfinite(w) & (w > P_LIT(0.0));
"""


def line_weights(denom, t_L, pref, A2, WM, keep, *, two_hbarc):
    """Fused ``(a_width, weight, good)``, or ``None``."""
    dtype = _real_dtype(denom, t_L, pref, A2, WM)
    if dtype is None or keep.dtype != np.bool_:
        return None
    kernel = _kernel(
        "line_weights",
        dtype,
        "float32 denom, float32 t_L, float32 pref, float32 A2, float32 WM, bool keep, "
        "float32 two_hbarc",
        "float32 a_width, float32 weight, bool good",
        _LINE_WEIGHT_BODY,
    )
    if kernel is None:
        return None
    return kernel(denom, t_L, pref, A2, WM, keep, dtype.type(two_hbarc))


# ``_batched._batched_block`` before the in-medium root (#862): the exact-recoil
# terms ``r_num = 0.5 g^2 hbarc/E`` and ``r_den = n.g hbarc/E``, the vacuum
# denominator shifted by ``r_den`` and the Doppler product ``v.g - r_num``.
_RECOIL_PAIR_BODY = r"""
const pyreal rn = P_MUL(P_MUL(P_LIT(0.5), g2), inv_E);
const pyreal rd = P_MUL(n_dot_g, inv_E);
r_num = rn;
r_den = rd;
denom_vac = P_ADD(denom_row, rd);
v_dot_g = P_SUB(
    P_ADD(P_ADD(P_MUL(vx, gx), P_MUL(vy, gy)), P_MUL(vz, gz)), rn);
"""


def recoil_pair_terms(vx, vy, vz, gx, gy, gz, g2, n_dot_g, denom_row, inv_E):
    """Fused ``(r_num, r_den, denom_vac, v_dot_g)`` of a segment block, or ``None``."""
    dtype = _real_dtype(vx, vy, vz, gx, gy, gz, g2, n_dot_g, denom_row, inv_E)
    if dtype is None:
        return None
    kernel = _kernel(
        "recoil_pair",
        dtype,
        "float32 vx, float32 vy, float32 vz, float32 gx, float32 gy, float32 gz, "
        "float32 g2, float32 n_dot_g, float32 denom_row, float32 inv_E",
        "float32 r_num, float32 r_den, float32 denom_vac, float32 v_dot_g",
        _RECOIL_PAIR_BODY,
    )
    if kernel is None:
        return None
    return kernel(vx, vy, vz, gx, gy, gz, g2, n_dot_g, denom_row, inv_E)


# ``_batched._batched_block`` after the in-medium root: ``n.g`` shifted by the
# refractive term ``delta grad L . g``.
_BLOCK_N_DOT_G_BODY = r"""
const pyreal grad_dot_g = P_ADD(
    P_ADD(P_MUL(g0, gx), P_MUL(g1, gy)), P_MUL(g2, gz));
out = P_ADD(n_dot_g, P_MUL(delta, grad_dot_g));
"""


def block_n_dot_g(g0, g1, g2, gx, gy, gz, delta, n_dot_g):
    """Fused ``n_dot_g + delta * (grad L . g)`` over the block, or ``None``."""
    dtype = _real_dtype(g0, g1, g2, gx, gy, gz, delta, n_dot_g)
    if dtype is None:
        return None
    kernel = _kernel(
        "block_n_dot_g",
        dtype,
        "float32 g0, float32 g1, float32 g2, float32 gx, float32 gy, float32 gz, "
        "float32 delta, float32 n_dot_g",
        "float32 out",
        _BLOCK_N_DOT_G_BODY,
    )
    if kernel is None:
        return None
    return kernel(g0, g1, g2, gx, gy, gz, delta, n_dot_g)


# ``_batched._batched_block`` after ``_line_bracket``: the exact-slope factor
# ``kappa = 1 / (1 - omega hbarc/E)``, the sinc slope ``denom kappa`` and the
# positive-mass-shell guard folded into ``keep`` (``_recoil_line_allowed``).
_RECOIL_SLOPE_KEEP_BODY = r"""
const pyreal oe = P_MUL(omega, inv_E);
slope = P_MUL(denom, P_DIV(P_LIT(1.0), P_SUB(P_LIT(1.0), oe)));
keep_out = keep & ((denom > P_LIT(0.0)) & (oe <= P_SUB(P_LIT(1.0), P_DIV(P_LIT(1.0), gamma))));
"""


def recoil_slope_keep(denom, omega, inv_E, gamma, keep):
    """Fused ``(slope, keep & allowed)`` of a segment block, or ``None``."""
    dtype = _real_dtype(denom, omega, inv_E, gamma)
    if dtype is None or keep.dtype != np.bool_:
        return None
    kernel = _kernel(
        "recoil_slope_keep",
        dtype,
        "float32 denom, float32 omega, float32 inv_E, float32 gamma, bool keep",
        "float32 slope, bool keep_out",
        _RECOIL_SLOPE_KEEP_BODY,
    )
    if kernel is None:
        return None
    return kernel(denom, omega, inv_E, gamma, keep)


# ``_kernels._interp_gather_cxr_tables``: one launch gathers chi/U real+imag and
# mu for every (segment, g) pair.
# Explicit round-to-nearest intrinsics (``_DTYPE_PREAMBLE``) prevent the
# compiler from contracting the old f0 + frac*(f1-f0) sequence into an FMA,
# preserving the accepted line-hkl-batch rounding for each interpolation blend
# in float32 and float64 alike (#1588).
_INTERP_GATHER_COUPLINGS_BODY = r"""
const long long bracket = (long long)idx[i];
const int g = (int)(i % (size_t)n_g);
const long long base = (long long)table_row[g] * (long long)n_tab;
const long long lo = base + bracket - 1;
const long long hi = base + bracket;
const bool use_lo = below[i];
const bool use_hi = above[i];
const pyreal f = frac[i];

pyreal a0 = chi_re_tab[lo];
chi_re = use_lo ? chi_re_tab[base]
         : (use_hi ? chi_re_tab[base + n_tab - 1]
                   : P_ADD(a0, P_MUL(f, P_SUB(chi_re_tab[hi], a0))));
a0 = chi_im_tab[lo];
chi_im = use_lo ? chi_im_tab[base]
         : (use_hi ? chi_im_tab[base + n_tab - 1]
                   : P_ADD(a0, P_MUL(f, P_SUB(chi_im_tab[hi], a0))));
a0 = u_re_tab[lo];
u_re = use_lo ? u_re_tab[base]
       : (use_hi ? u_re_tab[base + n_tab - 1]
                 : P_ADD(a0, P_MUL(f, P_SUB(u_re_tab[hi], a0))));
a0 = u_im_tab[lo];
u_im = use_lo ? u_im_tab[base]
       : (use_hi ? u_im_tab[base + n_tab - 1]
                 : P_ADD(a0, P_MUL(f, P_SUB(u_im_tab[hi], a0))));
"""

_INTERP_GATHER_MU_BODY = r"""
const pyreal lf = log_frac[i];
mu = P_LIT(0.0);
for (int element = 0; element < n_mu; ++element) {
    const long long mu_base = (long long)element * (long long)n_tab;
    const long long mu_lo = mu_base + bracket - 1;
    const pyreal log0 = log_mu_tab[mu_lo];
    const pyreal log_mu = use_lo ? log_mu_tab[mu_base]
                       : (use_hi ? log_mu_tab[mu_base + n_tab - 1]
                                 : P_ADD(log0, P_MUL(lf, P_SUB(log_mu_tab[mu_base + bracket], log0))));
    mu += P_EXP(log_mu);
}
"""


def interp_gather_kernel(dtype, *, slab_mu=True):
    """The fused table gather for ``float32``/``float64``, or ``None`` off CuPy."""
    if not hasattr(xp, "ElementwiseKernel"):
        return None
    name = np.dtype(dtype).name
    inputs = f"raw I idx, raw {name} frac, "
    tables = (
        f"raw {name} chi_re_tab, raw {name} chi_im_tab, raw {name} u_re_tab, raw {name} u_im_tab, "
    )
    outputs = f"{name} chi_re, {name} chi_im, {name} u_re, {name} u_im"
    body = _INTERP_GATHER_COUPLINGS_BODY
    kernel_name = f"cxr_interp_gather_couplings_{name}"
    sizes = "int32 n_g, int32 n_tab"
    if slab_mu:
        inputs += f"raw {name} log_frac, "
        tables += f"raw {name} log_mu_tab, "
        outputs += f", {name} mu"
        body += _INTERP_GATHER_MU_BODY
        sizes = "int32 n_g, int32 n_mu, int32 n_tab"
        kernel_name = f"cxr_interp_gather_line_tables_{'f32' if name == 'float32' else 'f64'}"
    return xp.ElementwiseKernel(
        inputs + "raw bool below, raw bool above, " + tables + "raw int32 table_row, " + sizes,
        outputs,
        body,
        kernel_name,
        preamble=_DTYPE_PREAMBLE[np.dtype(dtype)],
        options=exact_rawkernel_options(xp),
    )
