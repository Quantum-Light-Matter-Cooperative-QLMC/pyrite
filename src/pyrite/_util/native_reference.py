"""Calibrate build-dependent rounding for the private Rust kernel backend."""

from importlib import import_module
from threading import Lock

import numpy as np

_LOCK = Lock()
#: Reproducible sites among those probed so far; ``None`` before the first probe.
_verified: frozenset[str] | None = None
#: Sites whose probes have run in this process.
_checked: frozenset[str] = frozenset()


def _numpy_random(native):
    # Philox's pending words put the ziggurat wedge density at the acceptance
    # boundary. A rejection consumes the next word (an immediate zero draw).
    bitgen = np.random.Philox(0)
    state = bitgen.state
    state["buffer_pos"] = 1
    state["buffer"][:] = [0, 2291699118832633083, 5189445111128254464, 0]
    bitgen.state = state
    return (
        np.random.Generator(bitgen).standard_normal(),
        lambda: native.NumpyGenerator.philox_from_state(state).standard_normal(),
    )


def _scipy(native):
    from scipy import special

    # One Horner rounding discriminator in each special-function path used.
    x, y, p = np.array([[0.7], [-3.969849246231156], [0.03954773869346734]])
    return (
        (special.erfc(x), special.ndtr(y), special.ndtri(p)),
        lambda: (native.special_erfc(x), native.special_ndtr(y), native.special_ndtri(p)),
    )


def _scipy_brent(native):
    from scipy.optimize import brentq

    # The inverse-quadratic interpolation of this cubic changes the root bits.
    coefficients = np.array(
        [0.5669232252382906, 0.9411645270902118, 0.7887263562982193, 0.2833295471720222]
    )

    def polynomial(x):
        value = 0.0
        for coefficient in coefficients:
            value = value * x + float(coefficient)
        return value

    root, report = brentq(polynomial, -2.0, 2.0, full_output=True)
    return (
        (root, report.iterations, report.function_calls, report.converged),
        lambda: native.special_brentq_bracketed(coefficients, -2.0, 2.0),
    )


def _ndimage_correlate(native):
    from scipy.ndimage import gaussian_filter1d

    # A radius-two Gaussian makes the symmetric accumulation round differently.
    values = np.array(
        [
            -0.08097071621013918,
            -0.8021219728848561,
            -0.576950698819396,
            0.5091323850315363,
            -0.5782798024102302,
        ]
    )
    return (
        gaussian_filter1d(values, 0.5, mode="constant"),
        lambda: native.detectors_gaussian_filter1d(values, 0.5),
    )


def _numpy_interp(native):
    # Interior sample with a one-ULP difference in the final multiply-add.
    nodes = np.array([0.0, 1.0])
    values = np.array([0.4911732793651693, 0.07653296120106312])
    query = np.array([0.734783885368829])
    return np.interp(query, nodes, values), lambda: native.detectors_tabulated_call(
        query, nodes, values
    )


def _blas_dot(native):
    # Both the general dot and the norm still distinguish the rounding after sqrt.
    a, b = (-0.2, -1.1, 1.2), (0.1, -1.1, 0.1)
    v = (-0.9, -1.3, -1.1)
    return (np.dot(a, b), np.linalg.norm(v)), lambda: (
        native.reference_blas_dot(a, b),
        np.sqrt(native.reference_blas_dot(v, v)),
    )


# Repeat three-product inputs to span two GEMV blocks plus a scalar tail.
_BLAS_BLOCK_PROBE = ([-0.9, 1.3, 0.4], [1.1, -0.4, 0.6])


def _blas_gemv(native):
    # Three-product real/complex paths and a longer dot with a SIMD block and tail.
    a, b = [0.3, -1.1, 1.2], [-1.1, -1.3, -1.3]
    long_a, long_b = ((row * 6)[:17] for row in _BLAS_BLOCK_PROBE)
    rows = np.tile(b, (3, 1))
    v = np.array(a)
    reference = (
        (v[None, :] @ rows.T)[0, 0],
        (v @ np.ascontiguousarray(rows.T))[0],
        ((1j * rows) @ v)[0].imag,
        (np.array(long_a)[None, :] @ np.tile(long_b, (17, 1)).T)[0, 0],
    )

    def rust():
        short = native.reference_blas_matmul(a, b, True)
        return short, short, short, native.reference_blas_matmul(long_a, long_b, True)

    return reference, rust


def _blas_gemm(native):
    # A three-component projection and a longer nonuniform detector product.
    a, b = [-1.1, 1.2, -1.3], [-0.2, -1.3, 0.1]
    long_a, long_b = ((row * 6)[:17] for row in _BLAS_BLOCK_PROBE)
    return (
        (
            (np.tile(a, (2, 1)) @ np.tile(b, (3, 1)).T)[0, 0],
            (np.tile(long_a, (2, 1)) @ np.tile(long_b, (17, 1)).T)[0, 0],
        ),
        lambda: (
            native.reference_blas_matmul(a, b, False),
            native.reference_blas_matmul(long_a, long_b, False),
        ),
    )


def _numpy_complex_mul(native):
    # These products round differently in both the scalar and the array path.
    a, b = (1.2, -0.7), (-1.3, 2.0)
    x, y = np.complex128(complex(*a)), np.complex128(complex(*b))
    scalar = x * y
    vector = np.full(17, x) * np.full(17, y)
    return (
        (scalar.real, scalar.imag, *vector.view(np.float64)),
        lambda: native.reference_complex_mul(a, b) * 18,
    )


def _numpy_complex_abs(native):
    # A contiguous complex128 array with ratios that distinguish the SIMD
    # square root from libm hypot, plus zero and nonfinite elements in the tail.
    rng = np.random.default_rng(421)
    x = rng.uniform(-32.0, 32.0, 32) + 1j * rng.uniform(-32.0, 32.0, 32)
    x = np.append(x, [0j, complex(np.nan, 3), complex(np.inf, np.nan)])
    parts = x.view(np.float64).reshape(-1, 2).tolist()
    return np.abs(x), lambda: native.reference_numpy_complex_abs(parts)


def _numpy_complex_rhs_elision(native):
    def reuses_rhs(n):
        stored = np.full(n, 1.5 + 2j)
        rhs_address = None

        def temporary():
            nonlocal rhs_address
            phase = np.exp(np.full(n, 1j))
            rhs_address = phase.ctypes.data
            return phase

        product = stored * temporary()
        return product.ctypes.data == rhs_address

    lengths = (2, 17, 16_383, 16_384, 16_385)
    return [reuses_rhs(n) for n in lengths], lambda: native.reference_numpy_complex_rhs_elision(
        lengths
    )


def _complex_parts(values):
    return values.view(np.float64).reshape(-1, 2).tolist()


def _complex_from_parts(real, imag):
    values = np.empty(np.size(real), dtype=np.complex128)
    values.real, values.imag = real, imag
    return values


def _numpy_complex_div(native):
    # Smith's quotient over twelve decades, contiguous and against one
    # broadcast row of divisors (as the Laue mode ratio divides), plus a
    # zero divisor.
    rng = np.random.default_rng(9077)
    parts = rng.standard_normal((4, 48)) * 10.0 ** rng.uniform(-6.0, 6.0, (4, 48))
    num = np.append(_complex_from_parts(parts[0], parts[1]), 1.5 - 2j)
    den = np.append(_complex_from_parts(parts[2], parts[3]), 0j)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.concatenate((num / den, (num[:48].reshape(3, 16) / den[None, :16]).ravel()))
    broadcast = np.tile(den[:16], 3)
    return expected, lambda: [
        *native.reference_numpy_complex_div(_complex_parts(num), _complex_parts(den)),
        *native.reference_numpy_complex_div(_complex_parts(num[:48]), _complex_parts(broadcast)),
    ]


def _numpy_complex_exp(native):
    # libm's cexp: generic arguments, exponents in the subnormal range, its
    # x == 0 and (signed) y == 0 branches; imaginary parts in [0, 1) also
    # separate libm's sin from a merged sincos.
    rng = np.random.default_rng(3061)
    real = np.r_[
        rng.uniform(-40.0, 40.0, 24), rng.uniform(-745.0, -700.0, 8), 0.0, -0.0, 3.0, -1.25
    ]
    imag = np.r_[rng.uniform(0.0, 1.0, 12), rng.uniform(-30.0, 30.0, 20), 0.7, 2.5, 0.0, -0.0]
    values = _complex_from_parts(real, imag)
    return np.exp(values), lambda: native.reference_numpy_complex_exp(_complex_parts(values))


def _numpy_complex_expm1(native):
    # NumPy's own complex expm1, at Laue-like small real parts and at larger
    # ones, with imaginary parts in [0, 1) and beyond.
    rng = np.random.default_rng(6120)
    real = np.r_[rng.uniform(-5.0, 5.0, 16), -(10.0 ** rng.uniform(-9.0, -1.0, 8))]
    imag = np.r_[rng.uniform(0.0, 1.0, 12), rng.uniform(-40.0, 40.0, 12)]
    values = _complex_from_parts(real, imag)
    return np.expm1(values), lambda: native.reference_numpy_complex_expm1(_complex_parts(values))


def _numpy_signed_zero(native):
    # Test both operand orders in scalar, SIMD/tail, and two-element reductions.
    a = np.resize(np.array([-0.0, 0.0]), 17)
    b = -a
    reference = []
    for op, reduce in ((np.minimum, np.min), (np.maximum, np.max)):
        reference.extend((op(-0.0, 0.0), op(0.0, -0.0), *op(a, b), reduce(a[:2]), reduce(b[:2])))

    def rust():
        negative_first = native.reference_minimum_maximum(-0.0, 0.0)
        positive_first = native.reference_minimum_maximum(0.0, -0.0)
        return [
            value
            for x, y in zip(negative_first, positive_first, strict=True)
            for value in (x, y, *((x, y) * 8), x, x, y)
        ]

    return reference, rust


def _window_update(weight, value, acc):
    return acc + weight * value


def _numba_fastmath(native):
    from numba import njit

    # Compile the window's accumulation with its LLVM contract flag. A scalar
    # probe avoids compiling the entire parallel window during cold startup.
    args = (1.0000000000000002, 0.9999999999999998, -1.0)
    return (
        njit(fastmath={"contract"})(_window_update)(*args),
        lambda: native.reference_numba_fastmath(*args),
    )


def _scipy_fitpack(native):
    from scipy.interpolate import PPoly, UnivariateSpline

    # A Chantler-like node table with an edge-like jump; the queries span it,
    # so the twin's window trim keeps the whole table, and the Givens /
    # back-substitution rounding discriminates fused from plain multiply-adds.
    nodes_e = np.array(
        [1.01, 30.0, 89.0, 327.0, 1000.0, 1739.0, 2000.0, 4000.0, 8000.0, 17500.0, 30000.0, 90000.0]
    )
    nodes_f1 = np.array([-11.3, -10.9, -9.7, -7.2, -5.1, -3.3, 0.4, -1.2, -0.8, -0.3, -0.1, -0.05])
    energies = np.array(
        [30.0, 31.7, 100.0, 500.0, 1739.0, 1740.5, 5000.0, 20000.0, 89000.0, 40.0, 1234.5]
    )
    expected = UnivariateSpline(nodes_e, nodes_f1, s=0)(energies)

    # Also exercise splev and splder directly, with preselected coefficients
    # so this check is independent of both collocation and LAPACK.
    knots = np.r_[[nodes_e[0]] * 4, nodes_e[2:-2], [nodes_e[-1]] * 4]
    power = PPoly.from_spline((knots, nodes_f1, 3))

    def rust():
        f1, _ = native.materials_chantler_f1f2(energies, nodes_e, nodes_f1, nodes_f1)
        cubic, _, _ = native.materials_spline_ppoly(knots, nodes_f1)
        return np.concatenate((f1, cubic.ravel()))

    return np.concatenate((expected, power.c.ravel())), rust


def _scipy_spline_collocation(native):
    from scipy.interpolate import _dierckx

    nodes = np.array([0.17, 0.28, 0.61, 1.23, 1.24, 2.47, 6.98, 14.75, 15.15, 30.12])
    knots = np.r_[[nodes[0]] * 4, nodes[2:-2], [nodes[-1]] * 4]
    expected = np.zeros((len(nodes), 10))
    _dierckx._coloc(nodes, knots, 3, expected, 0)
    return expected, lambda: native.reference_spline_collocation(nodes)


def _blas_spline_band(native):
    from scipy.linalg.lapack import dgbtrf, dgbtrs

    # The two LAPACK calls exercise the DAXPY tails of lengths 1–3 (DGER)
    # and 1–6 (DTBSV). Include nontrivial pivots and inspect the LU as well.
    rng = np.random.default_rng(45710)
    band = np.zeros((12, 10))
    for j, column in enumerate(band):
        start, stop = max(0, j - 3), min(len(band), j + 4)
        column[6 + start - j : 6 + stop - j] = rng.uniform(-1.0, 1.0, stop - start)
    rhs = rng.uniform(-3.0, 3.0, len(band))
    lu, pivots, _ = dgbtrf(band.T, 3, 3)
    solution, _ = dgbtrs(lu, 3, 3, rhs.reshape(-1, 1), pivots)

    def rust():
        lu, solution = native.reference_spline_band(band.tolist(), rhs)
        return np.concatenate((np.asarray(lu).ravel(), solution))

    return np.concatenate((lu.T.ravel(), solution.ravel())), rust


def _scipy_ppoly(native):
    from scipy.interpolate import PPoly

    breaks = np.array([0.0, 1.0, 5.0])
    coefficients = np.array([[1.1, -9.36], [0.0, 0.65], [1.23, 2.3], [-1.0, 1.86]])
    queries = np.linspace(-0.4, 5.5, 51)
    expected = PPoly.construct_fast(coefficients, breaks)(queries)
    return expected, lambda: native.materials_ppoly_evaluate(breaks, coefficients, queries)


def _numpy_log(native):
    # NumPy's float64 log is its own SIMD loop where the platform provides one
    # and libm otherwise; the values span the magnitudes Chantler queries hit
    # (energies 1 eV..1 MeV, f'' 1e-5..10 electrons).
    x = np.concatenate((np.geomspace(1.01, 966279.33, 17), np.geomspace(1.16e-5, 10.3, 17)))
    return np.log(x), lambda: np.asarray(native.reference_numpy_log(x))


def _numpy_exp(native):
    # Same span in the exponent argument of exp(log(...)).
    x = np.log(np.concatenate((np.geomspace(1.01, 966279.33, 17), np.geomspace(1.16e-5, 10.3, 17))))
    return np.exp(x), lambda: np.asarray(native.reference_numpy_exp(x))


def _lapack_spline_tridiagonal(native):
    from scipy.linalg.lapack import dgtsv

    # Mix pivoted and unpivoted steps, including a second superdiagonal.
    rng = np.random.default_rng(82179)
    lower, diagonal, upper, rhs = (rng.uniform(-2.0, 2.0, size) for size in (11, 12, 11, 12))
    args = lower, diagonal, upper, rhs
    *_, expected, info = dgtsv(*args)
    assert info == 0
    return expected, lambda: native.reference_spline_tridiagonal(*args)


def _spline_three_probe(native, widths):
    from scipy.linalg import solve

    left, right = widths
    matrix = np.array([[1.0, 1.0, 0.0], [right, 2 * (left + right), left], [0.0, 1.0, 1.0]])
    # SciPy uses one RHS at a time in CubicSpline. Cover cancellation in
    # both the triangular solves and the (for uneven spacing) pivoted LU.
    rhs = np.random.default_rng(20314).uniform(-3.0, 3.0, (12, 3))
    expected = np.array([solve(matrix, row) for row in rhs])
    return expected, lambda: [native.reference_spline_three(widths, row) for row in rhs]


def _blas_spline_dense(native):
    return _spline_three_probe(native, (0.179, 1.234))


def _blas_spline_cholesky(native):
    return _spline_three_probe(native, (1.0, 1.0))


def _lapack_spline_givens(native):
    from scipy.linalg.lapack import dlartg

    rng = np.random.default_rng(49832)
    pairs = rng.uniform(-3.0, 3.0, (34, 2))
    pairs[:8] *= np.geomspace(1e-200, 1e200, 8)[:, None]
    return [dlartg(*pair) for pair in pairs], lambda: [
        native.reference_spline_givens(*pair) for pair in pairs
    ]


def _scipy_spline_qr(native):
    from scipy.interpolate import _dierckx

    # (3, 4) and zero pivot pairs give the same DLARTG outputs in both forms.
    packed = np.array([[3.0, 0.163, -1.931, 0.807], [4.0, 2.1, 0.23, -1.85], [0.0] * 4, [0.0] * 4])
    rhs = np.array([0.75, -1.325, 0.0, 0.0])
    offsets = np.zeros(4, dtype=np.int64)
    triangular, rotated = packed.copy(), rhs[:, None].copy()
    _dierckx.qr_reduce(triangular, offsets.copy(), 4, rotated)

    def rust():
        matrix, result = native.reference_spline_qr(packed.tolist(), offsets.tolist(), 4, rhs)
        return np.r_[np.asarray(matrix).ravel(), result]

    return np.r_[triangular.ravel(), rotated.ravel()], rust


def _scipy_spline_back(native):
    from scipy.interpolate import _dierckx

    rng = np.random.default_rng(5552)
    n = 8
    packed = rng.uniform(-1.0, 1.0, (n, 4))
    rhs = rng.uniform(-1.0, 1.0, (n, 1))
    nodes = np.linspace(0.0, 1.0, n)
    knots = np.r_[[0.0] * 4, nodes[2:-2], [1.0] * 4]
    expected, _, _ = _dierckx.fpback(packed, n, nodes, rhs, knots, 3, np.ones(n), rhs)
    return expected.ravel(), lambda: native.reference_spline_back(packed.tolist(), n, rhs.ravel())


def _scipy_bspline_evaluate(native):
    from scipy.interpolate import BSpline

    # Dyadic queries and knots isolate the coefficient accumulation from the
    # shared collocation/data-matrix basis recurrence.
    knots = np.repeat([0.0, 1.0], 4)
    coefficients = np.array([1.109, -0.934, 0.65, -1.754])
    queries = np.linspace(-0.25, 1.25, 49)
    expected = BSpline(knots, coefficients, 3)(queries)
    return expected, lambda: native.materials_bspline_evaluate(knots, coefficients, queries)


def _numpy_scalar_square(native):
    # The first width's libm square differs by one ULP from x * x on arm64.
    widths = np.r_[0.43731148616375526, np.geomspace(1e-70, 1e70, 19)]
    return [width**2 for width in widths], lambda: native.reference_numpy_scalar_square(widths)


def _scipy_peak_width(native):
    from scipy.signal import peak_widths

    # In units of the smallest subnormal, the contour height is 3 - 3 * 0.5.
    # Separate rounding gives 3 - 2 = 1. Fused rounding gives 2.
    subnormal = np.finfo(np.float64).smallest_subnormal
    spec = np.array([0.0, 3 * subnormal, 0.0])
    return peak_widths(spec, [1]), lambda: native.results_peak_width(spec, 1)


SITE_PROBES = {
    "numpy_random": _numpy_random,
    "scipy": _scipy,
    "scipy_brent": _scipy_brent,
    "ndimage_correlate": _ndimage_correlate,
    "numpy_interp": _numpy_interp,
    "blas_dot": _blas_dot,
    "blas_gemv": _blas_gemv,
    "blas_gemm": _blas_gemm,
    "numpy_complex_mul": _numpy_complex_mul,
    "numpy_complex_abs": _numpy_complex_abs,
    "numpy_complex_rhs_elision": _numpy_complex_rhs_elision,
    "numpy_signed_zero": _numpy_signed_zero,
    "numba_fastmath": _numba_fastmath,
    "scipy_fitpack": _scipy_fitpack,
    "numpy_log": _numpy_log,
    "numpy_exp": _numpy_exp,
    "scipy_spline_collocation": _scipy_spline_collocation,
    "blas_spline_band": _blas_spline_band,
    "scipy_ppoly": _scipy_ppoly,
    "lapack_spline_tridiagonal": _lapack_spline_tridiagonal,
    "blas_spline_dense": _blas_spline_dense,
    "blas_spline_cholesky": _blas_spline_cholesky,
    "lapack_spline_givens": _lapack_spline_givens,
    "scipy_spline_qr": _scipy_spline_qr,
    "scipy_spline_back": _scipy_spline_back,
    "scipy_bspline_evaluate": _scipy_bspline_evaluate,
    "numpy_scalar_square": _numpy_scalar_square,
    "scipy_peak_width": _scipy_peak_width,
    "numpy_complex_div": _numpy_complex_div,
    "numpy_complex_exp": _numpy_complex_exp,
    "numpy_complex_expm1": _numpy_complex_expm1,
}


def _bits(value):
    return np.asarray(value).tobytes()


def _matching_rounding(native, probe, mask, bit):
    try:
        expected, rust = probe(native)
    except ImportError:
        return None
    expected = _bits(expected)
    native.reference_set_mask(mask | bit)
    fused = _bits(rust())
    native.reference_set_mask(mask & ~bit)
    plain = _bits(rust())
    if fused == plain:
        return None
    if expected == fused:
        return True
    if expected == plain:
        return False
    return None


def _calibrate(names):
    """Probe the sites in ``names`` and return the reproducible ones."""
    try:
        native = import_module("pyrite._native")
    except ImportError:
        return frozenset()

    initial = mask = native.reference_mask()
    verified = set()
    try:
        for name, bit in native.reference_sites():
            if name not in names:
                continue
            use_fused = _matching_rounding(native, SITE_PROBES[name], mask, bit)
            if use_fused is not None:
                mask = mask | bit if use_fused else mask & ~bit
                verified.add(name)
    except BaseException:
        native.reference_set_mask(initial)
        raise
    native.reference_set_mask(mask)
    return frozenset(verified)


def calibrate(*sites):
    """Install the reference rounding of ``sites`` and return the reproducible sites.

    Each site is probed at most once per process, on first request. No names
    means every site. Probing only what a call site needs keeps the imports a
    probe brings (SciPy, Numba) out of processes that never reach its site:
    building a scene must not import Numba. The result lists the reproducible
    sites among all those probed so far.
    """
    global _checked, _verified
    wanted = frozenset(sites or SITE_PROBES)
    if _verified is None or not wanted <= _checked:
        with _LOCK:
            if _verified is None:
                _verified, _checked = frozenset(), frozenset()
            missing = wanted - _checked
            if missing:
                _verified = _verified | _calibrate(missing)
                _checked = _checked | missing
    return _verified
