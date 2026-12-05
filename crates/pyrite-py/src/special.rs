//! Bindings for the SciPy-compatible sampling primitives.

use numpy::ndarray::ArrayD;
use numpy::{
    Complex64, IntoPyArray, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyFloat};

use pyrite_special::cephes;
use pyrite_special::faddeeva;
use pyrite_special::roots::{self, BrentqError, DEFAULT_MAXITER, DEFAULT_RTOL, DEFAULT_XTOL};
use pyrite_special::sici;
use pyrite_special::{airy, bessel, polynomials, voigt};

use crate::common::{contiguous, flat, matrix};
use crate::rng::{copy_slice, float_output_len};

fn map_array<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    f: fn(f64) -> f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if !x.is_c_contiguous() {
        return Err(PyValueError::new_err("x must be a C-contiguous array"));
    }
    let shape = x.shape().to_vec();
    let values = x
        .as_slice()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let mut values = copy_slice(values)?;
    let out = py.detach(move || {
        for value in &mut values {
            *value = f(*value);
        }
        values
    });
    Ok(ArrayD::from_shape_vec(shape, out)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

/// Standard-normal cumulative distribution function.
#[pyfunction]
fn special_ndtr<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, cephes::ndtr)
}

/// Standard-normal quantile function.
#[pyfunction]
fn special_ndtri<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, cephes::ndtri)
}

/// Error function.
#[pyfunction]
fn special_erf<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, cephes::erf)
}

/// Complementary error function.
#[pyfunction]
fn special_erfc<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, cephes::erfc)
}

/// A `(si, ci)` pair of float64 arrays of one shape.
type SiciArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Sine and cosine integrals (`scipy.special.sici`).
///
/// Returns `(si, ci)`, each a new C-contiguous float64 array of `x`'s shape.
#[pyfunction]
fn special_sici<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<SiciArrays<'py>> {
    if !x.is_c_contiguous() {
        return Err(PyValueError::new_err("x must be a C-contiguous array"));
    }
    let shape = x.shape().to_vec();
    let values = x
        .as_slice()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let mut si = copy_slice(values)?;
    let mut ci = copy_slice(values)?;
    let (si, ci) = py.detach(move || {
        for (si_value, ci_value) in si.iter_mut().zip(ci.iter_mut()) {
            let (si_out, ci_out) = sici::sici(*si_value);
            *si_value = si_out;
            *ci_value = ci_out;
        }
        (si, ci)
    });
    let si = ArrayD::from_shape_vec(shape.clone(), si)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py);
    let ci = ArrayD::from_shape_vec(shape, ci)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py);
    Ok((si, ci))
}

/// Solve a bracketed polynomial given coefficients in descending degree order.
#[pyfunction]
#[pyo3(signature = (coefficients, a, b, xtol = DEFAULT_XTOL, rtol = DEFAULT_RTOL, maxiter = DEFAULT_MAXITER as i32))]
fn special_brentq_bracketed(
    py: Python<'_>,
    coefficients: PyReadonlyArray1<'_, f64>,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: i32,
) -> PyResult<(f64, usize, usize, bool)> {
    let coefficients = copy_slice(contiguous("coefficients", &coefficients)?)?;
    let maxiter =
        usize::try_from(maxiter).map_err(|_| PyValueError::new_err("maxiter must be >= 0"))?;
    let result = py.detach(move || {
        roots::brentq(
            |x| coefficients.iter().fold(0.0, |value, &c| value * x + c),
            a,
            b,
            xtol,
            rtol,
            maxiter,
        )
    });
    let result = result.map_err(|err| {
        PyValueError::new_err(match err {
            BrentqError::AbsoluteTolerance => format!("xtol too small ({xtol} <= 0)"),
            BrentqError::RelativeTolerance => format!("rtol too small ({rtol} < {DEFAULT_RTOL})"),
            BrentqError::InvalidBracket => "f(a) and f(b) must have different signs".into(),
            BrentqError::NanValue(x) => {
                format!("The function value at x={x} is NaN; solver cannot continue.")
            }
        })
    })?;
    Ok((
        result.root,
        result.iterations,
        result.function_calls,
        result.converged,
    ))
}

/// Counter-addressed standard normals with shape `(n_electrons, n_draws)`.
#[pyfunction]
#[pyo3(signature = (root, n_electrons, n_draws, *, start = 0))]
fn special_counter_normals(
    py: Python<'_>,
    root: u64,
    n_electrons: isize,
    n_draws: isize,
    start: i128,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    if n_electrons < 0 || start < 0 {
        return Err(PyValueError::new_err(
            "special_counter_normals needs a non-negative start and count",
        ));
    }
    let start =
        u64::try_from(start).map_err(|_| PyOverflowError::new_err("start exceeds uint64"))?;
    let n_electrons = n_electrons as usize;
    let n_draws = n_draws.max(0) as usize;
    float_output_len(n_electrons, n_draws)?;
    let values = py
        .detach(|| pyrite_special::try_counter_normals(root, n_electrons, n_draws, start))
        .map_err(|err| PyMemoryError::new_err(err.to_string()))?;
    matrix(py, n_electrons, n_draws, values)
}

/// Faddeeva function `w(z) = exp(-z^2) erfc(-i z)` (`scipy.special.wofz`).
///
/// `z` is a complex scalar or a C-contiguous complex128 array of any shape;
/// the result has the same shape (a scalar in, a scalar out).
#[pyfunction]
fn special_wofz<'py>(py: Python<'py>, z: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(array) = z.cast::<PyUntypedArray>() {
        let complex_dtype = dtype::<Complex64>(py);
        if array.dtype().num() != complex_dtype.num() {
            return Err(PyValueError::new_err("z must be a complex128 array"));
        }
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err("z must be a C-contiguous array"));
        }
        let normalized;
        let array = if let Ok(array) = z.cast::<PyArrayDyn<Complex64>>()
            && array.is_aligned()
        {
            array
        } else {
            // Convert byte-swapped or unaligned storage before borrowing it.
            normalized = py
                .import("numpy")?
                .getattr("require")?
                .call1((z, complex_dtype, "A"))?;
            normalized.cast::<PyArrayDyn<Complex64>>()?
        };
        let array = array
            .try_readonly()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let shape = array.shape().to_vec();
        let mut values = copy_slice(flat("z", &array)?)?;
        let out = py.detach(move || {
            for value in &mut values {
                let (re, im) = faddeeva::wofz(value.re, value.im);
                *value = Complex64::new(re, im);
            }
            values
        });
        let array = ArrayD::from_shape_vec(shape, out)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        return Ok(array.into_pyarray(py).into_any());
    }
    let c = z
        .cast::<PyComplex>()
        .map_err(|_| PyValueError::new_err("z must be a complex scalar or complex128 array"))?;
    let (re, im) = faddeeva::wofz(c.real(), c.imag());
    Ok(PyComplex::from_doubles(py, re, im).into_any())
}

/// One broadcast argument of a special-function binding: a float64 scalar or
/// an owned copy of a C-contiguous float64 array.
struct BroadcastArg {
    shape: Vec<usize>,
    strides: Vec<usize>,
    scalar: Option<f64>,
    data: Vec<f64>,
}

/// Parse `obj` as a float64 scalar or a C-contiguous float64 array, copying
/// array data while the GIL is held. Anything else is a `ValueError` naming
/// the argument.
fn parse_broadcast_arg<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<BroadcastArg> {
    if let Ok(array) = obj.cast::<PyUntypedArray>() {
        let float_dtype = dtype::<f64>(py);
        if array.dtype().num() != float_dtype.num() {
            return Err(PyValueError::new_err(format!(
                "{name} must be a float64 array"
            )));
        }
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "{name} must be a C-contiguous array"
            )));
        }
        let shape = array.shape().to_vec();
        let normalized;
        let array = if let Ok(array) = obj.cast::<PyArrayDyn<f64>>()
            && array.is_aligned()
        {
            array
        } else {
            // Convert byte-swapped or unaligned storage before borrowing it.
            normalized = py
                .import("numpy")?
                .getattr("require")?
                .call1((obj, float_dtype, "A"))?;
            normalized.cast::<PyArrayDyn<f64>>()?
        };
        let readonly = array
            .try_readonly()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let data = copy_slice(flat(name, &readonly)?)?;
        return Ok(BroadcastArg {
            shape,
            strides: Vec::new(),
            scalar: None,
            data,
        });
    }
    if let Ok(value) = obj.extract::<f64>() {
        return Ok(BroadcastArg {
            shape: Vec::new(),
            strides: Vec::new(),
            scalar: Some(value),
            data: Vec::new(),
        });
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a float64 scalar or a C-contiguous float64 array"
    )))
}

/// `ValueError` naming `name` unless every value is a finite integer order
/// within the core's [`bessel::MAX_ORDER`].
fn check_orders(name: &str, arg: &BroadcastArg) -> PyResult<()> {
    let check = |value: f64| {
        if !value.is_finite() || value.round() != value || value.abs() > bessel::MAX_ORDER {
            return Err(PyValueError::new_err(format!(
                "{name} must contain finite integer orders with |v| <= {}",
                bessel::MAX_ORDER
            )));
        }
        Ok(())
    };
    if let Some(value) = arg.scalar {
        check(value)?;
    }
    for &value in &arg.data {
        check(value)?;
    }
    Ok(())
}

/// `ValueError` naming `name` unless every value is a finite integer degree
/// within the core's [`polynomials::MAX_DEGREE`].
fn check_degrees(name: &str, arg: &BroadcastArg) -> PyResult<()> {
    let check = |value: f64| {
        if !value.is_finite()
            || value.round() != value
            || value < 0.0
            || value > polynomials::MAX_DEGREE
        {
            return Err(PyValueError::new_err(format!(
                "{name} must contain finite integer degrees in [0, {}]",
                polynomials::MAX_DEGREE
            )));
        }
        Ok(())
    };
    if let Some(value) = arg.scalar {
        check(value)?;
    }
    for &value in &arg.data {
        check(value)?;
    }
    Ok(())
}

/// `ValueError` naming `name` unless every value is finite and non-negative.
fn check_widths(name: &str, arg: &BroadcastArg) -> PyResult<()> {
    let check = |value: f64| {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(format!(
                "{name} must contain finite non-negative widths"
            )));
        }
        Ok(())
    };
    if let Some(value) = arg.scalar {
        check(value)?;
    }
    for &value in &arg.data {
        check(value)?;
    }
    Ok(())
}

/// Broadcast the arguments like NumPy, evaluate `f` elementwise with the GIL
/// released, and return a Python float when every argument was scalar, else a
/// float64 array of the broadcast shape.
fn broadcast_eval(
    py: Python<'_>,
    mut args: Vec<BroadcastArg>,
    f: impl Fn(&[f64]) -> f64 + Send,
) -> PyResult<Bound<'_, PyAny>> {
    let ndim = args.iter().map(|a| a.shape.len()).max().unwrap_or(0);
    let mut out_shape = vec![1usize; ndim];
    for arg in &args {
        for (i, &d) in arg.shape.iter().enumerate() {
            let axis = ndim - arg.shape.len() + i;
            if d == 1 {
                continue;
            }
            if out_shape[axis] == 1 {
                out_shape[axis] = d;
            } else if out_shape[axis] != d {
                return Err(PyValueError::new_err(
                    "operands could not be broadcast together with the given shapes",
                ));
            }
        }
    }
    for arg in &mut args {
        let mut acc = 1usize;
        arg.strides = vec![0usize; ndim];
        for i in (0..arg.shape.len()).rev() {
            let axis = ndim - arg.shape.len() + i;
            arg.strides[axis] = if arg.shape[i] == 1 { 0 } else { acc };
            acc = acc.saturating_mul(arg.shape[i]);
        }
    }
    let n = out_shape
        .iter()
        .try_fold(1usize, |size, &d| size.checked_mul(d))
        .ok_or_else(|| PyMemoryError::new_err("the broadcast shape is too large"))?;
    let all_scalar = args.iter().all(|a| a.scalar.is_some());
    let strides: Vec<Vec<usize>> = args.iter().map(|a| a.strides.clone()).collect();
    let scalars: Vec<Option<f64>> = args.iter().map(|a| a.scalar).collect();
    let datas: Vec<Vec<f64>> = args.iter().map(|a| a.data.clone()).collect();
    let shape = out_shape.clone();
    // Reserve before releasing the GIL, so an allocation failure is a
    // MemoryError rather than a panic.
    let mut reserved = Vec::new();
    reserved
        .try_reserve_exact(n)
        .map_err(|_| PyMemoryError::new_err("the special-function output is too large"))?;
    let out = py.detach(move || {
        let mut out = reserved;
        let mut idx = vec![0usize; ndim];
        for i in 0..n {
            let mut rem = i;
            for axis in (0..ndim).rev() {
                idx[axis] = rem % shape[axis];
                rem /= shape[axis];
            }
            let mut vals = [0.0f64; 3];
            for slot in 0..datas.len() {
                vals[slot] = match scalars[slot] {
                    Some(v) => v,
                    None => {
                        let mut offset = 0;
                        for axis in 0..ndim {
                            offset += idx[axis] * strides[slot][axis];
                        }
                        datas[slot][offset]
                    }
                };
            }
            out.push(f(&vals[..datas.len()]));
        }
        out
    });
    if all_scalar {
        return Ok(PyFloat::new(py, out[0]).into_any());
    }
    let array = ArrayD::from_shape_vec(out_shape, out)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py).into_any())
}

/// Bessel function `J_0(x)` (`scipy.special.j0`); scalar or array `x`.
#[pyfunction]
fn special_j0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let arg = parse_broadcast_arg(py, x, "x")?;
    broadcast_eval(py, vec![arg], |v| bessel::j0(v[0]))
}

/// Bessel function `J_v(x)` for integer orders `v` (`scipy.special.jv`
/// restricted to integral `v`); `v` and `x` broadcast like NumPy.
#[pyfunction]
fn special_jv<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let v_arg = parse_broadcast_arg(py, v, "v")?;
    let x_arg = parse_broadcast_arg(py, x, "x")?;
    check_orders("v", &v_arg)?;
    broadcast_eval(py, vec![v_arg, x_arg], |a| bessel::jv(a[0], a[1]))
}

/// Exponentially scaled `I_v(x) e^{-|x|}` for integer orders `v`
/// (`scipy.special.ive` restricted to integral `v`); `v` and `x` broadcast.
#[pyfunction]
fn special_ive<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let v_arg = parse_broadcast_arg(py, v, "v")?;
    let x_arg = parse_broadcast_arg(py, x, "x")?;
    check_orders("v", &v_arg)?;
    broadcast_eval(py, vec![v_arg, x_arg], |a| bessel::ive(a[0], a[1]))
}

/// Physicists' Hermite polynomial `H_n(x)` (`scipy.special.eval_hermite`);
/// integer degree `n` and `x` broadcast.
#[pyfunction]
fn special_eval_hermite<'py>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let n_arg = parse_broadcast_arg(py, n, "n")?;
    let x_arg = parse_broadcast_arg(py, x, "x")?;
    check_degrees("n", &n_arg)?;
    broadcast_eval(py, vec![n_arg, x_arg], |a| {
        polynomials::eval_hermite(a[0], a[1])
    })
}

/// Generalized Laguerre polynomial `L_n^alpha(x)`
/// (`scipy.special.eval_genlaguerre`); `n`, `alpha` and `x` broadcast.
#[pyfunction]
fn special_eval_genlaguerre<'py>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    alpha: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let n_arg = parse_broadcast_arg(py, n, "n")?;
    let alpha_arg = parse_broadcast_arg(py, alpha, "alpha")?;
    let x_arg = parse_broadcast_arg(py, x, "x")?;
    check_degrees("n", &n_arg)?;
    broadcast_eval(py, vec![n_arg, alpha_arg, x_arg], |a| {
        polynomials::eval_genlaguerre(a[0], a[1], a[2])
    })
}

/// Airy function `Ai(x)` (the first output of `scipy.special.airy`, the only
/// one the channeling entry-state code reads); scalar or array `x`.
#[pyfunction]
fn special_airy_ai<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let arg = parse_broadcast_arg(py, x, "x")?;
    broadcast_eval(py, vec![arg], |v| airy::airy_ai(v[0]))
}

/// Voigt profile (`scipy.special.voigt_profile`); `x`, `sigma` and `gamma`
/// broadcast, with non-negative finite widths.
#[pyfunction]
fn special_voigt_profile<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    gamma: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let x_arg = parse_broadcast_arg(py, x, "x")?;
    let sigma_arg = parse_broadcast_arg(py, sigma, "sigma")?;
    let gamma_arg = parse_broadcast_arg(py, gamma, "gamma")?;
    check_widths("sigma", &sigma_arg)?;
    check_widths("gamma", &gamma_arg)?;
    broadcast_eval(py, vec![x_arg, sigma_arg, gamma_arg], |a| {
        voigt::voigt_profile(a[0], a[1], a[2])
    })
}

/// Register the special-function and sampling bindings.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(special_ndtr, m)?)?;
    m.add_function(wrap_pyfunction!(special_ndtri, m)?)?;
    m.add_function(wrap_pyfunction!(special_erf, m)?)?;
    m.add_function(wrap_pyfunction!(special_erfc, m)?)?;
    m.add_function(wrap_pyfunction!(special_sici, m)?)?;
    m.add_function(wrap_pyfunction!(special_wofz, m)?)?;
    m.add_function(wrap_pyfunction!(special_brentq_bracketed, m)?)?;
    m.add_function(wrap_pyfunction!(special_counter_normals, m)?)?;
    m.add_function(wrap_pyfunction!(special_j0, m)?)?;
    m.add_function(wrap_pyfunction!(special_jv, m)?)?;
    m.add_function(wrap_pyfunction!(special_ive, m)?)?;
    m.add_function(wrap_pyfunction!(special_eval_hermite, m)?)?;
    m.add_function(wrap_pyfunction!(special_eval_genlaguerre, m)?)?;
    m.add_function(wrap_pyfunction!(special_airy_ai, m)?)?;
    m.add_function(wrap_pyfunction!(special_voigt_profile, m)?)?;
    m.add_function(wrap_pyfunction!(special_spence, m)?)?;
    m.add_function(wrap_pyfunction!(special_minimize_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(special_brentq, m)?)?;
    m.add_function(wrap_pyfunction!(special_k0, m)?)?;
    m.add_function(wrap_pyfunction!(special_k1, m)?)?;
    m.add_function(wrap_pyfunction!(special_t_ppf, m)?)?;
    Ok(())
}

/// Real Spence's integral (dilogarithm).
#[pyfunction]
fn special_spence<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, pyrite_special::spence::spence)
}

/// Bounded Brent minimization with a Python objective. Returns
/// `(x, fun, nit, nfev, status)` with SciPy's status codes.
#[pyfunction]
#[pyo3(signature = (objective, a, b, xatol = 1e-5, maxiter = 500))]
fn special_minimize_bounded(
    objective: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    xatol: f64,
    maxiter: usize,
) -> PyResult<(f64, f64, usize, usize, u8)> {
    use pyrite_special::minimize::{BoundedError, BoundedStatus, minimize_bounded};

    let float64 = objective.py().import("numpy")?.getattr("float64")?;
    let result = minimize_bounded(
        |x| {
            // SciPy's golden ratio promotes even Python-float bounds to NumPy scalars.
            let point = float64.call1((x,))?;
            objective.call1((point,))?.extract()
        },
        a,
        b,
        xatol,
        maxiter,
    )
    .map_err(|err| match err {
        BoundedError::NonFiniteBounds => {
            PyValueError::new_err("Optimization bounds must be finite scalars.")
        }
        BoundedError::ReversedBounds => {
            PyValueError::new_err("The lower bound exceeds the upper bound.")
        }
        BoundedError::Objective(err) => err,
    })?;
    let status = match result.status {
        BoundedStatus::Converged => 0,
        BoundedStatus::MaxEvaluations => 1,
        BoundedStatus::Nan => 2,
    };
    Ok((
        result.x,
        result.fun,
        result.evaluations,
        result.evaluations,
        status,
    ))
}

fn brentq_iteration_limit(value: &Bound<'_, PyAny>) -> PyResult<i32> {
    value.extract::<i32>().map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(value.py()) {
            PyRuntimeError::new_err("Unable to parse arguments")
        } else {
            err
        }
    })
}

/// Brent's bracketed root solver with a Python objective and SciPy's tolerances.
#[pyfunction]
#[pyo3(signature = (objective, a, b, *, xtol = DEFAULT_XTOL, rtol = DEFAULT_RTOL, maxiter = DEFAULT_MAXITER as i32))]
fn special_brentq(
    objective: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    #[pyo3(from_py_with = brentq_iteration_limit)] maxiter: i32,
) -> PyResult<f64> {
    let py = objective.py();
    let format_g = |x| {
        PyFloat::new(py, x)
            .call_method1("__format__", ("g",))?
            .extract::<String>()
    };
    // SciPy checks the tolerances before checking for a negative iteration limit.
    if xtol <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "xtol too small ({} <= 0)",
            format_g(xtol)?
        )));
    }
    if rtol < DEFAULT_RTOL {
        return Err(PyValueError::new_err(format!(
            "rtol too small ({} < {})",
            format_g(rtol)?,
            format_g(DEFAULT_RTOL)?
        )));
    }
    let maxiter =
        usize::try_from(maxiter).map_err(|_| PyValueError::new_err("maxiter must be >= 0"))?;
    let mut callback_error = None;
    let mut function_calls = 0;
    let result = roots::brentq(
        |x| {
            function_calls += 1;
            match objective.call1((x,)).and_then(|y| y.extract::<f64>()) {
                Ok(y) => y,
                Err(err) => {
                    // A NaN stops the core immediately, before another callback.
                    callback_error = Some(err);
                    f64::NAN
                }
            }
        },
        a,
        b,
        xtol,
        rtol,
        maxiter,
    );
    if let Some(err) = callback_error {
        return Err(err);
    }
    match result {
        Ok(result) if result.converged => Ok(result.root),
        Ok(result) => Err(PyRuntimeError::new_err(format!(
            "Failed to converge after {} iterations.",
            result.iterations
        ))),
        Err(BrentqError::NanValue(x)) => {
            let point = PyFloat::new(py, x);
            let err = PyValueError::new_err(format!(
                "The function value at x={} is NaN; solver cannot continue.",
                point.str()?
            ));
            err.value(py).setattr("_x", point)?;
            err.value(py).setattr("_function_calls", function_calls)?;
            Err(err)
        }
        Err(BrentqError::InvalidBracket) => Err(PyValueError::new_err(
            "f(a) and f(b) must have different signs",
        )),
        Err(BrentqError::AbsoluteTolerance) => Err(PyValueError::new_err("xtol must be positive")),
        Err(BrentqError::RelativeTolerance) => {
            Err(PyValueError::new_err("rtol must be at least 4 * eps"))
        }
    }
}

/// Modified Bessel function of the second kind of order zero.
#[pyfunction]
fn special_k0<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, pyrite_special::modified_bessel::k0)
}

/// Modified Bessel function of the second kind of order one.
#[pyfunction]
fn special_k1<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    map_array(py, x, pyrite_special::modified_bessel::k1)
}

/// Student-t quantile function for integer degrees of freedom `df` in
/// `[1, 1000]` (`scipy.stats.t.ppf` restricted to integral `df`).
#[pyfunction]
fn special_t_ppf(p: f64, df: &Bound<'_, PyAny>) -> PyResult<f64> {
    let df = df
        .extract::<i64>()
        .map_err(|_| PyValueError::new_err("df must be an integer in [1, 1000]"))?;
    let df = u64::try_from(df)
        .map_err(|_| PyValueError::new_err("df must be an integer in [1, 1000]"))?;
    pyrite_special::student_t::t_ppf(p, df).map_err(PyValueError::new_err)
}
