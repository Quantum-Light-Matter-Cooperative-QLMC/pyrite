//! Bindings of the CPU coherent-X-ray (CXR) scoring kernels
//! (`montecarlo/spectrum/cxr/_vector_sin.py`, `_bin_mean_jit.py`,
//! `_cpu_reduce.py`, `montecarlo/spectrum/_population_tail.py`).
//!
//! One function per Numba kernel, named `spectrum_` plus the Numba name
//! without its leading underscore. Arrays must be C-contiguous with the
//! expected dtype, else a `ValueError` naming the argument. Kernels that write
//! into an input array in place (`out`) compute into an owned buffer with the
//! GIL released and write it back into the caller's array while holding the
//! GIL; inputs are copied into owned buffers before `py.detach`, so no slice
//! into a Python-owned buffer is held while detached.
//!
//! The single-pass line-interp bindings (`spectrum_line_bracket`,
//! `spectrum_interp_index`, `spectrum_line_gather`, `spectrum_interp_gather1d`)
//! and the windowed reducers (`spectrum_sincsq_window_reduce`,
//! `spectrum_sincsq_window_reduce_fast`, `spectrum_grouped_window_reduce`)
//! instead borrow their C-contiguous real inputs and update `out` in place
//! while HOLDING the GIL (no `py.detach`):
//! rayon workers never touch Python objects, and no Python thread can run
//! during the call, so no borrowed input can be mutated mid-call. The window
//! reducers do this because their inputs are large per call (a copy of every
//! line array dominated the call time on the audit workloads); the Numba
//! twins they replace read and write the caller's arrays in place as well.

use numpy::{
    Complex64, Element, IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use pyrite_spectrum::cpu_reduce::C64;
use pyrite_spectrum::{
    SpectrumError, bin_mean, cpu_reduce, fourier_host, line_interp, node_window, population_tail,
    vector_sin,
};

/// A C-contiguous 1-D array as a slice, or a `ValueError` naming the argument.
///
/// The explicit `is_c_contiguous()` check matters: rust-numpy's `as_slice()`
/// also accepts non-contiguous layouts it can straddle, so it is checked first.
fn slice1<'a, T: Element>(name: &str, array: &'a PyReadonlyArray1<'a, T>) -> PyResult<&'a [T]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 1-D array")))
}

/// A C-contiguous 2-D array as a row-major slice, or a `ValueError` naming it.
///
/// `as_slice()` would also accept Fortran-order arrays and read columns as
/// rows, so `is_c_contiguous()` is checked first.
fn slice2<'a, T: Element>(name: &str, array: &'a PyReadonlyArray2<'a, T>) -> PyResult<&'a [T]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 2-D array")))
}

/// `ValueError` when a 1-D array does not have the expected length.
fn check_len<T: Element>(
    name: &str,
    array: &PyReadonlyArray1<'_, T>,
    expected: usize,
    first: &str,
) -> PyResult<()> {
    let len = array.len();
    if len != expected {
        return Err(PyValueError::new_err(format!(
            "{name} has length {len}, but {first} has length {expected}"
        )));
    }
    Ok(())
}

/// `ValueError` when a 2-D array does not have the expected shape.
fn check_shape2<T: Element>(
    name: &str,
    array: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> PyResult<()> {
    let shape = array.shape();
    if shape != [rows, cols] {
        return Err(PyValueError::new_err(format!(
            "{name} must be a ({rows}, {cols}) array, got ({}, {})",
            shape[0], shape[1]
        )));
    }
    Ok(())
}

/// Map the kernel error to the binding's `ValueError`.
fn spectrum_err(err: SpectrumError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// The initial contents of an in-place `out` array, or a `ValueError`.
fn out_contents1(out: &mut PyReadwriteArray1<'_, f64>) -> PyResult<Vec<f64>> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "out must be a C-contiguous 1-D float64 array",
        ));
    }
    Ok(out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be a C-contiguous 1-D float64 array"))?
        .to_vec())
}

/// The initial contents of an in-place 2-D `out` array, or a `ValueError` naming it.
fn out_contents2(name: &str, out: &mut PyReadwriteArray2<'_, f64>) -> PyResult<Vec<f64>> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D float64 array"
        )));
    }
    Ok(out
        .as_slice_mut()
        .map_err(|_| {
            PyValueError::new_err(format!("{name} must be a C-contiguous 2-D float64 array"))
        })?
        .to_vec())
}

/// Write the computed buffer back into the caller's 1-D `out` while holding the GIL.
fn write_back1(out: &mut PyReadwriteArray1<'_, f64>, values: &[f64]) -> PyResult<()> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "out must be a C-contiguous 1-D float64 array",
        ));
    }
    let dst = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be a C-contiguous 1-D float64 array"))?;
    dst.copy_from_slice(values);
    Ok(())
}

/// Write the computed buffer back into the caller's 2-D `out` while holding the GIL.
fn write_back2(name: &str, out: &mut PyReadwriteArray2<'_, f64>, values: &[f64]) -> PyResult<()> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D float64 array"
        )));
    }
    let dst = out.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous 2-D float64 array"))
    })?;
    dst.copy_from_slice(values);
    Ok(())
}

/// A mutable C-contiguous 2-D array as a row-major slice, or a `ValueError`
/// naming the argument. Used by the grouped window reducer, which updates
/// `out` in place while holding the GIL (no copy in, no write-back).
fn slice_mut2<'a, 'py>(
    name: &str,
    array: &'a mut PyReadwriteArray2<'py, f64>,
) -> PyResult<&'a mut [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D float64 array"
        )));
    }
    array.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous 2-D float64 array"))
    })
}

/// A mutable C-contiguous 3-D array as a row-major slice, or a `ValueError`
/// naming the argument. Used by the window reducers, which update `out` in
/// place while holding the GIL (no copy in, no write-back).
fn slice_mut3<'a, 'py>(
    name: &str,
    array: &'a mut PyReadwriteArray3<'py, f64>,
) -> PyResult<&'a mut [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3-D float64 array"
        )));
    }
    array.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous 3-D float64 array"))
    })
}

/// The initial contents of an in-place 1-D complex `out` array as `C64`, or a `ValueError` naming it.
fn complex_out_contents1(
    name: &str,
    out: &mut PyReadwriteArray1<'_, Complex64>,
) -> PyResult<Vec<C64>> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D complex128 array"
        )));
    }
    Ok(to_c64(out.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D complex128 array"
        ))
    })?))
}

/// Write the computed `C64` buffer back into the caller's 1-D complex `out` while holding the GIL.
fn complex_write_back1(
    name: &str,
    out: &mut PyReadwriteArray1<'_, Complex64>,
    values: &[C64],
) -> PyResult<()> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D complex128 array"
        )));
    }
    let dst = out.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D complex128 array"
        ))
    })?;
    for (slot, value) in dst.iter_mut().zip(values) {
        *slot = Complex64::new(value.re, value.im);
    }
    Ok(())
}

/// The initial contents of an in-place 2-D complex `out` array as `C64`, or a `ValueError` naming it.
fn complex_out_contents2(
    name: &str,
    out: &mut PyReadwriteArray2<'_, Complex64>,
) -> PyResult<Vec<C64>> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D complex128 array"
        )));
    }
    Ok(to_c64(out.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D complex128 array"
        ))
    })?))
}

/// Write the computed `C64` buffer back into the caller's 2-D complex `out` while holding the GIL.
fn complex_write_back2(
    name: &str,
    out: &mut PyReadwriteArray2<'_, Complex64>,
    values: &[C64],
) -> PyResult<()> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D complex128 array"
        )));
    }
    let dst = out.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D complex128 array"
        ))
    })?;
    for (slot, value) in dst.iter_mut().zip(values) {
        *slot = Complex64::new(value.re, value.im);
    }
    Ok(())
}

/// Copy a complex slice into the kernel's `C64` representation.
fn to_c64(slice: &[Complex64]) -> Vec<C64> {
    slice.iter().map(|c| C64 { re: c.re, im: c.im }).collect()
}

/// Map a node-window kernel error to the binding's `ValueError`.
fn node_window_err(err: node_window::NodeWindowError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// Map a host-Fourier kernel error to the binding's `ValueError`.
fn fourier_host_err(err: fourier_host::FourierHostError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// The `threads` keyword of a parallel binding as `usize`, or a `ValueError`.
///
/// `threads=1` runs the kernel inline without a rayon pool; larger values run
/// on the shared pool of that size (`pyrite_spectrum::parallel`).
fn threads_arg(threads: i64) -> PyResult<usize> {
    usize::try_from(threads)
        .map_err(|_| PyValueError::new_err("threads must be a non-negative integer"))
}

/// `cxr/_vector_sin.py::vector_sin`: `sin(x)` for `|x| < VECTOR_SIN_LIMIT`.
#[pyfunction]
fn spectrum_vector_sin(x: f64) -> f64 {
    vector_sin::vector_sin(x)
}

/// `cxr/_vector_sin.py::sinc2_fast`: `(sin(y) / y)**2` for `0 < |y| < VECTOR_SIN_LIMIT`.
#[pyfunction]
fn spectrum_sinc2_fast(y: f64) -> f64 {
    vector_sin::sinc2_fast(y)
}

/// `cxr/_bin_mean_jit.py::_horner`: `coefficients[0]` folded with `value * z + coefficient`.
#[pyfunction]
fn spectrum_horner(z: f64, coefficients: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let coefficients = slice1("coefficients", &coefficients)?;
    if coefficients.is_empty() {
        return Err(PyValueError::new_err(
            "coefficients must hold at least one value",
        ));
    }
    Ok(bin_mean::horner(z, coefficients))
}

/// `cxr/_bin_mean_jit.py::_si_rational_complement`: `Si(t) - pi/2` on `4 < t < 48`.
#[pyfunction]
fn spectrum_si_rational_complement(t: f64) -> f64 {
    bin_mean::si_rational_complement(t)
}

/// `cxr/_bin_mean_jit.py::_si_minus_half_pi`: `Si(t) - pi/2` for `t >= 0`.
#[pyfunction]
fn spectrum_si_minus_half_pi(t: f64) -> f64 {
    bin_mean::si_minus_half_pi(t)
}

/// `cxr/_bin_mean_jit.py::_sincsq_tail`: `R(x) = F(x) - s(x)/2`.
#[pyfunction]
fn spectrum_sincsq_tail(x: f64) -> f64 {
    bin_mean::sincsq_tail(x)
}

/// `cxr/_bin_mean_jit.py::_near_far_bins`: `out[k] += sum_j w_j mean_k(line j)`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_near_far_bins")]
#[pyo3(signature = (e, a, w, e_head, e_carry, scale32, edges, head, carry, inv_width, limit, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn near_far_bins(
    py: Python<'_>,
    e: PyReadonlyArray1<'_, f64>,
    a: PyReadonlyArray1<'_, f64>,
    w: PyReadonlyArray1<'_, f64>,
    e_head: PyReadonlyArray1<'_, f32>,
    e_carry: PyReadonlyArray1<'_, f32>,
    scale32: PyReadonlyArray1<'_, f32>,
    edges: PyReadonlyArray1<'_, f64>,
    head: PyReadonlyArray1<'_, f32>,
    carry: PyReadonlyArray1<'_, f32>,
    inv_width: PyReadonlyArray1<'_, f64>,
    limit: f64,
    mut out: PyReadwriteArray1<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let n = e.len();
    check_len("a", &a, n, "E")?;
    check_len("w", &w, n, "E")?;
    check_len("e_head", &e_head, n, "E")?;
    check_len("e_carry", &e_carry, n, "E")?;
    check_len("scale32", &scale32, n, "E")?;
    let n_edges = edges.len();
    if n_edges == 0 {
        return Err(PyValueError::new_err("edges must hold at least one edge"));
    }
    check_len("head", &head, n_edges, "edges")?;
    check_len("carry", &carry, n_edges, "edges")?;
    let n_bins = n_edges - 1;
    check_len("inv_width", &inv_width, n_bins, "edges")?;
    if out.len() != n_bins {
        return Err(PyValueError::new_err(format!(
            "out has length {}, but edges has {n_edges} edges",
            out.len()
        )));
    }
    // Copy every input into owned buffers before releasing the GIL.
    let (e, a, w) = (
        slice1("E", &e)?.to_vec(),
        slice1("a", &a)?.to_vec(),
        slice1("w", &w)?.to_vec(),
    );
    let (e_head, e_carry, scale32) = (
        slice1("e_head", &e_head)?.to_vec(),
        slice1("e_carry", &e_carry)?.to_vec(),
        slice1("scale32", &scale32)?.to_vec(),
    );
    let (edges, head, carry, inv_width) = (
        slice1("edges", &edges)?.to_vec(),
        slice1("head", &head)?.to_vec(),
        slice1("carry", &carry)?.to_vec(),
        slice1("inv_width", &inv_width)?.to_vec(),
    );
    let mut owned = out_contents1(&mut out)?;
    let threads = threads_arg(threads)?;
    // `limit` is the Numba `f32(widths)` scalar.
    let limit = limit as f32;
    py.detach(|| {
        bin_mean::near_far_bins(
            &e, &a, &w, &e_head, &e_carry, &scale32, &edges, &head, &carry, &inv_width, limit,
            &mut owned, threads,
        )
    })
    .map_err(spectrum_err)?;
    write_back1(&mut out, &owned)
}

/// `cxr/_cpu_reduce.py::_sincsq_reduce`: `out[t, e] += sum_j weights[t, j] sinc^2`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(signature = (e_r, a_width, weights, e_grid, out, threads = 1))]
fn spectrum_sincsq_reduce(
    py: Python<'_>,
    e_r: PyReadonlyArray1<'_, f64>,
    a_width: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray2<'_, f64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    mut out: PyReadwriteArray2<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let n_l = e_r.len();
    check_len("a_width", &a_width, n_l, "E_r")?;
    check_shape2("weights", &weights, 3, n_l)?;
    let n_e = e_grid.len();
    let out_shape = out.shape();
    if out_shape != [3, n_e] {
        return Err(PyValueError::new_err(format!(
            "out must be a (3, {n_e}) array, got ({}, {})",
            out_shape[0], out_shape[1]
        )));
    }
    let (e_r, a_width) = (
        slice1("E_r", &e_r)?.to_vec(),
        slice1("a_width", &a_width)?.to_vec(),
    );
    let (weights, e_grid) = (
        slice2("weights", &weights)?.to_vec(),
        slice1("E_grid", &e_grid)?.to_vec(),
    );
    let mut owned = out_contents2("out", &mut out)?;
    let threads = threads_arg(threads)?;
    py.detach(|| cpu_reduce::sincsq_reduce(&e_r, &a_width, &weights, &e_grid, &mut owned, threads))
        .map_err(spectrum_err)?;
    write_back2("out", &mut out, &owned)
}

/// `cxr/_cpu_reduce.py::_grouped_formation_reduce`: per-energy flight-grouped
/// intensity, `out[e] += sum_f sum_pol |field|^2`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_grouped_formation_reduce")]
#[pyo3(signature = (e_vac, a_vac, half_dl, apb, bma, q, d, g_phase, l_esc, coefs, starts, e_grid, omega_grid, delta_omega_grid, series_w2, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn grouped_formation_reduce(
    py: Python<'_>,
    e_vac: PyReadonlyArray1<'_, f64>,
    a_vac: PyReadonlyArray1<'_, f64>,
    half_dl: PyReadonlyArray2<'_, f64>,
    apb: PyReadonlyArray1<'_, f64>,
    bma: PyReadonlyArray1<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    d: PyReadonlyArray1<'_, f64>,
    g_phase: PyReadonlyArray1<'_, f64>,
    l_esc: PyReadonlyArray2<'_, f64>,
    coefs: PyReadonlyArray2<'_, Complex64>,
    starts: PyReadonlyArray1<'_, i64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    omega_grid: PyReadonlyArray1<'_, f64>,
    delta_omega_grid: PyReadonlyArray2<'_, f64>,
    series_w2: f64,
    mut out: PyReadwriteArray1<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let n_rows = e_vac.len();
    check_len("a_vac", &a_vac, n_rows, "E_vac")?;
    check_len("apb", &apb, n_rows, "E_vac")?;
    check_len("bma", &bma, n_rows, "E_vac")?;
    check_len("q", &q, n_rows, "E_vac")?;
    check_len("d", &d, n_rows, "E_vac")?;
    check_len("g_phase", &g_phase, n_rows, "E_vac")?;
    let n_e = e_grid.len();
    check_len("omega_grid", &omega_grid, n_e, "E_grid")?;
    if out.len() != n_e {
        return Err(PyValueError::new_err(format!(
            "out has length {}, but E_grid has length {n_e}",
            out.len()
        )));
    }
    let n_layers = delta_omega_grid.shape()[0];
    let dom_cols = delta_omega_grid.shape()[1];
    if dom_cols != n_e {
        return Err(PyValueError::new_err(format!(
            "delta_omega_grid must be a ({n_layers}, {n_e}) array, got ({n_layers}, {dom_cols})"
        )));
    }
    check_shape2("half_dL", &half_dl, n_rows, n_layers)?;
    check_shape2("L_esc", &l_esc, n_rows, n_layers)?;
    let n_pol = coefs.shape()[0];
    if n_pol == 0 || coefs.shape()[1] != n_rows {
        return Err(PyValueError::new_err(format!(
            "coefs must be an (n_pol, {n_rows}) array, got ({n_pol}, {})",
            coefs.shape()[1]
        )));
    }
    if starts.is_empty() {
        return Err(PyValueError::new_err(
            "starts must hold at least one offset",
        ));
    }
    let (e_vac, a_vac) = (
        slice1("E_vac", &e_vac)?.to_vec(),
        slice1("a_vac", &a_vac)?.to_vec(),
    );
    let (apb, bma, q) = (
        slice1("apb", &apb)?.to_vec(),
        slice1("bma", &bma)?.to_vec(),
        slice1("q", &q)?.to_vec(),
    );
    let (d, g_phase) = (
        slice1("d", &d)?.to_vec(),
        slice1("g_phase", &g_phase)?.to_vec(),
    );
    let (half_dl, l_esc) = (
        slice2("half_dL", &half_dl)?.to_vec(),
        slice2("L_esc", &l_esc)?.to_vec(),
    );
    let coefs: Vec<C64> = slice2("coefs", &coefs)?
        .iter()
        .map(|c| C64 { re: c.re, im: c.im })
        .collect();
    let starts = slice1("starts", &starts)?.to_vec();
    let (e_grid, omega_grid) = (
        slice1("E_grid", &e_grid)?.to_vec(),
        slice1("omega_grid", &omega_grid)?.to_vec(),
    );
    let delta_omega_grid = slice2("delta_omega_grid", &delta_omega_grid)?.to_vec();
    let mut owned = out_contents1(&mut out)?;
    let threads = threads_arg(threads)?;
    py.detach(|| {
        cpu_reduce::grouped_formation_reduce(
            &e_vac,
            &a_vac,
            &half_dl,
            &apb,
            &bma,
            &q,
            &d,
            &g_phase,
            &l_esc,
            &coefs,
            &starts,
            &e_grid,
            &omega_grid,
            &delta_omega_grid,
            series_w2,
            &mut owned,
            threads,
        )
    })
    .map_err(spectrum_err)?;
    write_back1(&mut out, &owned)
}

/// One line array of `_tail_products_kernel` in its own dtype (float32 or
/// float64), copied to an owned buffer.
enum LineArray {
    /// float64 values.
    F64(Vec<f64>),
    /// float32 values.
    F32(Vec<f32>),
}

/// Extract one line array as float64 or float32, or a `ValueError` naming it.
fn line_array(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<LineArray> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "{name} must be a C-contiguous 1-D float64 array"
            )));
        }
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(format!("{name} must be a C-contiguous 1-D float64 array"))
        })?;
        return Ok(LineArray::F64(slice.to_vec()));
    }
    if let Ok(array) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "{name} must be a C-contiguous 1-D float32 array"
            )));
        }
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(format!("{name} must be a C-contiguous 1-D float32 array"))
        })?;
        return Ok(LineArray::F32(slice.to_vec()));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a C-contiguous 1-D float32 or float64 array"
    )))
}

/// `spectrum/_population_tail.py::_tail_products_kernel`: fills `out[:count]`
/// with the kept lines' `mass * tail bound` and returns `count`.
#[pyfunction]
fn spectrum_tail_products_kernel(
    py: Python<'_>,
    energy: &Bound<'_, PyAny>,
    weight: &Bound<'_, PyAny>,
    width: &Bound<'_, PyAny>,
    stop: f64,
    mut out: PyReadwriteArray1<'_, f64>,
) -> PyResult<usize> {
    let (energy, weight, width) = (
        line_array("energy", energy)?,
        line_array("weight", weight)?,
        line_array("width", width)?,
    );
    let mut owned = out_contents1(&mut out)?;
    let count = match (energy, weight, width) {
        (LineArray::F64(e), LineArray::F64(w), LineArray::F64(wd)) => py
            .detach(|| population_tail::tail_products_kernel(&e, &w, &wd, stop, &mut owned))
            .map_err(spectrum_err)?,
        (LineArray::F32(e), LineArray::F32(w), LineArray::F32(wd)) => {
            // `energy.dtype.type(stop)`: `np.float32(stop)` is the f64 -> f32 cast.
            py.detach(|| {
                population_tail::tail_products_kernel(&e, &w, &wd, stop as f32, &mut owned)
            })
            .map_err(spectrum_err)?
        }
        _ => {
            return Err(PyValueError::new_err(
                "weight and width must have the same dtype as energy",
            ));
        }
    };
    write_back1(&mut out, &owned)?;
    Ok(count)
}

/// `cxr/_node_window.py::_cluster_heads`: cluster start indices of the
/// sorted endpoint table.
#[pyfunction]
fn spectrum_cluster_heads<'py>(
    py: Python<'py>,
    flight: PyReadonlyArray1<'_, i64>,
    kappa: PyReadonlyArray1<'_, f64>,
    lam: PyReadonlyArray1<'_, f64>,
    e_span: PyReadonlyArray1<'_, f64>,
    dom_span: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let n = flight.len();
    check_len("kappa", &kappa, n, "flight")?;
    check_len("lam", &lam, n, "flight")?;
    check_len("e_span", &e_span, n, "flight")?;
    check_len("dom_span", &dom_span, n, "flight")?;
    let heads = node_window::cluster_heads(
        slice1("flight", &flight)?,
        slice1("kappa", &kappa)?,
        slice1("lam", &lam)?,
        slice1("e_span", &e_span)?,
        slice1("dom_span", &dom_span)?,
    )
    .map_err(node_window_err)?;
    Ok(heads.into_pyarray(py))
}

/// `cxr/_node_window.py::_tail_value`: `(m2 + (m3 + m4*inv)*inv)*inv*inv`.
#[pyfunction]
fn spectrum_tail_value(m2: f64, m3: f64, m4: f64, x: f64) -> f64 {
    node_window::tail_value(m2, m3, m4, x)
}

/// `cxr/_node_window.py::_tail_correction`: `-K` under convolution, else `0.0`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn spectrum_tail_correction(
    e: i64,
    node: i64,
    step: f64,
    mode: i64,
    m2: f64,
    m3: f64,
    m4: f64,
    n_e: i64,
) -> f64 {
    node_window::tail_correction(e, node, step, mode, m2, m3, m4, n_e)
}

/// Shared shape checks of the two windowed sinc^2 reducers.
#[allow(clippy::too_many_arguments)]
fn sincsq_window_shapes(
    e_r: &PyReadonlyArray1<'_, f64>,
    a_width: &PyReadonlyArray1<'_, f64>,
    weights: &PyReadonlyArray2<'_, f64>,
    node: &PyReadonlyArray1<'_, i64>,
    lo: &PyReadonlyArray1<'_, i64>,
    hi: &PyReadonlyArray1<'_, i64>,
    mode: &PyReadonlyArray1<'_, i64>,
    mu: &PyReadonlyArray2<'_, f64>,
    bounds: &PyReadonlyArray1<'_, i64>,
    out: &PyReadwriteArray3<'_, f64>,
) -> PyResult<(usize, usize, usize)> {
    let n_l = e_r.len();
    check_len("a_width", a_width, n_l, "E_r")?;
    check_len("node", node, n_l, "E_r")?;
    check_len("lo", lo, n_l, "E_r")?;
    check_len("hi", hi, n_l, "E_r")?;
    check_len("mode", mode, n_l, "E_r")?;
    let n_t = weights.shape()[0];
    if weights.shape()[1] != n_l {
        return Err(PyValueError::new_err(format!(
            "weights must be a ({n_t}, {n_l}) array, got ({}, {})",
            weights.shape()[0],
            weights.shape()[1]
        )));
    }
    check_shape2("mu", mu, 3, n_l)?;
    let n_chunks = bounds.len().saturating_sub(1);
    let n_e = out.shape()[2];
    if out.shape() != [n_chunks, n_t, n_e] {
        return Err(PyValueError::new_err(format!(
            "out must be a ({n_chunks}, {n_t}, {n_e}) array, got ({}, {}, {})",
            out.shape()[0],
            out.shape()[1],
            out.shape()[2]
        )));
    }
    Ok((n_l, n_t, n_e))
}

/// `cxr/_node_window.py::_sincsq_window_reduce`: per-chunk windowed `sinc^2`
/// scoring with tail corrections, `out[c, t, e] += ...` in place.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
///
/// Like the line-interp bindings, this borrows its C-contiguous inputs and
/// updates `out` in place while HOLDING the GIL: no input copy and no
/// write-back (the Numba twin also reads and writes the caller's arrays
/// directly). Rayon workers never touch Python objects, and no Python
/// thread can run during the call, so no borrowed input can be mutated
/// mid-call.
#[pyfunction]
#[pyo3(name = "spectrum_sincsq_window_reduce")]
#[pyo3(signature = (e_r, a_width, weights, e_grid, node, lo, hi, mode, mu, step, bounds, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn sincsq_window_reduce(
    e_r: PyReadonlyArray1<'_, f64>,
    a_width: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray2<'_, f64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    node: PyReadonlyArray1<'_, i64>,
    lo: PyReadonlyArray1<'_, i64>,
    hi: PyReadonlyArray1<'_, i64>,
    mode: PyReadonlyArray1<'_, i64>,
    mu: PyReadonlyArray2<'_, f64>,
    step: f64,
    bounds: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray3<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let (_, n_t, _) = sincsq_window_shapes(
        &e_r, &a_width, &weights, &node, &lo, &hi, &mode, &mu, &bounds, &out,
    )?;
    let e_r = slice1("E_r", &e_r)?;
    let a_width = slice1("a_width", &a_width)?;
    let weights = slice2("weights", &weights)?;
    let e_grid = slice1("E_grid", &e_grid)?;
    let node = slice1("node", &node)?;
    let lo = slice1("lo", &lo)?;
    let hi = slice1("hi", &hi)?;
    let mode = slice1("mode", &mode)?;
    let mu = slice2("mu", &mu)?;
    let bounds = slice1("bounds", &bounds)?;
    let out = slice_mut3("out", &mut out)?;
    let threads = threads_arg(threads)?;
    node_window::sincsq_window_reduce(
        e_r, a_width, weights, n_t, e_grid, node, lo, hi, mode, mu, step, bounds, out, threads,
    )
    .map_err(node_window_err)
}

/// `cxr/_node_window.py::_sincsq_window_reduce_fast`: the `fast={"contract"}`
/// twin, bounded parity (explicit `mul_add` at the contracted forms), same
/// signature and in-place `out` as the reproducible reducer.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the chunk parallelism is exact, so the
/// result is identical for any thread count. Borrowed inputs, `out` in place,
/// GIL held, exactly like `spectrum_sincsq_window_reduce` (no copies).
#[pyfunction]
#[pyo3(name = "spectrum_sincsq_window_reduce_fast")]
#[pyo3(signature = (e_r, a_width, weights, e_grid, node, lo, hi, mode, mu, step, bounds, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn sincsq_window_reduce_fast(
    e_r: PyReadonlyArray1<'_, f64>,
    a_width: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray2<'_, f64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    node: PyReadonlyArray1<'_, i64>,
    lo: PyReadonlyArray1<'_, i64>,
    hi: PyReadonlyArray1<'_, i64>,
    mode: PyReadonlyArray1<'_, i64>,
    mu: PyReadonlyArray2<'_, f64>,
    step: f64,
    bounds: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray3<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let (_, n_t, _) = sincsq_window_shapes(
        &e_r, &a_width, &weights, &node, &lo, &hi, &mode, &mu, &bounds, &out,
    )?;
    let e_r = slice1("E_r", &e_r)?;
    let a_width = slice1("a_width", &a_width)?;
    let weights = slice2("weights", &weights)?;
    let e_grid = slice1("E_grid", &e_grid)?;
    let node = slice1("node", &node)?;
    let lo = slice1("lo", &lo)?;
    let hi = slice1("hi", &hi)?;
    let mode = slice1("mode", &mode)?;
    let mu = slice2("mu", &mu)?;
    let bounds = slice1("bounds", &bounds)?;
    let out = slice_mut3("out", &mut out)?;
    let threads = threads_arg(threads)?;
    node_window::sincsq_window_reduce_fast(
        e_r, a_width, weights, n_t, e_grid, node, lo, hi, mode, mu, step, bounds, out, threads,
    )
    .map_err(node_window_err)
}

/// `cxr/_node_window.py::_grouped_window_reduce`: per-chunk windowed
/// flight-grouped formation intensity, `out[c, e] += ...` in place.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
///
/// Like the sinc^2 window reducers, this borrows its C-contiguous real inputs
/// and updates `out` in place while HOLDING the GIL, as the Numba twin (not
/// `nogil`) does; only the complex `coefs` are converted. Rayon workers
/// never touch Python objects, and no Python thread can run during the call,
/// so no borrowed input can be mutated mid-call.
#[pyfunction]
#[pyo3(name = "spectrum_grouped_window_reduce")]
#[pyo3(signature = (e_vac, a_vac, half_dl, apb, bma, q, d, g_phase, l_esc, coefs, starts, e_grid, omega_grid, delta_omega_grid, series_w2, node, lo, hi, mode, mom, step, bounds, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn grouped_window_reduce(
    e_vac: PyReadonlyArray1<'_, f64>,
    a_vac: PyReadonlyArray1<'_, f64>,
    half_dl: PyReadonlyArray1<'_, f64>,
    apb: PyReadonlyArray1<'_, f64>,
    bma: PyReadonlyArray1<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    d: PyReadonlyArray1<'_, f64>,
    g_phase: PyReadonlyArray1<'_, f64>,
    l_esc: PyReadonlyArray1<'_, f64>,
    coefs: PyReadonlyArray2<'_, Complex64>,
    starts: PyReadonlyArray1<'_, i64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    omega_grid: PyReadonlyArray1<'_, f64>,
    delta_omega_grid: PyReadonlyArray1<'_, f64>,
    series_w2: f64,
    node: PyReadonlyArray1<'_, i64>,
    lo: PyReadonlyArray1<'_, i64>,
    hi: PyReadonlyArray1<'_, i64>,
    mode: PyReadonlyArray1<'_, i64>,
    mom: PyReadonlyArray2<'_, f64>,
    step: f64,
    bounds: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray2<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let n_rows = e_vac.len();
    check_len("a_vac", &a_vac, n_rows, "E_vac")?;
    check_len("half_dL", &half_dl, n_rows, "E_vac")?;
    check_len("apb", &apb, n_rows, "E_vac")?;
    check_len("bma", &bma, n_rows, "E_vac")?;
    check_len("q", &q, n_rows, "E_vac")?;
    check_len("d", &d, n_rows, "E_vac")?;
    check_len("g_phase", &g_phase, n_rows, "E_vac")?;
    check_len("L_esc", &l_esc, n_rows, "E_vac")?;
    let n_pol = coefs.shape()[0];
    if n_pol == 0 || coefs.shape()[1] != n_rows {
        return Err(PyValueError::new_err(format!(
            "coefs must be an (n_pol, {n_rows}) array, got ({n_pol}, {})",
            coefs.shape()[1]
        )));
    }
    if starts.is_empty() {
        return Err(PyValueError::new_err(
            "starts must hold at least one offset",
        ));
    }
    let n_e = e_grid.len();
    check_len("omega_grid", &omega_grid, n_e, "E_grid")?;
    check_len("delta_omega_grid", &delta_omega_grid, n_e, "E_grid")?;
    let n_f = starts.len() - 1;
    check_len("node", &node, n_f, "starts")?;
    check_len("lo", &lo, n_f, "starts")?;
    check_len("hi", &hi, n_f, "starts")?;
    check_len("mode", &mode, n_f, "starts")?;
    check_shape2("mom", &mom, 3, n_f)?;
    let n_chunks = bounds.len().saturating_sub(1);
    if out.shape() != [n_chunks, n_e] {
        return Err(PyValueError::new_err(format!(
            "out must be a ({n_chunks}, {n_e}) array, got ({}, {})",
            out.shape()[0],
            out.shape()[1]
        )));
    }
    let e_vac = slice1("E_vac", &e_vac)?;
    let a_vac = slice1("a_vac", &a_vac)?;
    let half_dl = slice1("half_dL", &half_dl)?;
    let apb = slice1("apb", &apb)?;
    let bma = slice1("bma", &bma)?;
    let q = slice1("q", &q)?;
    let d = slice1("d", &d)?;
    let g_phase = slice1("g_phase", &g_phase)?;
    let l_esc = slice1("L_esc", &l_esc)?;
    let coefs = to_c64(slice2("coefs", &coefs)?);
    let starts = slice1("starts", &starts)?;
    let e_grid = slice1("E_grid", &e_grid)?;
    let omega_grid = slice1("omega_grid", &omega_grid)?;
    let delta_omega_grid = slice1("delta_omega_grid", &delta_omega_grid)?;
    let node = slice1("node", &node)?;
    let lo = slice1("lo", &lo)?;
    let hi = slice1("hi", &hi)?;
    let mode = slice1("mode", &mode)?;
    let mom = slice2("mom", &mom)?;
    let bounds = slice1("bounds", &bounds)?;
    let out = slice_mut2("out", &mut out)?;
    let threads = threads_arg(threads)?;
    node_window::grouped_window_reduce(
        e_vac,
        a_vac,
        half_dl,
        apb,
        bma,
        q,
        d,
        g_phase,
        l_esc,
        &coefs,
        starts,
        e_grid,
        omega_grid,
        delta_omega_grid,
        series_w2,
        node,
        lo,
        hi,
        mode,
        mom,
        step,
        bounds,
        out,
        threads,
    )
    .map_err(node_window_err)
}

/// `cxr/_fourier_host.py::_es_spread`: ES spreading of two source rows onto
/// the `(2, n_fine)` complex fine grid, updated in place.
#[pyfunction]
fn spectrum_es_spread(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    sources: PyReadonlyArray2<'_, Complex64>,
    n_fine: i64,
    width: i64,
    beta: f64,
    mut grid: PyReadwriteArray2<'_, Complex64>,
) -> PyResult<()> {
    let n = x.len();
    if sources.shape() != [2, n] {
        return Err(PyValueError::new_err(format!(
            "sources must be a (2, {n}) array, got ({}, {})",
            sources.shape()[0],
            sources.shape()[1]
        )));
    }
    if n_fine <= 0 || grid.shape() != [2, n_fine as usize] {
        return Err(PyValueError::new_err(format!(
            "grid must be a (2, {n_fine}) array, got ({}, {})",
            grid.shape()[0],
            grid.shape()[1]
        )));
    }
    let x = slice1("x", &x)?.to_vec();
    let sources = to_c64(slice2("sources", &sources)?);
    let mut owned = complex_out_contents2("grid", &mut grid)?;
    py.detach(|| fourier_host::es_spread(&x, &sources, n_fine, width, beta, &mut owned))
        .map_err(fourier_host_err)?;
    complex_write_back2("grid", &mut grid, &owned)
}

/// `cxr/_fourier_host.py::_es_interp`: ES interpolation of the fine grid at
/// each point, `out[k] = sum_l phi(l step - x_k) grid[l]`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(signature = (x, grid, width, beta, out, threads = 1))]
fn spectrum_es_interp(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    grid: PyReadonlyArray1<'_, Complex64>,
    width: i64,
    beta: f64,
    mut out: PyReadwriteArray1<'_, Complex64>,
    threads: i64,
) -> PyResult<()> {
    if out.len() != x.len() {
        return Err(PyValueError::new_err(format!(
            "out has length {}, but x has length {}",
            out.len(),
            x.len()
        )));
    }
    let x = slice1("x", &x)?.to_vec();
    let grid = to_c64(slice1("grid", &grid)?);
    let mut owned = complex_out_contents1("out", &mut out)?;
    let threads = threads_arg(threads)?;
    py.detach(|| fourier_host::es_interp(&x, &grid, width, beta, &mut owned, threads))
        .map_err(fourier_host_err)?;
    complex_write_back1("out", &mut out, &owned)
}

/// `cxr/_fourier_host.py::_direct_rectangles`: exact triangle moments of the
/// mode rectangles, accumulated into the complex `out` in rectangle order.
///
/// `threads` (default 1) parallelizes the scratch loop only; the add-back
/// into `out` stays serial in rectangle order. The result is bit-identical
/// for any thread count.
#[pyfunction]
#[pyo3(signature = (phase, constant, linear, rectangles, dt, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn spectrum_direct_rectangles(
    py: Python<'_>,
    phase: PyReadonlyArray1<'_, f64>,
    constant: PyReadonlyArray1<'_, f64>,
    linear: PyReadonlyArray1<'_, f64>,
    rectangles: PyReadonlyArray2<'_, i64>,
    dt: f64,
    mut out: PyReadwriteArray1<'_, Complex64>,
    threads: i64,
) -> PyResult<()> {
    let n = phase.len();
    check_len("constant", &constant, n, "phase")?;
    check_len("linear", &linear, n, "phase")?;
    if rectangles.shape()[1] != 4 {
        return Err(PyValueError::new_err(format!(
            "rectangles must be an (n, 4) array, got ({}, {})",
            rectangles.shape()[0],
            rectangles.shape()[1]
        )));
    }
    let phase = slice1("phase", &phase)?.to_vec();
    let constant = slice1("constant", &constant)?.to_vec();
    let linear = slice1("linear", &linear)?.to_vec();
    let rectangles = slice2("rectangles", &rectangles)?.to_vec();
    let mut owned = complex_out_contents1("out", &mut out)?;
    let threads = threads_arg(threads)?;
    py.detach(|| {
        fourier_host::direct_rectangles(
            &phase,
            &constant,
            &linear,
            &rectangles,
            dt,
            &mut owned,
            threads,
        )
    })
    .map_err(fourier_host_err)?;
    complex_write_back1("out", &mut out, &owned)
}

/// `cxr/_fourier_host.py::_node_sum_blocks`: per-block `csc^2 - 1/x^2` partial
/// sums, `partial[b, i]` filled in place.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(signature = (e, q, nodes, scale, partial, threads = 1))]
fn spectrum_node_sum_blocks(
    py: Python<'_>,
    e: PyReadonlyArray1<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    nodes: PyReadonlyArray1<'_, f64>,
    scale: f64,
    mut partial: PyReadwriteArray2<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let n = e.len();
    check_len("q", &q, n, "E")?;
    let n_blocks = n.div_ceil(fourier_host::NODE_SUM_BLOCK as usize);
    let n_nodes = nodes.len();
    if partial.shape() != [n_blocks, n_nodes] {
        return Err(PyValueError::new_err(format!(
            "partial must be a ({n_blocks}, {n_nodes}) array, got ({}, {})",
            partial.shape()[0],
            partial.shape()[1]
        )));
    }
    let e = slice1("E", &e)?.to_vec();
    let q = slice1("q", &q)?.to_vec();
    let nodes = slice1("nodes", &nodes)?.to_vec();
    let mut owned = out_contents2("partial", &mut partial)?;
    let threads = threads_arg(threads)?;
    py.detach(|| fourier_host::node_sum_blocks(&e, &q, &nodes, scale, &mut owned, threads))
        .map_err(fourier_host_err)?;
    write_back2("partial", &mut partial, &owned)
}

/// Map a line-interp kernel error to the binding's `ValueError`.
fn line_interp_err(err: line_interp::LineInterpError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// Extract a C-contiguous 1-D or 2-D float64 pair array as a borrowed
/// `PyReadonlyArrayDyn` with its pair layout `(rows, cols, one_dimensional)`,
/// or a `ValueError` naming the argument.
///
/// The array is borrowed, not copied: the binding keeps it in a local and
/// runs the kernel while holding the GIL (no `py.detach`), so no Python
/// thread can mutate it mid-call.
fn pair_f64_arr<'a>(
    name: &str,
    obj: &Bound<'a, PyAny>,
) -> PyResult<(PyReadonlyArrayDyn<'a, f64>, usize, usize, bool)> {
    if let Ok(array) = obj.extract::<PyReadonlyArrayDyn<'a, f64>>() {
        let ndim = array.ndim();
        if ndim == 1 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 1-D float64 array"
                )));
            }
            let len = array.len();
            return Ok((array, 1, len, true));
        }
        if ndim == 2 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 2-D float64 array"
                )));
            }
            let shape = array.shape().to_vec();
            return Ok((array, shape[0], shape[1], false));
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a C-contiguous 1-D or 2-D float64 array"
    )))
}

/// Extract a C-contiguous 1-D or 2-D bool pair array as a borrowed
/// `PyReadonlyArrayDyn` with its pair layout, or a `ValueError` naming it.
fn pair_bool_arr<'a>(
    name: &str,
    obj: &Bound<'a, PyAny>,
) -> PyResult<(PyReadonlyArrayDyn<'a, bool>, usize, usize, bool)> {
    if let Ok(array) = obj.extract::<PyReadonlyArrayDyn<'a, bool>>() {
        let ndim = array.ndim();
        if ndim == 1 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 1-D bool array"
                )));
            }
            let len = array.len();
            return Ok((array, 1, len, true));
        }
        if ndim == 2 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 2-D bool array"
                )));
            }
            let shape = array.shape().to_vec();
            return Ok((array, shape[0], shape[1], false));
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a C-contiguous 1-D or 2-D bool array"
    )))
}

/// Extract a C-contiguous 1-D or 2-D int64 pair array as a borrowed
/// `PyReadonlyArrayDyn` with its pair layout, or a `ValueError` naming it.
fn pair_i64_arr<'a>(
    name: &str,
    obj: &Bound<'a, PyAny>,
) -> PyResult<(PyReadonlyArrayDyn<'a, i64>, usize, usize, bool)> {
    if let Ok(array) = obj.extract::<PyReadonlyArrayDyn<'a, i64>>() {
        let ndim = array.ndim();
        if ndim == 1 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 1-D int64 array"
                )));
            }
            let len = array.len();
            return Ok((array, 1, len, true));
        }
        if ndim == 2 {
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a C-contiguous 2-D int64 array"
                )));
            }
            let shape = array.shape().to_vec();
            return Ok((array, shape[0], shape[1], false));
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a C-contiguous 1-D or 2-D int64 array"
    )))
}

/// The borrowed flat slice of a C-contiguous pair array, or a `ValueError`
/// naming it. The slice borrows the binding-local array for the rest of the
/// call, which holds the GIL while the kernel runs.
fn dyn_slice<'a, T: Element>(
    name: &str,
    array: &'a PyReadonlyArrayDyn<'_, T>,
) -> PyResult<&'a [T]> {
    array.as_slice().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous 1-D or 2-D array"))
    })
}

/// A computed float64 pair output as a 1-D or 2-D array matching the input layout.
fn out_f64<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
    one_d: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if one_d {
        Ok(PyArray1::from_vec(py, data).into_any())
    } else {
        Ok(PyArray1::from_vec(py, data)
            .reshape([rows, cols])?
            .into_any())
    }
}

/// A computed bool pair output as a 1-D or 2-D array matching the input layout.
fn out_bool<'py>(
    py: Python<'py>,
    data: Vec<bool>,
    rows: usize,
    cols: usize,
    one_d: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if one_d {
        Ok(PyArray1::from_vec(py, data).into_any())
    } else {
        Ok(PyArray1::from_vec(py, data)
            .reshape([rows, cols])?
            .into_any())
    }
}

/// A computed int64 pair output as a 1-D or 2-D array matching the input layout.
fn out_i64<'py>(
    py: Python<'py>,
    data: Vec<i64>,
    rows: usize,
    cols: usize,
    one_d: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if one_d {
        Ok(PyArray1::from_vec(py, data).into_any())
    } else {
        Ok(PyArray1::from_vec(py, data)
            .reshape([rows, cols])?
            .into_any())
    }
}

/// `cxr/_batched.py::_line_bracket` (NumPy fallback): the fused line bracket.
///
/// `omega_res`/`delta` are the `(rows, N_g)` pair arrays (1-D reads as
/// `(1, n)`); `grad2`/`cxr_electron` broadcast against them (each extent 1 or
/// the pair grid's); `e_tab_g` is the ascending 1-D tabulation grid. Returns
/// `(k_mag, E_res, keep, idx, frac, log_frac, below, above)` with the pair
/// arrays' layout.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_line_bracket")]
#[pyo3(signature = (omega_res, delta, grad2, cxr_electron, e_tab_g, hbarc, lo_keep, hi_keep, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn line_bracket_binding(
    py: Python<'_>,
    omega_res: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
    grad2: &Bound<'_, PyAny>,
    cxr_electron: &Bound<'_, PyAny>,
    e_tab_g: PyReadonlyArray1<'_, f64>,
    hbarc: f64,
    lo_keep: f64,
    hi_keep: f64,
    threads: i64,
) -> PyResult<Py<PyAny>> {
    // Single cheap pass over the pair grid: the C-contiguous inputs are
    // borrowed and the call holds the GIL (no `py.detach`).
    let (omega_arr, rows, cols, one_d) = pair_f64_arr("omega_res", omega_res)?;
    let (delta_arr, d_rows, d_cols, d_one_d) = pair_f64_arr("delta", delta)?;
    if (d_rows, d_cols, d_one_d) != (rows, cols, one_d) {
        return Err(PyValueError::new_err(
            "delta must have the same shape as omega_res",
        ));
    }
    let (grad2_arr, g_rows, g_cols, _) = pair_f64_arr("grad2", grad2)?;
    let (cxr_arr, c_rows, c_cols, _) = pair_bool_arr("cxr_electron", cxr_electron)?;
    let omega = dyn_slice("omega_res", &omega_arr)?;
    let delta_v = dyn_slice("delta", &delta_arr)?;
    let grad2_v = dyn_slice("grad2", &grad2_arr)?;
    let cxr_v = dyn_slice("cxr_electron", &cxr_arr)?;
    let e_tab = slice1("e_tab_g", &e_tab_g)?;
    let threads = threads_arg(threads)?;
    let bracket = line_interp::line_bracket(
        omega,
        delta_v,
        grad2_v,
        (g_rows, g_cols),
        cxr_v,
        (c_rows, c_cols),
        e_tab,
        hbarc,
        lo_keep,
        hi_keep,
        cols,
        threads,
    )
    .map_err(line_interp_err)?;
    let out = PyTuple::new(
        py,
        [
            out_f64(py, bracket.k_mag, rows, cols, one_d)?,
            out_f64(py, bracket.e_res, rows, cols, one_d)?,
            out_bool(py, bracket.keep, rows, cols, one_d)?,
            out_i64(py, bracket.idx, rows, cols, one_d)?,
            out_f64(py, bracket.frac, rows, cols, one_d)?,
            out_f64(py, bracket.log_frac, rows, cols, one_d)?,
            out_bool(py, bracket.below, rows, cols, one_d)?,
            out_bool(py, bracket.above, rows, cols, one_d)?,
        ],
    )?;
    Ok(out.into_any().unbind())
}

/// `cxr/_kernels.py::_interp_index`: the shared interpolation bracket.
///
/// Returns `(idx, frac, below, above)` with `x`'s layout (1-D or 2-D).
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_interp_index")]
#[pyo3(signature = (x, grid, threads = 1))]
fn interp_index_binding(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    grid: PyReadonlyArray1<'_, f64>,
    threads: i64,
) -> PyResult<Py<PyAny>> {
    // Single cheap pass: the C-contiguous inputs are borrowed and the call
    // holds the GIL (no `py.detach`).
    let (x_arr, rows, cols, one_d) = pair_f64_arr("x", x)?;
    let x_v = dyn_slice("x", &x_arr)?;
    let grid_v = slice1("grid", &grid)?;
    let threads = threads_arg(threads)?;
    let bracket = line_interp::interp_index(x_v, grid_v, threads).map_err(line_interp_err)?;
    let out = PyTuple::new(
        py,
        [
            out_i64(py, bracket.idx, rows, cols, one_d)?,
            out_f64(py, bracket.frac, rows, cols, one_d)?,
            out_bool(py, bracket.below, rows, cols, one_d)?,
            out_bool(py, bracket.above, rows, cols, one_d)?,
        ],
    )?;
    Ok(out.into_any().unbind())
}

/// `cxr/_kernels.py::_interp_gather_cxr_tables` (NumPy fallback): the fused
/// line table gather.
///
/// `idx`/`frac`/`log_frac`/`below`/`above` are the `(rows, N_g)` bracket
/// arrays (1-D reads as `(1, n)`); the four coupling tables are `(n_rows,
/// n_tab)` float64, `log_mu_tab` an `(n_mu, n_tab)` float64 array and
/// `table_row` the int32 `(N_g,)` row map. Returns
/// `(chi_re, chi_im, u_re, u_im, mu)` with the bracket arrays' layout.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_line_gather")]
#[pyo3(signature = (idx, frac, log_frac, below, above, chi_re_tab, chi_im_tab, u_re_tab, u_im_tab, log_mu_tab, table_row, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn line_gather_binding(
    py: Python<'_>,
    idx: &Bound<'_, PyAny>,
    frac: &Bound<'_, PyAny>,
    log_frac: &Bound<'_, PyAny>,
    below: &Bound<'_, PyAny>,
    above: &Bound<'_, PyAny>,
    chi_re_tab: PyReadonlyArray2<'_, f64>,
    chi_im_tab: PyReadonlyArray2<'_, f64>,
    u_re_tab: PyReadonlyArray2<'_, f64>,
    u_im_tab: PyReadonlyArray2<'_, f64>,
    log_mu_tab: PyReadonlyArray2<'_, f64>,
    table_row: PyReadonlyArray1<'_, i32>,
    threads: i64,
) -> PyResult<Py<PyAny>> {
    // Single cheap pass: the C-contiguous inputs are borrowed and the call
    // holds the GIL (no `py.detach`).
    let (idx_arr, rows, cols, one_d) = pair_i64_arr("idx", idx)?;
    let (frac_arr, f_rows, f_cols, f_one_d) = pair_f64_arr("frac", frac)?;
    let (log_frac_arr, l_rows, l_cols, l_one_d) = pair_f64_arr("log_frac", log_frac)?;
    let (below_arr, b_rows, b_cols, b_one_d) = pair_bool_arr("below", below)?;
    let (above_arr, a_rows, a_cols, a_one_d) = pair_bool_arr("above", above)?;
    for (name, r, c, d) in [
        ("frac", f_rows, f_cols, f_one_d),
        ("log_frac", l_rows, l_cols, l_one_d),
        ("below", b_rows, b_cols, b_one_d),
        ("above", a_rows, a_cols, a_one_d),
    ] {
        if (r, c, d) != (rows, cols, one_d) {
            return Err(PyValueError::new_err(format!(
                "{name} must have the same shape as idx"
            )));
        }
    }
    let idx_v = dyn_slice("idx", &idx_arr)?;
    let frac_v = dyn_slice("frac", &frac_arr)?;
    let log_frac_v = dyn_slice("log_frac", &log_frac_arr)?;
    let below_v = dyn_slice("below", &below_arr)?;
    let above_v = dyn_slice("above", &above_arr)?;
    let chi_re = slice2("chi_re_tab", &chi_re_tab)?;
    let chi_im = slice2("chi_im_tab", &chi_im_tab)?;
    let u_re = slice2("u_re_tab", &u_re_tab)?;
    let u_im = slice2("u_im_tab", &u_im_tab)?;
    let n_tab = chi_re_tab.shape()[1];
    let log_mu = slice2("log_mu_tab", &log_mu_tab)?;
    let n_mu = log_mu_tab.shape()[0];
    let table_row_v = slice1("table_row", &table_row)?;
    let threads = threads_arg(threads)?;
    let tables = line_interp::line_gather(
        idx_v,
        frac_v,
        log_frac_v,
        below_v,
        above_v,
        chi_re,
        chi_im,
        u_re,
        u_im,
        n_tab,
        log_mu,
        n_mu,
        table_row_v,
        cols,
        threads,
    )
    .map_err(line_interp_err)?;
    let out = PyTuple::new(
        py,
        [
            out_f64(py, tables.chi_re, rows, cols, one_d)?,
            out_f64(py, tables.chi_im, rows, cols, one_d)?,
            out_f64(py, tables.u_re, rows, cols, one_d)?,
            out_f64(py, tables.u_im, rows, cols, one_d)?,
            out_f64(py, tables.mu, rows, cols, one_d)?,
        ],
    )?;
    Ok(out.into_any().unbind())
}

/// `cxr/_kernels.py::_interp_gather1d`: the single-table gather+blend of the
/// shared bracket against the 1-D table `f` (the `delta_tab` column).
///
/// Returns the gathered table with the bracket arrays' layout (1-D or 2-D).
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_interp_gather1d")]
#[pyo3(signature = (idx, frac, below, above, f, threads = 1))]
fn gather1d_binding(
    py: Python<'_>,
    idx: &Bound<'_, PyAny>,
    frac: &Bound<'_, PyAny>,
    below: &Bound<'_, PyAny>,
    above: &Bound<'_, PyAny>,
    f: PyReadonlyArray1<'_, f64>,
    threads: i64,
) -> PyResult<Py<PyAny>> {
    // Single cheap pass: the C-contiguous inputs are borrowed and the call
    // holds the GIL (no `py.detach`).
    let (idx_arr, rows, cols, one_d) = pair_i64_arr("idx", idx)?;
    let (frac_arr, f_rows, f_cols, f_one_d) = pair_f64_arr("frac", frac)?;
    let (below_arr, b_rows, b_cols, b_one_d) = pair_bool_arr("below", below)?;
    let (above_arr, a_rows, a_cols, a_one_d) = pair_bool_arr("above", above)?;
    for (name, r, c, d) in [
        ("frac", f_rows, f_cols, f_one_d),
        ("below", b_rows, b_cols, b_one_d),
        ("above", a_rows, a_cols, a_one_d),
    ] {
        if (r, c, d) != (rows, cols, one_d) {
            return Err(PyValueError::new_err(format!(
                "{name} must have the same shape as idx"
            )));
        }
    }
    let idx_v = dyn_slice("idx", &idx_arr)?;
    let frac_v = dyn_slice("frac", &frac_arr)?;
    let below_v = dyn_slice("below", &below_arr)?;
    let above_v = dyn_slice("above", &above_arr)?;
    let f_v = slice1("f", &f)?;
    let threads = threads_arg(threads)?;
    let gathered = line_interp::gather1d(idx_v, frac_v, below_v, above_v, f_v, threads)
        .map_err(line_interp_err)?;
    Ok(out_f64(py, gathered, rows, cols, one_d)?
        .into_any()
        .unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spectrum_vector_sin, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_sinc2_fast, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_horner, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_si_rational_complement, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_si_minus_half_pi, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_sincsq_tail, m)?)?;
    m.add_function(wrap_pyfunction!(near_far_bins, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_sincsq_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(grouped_formation_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_tail_products_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_cluster_heads, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_tail_value, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_tail_correction, m)?)?;
    m.add_function(wrap_pyfunction!(sincsq_window_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(sincsq_window_reduce_fast, m)?)?;
    m.add_function(wrap_pyfunction!(grouped_window_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_es_spread, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_es_interp, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_direct_rectangles, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_node_sum_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(line_bracket_binding, m)?)?;
    m.add_function(wrap_pyfunction!(interp_index_binding, m)?)?;
    m.add_function(wrap_pyfunction!(line_gather_binding, m)?)?;
    m.add_function(wrap_pyfunction!(gather1d_binding, m)?)?;
    Ok(())
}
