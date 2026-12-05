//! Differential probes for the Python reference rounding calibration.

use crate::materials::contiguous_f64_nodes;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyrite_detectors::response::gemv_accumulate;
use pyrite_materials::spline::reduced_energy;
use pyrite_materials::spline::{self, BandColumn};
use pyrite_reference::{
    SITES, Site, fma, mask, maximum, minimum, numpy_complex_abs, numpy_complex_div,
    numpy_complex_exp, numpy_complex_expm1, numpy_complex_mul, numpy_complex_rhs_elision,
    numpy_exp, numpy_log, numpy_scalar_square, set_mask,
};

/// Read the native reference rounding mask.
#[pyfunction]
fn reference_mask() -> u64 {
    mask()
}

/// Set the native reference rounding mask.
#[pyfunction]
fn reference_set_mask(bits: u64) {
    set_mask(bits);
}

/// List the reference rounding sites and their individual mask bits.
#[pyfunction]
fn reference_sites() -> Vec<(&'static str, u64)> {
    SITES
        .iter()
        .map(|&(name, site)| (name, site.bit()))
        .collect()
}

/// Evaluate the three-element BLAS dot product.
#[pyfunction]
fn reference_blas_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let first = a[0] * b[0];
    let second = fma(Site::BlasDot, a[1], b[1], first);
    0.0 + fma(Site::BlasDot, a[2], b[2], second)
}

/// Evaluate one BLAS matrix product cell, using the GEMV or GEMM path.
#[pyfunction]
fn reference_blas_matmul(a: Vec<f64>, b: Vec<f64>, singleton: bool) -> PyResult<f64> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err(
            "BLAS probe vectors must have equal lengths",
        ));
    }
    if singleton {
        return Ok(gemv_accumulate(&a, &b));
    }
    Ok(a.iter()
        .zip(b)
        .fold(0.0, |acc, (&a, b)| fma(Site::BlasGemm, a, b, acc)))
}

/// Evaluate both components of the complex multiplication.
#[pyfunction]
fn reference_complex_mul(a: [f64; 2], b: [f64; 2]) -> (f64, f64) {
    let [re, im] = numpy_complex_mul(a, b);
    (re, im)
}

/// Probe NumPy's complex128 division, one `[re, im]` quotient per pair.
#[pyfunction]
fn reference_numpy_complex_div(
    numerators: Vec<[f64; 2]>,
    divisors: Vec<[f64; 2]>,
) -> PyResult<Vec<[f64; 2]>> {
    if numerators.len() != divisors.len() {
        return Err(PyValueError::new_err(
            "complex division probe operands must have equal lengths",
        ));
    }
    Ok(numerators
        .into_iter()
        .zip(divisors)
        .map(|(n, d)| numpy_complex_div(n, d))
        .collect())
}

/// Probe NumPy's complex128 `exp`, one `[re, im]` result per argument.
#[pyfunction]
fn reference_numpy_complex_exp(values: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    values.into_iter().map(numpy_complex_exp).collect()
}

/// Probe NumPy's complex128 `expm1`, one `[re, im]` result per argument.
#[pyfunction]
fn reference_numpy_complex_expm1(values: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    values.into_iter().map(numpy_complex_expm1).collect()
}

/// Probe NumPy's complex128 absolute value on a contiguous array.
#[pyfunction]
fn reference_numpy_complex_abs(values: Vec<[f64; 2]>) -> Vec<f64> {
    values
        .into_iter()
        .map(|[real, imag]| numpy_complex_abs(real, imag))
        .collect()
}

/// Probe operand reversal for NumPy's `stored * temporary` complex multiplication.
#[pyfunction]
fn reference_numpy_complex_rhs_elision(lengths: Vec<usize>) -> Vec<bool> {
    lengths.into_iter().map(numpy_complex_rhs_elision).collect()
}

/// Evaluate the minimum and maximum of the operands with NumPy tie ordering.
#[pyfunction]
fn reference_minimum_maximum(a: f64, b: f64) -> (f64, f64) {
    (minimum(a, b), maximum(a, b))
}

/// Evaluate the elementary multiply-add in the fast-math window.
#[pyfunction]
fn reference_numba_fastmath(a: f64, b: f64, c: f64) -> f64 {
    fma(Site::NumbaFastmath, a, b, c)
}

/// Probe NumPy's float64 `log`: libm's `log` when the `numpy_log` site is
/// enabled, and a NaN no NumPy result can match otherwise.
#[pyfunction]
fn reference_numpy_log(x: Vec<f64>) -> Vec<f64> {
    x.iter().map(|&v| numpy_log(v)).collect()
}

/// Probe NumPy's float64 `exp`: libm's `exp` when the `numpy_exp` site is
/// enabled, and a NaN no NumPy result can match otherwise.
#[pyfunction]
fn reference_numpy_exp(x: Vec<f64>) -> Vec<f64> {
    x.iter().map(|&v| numpy_exp(v)).collect()
}

/// Probe Dierckx collocation independently of the band solver.
#[pyfunction]
fn reference_spline_collocation(
    py: Python<'_>,
    nodes: &Bound<'_, PyAny>,
) -> PyResult<Vec<BandColumn>> {
    let nodes = contiguous_f64_nodes(nodes, "nodes")?;
    py.detach(|| spline::collocation(&nodes))
        .map(|(_, band)| band)
        .ok_or_else(|| PyValueError::new_err("nodes do not form a finite cubic collocation matrix"))
}

/// Probe the band updates in both the LU factorization and the solve.
#[pyfunction]
fn reference_spline_band(
    py: Python<'_>,
    band: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
) -> PyResult<(Vec<BandColumn>, Vec<f64>)> {
    let mut band = band
        .extract::<Vec<BandColumn>>()
        .map_err(|_| PyValueError::new_err("band must be a sequence of ten floats per column"))?;
    let mut rhs = contiguous_f64_nodes(rhs, "rhs")?;
    if band.len() != rhs.len() {
        return Err(PyValueError::new_err(
            "rhs length must match the number of band columns",
        ));
    }
    py.detach(|| spline::solve_band(&mut band, &mut rhs))
        .ok_or_else(|| PyValueError::new_err("band matrix is singular"))?;
    Ok((band, rhs))
}

/// Probe DGTSV with its original three diagonals and one RHS.
#[pyfunction]
fn reference_spline_tridiagonal(
    py: Python<'_>,
    lower: &Bound<'_, PyAny>,
    diagonal: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
) -> PyResult<Vec<f64>> {
    let mut lower = contiguous_f64_nodes(lower, "lower")?;
    let mut diagonal = contiguous_f64_nodes(diagonal, "diagonal")?;
    let mut upper = contiguous_f64_nodes(upper, "upper")?;
    let mut rhs = contiguous_f64_nodes(rhs, "rhs")?;
    py.detach(|| {
        reduced_energy::solve_tridiagonal(&mut lower, &mut diagonal, &mut upper, &mut rhs)
    })
    .map_err(PyValueError::new_err)?;
    Ok(rhs)
}

/// Probe the nonsymmetric or symmetric solve reached by the three-node spline.
#[pyfunction]
fn reference_spline_three(widths: [f64; 2], rhs: [f64; 3]) -> [f64; 3] {
    reduced_energy::solve_cubic_three(widths, rhs)
}

/// Probe the LAPACK rotation norm independently of Dierckx's QR updates.
#[pyfunction]
fn reference_spline_givens(f: f64, g: f64) -> (f64, f64, f64) {
    reduced_energy::givens(f, g)
}

/// Probe Dierckx rotations on a preselected packed matrix and RHS.
#[pyfunction]
fn reference_spline_qr(
    py: Python<'_>,
    mut packed: Vec<[f64; 4]>,
    offsets: Vec<usize>,
    n: usize,
    mut rhs: Vec<f64>,
) -> PyResult<(Vec<[f64; 4]>, Vec<f64>)> {
    py.detach(|| reduced_energy::qr_reduce(&mut packed, &offsets, n, &mut rhs))
        .map_err(PyValueError::new_err)?;
    Ok((packed, rhs))
}

/// Probe the back-substitution independently of QR and basis generation.
#[pyfunction]
fn reference_spline_back(
    py: Python<'_>,
    packed: Vec<[f64; 4]>,
    n: usize,
    rhs: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(|| reduced_energy::qr_back(&packed, n, &rhs))
        .map_err(PyValueError::new_err)
}

/// Probe scalar endpoint squares independently of SciPy's spline solve.
#[pyfunction]
fn reference_numpy_scalar_square(values: Vec<f64>) -> Vec<f64> {
    values.into_iter().map(numpy_scalar_square).collect()
}

/// Register the reference-rounding calibration bindings.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reference_mask, m)?)?;
    m.add_function(wrap_pyfunction!(reference_set_mask, m)?)?;
    m.add_function(wrap_pyfunction!(reference_sites, m)?)?;
    m.add_function(wrap_pyfunction!(reference_blas_dot, m)?)?;
    m.add_function(wrap_pyfunction!(reference_blas_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(reference_complex_mul, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_complex_abs, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_complex_rhs_elision, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_complex_div, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_complex_exp, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_complex_expm1, m)?)?;
    m.add_function(wrap_pyfunction!(reference_minimum_maximum, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numba_fastmath, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_log, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_exp, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_collocation, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_band, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_tridiagonal, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_three, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_givens, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_qr, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spline_back, m)?)?;
    m.add_function(wrap_pyfunction!(reference_numpy_scalar_square, m)?)?;
    Ok(())
}
