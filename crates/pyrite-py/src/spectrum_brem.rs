//! Bindings of the fused BremsLib bremsstrahlung CPU reduction kernels
//! (`montecarlo/spectrum/_brem_cpu_fused.py`).
//!
//! One function per Numba kernel, named `spectrum_brem_` plus the Numba name
//! without its leading underscore. The Numba `rows` and `table` tuples are
//! passed as Python tuples of arrays; every array must be C-contiguous
//! float64 (REAL is float64 on the CPU backend), else a `TypeError` for
//! another dtype or a `ValueError` for another layout or shape.
//!
//! Every binding borrows its inputs and runs while HOLDING the GIL (no
//! `py.detach`), as the Numba kernels do (they are not `nogil`); the two
//! reducers update `out` in place. Rayon workers never touch Python objects,
//! and no Python thread can run during the call, so no borrowed input can
//! change mid-call. Copying instead cost more than the reduction: the tile
//! loop hands every 256-row tile the whole block's `rows` tuple.

use numpy::{
    PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use pyrite_spectrum::brem_cpu_fused::{self, BremError, Rows, Table};

/// Map the kernel error to the binding's `ValueError`.
fn brem_err(err: BremError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// A C-contiguous 1-D array as a slice, or a `ValueError` naming the argument.
fn slice1<'a>(name: &str, array: &'a PyReadonlyArray1<'a, f64>) -> PyResult<&'a [f64]> {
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
fn slice2<'a>(name: &str, array: &'a PyReadonlyArray2<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 2-D array")))
}

/// A C-contiguous 3-D array as a row-major slice, or a `ValueError` naming it.
fn slice3<'a>(name: &str, array: &'a PyReadonlyArray3<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 3-D array")))
}

/// `TypeError` when `obj` is an ndarray of a dtype other than the CPU
/// backend's REAL (float64).
fn require_f64(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if let Ok(array) = obj.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        let is_f64 = dtype.kind() == b'f'
            && dtype.itemsize() == std::mem::size_of::<f64>()
            && dtype.is_native_byteorder() == Some(true);
        if !is_f64 {
            return Err(PyTypeError::new_err(format!(
                "{name} must be a float64 array (REAL is float64 on the CPU backend)"
            )));
        }
    }
    Ok(())
}

/// Borrow a tuple element as a C-contiguous 1-D float64 array, or raise.
fn arr1<'py>(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, f64>> {
    require_f64(name, obj)?;
    let array = obj
        .extract::<PyReadonlyArray1<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D float64 array")))?;
    slice1(name, &array)?;
    Ok(array)
}

/// Borrow a tuple element as a C-contiguous 2-D float64 array, or raise.
fn arr2<'py>(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray2<'py, f64>> {
    require_f64(name, obj)?;
    let array = obj
        .extract::<PyReadonlyArray2<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2-D float64 array")))?;
    slice2(name, &array)?;
    Ok(array)
}

/// Borrow a tuple element as a C-contiguous 3-D float64 array, or raise.
fn arr3<'py>(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray3<'py, f64>> {
    require_f64(name, obj)?;
    let array = obj
        .extract::<PyReadonlyArray3<'py, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 3-D float64 array")))?;
    slice3(name, &array)?;
    Ok(array)
}

/// The shape of a borrowed 2-D array.
fn shape2(array: &PyReadonlyArray2<'_, f64>) -> [usize; 2] {
    let shape = array.shape();
    [shape[0], shape[1]]
}

/// The shape of a borrowed 3-D array.
fn shape3(array: &PyReadonlyArray3<'_, f64>) -> [usize; 3] {
    let shape = array.shape();
    [shape[0], shape[1], shape[2]]
}

/// Borrowed arrays of the Numba `rows` tuple.
struct RowsArrays<'py> {
    t_kev: PyReadonlyArray1<'py, f64>,
    fraction: PyReadonlyArray2<'py, f64>,
    top_lo: PyReadonlyArray2<'py, f64>,
    top_hi: PyReadonlyArray2<'py, f64>,
    lower_values: PyReadonlyArray3<'py, f64>,
    upper_values: PyReadonlyArray3<'py, f64>,
    start: PyReadonlyArray2<'py, f64>,
    end: PyReadonlyArray2<'py, f64>,
}

impl RowsArrays<'_> {
    /// View the borrowed arrays as the kernel's `Rows` struct.
    fn rows(
        &self,
        n_el: usize,
        n_rows: usize,
        n_nodes: usize,
        n_layers: usize,
    ) -> PyResult<Rows<'_>> {
        Ok(Rows {
            t_kev: slice1("rows[0]", &self.t_kev)?,
            fraction: slice2("rows[1]", &self.fraction)?,
            top_lo: slice2("rows[2]", &self.top_lo)?,
            top_hi: slice2("rows[3]", &self.top_hi)?,
            lower_values: slice3("rows[4]", &self.lower_values)?,
            upper_values: slice3("rows[5]", &self.upper_values)?,
            start: slice2("rows[6]", &self.start)?,
            end: slice2("rows[7]", &self.end)?,
            n_el,
            n_rows,
            n_nodes,
            n_layers,
        })
    }
}

/// Extract the Numba `rows` tuple `(T_keV, fraction, top_lo, top_hi,
/// lower_values, upper_values, start, end)` of 8 C-contiguous float64
/// arrays, plus the `(n_el, n_rows, n_nodes, n_layers)` shapes.
fn extract_rows<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(RowsArrays<'py>, usize, usize, usize, usize)> {
    let tuple = obj
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a tuple of 8 arrays")))?;
    if tuple.len() != 8 {
        return Err(PyValueError::new_err(format!(
            "{name} must hold 8 arrays, got {}",
            tuple.len()
        )));
    }
    let t_kev = arr1(&format!("{name}[0]"), &tuple.get_item(0)?)?;
    let fraction = arr2(&format!("{name}[1]"), &tuple.get_item(1)?)?;
    let top_lo = arr2(&format!("{name}[2]"), &tuple.get_item(2)?)?;
    let top_hi = arr2(&format!("{name}[3]"), &tuple.get_item(3)?)?;
    let lower_values = arr3(&format!("{name}[4]"), &tuple.get_item(4)?)?;
    let upper_values = arr3(&format!("{name}[5]"), &tuple.get_item(5)?)?;
    let start = arr2(&format!("{name}[6]"), &tuple.get_item(6)?)?;
    let end = arr2(&format!("{name}[7]"), &tuple.get_item(7)?)?;
    let (fr, tl, th) = (shape2(&fraction), shape2(&top_lo), shape2(&top_hi));
    let (lv, uv) = (shape3(&lower_values), shape3(&upper_values));
    let (st, en) = (shape2(&start), shape2(&end));
    let n_rows = t_kev.len();
    let n_el = fr[0];
    let n_nodes = lv[2];
    let n_layers = st[1];
    if fr[1] != n_rows
        || tl != fr
        || th != fr
        || lv[0] != n_el
        || lv[1] != n_rows
        || uv != lv
        || st[0] != n_rows
        || en != st
    {
        return Err(PyValueError::new_err(format!(
            "{name} arrays must share the (n_el, n_rows, n_nodes) and (n_rows, n_layers) shapes"
        )));
    }
    let arrays = RowsArrays {
        t_kev,
        fraction,
        top_lo,
        top_hi,
        lower_values,
        upper_values,
        start,
        end,
    };
    Ok((arrays, n_el, n_rows, n_nodes, n_layers))
}

/// Extract the Numba `table` tuple `(nominal, Z, plasma_eV)`: a 2-D
/// `(n_el, n_nodes)` nominal grid, a 1-D `Z` array and a float scalar.
fn extract_table<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, f64>, f64)> {
    let tuple = obj
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a tuple of 3 entries")))?;
    if tuple.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must hold 3 entries, got {}",
            tuple.len()
        )));
    }
    let nominal = arr2(&format!("{name}[0]"), &tuple.get_item(0)?)?;
    let z = arr1(&format!("{name}[1]"), &tuple.get_item(1)?)?;
    let plasma_ev = tuple
        .get_item(2)?
        .extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("{name}[2] must be a float (plasma_eV)")))?;
    Ok((nominal, z, plasma_ev))
}

/// A non-negative Python integer argument as `usize`, or a `ValueError`.
fn usize_arg(name: &str, value: i64) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} must be a non-negative integer")))
}

/// The caller's in-place `out` array as a mutable slice, or a `ValueError`.
fn out_slice1<'a>(out: &'a mut PyReadwriteArray1<'_, f64>) -> PyResult<&'a mut [f64]> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "out must be a C-contiguous 1-D float64 array",
        ));
    }
    out.as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be a C-contiguous 1-D float64 array"))
}

/// `_brem_cpu_fused.py::_lower_node`: `searchsorted(nominal[1:-1], reduced, side="right")`.
#[pyfunction]
fn spectrum_brem_lower_node(reduced: f64, nominal: PyReadonlyArray1<'_, f64>) -> PyResult<i64> {
    let nominal = slice1("nominal", &nominal)?;
    Ok(brem_cpu_fused::lower_node(reduced, nominal) as i64)
}

/// `_brem_cpu_fused.py::_scaled_along`: `_along_reduced_energy` for one
/// element row at one `k/T` node bracket.
#[pyfunction]
#[pyo3(name = "spectrum_brem_scaled_along")]
#[allow(clippy::too_many_arguments)]
fn scaled_along(
    reduced: f64,
    lower: i64,
    top: f64,
    values: PyReadonlyArray3<'_, f64>,
    el: i64,
    r: i64,
    nominal: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let shape = values.shape();
    let values = slice3("values", &values)?.to_vec();
    let nominal = slice1("nominal", &nominal)?.to_vec();
    let lower = usize_arg("lower", lower)?;
    let el = usize_arg("el", el)?;
    let r = usize_arg("r", r)?;
    brem_cpu_fused::scaled_along(
        reduced, lower, top, &values, el, r, &nominal, shape[1], shape[2],
    )
    .map_err(brem_err)
}

/// `_brem_cpu_fused.py::_cross_section`: portable `4 pi d2sigma/(dk dOmega)`
/// [cm²/eV/sr] of element `el`, row `r`.
#[pyfunction]
#[pyo3(name = "spectrum_brem_cross_section")]
fn cross_section(
    el: i64,
    r: i64,
    k: f64,
    reduced: f64,
    rows: &Bound<'_, PyAny>,
    table: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let (arrays, n_el, n_rows, n_nodes, n_layers) = extract_rows("rows", rows)?;
    let (nominal, z, plasma_ev) = extract_table("table", table)?;
    let el = usize_arg("el", el)?;
    let r = usize_arg("r", r)?;
    let rows = arrays.rows(n_el, n_rows, n_nodes, n_layers)?;
    let table = Table {
        nominal: slice2("table[0]", &nominal)?,
        z: slice1("table[1]", &z)?,
        plasma_ev,
    };
    brem_cpu_fused::cross_section(el, r, k, reduced, &rows, &table).map_err(brem_err)
}

/// `_brem_cpu_fused.py::_transmission`: `segment_escape.mean_transmission` of
/// row `r` at bin `e`.
#[pyfunction]
#[pyo3(name = "spectrum_brem_transmission")]
fn transmission(
    r: i64,
    e: i64,
    rows: &Bound<'_, PyAny>,
    layer_mu: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let (arrays, n_el, n_rows, n_nodes, n_layers) = extract_rows("rows", rows)?;
    let mu_shape = layer_mu.shape();
    let layer_mu = slice2("layer_mu", &layer_mu)?;
    let r = usize_arg("r", r)?;
    let e = usize_arg("e", e)?;
    let rows = arrays.rows(n_el, n_rows, n_nodes, n_layers)?;
    brem_cpu_fused::transmission(r, e, &rows, layer_mu, mu_shape[1]).map_err(brem_err)
}

/// `_brem_cpu_fused.py::_reduced`: `k/T` of row `r`, or `-1` outside the
/// physical `0 < k <= T`.
#[pyfunction]
#[pyo3(name = "spectrum_brem_reduced")]
fn reduced(r: i64, k: f64, rows: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (arrays, n_el, n_rows, n_nodes, n_layers) = extract_rows("rows", rows)?;
    let r = usize_arg("r", r)?;
    let rows = arrays.rows(n_el, n_rows, n_nodes, n_layers)?;
    brem_cpu_fused::reduced(r, k, &rows).map_err(brem_err)
}

/// `_brem_cpu_fused.py::_spectrum_tile`: per photon bin, `out[e] += sum_r
/// sum_el weight[el, r] * (dsig * transmission)` over rows `[first, stop)`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_brem_spectrum_tile")]
#[pyo3(signature = (rows, weight, first, stop, e_grid, layer_mu, table, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn spectrum_tile(
    rows: &Bound<'_, PyAny>,
    weight: PyReadonlyArray2<'_, f64>,
    first: i64,
    stop: i64,
    e_grid: PyReadonlyArray1<'_, f64>,
    layer_mu: PyReadonlyArray2<'_, f64>,
    table: &Bound<'_, PyAny>,
    mut out: PyReadwriteArray1<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let (arrays, n_el, n_rows, n_nodes, n_layers) = extract_rows("rows", rows)?;
    let weight = slice2("weight", &weight)?;
    let e_grid = slice1("E_grid", &e_grid)?;
    let layer_mu = slice2("layer_mu", &layer_mu)?;
    let (nominal, z, plasma_ev) = extract_table("table", table)?;
    let first = usize_arg("first", first)?;
    let stop = usize_arg("stop", stop)?;
    let threads = usize_arg("threads", threads)?;
    let out = out_slice1(&mut out)?;
    let rows = arrays.rows(n_el, n_rows, n_nodes, n_layers)?;
    let table = Table {
        nominal: slice2("table[0]", &nominal)?,
        z: slice1("table[1]", &z)?,
        plasma_ev,
    };
    brem_cpu_fused::spectrum_tile(
        &rows, weight, first, stop, e_grid, layer_mu, &table, out, threads,
    )
    .map_err(brem_err)
}

/// `_brem_cpu_fused.py::_band_rows`: per row, `out[r] += sum_el weight[el, r]
/// * sum_E dsig * transmission * band_q[e]`.
///
/// `threads` (default 1) is the rayon worker count: 1 runs inline, more run
/// on the shared pool of that size; the result is bit-identical either way.
#[pyfunction]
#[pyo3(name = "spectrum_brem_band_rows")]
#[pyo3(signature = (rows, weight, band_q, e_grid, layer_mu, table, out, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn band_rows(
    rows: &Bound<'_, PyAny>,
    weight: PyReadonlyArray2<'_, f64>,
    band_q: PyReadonlyArray1<'_, f64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    layer_mu: PyReadonlyArray2<'_, f64>,
    table: &Bound<'_, PyAny>,
    mut out: PyReadwriteArray1<'_, f64>,
    threads: i64,
) -> PyResult<()> {
    let (arrays, n_el, n_rows, n_nodes, n_layers) = extract_rows("rows", rows)?;
    let weight = slice2("weight", &weight)?;
    let band_q = slice1("band_q", &band_q)?;
    let e_grid = slice1("E_grid", &e_grid)?;
    let layer_mu = slice2("layer_mu", &layer_mu)?;
    let (nominal, z, plasma_ev) = extract_table("table", table)?;
    let threads = usize_arg("threads", threads)?;
    let out = out_slice1(&mut out)?;
    let rows = arrays.rows(n_el, n_rows, n_nodes, n_layers)?;
    let table = Table {
        nominal: slice2("table[0]", &nominal)?,
        z: slice1("table[1]", &z)?,
        plasma_ev,
    };
    brem_cpu_fused::band_rows(
        &rows, weight, band_q, e_grid, layer_mu, &table, out, threads,
    )
    .map_err(brem_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spectrum_brem_lower_node, m)?)?;
    m.add_function(wrap_pyfunction!(scaled_along, m)?)?;
    m.add_function(wrap_pyfunction!(cross_section, m)?)?;
    m.add_function(wrap_pyfunction!(transmission, m)?)?;
    m.add_function(wrap_pyfunction!(reduced, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_tile, m)?)?;
    m.add_function(wrap_pyfunction!(band_rows, m)?)?;
    Ok(())
}
