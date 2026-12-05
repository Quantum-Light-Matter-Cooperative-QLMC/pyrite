//! Bindings of the quantum-channeling kernels
//! (`montecarlo/channeling/emission.py`).
//!
//! `quantum_coherence_transfer` is routed step 2 of `emission_lines`: it
//! takes the solver's unrestricted jump operators as plain arrays and a flat
//! description of every `(column, member)` entry, and returns all entries in
//! one flat complex128 array in (column, member) order, computed in parallel
//! over the columns. Arrays must be C-contiguous with the expected dtype and
//! shape, else a `ValueError` naming the argument. Every input is copied into
//! an owned buffer (converting `numpy::Complex64` to the kernel's
//! `num_complex::Complex<f64>`) before the GIL is released with `py.detach`,
//! so no slice into a Python-owned buffer is held while detached; the result
//! is returned as a new array. No Python code is called from here.

use numpy::{
    Complex64, Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods,
    PyUntypedArrayMethods,
    ndarray::{Array2, Array3, ArrayD, IxDyn},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use pyrite_quantum::{
    Complex, QuantumError, axial_catalog, axial_dissipator, axial_step, bloch, coherence, density,
    disk, emission, expm, fft, mcwf, propagator, vortex,
};

/// Map the kernel error to the binding's `ValueError`.
fn quantum_err(err: QuantumError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// Map an axial-step error to the binding's `ValueError`.
fn axial_err(err: axial_step::AxialStepError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// The `threads` keyword of a parallel binding as `usize`, or a `ValueError`.
///
/// `threads=1` runs the kernel inline without a rayon pool; larger values
/// run on the shared pool of that size; the result is identical either way.
fn threads_arg(threads: i64) -> PyResult<usize> {
    usize::try_from(threads)
        .map_err(|_| PyValueError::new_err("threads must be a non-negative integer"))
}

fn quantum_fft<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    inverse: bool,
    threads: i64,
    last_two_axes: bool,
) -> PyResult<Bound<'py, PyArrayDyn<Complex64>>> {
    let array = values
        .cast::<PyArrayDyn<Complex64>>()
        .map_err(|_| PyValueError::new_err("values must be a native-endian complex128 array"))?;
    if !array.is_c_contiguous() || !array.is_aligned() {
        return Err(PyValueError::new_err(
            "values must be aligned and C-contiguous",
        ));
    }
    let threads = threads_arg(threads)?;
    let shape = array.shape().to_vec();
    let borrow = array
        .try_readonly()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let mut data = fft::copy_fft_input(
        borrow
            .as_slice()
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
        threads,
    );
    drop(borrow);
    py.detach(|| match (last_two_axes, shape.as_slice()) {
        (true, [.., rows, cols]) => fft::fft2(&mut data, [*rows, *cols], inverse, threads),
        (false, [length, ..]) => fft::fft_axis0(&mut data, *length, inverse, threads),
        (true, _) => Err("fft2 requires at least two axes"),
        (false, _) => Err("fft_axis0 requires at least one axis"),
    })
    .map_err(PyValueError::new_err)?;
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), data)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

/// Transform the final two axes of a complex128 array with backward normalization.
#[pyfunction(signature = (values, *, inverse=false, threads=1))]
fn quantum_fft2<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    inverse: bool,
    threads: i64,
) -> PyResult<Bound<'py, PyArrayDyn<Complex64>>> {
    quantum_fft(py, values, inverse, threads, true)
}

/// Transform axis 0 of a complex128 array with backward normalization.
#[pyfunction(signature = (values, *, inverse=false, threads=1))]
fn quantum_fft_axis0<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    inverse: bool,
    threads: i64,
) -> PyResult<Bound<'py, PyArrayDyn<Complex64>>> {
    quantum_fft(py, values, inverse, threads, false)
}

/// A C-contiguous 3-D complex128 array as an owned `num-complex` vector plus
/// its shape, or a `ValueError` naming the argument.
fn c64_3(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<(Vec<Complex<f64>>, [usize; 3])> {
    let array = arg
        .cast::<PyArray3<Complex64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 3-D complex128 array")))?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3-D complex128 array"
        )));
    }
    let shape = [array.shape()[0], array.shape()[1], array.shape()[2]];
    let values = array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .as_slice()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .iter()
        .map(|c| Complex::new(c.re, c.im))
        .collect();
    Ok((values, shape))
}

/// A C-contiguous 2-D bool array as an owned vector plus its shape, or a
/// `ValueError` naming the argument.
fn bool_2(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<(Vec<bool>, [usize; 2])> {
    let array = arg
        .cast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2-D bool array")))?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D bool array"
        )));
    }
    let shape = [array.shape()[0], array.shape()[1]];
    let values = array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .as_slice()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .to_vec();
    Ok((values, shape))
}

/// A C-contiguous 1-D int64 array as an owned `usize` vector, or a
/// `ValueError` naming the argument.
fn indices1(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let array = arg
        .cast::<PyArray1<i64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D int64 array")))?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D int64 array"
        )));
    }
    array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .as_slice()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .iter()
        .map(|&v| {
            usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("{name} must hold non-negative indices"))
            })
        })
        .collect()
}

/// `emission_lines` step 2: every coherence-transfer generator entry of the
/// Lindblad jump on single-entry densities, in one call.
///
/// `to_grid` is the C-contiguous `(n_cells, n_grid, n)` complex128 map,
/// `from_grid` its adjoint `(n_cells, n, n_grid)`, `keep` the `(n_cells, n)`
/// bool subspace mask, `kc` the `(n_cells, n_grid, n_grid)` inverse FFT of
/// the cell kernel along the cell axis (computed once per call in NumPy on
/// the Python side), and `factor` the jump's `scale / n_grid**2`. Per column,
/// `col_lower`/`col_upper`/`col_block` give the state pair and source block;
/// `member_offsets` (`n_cols + 1` entries) and `member_blocks` are the CSR
/// description of each column's member blocks. Returns one flat complex128
/// array of entries in (column, member) order. `threads` (default 1) is the
/// rayon worker count.
#[pyfunction]
#[pyo3(name = "quantum_coherence_transfer")]
#[pyo3(signature = (to_grid, from_grid, keep, kc, factor, col_lower, col_upper, col_block, member_offsets, member_blocks, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn coherence_transfer<'py>(
    py: Python<'py>,
    to_grid: &Bound<'py, PyAny>,
    from_grid: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    kc: &Bound<'py, PyAny>,
    factor: f64,
    col_lower: &Bound<'py, PyAny>,
    col_upper: &Bound<'py, PyAny>,
    col_block: &Bound<'py, PyAny>,
    member_offsets: &Bound<'py, PyAny>,
    member_blocks: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let (to_grid_v, to_shape) = c64_3("to_grid", to_grid)?;
    let dims = coherence::GridDims {
        n_cells: to_shape[0],
        n_grid: to_shape[1],
        n: to_shape[2],
    };
    let (from_grid_v, from_shape) = c64_3("from_grid", from_grid)?;
    if from_shape != [dims.n_cells, dims.n, dims.n_grid] {
        return Err(PyValueError::new_err(format!(
            "from_grid must have shape ({}, {}, {}), got ({}, {}, {})",
            dims.n_cells, dims.n, dims.n_grid, from_shape[0], from_shape[1], from_shape[2]
        )));
    }
    let (keep_v, keep_shape) = bool_2("keep", keep)?;
    if keep_shape != [dims.n_cells, dims.n] {
        return Err(PyValueError::new_err(format!(
            "keep must have shape ({}, {}), got ({}, {})",
            dims.n_cells, dims.n, keep_shape[0], keep_shape[1]
        )));
    }
    let (kc_v, kc_shape) = c64_3("kc", kc)?;
    if kc_shape != [dims.n_cells, dims.n_grid, dims.n_grid] {
        return Err(PyValueError::new_err(format!(
            "kc must have shape ({}, {}, {}), got ({}, {}, {})",
            dims.n_cells, dims.n_grid, dims.n_grid, kc_shape[0], kc_shape[1], kc_shape[2]
        )));
    }
    // Copy every input into owned buffers while holding the GIL.
    let col_lower_v = indices1("col_lower", col_lower)?;
    let col_upper_v = indices1("col_upper", col_upper)?;
    let col_block_v = indices1("col_block", col_block)?;
    let member_offsets_v = indices1("member_offsets", member_offsets)?;
    let member_blocks_v = indices1("member_blocks", member_blocks)?;
    let threads = threads_arg(threads)?;
    let mut out = vec![Complex::new(0.0, 0.0); member_blocks_v.len()];
    py.detach(|| {
        coherence::coherence_transfer(
            &to_grid_v,
            &from_grid_v,
            &keep_v,
            &kc_v,
            factor,
            dims,
            &col_lower_v,
            &col_upper_v,
            &col_block_v,
            &member_offsets_v,
            &member_blocks_v,
            &mut out,
            threads,
        )
    })
    .map_err(quantum_err)?;
    let out_c64: Vec<Complex64> = out.iter().map(|c| Complex64::new(c.re, c.im)).collect();
    Ok(PyArray1::from_vec(py, out_c64))
}

fn copy1<T: Element + Copy>(name: &str, arg: &Bound<'_, PyAny>, dtype: &str) -> PyResult<Vec<T>> {
    let array = arg
        .cast::<PyArray1<T>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D {dtype} array")))?;
    Ok(array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?
        .to_vec())
}

fn emission_threads(arg: &Bound<'_, PyAny>) -> PyResult<usize> {
    threads_arg(
        arg.extract()
            .map_err(|_| PyValueError::new_err("threads must be a non-negative integer"))?,
    )
}

/// Expected yield rate per line from the density blocks and catalog member CSR.
#[pyfunction]
#[pyo3(name = "quantum_emission_rates")]
#[pyo3(signature = (rho, blocks, member_offsets, lower, upper, amplitude, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn emission_rates<'py>(
    py: Python<'py>,
    rho: &Bound<'py, PyAny>,
    blocks: &Bound<'py, PyAny>,
    member_offsets: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    amplitude: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rho, shape) = c64_3("rho", rho)?;
    let blocks = indices1("blocks", blocks)?;
    let member_offsets = indices1("member_offsets", member_offsets)?;
    let lower = indices1("lower", lower)?;
    let upper = indices1("upper", upper)?;
    let amplitude = copy1::<Complex64>("amplitude", amplitude, "complex128")?;
    let out = py
        .detach(|| {
            emission::rates(
                &rho,
                shape,
                &blocks,
                &member_offsets,
                &lower,
                &upper,
                &amplitude,
                threads,
            )
        })
        .map_err(quantum_err)?;
    Ok(PyArray1::from_vec(py, out))
}

type Modes<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<Complex64>>,
);

fn mode_scalar(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<f64> {
    arg.extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a real scalar")))
}

/// Project per-call yields onto flattened lab-frame modes from the group CSR.
#[pyfunction]
#[pyo3(name = "quantum_emission_modes")]
#[pyo3(signature = (group_offsets, matrix_offsets, members, kinds, amplitude, eigenvalues, right, left, hbar_v, exponents, yields, denom, kinematic, sigma_gamma_rel, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn emission_modes<'py>(
    py: Python<'py>,
    group_offsets: &Bound<'py, PyAny>,
    matrix_offsets: &Bound<'py, PyAny>,
    members: &Bound<'py, PyAny>,
    kinds: &Bound<'py, PyAny>,
    amplitude: &Bound<'py, PyAny>,
    eigenvalues: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    left: &Bound<'py, PyAny>,
    hbar_v: &Bound<'py, PyAny>,
    exponents: &Bound<'py, PyAny>,
    yields: &Bound<'py, PyAny>,
    denom: &Bound<'py, PyAny>,
    kinematic: &Bound<'py, PyAny>,
    sigma_gamma_rel: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Modes<'py>> {
    let group_offsets = indices1("group_offsets", group_offsets)?;
    let matrix_offsets = indices1("matrix_offsets", matrix_offsets)?;
    let members = indices1("members", members)?;
    let kinds = indices1("kinds", kinds)?;
    let amplitude = copy1::<Complex64>("amplitude", amplitude, "complex128")?;
    let eigenvalues = copy1::<Complex64>("eigenvalues", eigenvalues, "complex128")?;
    let right = copy1::<Complex64>("right", right, "complex128")?;
    let left = copy1::<Complex64>("left", left, "complex128")?;
    let hbar_v = copy1::<f64>("hbar_v", hbar_v, "float64")?;
    let exponents = copy1::<f64>("exponents", exponents, "float64")?;
    let yields = copy1::<f64>("yields", yields, "float64")?;
    let denom = mode_scalar("denom", denom)?;
    let kinematic = mode_scalar("kinematic", kinematic)?;
    let sigma_gamma_rel = mode_scalar("sigma_gamma_rel", sigma_gamma_rel)?;
    let modes = py
        .detach(|| {
            let inputs = emission::ModeInputs {
                group_offsets: &group_offsets,
                matrix_offsets: &matrix_offsets,
                members: &members,
                kinds: &kinds,
                amplitude: &amplitude,
                eigenvalues: &eigenvalues,
                right: &right,
                left: &left,
                hbar_v: &hbar_v,
                exponents: &exponents,
            };
            inputs.pack(&yields, denom, kinematic, sigma_gamma_rel, threads)
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        PyArray1::from_iter(py, group_offsets.into_iter().map(|offset| offset as i64)),
        PyArray1::from_iter(py, modes.masks.into_iter().map(|mask| mask as i64)),
        PyArray1::from_vec(py, modes.centre),
        PyArray1::from_vec(py, modes.hwhm),
        PyArray1::from_vec(py, modes.sigma),
        PyArray1::from_vec(py, modes.weights.into_flattened()),
    ))
}

type Spectra<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Line, capture and free-free spectra from flattened group modes and weights.
#[pyfunction]
#[pyo3(name = "quantum_emission_kind_spectra")]
#[pyo3(signature = (energies, group_offsets, kind_masks, centre, hwhm, sigma, weights, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn emission_kind_spectra<'py>(
    py: Python<'py>,
    energies: &Bound<'py, PyAny>,
    group_offsets: &Bound<'py, PyAny>,
    kind_masks: &Bound<'py, PyAny>,
    centre: &Bound<'py, PyAny>,
    hwhm: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Spectra<'py>> {
    let energies = copy1::<f64>("energies", energies, "float64")?;
    let group_offsets = indices1("group_offsets", group_offsets)?;
    let kind_masks = indices1("kind_masks", kind_masks)?;
    let centre = copy1::<f64>("centre", centre, "float64")?;
    let hwhm = copy1::<f64>("hwhm", hwhm, "float64")?;
    let sigma = copy1::<f64>("sigma", sigma, "float64")?;
    let weights = copy1::<Complex64>("weights", weights, "complex128")?;
    let (weights, tail) = weights.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err(
            "weights must have three entries per mode",
        ));
    }
    let [line, capture, free_free] = py
        .detach(|| {
            emission::kind_spectra(
                &energies,
                &group_offsets,
                &kind_masks,
                &centre,
                &hwhm,
                &sigma,
                weights,
                threads,
            )
        })
        .map_err(quantum_err)?;
    Ok((
        PyArray1::from_vec(py, line),
        PyArray1::from_vec(py, capture),
        PyArray1::from_vec(py, free_free),
    ))
}

fn expect_shape<const D: usize>(
    name: &str,
    actual: [usize; D],
    expected: [usize; D],
) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{name} has shape {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn density_array(
    name: &str,
    arg: &Bound<'_, PyAny>,
    expected: [usize; 3],
) -> PyResult<Vec<Complex<f64>>> {
    let (values, actual) = c64_3(name, arg)?;
    expect_shape(name, actual, expected)?;
    Ok(values)
}

/// Slot-restricted planar density operators and cached FFT plans for one basis.
#[pyclass(frozen, module = "pyrite._native", name = "QuantumDensityStepper")]
struct PyDensityStepper {
    stepper: density::DensityStepper,
}

#[pymethods]
impl PyDensityStepper {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        active: &Bound<'_, PyAny>,
        rest: &Bound<'_, PyAny>,
        keep: &Bound<'_, PyAny>,
        to_grid: &Bound<'_, PyAny>,
        from_grid: &Bound<'_, PyAny>,
        rest_grid: &Bound<'_, PyAny>,
        loss: &Bound<'_, PyAny>,
        cell_kernel: &Bound<'_, PyAny>,
        wave_gram: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (to_grid, [n_cells, n_grid, n]) = c64_3("to_grid", to_grid)?;
        if n_cells == 0 || n_grid == 0 {
            return Err(quantum_err(QuantumError::DensityInput(
                "to_grid needs positive cell and grid dimensions",
            )));
        }
        let active = indices1("active", active)?;
        let rest = indices1("rest", rest)?;
        let (keep, shape) = bool_2("keep", keep)?;
        expect_shape("keep", shape, [n_cells, n])?;
        let ops = density::JumpOperators {
            to_grid,
            from_grid: density_array("from_grid", from_grid, [n_cells, n, n_grid])?,
            rest_grid: density_array("rest_grid", rest_grid, [n_cells, n_grid, rest.len()])?,
            loss: density_array("loss", loss, [n_cells, n, n])?,
            cell_kernel: density_array("cell_kernel", cell_kernel, [n_cells, n_grid, n_grid])?,
            wave_gram: density_array("wave_gram", wave_gram, [n_cells, n_grid, n_grid])?,
            keep,
            active,
            rest,
        };
        let dims = coherence::GridDims { n_cells, n_grid, n };
        let stepper = py
            .detach(move || density::DensityStepper::new(dims, ops))
            .map_err(quantum_err)?;
        Ok(Self { stepper })
    }

    /// Evolve a copied density and return it with accumulated free and overflow flux.
    #[pyo3(signature = (half, rho, dz, scale, n_steps, threads = 1, *, with_source = false))]
    #[allow(clippy::too_many_arguments)]
    fn steps<'py>(
        &self,
        py: Python<'py>,
        half: &Bound<'py, PyAny>,
        rho: &Bound<'py, PyAny>,
        dz: f64,
        scale: f64,
        n_steps: i64,
        threads: i64,
        with_source: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shape = self.stepper.density_shape();
        let half = density_array("half", half, shape)?;
        let rho = density_array("rho", rho, shape)?;
        let n_steps = usize::try_from(n_steps)
            .map_err(|_| PyValueError::new_err("n_steps must be a non-negative integer"))?;
        let threads = threads_arg(threads)?;
        let result = py
            .detach(move || {
                self.stepper
                    .steps(&half, rho, dz, scale, n_steps, threads, with_source)
            })
            .map_err(quantum_err)?;
        let rho = Array3::from_shape_vec(shape, result.rho)
            .map_err(|err| PyValueError::new_err(format!("rho: {err}")))?
            .into_pyarray(py);
        let [cells, slots] = self.stepper.free_shape();
        let free = crate::common::matrix(py, cells, slots, result.free)?;
        if let Some(source) = result.source {
            let source = Array3::from_shape_vec(shape, source)
                .map_err(|err| PyValueError::new_err(format!("source: {err}")))?
                .into_pyarray(py);
            Ok((rho, free, result.overflow, source)
                .into_pyobject(py)?
                .into_any())
        } else {
            Ok((rho, free, result.overflow).into_pyobject(py)?.into_any())
        }
    }
}

/// A C-contiguous 1-D bool array as an owned vector, or a `ValueError` naming
/// the argument.
fn bool_1(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let array = arg
        .cast::<PyArray1<bool>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D bool array")))?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D bool array"
        )));
    }
    Ok(array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .as_slice()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?
        .to_vec())
}

/// Split-step batch stepper of the axial MCWF CPU loop, one grid per
/// instance: it owns the potential phase, the grid shape, the norm scale
/// `area / cells` and the cached 2-D FFT plans.
///
/// `advance` copies its inputs, releases the GIL with `py.detach` and returns
/// new arrays `(lagged, steps, norms)`; it never calls back into Python.
#[pyclass(frozen, module = "pyrite._native", name = "AxialStepper")]
struct PyAxialStepper {
    stepper: axial_step::AxialStepper,
}

#[pymethods]
impl PyAxialStepper {
    #[new]
    #[pyo3(signature = (potential_phase, nx, ny, area, cells))]
    fn new(
        py: Python<'_>,
        potential_phase: &Bound<'_, PyAny>,
        nx: i64,
        ny: i64,
        area: f64,
        cells: f64,
    ) -> PyResult<Self> {
        let (phase, shape) = copy2::<Complex64>("potential_phase", potential_phase, "complex128")?;
        let nx = usize::try_from(nx)
            .map_err(|_| PyValueError::new_err("nx must be a non-negative integer"))?;
        let ny = usize::try_from(ny)
            .map_err(|_| PyValueError::new_err("ny must be a non-negative integer"))?;
        if shape != [nx, ny] {
            return Err(PyValueError::new_err(format!(
                "potential_phase must have shape ({nx}, {ny}), got {shape:?}"
            )));
        }
        let phase: Vec<Complex<f64>> = phase.iter().map(|c| Complex::new(c.re, c.im)).collect();
        let stepper = py
            .detach(move || axial_step::AxialStepper::new(phase, nx, ny, area, cells))
            .map_err(axial_err)?;
        Ok(Self { stepper })
    }

    /// Advance the live electrons by up to `max_steps` depth steps, stopping
    /// after the first step at which any live electron has
    /// `norm <= threshold`. Returns `(lagged, steps, norms)`.
    #[pyo3(signature = (lagged, full, live, thresholds, max_steps, threads = 1))]
    #[allow(clippy::too_many_arguments)]
    fn advance<'py>(
        &self,
        py: Python<'py>,
        lagged: &Bound<'py, PyAny>,
        full: &Bound<'py, PyAny>,
        live: &Bound<'py, PyAny>,
        thresholds: &Bound<'py, PyAny>,
        max_steps: i64,
        threads: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (lagged_v, shape) = c64_3("lagged", lagged)?;
        let [electrons, nx, ny] = shape;
        let grid = self.stepper.shape();
        if [nx, ny] != grid {
            return Err(PyValueError::new_err(format!(
                "lagged must have shape (B, {}, {}), got {shape:?}",
                grid[0], grid[1]
            )));
        }
        let (full_v, full_shape) = c64_3("full", full)?;
        if full_shape != shape {
            return Err(PyValueError::new_err(format!(
                "full must have shape {shape:?}, got {full_shape:?}"
            )));
        }
        let live_v = bool_1("live", live)?;
        if live_v.len() != electrons {
            return Err(PyValueError::new_err(format!(
                "live must have length {electrons}, got {}",
                live_v.len()
            )));
        }
        let thresholds_v = copy1::<f64>("thresholds", thresholds, "float64")?;
        if thresholds_v.len() != electrons {
            return Err(PyValueError::new_err(format!(
                "thresholds must have length {electrons}, got {}",
                thresholds_v.len()
            )));
        }
        let max_steps = usize::try_from(max_steps)
            .map_err(|_| PyValueError::new_err("max_steps must be a non-negative integer"))?;
        let threads = threads_arg(threads)?;
        let result = py
            .detach(move || {
                self.stepper.advance(
                    lagged_v,
                    &full_v,
                    &live_v,
                    &thresholds_v,
                    max_steps,
                    threads,
                )
            })
            .map_err(axial_err)?;
        let lagged = Array3::from_shape_vec(shape, result.lagged)
            .map_err(|err| PyValueError::new_err(format!("lagged: {err}")))?
            .into_pyarray(py);
        let norms = PyArray1::from_vec(py, result.norms);
        Ok((lagged, result.steps, norms).into_pyobject(py)?.into_any())
    }
}

fn copy2<T: Element + Clone>(
    name: &str,
    arg: &Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<(Vec<T>, [usize; 2])> {
    let array = arg
        .cast::<PyArray2<T>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2-D {dtype} array")))?;
    let shape = [array.shape()[0], array.shape()[1]];
    let array = array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?;
    Ok((crate::common::owned(name, &array)?, shape))
}

fn complex_matrix<'py>(
    py: Python<'py>,
    shape: [usize; 2],
    values: Vec<Complex64>,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    Ok(Array2::from_shape_vec(shape, values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

/// Owned polar Fourier bases of one OAM disk and angular node count.
///
/// `ex` is the C-contiguous `(n_radial, n_theta, nx)` complex128 basis and
/// `ey` the `(n_radial, n_theta, ny)` one; both are copied into owned buffers
/// at construction. `values` interpolates a copied `(nx, ny)` spectrum onto
/// the polar nodes with the GIL released, returning a new `(n_radial,
/// n_theta)` complex128 array.
#[pyclass(frozen, module = "pyrite._native", name = "QuantumDiskInterpolator")]
struct PyDiskInterpolator {
    interpolator: disk::DiskInterpolator,
}

#[pymethods]
impl PyDiskInterpolator {
    #[new]
    fn new(py: Python<'_>, ex: &Bound<'_, PyAny>, ey: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (ex, ex_shape) = c64_3("ex", ex)?;
        let (ey, ey_shape) = c64_3("ey", ey)?;
        let [n_radial, n_theta, n_x] = ex_shape;
        if ey_shape[0] != n_radial || ey_shape[1] != n_theta {
            return Err(PyValueError::new_err(format!(
                "ey must share ex's radial and angular dimensions ({n_radial}, {n_theta}), \
                 got ({}, {})",
                ey_shape[0], ey_shape[1]
            )));
        }
        let dims = [n_radial, n_theta, n_x, ey_shape[2]];
        let interpolator = py
            .detach(move || disk::DiskInterpolator::new(ex, ey, dims))
            .map_err(quantum_err)?;
        Ok(Self { interpolator })
    }

    /// Interpolate a copied `(nx, ny)` spectrum; `threads` (default 1) is the
    /// rayon worker count and never changes the output bits.
    #[pyo3(signature = (spectrum, threads = 1))]
    fn values<'py>(
        &self,
        py: Python<'py>,
        spectrum: &Bound<'py, PyAny>,
        threads: i64,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let (spectrum, shape) = copy2::<Complex64>("spectrum", spectrum, "complex128")?;
        expect_shape("spectrum", shape, self.interpolator.spectrum_shape())?;
        let threads = threads_arg(threads)?;
        let values = py
            .detach(|| self.interpolator.values(&spectrum, threads))
            .map_err(quantum_err)?;
        let values: Vec<Complex64> = values.iter().map(|c| Complex64::new(c.re, c.im)).collect();
        complex_matrix(py, self.interpolator.shape(), values)
    }
}

/// Owned polar bases, node coordinates, radial weights and cached FFT plans
/// of one OAM disk projection (`montecarlo/channeling/vortex.py`).
///
/// `ex` is the C-contiguous `(n_radial, n_theta, nx)` complex128 Fourier
/// basis of the x node coordinates, `ey` the `(n_radial, n_theta, ny)` one of
/// the y coordinates, `x` and `y` the `(n_radial, n_theta)` float64 node
/// coordinates, `rho_weight` the `(n_radial,)` float64 radial weights and
/// `ells` the `(n_ell,)` int64 reported angular momenta; all are copied into
/// owned buffers at construction. `project` fuses the per-state observation
/// (grid FFT, disk interpolation, tilt phase, azimuthal FFT and the `|a|^2`
/// contraction) for a whole batch of states in one call, with the GIL released.
#[pyclass(frozen, module = "pyrite._native", name = "QuantumVortexProjector")]
struct PyVortexProjector {
    projector: vortex::VortexProjector,
}

#[pymethods]
impl PyVortexProjector {
    #[new]
    #[pyo3(signature = (ex, ey, x, y, rho_weight, ells))]
    fn new(
        py: Python<'_>,
        ex: &Bound<'_, PyAny>,
        ey: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        rho_weight: &Bound<'_, PyAny>,
        ells: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ex, ex_shape) = c64_3("ex", ex)?;
        let (ey, ey_shape) = c64_3("ey", ey)?;
        let (x, x_shape) = copy2::<f64>("x", x, "float64")?;
        let (y, y_shape) = copy2::<f64>("y", y, "float64")?;
        let rho_weight = copy1::<f64>("rho_weight", rho_weight, "float64")?;
        let ells = copy1::<i64>("ells", ells, "int64")?;
        let [n_radial, n_theta, _] = ex_shape;
        if ey_shape[0] != n_radial || ey_shape[1] != n_theta {
            return Err(PyValueError::new_err(format!(
                "ey must share ex's radial and angular dimensions ({n_radial}, {n_theta}), \
                 got ({}, {})",
                ey_shape[0], ey_shape[1]
            )));
        }
        if x_shape != [n_radial, n_theta] || y_shape != [n_radial, n_theta] {
            return Err(PyValueError::new_err(format!(
                "x and y must have shape ({n_radial}, {n_theta}), got {x_shape:?} and {y_shape:?}"
            )));
        }
        let projector = py
            .detach(move || {
                vortex::VortexProjector::new(ex, ey, x, y, rho_weight, ells, [n_radial, n_theta])
            })
            .map_err(quantum_err)?;
        Ok(Self { projector })
    }

    /// Project a batch of states: `P_l` of every state as a new `(B, n_ell)`
    /// float64 array. `phis` is the C-contiguous `(B, nx, ny)` complex128
    /// batch of states and `tilts` the `(B, 2)` float64 carrier tilts;
    /// `threads` (default 1) is the rayon worker count and never changes the
    /// output bits.
    #[pyo3(signature = (phis, tilts, threads = 1))]
    fn project<'py>(
        &self,
        py: Python<'py>,
        phis: &Bound<'py, PyAny>,
        tilts: &Bound<'py, PyAny>,
        threads: i64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (phis, shape) = c64_3("phis", phis)?;
        let [states, nx, ny] = shape;
        let grid = self.projector.grid_shape();
        if [nx, ny] != grid {
            return Err(PyValueError::new_err(format!(
                "phis must have shape (B, {}, {}), got {shape:?}",
                grid[0], grid[1]
            )));
        }
        let (tilts, tilts_shape) = copy2::<f64>("tilts", tilts, "float64")?;
        expect_shape("tilts", tilts_shape, [states, 2])?;
        let threads = threads_arg(threads)?;
        let (tilts, _) = tilts.as_chunks::<2>();
        let out = py
            .detach(|| self.projector.project(&phis, tilts, threads))
            .map_err(quantum_err)?;
        crate::common::matrix(py, states, self.projector.n_ell(), out)
    }
}

/// Build the planar Bloch Hamiltonian for one wavevector.
#[pyfunction]
#[pyo3(name = "quantum_bloch_hamiltonian")]
fn bloch_hamiltonian<'py>(
    py: Python<'py>,
    orders: &Bound<'py, PyAny>,
    potential: &Bound<'py, PyAny>,
    g: f64,
    kinetic_scale: f64,
    kappa: f64,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let orders = copy1::<i64>("orders", orders, "int64")?;
    let potential = copy1::<Complex64>("potential", potential, "complex128")?;
    let n = orders.len();
    let values = py
        .detach(move || bloch::hamiltonian(&orders, &potential, g, kinetic_scale, kappa))
        .map_err(quantum_err)?;
    complex_matrix(py, [n, n], values)
}

type BasisArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<Complex64>>);

/// Build and diagonalize planar Bloch Hamiltonians in block order.
#[pyfunction]
#[pyo3(name = "quantum_bloch_basis", signature = (orders, potential, g, kinetic_scale, kappa, threads = 1))]
fn bloch_basis<'py>(
    py: Python<'py>,
    orders: &Bound<'py, PyAny>,
    potential: &Bound<'py, PyAny>,
    g: f64,
    kinetic_scale: f64,
    kappa: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<BasisArrays<'py>> {
    let orders = copy1::<i64>("orders", orders, "int64")?;
    let potential = copy1::<Complex64>("potential", potential, "complex128")?;
    let kappa = copy1::<f64>("kappa", kappa, "float64")?;
    let threads = threads_arg(threads)?;
    let (cells, n) = (kappa.len(), orders.len());
    let result = py
        .detach(move || bloch::basis(&orders, &potential, g, kinetic_scale, &kappa, threads))
        .map_err(quantum_err)?;
    let energies = crate::common::matrix(py, cells, n, result.energies)?;
    let vectors = Array3::from_shape_vec([cells, n, n], result.vectors)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py);
    Ok((energies, vectors))
}

/// The general Hermitian eigensolve's tuning. Benchmarked against
/// `np.linalg.eigh` at the production axial sizes (`(2*9+1)^2 = 361` through
/// `(2*14+1)^2 = 841`): tridiagonal QR is the faster solve below 192 and
/// divide and conquer is faster and equally accurate (within 31 ULP of
/// `np.linalg.eigh` either way) at or above it, so the threshold stays 192.
const HERMITIAN_EIGH: bloch::EighParams = bloch::EighParams {
    recursion_threshold: 192,
    par: bloch::Par::Seq,
};

/// Hermitian eigendecomposition of one C-contiguous `(n, n)` complex128
/// matrix, like `np.linalg.eigh`: ascending eigenvalues and the eigenvectors
/// as columns of a new `(n, n)` complex128 array.
///
/// `matrix` is copied into an owned buffer before the GIL is released with
/// `py.detach`. `threads` (default 1) is validated but never changes the
/// output: faer is built without its `rayon` feature, so the solve runs with
/// `Par::Seq` and is bit-identical for any thread count.
type EighArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<Complex64>>);

#[pyfunction]
#[pyo3(name = "quantum_hermitian_eigh", signature = (matrix, threads = 1))]
fn hermitian_eigh<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<EighArrays<'py>> {
    let (values, [rows, cols]) = copy2::<Complex64>("matrix", matrix, "complex128")?;
    if rows != cols {
        return Err(PyValueError::new_err("matrix must be square"));
    }
    threads_arg(threads)?;
    let (energies, vectors) = py
        .detach(move || bloch::hermitian_eigh(&values, rows, HERMITIAN_EIGH))
        .map_err(quantum_err)?;
    let vectors: Vec<Complex64> = vectors.iter().map(|c| Complex64::new(c.re, c.im)).collect();
    Ok((
        PyArray1::from_vec(py, energies),
        complex_matrix(py, [rows, cols], vectors)?,
    ))
}

/// The values-only Hermitian eigensolve's tuning. Benchmarked at the
/// production axial catalog size (`(2*12+1)^2 = 625`): tridiagonal QR and
/// divide and conquer are tied (0.061 s best of 15 each, sequential faer),
/// so the threshold stays 192 as in `HERMITIAN_EIGH`.
const HERMITIAN_EIGVALSH: bloch::EighParams = bloch::EighParams {
    recursion_threshold: 192,
    par: bloch::Par::Seq,
};

/// Ascending eigenvalues only of one C-contiguous `(n, n)` complex128
/// Hermitian matrix, like `np.linalg.eigvalsh`.
///
/// `matrix` is copied into an owned buffer before the GIL is released with
/// `py.detach`. `threads` (default 1) is validated but never changes the
/// output: faer is built without its `rayon` feature, so the solve runs with
/// `Par::Seq` and is bit-identical for any thread count.
#[pyfunction]
#[pyo3(name = "quantum_hermitian_eigvalsh", signature = (matrix, threads = 1))]
fn hermitian_eigvalsh<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (values, [rows, cols]) = copy2::<Complex64>("matrix", matrix, "complex128")?;
    if rows != cols {
        return Err(PyValueError::new_err("matrix must be square"));
    }
    threads_arg(threads)?;
    let energies = py
        .detach(move || bloch::hermitian_eigvalsh(&values, rows, HERMITIAN_EIGVALSH))
        .map_err(quantum_err)?;
    Ok(PyArray1::from_vec(py, energies))
}

/// Concurrent batched Hermitian eigensolve of one-size matrices.
///
/// `matrices` is the C-contiguous `(count, n, n)` complex128 batch and
/// `want_vectors` its `(count,)` bool flags: problem `i` runs the sequential
/// `quantum_hermitian_eigh` when its flag is set and
/// `quantum_hermitian_eigvalsh` otherwise, each on its own rayon task, so
/// every result is bit-identical to the single-matrix call on the same
/// matrix. Returns `(energies, vectors)`: ascending eigenvalues as a
/// `(count, n)` float64 array and the row-major `(count, n, n)` complex128
/// eigenvector blocks, zeroed for the values-only problems. Every input is
/// copied into an owned buffer before the GIL is released with `py.detach`.
/// `threads` (default 1) is the rayon worker count; `threads=1` runs inline
/// without a pool and never changes the output bits.
type EighBatchArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<Complex64>>);

#[pyfunction]
#[pyo3(name = "quantum_hermitian_eigh_batch", signature = (matrices, want_vectors, threads = 1))]
fn hermitian_eigh_batch<'py>(
    py: Python<'py>,
    matrices: &Bound<'py, PyAny>,
    want_vectors: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<EighBatchArrays<'py>> {
    let (values, [count, rows, cols]) = c64_3("matrices", matrices)?;
    if rows != cols {
        return Err(PyValueError::new_err("matrices must be square"));
    }
    let flags = bool_1("want_vectors", want_vectors)?;
    if flags.len() != count {
        return Err(PyValueError::new_err(format!(
            "want_vectors must have length {count}, got {}",
            flags.len()
        )));
    }
    let threads = threads_arg(threads)?;
    let results = py
        .detach(move || {
            axial_catalog::eigh_batch(&values, count, rows, &flags, HERMITIAN_EIGH, threads)
        })
        .map_err(quantum_err)?;
    let n = rows;
    let mut energies = Vec::with_capacity(count * n);
    let mut vectors = vec![Complex::new(0.0, 0.0); count * n * n];
    for (i, result) in results.iter().enumerate() {
        energies.extend_from_slice(&result.energies);
        if !result.vectors.is_empty() {
            vectors[i * n * n..(i + 1) * n * n].copy_from_slice(&result.vectors);
        }
    }
    let vectors: Vec<Complex64> = vectors.iter().map(|c| Complex64::new(c.re, c.im)).collect();
    Ok((
        crate::common::matrix(py, count, n, energies)?,
        Array3::from_shape_vec([count, n, n], vectors)
            .map_err(|err| PyValueError::new_err(err.to_string()))?
            .into_pyarray(py),
    ))
}

/// Native orbital synthesis of every catalog level on a real-space grid.
///
/// `x` and `y` are the `(nx,)` and `(ny,)` float64 sample coordinates about
/// the string, `inside` the C-contiguous `(nx, ny)` bool Wigner–Seitz mask,
/// `kx` and `ky` the `(n_basis,)` float64 plane-wave wavevectors,
/// `coefficients` the C-contiguous `(n_basis, n_states)` complex128
/// eigenvector matrix, `offsets` the `levels + 1` int64 level boundaries
/// into the state axis, and `area` the cell area [angstrom^2]. State `s` of a
/// level is `psi_s(x_i, y_j) = sum_b exp(i x_i kx_b) c_{b s} exp(i y_j ky_b)
/// / sqrt(area)` inside the cell and zero outside. Returns a list of
/// `(n_states, nx, ny)` complex128 arrays, one per level, parallel over
/// states with bits independent of `threads` (default 1; `threads=1` runs
/// inline without a pool). Every input is copied into an owned buffer before
/// the GIL is released with `py.detach`.
#[pyfunction]
#[pyo3(name = "quantum_axial_orbitals", signature = (x, y, inside, kx, ky, coefficients, offsets, area, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn axial_orbitals<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    inside: &Bound<'py, PyAny>,
    kx: &Bound<'py, PyAny>,
    ky: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    area: f64,
    threads: i64,
) -> PyResult<Bound<'py, PyList>> {
    let x = copy1::<f64>("x", x, "float64")?;
    let y = copy1::<f64>("y", y, "float64")?;
    let (inside, inside_shape) = bool_2("inside", inside)?;
    let kx = copy1::<f64>("kx", kx, "float64")?;
    let ky = copy1::<f64>("ky", ky, "float64")?;
    let (coefficients, _) = copy2::<Complex64>("coefficients", coefficients, "complex128")?;
    let offsets = indices1("offsets", offsets)?;
    let threads = threads_arg(threads)?;
    let nx = x.len();
    let ny = y.len();
    if inside_shape != [nx, ny] {
        return Err(PyValueError::new_err(format!(
            "inside must have shape ({nx}, {ny}), got {inside_shape:?}"
        )));
    }
    let coefficients: Vec<Complex<f64>> = coefficients
        .iter()
        .map(|c| Complex::new(c.re, c.im))
        .collect();
    let levels = py
        .detach({
            let offsets = offsets.clone();
            move || {
                axial_catalog::axial_orbitals(
                    &x,
                    &y,
                    &inside,
                    &kx,
                    &ky,
                    &coefficients,
                    &offsets,
                    area,
                    threads,
                )
            }
        })
        .map_err(quantum_err)?;
    let list = PyList::empty(py);
    for (level, values) in levels.iter().enumerate() {
        let n_states = offsets[level + 1] - offsets[level];
        let values: Vec<Complex64> = values.iter().map(|c| Complex64::new(c.re, c.im)).collect();
        let array = Array3::from_shape_vec((n_states, nx, ny), values)
            .map_err(|err| PyValueError::new_err(format!("orbitals: {err}")))?
            .into_pyarray(py);
        list.append(array)?;
    }
    Ok(list)
}

/// Evaluate the complex-double matrix exponential.
#[pyfunction]
#[pyo3(name = "quantum_expm")]
fn matrix_exponential<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let (values, [rows, cols]) = copy2::<Complex64>("matrix", matrix, "complex128")?;
    if rows != cols {
        return Err(PyValueError::new_err("matrix must be square"));
    }
    let result = py
        .detach(move || expm::expm(&values, rows))
        .map_err(quantum_err)?;
    complex_matrix(py, [rows, cols], result)
}

/// Assemble the no-jump half-step matrices of the retained Bloch subspace.
#[pyfunction]
#[pyo3(name = "quantum_density_propagators", signature = (energies, vectors, keep, loss, dz, hbar_v, scale, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn density_propagators<'py>(
    py: Python<'py>,
    energies: &Bound<'py, PyAny>,
    vectors: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    loss: &Bound<'py, PyAny>,
    dz: f64,
    hbar_v: f64,
    scale: f64,
    threads: i64,
) -> PyResult<Bound<'py, PyArray3<Complex64>>> {
    let (vectors, shape) = c64_3("vectors", vectors)?;
    let [cells, n, cols] = shape;
    expect_shape("vectors", shape, [cells, n, n])?;
    let (energies, energy_shape) = copy2::<f64>("energies", energies, "float64")?;
    let (keep, keep_shape) = bool_2("keep", keep)?;
    let (loss, loss_shape) = copy2::<Complex64>("loss", loss, "complex128")?;
    expect_shape("energies", energy_shape, [cells, n])?;
    expect_shape("keep", keep_shape, [cells, n])?;
    expect_shape("loss", loss_shape, [n, cols])?;
    let threads = threads_arg(threads)?;
    let result = py
        .detach(move || {
            let basis = propagator::PropagatorBasis {
                shape,
                energies: &energies,
                vectors: &vectors,
                keep: &keep,
                loss: &loss,
            };
            propagator::half_steps(basis, dz, hbar_v, scale, threads)
        })
        .map_err(quantum_err)?;
    Ok(Array3::from_shape_vec(shape, result)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

/// A non-negative `i64` argument as `usize`, or a `ValueError` naming it.
fn count_arg(name: &str, value: i64) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} must be a non-negative integer")))
}

/// `MCWFSolver.run` of `montecarlo/channeling/mcwf.py`: the whole planar MCWF
/// per-electron loop in one call.
///
/// `orders` is the plane-wave band `-H..H`, `potential` the profile's Fourier
/// coefficients, `g` and `kappa` the reciprocal period and Bloch wavevectors,
/// and `loss` the `(n, n)` Toeplitz of `C(x, x)`. `channel_counts`,
/// `channel_roots` and `channel_vectors` are the kept jump channels per Bloch
/// residue (row-major `(n, k)` eigenvector blocks). `entry_mode` selects the
/// entry form: 0 samples the `lattice`/`lattice_weights` momenta, 1 samples
/// the `mixture_blocks`/`mixture_vectors`/`mixture_weights` components (the
/// last weight is the out-of-band flux). The remaining scalars are the run
/// arguments of `MCWFSolver.run`; `m_e_eV`, `hbarc_eV_ang` and
/// `hbar2_2m_eV_ang2` are the electron rest energy, `hbar c` and
/// `hbar^2 / 2 m_e` used for the reprojection schedule.
///
/// Every input is copied into an owned buffer before the GIL is released with
/// `py.detach`; the kernel never calls back into Python and never panics on
/// bad input (every failure is a `ValueError` naming the argument). Returns
/// `(stats, events, final)`: `stats` is the ten recorded histories `(z,
/// kinetic_energy, band_populations, band_populations_sem, bound_population,
/// bound_population_sem, trace, free_flux, overflow_flux,
/// reprojection_flux)` with the band arrays shaped `(n_rec, n)`, `events` is
/// `(dechanneled_energy, dechanneled_depth, dechanneled_electron, entry_flux,
/// jumps)`, and `final` is the unnormalized final density `(cells, n, n)`.
#[pyfunction]
#[pyo3(name = "quantum_mcwf_run")]
#[pyo3(signature = (orders, potential, g, kappa, loss, channel_counts, channel_roots, channel_vectors, entry_mode, lattice, lattice_weights, mixture_blocks, mixture_vectors, mixture_weights, n_electrons, steps, dz, seed, first_electron, record_every, energy_eV, hbar_v0, stopping_eV_per_ang, reprojection_tolerance, cutoff_eV, barrier_eV, m_e_eV, hbarc_eV_ang, hbar2_2m_eV_ang2, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(non_snake_case)]
fn mcwf_run<'py>(
    py: Python<'py>,
    orders: &Bound<'py, PyAny>,
    potential: &Bound<'py, PyAny>,
    g: f64,
    kappa: &Bound<'py, PyAny>,
    loss: &Bound<'py, PyAny>,
    channel_counts: &Bound<'py, PyAny>,
    channel_roots: &Bound<'py, PyAny>,
    channel_vectors: &Bound<'py, PyAny>,
    entry_mode: i64,
    lattice: &Bound<'py, PyAny>,
    lattice_weights: &Bound<'py, PyAny>,
    mixture_blocks: &Bound<'py, PyAny>,
    mixture_vectors: &Bound<'py, PyAny>,
    mixture_weights: &Bound<'py, PyAny>,
    n_electrons: i64,
    steps: i64,
    dz: f64,
    seed: i64,
    first_electron: i64,
    record_every: i64,
    energy_eV: f64,
    hbar_v0: f64,
    stopping_eV_per_ang: f64,
    reprojection_tolerance: f64,
    cutoff_eV: f64,
    barrier_eV: f64,
    m_e_eV: f64,
    hbarc_eV_ang: f64,
    hbar2_2m_eV_ang2: f64,
    threads: i64,
) -> PyResult<Bound<'py, PyAny>> {
    // Copy every input into owned buffers while holding the GIL.
    let orders = copy1::<i64>("orders", orders, "int64")?;
    let potential = copy1::<Complex64>("potential", potential, "complex128")?;
    let kappa = copy1::<f64>("kappa", kappa, "float64")?;
    let (loss, loss_shape) = copy2::<Complex64>("loss", loss, "complex128")?;
    let channel_counts = indices1("channel_counts", channel_counts)?;
    let channel_roots = copy1::<f64>("channel_roots", channel_roots, "float64")?;
    let channel_vectors = copy1::<Complex64>("channel_vectors", channel_vectors, "complex128")?;
    let lattice = copy1::<i64>("lattice", lattice, "int64")?;
    let lattice_weights = copy1::<f64>("lattice_weights", lattice_weights, "float64")?;
    let mixture_blocks = indices1("mixture_blocks", mixture_blocks)?;
    let mixture_vectors = copy1::<Complex64>("mixture_vectors", mixture_vectors, "complex128")?;
    let mixture_weights = copy1::<f64>("mixture_weights", mixture_weights, "float64")?;
    let n_electrons = count_arg("n_electrons", n_electrons)?;
    let steps = count_arg("steps", steps)?;
    let record_every = count_arg("record_every", record_every)?;
    let entry_mode = u8::try_from(entry_mode)
        .ok()
        .filter(|&mode| mode <= 1)
        .ok_or_else(|| PyValueError::new_err("entry_mode must be 0 (lattice) or 1 (mixture)"))?;
    let threads = threads_arg(threads)?;
    let n = orders.len();
    if loss_shape != [n, n] {
        return Err(PyValueError::new_err(format!(
            "loss must have shape ({n}, {n}), got {loss_shape:?}"
        )));
    }
    let inputs = mcwf::McwfInputs {
        orders,
        potential: potential.iter().map(|c| Complex::new(c.re, c.im)).collect(),
        g,
        kappa,
        loss: loss.iter().map(|c| Complex::new(c.re, c.im)).collect(),
        channel_counts,
        channel_roots,
        channel_vectors: channel_vectors
            .iter()
            .map(|c| Complex::new(c.re, c.im))
            .collect(),
        entry_mode,
        lattice,
        lattice_weights,
        mixture_blocks,
        mixture_vectors: mixture_vectors
            .iter()
            .map(|c| Complex::new(c.re, c.im))
            .collect(),
        mixture_weights,
        n_electrons,
        steps,
        dz,
        seed: crate::common::bits(seed),
        first_electron: crate::common::bits(first_electron),
        record_every,
        energy_eV,
        hbar_v0,
        stopping: stopping_eV_per_ang,
        reprojection_tolerance,
        cutoff_eV,
        barrier_eV,
        m_e_eV,
        hbarc_eV_ang,
        hbar2_2m_eV_ang2,
        threads,
    };
    let outputs = py.detach(|| mcwf::run(&inputs)).map_err(quantum_err)?;
    let cells = inputs.kappa.len();
    let n_rec = outputs.z.len();
    let z = PyArray1::from_vec(py, outputs.z);
    let energy = PyArray1::from_vec(py, outputs.energy);
    let bands = crate::common::matrix(py, n_rec, n, outputs.bands)?;
    let bands_sem = crate::common::matrix(py, n_rec, n, outputs.bands_sem)?;
    let bound = PyArray1::from_vec(py, outputs.bound);
    let bound_sem = PyArray1::from_vec(py, outputs.bound_sem);
    let trace = PyArray1::from_vec(py, outputs.trace);
    let free = PyArray1::from_vec(py, outputs.free);
    let overflow = PyArray1::from_vec(py, outputs.overflow);
    let reprojection = PyArray1::from_vec(py, outputs.reprojection);
    let stats = (
        z,
        energy,
        bands,
        bands_sem,
        bound,
        bound_sem,
        trace,
        free,
        overflow,
        reprojection,
    );
    let event_energy = PyArray1::from_vec(py, outputs.event_energy);
    let event_depth = PyArray1::from_vec(py, outputs.event_depth);
    let event_owner = PyArray1::from_vec(py, outputs.event_owner);
    let entry_flux = outputs.entry_flux;
    let jumps = outputs.jumps as i64;
    let events = (event_energy, event_depth, event_owner, entry_flux, jumps);
    let final_density = Array3::from_shape_vec((cells, n, n), outputs.final_density)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py);
    Ok((stats, events, final_density).into_pyobject(py)?.into_any())
}

/// Register the quantum-channeling bindings in `pyrite._native`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(quantum_fft2, m)?)?;
    m.add_function(wrap_pyfunction!(quantum_fft_axis0, m)?)?;
    m.add_function(wrap_pyfunction!(coherence_transfer, m)?)?;
    m.add_function(wrap_pyfunction!(emission_rates, m)?)?;
    m.add_function(wrap_pyfunction!(emission_modes, m)?)?;
    m.add_function(wrap_pyfunction!(emission_kind_spectra, m)?)?;
    m.add_class::<PyDensityStepper>()?;
    m.add_class::<PyDiskInterpolator>()?;
    m.add_class::<PyAxialStepper>()?;
    m.add_class::<PyVortexProjector>()?;
    m.add_function(wrap_pyfunction!(build_axial_dissipator, m)?)?;
    m.add_class::<PyAxialTdsJump>()?;
    m.add_function(wrap_pyfunction!(bloch_hamiltonian, m)?)?;
    m.add_function(wrap_pyfunction!(bloch_basis, m)?)?;
    m.add_function(wrap_pyfunction!(hermitian_eigh, m)?)?;
    m.add_function(wrap_pyfunction!(hermitian_eigvalsh, m)?)?;
    m.add_function(wrap_pyfunction!(hermitian_eigh_batch, m)?)?;
    m.add_function(wrap_pyfunction!(axial_orbitals, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_exponential, m)?)?;
    m.add_function(wrap_pyfunction!(density_propagators, m)?)?;
    m.add_function(wrap_pyfunction!(mcwf_run, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_density, m)?)?;
    m.add_function(wrap_pyfunction!(planar_transitions, m)?)?;
    m.add_function(wrap_pyfunction!(planar_clusters, m)?)?;
    m.add_function(wrap_pyfunction!(planar_segment, m)?)?;
    m.add_function(wrap_pyfunction!(planar_spectrum, m)?)?;
    Ok(())
}

/// Assemble the electronic and TDS arrays of an axial dissipator with the GIL released.
#[pyfunction]
#[pyo3(name = "quantum_axial_dissipator")]
#[pyo3(signature = (shape, cells, period, hbar_v, density, q_nodes, q_weights, potentials,
                    displacements, tds_orders, tds_transforms, source_elements, source_data,
                    threads = 1))]
#[allow(clippy::too_many_arguments)]
fn build_axial_dissipator<'py>(
    py: Python<'py>,
    shape: [i64; 2],
    cells: [i64; 2],
    period: [f64; 2],
    hbar_v: f64,
    density: &Bound<'py, PyAny>,
    q_nodes: &Bound<'py, PyAny>,
    q_weights: &Bound<'py, PyAny>,
    potentials: &Bound<'py, PyAny>,
    displacements: &Bound<'py, PyAny>,
    tds_orders: &Bound<'py, PyAny>,
    tds_transforms: &Bound<'py, PyAny>,
    source_elements: &Bound<'py, PyAny>,
    source_data: &Bound<'py, PyAny>,
    threads: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let [nx, ny] = shape.map(|n| usize::try_from(n).unwrap_or(0));
    let grid = axial_dissipator::Grid::new(
        [nx, ny],
        cells.map(|n| usize::try_from(n).unwrap_or(0)),
        period,
    )
    .map_err(PyValueError::new_err)?;
    let (density, density_shape) = copy2::<Complex64>("density", density, "complex128")?;
    let density: Vec<_> = density
        .into_iter()
        .map(|v| Complex::new(v.re, v.im))
        .collect();
    let q_nodes = copy1::<f64>("q_nodes", q_nodes, "float64")?;
    let node_count = q_nodes.len();
    let q_weights = copy1::<f64>("q_weights", q_weights, "float64")?;
    let displacements = copy1::<f64>("displacements", displacements, "float64")?;
    let elements = displacements.len();
    let potential_array = potentials
        .cast::<PyArray3<f64>>()
        .map_err(|_| PyValueError::new_err("potentials must be a 3-D float64 array"))?;
    let dims = potential_array.shape();
    expect_shape(
        "potentials",
        [dims[0], dims[1], dims[2]],
        [elements, nx, ny],
    )?;
    let potentials = crate::common::owned(
        "potentials",
        &potential_array
            .try_readonly()
            .map_err(|err| PyValueError::new_err(format!("potentials: {err}")))?,
    )?;
    let (tds_orders, order_shape) = copy2::<i64>("tds_orders", tds_orders, "int64")?;
    expect_shape("tds_orders", order_shape, [order_shape[0], 2])?;
    let (tds_transforms, transforms_shape) =
        copy2::<f64>("tds_transforms", tds_transforms, "float64")?;
    expect_shape(
        "tds_transforms",
        transforms_shape,
        [elements, order_shape[0]],
    )?;
    let source_elements = copy1::<i64>("source_elements", source_elements, "int64")?;
    let (source_data, source_shape) = copy2::<f64>("source_data", source_data, "float64")?;
    expect_shape("source_data", source_shape, [source_elements.len(), 3])?;
    let threads = threads_arg(threads)?;

    let (el, tds) = py
        .detach(move || {
            axial_dissipator::build(
                &grid,
                hbar_v,
                &axial_dissipator::ElectronicInput {
                    density: &density,
                    density_shape,
                    q_nodes: &q_nodes,
                    q_weights: &q_weights,
                },
                &axial_dissipator::TdsInput {
                    potentials: &potentials,
                    displacements: &displacements,
                    tds_orders: tds_orders.as_chunks::<2>().0,
                    tds_transforms: &tds_transforms,
                    source_elements: &source_elements,
                    source_data: source_data.as_chunks::<3>().0,
                },
                threads,
            )
        })
        .map_err(PyValueError::new_err)?;

    let electronic = (
        crate::common::matrix(py, nx, ny, el.rate)?,
        complex_matrix(py, [nx, ny], el.density)?,
        crate::common::matrix(py, node_count, el.live, el.damping)?,
    );
    let base_shape = [tds.base_rates.len() / (nx * ny), nx, ny];
    let base_rates = Array3::from_shape_vec(base_shape, tds.base_rates)
        .map_err(|err| PyValueError::new_err(format!("tds_base_rates: {err}")))?
        .into_pyarray(py);
    let base_spectra = Array3::from_shape_vec(base_shape, tds.base_spectra)
        .map_err(|err| PyValueError::new_err(format!("tds_base_spectra: {err}")))?
        .into_pyarray(py);
    let phase_spectra = Array3::from_shape_vec([elements, nx, ny], tds.phase_spectra)
        .map_err(|err| PyValueError::new_err(format!("phase_spectra: {err}")))?
        .into_pyarray(py);
    let thermal = (
        crate::common::matrix(py, nx, ny, tds.grid_rate)?,
        crate::common::matrix(py, nx, ny, tds.sink_rate)?,
        base_rates,
        base_spectra,
        phase_spectra,
    );
    Ok((electronic, thermal).into_pyobject(py)?.into_any())
}

/// Cached FFT plans and annulus lattice for an axial TDS jump grid.
#[pyclass(frozen, module = "pyrite._native", name = "QuantumAxialTdsJump")]
struct PyAxialTdsJump {
    kernel: axial_dissipator::TdsJump,
}

/// Extract a two-entry argument with a named ValueError.
fn tds_pair<T>(name: &str, arg: &Bound<'_, PyAny>) -> PyResult<[T; 2]>
where
    for<'a, 'py> T: FromPyObject<'a, 'py>,
{
    arg.extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a pair of numbers")))
}

/// Copy either one displacement or a row-major batch of displacements.
fn tds_offsets(offsets: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, bool)> {
    if offsets.cast::<PyArray1<f64>>().is_ok() {
        let data = copy1::<f64>("offsets", offsets, "float64")?;
        expect_shape("offsets", [data.len()], [2])?;
        return Ok((data, true));
    }
    let (data, shape) = copy2::<f64>("offsets", offsets, "float64")?;
    expect_shape("offsets", shape, [shape[0], 2])?;
    Ok((data, false))
}

#[pymethods]
impl PyAxialTdsJump {
    #[new]
    fn new(py: Python<'_>, shape: &Bound<'_, PyAny>, extent: &Bound<'_, PyAny>) -> PyResult<Self> {
        let shape = tds_pair::<usize>("shape", shape)?;
        let extent = tds_pair("extent", extent)?;
        let kernel = py
            .detach(|| axial_dissipator::TdsJump::new(shape, extent))
            .map_err(PyValueError::new_err)?;
        Ok(Self { kernel })
    }

    /// Fine Fourier series of the density-weighted jump probability.
    #[pyo3(signature = (spectrum, density, position, displacement, threads = 1))]
    fn tds_weight_spectrum<'py>(
        &self,
        py: Python<'py>,
        spectrum: &Bound<'py, PyAny>,
        density: &Bound<'py, PyAny>,
        position: &Bound<'py, PyAny>,
        displacement: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = emission_threads)] threads: usize,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let (spectrum, shape) = copy2::<Complex64>("spectrum", spectrum, "complex128")?;
        expect_shape("spectrum", shape, self.kernel.shape())?;
        let (density, density_shape) = copy2::<f64>("density", density, "float64")?;
        expect_shape("density", density_shape, shape)?;
        let position = tds_pair("position", position)?;
        let displacement = displacement
            .extract()
            .map_err(|_| PyValueError::new_err("displacement must be a number"))?;
        let values = py
            .detach(|| {
                self.kernel.tds_weight_spectrum(
                    &spectrum,
                    &density,
                    position,
                    displacement,
                    threads,
                )
            })
            .map_err(PyValueError::new_err)?;
        complex_matrix(py, shape.map(|n| 2 * n), values)
    }

    /// Evaluate the weight of one or more displacement proposals.
    #[pyo3(signature = (coefficients, offsets, threads = 1))]
    fn tds_weight<'py>(
        &self,
        py: Python<'py>,
        coefficients: &Bound<'py, PyAny>,
        offsets: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = emission_threads)] threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (coefficients, shape) = copy2::<Complex64>("coefficients", coefficients, "complex128")?;
        let (offsets, _) = tds_offsets(offsets)?;
        let values = py
            .detach(|| {
                self.kernel
                    .tds_weight(&coefficients, shape, offsets.as_chunks::<2>().0, threads)
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, values))
    }

    /// Evaluate the conservative weight envelope of each displacement annulus.
    #[pyo3(signature = (coefficients, edges, threads = 1))]
    fn tds_weight_envelope<'py>(
        &self,
        py: Python<'py>,
        coefficients: &Bound<'py, PyAny>,
        edges: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = emission_threads)] threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (coefficients, shape) = copy2::<Complex64>("coefficients", coefficients, "complex128")?;
        let edges = copy1::<f64>("edges", edges, "float64")?;
        let values = py
            .detach(|| {
                self.kernel
                    .tds_weight_envelope(&coefficients, shape, &edges, threads)
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, values))
    }

    /// Evaluate one real phase grid, or a stack for a batch of offsets.
    #[pyo3(signature = (spectrum, position, displacement, offsets, threads = 1))]
    fn tds_phase<'py>(
        &self,
        py: Python<'py>,
        spectrum: &Bound<'py, PyAny>,
        position: &Bound<'py, PyAny>,
        displacement: &Bound<'py, PyAny>,
        offsets: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = emission_threads)] threads: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (spectrum, shape) = copy2::<Complex64>("spectrum", spectrum, "complex128")?;
        expect_shape("spectrum", shape, self.kernel.shape())?;
        let position = tds_pair("position", position)?;
        let displacement = displacement
            .extract()
            .map_err(|_| PyValueError::new_err("displacement must be a number"))?;
        let (offsets, single) = tds_offsets(offsets)?;
        let offsets = offsets.as_chunks::<2>().0;
        let values = py
            .detach(|| {
                self.kernel
                    .tds_phase(&spectrum, position, displacement, offsets, threads)
            })
            .map_err(PyValueError::new_err)?;
        let [nx, ny] = shape;
        if single {
            return Ok(crate::common::matrix(py, nx, ny, values)?.into_any());
        }
        Ok(Array3::from_shape_vec((offsets.len(), nx, ny), values)
            .map_err(|err| PyValueError::new_err(format!("offsets: {err}")))?
            .into_pyarray(py)
            .into_any())
    }
}

/// Reconstruct the planar Bloch density on a position grid with the GIL released.
#[pyfunction]
#[pyo3(name = "quantum_spatial_density")]
#[pyo3(signature = (x_ang, density, coefficients, orders, kappa_inv_ang, period_ang, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn spatial_density<'py>(
    py: Python<'py>,
    x_ang: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    orders: &Bound<'py, PyAny>,
    kappa_inv_ang: &Bound<'py, PyAny>,
    period_ang: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = copy1::<f64>("x_ang", x_ang, "float64")?;
    let orders = copy1::<f64>("orders", orders, "float64")?;
    let kappa = copy1::<f64>("kappa_inv_ang", kappa_inv_ang, "float64")?;
    let (rho, shape @ [_, n_states, _]) = c64_3("density", density)?;
    expect_shape("density", shape, [kappa.len(), n_states, n_states])?;
    let vectors = density_array(
        "coefficients",
        coefficients,
        [kappa.len(), orders.len(), n_states],
    )?;
    let period = period_ang
        .extract::<f64>()
        .map_err(|_| PyValueError::new_err("period_ang must be a number"))?;
    let result = py
        .detach(move || {
            pyrite_quantum::spatial::spatial_density(
                &x, &rho, &vectors, &orders, &kappa, period, n_states, threads,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, result))
}

type PyPlanarTransition<'py> = (
    usize,
    usize,
    usize,
    Bound<'py, pyo3::types::PyComplex>,
    [f64; 3],
);

/// Select transitions in one planar Bloch block and retain the per-kind cut.
#[pyfunction(name = "quantum_planar_transitions")]
#[pyo3(signature = (energies, final_ok, bound, dipoles, shifted_up, shifted_down, constants, relative_cut, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn planar_transitions<'py>(
    py: Python<'py>,
    energies: &Bound<'_, PyAny>,
    final_ok: &Bound<'_, PyAny>,
    bound: &Bound<'_, PyAny>,
    dipoles: &Bound<'_, PyAny>,
    shifted_up: &Bound<'_, PyAny>,
    shifted_down: &Bound<'_, PyAny>,
    constants: &Bound<'_, PyAny>,
    relative_cut: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Vec<PyPlanarTransition<'py>>> {
    let _ = threads; // Each call handles one block in catalog order.
    let energies = copy1::<f64>("energies", energies, "float64")?;
    let final_ok = bool_1("final_ok", final_ok)?;
    let bound = bool_1("bound", bound)?;
    let dipoles = copy1::<Complex64>("dipoles", dipoles, "complex128")?;
    let up = copy1::<f64>("shifted_up", shifted_up, "float64")?;
    let down = copy1::<f64>("shifted_down", shifted_down, "float64")?;
    let constants = constants
        .extract()
        .map_err(|_| PyValueError::new_err("constants must contain eight real scalars"))?;
    let relative_cut = mode_scalar("relative_cut", relative_cut)?;
    let transitions = py
        .detach(|| {
            pyrite_quantum::planar_catalog::transitions(
                &energies,
                &final_ok,
                &bound,
                &dipoles,
                &up,
                &down,
                constants,
                relative_cut,
            )
        })
        .map_err(|name| PyValueError::new_err(format!("{name} shape must match energies")))?;
    Ok(transitions
        .into_iter()
        .map(|(a, b, kind, amp, fields)| {
            (
                a,
                b,
                kind,
                pyo3::types::PyComplex::from_doubles(py, amp.re, amp.im),
                fields,
            )
        })
        .collect())
}

/// Cluster neighboring lines of the same Bloch block and final band.
#[pyfunction(name = "quantum_planar_clusters")]
#[pyo3(signature = (keys, columns, tolerance, threads = 1))]
fn planar_clusters(
    py: Python<'_>,
    keys: &Bound<'_, PyAny>,
    columns: &Bound<'_, PyAny>,
    tolerance: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Vec<pyrite_quantum::planar_catalog::Cluster>> {
    let _ = threads; // Cluster adjacency and ties are resolved in input order.
    let keys = indices1("keys", keys)?;
    let columns = copy1::<f64>("columns", columns, "float64")?;
    let (keys, key_tail) = keys.as_chunks::<2>();
    let (columns, column_tail) = columns.as_chunks::<4>();
    if !key_tail.is_empty() {
        return Err(PyValueError::new_err(
            "keys must contain two entries per pair",
        ));
    }
    if !column_tail.is_empty() {
        return Err(PyValueError::new_err(
            "columns must contain four entries per pair",
        ));
    }
    let tolerance = if tolerance.is_none() {
        None
    } else {
        Some(mode_scalar("tolerance", tolerance)?)
    };
    py.detach(|| pyrite_quantum::planar_catalog::clusters(keys, columns, tolerance))
        .map_err(PyValueError::new_err)
}

type PlanarSegmentResult<'py> = (
    Bound<'py, PyArray3<Complex64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Advance a constant-basis planar segment, returning the individual step
/// fluxes so the caller can reproduce the reference's sum-then-flush order.
#[pyfunction(name = "quantum_planar_segment")]
#[pyo3(signature = (stepper, half, rho, dz, scale, n_steps, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn planar_segment<'py>(
    py: Python<'py>,
    stepper: &Bound<'py, PyAny>,
    half: &Bound<'py, PyAny>,
    rho: &Bound<'py, PyAny>,
    dz: &Bound<'py, PyAny>,
    scale: &Bound<'py, PyAny>,
    n_steps: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<PlanarSegmentResult<'py>> {
    let stepper = stepper
        .cast::<PyDensityStepper>()
        .map_err(|_| PyValueError::new_err("stepper must be a QuantumDensityStepper"))?;
    let stepper = &stepper.get().stepper;
    let shape = stepper.density_shape();
    let half = density_array("half", half, shape)?;
    let mut rho = density_array("rho", rho, shape)?;
    let dz = mode_scalar("dz", dz)?;
    let scale = mode_scalar("scale", scale)?;
    let n_steps: usize = n_steps
        .extract()
        .map_err(|_| PyValueError::new_err("n_steps must be a non-negative integer"))?;
    let [cells, slots] = stepper.free_shape();
    let free_count = n_steps
        .checked_mul(cells)
        .and_then(|n| n.checked_mul(slots))
        .ok_or_else(|| PyValueError::new_err("n_steps overflows the free flux shape"))?;
    let (rho, free, overflow) = py
        .detach(move || {
            let mut free = Vec::new();
            let mut overflow = Vec::new();
            free.try_reserve_exact(free_count)
                .map_err(|_| "n_steps exceeds free flux storage")?;
            overflow
                .try_reserve_exact(n_steps)
                .map_err(|_| "n_steps exceeds overflow flux storage")?;
            for _ in 0..n_steps {
                let result = stepper
                    .steps(&half, rho, dz, scale, 1, threads, false)
                    .map_err(|err| err.message())?;
                rho = result.rho;
                free.extend(result.free);
                overflow.push(result.overflow);
            }
            Ok::<_, &'static str>((rho, free, overflow))
        })
        .map_err(PyValueError::new_err)?;
    let rho = Array3::from_shape_vec(shape, rho)
        .map_err(|err| PyValueError::new_err(format!("rho: {err}")))?;
    let free = Array3::from_shape_vec([n_steps, cells, slots], free)
        .map_err(|err| PyValueError::new_err(format!("n_steps: {err}")))?;
    Ok((
        rho.into_pyarray(py),
        free.into_pyarray(py),
        PyArray1::from_vec(py, overflow),
    ))
}

type OwnedModeInputs = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<Complex64>,
    Vec<Complex64>,
    Vec<Complex64>,
    Vec<Complex64>,
    Vec<f64>,
    Vec<f64>,
);

fn copy_mode_inputs(fields: [Bound<'_, PyAny>; 10]) -> PyResult<OwnedModeInputs> {
    let [
        group_offsets,
        matrix_offsets,
        members,
        kinds,
        amplitude,
        eigenvalues,
        right,
        left,
        hbar_v,
        exponents,
    ] = fields;
    Ok((
        indices1("group_offsets", &group_offsets)?,
        indices1("matrix_offsets", &matrix_offsets)?,
        indices1("members", &members)?,
        indices1("kinds", &kinds)?,
        copy1::<Complex64>("amplitude", &amplitude, "complex128")?,
        copy1::<Complex64>("eigenvalues", &eigenvalues, "complex128")?,
        copy1::<Complex64>("right", &right, "complex128")?,
        copy1::<Complex64>("left", &left, "complex128")?,
        copy1::<f64>("hbar_v", &hbar_v, "float64")?,
        copy1::<f64>("exponents", &exponents, "float64")?,
    ))
}

fn copy_tuple<'py, const N: usize>(
    name: &str,
    arg: &Bound<'py, PyAny>,
) -> PyResult<[Bound<'py, PyAny>; N]> {
    use pyo3::types::PyTuple;
    let tuple = arg
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a tuple")))?;
    tuple
        .iter()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must contain {N} fields")))
}

/// Score an entire planar detector grid from line modes and optional exit data.
#[pyfunction(name = "quantum_planar_spectrum")]
#[pyo3(signature = (energies, rays, rays_per_direction, mode_fields, yields, sigma_gamma_rel, absorption, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn planar_spectrum<'py>(
    py: Python<'py>,
    energies: &Bound<'py, PyAny>,
    rays: &Bound<'py, PyAny>,
    rays_per_direction: &Bound<'py, PyAny>,
    mode_fields: &Bound<'py, PyAny>,
    yields: &Bound<'py, PyAny>,
    sigma_gamma_rel: &Bound<'py, PyAny>,
    absorption: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = emission_threads)] threads: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    use pyrite_quantum::planar_spectrum::{DepthInputs, accumulate};
    let energies = copy1::<f64>("energies", energies, "float64")?;
    let rays = copy1::<f64>("rays", rays, "float64")?;
    let (rays, tail) = rays.as_chunks::<6>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err(
            "rays must contain six entries per ray",
        ));
    }
    let rays_per_direction = rays_per_direction
        .extract::<usize>()
        .ok()
        .filter(|&n| n > 0 && rays.len().is_multiple_of(n))
        .ok_or_else(|| {
            PyValueError::new_err("rays_per_direction must divide the number of rays")
        })?;
    let (
        group_offsets,
        matrix_offsets,
        members,
        kinds,
        amplitude,
        eigenvalues,
        right,
        left,
        hbar_v,
        exponents,
    ) = copy_mode_inputs(copy_tuple("mode_fields", mode_fields)?)?;
    let yields = copy1::<f64>("yields", yields, "float64")?;
    let sigma_gamma_rel = mode_scalar("sigma_gamma_rel", sigma_gamma_rel)?;
    let depth;
    let inputs = if absorption.is_none() {
        None
    } else {
        let [z, intervals, rates, layers, mu] = copy_tuple("absorption", absorption)?;
        depth = (
            copy1::<f64>("z", &z, "float64")?,
            copy1::<f64>("intervals", &intervals, "float64")?,
            copy1::<f64>("rates", &rates, "float64")?,
            copy1::<f64>("layers", &layers, "float64")?,
            copy1::<f64>("mu", &mu, "float64")?,
        );
        let (layers, tail) = depth.3.as_chunks::<2>();
        if !tail.is_empty() {
            return Err(PyValueError::new_err(
                "layers must contain two bounds per layer",
            ));
        }
        Some(DepthInputs {
            z: &depth.0,
            intervals: &depth.1,
            rates: &depth.2,
            layers,
            mu: &depth.4,
        })
    };
    let bins = py
        .detach(|| {
            let modes = emission::ModeInputs {
                group_offsets: &group_offsets,
                matrix_offsets: &matrix_offsets,
                members: &members,
                kinds: &kinds,
                amplitude: &amplitude,
                eigenvalues: &eigenvalues,
                right: &right,
                left: &left,
                hbar_v: &hbar_v,
                exponents: &exponents,
            };
            accumulate(
                &energies,
                rays,
                rays_per_direction,
                &modes,
                &yields,
                sigma_gamma_rel,
                inputs,
                threads,
            )
        })
        .map_err(PyValueError::new_err)?;
    let shape = [rays.len() / rays_per_direction, energies.len(), 5];
    Ok(Array3::from_shape_vec(shape, bins.into_flattened())
        .map_err(|err| PyValueError::new_err(format!("energies: {err}")))?
        .into_pyarray(py))
}
