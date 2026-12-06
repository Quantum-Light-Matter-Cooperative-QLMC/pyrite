use ferrite_quantum::{hermitian_eigh, hermitian_eigvalsh};
use numpy::{
    Complex64, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type EighArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<Complex64>>);

fn copy_square(matrix: &PyReadonlyArray2<'_, Complex64>) -> PyResult<(Vec<Complex64>, usize)> {
    let n = matrix.shape()[0];
    if matrix.shape()[1] != n {
        return Err(PyValueError::new_err("matrix must be square"));
    }
    Ok((contiguous("matrix", matrix)?.to_vec(), n))
}

/// Qualification-only sequential solve of a C-contiguous complex128 matrix.
#[pyfunction]
pub(crate) fn quantum_hermitian_eigh<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, Complex64>,
) -> PyResult<EighArrays<'py>> {
    let (matrix, n) = copy_square(&matrix)?;
    let (values, vectors) = py
        .detach(move || hermitian_eigh(&matrix, n))
        .map_err(PyValueError::new_err)?;
    let vectors = Array2::from_shape_vec((n, n), vectors)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok((values.into_pyarray(py), vectors.into_pyarray(py)))
}

/// Qualification-only values-only solve of a C-contiguous complex128 matrix.
#[pyfunction]
pub(crate) fn quantum_hermitian_eigvalsh<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, Complex64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (matrix, n) = copy_square(&matrix)?;
    let values = py
        .detach(move || hermitian_eigvalsh(&matrix, n))
        .map_err(PyValueError::new_err)?;
    Ok(values.into_pyarray(py))
}

/// Qualification-only, simulation-local FFT plans, phase, and scratch.
#[pyclass(module = "_pyrite_ferrite")]
pub(crate) struct QuantumAxialStep {
    workspace: ferrite_quantum::AxialStepWorkspace,
}

#[pymethods]
impl QuantumAxialStep {
    #[new]
    fn new(phase: PyReadonlyArray2<'_, Complex64>) -> PyResult<Self> {
        let [rows, columns] = [phase.shape()[0], phase.shape()[1]];
        let phase = contiguous("phase", &phase)?.to_vec();
        let workspace = ferrite_quantum::AxialStepWorkspace::new(rows, columns, phase)
            .map_err(PyValueError::new_err)?;
        Ok(Self { workspace })
    }

    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.workspace.buffer_bytes()
    }

    /// Mutate the Python-owned spectrum while the GIL and array borrows are held.
    fn step(
        &mut self,
        mut lagged: numpy::PyReadwriteArray3<'_, Complex64>,
        full: numpy::PyReadonlyArray3<'_, Complex64>,
    ) -> PyResult<()> {
        if lagged.shape() != full.shape() || lagged.shape()[1..] != self.workspace.shape() {
            return Err(PyValueError::new_err(
                "lagged and full must match the prepared grid",
            ));
        }
        if !lagged.is_c_contiguous() {
            return Err(PyValueError::new_err("lagged must be C-contiguous"));
        }
        let full = contiguous("full", &full)?;
        let lagged = lagged
            .as_slice_mut()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        self.workspace
            .step(lagged, full)
            .map_err(PyValueError::new_err)
    }
}
