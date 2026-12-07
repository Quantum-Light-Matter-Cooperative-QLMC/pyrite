use ferrite_quantum::{CoherenceGrid, hermitian_eigh, hermitian_eigvalsh};
use numpy::{
    Complex64, Element, IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyReadonlyArray,
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
    ndarray::{Array2, Dimension},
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

fn snapshot<T: Element + Copy, D: Dimension>(
    name: &str,
    values: &PyReadonlyArray<'_, T, D>,
) -> PyResult<Vec<T>> {
    if !values.is_aligned() || values.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    Ok(contiguous(name, values)?.to_vec())
}

/// Qualification-only planar coherence transfer on owned CPU snapshots.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantum_coherence_transfer<'py>(
    py: Python<'py>,
    to_grid: PyReadonlyArray3<'_, Complex64>,
    from_grid: PyReadonlyArray3<'_, Complex64>,
    keep: PyReadonlyArray2<'_, u8>,
    cell_offsets: PyReadonlyArray3<'_, Complex64>,
    factor: f64,
    columns: PyReadonlyArray2<'_, usize>,
    offsets: PyReadonlyArray1<'_, usize>,
    members: PyReadonlyArray1<'_, usize>,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let [cells, points, states] = to_grid.shape() else {
        unreachable!("typed array rank")
    };
    let shape = [*cells, *points, *states];
    if from_grid.shape() != [*cells, *states, *points]
        || keep.shape() != [*cells, *states]
        || cell_offsets.shape() != [*cells, *points, *points]
        || columns.shape()[1] != 3
    {
        return Err(PyValueError::new_err(
            "inconsistent coherence grid or column shape",
        ));
    }

    let to_grid = snapshot("to_grid", &to_grid)?;
    let from_grid = snapshot("from_grid", &from_grid)?;
    let keep = snapshot("keep", &keep)?;
    if keep.iter().any(|&value| value > 1) {
        return Err(PyValueError::new_err("keep must contain only zero or one"));
    }
    let keep: Vec<bool> = keep.into_iter().map(|value| value == 1).collect();
    let cell_offsets = snapshot("cell_offsets", &cell_offsets)?;
    let columns = snapshot("columns", &columns)?;
    let offsets = snapshot("offsets", &offsets)?;
    let members = snapshot("members", &members)?;
    let out = py
        .detach(move || {
            let grid = CoherenceGrid {
                shape,
                to_grid: &to_grid,
                from_grid: &from_grid,
                keep: &keep,
                cell_offsets: &cell_offsets,
                factor,
            };
            grid.transfer(columns.as_chunks::<3>().0, &offsets, &members)
        })
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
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
