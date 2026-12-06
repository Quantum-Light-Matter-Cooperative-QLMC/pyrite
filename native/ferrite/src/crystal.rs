use ferrite_materials::{
    Basis, Lattice, direct_lattice_vectors, reciprocal_basis, reflection_geometry,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::{Array2, arr2},
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type BasisArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type GeometryArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
fn materials_lattice_bases<'py>(
    py: Python<'py>,
    system: &str,
    lengths: [f64; 3],
    angles_deg: [f64; 3],
) -> PyResult<BasisArrays<'py>> {
    let [a, _, c] = lengths;
    let lattice = match system {
        "cubic" => Lattice::Cubic(a),
        "tetragonal" => Lattice::Tetragonal([a, c]),
        "orthorhombic" => Lattice::Orthorhombic(lengths),
        "hexagonal" => Lattice::Hexagonal([a, c]),
        "general" => Lattice::General {
            lengths,
            angles_deg,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown crystal system '{system}'"
            )));
        }
    };
    let direct = direct_lattice_vectors(lattice);
    let reciprocal = reciprocal_basis(direct);
    Ok((
        arr2(&direct).into_pyarray(py),
        arr2(&reciprocal).into_pyarray(py),
    ))
}

#[pyfunction]
fn materials_reflection_geometry<'py>(
    py: Python<'py>,
    hkl: PyReadonlyArray2<'py, f64>,
    basis: PyReadonlyArray2<'py, f64>,
) -> PyResult<GeometryArrays<'py>> {
    let rows = hkl.shape()[0];
    if hkl.shape()[1] != 3 || basis.shape() != [3, 3] {
        return Err(PyValueError::new_err(
            "expected hkl shape (n, 3) and basis shape (3, 3)",
        ));
    }
    let hkl = contiguous("hkl", &hkl)?;
    let basis_rows = contiguous("basis", &basis)?;
    let columns: Basis =
        std::array::from_fn(|i| [basis_rows[i], basis_rows[i + 3], basis_rows[i + 6]]);
    // Retain the GIL while borrowing input buffers, so no owned batch copy is needed.
    let mut vectors = Vec::with_capacity(hkl.len());
    let mut magnitudes = Vec::with_capacity(rows);
    for &row in hkl.as_chunks::<3>().0 {
        let (vector, magnitude) = reflection_geometry(row, columns);
        vectors.extend_from_slice(&vector);
        magnitudes.push(magnitude);
    }
    let vectors = Array2::from_shape_vec((rows, 3), vectors).expect("one vector per input row");
    Ok((vectors.into_pyarray(py), magnitudes.into_pyarray(py)))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(materials_lattice_bases, module)?)?;
    module.add_function(wrap_pyfunction!(materials_reflection_geometry, module)?)
}
