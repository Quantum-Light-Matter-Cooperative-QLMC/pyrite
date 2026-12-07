use ferrite_core::continuum_refinement::{Mark, RefinementError, refine};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyOverflowError, PyValueError},
    prelude::*,
    types::PyDict,
};

#[derive(FromPyObject)]
struct MarkInput {
    label: String,
    #[pyo3(attribute("anchors_eV"))]
    anchors: Vec<f64>,
    #[pyo3(attribute("first_eV"))]
    first: f64,
    #[pyo3(attribute("last_eV"))]
    last: f64,
    #[pyo3(attribute("spacing_eV"))]
    spacing: f64,
    centred: bool,
}

impl From<MarkInput> for Mark {
    fn from(input: MarkInput) -> Self {
        let MarkInput {
            label,
            anchors,
            first,
            last,
            spacing,
            centred,
        } = input;
        Self {
            label,
            anchors,
            first,
            last,
            spacing,
            centred,
        }
    }
}

fn sort_mixed_zeros(values: Vec<f64>) -> PyResult<Vec<f64>> {
    Python::attach(|py| {
        let numpy = PyModule::import(py, "numpy")?;
        let unique = numpy.getattr("unique")?.call1((values.into_pyarray(py),))?;
        let unique = unique.extract::<PyReadonlyArray1<'_, f64>>()?;
        Ok(unique.as_array().iter().copied().collect())
    })
}

fn refinement_error(error: RefinementError<PyErr>) -> PyErr {
    match error {
        RefinementError::BaselineTooShort => {
            PyValueError::new_err("baseline grid must be 1-D with at least two nodes")
        }
        RefinementError::InvalidBaseline => {
            PyValueError::new_err("baseline nodes must be finite and strictly increasing")
        }
        RefinementError::InvalidMarks => PyValueError::new_err("refinement marks must be finite"),
        RefinementError::TooManySamples => PyOverflowError::new_err("too many refinement samples"),
        RefinementError::MissingAnchors => PyValueError::new_err("min() arg is an empty sequence"),
        RefinementError::MixedZeroSort(error) => error,
    }
}

/// Qualify a prebuilt float64 baseline and resolved RefinementMark values.
#[pyfunction]
fn continuum_refine_nodes<'py>(
    py: Python<'py>,
    baseline: PyReadonlyArrayDyn<'_, f64>,
    marks: Vec<MarkInput>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyDict>)> {
    let size = baseline.len();
    if baseline.ndim() != 1 || size < 2 {
        return Err(refinement_error(RefinementError::BaselineTooShort));
    }
    // Copy once before detaching, including for strided views. The output
    // takes ownership of the Rust buffer without another element copy.
    let baseline = match baseline.as_slice() {
        Ok(slice) => slice.to_vec(),
        Err(_) => baseline.as_array().iter().copied().collect(),
    };
    let (nodes, refinement) = py
        .detach(move || {
            refine(
                baseline,
                marks.into_iter().map(Mark::from).collect(),
                sort_mixed_zeros,
            )
        })
        .map_err(refinement_error)?;
    let summary = PyDict::new(py);
    summary.set_item("baseline_nodes", size)?;
    summary.set_item("added_nodes", nodes.len() as isize - size as isize)?;
    if let Some(refinement) = refinement {
        summary.set_item("displaced_baseline_nodes", refinement.displaced)?;
        summary.set_item("mark_nodes", refinement.mark_nodes)?;
        summary.set_item("joined_anchor_pairs", refinement.joined)?;
        summary.set_item("split_anchor_pairs", refinement.split)?;
    }
    Ok((nodes.into_pyarray(py), summary))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(continuum_refine_nodes, module)?)
}
