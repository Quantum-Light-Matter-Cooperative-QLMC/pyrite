//! NumPy bindings for the peak-finding paths used by result metrics.
//! Ported from Ferrite commit 061da137324ce077e2d108e1075ac501777c3e58.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::contiguous;
use crate::peak_kernel::{self as peaks, Warnings};

fn copy_spectrum(spec: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    // Snapshot under the GIL so detached work cannot race a Python writer.
    Ok(contiguous("spec", &spec)?.to_vec())
}

fn warn(py: Python<'_>, flags: Warnings) -> PyResult<()> {
    if flags.zero_prominence || flags.zero_width {
        let category = py
            .import("scipy.signal._peak_finding_utils")?
            .getattr("PeakPropertyWarning")?;
        if flags.zero_prominence {
            PyErr::warn(py, &category, c"some peaks have a prominence of 0", 1)?;
        }
        if flags.zero_width {
            PyErr::warn(py, &category, c"some peaks have a width of 0", 1)?;
        }
    }
    Ok(())
}

/// SciPy's `find_peaks` path with scalar floors and `width=0`.
#[pyfunction]
#[pyo3(signature = (spec, prominence, height=None, *, fused=false))]
fn results_find_peaks<'py>(
    py: Python<'py>,
    spec: PyReadonlyArray1<'py, f64>,
    prominence: f64,
    height: Option<f64>,
    fused: bool,
) -> PyResult<(Bound<'py, PyArray1<isize>>, Bound<'py, PyDict>)> {
    let spec = copy_spectrum(spec)?;
    let (peaks, warnings) = py.detach(|| peaks::find_peaks(&spec, height, prominence, fused));
    warn(py, warnings)?;
    let props = PyDict::new(py);
    let indices =
        |col: fn(&peaks::Peak) -> usize| peaks.iter().map(|p| col(p) as isize).collect::<Vec<_>>();
    let values = |col: fn(&peaks::Peak) -> f64| peaks.iter().map(col).collect::<Vec<_>>();
    if height.is_some() {
        props.set_item("peak_heights", values(|p| p.height).into_pyarray(py))?;
    }
    props.set_item("prominences", values(|p| p.prominence).into_pyarray(py))?;
    props.set_item("left_bases", indices(|p| p.left_base).into_pyarray(py))?;
    props.set_item("right_bases", indices(|p| p.right_base).into_pyarray(py))?;
    props.set_item("widths", values(|p| p.width.samples).into_pyarray(py))?;
    props.set_item("width_heights", values(|p| p.width.height).into_pyarray(py))?;
    props.set_item("left_ips", values(|p| p.width.left_ip).into_pyarray(py))?;
    props.set_item("right_ips", values(|p| p.width.right_ip).into_pyarray(py))?;
    Ok((indices(|p| p.index).into_pyarray(py), props))
}

type FloatArray<'py> = Bound<'py, PyArray1<f64>>;
type WidthArrays<'py> = (
    FloatArray<'py>,
    FloatArray<'py>,
    FloatArray<'py>,
    FloatArray<'py>,
);

/// SciPy's `peak_widths` path for one sample at half prominence.
#[pyfunction]
#[pyo3(signature = (spec, peak, *, fused=false))]
fn results_peak_width<'py>(
    py: Python<'py>,
    spec: PyReadonlyArray1<'py, f64>,
    peak: isize,
    fused: bool,
) -> PyResult<WidthArrays<'py>> {
    let spec = copy_spectrum(spec)?;
    let peak = usize::try_from(peak)
        .map_err(|_| PyValueError::new_err("peak must be a valid index for spec"))?;
    let (width, warnings) = py
        .detach(|| peaks::peak_width(&spec, peak, fused))
        .ok_or_else(|| PyValueError::new_err("peak must be a valid index for spec"))?;
    warn(py, warnings)?;
    let [samples, height, left_ip, right_ip] =
        [width.samples, width.height, width.left_ip, width.right_ip]
            .map(|value| vec![value].into_pyarray(py));
    Ok((samples, height, left_ip, right_ip))
}

/// Register the result-metric peak-finding bindings.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(results_find_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(results_peak_width, m)?)?;
    Ok(())
}
