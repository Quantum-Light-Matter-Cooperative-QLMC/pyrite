//! NumPy bindings for the peak-finding paths used by result metrics.

use crate::common::owned;
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyrite_core::peaks::{self, Warnings};

fn copy_spectrum(spec: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = spec.cast::<PyArray1<f64>>().map_err(|_| {
        PyValueError::new_err("spec must be a one-dimensional C-contiguous float64 array")
    })?;
    let borrow = array
        .try_readonly()
        .map_err(|err| PyValueError::new_err(format!("spec: {err}")))?;
    owned("spec", &borrow)
}

fn floor(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    arg.extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a scalar float")))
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
#[pyo3(signature = (spec, prominence, height=None))]
fn results_find_peaks<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    prominence: &Bound<'py, PyAny>,
    height: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<isize>>, Bound<'py, PyDict>)> {
    let spec = copy_spectrum(spec)?;
    let prominence = floor(prominence, "prominence")?;
    let min_height = height.map(|h| floor(h, "height")).transpose()?;
    let (peaks, warnings) = py.detach(|| peaks::find_peaks(&spec, min_height, prominence));
    warn(py, warnings)?;
    let props = PyDict::new(py);
    let indices =
        |col: fn(&peaks::Peak) -> usize| peaks.iter().map(|p| col(p) as isize).collect::<Vec<_>>();
    let values = |col: fn(&peaks::Peak) -> f64| peaks.iter().map(col).collect::<Vec<_>>();
    if min_height.is_some() {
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
fn results_peak_width<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    peak: &Bound<'py, PyAny>,
) -> PyResult<WidthArrays<'py>> {
    let spec = copy_spectrum(spec)?;
    let peak = peak
        .extract::<usize>()
        .map_err(|_| PyValueError::new_err("peak must be a valid index for spec"))?;
    let (width, warnings) = py
        .detach(|| peaks::peak_width(&spec, peak))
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
