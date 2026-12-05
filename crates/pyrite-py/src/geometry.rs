//! Bindings of `montecarlo/transport/core_geometry.py`: direction rotation, prism exit, groove re-entry.

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::core_geometry;

use crate::common::{check_lengths, contiguous, owned};

/// Rotate a unit direction by polar angle `cos_t` and azimuth `phi`
/// (`core_geometry._rotate_direction_scalar`).
#[pyfunction]
fn geometry_rotate_direction_scalar(
    dx: f64,
    dy: f64,
    dz: f64,
    cos_t: f64,
    phi: f64,
) -> (f64, f64, f64) {
    core_geometry::rotate_direction_scalar(dx, dy, dz, cos_t, phi)
}

/// Rotate each row of the `n x 3` direction array (`core_geometry._rotate_directions`).
#[pyfunction]
fn geometry_rotate_directions<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    cos_t: PyReadonlyArray1<'py, f64>,
    phi: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = d.shape()[0];
    if d.shape()[1] != 3 {
        return Err(PyValueError::new_err("d must have shape (n, 3)"));
    }
    let directions = owned("d", &d)?;
    let cos_t = owned("cos_t", &cos_t)?;
    let phi = owned("phi", &phi)?;
    check_lengths(&[("d", rows), ("cos_t", cos_t.len()), ("phi", phi.len())])?;
    let out: Vec<f64> = py.detach(|| core_geometry::rotate_directions(&directions, &cos_t, &phi));
    let array = numpy::ndarray::Array2::from_shape_vec((rows, 3), out)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Nearest positive ray/prism intersection (`core_geometry._first_prism_exit_scalar`).
/// Returns `(t, face)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometry_first_prism_exit_scalar(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    z_min: f64,
    z_max: f64,
    width: f64,
    height: f64,
) -> (f64, i64) {
    core_geometry::first_prism_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, width, height)
}

/// `np.searchsorted(bounds, x, side="right")` over the first `n` entries
/// (`core_geometry._searchsorted_right_scalar`).
#[pyfunction]
fn geometry_searchsorted_right_scalar(
    bounds: PyReadonlyArray1<'_, f64>,
    x: f64,
    n: usize,
) -> PyResult<usize> {
    let bounds = contiguous("bounds", &bounds)?;
    if n > bounds.len() {
        return Err(PyValueError::new_err("n exceeds the length of bounds"));
    }
    Ok(core_geometry::searchsorted_right_scalar(bounds, x, n))
}

/// Vacuum leg from a material->vacuum facet event (`core_geometry._groove_reentry_scalar`).
/// Returns `(entry_distance, exit_side)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometry_groove_reentry_scalar(
    sx: f64,
    sy: f64,
    sz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    groove_geometry: PyReadonlyArray1<'_, f64>,
    footprint: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, bool)> {
    let groove_geometry = contiguous("groove_geometry", &groove_geometry)?;
    let footprint = contiguous("footprint", &footprint)?;
    if groove_geometry.len() != 4 || footprint.len() != 4 {
        return Err(PyValueError::new_err(
            "groove_geometry and footprint must each have four entries",
        ));
    }
    Ok(core_geometry::groove_reentry_scalar(
        sx,
        sy,
        sz,
        dx,
        dy,
        dz,
        groove_geometry,
        footprint,
    ))
}

/// Register the native twins of the Numba kernels in `core_geometry`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geometry_rotate_direction_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_rotate_directions, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_first_prism_exit_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_searchsorted_right_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_groove_reentry_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_first_surface_event_scalar, m)?)?;
    Ok(())
}

/// Find the next sawtooth facet crossing, including the two-sided material test.
///
/// Validation: blazed-groove-geometry
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometry_first_surface_event_scalar(
    px: f64,
    pz: f64,
    dx: f64,
    dz: f64,
    spacing: f64,
    depth: f64,
    st: f64,
    ct: f64,
    transition_code: i64,
) -> PyResult<f64> {
    if !(0..=2).contains(&transition_code) {
        return Err(PyValueError::new_err("transition_code must be 0, 1, or 2"));
    }
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(PyValueError::new_err("spacing must be positive and finite"));
    }
    for (name, value) in [
        ("px", px),
        ("pz", pz),
        ("dx", dx),
        ("dz", dz),
        ("depth", depth),
        ("st", st),
        ("ct", ct),
    ] {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!("{name} must be finite")));
        }
    }
    if spacing * st == 0.0 || spacing * ct == 0.0 {
        return Err(PyValueError::new_err(
            "spacing, st and ct must define nonzero facet spacings",
        ));
    }
    // The kernel checks offsets -1 through 1 around both rounded period indices.
    // Check their range before the float-to-integer casts and offset arithmetic.
    let eps = 1.0e-12 * spacing;
    let band_start = if dz == 0.0 {
        if pz < 0.0 || pz > depth {
            return Ok(f64::INFINITY);
        }
        eps
    } else {
        let at_zero = -pz / dz;
        let at_depth = (depth - pz) / dz;
        if at_zero.max(at_depth) <= eps {
            return Ok(f64::INFINITY);
        }
        eps.max(at_zero.min(at_depth))
    };
    for (nx, nz) in [(ct, -st), (st, ct)] {
        let rate = nx * dx + nz * dz;
        if rate != 0.0 {
            let origin = nx * px + nz * pz;
            let period = (origin + band_start * rate) / (spacing * nx);
            if !period.is_finite() || period.abs() >= 2_f64.powi(63) {
                return Err(PyValueError::new_err(
                    "px, pz, dx and dz project outside the supported facet period range",
                ));
            }
        }
    }
    Ok(core_geometry::first_surface_event_scalar(
        px,
        pz,
        dx,
        dz,
        spacing,
        depth,
        st,
        ct,
        transition_code,
    ))
}
