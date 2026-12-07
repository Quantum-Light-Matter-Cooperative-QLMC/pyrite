//! Detector-cone splitting bindings adapted from Ferrite 56dc57a7607b.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ferrite_transport::cone_split::{self, ElsepaAngles};

use crate::arrays::contiguous;

type WeightLadder<'py> = (Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f64>>);

fn invalid_table() -> PyErr {
    PyValueError::new_err("invalid cone splitting table dimensions, range, or guide window")
}

fn density_tables<'a>(
    cdf: &'a PyReadonlyArray2<'a, f64>,
    pdf: &'a PyReadonlyArray2<'a, f64>,
    mu: &'a PyReadonlyArray1<'a, f64>,
) -> PyResult<(&'a [f64], &'a [f64], &'a [f64])> {
    let mu = contiguous("mu", mu)?;
    if cdf.shape()[1] != mu.len() || pdf.shape() != cdf.shape() {
        return Err(invalid_table());
    }
    Ok((contiguous("cdf", cdf)?, contiguous("pdf", pdf)?, mu))
}

fn angle_tables<'a>(
    cdf: &'a PyReadonlyArray2<'a, f64>,
    pdf: &'a PyReadonlyArray2<'a, f64>,
    mu: &'a PyReadonlyArray1<'a, f64>,
    guide: &'a PyReadonlyArray2<'a, i32>,
) -> PyResult<ElsepaAngles<'a>> {
    if guide.shape()[0] != cdf.shape()[0] {
        return Err(invalid_table());
    }
    let (cdf, pdf, mu) = density_tables(cdf, pdf, mu)?;
    Ok(ElsepaAngles {
        cdf,
        pdf,
        mu,
        guide: contiguous("guide", guide)?,
        guide_width: guide.shape()[1],
    })
}

/// Pack the event policy (`cone_split.ConeSplit.policy`).
#[pyfunction]
fn cone_split_policy(
    py: Python<'_>,
    target_weight: f64,
    min_energy_kev: f64,
    angle_scale: f64,
) -> Bound<'_, PyArray1<f64>> {
    cone_split::policy(target_weight, min_energy_kev, angle_scale)
        .to_vec()
        .into_pyarray(py)
}

/// Hash electron keys under the split salt (`cone_split.split_stream_keys`).
#[pyfunction]
fn cone_split_split_stream_keys<'py>(
    py: Python<'py>,
    stream_keys: PyReadonlyArray1<'_, u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let keys = contiguous("stream_keys", &stream_keys)?;
    let out: Vec<_> = keys
        .iter()
        .map(|&key| cone_split::split_stream_key(key))
        .collect();
    Ok(out.into_pyarray(py))
}

/// Key of one elastic event (`cone_split._event_key`).
#[pyfunction]
fn cone_split_event_key(split_key: u64, flight: i64) -> u64 {
    cone_split::event_key(split_key, flight.cast_unsigned())
}

/// Counter 4 of each copy's event key (`cone_split._ladder_uniforms`).
#[pyfunction]
fn cone_split_ladder_uniforms<'py>(
    py: Python<'py>,
    split_keys: PyReadonlyArray1<'_, u64>,
    flights: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let keys = contiguous("split_keys", &split_keys)?;
    let flights = contiguous("flights", &flights)?;
    let out = cone_split::ladder_uniforms(keys, flights)
        .ok_or_else(|| PyValueError::new_err("each split key needs a flight"))?;
    Ok(out.into_pyarray(py))
}

/// Power-of-two roulette of copy weights (`cone_split.weight_ladder`).
///
/// Validation: detector-cone-variance-reduction
#[pyfunction]
fn cone_split_weight_ladder<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'_, f64>,
    split_keys: PyReadonlyArray1<'_, u64>,
    flights: PyReadonlyArray1<'_, i64>,
) -> PyResult<WeightLadder<'py>> {
    let weights = contiguous("weights", &weights)?;
    let keys = contiguous("split_keys", &split_keys)?;
    let flights = contiguous("flights", &flights)?;
    let (kept, ladder) = cone_split::weight_ladder(weights, keys, flights).ok_or_else(|| {
        PyValueError::new_err("copy weights must be positive and finite and match the event draws")
    })?;
    Ok((kept.into_pyarray(py), ladder.into_pyarray(py)))
}

/// Hash event keys under the copy salt (`cone_split.copy_stream_keys`).
///
/// `flights` may be an int64 or a uint64 array, as the host twin's
/// `np.asarray(flights, dtype=np.uint64)` accepts both; the bit pattern is
/// what enters the hash.
#[pyfunction]
fn cone_split_copy_stream_keys<'py>(
    py: Python<'py>,
    split_keys: PyReadonlyArray1<'_, u64>,
    flights: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let keys = contiguous("split_keys", &split_keys)?;
    let out = if let Ok(flights) = flights.extract::<PyReadonlyArray1<'_, i64>>() {
        copy_keys(keys, contiguous("flights", &flights)?, i64::cast_unsigned)?
    } else {
        let flights = flights
            .extract::<PyReadonlyArray1<'_, u64>>()
            .map_err(|_| PyValueError::new_err("flights must be an int64 or uint64 array"))?;
        copy_keys(keys, contiguous("flights", &flights)?, |flight| flight)?
    };
    Ok(out.into_pyarray(py))
}

fn copy_keys<T: Copy>(keys: &[u64], flights: &[T], bits: fn(T) -> u64) -> PyResult<Vec<u64>> {
    let len = match (keys.len(), flights.len()) {
        (1, len) | (len, 1) => len,
        (a, b) if a == b => a,
        _ => {
            return Err(PyValueError::new_err(
                "split keys and flights cannot broadcast",
            ));
        }
    };
    Ok((0..len)
        .map(|i| {
            cone_split::copy_stream_key(
                keys[i.min(keys.len() - 1)],
                bits(flights[i.min(flights.len() - 1)]),
            )
        })
        .collect())
}

/// CDF of one ELSEPA row (`cone_split._row_cdf_at`).
#[pyfunction]
fn cone_split_row_cdf_at(
    cdf: PyReadonlyArray2<'_, f64>,
    pdf: PyReadonlyArray2<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    row: usize,
    m: f64,
) -> PyResult<f64> {
    let (cdf, pdf, mu) = density_tables(&cdf, &pdf, &mu)?;
    cone_split::row_cdf_at(cdf, pdf, mu, row, m).ok_or_else(invalid_table)
}

/// Interpolated ELSEPA quantile (`cone_split._mu_of_xi`).
#[pyfunction]
fn cone_split_mu_of_xi(
    row: usize,
    f: f64,
    xi: f64,
    cdf: PyReadonlyArray2<'_, f64>,
    pdf: PyReadonlyArray2<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    guide: PyReadonlyArray2<'_, i32>,
) -> PyResult<f64> {
    let angles = angle_tables(&cdf, &pdf, &mu, &guide)?;
    cone_split::mu_of_xi(row, f, xi, &angles).ok_or_else(invalid_table)
}

/// Azimuth arc half-width (`cone_split._arc_half_width`).
#[pyfunction]
fn cone_split_arc_half_width(cos_t: f64, sin_t: f64, cos_dn: f64, sin_dn: f64, cos_c: f64) -> f64 {
    cone_split::arc_half_width(cos_t, sin_t, cos_dn, sin_dn, cos_c)
}

/// One elastic event's in-cone copy (`cone_split.cone_split_event`).
///
/// Validation: detector-cone-variance-reduction
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cone_split_cone_split_event(
    dx: f64,
    dy: f64,
    dz: f64,
    nx: f64,
    ny: f64,
    nz: f64,
    cos_c: f64,
    sin_c: f64,
    policy: PyReadonlyArray1<'_, f64>,
    event_key: u64,
    energy_kev: f64,
    log_energy_flat: PyReadonlyArray1<'_, f64>,
    cdf: PyReadonlyArray2<'_, f64>,
    pdf: PyReadonlyArray2<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    guide: PyReadonlyArray2<'_, i32>,
    start: usize,
    length: usize,
) -> PyResult<(bool, f64, f64, f64, f64)> {
    let policy = contiguous("policy", &policy)?
        .try_into()
        .map_err(|_| PyValueError::new_err("policy must contain three values"))?;
    let angles = angle_tables(&cdf, &pdf, &mu, &guide)?;
    let log_energy_flat = contiguous("log_energy_flat", &log_energy_flat)?;
    if log_energy_flat.len() != cdf.shape()[0] {
        return Err(invalid_table());
    }
    cone_split::cone_split_event(
        [dx, dy, dz],
        [nx, ny, nz],
        cos_c,
        sin_c,
        policy,
        event_key,
        energy_kev,
        log_energy_flat,
        &angles,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Register native twins for `cone_split`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cone_split_policy, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_split_stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_event_key, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_ladder_uniforms, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_weight_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_copy_stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_row_cdf_at, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_mu_of_xi, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_arc_half_width, m)?)?;
    m.add_function(wrap_pyfunction!(cone_split_cone_split_event, m)?)?;
    Ok(())
}
