//! Bindings of the Urban straggling sampler (`montecarlo/transport/straggling.py`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::straggling::{self, ElementTable};

use crate::common::{bits, check_lengths, owned};

/// The `ValueError` raised where the Numba twin raises instead of sampling.
fn poisson_err() -> PyErr {
    PyValueError::new_err("Poisson mean is non-finite or too large to chunk")
}

/// The element table columns as owned buffers, so the GIL can be released.
struct OwnedTable {
    /// Atomic numbers.
    z: Vec<f64>,
    /// Mean excitation energies [keV].
    j_kev: Vec<f64>,
    /// Joy--Luo `k` factors.
    k: Vec<f64>,
    /// Stopping coefficients.
    coeff: Vec<f64>,
    /// Crossover energies [keV].
    e_cross_kev: Vec<f64>,
}

impl OwnedTable {
    /// The table's borrowed view.
    fn table(&self) -> ElementTable<'_> {
        ElementTable {
            z: &self.z,
            j_kev: &self.j_kev,
            k: &self.k,
            coeff: &self.coeff,
            e_cross_kev: &self.e_cross_kev,
        }
    }
}

fn element_table(
    z: &PyReadonlyArray1<'_, f64>,
    j_kev: &PyReadonlyArray1<'_, f64>,
    k: &PyReadonlyArray1<'_, f64>,
    coeff: &PyReadonlyArray1<'_, f64>,
    e_cross_kev: &PyReadonlyArray1<'_, f64>,
) -> PyResult<OwnedTable> {
    let table = OwnedTable {
        z: owned("z", z)?,
        j_kev: owned("j_kev", j_kev)?,
        k: owned("k", k)?,
        coeff: owned("coeff", coeff)?,
        e_cross_kev: owned("e_cross_kev", e_cross_kev)?,
    };
    check_lengths(&[
        ("z", table.z.len()),
        ("j_kev", table.j_kev.len()),
        ("k", table.k.len()),
        ("coeff", table.coeff.len()),
        ("e_cross_kev", table.e_cross_kev.len()),
    ])?;
    if ElementTable::new(
        &table.z,
        &table.j_kev,
        &table.k,
        &table.coeff,
        &table.e_cross_kev,
    )
    .is_none()
    {
        return Err(PyValueError::new_err(
            "element table columns differ in length",
        ));
    }
    Ok(table)
}

/// Sampled losses [keV] and advanced counters of a batch of flights.
type LossesAndCounters<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>);

/// Per-electron straggling key (`straggling._urban_stream_key_scalar`).
#[pyfunction]
const fn urban_stream_key(stream_key: u64) -> u64 {
    straggling::urban_stream_key(stream_key)
}

/// Per-(flight, substep) straggling key (`straggling._urban_flight_key_scalar`).
#[pyfunction]
const fn urban_flight_key(urban_key: u64, flight: i64, substep: i64) -> u64 {
    straggling::urban_flight_key(urban_key, bits(flight), bits(substep))
}

/// `(valid, Sigma_1, E_1, Sigma_2, E_2, Sigma_3)` (`straggling._urban_channels_scalar`).
#[pyfunction]
fn urban_channels(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    match straggling::channels(z, j_kev, c_kev_per_ang, e_kev) {
        Some(ch) => (1.0, ch.sigma_1, ch.e_1, ch.sigma_2, ch.e_2, ch.sigma_3),
        None => (0.0, 0.0, j_kev, 0.0, 0.0, 0.0),
    }
}

/// Analytic `(mean, variance)` of one element's loss (`straggling._urban_moments_element_scalar`).
#[pyfunction]
fn urban_moments_element(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
    s_ang: f64,
) -> (f64, f64) {
    straggling::moments_element(z, j_kev, c_kev_per_ang, e_kev, s_ang)
}

/// Poisson variate and advanced counter (`straggling._urban_poisson_scalar`).
///
/// Raises `ValueError` where the Numba twin raises instead of sampling (a
/// positive mean whose chunk count rounds to zero, a non-finite mean, or a
/// chunk count that does not fit).
#[pyfunction]
fn urban_poisson(lam: f64, key: u64, counter: u64) -> PyResult<(i64, u64)> {
    straggling::poisson(lam, key, counter).ok_or_else(poisson_err)
}

/// Inverse CDF of the ionisation continuum (`straggling._urban_ionisation_keV`).
#[pyfunction]
fn urban_ionisation_kev(u: f64, t_up: f64) -> f64 {
    straggling::ionisation_kev(u, t_up)
}

/// One element's sampled loss and advanced counter (`straggling._urban_sample_element_keV`).
///
/// Raises `ValueError` where the Numba twin raises instead of sampling.
#[pyfunction]
fn urban_sample_element(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
    s_ang: f64,
    key: u64,
    counter: u64,
) -> PyResult<(f64, u64)> {
    straggling::sample_element(z, j_kev, c_kev_per_ang, e_kev, s_ang, key, counter)
        .ok_or_else(poisson_err)
}

/// A compound's sampled loss and advanced counter (`straggling._urban_sample_compound_keV`).
#[pyfunction]
#[pyo3(signature = (z, j_kev, k, coeff, e_cross_kev, delta, e_kev, s_ang, key, counter, stopping_scale = 1.0))]
#[allow(clippy::too_many_arguments)]
fn urban_sample_compound(
    z: PyReadonlyArray1<'_, f64>,
    j_kev: PyReadonlyArray1<'_, f64>,
    k: PyReadonlyArray1<'_, f64>,
    coeff: PyReadonlyArray1<'_, f64>,
    e_cross_kev: PyReadonlyArray1<'_, f64>,
    delta: f64,
    e_kev: f64,
    s_ang: f64,
    key: u64,
    counter: u64,
    stopping_scale: f64,
) -> PyResult<(f64, u64)> {
    let table = element_table(&z, &j_kev, &k, &coeff, &e_cross_kev)?;
    straggling::sample_compound(
        &table.table(),
        delta,
        e_kev,
        s_ang,
        key,
        counter,
        stopping_scale,
    )
    .ok_or_else(poisson_err)
}

/// Sample many flights of one compound in one call, with the GIL released.
///
/// Flight `i` uses `energy_kev[i]`, `s_ang[i]`, `keys[i]` and `counters[i]`;
/// returns the losses and the advanced counters.
#[pyfunction]
#[pyo3(signature = (z, j_kev, k, coeff, e_cross_kev, delta, energy_kev, s_ang, keys, counters, stopping_scale = 1.0))]
#[allow(clippy::too_many_arguments)]
fn urban_sample_compound_batch<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, f64>,
    j_kev: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    e_cross_kev: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
    s_ang: PyReadonlyArray1<'py, f64>,
    keys: PyReadonlyArray1<'py, u64>,
    counters: PyReadonlyArray1<'py, u64>,
    stopping_scale: f64,
) -> PyResult<LossesAndCounters<'py>> {
    let table = element_table(&z, &j_kev, &k, &coeff, &e_cross_kev)?;
    let energies = owned("energy_kev", &energy_kev)?;
    let steps = owned("s_ang", &s_ang)?;
    let keys = owned("keys", &keys)?;
    let counters = owned("counters", &counters)?;
    check_lengths(&[
        ("energy_kev", energies.len()),
        ("s_ang", steps.len()),
        ("keys", keys.len()),
        ("counters", counters.len()),
    ])?;
    let results: Option<Vec<(f64, u64)>> = py.detach(|| {
        let table = table.table();
        energies
            .iter()
            .zip(&steps)
            .zip(&keys)
            .zip(&counters)
            .map(|(((&e, &s), &key), &counter)| {
                straggling::sample_compound(&table, delta, e, s, key, counter, stopping_scale)
            })
            .collect()
    });
    let (losses, advanced): (Vec<f64>, Vec<u64>) =
        results.ok_or_else(poisson_err)?.into_iter().unzip();
    Ok((losses.into_pyarray(py), advanced.into_pyarray(py)))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(urban_stream_key, m)?)?;
    m.add_function(wrap_pyfunction!(urban_flight_key, m)?)?;
    m.add_function(wrap_pyfunction!(urban_channels, m)?)?;
    m.add_function(wrap_pyfunction!(urban_moments_element, m)?)?;
    m.add_function(wrap_pyfunction!(urban_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(urban_ionisation_kev, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_element, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_compound, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_compound_batch, m)?)?;
    Ok(())
}
