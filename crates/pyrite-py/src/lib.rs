//! `pyrite._native`: the private extension module of the PyRITE Rust core.
//!
//! P0 spike surface (ADR-0024): the SplitMix64 streams, NumPy's `SeedSequence`,
//! collision stopping powers and the Urban straggling sampler. Fine-grained
//! functions mirror one Numba kernel each, for differential tests; the
//! `*_batch` and array functions are the coarse calls the boundary measures.
//!
//! Boundary rules: integers keep their Python meaning (a Numba `int64`
//! argument is `i64` here and reinterpreted as `u64` the way Numba does), NumPy
//! arguments must already be C-contiguous with the expected dtype, and array
//! work runs with the GIL released.

use numpy::ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use pyrite_rng::counter;
use pyrite_rng::lineage;
use pyrite_rng::seed_sequence::{SeedSequence, int_words};
use pyrite_transport::stopping;
use pyrite_transport::straggling::{self, ElementTable};

/// The bit pattern of a Numba `int64` argument, as `np.uint64(value)` reads it.
const fn bits(value: i64) -> u64 {
    value.cast_unsigned()
}

fn contiguous<'a, T: Element>(name: &str, array: &'a PyReadonlyArray1<'_, T>) -> PyResult<&'a [T]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 1-D array")))
}

fn check_lengths(columns: &[(&str, usize)]) -> PyResult<()> {
    let (first, expected) = columns[0];
    for &(name, len) in &columns[1..] {
        if len != expected {
            return Err(PyValueError::new_err(format!(
                "{name} has length {len}, but {first} has length {expected}"
            )));
        }
    }
    Ok(())
}

fn element_table<'a>(
    z: &'a PyReadonlyArray1<'_, f64>,
    j_kev: &'a PyReadonlyArray1<'_, f64>,
    k: &'a PyReadonlyArray1<'_, f64>,
    coeff: &'a PyReadonlyArray1<'_, f64>,
    e_cross_kev: &'a PyReadonlyArray1<'_, f64>,
) -> PyResult<ElementTable<'a>> {
    let (z, j_kev, k) = (
        contiguous("z", z)?,
        contiguous("j_kev", j_kev)?,
        contiguous("k", k)?,
    );
    let (coeff, e_cross_kev) = (
        contiguous("coeff", coeff)?,
        contiguous("e_cross_kev", e_cross_kev)?,
    );
    check_lengths(&[
        ("z", z.len()),
        ("j_kev", j_kev.len()),
        ("k", k.len()),
        ("coeff", coeff.len()),
        ("e_cross_kev", e_cross_kev.len()),
    ])?;
    ElementTable::new(z, j_kev, k, coeff, e_cross_kev)
        .ok_or_else(|| PyValueError::new_err("element table columns differ in length"))
}

fn matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

fn area(rows: usize, cols: usize) -> PyResult<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("requested array is too large"))
}

/// Sampled losses [keV] and advanced counters of a batch of flights.
type LossesAndCounters<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>);

/// Build facts of the extension: crate version, profile and target.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item(
        "profile",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    )?;
    info.set_item("target_arch", std::env::consts::ARCH)?;
    info.set_item("target_os", std::env::consts::OS)?;
    Ok(info)
}

/// Do nothing; measures the bare cost of crossing the boundary.
#[pyfunction]
const fn noop() {}

// ---- counter-addressed streams ---------------------------------------------

/// SplitMix64 finalizer (`kinematics._splitmix64`).
#[pyfunction]
const fn splitmix64(x: u64) -> u64 {
    counter::splitmix64(x)
}

/// Per-electron stream key (`kinematics._stream_key_scalar`).
#[pyfunction]
const fn stream_key(seed: i64, elec_id: i64) -> u64 {
    counter::stream_key(bits(seed), bits(elec_id))
}

/// Draw `counter` of stream `key` in [0, 1) (`kinematics._stream_uniform_scalar`).
#[pyfunction]
fn stream_uniform(key: u64, counter: u64) -> f64 {
    counter::stream_uniform(key, counter)
}

/// Stream keys of electrons `[start, start + n)` (`kinematics.stream_keys`).
#[pyfunction]
#[pyo3(signature = (seed, n, *, start = 0))]
fn stream_keys(
    py: Python<'_>,
    seed: u64,
    n: u64,
    start: u64,
) -> PyResult<Bound<'_, PyArray1<u64>>> {
    let end = start
        .checked_add(n)
        .ok_or_else(|| PyValueError::new_err("start + n exceeds uint64"))?;
    let keys: Vec<u64> = py.detach(|| (start..end).map(|e| counter::stream_key(seed, e)).collect());
    Ok(keys.into_pyarray(py))
}

/// Open-interval uniforms `u[e - start, c]` (`kinematics.counter_uniforms`).
#[pyfunction]
#[pyo3(signature = (root, n_electrons, n_draws, *, start = 0))]
fn counter_uniforms(
    py: Python<'_>,
    root: u64,
    n_electrons: usize,
    n_draws: usize,
    start: u64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let size = area(n_electrons, n_draws)?;
    let end = start
        .checked_add(n_electrons as u64)
        .ok_or_else(|| PyValueError::new_err("start + n_electrons exceeds uint64"))?;
    let values = py.detach(|| {
        let mut out = Vec::with_capacity(size);
        for electron in start..end {
            let key = counter::stream_key(root, electron);
            out.extend((0..n_draws as u64).map(|c| counter::open_uniform(key, c)));
        }
        out
    });
    matrix(py, n_electrons, n_draws, values)
}

/// `u[i, c]` in [0, 1): draw `c` of the stream keyed `keys[i]` (`lineage.keyed_uniforms`).
#[pyfunction]
fn keyed_uniforms<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, u64>,
    n_draws: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let keys = contiguous("keys", &keys)?;
    let size = area(keys.len(), n_draws)?;
    let values = py.detach(|| {
        let mut out = Vec::with_capacity(size);
        for &key in keys {
            out.extend((0..n_draws as u64).map(|c| counter::stream_uniform(key, c)));
        }
        out
    });
    matrix(py, keys.len(), n_draws, values)
}

/// Lineage keys of the `ordinal`-th `process` event of each parent (`lineage.daughter_keys`).
#[pyfunction]
fn daughter_keys<'py>(
    py: Python<'py>,
    parent_keys: PyReadonlyArray1<'py, u64>,
    process: u64,
    ordinal: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let parents = contiguous("parent_keys", &parent_keys)?;
    let ordinals = contiguous("ordinal", &ordinal)?;
    check_lengths(&[("parent_keys", parents.len()), ("ordinal", ordinals.len())])?;
    let keys: Vec<u64> = parents
        .iter()
        .zip(ordinals)
        .map(|(&parent, &n)| lineage::daughter_key(parent, process, n))
        .collect();
    Ok(keys.into_pyarray(py))
}

/// `SeedSequence(entropy, spawn_key=spawn_key).generate_state(n_words)` as uint32.
#[pyfunction]
#[pyo3(signature = (entropy, n_words, *, spawn_key = Vec::new()))]
fn seed_sequence_state(
    py: Python<'_>,
    entropy: u64,
    n_words: usize,
    spawn_key: Vec<u64>,
) -> Bound<'_, PyArray1<u32>> {
    SeedSequence::new(int_words(entropy), spawn_key)
        .generate_state_u32(n_words)
        .into_pyarray(py)
}

/// Root key of the `SeedSequence(seed).spawn(n_children)[index]` namespace
/// (`kinematics.child_stream_root`).
#[pyfunction]
fn child_stream_root(seed: u64, n_children: u64, index: u64) -> PyResult<u64> {
    if index >= n_children {
        return Err(PyIndexError::new_err("list index out of range"));
    }
    Ok(SeedSequence::from_seed(seed)
        .child(index)
        .generate_state_u64(1)[0])
}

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

// ---- collision stopping ------------------------------------------------------

/// Joy--Luo compound stopping power at each energy (`stopping._dEds_compound`).
#[pyfunction]
fn stopping_joy_luo_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, k, coeff) = (
        contiguous("j_kev", &j_kev)?,
        contiguous("k", &k)?,
        contiguous("coeff", &coeff)?,
    );
    check_lengths(&[
        ("j_kev", j_kev.len()),
        ("k", k.len()),
        ("coeff", coeff.len()),
    ])?;
    let energies = contiguous("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::joy_luo_compound(j_kev, k, coeff, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// Berger--Seltzer compound stopping power at each energy (`stopping._dEds_bs_compound`).
#[pyfunction]
fn stopping_bethe_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, coeff) = (contiguous("j_kev", &j_kev)?, contiguous("coeff", &coeff)?);
    check_lengths(&[("j_kev", j_kev.len()), ("coeff", coeff.len())])?;
    let energies = contiguous("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::bethe_compound(j_kev, coeff, delta, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// Spliced compound stopping power at each energy (`stopping._dEds_spliced_compound`).
#[pyfunction]
fn stopping_spliced_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    e_cross_kev: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, k, coeff) = (
        contiguous("j_kev", &j_kev)?,
        contiguous("k", &k)?,
        contiguous("coeff", &coeff)?,
    );
    let e_cross_kev = contiguous("e_cross_kev", &e_cross_kev)?;
    check_lengths(&[
        ("j_kev", j_kev.len()),
        ("k", k.len()),
        ("coeff", coeff.len()),
        ("e_cross_kev", e_cross_kev.len()),
    ])?;
    let energies = contiguous("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::spliced_compound(j_kev, k, coeff, e_cross_kev, delta, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// One element's spliced stopping power at each energy
/// (`straggling._dEds_spliced_element_scalar`).
#[pyfunction]
fn stopping_spliced_element<'py>(
    py: Python<'py>,
    j_kev: f64,
    k: f64,
    coeff: f64,
    e_cross_kev: f64,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energies = contiguous("energy_kev", &energy_kev)?;
    let out: Vec<f64> = energies
        .iter()
        .map(|&e| stopping::spliced_element(j_kev, k, coeff, e_cross_kev, delta, e))
        .collect();
    Ok(out.into_pyarray(py))
}

/// SBETHE log-log stopping power at each energy (`stopping._dEds_sbethe_scalar`).
#[pyfunction]
fn stopping_sbethe<'py>(
    py: Python<'py>,
    log_energy_kev: PyReadonlyArray1<'py, f64>,
    log_stopping: PyReadonlyArray1<'py, f64>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = contiguous("log_energy_kev", &log_energy_kev)?;
    let values = contiguous("log_stopping", &log_stopping)?;
    check_lengths(&[
        ("log_energy_kev", nodes.len()),
        ("log_stopping", values.len()),
    ])?;
    if nodes.is_empty() {
        return Err(PyValueError::new_err("the SBETHE table is empty"));
    }
    let energies = contiguous("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::sbethe(nodes, values, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

// ---- Urban straggling --------------------------------------------------------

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
#[pyfunction]
fn urban_poisson(lam: f64, key: u64, counter: u64) -> (i64, u64) {
    straggling::poisson(lam, key, counter)
}

/// Inverse CDF of the ionisation continuum (`straggling._urban_ionisation_keV`).
#[pyfunction]
fn urban_ionisation_kev(u: f64, t_up: f64) -> f64 {
    straggling::ionisation_kev(u, t_up)
}

/// One element's sampled loss and advanced counter (`straggling._urban_sample_element_keV`).
#[pyfunction]
fn urban_sample_element(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
    s_ang: f64,
    key: u64,
    counter: u64,
) -> (f64, u64) {
    straggling::sample_element(z, j_kev, c_kev_per_ang, e_kev, s_ang, key, counter)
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
    Ok(straggling::sample_compound(
        &table,
        delta,
        e_kev,
        s_ang,
        key,
        counter,
        stopping_scale,
    ))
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
    let energies = contiguous("energy_kev", &energy_kev)?;
    let steps = contiguous("s_ang", &s_ang)?;
    let keys = contiguous("keys", &keys)?;
    let counters = contiguous("counters", &counters)?;
    check_lengths(&[
        ("energy_kev", energies.len()),
        ("s_ang", steps.len()),
        ("keys", keys.len()),
        ("counters", counters.len()),
    ])?;
    let (losses, advanced): (Vec<f64>, Vec<u64>) = py.detach(|| {
        energies
            .iter()
            .zip(steps)
            .zip(keys)
            .zip(counters)
            .map(|(((&e, &s), &key), &counter)| {
                straggling::sample_compound(&table, delta, e, s, key, counter, stopping_scale)
            })
            .unzip()
    });
    Ok((losses.into_pyarray(py), advanced.into_pyarray(py)))
}

/// Private extension module of the PyRITE Rust core (ADR-0024).
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(noop, m)?)?;
    m.add_function(wrap_pyfunction!(splitmix64, m)?)?;
    m.add_function(wrap_pyfunction!(stream_key, m)?)?;
    m.add_function(wrap_pyfunction!(stream_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(counter_uniforms, m)?)?;
    m.add_function(wrap_pyfunction!(keyed_uniforms, m)?)?;
    m.add_function(wrap_pyfunction!(daughter_keys, m)?)?;
    m.add_function(wrap_pyfunction!(seed_sequence_state, m)?)?;
    m.add_function(wrap_pyfunction!(child_stream_root, m)?)?;
    m.add_function(wrap_pyfunction!(urban_stream_key, m)?)?;
    m.add_function(wrap_pyfunction!(urban_flight_key, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_joy_luo_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_bethe_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_spliced_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_spliced_element, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_sbethe, m)?)?;
    m.add_function(wrap_pyfunction!(urban_channels, m)?)?;
    m.add_function(wrap_pyfunction!(urban_moments_element, m)?)?;
    m.add_function(wrap_pyfunction!(urban_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(urban_ionisation_kev, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_element, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_compound, m)?)?;
    m.add_function(wrap_pyfunction!(urban_sample_compound_batch, m)?)?;
    Ok(())
}
