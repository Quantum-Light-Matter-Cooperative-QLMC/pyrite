//! Bindings of the counter-addressed streams and NumPy-compatible RNGs
//! (`montecarlo/transport/kinematics.py`, `lineage.py`).

use std::sync::Mutex;

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods,
    PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt};

use pyrite_rng::counter;
use pyrite_rng::generator::{BitGenerator, ChoiceError, Generator};
use pyrite_rng::lineage;
use pyrite_rng::pcg64::Pcg64;
use pyrite_rng::philox::{Philox, PhiloxState};
use pyrite_rng::seed_sequence::{SeedSequence, int_words};

use crate::common::{area, bits, check_lengths, contiguous, matrix};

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
    n: usize,
    start: u64,
) -> PyResult<Bound<'_, PyArray1<u64>>> {
    // np.arange converts its first two elements to uint64 before filling the
    // rest with wrapping arithmetic.
    if start == u64::MAX && n > 1 {
        return Err(PyOverflowError::new_err(
            "second electron index exceeds uint64",
        ));
    }
    let mut keys = reserved_vec(n)?;
    let keys = py.detach(move || {
        keys.extend(
            (0..n).map(|offset| counter::stream_key(seed, start.wrapping_add(offset as u64))),
        );
        keys
    });
    Ok(keys.into_pyarray(py))
}

/// Open-interval uniforms `u[e - start, c]` (`kinematics.counter_uniforms`).
#[pyfunction]
#[pyo3(signature = (root, n_electrons, n_draws, *, start = 0))]
fn counter_uniforms(
    py: Python<'_>,
    root: u64,
    n_electrons: usize,
    n_draws: isize,
    start: u64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let n_draws = n_draws.max(0) as usize;
    let size = float_output_len(n_electrons, n_draws)?;
    let mut values = reserved_vec(size)?;
    let values = py.detach(move || {
        if n_draws != 0 {
            for offset in 0..n_electrons {
                let key = counter::stream_key(root, start.wrapping_add(offset as u64));
                values.extend((0..n_draws as u64).map(|c| counter::open_uniform(key, c)));
            }
        }
        values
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
    let rows = keys.len();
    let size = float_output_len(rows, n_draws)?;
    let keys = copy_slice(keys)?;
    let mut values = reserved_vec(size)?;
    let values = py.detach(move || {
        for key in keys {
            values.extend((0..n_draws as u64).map(|c| counter::stream_uniform(key, c)));
        }
        values
    });
    matrix(py, rows, n_draws, values)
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
    let mut keys = reserved_vec(parents.len())?;
    keys.extend(
        parents
            .iter()
            .zip(ordinals)
            .map(|(&parent, &n)| lineage::daughter_key(parent, process, n)),
    );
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
) -> PyResult<Bound<'_, PyArray1<u32>>> {
    let words = SeedSequence::new(int_words(entropy), spawn_key)
        .try_generate_state_u32(n_words)
        .map_err(|err| PyMemoryError::new_err(err.to_string()))?;
    Ok(words.into_pyarray(py))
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

#[derive(Clone)]
enum NumpyBitGenerator {
    Pcg64(Pcg64),
    Philox(Philox),
}

impl BitGenerator for NumpyBitGenerator {
    fn next_u64(&mut self) -> u64 {
        match self {
            Self::Pcg64(rng) => rng.next_u64(),
            Self::Philox(rng) => rng.next_u64(),
        }
    }

    fn next_u32(&mut self) -> u32 {
        match self {
            Self::Pcg64(rng) => rng.next_u32(),
            Self::Philox(rng) => rng.next_u32(),
        }
    }
}

/// A NumPy-compatible generator backed by PCG64 or Philox.
#[pyclass(frozen, module = "pyrite._native")]
pub(crate) struct NumpyGenerator {
    generator: Mutex<Generator<NumpyBitGenerator>>,
}

#[pymethods]
impl NumpyGenerator {
    #[new]
    fn new(seed: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rng = Pcg64::from_seed_sequence(&integer_seed_sequence(seed)?);
        Ok(Self::from_bit_generator(NumpyBitGenerator::Pcg64(rng)))
    }

    /// Construct Philox from one nonnegative integer seed or one direct uint128 key.
    #[staticmethod]
    #[pyo3(signature = (seed = None, key = None))]
    fn philox(seed: Option<&Bound<'_, PyAny>>, key: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let rng = match (seed, key) {
            (Some(seed), None) => Philox::from_seed_sequence(&integer_seed_sequence(seed)?),
            (None, Some(key)) => {
                let key = key.extract::<u128>().map_err(|err| {
                    if err.is_instance_of::<PyOverflowError>(key.py()) {
                        PyValueError::new_err("key must be positive and less than 2**128.")
                    } else {
                        err
                    }
                })?;
                Philox::from_key(key)
            }
            _ => return Err(PyValueError::new_err("provide exactly one of seed or key")),
        };
        Ok(Self::from_bit_generator(NumpyBitGenerator::Philox(rng)))
    }

    /// Restore the complete state dictionary from a NumPy Philox bit generator.
    #[staticmethod]
    fn philox_from_state(state_dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let state = read_philox_state(state_dict)?;
        let rng = Philox::from_state(state)
            .ok_or_else(|| PyValueError::new_err("buffer_pos must be between 1 and 4"))?;
        Ok(Self::from_bit_generator(NumpyBitGenerator::Philox(rng)))
    }

    /// Draw a uniform float64 or a one-dimensional array of them.
    #[pyo3(signature = (n = None))]
    fn random<'py>(&self, py: Python<'py>, n: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(n) = n {
            return Ok(self
                .draw_array(py, n, |rng, out| {
                    rng.fill_random(out);
                    Ok(())
                })?
                .into_any());
        }
        let value = self
            .generator
            .lock_py_attached(py)
            .expect("generator lock poisoned")
            .random();
        Ok(PyFloat::new(py, value).into_any())
    }

    /// Draw a standard normal or a one-dimensional float64 array.
    #[pyo3(signature = (n = None))]
    fn standard_normal<'py>(
        &self,
        py: Python<'py>,
        n: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(n) = n {
            return Ok(self
                .draw_array(py, n, |rng, out| {
                    rng.fill_standard_normal(out);
                    Ok(())
                })?
                .into_any());
        }
        let value = self
            .generator
            .lock_py_attached(py)
            .expect("generator lock poisoned")
            .standard_normal();
        Ok(PyFloat::new(py, value).into_any())
    }

    /// Draw a Python int or a one-dimensional int64 array in [low, high).
    #[pyo3(signature = (low, high, n = None))]
    fn integers<'py>(
        &self,
        py: Python<'py>,
        low: i64,
        high: i128,
        n: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let bad_bounds = || {
            PyValueError::new_err(if high > i128::from(i64::MAX) + 1 {
                "high is out of bounds for int64"
            } else {
                "low >= high"
            })
        };
        if let Some(n) = n {
            return Ok(self
                .draw_array(py, n, |rng, out| {
                    rng.fill_integers(low, high, out).ok_or_else(bad_bounds)
                })?
                .into_any());
        }
        let value = self
            .generator
            .lock_py_attached(py)
            .expect("generator lock poisoned")
            .integers(low, high)
            .ok_or_else(bad_bounds)?;
        Ok(PyInt::new(py, value).into_any())
    }

    /// Draw a one-dimensional array of raw uint64 values.
    fn random_raw<'py>(&self, py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyArray1<u64>>> {
        self.draw_array(py, n, |rng, out| {
            rng.fill_raw(out);
            Ok(())
        })
    }

    /// Sample an integer range or a one-dimensional int64 or float64 array.
    #[pyo3(signature = (a, size = None, replace = true, p = None))]
    fn choice<'py>(
        &self,
        a: &Bound<'py, PyAny>,
        size: Option<isize>,
        replace: bool,
        p: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = a.py();
        let array = if a.is_instance_of::<PyUntypedArray>() {
            // Match NumPy's ndarray behavior for array subclasses.
            let np = PyModule::import(py, "numpy")?;
            Some(
                np.call_method1("asarray", (a,))?
                    .cast_into::<PyUntypedArray>()?,
            )
        } else {
            None
        };
        let population = if let Some(array) = &array {
            let dtype = array.dtype();
            if array.ndim() != 1 || dtype.itemsize() != 8 || !matches!(dtype.kind(), b'i' | b'f') {
                return Err(PyValueError::new_err(
                    "a must be a 1-D int64 or float64 array",
                ));
            }
            array.len() as i128
        } else {
            a.extract::<i128>()?
        };
        if population <= 0 && size != Some(0) {
            return Err(PyValueError::new_err(if array.is_some() {
                "a cannot be empty unless no samples are taken"
            } else {
                "a must be a positive integer unless no samples are taken"
            }));
        }
        let count = usize::try_from(size.unwrap_or(1))
            .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))?;
        let (probabilities, tolerance) = choice_probabilities(py, p)?;
        let indices = py.detach(move || {
            self.generator
                .lock()
                .expect("generator lock poisoned")
                .choice(
                    population,
                    count,
                    replace,
                    probabilities.as_deref(),
                    tolerance,
                )
                .map_err(|err| match err {
                    ChoiceError::Allocation(error) => PyMemoryError::new_err(error.to_string()),
                    _ => PyValueError::new_err(err.to_string()),
                })
        })?;
        match (size, array) {
            (None, None) => Ok(PyInt::new(py, indices[0]).into_any()),
            (None, Some(array)) => array.get_item(indices[0]),
            (Some(_), None) => Ok(indices.into_pyarray(py).into_any()),
            (Some(_), Some(array)) => array.call_method1("take", (indices.into_pyarray(py),)),
        }
    }

    /// Return NumPy's state dictionary. PCG64 defaults to its inner state for compatibility.
    #[pyo3(signature = (*, full = false))]
    fn state<'py>(&self, py: Python<'py>, full: bool) -> PyResult<Bound<'py, PyDict>> {
        let rng = self
            .generator
            .lock_py_attached(py)
            .expect("generator lock poisoned")
            .bit_generator()
            .clone();
        match rng {
            NumpyBitGenerator::Pcg64(rng) => pcg64_state_dict(py, &rng, full),
            NumpyBitGenerator::Philox(rng) => philox_state_dict(py, rng.state()),
        }
    }
}

impl NumpyGenerator {
    /// Lend the generator to a native sampler running with the GIL released.
    pub(crate) fn lock_generator(
        &self,
    ) -> PyResult<std::sync::MutexGuard<'_, Generator<impl BitGenerator>>> {
        self.generator
            .lock()
            .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("generator lock poisoned"))
    }

    fn from_bit_generator(bit_generator: NumpyBitGenerator) -> Self {
        Self {
            generator: Mutex::new(Generator::new(bit_generator)),
        }
    }

    fn draw_array<'py, T: Element + Copy + Default>(
        &self,
        py: Python<'py>,
        n: usize,
        fill: impl FnOnce(&mut Generator<NumpyBitGenerator>, &mut [T]) -> PyResult<()> + Send,
    ) -> PyResult<Bound<'py, PyArray1<T>>> {
        let values = py.detach(|| {
            let mut values = reserved_vec(n)?;
            values.resize(n, T::default());
            fill(
                &mut self.generator.lock().expect("generator lock poisoned"),
                &mut values,
            )?;
            Ok::<_, PyErr>(values)
        })?;
        Ok(values.into_pyarray(py))
    }
}

fn integer_seed_sequence(seed: &Bound<'_, PyAny>) -> PyResult<SeedSequence> {
    if let Ok(seed) = seed.extract::<u64>() {
        return Ok(SeedSequence::from_seed(seed));
    }
    // NumPy splits arbitrary-size integer seeds into little-endian uint32 words.
    let index = PyModule::import(seed.py(), "operator")?.getattr("index")?;
    let seed = index.call1((seed,))?;
    if seed.lt(0)? {
        return Err(PyValueError::new_err("expected non-negative integer"));
    }
    let n_words = seed
        .call_method0("bit_length")?
        .extract::<usize>()?
        .div_ceil(32);
    let bytes = seed.call_method1("to_bytes", (n_words * 4, "little"))?;
    let bytes = bytes.cast::<PyBytes>()?.as_bytes();
    let words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes);
    Ok(SeedSequence::new(words.collect(), Vec::new()))
}

fn choice_probabilities(
    py: Python<'_>,
    p: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<Vec<f64>>, f64)> {
    let mut tolerance = f64::EPSILON.sqrt();
    let Some(p) = p else {
        return Ok((None, tolerance));
    };
    p.len()?;
    let np = PyModule::import(py, "numpy")?;
    if let Ok(array) = p.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        if dtype.kind() == b'f' && dtype.itemsize() < size_of::<f64>() {
            let epsilon = np.call_method1("finfo", (dtype,))?.getattr("eps")?;
            let dtype_tolerance = np.call_method1("sqrt", (epsilon,))?.extract::<f64>()?;
            tolerance = tolerance.max(dtype_tolerance);
        }
    }
    // Own the probability buffer while the sampler runs detached from Python.
    let array = np.call_method1("asarray", (p, "float64"))?;
    let array = array
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyValueError::new_err("p must be 1-dimensional"))?;
    let mut probabilities = reserved_vec(array.len())?;
    probabilities.extend(array.try_readonly()?.as_array().iter().copied());
    Ok((Some(probabilities), tolerance))
}

fn reserved_vec<T>(size: usize) -> PyResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|err| PyMemoryError::new_err(err.to_string()))?;
    Ok(values)
}

/// Copy an array slice into fallibly allocated Rust-owned storage.
pub(super) fn copy_slice<T: Copy>(slice: &[T]) -> PyResult<Vec<T>> {
    let mut values = reserved_vec(slice.len())?;
    values.extend_from_slice(slice);
    Ok(values)
}

/// Element count for a float64 matrix with byte-sized dimensions that fit NumPy.
pub(super) fn float_output_len(rows: usize, cols: usize) -> PyResult<usize> {
    // Even empty NumPy arrays require the product of their nonzero dimensions
    // to fit in the platform's signed byte count.
    if area(rows.max(1), cols.max(1))? > isize::MAX as usize / size_of::<f64>() {
        return Err(PyValueError::new_err("requested array is too large"));
    }
    Ok(rows * cols)
}

fn state_item<'py>(dict: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(name)?
        .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
}

fn read_philox_state(dict: &Bound<'_, PyDict>) -> PyResult<PhiloxState> {
    let is_philox = dict
        .get_item("bit_generator")?
        .map(|name| name.eq("Philox"))
        .transpose()?
        .unwrap_or_default();
    if !is_philox {
        return Err(PyValueError::new_err("state must be for a Philox PRNG"));
    }
    let state = state_item(dict, "state")?.cast_into::<PyDict>()?;
    let buffer_pos = state_item(dict, "buffer_pos")?.extract::<i64>()?;
    let has_uint32 = state_item(dict, "has_uint32")?.extract::<u8>()?;
    if has_uint32 > 1 {
        return Err(PyValueError::new_err("has_uint32 must be 0 or 1"));
    }
    Ok(PhiloxState {
        counter: state_item(&state, "counter")?.extract()?,
        key: state_item(&state, "key")?.extract()?,
        buffer: state_item(dict, "buffer")?.extract()?,
        buffer_pos: buffer_pos.try_into().unwrap_or(0),
        has_uint32: has_uint32 != 0,
        uinteger: state_item(dict, "uinteger")?.extract()?,
    })
}

fn pcg64_state_dict<'py>(py: Python<'py>, rng: &Pcg64, full: bool) -> PyResult<Bound<'py, PyDict>> {
    let (state, increment) = rng.state();
    let inner = PyDict::new(py);
    inner.set_item("state", state)?;
    inner.set_item("inc", increment)?;
    if !full {
        return Ok(inner);
    }
    let (has_uint32, uinteger) = rng.uint32_state();
    let result = PyDict::new(py);
    result.set_item("bit_generator", "PCG64")?;
    result.set_item("state", inner)?;
    result.set_item("has_uint32", u8::from(has_uint32))?;
    result.set_item("uinteger", uinteger)?;
    Ok(result)
}

fn philox_state_dict(py: Python<'_>, state: PhiloxState) -> PyResult<Bound<'_, PyDict>> {
    let inner = PyDict::new(py);
    inner.set_item("counter", state.counter.to_vec().into_pyarray(py))?;
    inner.set_item("key", state.key.to_vec().into_pyarray(py))?;
    let result = PyDict::new(py);
    result.set_item("bit_generator", "Philox")?;
    result.set_item("state", inner)?;
    result.set_item("buffer", state.buffer.to_vec().into_pyarray(py))?;
    result.set_item("buffer_pos", state.buffer_pos)?;
    result.set_item("has_uint32", u8::from(state.has_uint32))?;
    result.set_item("uinteger", state.uinteger)?;
    Ok(result)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(splitmix64, m)?)?;
    m.add_function(wrap_pyfunction!(stream_key, m)?)?;
    m.add_function(wrap_pyfunction!(stream_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(counter_uniforms, m)?)?;
    m.add_function(wrap_pyfunction!(keyed_uniforms, m)?)?;
    m.add_function(wrap_pyfunction!(daughter_keys, m)?)?;
    m.add_function(wrap_pyfunction!(seed_sequence_state, m)?)?;
    m.add_function(wrap_pyfunction!(child_stream_root, m)?)?;
    m.add_class::<NumpyGenerator>()?;
    Ok(())
}
