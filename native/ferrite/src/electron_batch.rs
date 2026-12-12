//! Detached width-one launch with copied inputs and compatibility columns.

use std::time::Instant;

use ferrite_transport::electron::{
    self, Cone, Control, Entrance, Outcome, Row, Scratch, SplitCopy, State,
};
use numpy::{
    IntoPyArray, PyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
    ndarray::{Array2, Dimension, Ix1, Ix2},
};
use pyo3::{
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
    types::{PyList, PyListMethods, PyTuple, PyTupleMethods},
};

use crate::{
    arrays::contiguous,
    electron_copy::{AnalyticInput, CopiedStack, MixedInput},
    flight_oracle::{FloatRow, LayerInputs},
};

type EntryInputs<'py> = (
    [PyReadonlyArray1<'py, u64>; 3],
    PyReadonlyArray1<'py, bool>,
    FloatRow<'py>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    FloatRow<'py>,
    FloatRow<'py>,
);
type LaunchOutcome<'py> = Bound<'py, PyTuple>;

/// Detector-cone splitting from Python: the unit axis, `cos` and `sin` of the
/// half-angle, the `[target_weight, E_min, u_ref]` policy, the copy slots per
/// electron and the population's split keys.
type ConeInput<'py> = (
    [f64; 3],
    f64,
    f64,
    [f64; 3],
    usize,
    PyReadonlyArray1<'py, u64>,
);

/// Kept copies as (lane, slot, copy), slot below the per-electron capacity.
type Copies = Vec<(usize, usize, SplitCopy)>;

fn capacity_vector<T>(size: usize) -> PyResult<Vec<T>> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(size)
        .map_err(|_| PyMemoryError::new_err("Ferrite electron batch allocation failed"))?;
    Ok(vector)
}

fn entrances(
    inputs: &EntryInputs<'_>,
    start: usize,
    count: usize,
    split_keys: Option<&[u64]>,
) -> PyResult<Vec<Entrance>> {
    let (keys, alive, clock, pos, dirs, energy, cutoff) = inputs;
    let population = energy.len();
    let range = start
        ..start
            .checked_add(count)
            .filter(|&end| end <= population)
            .ok_or_else(|| PyValueError::new_err("Ferrite electron range outside population"))?;
    if keys.iter().any(|key| key.len() != population)
        || alive.len() != population
        || clock.len() != population
        || cutoff.len() != population
        || pos.shape() != [population, 3]
        || dirs.shape() != [population, 3]
        || split_keys.is_some_and(|keys| keys.len() != population)
    {
        return Err(PyValueError::new_err(
            "incompatible Ferrite electron state columns",
        ));
    }
    let keys = [
        contiguous("elastic keys", &keys[0])?,
        contiguous("inelastic keys", &keys[1])?,
        contiguous("radiative keys", &keys[2])?,
    ];
    let alive = contiguous("alive", alive)?;
    let clock = contiguous("clock", clock)?;
    let pos = contiguous("positions", pos)?.as_chunks::<3>().0;
    let dirs = contiguous("directions", dirs)?.as_chunks::<3>().0;
    let energy = contiguous("energy", energy)?;
    let cutoff = contiguous("cutoffs", cutoff)?;
    let mut out = capacity_vector(count)?;
    for e in range {
        out.push(Entrance {
            state: State {
                position: pos[e],
                direction: dirs[e],
                energy: energy[e],
                clock: clock[e],
            },
            alive: alive[e],
            cutoff: cutoff[e],
            keys: keys.map(|key| key[e]),
            split_key: split_keys.map_or(0, |keys| keys[e]),
        });
    }
    Ok(out)
}

fn batch(
    stack: &CopiedStack,
    (start, capacity): (usize, usize),
    config: Control,
    entrances: Vec<Entrance>,
    rows: &mut Vec<(usize, i64, Row)>,
    outcomes: &mut Vec<Outcome>,
    (copies, copy_capacity): (&mut Copies, usize),
) -> Result<(), electron::Error> {
    stack.with_stack(|stack| {
        let mut scratch = Scratch::new(stack);
        for (lane, entry) in entrances.into_iter().enumerate() {
            let mut slot = 0;
            let outcome = electron::run(
                entry,
                &config,
                stack,
                &mut scratch,
                capacity,
                |index, row| {
                    rows.push((lane * capacity + index, (start + lane) as i64, row));
                },
                |copy| {
                    // Copies past the slots are counted by the outcome, not kept.
                    if slot < copy_capacity {
                        copies.push((lane, slot, copy));
                        slot += 1;
                    }
                },
            )?;
            outcomes.push(outcome);
        }
        Ok(())
    })
}

fn vector<'py, T: numpy::Element>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = T>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut out = capacity_vector(values.len())?;
    out.extend(values);
    Ok(out.into_pyarray(py).into_any())
}

fn triples<'py>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = [f64; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = values.len();
    let len = n
        .checked_mul(3)
        .ok_or_else(|| PyMemoryError::new_err("Ferrite electron vector column too large"))?;
    let mut data = capacity_vector(len)?;
    data.extend(values.flatten());
    let array = Array2::from_shape_vec((n, 3), data).expect("checked column shape");
    Ok(array.into_pyarray(py).into_any())
}

fn fill_output<T: numpy::Element, D: Dimension>(
    output: &Bound<'_, PyArray<T, D>>,
    length: usize,
    values: impl Iterator<Item = T>,
) -> PyResult<()> {
    if output.len() != length || !output.is_c_contiguous() {
        return Err(PyValueError::new_err("invalid Ferrite owned column layout"));
    }
    let mut output = output
        .try_readwrite()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    for (place, value) in output.as_slice_mut()?.iter_mut().zip(values) {
        *place = value;
    }
    Ok(())
}

struct ColumnWriter<'py> {
    py: Python<'py>,
    output: Option<Bound<'py, PyTuple>>,
    next: usize,
}

impl<'py> ColumnWriter<'py> {
    fn vector<T: numpy::Element>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(output) = &self.output else {
            return vector(self.py, values);
        };
        let column = output.get_item(self.next)?;
        self.next += 1;
        fill_output(column.cast::<PyArray<T, Ix1>>()?, values.len(), values)?;
        Ok(column)
    }

    fn triples(
        &mut self,
        values: impl ExactSizeIterator<Item = [f64; 3]>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(output) = &self.output else {
            return triples(self.py, values);
        };
        let column = output.get_item(self.next)?;
        self.next += 1;
        let array = column.cast::<PyArray<f64, Ix2>>()?;
        if array.shape() != [values.len(), 3] {
            return Err(PyValueError::new_err(
                "invalid Ferrite owned triple column shape",
            ));
        }
        fill_output(array, array.len(), values.flatten())?;
        Ok(column)
    }
}

fn columns<'py>(
    py: Python<'py>,
    rows: &[(usize, i64, Row)],
    secondaries: bool,
    allocate_output: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let data = || rows.iter().map(|(_, _, row)| row);
    let output = if let Some(allocate) = allocate_output {
        let provided = allocate
            .call1((rows.len(), secondaries))?
            .cast_into::<PyTuple>()?;
        if provided.len() != 17 {
            return Err(PyValueError::new_err(
                "Ferrite owned output requires 17 columns",
            ));
        }
        Some(provided)
    } else {
        None
    };
    let slots = if output.is_some() {
        py.None().into_bound(py)
    } else {
        vector(py, rows.iter().map(|(slot, _, _)| *slot))?
    };
    let mut writer = ColumnWriter {
        py,
        output,
        next: 0,
    };
    PyTuple::new(
        py,
        [
            slots,
            writer.triples(data().map(|r| r.direction))?,
            writer.triples(data().map(|r| r.midpoint))?,
            writer.vector(data().map(|r| r.length))?,
            writer.vector(data().map(|r| r.energy))?,
            writer.vector(data().map(|r| r.clock))?,
            writer.vector(rows.iter().map(|(_, id, _)| *id))?,
            writer.vector(data().map(|r| r.layer as i16))?,
            writer.vector(data().map(|r| r.end_energy))?,
            writer.vector(data().map(|r| r.end_clock))?,
            writer.vector(data().map(|r| r.flight as i64))?,
            writer.vector(data().map(|r| r.substep as i64))?,
            writer.vector(data().map(|r| r.event as i8))?,
            writer.vector(data().map(|r| r.hard_loss))?,
            writer.vector(data().map(|r| r.channel as i16))?,
            if secondaries {
                writer.triples(data().map(|r| r.secondary))?
            } else {
                writer.triples(std::iter::empty())?
            },
            writer.vector(data().map(|r| r.photon_energy))?,
            writer.vector(data().map(|r| r.photon_z))?,
        ],
    )
}

#[pyfunction]
pub(crate) fn electron_scratch_row_bytes() -> usize {
    size_of::<(usize, i64, Row)>()
}

#[pyfunction]
#[pyo3(signature = (range, limits, inputs, layers, interfaces, footprint, mu, radiation, bound, *, profile=None, allocate_output=None, analytic_elastic=None, mixed_elastic=None, cone_split=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn transport_electron_batch<'py>(
    py: Python<'py>,
    range: (usize, usize, usize),
    limits: (usize, f64, bool, bool),
    inputs: EntryInputs<'_>,
    layers: Vec<LayerInputs<'_>>,
    interfaces: Vec<f64>,
    footprint: Option<[f64; 2]>,
    mu: FloatRow<'_>,
    radiation: (f64, FloatRow<'_>),
    bound: Option<Vec<f64>>,
    profile: Option<&Bound<'py, PyList>>,
    allocate_output: Option<&Bound<'py, PyAny>>,
    analytic_elastic: Option<Vec<Vec<AnalyticInput>>>,
    mixed_elastic: Option<MixedInput<'_>>,
    cone_split: Option<ConeInput<'_>>,
) -> PyResult<LaunchOutcome<'py>> {
    let stamp = || profile.map(|_| Instant::now());
    let elapsed = |start: Option<Instant>| start.map_or(0, |time| time.elapsed().as_nanos());
    let (start, count, capacity) = range;
    let (max_steps, max_de_frac, secondaries, straggling) = limits;
    let entrance_start = stamp();
    let (cone, copy_capacity, split_keys) = match &cone_split {
        Some((axis, cos_c, sin_c, policy, slots, keys)) => {
            if !axis
                .iter()
                .chain([cos_c, sin_c])
                .chain(policy)
                .all(|v| v.is_finite())
                || policy[0] <= 0.0
            {
                return Err(PyValueError::new_err(
                    "invalid Ferrite detector-cone policy",
                ));
            }
            let cone = Cone {
                axis: *axis,
                cos_c: *cos_c,
                sin_c: *sin_c,
                policy: *policy,
            };
            (
                Some(cone),
                *slots,
                Some(contiguous("cone split keys", keys)?),
            )
        }
        None => (None, 0, None),
    };
    let entries = entrances(&inputs, start, count, split_keys)?;
    let entrance_ns = elapsed(entrance_start);
    let table_start = stamp();
    let stack = CopiedStack::from_python(
        &layers,
        interfaces,
        footprint,
        &mu,
        radiation,
        bound,
        (analytic_elastic, mixed_elastic),
    )?;
    let table_ns = elapsed(table_start);
    let reserve_start = stamp();
    let config = Control {
        max_steps,
        max_de_frac,
        secondaries,
        straggling,
        cone,
    };
    let slots = capacity
        .checked_mul(count)
        .ok_or_else(|| PyMemoryError::new_err("Ferrite electron batch slot count overflows"))?;
    let prefix = capacity
        .min(max_steps)
        .checked_mul(count)
        .ok_or_else(|| PyMemoryError::new_err("Ferrite electron batch row count overflows"))?;
    let mut rows = capacity_vector(prefix.min(slots))?;
    let mut outcomes = capacity_vector(count)?;
    let mut copies = Vec::new();
    let reserve_ns = elapsed(reserve_start);
    let flight_start = stamp();
    py.detach(|| {
        batch(
            &stack,
            (start, capacity),
            config,
            entries,
            &mut rows,
            &mut outcomes,
            (&mut copies, copy_capacity),
        )
    })
    .map_err(|e| PyValueError::new_err(format!("invalid Ferrite electron flight: {e:?}")))?;
    let flight_ns = elapsed(flight_start);
    let row_capacity = rows.capacity();
    let outcome_capacity = outcomes.capacity();
    let column_start = stamp();
    let rows = columns(py, &rows, secondaries, allocate_output)?;
    let state = PyTuple::new(
        py,
        [
            vector(py, outcomes.iter().map(|r| r.count as i64))?,
            vector(py, outcomes.iter().map(|r| r.exit as i8))?,
            triples(py, outcomes.iter().map(|r| r.state.position))?,
            triples(py, outcomes.iter().map(|r| r.state.direction))?,
            vector(py, outcomes.iter().map(|r| r.state.energy))?,
            vector(py, outcomes.iter().map(|r| r.state.clock))?,
            vector(py, outcomes.iter().map(|r| r.straggling_loss))?,
        ],
    )?;
    if let Some(profile) = profile {
        profile.append((
            entrance_ns,
            table_ns,
            reserve_ns,
            flight_ns,
            elapsed(column_start),
            count * size_of::<Entrance>(),
            row_capacity * size_of::<(usize, i64, Row)>(),
            outcome_capacity * size_of::<Outcome>(),
        ))?;
    }
    let mut out = vec![rows.into_any(), state.into_any()];
    if cone_split.is_some() {
        out.push(copy_columns(py, &outcomes, &copies)?.into_any());
    }
    PyTuple::new(py, out)
}

/// Copies made per lane, then the kept copies' lane, slot, position,
/// direction, energy, clock, weight and flight.
fn copy_columns<'py>(
    py: Python<'py>,
    outcomes: &[Outcome],
    copies: &Copies,
) -> PyResult<Bound<'py, PyTuple>> {
    let each = || copies.iter().map(|(_, _, copy)| copy);
    PyTuple::new(
        py,
        [
            vector(py, outcomes.iter().map(|r| r.copies as i64))?,
            vector(py, copies.iter().map(|(lane, _, _)| *lane as i64))?,
            vector(py, copies.iter().map(|(_, slot, _)| *slot as i64))?,
            triples(py, each().map(|c| c.position))?,
            triples(py, each().map(|c| c.direction))?,
            vector(py, each().map(|c| c.energy))?,
            vector(py, each().map(|c| c.clock))?,
            vector(py, each().map(|c| c.weight))?,
            vector(py, each().map(|c| c.flight as i64))?,
        ],
    )
}
