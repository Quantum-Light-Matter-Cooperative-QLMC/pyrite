//! Detached width-one launch with copied inputs and compatibility columns.

use std::time::Instant;

use ferrite_transport::electron::{self, Control, Entrance, Outcome, Row, Scratch, State};
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2,
};
use pyo3::{
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
    types::{PyList, PyListMethods, PyTuple},
};

use crate::{
    arrays::contiguous,
    electron_copy::CopiedStack,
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
type LaunchOutcome<'py> = (Bound<'py, PyTuple>, Bound<'py, PyTuple>);

fn capacity_vector<T>(size: usize) -> PyResult<Vec<T>> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(size)
        .map_err(|_| PyMemoryError::new_err("Ferrite electron batch allocation failed"))?;
    Ok(vector)
}

fn entrances(inputs: &EntryInputs<'_>, start: usize, count: usize) -> PyResult<Vec<Entrance>> {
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
        });
    }
    Ok(out)
}

fn batch(
    stack: &CopiedStack,
    start: usize,
    capacity: usize,
    config: Control,
    entrances: Vec<Entrance>,
    rows: &mut Vec<(usize, i64, Row)>,
    outcomes: &mut Vec<Outcome>,
) -> Result<(), electron::Error> {
    stack.with_stack(|stack| {
        let mut scratch = Scratch::new(stack);
        for (lane, entry) in entrances.into_iter().enumerate() {
            let outcome = electron::run(
                entry,
                &config,
                stack,
                &mut scratch,
                capacity,
                |index, row| {
                    rows.push((lane * capacity + index, (start + lane) as i64, row));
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

fn columns<'py>(
    py: Python<'py>,
    rows: &[(usize, i64, Row)],
    secondaries: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let data = || rows.iter().map(|(_, _, row)| row);
    let null_directions = std::iter::empty::<[f64; 3]>;
    let secondary = if secondaries {
        triples(py, data().map(|r| r.secondary))?
    } else {
        triples(py, null_directions())?
    };
    PyTuple::new(
        py,
        [
            vector(py, rows.iter().map(|(slot, _, _)| *slot))?,
            triples(py, data().map(|r| r.direction))?,
            triples(py, data().map(|r| r.midpoint))?,
            vector(py, data().map(|r| r.length))?,
            vector(py, data().map(|r| r.energy))?,
            vector(py, data().map(|r| r.clock))?,
            vector(py, rows.iter().map(|(_, id, _)| *id))?,
            vector(py, data().map(|r| r.layer as i16))?,
            vector(py, data().map(|r| r.end_energy))?,
            vector(py, data().map(|r| r.end_clock))?,
            vector(py, data().map(|r| r.flight as i64))?,
            vector(py, data().map(|r| r.substep as i64))?,
            vector(py, data().map(|r| r.event as i8))?,
            vector(py, data().map(|r| r.hard_loss))?,
            vector(py, data().map(|r| r.channel as i16))?,
            secondary,
            vector(py, data().map(|r| r.photon_energy))?,
            vector(py, data().map(|r| r.photon_z))?,
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (range, limits, inputs, layers, interfaces, footprint, mu, radiation, bound, *, profile=None))]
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
) -> PyResult<LaunchOutcome<'py>> {
    let stamp = || profile.map(|_| Instant::now());
    let elapsed = |start: Option<Instant>| start.map_or(0, |time| time.elapsed().as_nanos());
    let (start, count, capacity) = range;
    let (max_steps, max_de_frac, secondaries, straggling) = limits;
    let entrance_start = stamp();
    let entries = entrances(&inputs, start, count)?;
    let entrance_ns = elapsed(entrance_start);
    let table_start = stamp();
    let stack = CopiedStack::from_python(&layers, interfaces, footprint, &mu, radiation, bound)?;
    let table_ns = elapsed(table_start);
    let reserve_start = stamp();
    let config = Control {
        max_steps,
        max_de_frac,
        secondaries,
        straggling,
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
    let reserve_ns = elapsed(reserve_start);
    let flight_start = stamp();
    py.detach(|| {
        batch(
            &stack,
            start,
            capacity,
            config,
            entries,
            &mut rows,
            &mut outcomes,
        )
    })
    .map_err(|e| PyValueError::new_err(format!("invalid Ferrite electron flight: {e:?}")))?;
    let flight_ns = elapsed(flight_start);
    let row_capacity = rows.capacity();
    let outcome_capacity = outcomes.capacity();
    let column_start = stamp();
    let rows = columns(py, &rows, secondaries)?;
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
    Ok((rows, state))
}
