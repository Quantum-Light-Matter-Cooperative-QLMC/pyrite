//! Private qualification bindings for exact, inline material flights.

use ferrite_transport::{
    elsepa::Angles,
    flight_oracle::{Element, Entrance, Flight, first_flight, material_history},
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type FloatRow<'py> = PyReadonlyArray1<'py, f64>;
type FloatMatrix<'py> = PyReadonlyArray2<'py, f64>;
type StoppingInput<'py> = (FloatRow<'py>, FloatRow<'py>);
type ElasticInput<'py> = (
    FloatRow<'py>,
    FloatRow<'py>,
    FloatMatrix<'py>,
    FloatMatrix<'py>,
    PyReadonlyArray2<'py, i32>,
);
type Outcome = (f64, f64, f64, [f64; 3], Option<usize>, u64);
type HistoryOutcome = (usize, bool, Vec<Outcome>);

struct FlightTables<'a> {
    stopping: (&'a [f64], &'a [f64]),
    elements: Vec<Element<'a>>,
}

fn table_error() -> PyErr {
    PyValueError::new_err("invalid first-flight table")
}

fn active_table(nodes: &[f64], values: &[f64]) -> bool {
    nodes.len() >= 2
        && nodes.len() == values.len()
        && nodes.iter().chain(values).all(|v| v.is_finite())
        && nodes.windows(2).all(|pair| pair[0] < pair[1])
}

fn validate_entrance(energy: f64, cutoff: f64, direction: [f64; 3]) -> PyResult<()> {
    let norm = direction.iter().map(|v| v * v).sum::<f64>();
    if !energy.is_finite()
        || !cutoff.is_finite()
        || cutoff <= 0.0
        || energy <= cutoff
        || !norm.is_finite()
        || (norm - 1.0).abs() > 1e-12
    {
        return Err(PyValueError::new_err("invalid first-flight entrance state"));
    }
    Ok(())
}

fn flight_tables<'a>(
    stopping: &'a StoppingInput<'_>,
    mu: &'a FloatRow<'_>,
    elastic: &'a [ElasticInput<'_>],
) -> PyResult<FlightTables<'a>> {
    let log_e = contiguous("log_stopping_energy", &stopping.0)?;
    let log_s = contiguous("log_stopping_rate", &stopping.1)?;
    if !active_table(log_e, log_s) {
        return Err(table_error());
    }
    let mu = contiguous("mu", mu)?;
    let mut elements = Vec::with_capacity(elastic.len());
    for (energy, rates, cdf, pdf, guide) in elastic {
        let nodes = contiguous("log_elastic_energy", energy)?;
        let log_rate = contiguous("log_elastic_rate", rates)?;
        if !active_table(nodes, log_rate)
            || cdf.shape() != [nodes.len(), mu.len()]
            || pdf.shape() != cdf.shape()
            || guide.shape()[0] != nodes.len()
        {
            return Err(table_error());
        }
        let angles = Angles::new(
            nodes,
            contiguous("cdf", cdf)?,
            contiguous("pdf", pdf)?,
            mu,
            contiguous("guide", guide)?,
            guide.shape()[1],
        )
        .ok_or_else(table_error)?;
        elements.push(Element {
            log_energy: nodes,
            log_rate,
            angles,
        });
    }
    Ok(FlightTables {
        stopping: (log_e, log_s),
        elements,
    })
}

fn outcome(result: Flight) -> Outcome {
    (
        result.length,
        result.energy,
        result.elapsed,
        result.direction,
        result.element,
        result.next_counter,
    )
}

#[pyfunction]
pub(crate) fn transport_first_flight(
    key: u64,
    energy: f64,
    cutoff: f64,
    direction: [f64; 3],
    stopping: StoppingInput<'_>,
    mu: FloatRow<'_>,
    elastic: Vec<ElasticInput<'_>>,
) -> PyResult<Outcome> {
    validate_entrance(energy, cutoff, direction)?;
    let tables = flight_tables(&stopping, &mu, &elastic)?;
    first_flight(
        key,
        energy,
        cutoff,
        direction,
        tables.stopping,
        &tables.elements,
    )
    .map(outcome)
    .ok_or_else(table_error)
}

#[pyfunction]
pub(crate) fn transport_material_history(
    entrance: (u64, f64, f64, [f64; 3]),
    stopping: StoppingInput<'_>,
    mu: FloatRow<'_>,
    elastic: Vec<ElasticInput<'_>>,
    max_flights: usize,
    capacity: usize,
) -> PyResult<HistoryOutcome> {
    let (key, energy, cutoff, direction) = entrance;
    validate_entrance(energy, cutoff, direction)?;
    if max_flights == 0 {
        return Err(PyValueError::new_err("max_flights must be positive"));
    }
    let tables = flight_tables(&stopping, &mu, &elastic)?;
    let result = material_history(
        Entrance {
            key,
            energy,
            cutoff,
            direction,
        },
        tables.stopping,
        &tables.elements,
        max_flights,
        capacity,
    )
    .ok_or_else(table_error)?;
    Ok((
        result.count,
        result.cutoff_stopped,
        result.rows.into_iter().map(outcome).collect(),
    ))
}
