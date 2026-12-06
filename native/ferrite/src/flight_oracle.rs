//! Private qualification binding for one exact, inline material flight.

use ferrite_transport::{
    elsepa::Angles,
    flight_oracle::{Element, first_flight},
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type FloatRow<'py> = PyReadonlyArray1<'py, f64>;
type FloatMatrix<'py> = PyReadonlyArray2<'py, f64>;
type ElasticInput<'py> = (
    FloatRow<'py>,
    FloatRow<'py>,
    FloatMatrix<'py>,
    FloatMatrix<'py>,
    PyReadonlyArray2<'py, i32>,
);
type Outcome = (f64, f64, f64, [f64; 3], Option<usize>, u64);

fn table_error() -> PyErr {
    PyValueError::new_err("invalid first-flight table")
}

fn active_table(nodes: &[f64], values: &[f64]) -> bool {
    nodes.len() >= 2
        && nodes.len() == values.len()
        && nodes.iter().chain(values).all(|v| v.is_finite())
        && nodes.windows(2).all(|pair| pair[0] < pair[1])
}

#[pyfunction]
pub(crate) fn transport_first_flight(
    key: u64,
    energy: f64,
    cutoff: f64,
    direction: [f64; 3],
    stopping: (FloatRow<'_>, FloatRow<'_>),
    mu: FloatRow<'_>,
    elastic: Vec<ElasticInput<'_>>,
) -> PyResult<Outcome> {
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
    let log_e = contiguous("log_stopping_energy", &stopping.0)?;
    let log_s = contiguous("log_stopping_rate", &stopping.1)?;
    if !active_table(log_e, log_s) {
        return Err(table_error());
    }
    let mu = contiguous("mu", &mu)?;
    let mut elements = Vec::with_capacity(elastic.len());
    for (energy, rates, cdf, pdf, guide) in &elastic {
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
    let result = first_flight(key, energy, cutoff, direction, (log_e, log_s), &elements)
        .ok_or_else(table_error)?;
    Ok((
        result.length,
        result.energy,
        result.elapsed,
        result.direction,
        result.element,
        result.next_counter,
    ))
}
