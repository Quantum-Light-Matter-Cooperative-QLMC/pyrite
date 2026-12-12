//! Private qualification bindings for exact, inline material flights.

use ferrite_transport::{
    elsepa::Angles,
    flight_oracle::{Element, Entrance, Flight, first_flight, material_history},
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

pub(crate) type FloatRow<'py> = PyReadonlyArray1<'py, f64>;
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

pub(crate) struct FlightTables<'a> {
    pub(crate) stopping: (&'a [f64], &'a [f64]),
    pub(crate) elements: Vec<Element<'a>>,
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

pub(crate) fn flight_tables<'a>(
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

type ShellChannels<'py> = (
    FloatMatrix<'py>,
    FloatRow<'py>,
    FloatRow<'py>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
);
type ShellOutcome = (f64, i64, f64, f64, f64, f64, f64, bool);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn transport_hard_collision(
    target: f64,
    energies: [f64; 4],
    uniforms: [f64; 3],
    direction: [f64; 3],
    channels: ShellChannels<'_>,
    bracket: (usize, f64),
    secondaries: bool,
) -> PyResult<ShellOutcome> {
    let [energy_ev, end_kev, cutoff_kev, loss_cutoff_ev] = energies;
    let [u_w, u_q, u_phi] = uniforms;
    let [dx, dy, dz] = direction;
    let (rates, ionization, resonance, branches, codes) = channels;
    let [count, width] = rates.shape() else {
        unreachable!("PyReadonlyArray2 always has rank two");
    };
    ferrite_transport::hard_inelastic::sample_hard_collision(
        target,
        energy_ev,
        end_kev,
        cutoff_kev,
        u_w,
        u_q,
        u_phi,
        dx,
        dy,
        dz,
        contiguous("channel rates", &rates)?,
        *width,
        *count,
        bracket.0,
        bracket.1,
        contiguous("ionization energies", &ionization)?,
        contiguous("resonance energies", &resonance)?,
        contiguous("branch codes", &branches)?,
        contiguous("channel codes", &codes)?,
        loss_cutoff_ev,
        secondaries,
    )
    .ok_or_else(|| PyValueError::new_err("invalid hard collision channel table"))
}

type BremsTable<'py> = (
    FloatRow<'py>,
    FloatRow<'py>,
    FloatRow<'py>,
    FloatMatrix<'py>,
);
type RadiativeOutcome = ((f64, f64, f64), f64);

#[pyfunction]
pub fn transport_hard_photon(
    table: BremsTable<'_>,
    atomic_number: f64,
    energy_ev: f64,
    cutoff_ev: f64,
    uniform: f64,
    plasma_energy_ev: f64,
) -> PyResult<RadiativeOutcome> {
    use ferrite_transport::radiative::{
        radiative_moments_scalar, sample_hard_photon_energy_scalar,
    };

    let (incident, nominal, top, sdcs) = table;
    let incident = contiguous("incident energy", &incident)?;
    let nominal = contiguous("reduced energy", &nominal)?;
    let top = contiguous("upper reduced energy", &top)?;
    let shape = sdcs.shape();
    if incident.len() < 2
        || nominal.len() < 2
        || shape != [incident.len(), nominal.len()]
        || top.len() != incident.len()
        || !energy_ev.is_finite()
        || energy_ev <= 0.0
    {
        return Err(PyValueError::new_err(
            "invalid hard photon table or incident energy",
        ));
    }
    let sdcs = contiguous("scaled differential cross sections", &sdcs)?;
    let moments = radiative_moments_scalar(
        incident,
        nominal,
        top,
        sdcs,
        atomic_number,
        energy_ev,
        cutoff_ev,
        plasma_energy_ev,
    );
    let photon = sample_hard_photon_energy_scalar(
        incident,
        nominal,
        top,
        sdcs,
        atomic_number,
        energy_ev,
        cutoff_ev,
        uniform,
        plasma_energy_ev,
    )
    .map_err(|error| PyValueError::new_err(error.message()))?;
    Ok((moments, photon))
}

type ShellInputs<'py> = (
    f64,
    FloatRow<'py>,
    FloatRow<'py>,
    FloatRow<'py>,
    (
        FloatMatrix<'py>,
        FloatRow<'py>,
        FloatRow<'py>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i16>,
    ),
);
type BremsElement<'py> = (i32, f64, BremsTable<'py>);
pub(crate) type LayerInputs<'py> = (
    [f64; 2],
    StoppingInput<'py>,
    Vec<ElasticInput<'py>>,
    ShellInputs<'py>,
    Vec<BremsElement<'py>>,
);
type ElectronState = ([f64; 3], [f64; 3], f64, f64);
type ElectronRow = (
    ([f64; 3], [f64; 3]),
    [f64; 5],
    (usize, u64, u64, i8),
    (f64, i64, [f64; 3], f64, i16),
    [u64; 3],
);
type ElectronOutcome = (ElectronState, usize, i8, f64, [u64; 3], Vec<ElectronRow>);

pub(crate) fn shell_model<'a>(
    inputs: &'a ShellInputs<'_>,
) -> PyResult<ferrite_transport::electron::Shell<'a>> {
    use ferrite_transport::electron::{ChannelTable, Shell};
    let (cutoff_ev, grid, hard_rate, variance, (rate, ionization, resonance, branch, code)) =
        inputs;
    let grid = contiguous("shell energy grid", grid)?;
    let hard_rate = contiguous("shell total hard rate", hard_rate)?;
    let soft_variance = contiguous("shell soft variance", variance)?;
    let channels = code.len();
    let stride = rate.shape()[1];
    if !active_table(grid, hard_rate)
        || soft_variance.len() != grid.len()
        || rate.shape()[0] != channels
        || stride < grid.len()
        || ionization.len() != channels
        || resonance.len() != channels
        || branch.len() != channels
    {
        return Err(PyValueError::new_err("invalid electron shell table"));
    }
    Ok(Shell {
        grid,
        hard_rate,
        soft_variance,
        cutoff_ev: *cutoff_ev,
        channels: ChannelTable {
            stride,
            rate: contiguous("shell channel rates", rate)?,
            ionization: contiguous("shell ionization", ionization)?,
            resonance: contiguous("shell resonance", resonance)?,
            branch: contiguous("shell branch", branch)?,
            code: contiguous("shell channel", code)?,
        },
    })
}

pub(crate) fn brems_element<'a>(
    (atomic_number, density_cm3, (incident, nominal, top, sdcs)): &'a BremsElement<'_>,
) -> PyResult<ferrite_transport::electron::BremsElement<'a>> {
    if incident.len() < 2
        || nominal.len() < 2
        || top.len() != incident.len()
        || sdcs.shape() != [incident.len(), nominal.len()]
    {
        return Err(PyValueError::new_err("invalid electron BremsLib table"));
    }
    Ok(ferrite_transport::electron::BremsElement {
        atomic_number: *atomic_number,
        density_cm3: *density_cm3,
        incident: contiguous("BremsLib incident", incident)?,
        nominal: contiguous("BremsLib nominal", nominal)?,
        top: contiguous("BremsLib top", top)?,
        sdcs: contiguous("BremsLib SDCS", sdcs)?,
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn transport_electron_history(
    entrance: ([u64; 3], ElectronState, f64, bool),
    limits: (usize, f64, bool, bool),
    layers: Vec<LayerInputs<'_>>,
    interfaces: Vec<f64>,
    footprint: Option<[f64; 2]>,
    mu: FloatRow<'_>,
    radiation: (f64, FloatRow<'_>),
    bound: Option<Vec<f64>>,
    capacity: usize,
) -> PyResult<ElectronOutcome> {
    use ferrite_transport::{
        electron::{self, Control, Entrance, Layer, Radiative, Scratch, Stack, State},
        moment_lookup::layer_tables,
    };
    let (keys, (position, direction, energy, clock), cutoff, alive) = entrance;
    validate_entrance(energy, cutoff, direction)?;
    if layers.is_empty()
        || interfaces.len() + 1 != layers.len()
        || bound.as_ref().is_some_and(|v| v.len() != layers.len())
    {
        return Err(PyValueError::new_err("invalid electron layer stack"));
    }

    let (cutoff_ev, plasma) = &radiation;
    let plasma = contiguous("radiative plasma and moments", plasma)?;
    let n_layers = layers.len();
    let moments = if plasma.len() == n_layers {
        None
    } else {
        Some(layer_tables(plasma, n_layers).map_err(PyValueError::new_err)?)
    };
    let layers = layers
        .iter()
        .enumerate()
        .map(|(i, (bounds, stopping, elastic, shell, brems))| {
            let elastic = flight_tables(stopping, &mu, elastic)?;
            Ok(Layer {
                bounds: *bounds,
                stopping: elastic.stopping,
                elastic: elastic
                    .elements
                    .into_iter()
                    .map(ferrite_transport::electron::Elastic::Elsepa)
                    .collect(),
                cutoff_bound: bound.as_ref().map(|v| v[i]),
                shell: shell_model(shell)?,
                radiative: Radiative {
                    elements: brems.iter().map(brems_element).collect::<PyResult<_>>()?,
                    cutoff_ev: *cutoff_ev,
                    plasma_ev: plasma[i],
                    prepared_moments: moments.as_ref().map(|tables| &tables[i]),
                },
                mixed: None,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let stack = Stack {
        interfaces: &interfaces,
        thickness: layers[n_layers - 1].bounds[1],
        layers: &layers,
        footprint,
    };
    let (max_steps, max_de_frac, secondaries, straggling) = limits;
    let control = Control {
        max_steps,
        max_de_frac,
        secondaries,
        straggling,
        cone: None,
    };
    let mut rows = Vec::new();
    rows.try_reserve_exact(capacity.min(max_steps))
        .map_err(|_| {
            pyo3::exceptions::PyMemoryError::new_err("electron history output allocation failed")
        })?;
    let outcome = electron::run(
        Entrance {
            state: State {
                position,
                direction,
                energy,
                clock,
            },
            alive,
            cutoff,
            keys,
            split_key: 0,
        },
        &control,
        &stack,
        &mut Scratch::new(&stack),
        capacity,
        |_, row| {
            rows.push((
                (row.direction, row.midpoint),
                [
                    row.length,
                    row.energy,
                    row.clock,
                    row.end_energy,
                    row.end_clock,
                ],
                (row.layer, row.flight, row.substep, row.event as i8),
                (
                    row.hard_loss,
                    row.channel,
                    row.secondary,
                    row.photon_energy,
                    row.photon_z,
                ),
                row.counters,
            ))
        },
        |_| {},
    )
    .map_err(|e| PyValueError::new_err(format!("invalid electron flight: {e:?}")))?;
    let State {
        position,
        direction,
        energy,
        clock,
    } = outcome.state;
    Ok((
        (position, direction, energy, clock),
        outcome.count,
        outcome.exit as i8,
        outcome.straggling_loss,
        outcome.counters,
        rows,
    ))
}
