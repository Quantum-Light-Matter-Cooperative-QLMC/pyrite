//! NumPy binding for the validated CPU path of `photon_histories.py`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{
    PyBaseException, PyIndexError, PyKeyError, PyMemoryError, PyOverflowError, PyRuntimeError,
    PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyrite_transport::pair_production::PairError;
use pyrite_transport::photoelectric::PhotoelectricError;
use pyrite_transport::photon_histories::{
    self as histories, Aperture, Component, Element, Histories, HistoryError, Knots,
    LEDGER_COLUMNS, Options, PhotoShell, Relaxation, Scene, Source, Staged,
};
use pyrite_transport::photon_navigation::{Layer, PhotonBox};
use pyrite_transport::photon_sampling::PhotonError;
use pyrite_transport::photon_scattering::ComptonShells;
use pyrite_transport::relaxation::{Branch, Daughters, RelaxationError, Shell};

type Range = (usize, usize);
type KnotRanges = (Range, Range);
type Stage<T> = (Option<T>, Option<usize>);
type ComptonInput = (Vec<i64>, Range, Range, Range);
type PhotoInput = (i64, f64, KnotRanges);
type ShellInput = (
    i64,
    f64,
    Vec<i64>,
    Range,
    Range,
    Vec<i64>,
    Vec<i64>,
    Range,
    Range,
);
type ElementInput = (
    Stage<(i64, [KnotRanges; 5])>,
    Stage<KnotRanges>,
    Stage<KnotRanges>,
    Stage<ComptonInput>,
    Stage<Vec<PhotoInput>>,
    Stage<(i64, Vec<ShellInput>)>,
);
type MaterialInput<'py> = (
    PyReadonlyArray1<'py, f64>,
    Vec<ElementInput>,
    Vec<Py<PyBaseException>>,
);
type SourceInput<'py> = (
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, u64>,
    bool,
    Option<PyReadonlyArray1<'py, u64>>,
);
type Geometry<const N: usize> = ([f64; 3], [[f64; 3]; 3], [f64; N]);
type SceneInput = (
    Vec<[f64; 2]>,
    Vec<Geometry<3>>,
    Vec<Vec<Component>>,
    [Option<f64>; 2],
    Option<Geometry<2>>,
);
type HistoryColumns<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
);

fn invalid_tables() -> PyErr {
    PyValueError::new_err("invalid photon material table bundle")
}

fn stage<T, U>(input: Stage<T>, unpack: impl FnOnce(T) -> PyResult<U>) -> PyResult<Staged<U>> {
    match input {
        (Some(input), None) => Ok(Ok(unpack(input)?)),
        (None, Some(index)) => Ok(Err(index)),
        _ => Err(invalid_tables()),
    }
}

fn column(data: &[f64], (start, stop): Range) -> PyResult<&[f64]> {
    data.get(start..stop).ok_or_else(invalid_tables)
}

fn knots(data: &[f64], (x, y): KnotRanges) -> PyResult<Knots<'_>> {
    Ok(Knots {
        x: column(data, x)?,
        y: column(data, y)?,
    })
}

fn branches(
    daughters: impl ExactSizeIterator<Item = Daughters>,
    energies: &[f64],
    probabilities: &[f64],
) -> PyResult<Vec<Branch>> {
    if daughters.len() != energies.len() || daughters.len() != probabilities.len() {
        return Err(invalid_tables());
    }
    Ok(daughters
        .zip(energies)
        .zip(probabilities)
        .map(|((daughters, &energy_ev), &probability)| Branch {
            daughters,
            energy_ev,
            probability,
        })
        .collect())
}

fn shell(
    data: &[f64],
    (designator, binding_ev, rad, rad_e, rad_p, first, second, aug_e, aug_p): ShellInput,
) -> PyResult<Shell> {
    if first.len() != second.len() {
        return Err(invalid_tables());
    }
    Ok(Shell {
        designator,
        binding_ev,
        radiative: branches(
            rad.into_iter().map(Daughters::Radiative),
            column(data, rad_e)?,
            column(data, rad_p)?,
        )?,
        auger: branches(
            first
                .into_iter()
                .zip(second)
                .map(|(a, b)| Daughters::Auger(a, b)),
            column(data, aug_e)?,
            column(data, aug_p)?,
        )?,
    })
}

fn element<'a>(data: &'a [f64], packed: &'a ElementInput) -> PyResult<Element<'a>> {
    let (rates, coherent, incoherent, compton, photoelectric, relaxation) = packed;
    let attenuation = stage(*rates, |(z, sections)| {
        let [a, b, c, d, e] = sections;
        Ok((
            z,
            [
                knots(data, a)?,
                knots(data, b)?,
                knots(data, c)?,
                knots(data, d)?,
                knots(data, e)?,
            ],
        ))
    })?;
    let atomic_number = attenuation.as_ref().map_or(0, |(z, _)| *z);
    let compton = stage((compton.0.as_ref(), compton.1), |(designators, n, b, j)| {
        Ok(ComptonShells {
            designators,
            electrons: column(data, *n)?,
            binding_energy_ev: column(data, *b)?,
            profile_j0_au: column(data, *j)?,
        })
    })?;
    Ok(Element {
        atomic_number,
        rates: attenuation.map(|(_, sections)| sections),
        coherent: stage(*coherent, |ranges| knots(data, ranges))?,
        incoherent: stage(*incoherent, |ranges| knots(data, ranges))?,
        compton,
        photoelectric: stage((photoelectric.0.as_ref(), photoelectric.1), |shells| {
            shells
                .iter()
                .map(|&(designator, binding_ev, ranges)| {
                    Ok(PhotoShell {
                        designator,
                        binding_ev,
                        rates: knots(data, ranges)?,
                    })
                })
                .collect()
        })?,
        relaxation: stage((relaxation.0.as_ref(), relaxation.1), |(z, shells)| {
            Ok(Relaxation {
                atomic_number: *z,
                shells: shells
                    .iter()
                    .cloned()
                    .map(|row| shell(data, row))
                    .collect::<PyResult<_>>()?,
            })
        })?,
    })
}

fn sources(
    (position, direction, energy, weight, history, event, kinds, unsigned_kind, keys): SourceInput<
        '_,
    >,
) -> PyResult<Vec<Source>> {
    let n = energy.len()?;
    let position = position.as_array();
    let direction = direction.as_array();
    if position.dim() != (n, 3)
        || direction.dim() != (n, 3)
        || [weight.len()?, history.len()?, event.len()?, kinds.len()?]
            .into_iter()
            .any(|len| len != n)
        || keys
            .as_ref()
            .map(|keys| keys.len())
            .transpose()?
            .is_some_and(|len| len != n)
    {
        return Err(PyValueError::new_err(
            "invalid photon history source column shapes",
        ));
    }
    let energy = energy.as_array();
    let weight = weight.as_array();
    let history = history.as_array();
    let event = event.as_array();
    let kinds = kinds.as_array();
    let keys = keys.as_ref().map(|keys| keys.as_array());
    Ok((0..n)
        .map(|i| Source {
            position: std::array::from_fn(|j| position[[i, j]]),
            direction: std::array::from_fn(|j| direction[[i, j]]),
            energy: energy[i],
            weight: weight[i],
            history: history[i],
            event: event[i],
            key: keys.map(|keys| keys[i]),
            kind: if unsigned_kind {
                i128::from(kinds[i])
            } else {
                i128::from(kinds[i] as i64)
            },
        })
        .collect())
}

fn photon_error(error: PhotonError) -> PyErr {
    match error {
        PhotonError::Value(message) => PyValueError::new_err(message),
        PhotonError::Runtime(message) => PyRuntimeError::new_err(message),
        PhotonError::Index(message) => PyIndexError::new_err(message),
        PhotonError::ZeroDivision => PyZeroDivisionError::new_err(error.message()),
    }
}

fn relaxation_error(error: RelaxationError) -> PyErr {
    match error {
        RelaxationError::Photon(error) => photon_error(error),
        RelaxationError::MissingBinding(shell) => PyKeyError::new_err(shell),
        RelaxationError::SumOverflow => PyOverflowError::new_err("intermediate overflow in fsum"),
    }
}

fn py_error(py: Python<'_>, error: HistoryError, errors: &[Py<PyBaseException>]) -> PyErr {
    match error {
        HistoryError::Photon(error) => photon_error(error),
        HistoryError::Relaxation(error)
        | HistoryError::Photoelectric(PhotoelectricError::Sampling(error)) => {
            relaxation_error(error)
        }
        HistoryError::Photoelectric(PhotoelectricError::SauterPowerOverflow) => {
            PyOverflowError::new_err("Sauter gamma squared overflowed")
        }
        HistoryError::Pair(PairError::AtomicNumber(z)) => PyValueError::new_err(format!(
            "pair-production screening radius is tabulated for Z=1..99, not {z}"
        )),
        HistoryError::Pair(PairError::BelowThreshold) => {
            PyValueError::new_err("pair production requires a photon energy above 2 m_e c^2")
        }
        HistoryError::Pair(PairError::ZeroDivision) => {
            PyZeroDivisionError::new_err("float division by zero")
        }
        HistoryError::Pair(PairError::RejectionLimit) => {
            PyRuntimeError::new_err("pair reduced-energy rejection did not converge")
        }
        HistoryError::Table(index) => errors
            .get(index)
            .map(|err| PyErr::from_value(err.bind(py).clone().into_any()))
            .unwrap_or_else(invalid_tables),
        HistoryError::Memory => PyMemoryError::new_err("could not grow the photon draw prefix"),
    }
}

fn scalar<T: numpy::Element>(dict: &Bound<'_, PyDict>, name: &str, values: Vec<T>) -> PyResult<()> {
    dict.set_item(name, PyArray1::from_vec(dict.py(), values))
}

fn inferred<T: numpy::Element>(
    dict: &Bound<'_, PyDict>,
    name: &str,
    values: Vec<T>,
) -> PyResult<()> {
    // _columns uses np.array(()) for empty rows, which defaults to float64.
    if values.is_empty() {
        scalar::<f64>(dict, name, Vec::new())
    } else {
        scalar(dict, name, values)
    }
}

fn vectors<const N: usize>(
    dict: &Bound<'_, PyDict>,
    name: &str,
    values: Vec<[f64; N]>,
) -> PyResult<()> {
    let shape = (values.len(), N);
    let array = Array2::from_shape_vec(shape, values.into_flattened())
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    dict.set_item(name, array.into_pyarray(dict.py()))
}

// The reference infers each table's dtype from its Python int values.
fn source_kinds(dict: &Bound<'_, PyDict>, kinds: Vec<i128>) -> PyResult<()> {
    let wide = |&kind: &i128| kind > i128::from(i64::MAX);
    if kinds.iter().all(|kind| !wide(kind)) {
        inferred(
            dict,
            "source_kind",
            kinds.iter().map(|&kind| kind as i64).collect(),
        )
    } else if kinds.iter().all(wide) {
        scalar(
            dict,
            "source_kind",
            kinds.iter().map(|&kind| kind as u64).collect(),
        )
    } else {
        scalar(
            dict,
            "source_kind",
            kinds.iter().map(|&kind| kind as f64).collect(),
        )
    }
}

fn columns(py: Python<'_>, out: Histories) -> PyResult<HistoryColumns<'_>> {
    let exits = PyDict::new(py);
    let charged = PyDict::new(py);
    let interactions = PyDict::new(py);
    let ledger = PyDict::new(py);

    macro_rules! column {
        ($store:ident, $dict:ident, $name:literal, $rows:ident, $($field:ident).+) => {
            $store(&$dict, $name, out.$rows.iter().map(|row| row.$($field).+).collect())?
        };
    }

    column!(vectors, exits, "position_ang", exits, photon.position);
    column!(vectors, exits, "direction", exits, photon.direction);
    column!(scalar, exits, "energy_eV", exits, photon.energy);
    column!(scalar, exits, "weight", exits, photon.weight);
    column!(scalar, exits, "key", exits, photon.key);
    source_kinds(
        &exits,
        out.exits.iter().map(|row| row.photon.kind).collect(),
    )?;
    column!(inferred, exits, "generation", exits, photon.generation);
    column!(inferred, exits, "detected", exits, detected);
    column!(vectors, exits, "local_ang", exits, local);
    column!(scalar, exits, "history_id", exits, photon.history);

    column!(inferred, charged, "species", charged, species);
    column!(inferred, charged, "channel", charged, channel);
    column!(vectors, charged, "position_ang", charged, particle.position);
    column!(vectors, charged, "direction", charged, particle.direction);
    column!(scalar, charged, "kinetic_eV", charged, particle.energy);
    column!(scalar, charged, "weight", charged, particle.weight);
    column!(scalar, charged, "key", charged, particle.key);
    source_kinds(
        &charged,
        out.charged.iter().map(|row| row.particle.kind).collect(),
    )?;
    column!(
        inferred,
        charged,
        "generation",
        charged,
        particle.generation
    );
    column!(scalar, charged, "history_id", charged, particle.history);

    column!(
        vectors,
        interactions,
        "position_ang",
        interactions,
        photon.position
    );
    column!(
        scalar,
        interactions,
        "energy_eV",
        interactions,
        photon.energy
    );
    column!(scalar, interactions, "key", interactions, photon.key);
    column!(
        inferred,
        interactions,
        "generation",
        interactions,
        photon.generation
    );
    column!(inferred, interactions, "layer", interactions, layer);
    column!(inferred, interactions, "element", interactions, element);
    column!(inferred, interactions, "channel", interactions, channel);
    column!(
        scalar,
        interactions,
        "history_id",
        interactions,
        photon.history
    );

    scalar(&ledger, "history_id", out.history_ids)?;
    let complete = out
        .ledger
        .last()
        .into_iter()
        .flatten()
        .map(|&value| value == 0.0)
        .collect();
    for (name, values) in LEDGER_COLUMNS.into_iter().zip(out.ledger) {
        scalar(&ledger, name, values)?;
    }
    scalar(&ledger, "complete", complete)?;
    Ok((exits, charged, interactions, ledger))
}

/// Run the Rust twin of `photon_histories.track_photon_histories` on a packed CPU scene.
#[pyfunction]
fn photon_track_histories<'py>(
    py: Python<'py>,
    source: SourceInput<'py>,
    scene: SceneInput,
    materials: MaterialInput<'py>,
    options: (u64, f64, f64, usize),
) -> PyResult<HistoryColumns<'py>> {
    let sources = sources(source)?;
    let (faces, boxes, compositions, footprint, aperture) = scene;
    if faces.len() + boxes.len() != compositions.len() {
        return Err(PyValueError::new_err("invalid photon scene table indices"));
    }
    let (data, packed, errors) = materials;
    let (seed, photon_cutoff, electron_cutoff, max_generations) = options;
    let data: Vec<_> = data.as_array().iter().copied().collect();
    let elements = packed
        .iter()
        .map(|tables| element(&data, tables))
        .collect::<PyResult<Vec<_>>>()?;
    let layers: Vec<_> = faces
        .into_iter()
        .zip(&compositions)
        .map(|(faces, composition)| Layer {
            faces,
            densities: composition.iter().map(|&(_, density)| density).collect(),
        })
        .collect();
    let boxes: Vec<_> = boxes
        .into_iter()
        .map(|(center, axes, half)| PhotonBox { center, axes, half })
        .collect();
    let aperture = aperture.map(|(center, axes, half)| Aperture { center, axes, half });
    let scene = Scene {
        layers: &layers,
        boxes: &boxes,
        compositions: &compositions,
        elements: &elements,
        footprint,
        aperture,
    };
    let options = Options {
        seed,
        photon_cutoff,
        electron_cutoff,
        max_generations,
    };
    let result = py
        .detach(|| histories::track(&sources, &scene, &options))
        .map_err(|error| py_error(py, error, &errors))?;
    columns(py, result)
}

/// Register the private CPU photon-history queue.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(photon_track_histories, m)?)
}
