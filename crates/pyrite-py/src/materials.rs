//! Bindings of the plain-number kernels in `materials.crystal` and
//! `materials._structure_factors`.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    Complex64, Element, IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyComplex;

use crate::common::{check_lengths, flat, owned};
use pyrite_materials::MaterialsError;
use pyrite_materials::chantler;
use pyrite_materials::crystal::{self, Complex, Lattice};
use pyrite_materials::spline::reduced_energy;
use pyrite_materials::{attenuation, photon, spline, thermal};

fn material_error(err: MaterialsError) -> PyErr {
    match err {
        MaterialsError::InfiniteMillerIndex => PyOverflowError::new_err(err.message()),
        _ => PyValueError::new_err(err.message()),
    }
}

fn lattice(system: &str, lengths: [f64; 3], angles_deg: [f64; 3]) -> PyResult<Lattice> {
    let [a, _, c] = lengths;
    Ok(match system {
        "cubic" => Lattice::Cubic(a),
        "tetragonal" => Lattice::Tetragonal([a, c]),
        "orthorhombic" => Lattice::Orthorhombic(lengths),
        "hexagonal" => Lattice::Hexagonal([a, c]),
        "general" => Lattice::General {
            lengths,
            angles_deg,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown crystal system '{system}'"
            )));
        }
    })
}

fn rows<T: Element + Copy>(name: &str, array: &PyReadonlyArray2<'_, T>) -> PyResult<Vec<[T; 3]>> {
    if array.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3)"
        )));
    }
    Ok(flat(name, array)?.as_chunks::<3>().0.to_vec())
}

fn core_complex(value: Complex64) -> Complex {
    Complex::new(value.re, value.im)
}

fn python_complex(py: Python<'_>, value: Complex) -> Bound<'_, PyComplex> {
    PyComplex::from_doubles(py, value.re, value.im)
}

fn complex_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: Vec<Complex64>,
) -> PyResult<Bound<'py, PyAny>> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py).into_any())
}

/// Direct cell vectors in angstroms (`crystal._direct_lattice_vectors`).
#[pyfunction]
#[pyo3(signature = (system, lengths, angles_deg = [90.0; 3]))]
fn materials_direct_lattice_vectors(
    system: &str,
    lengths: [f64; 3],
    angles_deg: [f64; 3],
) -> PyResult<[[f64; 3]; 3]> {
    Ok(crystal::direct_lattice_vectors(lattice(
        system, lengths, angles_deg,
    )?))
}

/// Three-vector cross product (`crystal._cross3`).
#[pyfunction]
fn materials_cross3(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    crystal::cross3(u, v)
}

/// Reciprocal basis rows in inverse angstroms (`crystal._reciprocal_basis`).
#[pyfunction]
#[pyo3(signature = (system, lengths, angles_deg = [90.0; 3]))]
fn materials_reciprocal_basis(
    system: &str,
    lengths: [f64; 3],
    angles_deg: [f64; 3],
) -> PyResult<[[f64; 3]; 3]> {
    Ok(crystal::reciprocal_basis(lattice(
        system, lengths, angles_deg,
    )?))
}

/// Reciprocal vector and magnitude in inverse angstroms (`crystal.reciprocal_g_vector`).
#[pyfunction]
#[pyo3(signature = (hkl, system, lengths, angles_deg = [90.0; 3]))]
fn materials_reciprocal_g_vector(
    hkl: [f64; 3],
    system: &str,
    lengths: [f64; 3],
    angles_deg: [f64; 3],
) -> PyResult<([f64; 3], f64)> {
    Ok(crystal::reciprocal_g_vector(
        hkl,
        lattice(system, lengths, angles_deg)?,
    ))
}

/// Relativistic speed for an electron kinetic energy in eV (`crystal.beta_from_Ee`).
#[pyfunction(name = "materials_beta_from_Ee")]
fn materials_beta_from_ee(energy_ev: f64) -> f64 {
    crystal::beta_from_ee(energy_ev)
}

/// Reciprocal magnitude for a plane spacing in angstroms (`crystal.g_mag`).
#[pyfunction]
fn materials_g_mag(d_ang: f64) -> f64 {
    crystal::g_mag(d_ang)
}

/// Amplitude Debye-Waller factor (`crystal.debye_waller`).
#[pyfunction]
fn materials_debye_waller(g_invang: f64, b_ang2: f64) -> f64 {
    crystal::debye_waller(g_invang, b_ang2)
}

/// Unit-cell amplitude (`crystal.structure_factor`). The last form-factor axis
/// indexes atoms. Any leading axes become the shape of the output.
#[pyfunction]
#[pyo3(signature = (hkl, positions, form_factors, g_invang, b_ang2, bonding = None))]
fn materials_structure_factor<'py>(
    py: Python<'py>,
    hkl: [f64; 3],
    positions: PyReadonlyArray2<'py, f64>,
    form_factors: PyReadonlyArrayDyn<'py, Complex64>,
    g_invang: f64,
    b_ang2: f64,
    bonding: Option<&Bound<'py, PyComplex>>,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = rows("positions", &positions)?;
    let Some((&atoms, shape)) = form_factors.shape().split_last() else {
        return Err(PyValueError::new_err("form factors must have an atom axis"));
    };
    if atoms != positions.len() {
        return Err(material_error(MaterialsError::FormFactorLength));
    }
    let factors: Vec<_> = flat("form_factors", &form_factors)?
        .iter()
        .copied()
        .map(core_complex)
        .collect();
    let bonding = bonding.map(|z| Complex::new(z.real(), z.imag()));
    let amplitude = |factors: &[Complex]| {
        crystal::structure_factor(hkl, &positions, factors, g_invang, b_ang2, bonding)
    };
    if shape.is_empty() {
        let value = py.detach(|| amplitude(&factors)).map_err(material_error)?;
        return Ok(python_complex(py, value).into_any());
    }

    let count = shape
        .iter()
        .try_fold(1_usize, |size, axis| size.checked_mul(*axis))
        .ok_or_else(|| PyValueError::new_err("form-factor output shape is too large"))?;
    let values = py
        .detach(|| {
            (0..count)
                .map(|index| {
                    let start = index * atoms;
                    let value = amplitude(&factors[start..start + atoms])?;
                    Ok(Complex64::new(value.re, value.im))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(material_error)?;
    complex_array(py, shape, values)
}

/// Susceptibility from the unit-cell amplitude (`crystal.chi_g`). For an
/// energy array, the amplitude can be scalar or have the same shape.
#[pyfunction]
fn materials_chi_g<'py>(
    py: Python<'py>,
    s: &Bound<'py, PyAny>,
    photon_energy_ev: &Bound<'py, PyAny>,
    volume_ang3: f64,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(energies) = photon_energy_ev.cast::<PyArrayDyn<f64>>() {
        let energies = energies
            .try_readonly()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let energy_values = owned("photon_energy_ev", &energies)?;
        let shape = energies.shape();
        let values = if let Ok(amplitudes) = s.cast::<PyArrayDyn<Complex64>>() {
            let amplitudes = amplitudes
                .try_readonly()
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            if amplitudes.shape() != shape {
                return Err(PyValueError::new_err(
                    "amplitudes must have the photon energy shape",
                ));
            }
            let amplitudes = owned("s", &amplitudes)?;
            py.detach(|| {
                energy_values
                    .iter()
                    .zip(amplitudes)
                    .map(|(&energy, amplitude)| {
                        let z = crystal::chi_g(core_complex(amplitude), energy, volume_ang3, true);
                        Complex64::new(z.re, z.im)
                    })
                    .collect()
            })
        } else {
            let s = s.cast::<PyComplex>()?;
            let amplitude = Complex::new(s.real(), s.imag());
            py.detach(|| {
                energy_values
                    .iter()
                    .map(|&energy| {
                        let z = crystal::chi_g(amplitude, energy, volume_ang3, true);
                        Complex64::new(z.re, z.im)
                    })
                    .collect()
            })
        };
        return complex_array(py, shape, values);
    }
    let s = s.cast::<PyComplex>()?;
    let energy = photon_energy_ev.extract::<f64>()?;
    let value = crystal::chi_g(Complex::new(s.real(), s.imag()), energy, volume_ang3, false);
    Ok(python_complex(py, value).into_any())
}

/// Static lookup from a decoded table (`crystal.bonding_charge_correction`).
#[pyfunction]
fn materials_bonding_charge_correction<'py>(
    py: Python<'py>,
    hkl: [f64; 3],
    keys: PyReadonlyArray2<'py, i64>,
    corrections: PyReadonlyArray1<'py, Complex64>,
) -> PyResult<Bound<'py, PyComplex>> {
    let keys = rows("keys", &keys)?;
    let corrections: Vec<_> = flat("corrections", &corrections)?
        .iter()
        .copied()
        .map(core_complex)
        .collect();
    let value =
        crystal::bonding_charge_correction(hkl, &keys, &corrections).map_err(material_error)?;
    Ok(python_complex(py, value))
}

/// Static correction for one decoded reflection family member
/// (`_structure_factors.bonding_corrections`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn materials_bonding_corrections<'py>(
    py: Python<'py>,
    hkl: [f64; 3],
    positions: PyReadonlyArray2<'py, f64>,
    g_invang: f64,
    f0: f64,
    measured_f: f64,
    source_b_ang2: f64,
    origin: [f64; 3],
) -> PyResult<Bound<'py, PyComplex>> {
    let positions = rows("positions", &positions)?;
    let value = py
        .detach(|| {
            crystal::bonding_corrections(
                hkl,
                &positions,
                g_invang,
                f0,
                measured_f,
                source_b_ang2,
                origin,
            )
        })
        .map_err(material_error)?;
    Ok(python_complex(py, value))
}

/// Register the private numerical twins of `crystal.py` and `_structure_factors.py`.
type FloatArray<'py> = Bound<'py, PyArrayDyn<f64>>;
type KnotArrays<'py> = [(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>); 5];
type WeightedArray<'py> = (f64, PyReadonlyArrayDyn<'py, f64>);
type LayerArray<'py> = ([f64; 2], PyReadonlyArrayDyn<'py, f64>);

fn float_array<'py>(py: Python<'py>, shape: &[usize], data: Vec<f64>) -> PyResult<FloatArray<'py>> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

fn photon_channel<'a>(energy: &'a [f64], sigma: &'a [f64]) -> PyResult<photon::Channel<'a>> {
    photon::Channel::new(energy, sigma)
        .ok_or_else(|| PyValueError::new_err("channel needs matching arrays of at least two knots"))
}

/// EPDL lin-lin interpolation for a single channel.
#[pyfunction]
fn materials_interpolate<'py>(
    py: Python<'py>,
    knots_e: PyReadonlyArray1<'py, f64>,
    knots_s: PyReadonlyArray1<'py, f64>,
    energy: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<FloatArray<'py>> {
    let (knots_e, knots_s) = (owned("knots_e", &knots_e)?, owned("knots_s", &knots_s)?);
    let channel = photon_channel(&knots_e, &knots_s)?;
    let shape = energy.shape().to_vec();
    let energy = owned("energy", &energy)?;
    let values = py.detach(|| channel.interpolate(&energy));
    float_array(py, &shape, values)
}

fn with_photon_channels<T: Send>(
    py: Python<'_>,
    knots: KnotArrays<'_>,
    f: impl FnOnce(&[photon::Channel<'_>; 5]) -> T + Send,
) -> PyResult<T> {
    let data = knots
        .iter()
        .map(|(e, s)| Ok((owned("knots_e", e)?, owned("knots_s", s)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let channels: [_; 5] = data
        .iter()
        .map(|(e, s)| photon_channel(e, s))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err("expected five EPDL channels"))?;
    Ok(py.detach(|| f(&channels)))
}

/// Evaluate all five EPDL channels in table order.
#[pyfunction]
fn materials_photon_cross_sections<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    knots: KnotArrays<'py>,
    band: [f64; 2],
) -> PyResult<Vec<FloatArray<'py>>> {
    let shape = energy.shape().to_vec();
    let energy = owned("energy", &energy)?;
    with_photon_channels(py, knots, |channels| {
        photon::cross_sections(&energy, channels, band)
    })?
    .into_iter()
    .map(|values| float_array(py, &shape, values))
    .collect()
}

/// Evaluate the ordered total of the five EPDL channels.
#[pyfunction]
fn materials_total_photon_cross_section<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    knots: KnotArrays<'py>,
    band: [f64; 2],
) -> PyResult<FloatArray<'py>> {
    let shape = energy.shape().to_vec();
    let energy = owned("energy", &energy)?;
    let values =
        with_photon_channels(py, knots, |channels| photon::total(&energy, channels, band))?;
    float_array(py, &shape, values)
}

fn grid_copy(
    name: &str,
    array: &PyReadonlyArrayDyn<'_, f64>,
    shape: &[usize],
) -> PyResult<Vec<f64>> {
    if array.shape() != shape {
        return Err(PyValueError::new_err(format!("{name} has the wrong shape")));
    }
    owned(name, array)
}

/// Fold the density-weighted cross sections in composition order.
#[pyfunction]
fn materials_mu_total_inv_ang<'py>(
    py: Python<'py>,
    elements: Vec<WeightedArray<'py>>,
) -> PyResult<FloatArray<'py>> {
    let shape = elements
        .first()
        .ok_or_else(|| PyValueError::new_err("composition must not be empty"))?
        .1
        .shape()
        .to_vec();
    let elements = elements
        .iter()
        .map(|(n, array)| Ok((*n, grid_copy("cross section", array, &shape)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let values = py
        .detach(|| attenuation::mu_total(elements))
        .ok_or_else(|| PyValueError::new_err("cross sections must have matching shapes"))?;
    float_array(py, &shape, values)
}

/// Depth crossed in a layer along the given ray.
#[pyfunction]
fn materials_layer_dz<'py>(
    py: Python<'py>,
    z: PyReadonlyArrayDyn<'py, f64>,
    n_z: f64,
    top: f64,
    bottom: f64,
) -> PyResult<FloatArray<'py>> {
    let shape = z.shape().to_vec();
    let z = owned("z", &z)?;
    let values = py.detach(|| {
        z.iter()
            .map(|&x| attenuation::layer_dz(x, n_z, top, bottom))
            .collect()
    });
    float_array(py, &shape, values)
}

/// Length crossed in a layer, capped at the ray's exit distance.
#[pyfunction]
fn materials_layer_path_length<'py>(
    py: Python<'py>,
    z: PyReadonlyArrayDyn<'py, f64>,
    n_z: f64,
    exit: PyReadonlyArrayDyn<'py, f64>,
    top: f64,
    bottom: f64,
) -> PyResult<FloatArray<'py>> {
    let shape = z.shape().to_vec();
    let exit = grid_copy("exit", &exit, &shape)?;
    let z = owned("z", &z)?;
    let values = py.detach(|| {
        z.iter()
            .zip(&exit)
            .map(|(&x, &d)| attenuation::layer_path_length(x, n_z, d, top, bottom))
            .collect()
    });
    float_array(py, &shape, values)
}

/// Fold optical depth over layers, with optional ray exit distances.
#[pyfunction]
#[pyo3(signature = (z, n_z, layers, exit=None))]
fn materials_stack_tau<'py>(
    py: Python<'py>,
    z: PyReadonlyArrayDyn<'py, f64>,
    n_z: f64,
    layers: Vec<LayerArray<'py>>,
    exit: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<FloatArray<'py>> {
    let shape = z.shape().to_vec();
    let exit = exit
        .as_ref()
        .map(|d| grid_copy("exit", d, &shape))
        .transpose()?;
    let z = owned("z", &z)?;
    let layers = layers
        .iter()
        .map(|(bounds, mu)| Ok((*bounds, grid_copy("mu", mu, &shape)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let values = py
        .detach(|| attenuation::stack_tau(&z, n_z, exit.as_deref(), &layers))
        .ok_or_else(|| PyValueError::new_err("layer arrays must have matching shapes"))?;
    float_array(py, &shape, values)
}

fn debye_rule(
    nodes: &PyReadonlyArray1<'_, f64>,
    weights: &PyReadonlyArray1<'_, f64>,
) -> PyResult<thermal::DebyeQuadrature> {
    let nodes = flat("nodes", nodes)?.try_into();
    let weights = flat("weights", weights)?.try_into();
    match (nodes, weights) {
        (Ok(nodes), Ok(weights)) => Ok(thermal::DebyeQuadrature::new(nodes, weights)),
        _ => Err(PyValueError::new_err(
            "Debye rule needs 64 nodes and weights",
        )),
    }
}

fn positive(values: &[f64], message: &'static str) -> PyResult<()> {
    if values.iter().any(|&x| x <= 0.0) {
        return Err(PyValueError::new_err(message));
    }
    Ok(())
}

/// 64-point Debye quadrature on a batch of temperature ratios.
#[pyfunction]
fn materials_debye_integral<'py>(
    py: Python<'py>,
    y: PyReadonlyArrayDyn<'py, f64>,
    nodes: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<FloatArray<'py>> {
    let rule = debye_rule(&nodes, &weights)?;
    let shape = y.shape().to_vec();
    let y = owned("y", &y)?;
    positive(&y, "Debye integral requires y > 0")?;
    let values = py.detach(|| y.iter().map(|&v| rule.integral(v)).collect());
    float_array(py, &shape, values)
}

/// Debye–Waller B factors on a batch of temperatures.
#[pyfunction]
fn materials_debye_b_factor<'py>(
    py: Python<'py>,
    temperature: PyReadonlyArrayDyn<'py, f64>,
    weight: f64,
    theta: f64,
    prefactor: f64,
    nodes: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<FloatArray<'py>> {
    let rule = debye_rule(&nodes, &weights)?;
    let shape = temperature.shape().to_vec();
    let t = owned("temperature", &temperature)?;
    positive(&t, "temperature_K must be positive")?;
    if t.iter().any(|&value| theta / value <= 0.0) {
        return Err(PyValueError::new_err("Debye integral requires y > 0"));
    }
    let values = py.detach(|| {
        t.iter()
            .map(|&v| rule.b_factor(v, weight, theta, prefactor))
            .collect()
    });
    float_array(py, &shape, values)
}

/// Fit a Debye temperature and return the root and Brent iteration count.
#[pyfunction]
fn materials_fit_debye_temperature(
    py: Python<'_>,
    target: f64,
    temperature: f64,
    weight: f64,
    prefactor: f64,
    nodes: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, usize)> {
    let rule = debye_rule(&nodes, &weights)?;
    positive(&[target], "B_ang2 must be positive")?;
    positive(&[temperature], "temperature_K must be positive")?;
    let result = py.detach(|| rule.fit(target, temperature, weight, prefactor));
    match result {
        Ok(root) if root.converged => Ok((root.root, root.iterations)),
        Ok(_) => Err(PyValueError::new_err(
            "Debye temperature fit did not converge",
        )),
        Err(err) => Err(PyValueError::new_err(format!(
            "Debye temperature fit failed: {err:?}"
        ))),
    }
}

/// A C-contiguous float64 array argument as its shape and an owned copy, or a
/// `ValueError` naming the argument.
pub(crate) fn contiguous_f64_input(
    arg: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let array = arg.cast::<PyArrayDyn<f64>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous float64 array"))
    })?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous float64 array"
        )));
    }
    let shape = array.shape().to_vec();
    let borrow = array
        .try_readonly()
        .map_err(|err| PyValueError::new_err(format!("{name}: {err}")))?;
    let values = borrow
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("{name}: {err}")))?
        .to_vec();
    Ok((shape, values))
}

/// A one-dimensional contiguous float64 array argument as an owned copy.
pub(crate) fn contiguous_f64_nodes(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = contiguous_f64_input(arg, name)?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a one-dimensional array"
        )));
    }
    Ok(values)
}

/// Chantler anomalous dispersion of one element (`xraydb.f1_chantler` and
/// `f2_chantler`): `materials_chantler_f1f2(energies, nodes_e, nodes_f1,
/// nodes_f2)` returns `(f1, f2)`, each shaped like `energies`. The node arrays
/// are the element's full Chantler table; the window trim, the `1e-99` floor,
/// the 1 MeV clip, the FITPACK spline for `f1` and the log-log interpolation
/// for `f2` all happen inside.
#[pyfunction]
fn materials_chantler_f1f2<'py>(
    py: Python<'py>,
    energies: &Bound<'py, PyAny>,
    nodes_e: &Bound<'py, PyAny>,
    nodes_f1: &Bound<'py, PyAny>,
    nodes_f2: &Bound<'py, PyAny>,
) -> PyResult<(FloatArray<'py>, FloatArray<'py>)> {
    let (shape, energy) = contiguous_f64_input(energies, "energies")?;
    let nodes_e = contiguous_f64_nodes(nodes_e, "nodes_e")?;
    let nodes_f1 = contiguous_f64_nodes(nodes_f1, "nodes_f1")?;
    let nodes_f2 = contiguous_f64_nodes(nodes_f2, "nodes_f2")?;
    check_lengths(&[
        ("nodes_e", nodes_e.len()),
        ("nodes_f1", nodes_f1.len()),
        ("nodes_f2", nodes_f2.len()),
    ])?;
    let (values_f1, values_f2) = py
        .detach(|| chantler::chantler_f1f2(&energy, &nodes_e, &nodes_f1, &nodes_f2))
        .map_err(|err| PyValueError::new_err(err.message()))?;
    Ok((
        float_array(py, &shape, values_f1)?,
        float_array(py, &shape, values_f2)?,
    ))
}

/// Fit a not-a-knot cubic and return its B-spline knots and coefficients.
#[pyfunction]
fn materials_spline_interpolate<'py>(
    py: Python<'py>,
    nodes: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(FloatArray<'py>, FloatArray<'py>)> {
    let nodes = contiguous_f64_nodes(nodes, "nodes")?;
    let values = contiguous_f64_nodes(values, "values")?;
    let (knots, coefficients) = py
        .detach(|| spline::interpolate(&nodes, values))
        .map_err(PyValueError::new_err)?;
    Ok((
        float_array(py, &[knots.len()], knots)?,
        float_array(py, &[coefficients.len()], coefficients)?,
    ))
}

/// Convert a cubic B-spline to PPoly rows and their first two derivatives.
#[pyfunction]
#[pyo3(signature = (knots, coefficients, offset=None))]
fn materials_spline_ppoly<'py>(
    py: Python<'py>,
    knots: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    offset: Option<&Bound<'py, PyAny>>,
) -> PyResult<(FloatArray<'py>, FloatArray<'py>, FloatArray<'py>)> {
    let knots = contiguous_f64_nodes(knots, "knots")?;
    let coefficients = contiguous_f64_nodes(coefficients, "coefficients")?;
    let offset = offset
        .map(|arg| {
            arg.extract::<f64>()
                .map_err(|_| PyValueError::new_err("offset must be a number"))
        })
        .transpose()?;
    let [cubic, first, second] = py
        .detach(|| spline::power_basis(&knots, &coefficients, offset))
        .map_err(PyValueError::new_err)?;
    let intervals = knots.len() - 1;
    Ok((
        float_array(py, &[4, intervals], cubic)?,
        float_array(py, &[3, intervals], first)?,
        float_array(py, &[2, intervals], second)?,
    ))
}

/// Evaluate a scalar PPoly with default extrapolation and preserve query shape.
#[pyfunction]
fn materials_ppoly_evaluate<'py>(
    py: Python<'py>,
    breaks: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let breaks = contiguous_f64_nodes(breaks, "breaks")?;
    let (coeff_shape, coefficients) = contiguous_f64_input(coefficients, "coefficients")?;
    if !matches!(coeff_shape.as_slice(), [1..=4, width] if *width == breaks.len().saturating_sub(1))
    {
        return Err(PyValueError::new_err(
            "coefficients must have one to four rows and len(breaks) - 1 columns",
        ));
    }
    let (shape, queries) = contiguous_f64_input(queries, "queries")?;
    let values = py
        .detach(|| spline::evaluate(&breaks, &coefficients, &queries))
        .map_err(PyValueError::new_err)?;
    float_array(py, &shape, values)
}

/// Evaluate a scalar SciPy CubicSpline with not-a-knot ends.
#[pyfunction]
fn materials_cubic_spline<'py>(
    py: Python<'py>,
    nodes: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let nodes = contiguous_f64_nodes(nodes, "nodes")?;
    let values = contiguous_f64_nodes(values, "values")?;
    let (shape, queries) = contiguous_f64_input(queries, "queries")?;
    let result = py
        .detach(|| reduced_energy::cubic_spline(&nodes, &values, &queries))
        .map_err(PyValueError::new_err)?;
    float_array(py, &shape, result)
}

/// Evaluate a scalar cubic BSpline and preserve the query shape.
#[pyfunction]
fn materials_bspline_evaluate<'py>(
    py: Python<'py>,
    knots: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let knots = contiguous_f64_nodes(knots, "knots")?;
    let coefficients = contiguous_f64_nodes(coefficients, "coefficients")?;
    let (shape, queries) = contiguous_f64_input(queries, "queries")?;
    let result = py
        .detach(|| reduced_energy::bspline_evaluate(&knots, &coefficients, &queries))
        .map_err(PyValueError::new_err)?;
    float_array(py, &shape, result)
}

/// Fit a scalar weighted cubic BSpline with SciPy's QR solver.
#[pyfunction]
fn materials_spline_least_squares<'py>(
    py: Python<'py>,
    nodes: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    knots: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let nodes = contiguous_f64_nodes(nodes, "nodes")?;
    let values = contiguous_f64_nodes(values, "values")?;
    let knots = contiguous_f64_nodes(knots, "knots")?;
    let weights = contiguous_f64_nodes(weights, "weights")?;
    let result = py
        .detach(|| reduced_energy::least_squares(&nodes, &values, &knots, &weights))
        .map_err(PyValueError::new_err)?;
    float_array(py, &[result.len()], result)
}

type BornInput<'py> = Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Compute the inserted SDCS values for a batch of BremsLib rows.
#[pyfunction]
fn materials_bremslib_sub_nodes<'py>(
    py: Python<'py>,
    nodes: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    inserted: &Bound<'py, PyAny>,
    linear: &Bound<'py, PyAny>,
    born: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let (node_shape, nodes) = contiguous_f64_input(nodes, "nodes")?;
    let (value_shape, values) = contiguous_f64_input(values, "values")?;
    let inserted = contiguous_f64_nodes(inserted, "inserted")?;
    let [n, 13] = node_shape.as_slice() else {
        return Err(PyValueError::new_err("nodes must have shape (n, 13)"));
    };
    if value_shape != node_shape {
        return Err(PyValueError::new_err(
            "values must match the shape of nodes",
        ));
    }
    let linear = linear
        .extract::<Vec<bool>>()
        .map_err(|_| PyValueError::new_err("linear must be a sequence of booleans"))?;
    if linear.len() != *n {
        return Err(PyValueError::new_err("linear must have one flag per row"));
    }
    let born = born.extract::<Vec<BornInput<'py>>>().map_err(|_| {
        PyValueError::new_err("born must be a sequence of None or (born_nodes, born_values) pairs")
    })?;
    if born.len() != *n {
        return Err(PyValueError::new_err("born must have one entry per row"));
    }
    let born = born
        .into_iter()
        .map(|row| -> PyResult<_> {
            row.map(|(x, y)| {
                Ok((
                    contiguous_f64_nodes(&x, "born_nodes")?,
                    contiguous_f64_nodes(&y, "born_values")?,
                ))
            })
            .transpose()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let result = py
        .detach(|| {
            let mut result = Vec::new();
            for (((x, y), linear), born) in nodes
                .as_chunks::<13>()
                .0
                .iter()
                .zip(values.as_chunks::<13>().0)
                .zip(linear)
                .zip(&born)
            {
                let born = born.as_ref().map(|(k, b)| (k.as_slice(), b.as_slice()));
                result.extend(reduced_energy::sub_nodes(x, y, born, &inserted, linear)?);
            }
            Ok::<_, &'static str>(result)
        })
        .map_err(PyValueError::new_err)?;
    float_array(py, &[*n, inserted.len()], result)
}

fn reflection_input<T: Element + Clone>(
    arg: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<usize>, Vec<T>)> {
    let array = arg.cast::<PyArrayDyn<T>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be an array of the expected dtype"))
    })?;
    let buffer = array
        .try_readonly()
        .map_err(|err| PyValueError::new_err(format!("{name}: {err}")))?;
    Ok((array.shape().to_vec(), owned(name, &buffer)?))
}

fn reflection_shape<T: Element + Clone>(
    arg: &Bound<'_, PyAny>,
    name: &str,
    expected: &[usize],
) -> PyResult<Vec<T>> {
    let (shape, values) = reflection_input(arg, name)?;
    if shape != expected {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape {expected:?}"
        )));
    }
    Ok(values)
}

fn reflection_rows<T: Element + Copy>(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[T; 3]>> {
    let (shape, values) = reflection_input::<T>(arg, name)?;
    if !matches!(shape.as_slice(), [_, 3]) {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3)"
        )));
    }
    Ok(values.as_chunks::<3>().0.to_vec())
}

fn reflection_matrix(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 3]> {
    reflection_rows(arg, name)?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have shape (3, 3)")))
}

fn reflection_sites(
    positions: &Bound<'_, PyAny>,
    site_elements: &Bound<'_, PyAny>,
    elements: usize,
) -> PyResult<Vec<([f64; 3], usize)>> {
    let positions = reflection_rows(positions, "positions")?;
    let indices = reflection_shape::<i64>(site_elements, "site_elements", &[positions.len()])?;
    positions
        .into_iter()
        .zip(indices)
        .map(|(position, el)| {
            let el = usize::try_from(el)
                .ok()
                .filter(|&el| el < elements)
                .ok_or_else(|| {
                    PyValueError::new_err("site_elements contains an invalid element index")
                })?;
            Ok((position, el))
        })
        .collect()
}

/// Reciprocal magnitudes for energy-independent form-factor lookups.
#[pyfunction]
fn materials_reflection_magnitudes<'py>(
    py: Python<'py>,
    hkl: &Bound<'py, PyAny>,
    reciprocal_basis: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let hkl = reflection_rows(hkl, "hkl")?;
    let basis = reflection_matrix(reciprocal_basis, "reciprocal_basis")?;
    let values = py.detach(|| crystal::reflection_magnitudes(&hkl, basis));
    float_array(py, &[hkl.len()], values)
}

/// Reciprocal vectors of a batch of reflections; each row is the vector of
/// `materials_reciprocal_g_vector` with the given basis (`crystal.reciprocal_g_vectors`).
#[pyfunction]
fn materials_reflection_vectors<'py>(
    py: Python<'py>,
    hkl: &Bound<'py, PyAny>,
    reciprocal_basis: &Bound<'py, PyAny>,
) -> PyResult<FloatArray<'py>> {
    let hkl = reflection_rows(hkl, "hkl")?;
    let basis = reflection_matrix(reciprocal_basis, "reciprocal_basis")?;
    let rows = hkl.len();
    let values = py.detach(|| crystal::reflection_vectors(&hkl, basis));
    let flat: Vec<f64> = values.iter().flat_map(|row| row.iter().copied()).collect();
    float_array(py, &[rows, 3], flat)
}

type DispersionInput<'py> = Option<[Bound<'py, PyAny>; 2]>;
type ElementInput<'py> = (f64, Bound<'py, PyAny>, DispersionInput<'py>);
type BondingInput<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

fn reflection_bonding(arg: &Bound<'_, PyAny>) -> PyResult<(Vec<[i64; 3]>, Vec<Complex>)> {
    let (keys, corrections) = arg
        .extract::<BondingInput<'_>>()
        .map_err(|_| PyValueError::new_err("bonding must be a pair of keys and corrections"))?;
    let keys = reflection_rows(&keys, "bonding keys")?;
    let corrections =
        reflection_shape::<Complex64>(&corrections, "bonding corrections", &[keys.len()])?;
    Ok((keys, corrections.into_iter().map(core_complex).collect()))
}

/// Assemble the host susceptibility and potential tables.
#[pyfunction]
#[pyo3(signature = (hkl, g_mag, positions, site_elements, elements, energy, b_ang2, volume_ang3, bonding=None))]
#[allow(clippy::too_many_arguments)]
fn materials_reflection_coupling_tables<'py>(
    py: Python<'py>,
    hkl: &Bound<'py, PyAny>,
    g_mag: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
    site_elements: &Bound<'py, PyAny>,
    elements: &Bound<'py, PyAny>,
    energy: &Bound<'py, PyAny>,
    b_ang2: f64,
    volume_ang3: f64,
    bonding: Option<&Bound<'py, PyAny>>,
) -> PyResult<[FloatArray<'py>; 4]> {
    let hkl = reflection_rows(hkl, "hkl")?;
    let g_mag = reflection_shape(g_mag, "g_mag", &[hkl.len()])?;
    let energy = contiguous_f64_nodes(energy, "energy")?;
    let shape = [hkl.len(), energy.len()];
    shape[0]
        .checked_mul(shape[1])
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| PyValueError::new_err("hkl and energy produce a table that is too large"))?;
    let inputs = elements.extract::<Vec<ElementInput<'_>>>().map_err(|_| {
        PyValueError::new_err(
            "elements must be a sequence of (atomic_number, elastic, dispersion) triples",
        )
    })?;
    let sites = reflection_sites(positions, site_elements, inputs.len())?;
    let mut element_data = Vec::with_capacity(inputs.len());
    for (z, elastic, dispersion) in inputs {
        let elastic = reflection_shape::<f64>(&elastic, "elements elastic", &[hkl.len()])?;
        let dispersion = dispersion
            .map(|[fp, fpp]| -> PyResult<_> {
                Ok([
                    reflection_shape::<f64>(&fp, "elements fp", &[energy.len()])?,
                    reflection_shape::<f64>(&fpp, "elements fpp", &[energy.len()])?,
                ])
            })
            .transpose()?;
        element_data.push((z, elastic, dispersion));
    }
    let elements: Vec<_> = element_data
        .iter()
        .map(|(z, elastic, dispersion)| crystal::ReflectionElement {
            atomic_number: *z,
            elastic,
            dispersion: dispersion
                .as_ref()
                .map(|[fp, fpp]| [fp.as_slice(), fpp.as_slice()]),
        })
        .collect();
    let bonding = bonding.map(reflection_bonding).transpose()?;
    let cell = crystal::ReflectionCell {
        sites: &sites,
        elements: &elements,
        volume_ang3,
        bonding: bonding
            .as_ref()
            .map(|(keys, corrections)| (keys.as_slice(), corrections.as_slice())),
    };
    let [chi_re, chi_im, u_re, u_im] = py
        .detach(|| crystal::reflection_coupling_tables(&hkl, &g_mag, &energy, b_ang2, &cell))
        .map_err(material_error)?;
    Ok([
        float_array(py, &shape, chi_re)?,
        float_array(py, &shape, chi_im)?,
        float_array(py, &shape, u_re)?,
        float_array(py, &shape, u_im)?,
    ])
}

/// Enumerate full-lattice or fiber candidates within a reciprocal cutoff.
#[pyfunction]
#[pyo3(signature = (reciprocal_basis, g_max, direct=None, axis=None))]
fn materials_reflection_candidates<'py>(
    py: Python<'py>,
    reciprocal_basis: &Bound<'py, PyAny>,
    g_max: f64,
    direct: Option<&Bound<'py, PyAny>>,
    axis: Option<&Bound<'py, PyAny>>,
) -> PyResult<(FloatArray<'py>, FloatArray<'py>)> {
    let basis = reflection_matrix(reciprocal_basis, "reciprocal_basis")?;
    let domain = match (direct, axis) {
        (Some(direct), None) => {
            crystal::ReflectionDomain::SingleCrystal(reflection_matrix(direct, "direct")?)
        }
        (None, Some(axis)) => {
            let axis = reflection_shape::<f64>(axis, "axis", &[3])?;
            crystal::ReflectionDomain::Fiber([axis[0], axis[1], axis[2]])
        }
        _ => {
            return Err(PyValueError::new_err(
                "supply exactly one of direct and axis",
            ));
        }
    };
    let candidates = py
        .detach(|| crystal::reflection_candidates(basis, domain, g_max))
        .ok_or_else(|| {
            PyValueError::new_err("g_max or lattice geometry gives invalid reflection bounds")
        })?;
    let (hkl, g_mag): (Vec<_>, Vec<_>) = candidates.into_iter().unzip();
    Ok((
        float_array(py, &[hkl.len(), 3], hkl.into_iter().flatten().collect())?,
        float_array(py, &[g_mag.len()], g_mag)?,
    ))
}

/// Score the family candidates using the supplied element form factors.
#[pyfunction]
fn materials_reflection_metrics<'py>(
    py: Python<'py>,
    hkl: &Bound<'py, PyAny>,
    g_mag: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
    site_elements: &Bound<'py, PyAny>,
    factors: &Bound<'py, PyAny>,
    b_ang2: f64,
) -> PyResult<FloatArray<'py>> {
    let hkl = reflection_rows(hkl, "hkl")?;
    let g_mag = reflection_shape(g_mag, "g_mag", &[hkl.len()])?;
    let (shape, factors) = reflection_input::<Complex64>(factors, "factors")?;
    let [n, elements] = shape.as_slice() else {
        return Err(PyValueError::new_err(
            "factors must have shape (n_hkl, n_elements)",
        ));
    };
    if *n != hkl.len() {
        return Err(PyValueError::new_err("factors must have one row per hkl"));
    }
    let sites = reflection_sites(positions, site_elements, *elements)?;
    let factors: Vec<_> = factors.into_iter().map(core_complex).collect();
    let metrics = py
        .detach(|| crystal::reflection_metrics(&hkl, &g_mag, &sites, &factors, *elements, b_ang2));
    float_array(py, &[hkl.len()], metrics)
}

/// Register the private materials kernels.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(materials_direct_lattice_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(materials_cross3, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reciprocal_basis, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reciprocal_g_vector, m)?)?;
    m.add_function(wrap_pyfunction!(materials_beta_from_ee, m)?)?;
    m.add_function(wrap_pyfunction!(materials_g_mag, m)?)?;
    m.add_function(wrap_pyfunction!(materials_debye_waller, m)?)?;
    m.add_function(wrap_pyfunction!(materials_structure_factor, m)?)?;
    m.add_function(wrap_pyfunction!(materials_chi_g, m)?)?;
    m.add_function(wrap_pyfunction!(materials_bonding_charge_correction, m)?)?;
    m.add_function(wrap_pyfunction!(materials_bonding_corrections, m)?)?;
    m.add_function(wrap_pyfunction!(materials_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(materials_photon_cross_sections, m)?)?;
    m.add_function(wrap_pyfunction!(materials_total_photon_cross_section, m)?)?;
    m.add_function(wrap_pyfunction!(materials_mu_total_inv_ang, m)?)?;
    m.add_function(wrap_pyfunction!(materials_layer_dz, m)?)?;
    m.add_function(wrap_pyfunction!(materials_layer_path_length, m)?)?;
    m.add_function(wrap_pyfunction!(materials_stack_tau, m)?)?;
    m.add_function(wrap_pyfunction!(materials_debye_integral, m)?)?;
    m.add_function(wrap_pyfunction!(materials_debye_b_factor, m)?)?;
    m.add_function(wrap_pyfunction!(materials_fit_debye_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(materials_chantler_f1f2, m)?)?;
    m.add_function(wrap_pyfunction!(materials_spline_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(materials_spline_ppoly, m)?)?;
    m.add_function(wrap_pyfunction!(materials_ppoly_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(materials_cubic_spline, m)?)?;
    m.add_function(wrap_pyfunction!(materials_bspline_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(materials_spline_least_squares, m)?)?;
    m.add_function(wrap_pyfunction!(materials_bremslib_sub_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_magnitudes, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_coupling_tables, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(materials_reflection_potentials, m)?)?;
    Ok(())
}

/// Evaluate scalar `U_g` for a batch of reflections in input order.
#[pyfunction]
#[pyo3(signature = (hkl, g_mag, positions, site_elements, elements, b_ang2, volume_ang3, potential_scale, bonding=None, *, threads=1))]
#[allow(clippy::too_many_arguments)]
fn materials_reflection_potentials<'py>(
    py: Python<'py>,
    hkl: &Bound<'py, PyAny>,
    g_mag: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
    site_elements: &Bound<'py, PyAny>,
    elements: &Bound<'py, PyAny>,
    b_ang2: &Bound<'py, PyAny>,
    volume_ang3: &Bound<'py, PyAny>,
    potential_scale: &Bound<'py, PyAny>,
    bonding: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::spectrum_host::share_threads)] threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let hkl = reflection_rows::<f64>(hkl, "hkl")?;
    if !hkl.iter().flatten().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("hkl must be finite"));
    }
    let g_mag = reflection_shape::<f64>(g_mag, "g_mag", &[hkl.len()])?;
    if !g_mag.iter().all(|g| (1e-150..1e150).contains(g)) {
        return Err(PyValueError::new_err(
            "g_mag must be positive and normal when squared",
        ));
    }
    let b_ang2 = b_ang2
        .extract::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| PyValueError::new_err("b_ang2 must be finite"))?;
    let volume_ang3 = volume_ang3
        .extract::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| PyValueError::new_err("volume_ang3 must be positive and finite"))?;
    let potential_scale = potential_scale
        .extract::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| PyValueError::new_err("potential_scale must be finite"))?;
    let inputs = elements
        .extract::<Vec<(f64, Bound<'py, PyAny>)>>()
        .map_err(|_| {
            PyValueError::new_err("elements must be a sequence of (atomic_number, elastic) pairs")
        })?;
    let sites = reflection_sites(positions, site_elements, inputs.len())?;
    let storage = inputs
        .into_iter()
        .map(|(z, elastic)| {
            reflection_shape::<f64>(&elastic, "elements elastic", &[hkl.len()])
                .map(|elastic| (z, elastic))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let elements: Vec<_> = storage
        .iter()
        .map(|(z, elastic)| crystal::ReflectionElement {
            atomic_number: *z,
            elastic,
            dispersion: None,
        })
        .collect();
    let bonding = bonding.map(reflection_bonding).transpose()?;
    let cell = crystal::ReflectionCell {
        sites: &sites,
        elements: &elements,
        volume_ang3,
        bonding: bonding
            .as_ref()
            .map(|(keys, corrections)| (keys.as_slice(), corrections.as_slice())),
    };
    let values = py
        .detach(|| {
            let mut values = Vec::with_capacity(hkl.len());
            values.resize_with(hkl.len(), || Ok(Complex::new(0.0, 0.0)));
            pyrite_spectrum::parallel::for_each_mut(threads, &mut values, |i, out| {
                *out = crystal::reflection_potential(
                    &cell,
                    i,
                    hkl[i],
                    g_mag[i],
                    b_ang2,
                    potential_scale,
                );
            });
            values
                .into_iter()
                .map(|value| value.map(|v| Complex64::new(v.re, v.im)))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(|err| PyValueError::new_err(format!("hkl, elements or bonding: {err}")))?;
    complex_array(py, &[hkl.len()], values)
}
