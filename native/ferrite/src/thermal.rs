//! Private CPU qualification of the 64-point Debye rule.
//! Adapted from Ferrite 061da137324ce077e2d108e1075ac501777c3e58,
//! crates/pyrite-materials/src/thermal.rs and crates/pyrite-py/src/materials.rs.
//! Validation: cr-debye-b-of-t

use numpy::{
    IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::{ArrayD, IxDyn},
};
use pyo3::{
    exceptions::{PyOverflowError, PyValueError, PyZeroDivisionError},
    prelude::*,
};

use crate::arrays::contiguous;

struct DebyeQuadrature<'a> {
    nodes: &'a [f64; 64],
    weights: &'a [f64; 64],
}

impl<'a> DebyeQuadrature<'a> {
    fn new(
        nodes: &'a PyReadonlyArray1<'_, f64>,
        weights: &'a PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let shape_error = |_| PyValueError::new_err("Debye rule needs 64 nodes and weights");
        Ok(Self {
            nodes: contiguous("nodes", nodes)?
                .try_into()
                .map_err(shape_error)?,
            weights: contiguous("weights", weights)?
                .try_into()
                .map_err(shape_error)?,
        })
    }

    // Phi(y) is dimensionless, with y = Theta / T.
    fn integral(&self, y: f64) -> f64 {
        let half = 0.5 * y;
        let products: [f64; 64] = core::array::from_fn(|i| {
            let x = half * (self.nodes[i] + 1.0);
            (x / x.exp_m1()) * self.weights[i]
        });
        pairwise_sum(&products) * half / y
    }
}

// NumPy's pairwise reduction for a contiguous 64-value block.
fn pairwise_sum(products: &[f64; 64]) -> f64 {
    let (blocks, _) = products.as_chunks::<8>();
    let mut sums = blocks[0];
    for block in &blocks[1..] {
        for (sum, &value) in sums.iter_mut().zip(block) {
            *sum += value;
        }
    }
    ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
}

fn require_positive(values: &[f64], message: &'static str) -> PyResult<()> {
    // The current NumPy check uses <= 0, allowing NaNs to propagate.
    if values.iter().any(|&value| value <= 0.0) {
        return Err(PyValueError::new_err(message));
    }
    Ok(())
}

fn float_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Evaluate the existing Debye integral with PyRITE's supplied 64-point rule.
#[pyfunction]
pub(crate) fn materials_debye_integral<'py>(
    py: Python<'py>,
    y: PyReadonlyArrayDyn<'py, f64>,
    nodes: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let rule = DebyeQuadrature::new(&nodes, &weights)?;
    let ratios = contiguous("y", &y)?;
    require_positive(ratios, "Debye integral requires y > 0")?;
    let values = ratios.iter().map(|&ratio| rule.integral(ratio)).collect();
    float_array(py, y.shape(), values)
}

/// Isotropic B in square angstroms (Peng et al. 1996, Eq. 8).
/// Temperature and theta are in K, weight is relative to carbon-12, and
/// the supplied 6 h^2 / (m_u k_B) prefactor is in square angstrom kelvin.
#[pyfunction]
pub(crate) fn materials_debye_b_factor<'py>(
    py: Python<'py>,
    temperature: PyReadonlyArrayDyn<'py, f64>,
    weight: f64,
    theta: f64,
    prefactor: f64,
    nodes: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let rule = DebyeQuadrature::new(&nodes, &weights)?;
    let temperatures = contiguous("temperature", &temperature)?;
    require_positive(temperatures, "temperature_K must be positive")?;
    if weight == 0.0 {
        return Err(PyZeroDivisionError::new_err("float division by zero"));
    }
    let scale = prefactor / weight;
    // Preserve the archived scalar pow operation and compute it once per call.
    let theta_squared = theta.powf(std::hint::black_box(2.0));
    if theta.is_finite() && theta_squared.is_infinite() {
        return Err(PyOverflowError::new_err(
            "Debye temperature squared overflows",
        ));
    }
    let values = temperatures
        .iter()
        .map(|&t| {
            let y = theta / t;
            if y <= 0.0 {
                return Err(PyValueError::new_err("Debye integral requires y > 0"));
            }
            Ok(scale * t / theta_squared * (rule.integral(y) + 0.25 * y))
        })
        .collect::<PyResult<Vec<_>>>()?;
    float_array(py, temperature.shape(), values)
}
