//! EPDL lin-lin interpolation and ordered channel totals.
//!
//! From Ferrite 061da137324ce077e2d108e1075ac501777c3e58,
//! crates/pyrite-materials/src/{photon,attenuation}.rs and crates/pyrite-py/src/materials.rs.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arrays::contiguous;

type KnotArrays<'py> = [(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>); 5];
type FloatArray<'py> = Bound<'py, PyArrayDyn<f64>>;
type Channels<'a> = [Channel<'a>; 5];

/// One decoded EPDL channel with matching energy and cross-section knots.
struct Channel<'a> {
    energy: &'a [f64],
    sigma: &'a [f64],
}

impl<'a> Channel<'a> {
    /// Pair two arrays of at least two knots. Energies are sorted by the table loader.
    #[must_use]
    fn new(energy: &'a [f64], sigma: &'a [f64]) -> Option<Self> {
        (energy.len() >= 2 && energy.len() == sigma.len()).then_some(Self { energy, sigma })
    }

    fn sample(&self, x: f64, interval: &mut usize) -> f64 {
        if x < self.energy[0] || x.is_nan() {
            return 0.0;
        }
        // Adjacent samples commonly lie in the same interval. The strict
        // upper bound forces a new right-sided search at every repeated knot.
        let mut i = *interval;
        if x < self.energy[i] || x >= self.energy[i + 1] {
            i = self
                .energy
                .partition_point(|&e| e <= x)
                .saturating_sub(1)
                .min(self.energy.len() - 2);
            *interval = i;
        }
        let (e0, e1) = (self.energy[i], self.energy[i + 1]);
        let (s0, s1) = (self.sigma[i], self.sigma[i + 1]);
        s0 + (x - e0) / (e1 - e0) * (s1 - s0)
    }
}

/// Evaluate five channels on a common energy grid, filling out-of-band values with NaN.
#[must_use]
fn cross_sections(energy: &[f64], channels: &Channels<'_>, band: [f64; 2]) -> [Vec<f64>; 5] {
    let [lo, hi] = band;
    core::array::from_fn(|i| {
        let mut interval = 0;
        energy
            .iter()
            .map(|&x| {
                if lo <= x && x <= hi {
                    channels[i].sample(x, &mut interval)
                } else {
                    f64::NAN
                }
            })
            .collect()
    })
}

/// Stream the fused, ordered channel sum without materializing channel rows.
fn totals<'a>(
    energy: &'a [f64],
    channels: &'a Channels<'a>,
    [lo, hi]: [f64; 2],
) -> impl Iterator<Item = f64> + 'a {
    let mut intervals = [0; 5];
    energy.iter().map(move |&x| {
        if lo <= x && x <= hi {
            channels
                .iter()
                .zip(&mut intervals)
                .fold(0.0, |sum, (channel, interval)| {
                    sum + channel.sample(x, interval)
                })
        } else {
            f64::NAN
        }
    })
}

/// Accumulate density-weighted totals in composition order in a single output row.
fn mixture(energy: &[f64], elements: &[(f64, Channels<'_>)], band: [f64; 2]) -> Vec<f64> {
    let mut mu = vec![0.0; energy.len()];
    for (density, channels) in elements {
        for (out, sigma) in mu.iter_mut().zip(totals(energy, channels, band)) {
            *out += density * sigma;
        }
    }
    mu
}

fn borrow_channels<'a>(knots: &'a KnotArrays<'_>) -> PyResult<Channels<'a>> {
    let pair = |(e, s): &'a (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>)| {
        Channel::new(contiguous("knots_e", e)?, contiguous("knots_s", s)?).ok_or_else(|| {
            PyValueError::new_err("channel needs matching arrays of at least two knots")
        })
    };
    let [photo, coherent, incoherent, nuclear, electron] = knots;
    Ok([
        pair(photo)?,
        pair(coherent)?,
        pair(incoherent)?,
        pair(nuclear)?,
        pair(electron)?,
    ])
}

fn float_array<'py>(py: Python<'py>, shape: &[usize], data: Vec<f64>) -> PyResult<FloatArray<'py>> {
    ArrayD::from_shape_vec(IxDyn(shape), data)
        .map(|array| array.into_pyarray(py))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

// The private entry points borrow the already decoded contiguous NumPy knots and
// the prepared query grid. Keep Python attached throughout the borrowed calculation.
#[pyfunction]
fn materials_photon_cross_sections<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    knots: KnotArrays<'py>,
    band: [f64; 2],
) -> PyResult<Vec<FloatArray<'py>>> {
    let channels = borrow_channels(&knots)?;
    cross_sections(contiguous("energy", &energy)?, &channels, band)
        .into_iter()
        .map(|values| float_array(py, energy.shape(), values))
        .collect()
}

#[pyfunction]
fn materials_total_photon_cross_section<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    knots: KnotArrays<'py>,
    band: [f64; 2],
) -> PyResult<FloatArray<'py>> {
    let channels = borrow_channels(&knots)?;
    let values = totals(contiguous("energy", &energy)?, &channels, band).collect();
    float_array(py, energy.shape(), values)
}

#[pyfunction]
fn materials_mu_total_inv_ang<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    elements: Vec<(f64, KnotArrays<'py>)>,
    band: [f64; 2],
) -> PyResult<FloatArray<'py>> {
    let channels = elements
        .iter()
        .map(|(density, knots)| Ok((*density, borrow_channels(knots)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let values = mixture(contiguous("energy", &energy)?, &channels, band);
    float_array(py, energy.shape(), values)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(materials_photon_cross_sections, module)?)?;
    module.add_function(wrap_pyfunction!(
        materials_total_photon_cross_section,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(materials_mu_total_inv_ang, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_edges_and_thresholds_survive_interval_reuse() {
        let channel = || Channel::new(&[2.0, 3.0, 3.0, 5.0], &[1.0, 2.0, 4.0, 8.0]).unwrap();
        let channels = core::array::from_fn(|_| channel());
        let energy = [2.5, 3.0, 4.0, 3.0, 1.5, 2.5, 5.0, 6.0, f64::NAN];
        let band = [1.0, 5.0];
        let expected = [1.5, 4.0, 6.0, 4.0, 0.0, 1.5, 8.0];
        for row in cross_sections(&energy, &channels, band) {
            assert_eq!(row[..7], expected);
            assert!(row[7..].iter().all(|x| x.is_nan()));
        }
        let elements = [(0.25, channels), (0.5, core::array::from_fn(|_| channel()))];
        let actual = mixture(&energy, &elements, band);
        assert_eq!(
            actual[..7],
            expected.map(|x| (0.25 * (5.0 * x)) + (0.5 * (5.0 * x)))
        );
        assert!(actual[7..].iter().all(|x| x.is_nan()));
    }
}
