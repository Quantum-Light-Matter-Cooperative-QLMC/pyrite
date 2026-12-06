//! CXR population-tail products from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Sources: crates/pyrite-spectrum/src/population_tail.rs and crates/pyrite-py/src/spectrum.rs.
//! Validation: line-grid-resonance-bandwidth

use std::{
    f64::consts::PI,
    ops::{Mul, Sub},
};

use numpy::{
    Element, PyArrayDescrMethods, PyReadonlyArray1, PyReadwriteArray1, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const PI_SQUARED: f64 = PI * PI;

fn tail_products<T>(
    energy: &[T],
    weight: &[T],
    width: &[T],
    stop: T,
    out: &mut [f64],
) -> Result<usize, &'static str>
where
    T: Copy + Into<f64> + Mul<Output = T> + Sub<Output = T>,
{
    if energy.len() != weight.len() || energy.len() != width.len() {
        return Err("inconsistent population-tail array lengths");
    }
    if out.len() < energy.len() {
        return Err("out must have room for all population-tail products");
    }
    let mut count = 0;
    for ((&energy, &weight), &width) in energy.iter().zip(weight).zip(width) {
        let mass: f64 = (weight * width).into();
        if !(mass.is_finite() && mass > 0.0) {
            continue;
        }
        let distance: f64 = (stop - energy).into();
        let mut bound = 1.0;
        if distance > 0.0 {
            bound = width.into() / (PI_SQUARED * distance);
            if bound > 1.0 {
                bound = 1.0;
            }
        }
        out[count] = mass * bound;
        count += 1;
    }
    Ok(count)
}

fn bind_tail_products<T>(
    energy: PyReadonlyArray1<'_, T>,
    weight: PyReadonlyArray1<'_, T>,
    width: PyReadonlyArray1<'_, T>,
    stop: T,
    mut out: PyReadwriteArray1<'_, f64>,
) -> PyResult<usize>
where
    T: Element + Copy + Into<f64> + Mul<Output = T> + Sub<Output = T>,
{
    for array in [&energy, &weight, &width] {
        if !array.is_aligned() || array.dtype().is_native_byteorder() == Some(false) {
            return Err(PyValueError::new_err(
                "inputs must be aligned and native-endian",
            ));
        }
    }
    if !out.is_aligned() || out.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(
            "out must be aligned and native-endian",
        ));
    }
    let out = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
    tail_products(
        contiguous("energy", &energy)?,
        contiguous("weight", &weight)?,
        contiguous("width", &width)?,
        stop,
        out,
    )
    .map_err(PyValueError::new_err)
}

// Keep the GIL while borrowing NumPy buffers to avoid the archived binding's
// input copies and output copy-back. Each wrapper keeps its input arithmetic
// in the array dtype, including the float32 cast of the trial stop.
#[pyfunction]
pub(crate) fn population_tail_products_f32(
    energy: PyReadonlyArray1<'_, f32>,
    weight: PyReadonlyArray1<'_, f32>,
    width: PyReadonlyArray1<'_, f32>,
    stop: f64,
    out: PyReadwriteArray1<'_, f64>,
) -> PyResult<usize> {
    bind_tail_products(energy, weight, width, stop as f32, out)
}

#[pyfunction]
pub(crate) fn population_tail_products_f64(
    energy: PyReadonlyArray1<'_, f64>,
    weight: PyReadonlyArray1<'_, f64>,
    width: PyReadonlyArray1<'_, f64>,
    stop: f64,
    out: PyReadwriteArray1<'_, f64>,
) -> PyResult<usize> {
    bind_tail_products(energy, weight, width, stop, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compacts_and_widens_float32_in_order() {
        assert_eq!(PI_SQUARED.to_bits(), 0x4023_BD3C_C9BE_45DE);
        let energy = [10.0001_f32, 9.0, 11.0, 10.25, 10.0];
        let weight = [1.2_f32, 0.0, 3.0, 1.0, f32::NAN];
        let width = [0.25_f32, 1.0, 0.5, 100.0, 1.0];
        let stop = 10.25_f32;
        let mut out = [-1.0; 5];
        let count = tail_products(&energy, &weight, &width, stop, &mut out).unwrap();
        let first = f64::from(weight[0] * width[0])
            * (f64::from(width[0]) / (PI_SQUARED * f64::from(stop - energy[0])));
        assert_eq!(count, 3);
        assert_eq!(out, [first, 1.5, 100.0, -1.0, -1.0]);
        assert!(tail_products(&energy, &weight, &width, stop, &mut out[..1]).is_err());
    }
}
