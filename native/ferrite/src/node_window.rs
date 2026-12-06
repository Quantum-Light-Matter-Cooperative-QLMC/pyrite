//! Strict CXR sinc² window reduction from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Sources: pyrite-spectrum/src/{node_window,vector_sin}.rs and pyrite-py/src/spectrum.rs.
//! Uses the current Numba reducer's direct sinc² polynomial and serial chunk order.
//! Validation: node-support-window-tail

use std::f64::consts::PI;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const MODE_CONV: i64 = 0;
const MODE_DIRECT: i64 = 1;
const MODE_FAR: i64 = 2;
const VECTOR_SIN_LIMIT: f64 = 1.0e5;
const ZERO_GUARD: f64 = 1.0e-20;

#[inline]
fn sinc2_fast(y: f64) -> f64 {
    const INVPI: f64 = f64::from_bits(0x3FD4_5F30_6DC9_C883);
    const ROUND: f64 = f64::from_bits(0x4338_0000_0000_0000);
    const PI_1: f64 = 2.0 * f64::from_bits(0x3FF9_21FB_5440_0000);
    const PI_2: f64 = 2.0 * f64::from_bits(0x3DD0_B461_1A60_0000);
    const PI_3: f64 = 2.0 * f64::from_bits(0x3BA3_198A_2E00_0000);
    const COEFS: [u64; 9] = [
        0xBC62_622B_22D5_26BE,
        0x3CE9_4FA6_1879_6592,
        0xBD6A_E7EA_5313_57BF,
        0x3DE6_1246_01C2_3966,
        0xBE5A_E645_67CB_5786,
        0x3EC7_1DE3_A556_8A50,
        0xBF2A_01A0_1A01_9FC7,
        0x3F81_1111_1111_110F,
        0xBFC5_5555_5555_5555,
    ];
    let n = (y * INVPI + ROUND) - ROUND;
    let d = ((y - n * PI_1) - n * PI_2) - n * PI_3;
    let s = d * d;
    let mut u = f64::from_bits(COEFS[0]);
    for bits in &COEFS[1..] {
        u = u * s + f64::from_bits(*bits);
    }
    let r = (d + s * (u * d)) / y;
    r * r
}

fn fill_sincsq(grid: &[f64], buf: &mut [f64], a: f64, center: f64) {
    let first = (grid[0] - center).abs();
    let last = (grid[grid.len() - 1] - center).abs();
    let extent = if last > first { last } else { first };
    if a.abs() * extent < VECTOR_SIN_LIMIT {
        for (value, &energy) in buf.iter_mut().zip(grid) {
            let y = a * (energy - center);
            *value = sinc2_fast(if y == 0.0 { PI * ZERO_GUARD } else { y });
        }
    } else {
        for (value, &energy) in buf.iter_mut().zip(grid) {
            let x = a * (energy - center) / PI;
            let y = PI * if x == 0.0 { ZERO_GUARD } else { x };
            let s = y.sin() / y;
            *value = s * s;
        }
    }
}

fn tail_value([m2, m3, m4]: [f64; 3], e: i64, node: i64, step: f64) -> f64 {
    let inv = 1.0 / (e.wrapping_sub(node) as f64 * step);
    (m2 + (m3 + m4 * inv) * inv) * inv * inv
}

/// Update the caller's ordered chunk slabs in place using borrowed arrays.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_sincsq_window_reduce(
    e_r: PyReadonlyArray1<'_, f64>,
    a_width: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray2<'_, f64>,
    e_grid: PyReadonlyArray1<'_, f64>,
    node: PyReadonlyArray1<'_, i64>,
    lo: PyReadonlyArray1<'_, i64>,
    hi: PyReadonlyArray1<'_, i64>,
    mode: PyReadonlyArray1<'_, i64>,
    mu: PyReadonlyArray2<'_, f64>,
    step: f64,
    bounds: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray3<'_, f64>,
) -> PyResult<()> {
    let n_l = e_r.len();
    let n_e = e_grid.len();
    let n_targets = weights.shape()[0];
    if [a_width.len(), node.len(), lo.len(), hi.len(), mode.len()]
        .iter()
        .any(|&size| size != n_l)
        || weights.shape() != [n_targets, n_l]
        || mu.shape() != [3, n_l]
        || out.shape() != [bounds.len().saturating_sub(1), n_targets, n_e]
    {
        return Err(PyValueError::new_err(
            "inconsistent node-window array shapes",
        ));
    }
    let e_r = contiguous("E_r", &e_r)?;
    let a_width = contiguous("a_width", &a_width)?;
    let weights = contiguous("weights", &weights)?;
    let e_grid = contiguous("E_grid", &e_grid)?;
    let node = contiguous("node", &node)?;
    let lo = contiguous("lo", &lo)?;
    let hi = contiguous("hi", &hi)?;
    let mode = contiguous("mode", &mode)?;
    let mu = contiguous("mu", &mu)?;
    let bounds = contiguous("bounds", &bounds)?;
    let out = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be aligned and C-contiguous"))?;
    if bounds.iter().any(|&bound| bound < 0 || bound > n_l as i64)
        || bounds.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(PyValueError::new_err("invalid node-window chunk bounds"));
    }
    for ((&lo, &hi), &mode) in lo.iter().zip(hi).zip(mode) {
        if mode != MODE_FAR && hi >= lo && (lo < 0 || hi >= n_e as i64) {
            return Err(PyValueError::new_err("scored window lies outside E_grid"));
        }
    }
    if out.is_empty() {
        return Ok(());
    }

    let mut buf = vec![0.0; n_e];
    for (chunk, limits) in out.chunks_exact_mut(n_targets * n_e).zip(bounds.windows(2)) {
        for j in limits[0] as usize..limits[1] as usize {
            if mode[j] == MODE_FAR {
                continue;
            }
            let moments = [mu[j], mu[n_l + j], mu[2 * n_l + j]];
            let tail = |e| tail_value(moments, e, node[j], step);
            if hi[j] >= lo[j] {
                let start = lo[j] as usize;
                let end = hi[j] as usize + 1;
                let b = &mut buf[..end - start];
                fill_sincsq(&e_grid[start..end], b, a_width[j], e_r[j]);
                if mode[j] == MODE_CONV {
                    for (i, value) in (lo[j]..=hi[j]).zip(b.iter_mut()) {
                        *value += if i == node[j] { 0.0 } else { -tail(i) };
                    }
                }
                for (t, output) in chunk.chunks_exact_mut(n_e).enumerate() {
                    let wt = weights[t * n_l + j];
                    for (value, &score) in output[start..end].iter_mut().zip(b.iter()) {
                        *value += wt * score;
                    }
                }
            }
            if mode[j] == MODE_DIRECT {
                let left = 0..lo[j].min(n_e as i64);
                let right = hi[j].saturating_add(1).max(0)..n_e as i64;
                for e in left.chain(right) {
                    let value = tail(e);
                    for (t, output) in chunk.chunks_exact_mut(n_e).enumerate() {
                        output[e as usize] += weights[t * n_l + j] * value;
                    }
                }
            }
        }
    }
    Ok(())
}
