//! Host near/far bin-mean line sum
//! (`montecarlo/spectrum/cxr/_bin_mean_jit.py`, #1320, #1390).
//!
//! `sincsq_tail`/`si_minus_half_pi` transliterate the device preamble
//! `SINCSQ_BIN_PREAMBLE` (power series for `t <= 4`, Cephes rational
//! auxiliary fits for `4 < t < 48`, asymptotic series above), and
//! `near_far_bins` accumulates the exact `sinc^2` bin mean within
//! `exact_widths` of a resonance and the float32 far-field envelope
//! `1 / (2 pi^2 x_lo x_hi)` beyond.
//!
//! Validation: sinc-bin-integration
//! Validation: sinc-bin-far-envelope
//!
//! From Ferrite 061da137324ce077e2d108e1075ac501777c3e58,
//! crates/pyrite-spectrum/src/bin_mean.rs and crates/pyrite-py/src/spectrum.rs.

use numpy::{Element, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `_PI` = np.pi = 3.141592653589793.
const PI: f64 = f64::from_bits(0x4009_21FB_5444_2D18);
/// `_TWO_PI_SQ_F32` = np.float32(19.7392088): 2 pi^2 rounded to float32.
const TWO_PI_SQ_F32: f32 = f32::from_bits(0x419D_E9E6);
/// `_ONE_F32` = np.float32(1.0).
const ONE_F32: f32 = f32::from_bits(0x3F80_0000);

/// `_FN4` = (4.23612862892216586994e0, 5.45937717161812843388e0,
/// 1.62083287701538329132e0, 1.67006611831323023771e-1,
/// 6.81020132472518137426e-3, 1.08936580650328664411e-4,
/// 5.48900223421373614008e-7): Cephes `f` numerator fit on `4 < t < 8`
/// (`SI_RATIONAL_COEFFICIENTS[0][0]`).
const SI_FN4: [f64; 7] = [
    f64::from_bits(0x4010_F1CB_B40B_7AE7),
    f64::from_bits(0x4015_D666_F822_83EF),
    f64::from_bits(0x3FF9_EEEE_7471_00A9),
    f64::from_bits(0x3FC5_6079_0004_019C),
    f64::from_bits(0x3F7B_E503_7F80_7E63),
    f64::from_bits(0x3F1C_8E9C_3475_F584),
    f64::from_bits(0x3EA2_6B04_5B35_4025),
];
/// `_FD4` = (1.0, 8.16496634205391016773e0, 7.30828822505564552187e0,
/// 1.86792257950184183883e0, 1.78792052963149907262e-1,
/// 7.01710668322789753610e-3, 1.10034357153915731354e-4,
/// 5.48900252756255700982e-7): Cephes `f` denominator fit on `4 < t < 8`
/// (`SI_RATIONAL_COEFFICIENTS[0][1]`).
const SI_FD4: [f64; 8] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x4020_5476_77E8_1FE5),
    f64::from_bits(0x401D_3BAF_E891_6C6D),
    f64::from_bits(0x3FFD_E302_C966_B9D7),
    f64::from_bits(0x3FC6_E2A8_7221_767F),
    f64::from_bits(0x3F7C_BDF8_3B78_DC2D),
    f64::from_bits(0x3F1C_D847_DC95_14ED),
    f64::from_bits(0x3EA2_6B04_6BB8_DA45),
];
/// `_GN4` = (8.71001698973114191777e-2, 6.11379109952219284151e-1,
/// 3.97180296392337498885e-1, 7.48527737628469092119e-2,
/// 5.38868681462177273157e-3, 1.61999794598934024525e-4,
/// 1.97963874140963632189e-6, 7.82579040744090311069e-9): Cephes `g`
/// numerator fit on `4 < t < 8` (`SI_RATIONAL_COEFFICIENTS[0][2]`).
const SI_GN4: [f64; 8] = [
    f64::from_bits(0x3FB6_4C32_5D2F_5BEA),
    f64::from_bits(0x3FE3_906A_EC56_79D1),
    f64::from_bits(0x3FD9_6B66_E7E7_B929),
    f64::from_bits(0x3FB3_298D_2753_8956),
    f64::from_bits(0x3F76_1272_9A31_EAEC),
    f64::from_bits(0x3F25_3BCF_A3B7_BB66),
    f64::from_bits(0x3EC0_9B3D_E851_2006),
    f64::from_bits(0x3E40_CE46_161A_46DA),
];
/// `_GD4` = (1.0, 1.64402202413355338886e0, 6.66296701268987968381e-1,
/// 9.88771761277688796203e-2, 6.22396345441768420760e-3,
/// 1.73221081474177119497e-4, 2.02659182086343991969e-6,
/// 7.82579218933534490868e-9): Cephes `g` denominator fit on `4 < t < 8`
/// (`SI_RATIONAL_COEFFICIENTS[0][3]`).
const SI_GD4: [f64; 8] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FFA_4DEA_09B8_EAD8),
    f64::from_bits(0x3FE5_524D_75AC_416A),
    f64::from_bits(0x3FB9_5003_BDCA_232D),
    f64::from_bits(0x3F79_7E4C_77CF_C311),
    f64::from_bits(0x3F26_B455_C283_7A30),
    f64::from_bits(0x3EC1_0012_A2CA_2E74),
    f64::from_bits(0x3E40_CE46_564D_5A26),
];
/// `_FN8` = (4.55880873470465315206e-1, 7.13715274100146711374e-1,
/// 1.60300158222319456320e-1, 1.16064229408124407915e-2,
/// 3.49556442447859055605e-4, 4.86215430826454749482e-6,
/// 3.20092790091004902806e-8, 9.41779576128512936592e-11,
/// 9.70507110881952024631e-14): Cephes `f` numerator fit on `8 <= t < 48`
/// (`SI_RATIONAL_COEFFICIENTS[1][0]`).
const SI_FN8: [f64; 9] = [
    f64::from_bits(0x3FDD_2D26_F89B_5D2F),
    f64::from_bits(0x3FE6_D6C1_6A1D_4E48),
    f64::from_bits(0x3FC4_84B7_308D_E2EC),
    f64::from_bits(0x3F87_C51B_B7A2_79A4),
    f64::from_bits(0x3F36_E895_7D09_1226),
    f64::from_bits(0x3ED4_64B2_CCAB_AC1A),
    f64::from_bits(0x3E61_2F52_6209_1AE1),
    f64::from_bits(0x3DD9_E32F_425E_0304),
    f64::from_bits(0x3D3B_513D_A12E_7A9D),
];
/// `_FD8` = (1.0, 9.17463611873684053703e-1, 1.78685545332074536321e-1,
/// 1.22253594771971293032e-2, 3.58696481881851580297e-4,
/// 4.92435064317881464393e-6, 3.21956939101046018377e-8,
/// 9.43720590350276732376e-11, 9.70507110881952025725e-14): Cephes `f`
/// denominator fit on `8 <= t < 48` (`SI_RATIONAL_COEFFICIENTS[1][1]`).
const SI_FD8: [f64; 9] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FED_5BDC_A608_8F72),
    f64::from_bits(0x3FC6_DF2A_FEBC_0E46),
    f64::from_bits(0x3F89_099B_F917_5BAD),
    f64::from_bits(0x3F37_81ED_A8AB_E36F),
    f64::from_bits(0x3ED4_A77B_32A6_A5A8),
    f64::from_bits(0x3E61_48F1_4631_660A),
    f64::from_bits(0x3DD9_F0D7_E12E_9A40),
    f64::from_bits(0x3D3B_513D_A12E_7A9D),
];
/// `_GN8` = (6.97359953443276214934e-1, 3.30410979305632063225e-1,
/// 3.84878767649974295920e-2, 1.71718239052347903558e-3,
/// 3.48941165502279436777e-5, 3.47131167084116673800e-7,
/// 1.70404452782044526189e-9, 3.85945925430276600453e-12,
/// 3.14040098946363334640e-15): Cephes `g` numerator fit on `8 <= t < 48`
/// (`SI_RATIONAL_COEFFICIENTS[1][2]`).
const SI_GN8: [f64; 9] = [
    f64::from_bits(0x3FE6_50C5_D232_86CA),
    f64::from_bits(0x3FD5_2574_1796_D975),
    f64::from_bits(0x3FA3_B4AE_D7FF_0C80),
    f64::from_bits(0x3F5C_2262_8D59_22DF),
    f64::from_bits(0x3F02_4B68_B71A_83BE),
    f64::from_bits(0x3E97_4BAB_04AE_A33D),
    f64::from_bits(0x3E1D_4677_933B_A2CE),
    f64::from_bits(0x3D90_F95D_6482_14F3),
    f64::from_bits(0x3CEC_4945_8C03_63A9),
];
/// `_GD8` = (1.0, 1.68548898811011640017e0, 4.87852258695304967486e-1,
/// 4.67913194259625806320e-2, 1.90284426674399523638e-3,
/// 3.68475504442561108162e-5, 3.57043223443740838771e-7,
/// 1.72693748966316146736e-9, 3.87830166023954706752e-12,
/// 3.14040098946363335242e-15): Cephes `g` denominator fit on `8 <= t < 48`
/// (`SI_RATIONAL_COEFFICIENTS[1][3]`).
const SI_GD8: [f64; 10] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FFA_F7C3_4D1B_37A3),
    f64::from_bits(0x3FDF_38F8_AE18_1179),
    f64::from_bits(0x3FA7_F508_2557_A75E),
    f64::from_bits(0x3F5F_2D1B_7948_715E),
    f64::from_bits(0x3F03_5198_3159_2239),
    f64::from_bits(0x3E97_F5F4_B403_9BED),
    f64::from_bits(0x3E1D_AB26_C23C_716F),
    f64::from_bits(0x3D91_0E94_58AB_177C),
    f64::from_bits(0x3CEC_4945_8C03_63A9),
];
/// `SI_RATIONAL_COEFFICIENTS`: `((FN4, FD4, GN4, GD4), (FN8, FD8, GN8, GD8))`
/// of `cxr/_sine_integral.py`.
const SI_RATIONAL_COEFFICIENTS: [[&[f64]; 4]; 2] = [
    [&SI_FN4, &SI_FD4, &SI_GN4, &SI_GD4],
    [&SI_FN8, &SI_FD8, &SI_GN8, &SI_GD8],
];

/// `_horner`: `coefficients[0]` folded as `value * z + coefficient`.
///
/// Numba twin: `cxr/_bin_mean_jit.py::_horner` (`@njit(cache=True)`).
fn horner(z: f64, coefficients: &[f64]) -> f64 {
    debug_assert!(!coefficients.is_empty());
    let mut value = coefficients[0];
    for coefficient in &coefficients[1..] {
        value = value * z + coefficient;
    }
    value
}

/// `_si_rational_complement`: dimensionless `Si(t) - pi/2` on `4 < t < 48`
/// (host device mirror of the Cephes auxiliary fits).
///
/// Numba twin: `cxr/_bin_mean_jit.py::_si_rational_complement`.
///
/// Validation: sinc-bin-integration
fn si_rational_complement(t: f64) -> f64 {
    let z = 1.0 / (t * t);
    let c = if t < 8.0 {
        &SI_RATIONAL_COEFFICIENTS[0]
    } else {
        &SI_RATIONAL_COEFFICIENTS[1]
    };
    let f = horner(z, c[0]) / (t * horner(z, c[1]));
    let g = z * horner(z, c[2]) / horner(z, c[3]);
    -f * t.cos() - g * t.sin()
}

/// `Si(t) - pi/2` for `0 <= t < 48`. The tail evaluator handles larger arguments.
///
/// Numba twin: `cxr/_bin_mean_jit.py::_si_minus_half_pi`.
///
/// Validation: sinc-bin-integration
fn si_minus_half_pi(t: f64) -> f64 {
    if t <= 4.0 {
        let t2 = t * t;
        let mut term = t;
        let mut total = t;
        for k in 1..40 {
            let kf = k as f64;
            let m = 2.0 * kf;
            term = -term * t2 / (m * (m + 1.0));
            let add = term / (m + 1.0);
            total += add;
            if add.abs() <= 1.0e-17 * total.abs() {
                break;
            }
        }
        total - 0.5 * PI
    } else {
        si_rational_complement(t)
    }
}

/// `_sincsq_tail`: `R(x) = F(x) - s(x)/2`; `pyrite_sincsq_tail` of the preamble.
///
/// Numba twin: `cxr/_bin_mean_jit.py::_sincsq_tail`.
///
/// Validation: sinc-bin-integration
fn sincsq_tail(x: f64) -> f64 {
    let u = x.abs();
    let t = 2.0 * PI * u;
    let y1 = PI * u;
    let r = if t >= 48.0 {
        let s1 = y1.sin();
        let c1 = y1.cos();
        let y = 1.0 / (t * t);
        let (mut d, mut g) = (0.0, 0.0);
        let (mut f_term, mut g_term) = (-2.0 * y, 1.0);
        for k in 1..13 {
            let kf = k as f64;
            d += f_term;
            f_term *= -(2.0 * kf + 1.0) * (2.0 * kf + 2.0) * y;
            if f_term.abs() < 1.0e-18 {
                break;
            }
        }
        for k in 0..13 {
            let kf = k as f64;
            g += g_term;
            g_term *= -(2.0 * kf + 2.0) * (2.0 * kf + 3.0) * y;
            if g_term.abs() < 1.0e-18 {
                break;
            }
        }
        let pi2u = PI * PI * u;
        -(1.0 + d) / (2.0 * pi2u) + d * s1 * s1 / pi2u - 2.0 * g * y * s1 * c1 / PI
    } else {
        let s = if u == 0.0 { 1.0 } else { y1.sin() / y1 };
        si_minus_half_pi(t) / PI - u * s * s
    };
    if x >= 0.0 { r } else { -r }
}

fn contiguous<'a, T: Element>(name: &str, array: &'a PyReadonlyArray1<'_, T>) -> PyResult<&'a [T]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be aligned and C-contiguous")))
}

/// Accumulate into the caller's FP64 output with the same bin and line order as Numba.
/// Each worker owns disjoint bins. Borrow the staged arrays under the GIL.
#[pyfunction]
#[pyo3(signature = (e, a, w, e_head, e_carry, scale32, edges, head, carry, inv_width, limit, out, *, threads=1))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_near_far_bins(
    e: PyReadonlyArray1<'_, f64>,
    a: PyReadonlyArray1<'_, f64>,
    w: PyReadonlyArray1<'_, f64>,
    e_head: PyReadonlyArray1<'_, f32>,
    e_carry: PyReadonlyArray1<'_, f32>,
    scale32: PyReadonlyArray1<'_, f32>,
    edges: PyReadonlyArray1<'_, f64>,
    head: PyReadonlyArray1<'_, f32>,
    carry: PyReadonlyArray1<'_, f32>,
    inv_width: PyReadonlyArray1<'_, f64>,
    limit: f32,
    mut out: PyReadwriteArray1<'_, f64>,
    threads: usize,
) -> PyResult<()> {
    let e = contiguous("e", &e)?;
    let a = contiguous("a", &a)?;
    let w = contiguous("w", &w)?;
    let e_head = contiguous("e_head", &e_head)?;
    let e_carry = contiguous("e_carry", &e_carry)?;
    let scale32 = contiguous("scale32", &scale32)?;
    let edges = contiguous("edges", &edges)?;
    let head = contiguous("head", &head)?;
    let carry = contiguous("carry", &carry)?;
    let inv_width = contiguous("inv_width", &inv_width)?;
    let out = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be aligned and C-contiguous"))?;

    let n = e.len();
    if [a.len(), w.len(), e_head.len(), e_carry.len(), scale32.len()]
        .iter()
        .any(|&len| len != n)
    {
        return Err(PyValueError::new_err("inconsistent line array lengths"));
    }
    let n_edges = edges.len();
    if n_edges == 0 || head.len() != n_edges || carry.len() != n_edges {
        return Err(PyValueError::new_err("inconsistent edge array lengths"));
    }
    if inv_width.len() != n_edges - 1 || out.len() != n_edges - 1 {
        return Err(PyValueError::new_err("inconsistent bin array lengths"));
    }
    // Keep the same j-order and add the existing output only once. Working
    // across bins lets consecutive exact intervals share their endpoint.
    const MAX_TILE: usize = 256;
    let threads = threads.clamp(1, out.len().max(1));
    // Leave enough tiles to balance the more expensive near-resonance bins.
    let tile_size = if threads == 1 {
        MAX_TILE
    } else {
        out.len().div_ceil(2 * threads).min(MAX_TILE)
    };
    ferrite_parallel::for_each_chunks_mut(threads, out, tile_size, |tile, dst| {
        let start = tile * tile_size;
        let mut sums = [0.0; MAX_TILE];
        for j in 0..n {
            let offset = |k: usize| scale32[j] * ((head[k] - e_head[j]) + (carry[k] - e_carry[j]));
            let exact = |k: usize| {
                let x = a[j] * (edges[k] - e[j]) / PI;
                (x, sincsq_tail(x))
            };
            let mut prev = None;
            let mut right = offset(start);
            for (i, sum) in sums[..dst.len()].iter_mut().enumerate() {
                let k = start + i;
                let left = right;
                right = offset(k + 1);
                if left >= limit || right <= -limit {
                    *sum += w[j] * f64::from(ONE_F32 / (TWO_PI_SQ_F32 * (left * right)));
                    prev = None;
                    continue;
                }
                let (x_lo, low) = prev.unwrap_or_else(|| exact(k));
                let (x_hi, high) = exact(k + 1);
                prev = Some((x_hi, high));
                let mut mass = high - low;
                if x_lo < 0.0 && x_hi >= 0.0 {
                    mass += 1.0;
                }
                *sum += w[j] * (mass * ((PI / a[j]) * inv_width[k]));
            }
        }
        for (value, &sum) in dst.iter_mut().zip(&sums) {
            *value += sum;
        }
    });
    Ok(())
}
