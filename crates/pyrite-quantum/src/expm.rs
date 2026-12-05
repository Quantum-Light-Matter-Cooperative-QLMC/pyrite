//! Complex matrix exponential by scaling and squaring with Padé approximants.
//!
//! Adapted from SciPy 1.18.1, `scipy/linalg/_matfuncs.py` and
//! `scipy/linalg/src/_matfuncs_expm.c` (complex double path). Order selection
//! and triangular squaring follow Al-Mohy and Higham (2009), with the same
//! thresholds, absolute-power error estimates and LAPACK ZLACN2 one-norm
//! estimation for dimensions of 400 and above.

use faer::linalg::{matmul::matmul, solvers::Solve};
use faer::{Accum, Mat, Par};

use crate::{Complex, QuantumError};

type C64 = Complex<f64>;
const ONE: C64 = C64::new(1.0, 0.0);
const THETA: [f64; 5] = [
    1.495585217958292e-2,
    2.53939833006323e-1,
    9.504178996162932e-1,
    2.097847961257068,
    4.25,
];
const ELL_COEFF: [f64; 5] = [
    1.1191048088221578e-11,
    1.1167770708198077e-6,
    4.982612431049347e-1,
    6.56628625e5,
    1.2573361865339437e19,
];
const PADE_3: [f64; 4] = [120.0, 60.0, 12.0, 1.0];
const PADE_5: [f64; 6] = [30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0];
const PADE_7: [f64; 8] = [
    17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0,
];
const PADE_9: [f64; 10] = [
    17643225600.0,
    8821612800.0,
    2075673600.0,
    302702400.0,
    30270240.0,
    2162160.0,
    110880.0,
    3960.0,
    90.0,
    1.0,
];
const PADE_13: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];

fn product(a: &Mat<C64>, b: &Mat<C64>) -> Mat<C64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(&mut out, Accum::Replace, a, b, ONE, Par::Seq);
    out
}

fn norm1(a: &Mat<C64>) -> f64 {
    a.col_iter()
        .map(|c| c.iter().map(|z| z.norm()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Column sums of successive powers of the entrywise modulus of A.
struct AbsPower {
    matrix: Mat<f64>,
    sums: Vec<f64>,
    scratch: Vec<f64>,
    norm: f64,
}

impl AbsPower {
    fn new(a: &Mat<C64>) -> Self {
        let n = a.nrows();
        let mut this = Self {
            matrix: Mat::from_fn(n, n, |i, j| a[(i, j)].norm()),
            sums: vec![1.0; n],
            scratch: vec![0.0; n],
            norm: 0.0,
        };
        this.norm = this.advance(1);
        this
    }

    fn advance(&mut self, count: usize) -> f64 {
        for _ in 0..count {
            for (column, out) in self.matrix.col_iter().zip(&mut self.scratch) {
                *out = column.iter().zip(&self.sums).map(|(a, x)| a * x).sum();
            }
            std::mem::swap(&mut self.sums, &mut self.scratch);
        }
        self.sums.iter().copied().fold(0.0, f64::max)
    }

    fn scale(&mut self, power: i32, steps: i32) {
        let factor = 2.0_f64.powi(-steps);
        scale_entries(&mut self.matrix, factor);
        self.norm *= factor;
        let factor = 2.0_f64.powi(-steps * power);
        for value in &mut self.sums {
            *value *= factor;
        }
    }

    fn ell(&mut self, advance: usize, order: i32, coefficient: f64) -> f64 {
        (self.advance(advance) / self.norm / coefficient).log2() / f64::from(2 * order)
    }
}

fn scale_entries<T>(matrix: &mut Mat<T>, factor: f64)
where
    T: std::ops::MulAssign<f64>,
{
    for col in matrix.col_iter_mut() {
        for entry in col.iter_mut() {
            *entry *= factor;
        }
    }
}

fn squarings(log2: f64) -> Result<i32, QuantumError> {
    if log2 <= 0.0 {
        return Ok(0);
    }
    if log2.is_finite() && log2 <= 1024.0 {
        return Ok(log2.ceil() as i32);
    }
    Err(QuantumError::ExpmInput(
        "matrix powers overflowed during expm order selection",
    ))
}

// SciPy estimates ||A^8|| and ||A^10|| via ZLACN2 at n >= 400. Apply the
// power (or its adjoint) to a vector at a time, without forming the power.
fn power_norm_estimate(a: &Mat<C64>, power: usize) -> f64 {
    let n = a.nrows();
    let mut x = vec![C64::new(1.0 / n as f64, 0.0); n];
    let mut scratch = vec![C64::default(); n];
    let apply = |x: &mut Vec<C64>, scratch: &mut Vec<C64>, adjoint| {
        for _ in 0..power {
            for (i, y) in scratch.iter_mut().enumerate() {
                *y = if adjoint {
                    a.col(i).iter().zip(&*x).map(|(a, &x)| a.conj() * x).sum()
                } else {
                    a.row(i).iter().zip(&*x).map(|(&a, &x)| a * x).sum()
                };
            }
            std::mem::swap(x, scratch);
        }
    };
    let norm = |v: &[C64]| v.iter().map(|z| z.norm()).sum::<f64>();
    let max_index = |v: &[C64]| {
        let mut index = 0;
        for i in 1..v.len() {
            if v[i].norm() > v[index].norm() {
                index = i;
            }
        }
        index
    };
    let normalize = |v: &mut [C64]| {
        for z in v {
            let magnitude = z.norm();
            *z = if magnitude > f64::MIN_POSITIVE {
                *z / magnitude
            } else {
                ONE
            };
        }
    };

    apply(&mut x, &mut scratch, false);
    let mut estimate = norm(&x);
    normalize(&mut x);
    apply(&mut x, &mut scratch, true);
    let mut index = max_index(&x);
    // Start at the second iteration. ZLACN2 stops after five iterations.
    for iteration in 2..=5 {
        x.fill(C64::default());
        x[index] = ONE;
        apply(&mut x, &mut scratch, false);
        let previous = estimate;
        estimate = norm(&x);
        if estimate <= previous {
            break;
        }
        normalize(&mut x);
        apply(&mut x, &mut scratch, true);
        let next = max_index(&x);
        if x[index].norm() == x[next].norm() || iteration == 5 {
            break;
        }
        index = next;
    }
    for (i, value) in x.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *value = C64::new(sign * (1.0 + i as f64 / (n - 1) as f64), 0.0);
    }
    apply(&mut x, &mut scratch, false);
    estimate.max(2.0 * (norm(&x) / (3 * n) as f64))
}

struct Pade {
    coefficients: &'static [f64],
    squarings: i32,
    powers: Vec<Mat<C64>>,
}

impl Pade {
    fn new(a: &Mat<C64>) -> Result<Self, QuantumError> {
        let p2 = product(a, a);
        let p4 = product(&p2, &p2);
        let p6 = product(&p4, &p2);
        let d4 = norm1(&p4).powf(0.25);
        let d6 = norm1(&p6).powf(1.0 / 6.0);
        let eta1 = d4.max(d6);
        let mut abs = AbsPower::new(a);
        let mut powers = vec![p2, p4, p6];

        let unscaled = |coefficients, powers| {
            Ok(Self {
                coefficients,
                squarings: 0,
                powers,
            })
        };
        let ell3 = abs.ell(6, 3, ELL_COEFF[0]);
        if eta1 < THETA[0] && ell3 <= 0.0 {
            return unscaled(&PADE_3[..], powers);
        }
        let ell5 = abs.ell(4, 5, ELL_COEFF[1]);
        if eta1 < THETA[1] && ell5 <= 0.0 {
            return unscaled(&PADE_5[..], powers);
        }

        let p8 = (a.nrows() < 400).then(|| product(&powers[1], &powers[1]));
        let d8 = p8
            .as_ref()
            .map_or_else(|| power_norm_estimate(a, 8), norm1)
            .powf(0.125);
        let eta2 = d6.max(d8);
        let ell7 = abs.ell(4, 7, ELL_COEFF[2]);
        if eta2 < THETA[2] && ell7 <= 0.0 {
            return unscaled(&PADE_7[..], powers);
        }
        let ell9 = abs.ell(4, 9, ELL_COEFF[3]);
        if eta2 < THETA[3] && ell9 <= 0.0 {
            powers.push(p8.unwrap_or_else(|| product(&powers[1], &powers[1])));
            return unscaled(&PADE_9[..], powers);
        }

        let d10 = if a.nrows() < 400 {
            norm1(&product(&powers[2], &powers[1]))
        } else {
            power_norm_estimate(a, 10)
        }
        .powf(0.1);
        let eta4 = eta2.min(d8.max(d10));
        let mut scale = squarings((eta4 / THETA[4]).log2())?;
        if scale > 0 {
            abs.scale(19, scale);
        }
        scale += squarings(abs.ell(8, 13, ELL_COEFF[4]))?;
        for (k, power) in (1..).zip(&mut powers) {
            scale_entries(power, 2.0_f64.powi(-2 * k * scale));
        }
        Ok(Self {
            coefficients: &PADE_13,
            squarings: scale,
            powers,
        })
    }

    fn uv(&self, a: &Mat<C64>) -> (Mat<C64>, Mat<C64>) {
        let b = self.coefficients;
        let n = a.nrows();
        if b.len() < PADE_13.len() {
            let terms = &self.powers[..b.len() / 2 - 1];
            let u = poly(n, b[1], terms, &b[3..]);
            let v = poly(n, b[0], terms, &b[2..]);
            return (product(a, &u), v);
        }

        let a6 = &self.powers[2];
        let uv = |start| {
            let high = poly(n, 0.0, &self.powers, &b[start + 8..]);
            let mut out = poly(n, b[start], &self.powers, &b[start + 2..start + 8]);
            matmul(&mut out, Accum::Add, a6, &high, ONE, Par::Seq);
            out
        };
        (product(a, &uv(1)), uv(0))
    }
}

// powers are [A², A⁴, …], with the highest term first in each element sum.
fn poly(n: usize, diagonal: f64, powers: &[Mat<C64>], coefficients: &[f64]) -> Mat<C64> {
    Mat::from_fn(n, n, |i, j| {
        let mut value = powers
            .iter()
            .zip(coefficients.iter().step_by(2))
            .rev()
            .map(|(power, &coefficient)| power[(i, j)] * coefficient)
            .sum::<C64>();
        if i == j {
            value.re += diagonal;
        }
        value
    })
}

fn triangle(a: &Mat<C64>) -> (bool, bool) {
    let (mut lower, mut upper) = (true, true);
    for j in 0..a.ncols() {
        for i in 0..j {
            lower &= a[(i, j)] == C64::default();
            upper &= a[(j, i)] == C64::default();
        }
    }
    (lower, upper)
}

fn correct_triangle(result: &mut Mat<C64>, a: &Mat<C64>, scale: f64, lower: bool) {
    let n = a.nrows();
    for i in 0..n {
        result[(i, i)] = (a[(i, i)] * scale).exp();
    }
    for i in 0..n - 1 {
        let diff = a[(i + 1, i + 1)] * scale - a[(i, i)] * scale;
        let left = result[(i, i)];
        let divided = if diff == C64::default() {
            left
        } else {
            // Scale the quotient so a tiny nonzero difference does not
            // underflow when the complex division forms its squared modulus.
            let magnitude = diff.re.abs().max(diff.im.abs());
            ((result[(i + 1, i + 1)] - left) / magnitude) / (diff / magnitude)
        };
        let index = if lower { (i + 1, i) } else { (i, i + 1) };
        result[index] = divided * a[index] * scale;
    }
}

/// Evaluate the exponential of a finite, row-major complex square matrix.
pub fn expm(values: &[C64], n: usize) -> Result<Vec<C64>, QuantumError> {
    if n.checked_mul(n) != Some(values.len()) {
        return Err(QuantumError::ExpmInput("matrix must hold n * n entries"));
    }
    let a = Mat::from_fn(n, n, |i, j| values[i * n + j]);
    matrix_exponential(a).map(|out| crate::row_major(out.as_ref()))
}

pub(crate) fn matrix_exponential(a: Mat<C64>) -> Result<Mat<C64>, QuantumError> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(QuantumError::ExpmInput("matrix must be square"));
    }
    if !a
        .col_iter()
        .all(|column| column.iter().all(|z| z.is_finite()))
    {
        return Err(QuantumError::ExpmInput("matrix must be finite"));
    }
    let (lower, upper) = triangle(&a);
    if lower && upper {
        let mut out = Mat::zeros(n, n);
        for i in 0..n {
            out[(i, i)] = a[(i, i)].exp();
        }
        return Ok(out);
    }

    let pade = Pade::new(&a)?;
    let factor = 2.0_f64.powi(-pade.squarings);
    let scaled = Mat::from_fn(n, n, |i, j| a[(i, j)] * factor);
    let (mut u, mut v) = pade.uv(&scaled);
    v -= &u;
    let lu = v.partial_piv_lu();
    if (0..n).any(|i| lu.U()[(i, i)] == C64::default()) {
        return Err(QuantumError::ExpmInput(
            "matrix has a singular Padé denominator",
        ));
    }
    // Evaluate I + 2 U (V-U)^-1, using a right solve as in SciPy.
    lu.rsolve_in_place(&mut u);
    scale_entries(&mut u, 2.0);
    for i in 0..n {
        u[(i, i)].re += 1.0;
    }

    let mut scratch = Mat::zeros(n, n);
    for step in (0..pade.squarings).rev() {
        matmul(&mut scratch, Accum::Replace, &u, &u, ONE, Par::Seq);
        std::mem::swap(&mut u, &mut scratch);
        if lower || upper {
            correct_triangle(&mut u, &a, 2.0_f64.powi(-step), lower);
        }
    }
    Ok(u)
}
