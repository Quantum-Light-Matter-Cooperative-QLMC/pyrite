//! PENELOPE pair sampling from `montecarlo/transport/pair_production.py`.
//!
//! Validation: pair-production-sampling, photon-pair-first-interaction

use std::f64::consts::PI;

use pyrite_rng::generator::{BitGenerator, Generator};
use pyrite_rng::lineage::{PROCESS_PAIR_PHOTON, daughter_key};

const ELECTRON_REST_EV: f64 = 510998.95;
const PAIR_THRESHOLD_EV: f64 = 2.0 * ELECTRON_REST_EV;
const ALPHA: f64 = 1.0 / 137.035999084;
const MAX_REJECTIONS: usize = 100_000;

// PENELOPE-2024 Table 2.2, indexed by Z - 1.
const SCREENING_RADIUS: [f64; 99] = [
    122.810, 73.167, 69.228, 67.301, 64.696, 61.228, 57.524, 54.033, 50.787, 47.851, 46.373,
    45.401, 44.503, 43.815, 43.074, 42.321, 41.586, 40.953, 40.524, 40.256, 39.756, 39.144, 38.462,
    37.778, 37.174, 36.663, 35.986, 35.317, 34.688, 34.197, 33.786, 33.422, 33.068, 32.740, 32.438,
    32.143, 31.884, 31.622, 31.438, 31.142, 30.950, 30.758, 30.561, 30.285, 30.097, 29.832, 29.581,
    29.411, 29.247, 29.085, 28.930, 28.721, 28.580, 28.442, 28.312, 28.139, 27.973, 27.819, 27.675,
    27.496, 27.285, 27.093, 26.911, 26.705, 26.516, 26.304, 26.108, 25.929, 25.730, 25.577, 25.403,
    25.245, 25.100, 24.941, 24.790, 24.655, 24.506, 24.391, 24.262, 24.145, 24.039, 23.922, 23.813,
    23.712, 23.621, 23.523, 23.430, 23.331, 23.238, 23.139, 23.048, 22.967, 22.833, 22.694, 22.624,
    22.545, 22.446, 22.358, 22.264,
];

/// Errors raised by the Python pair-production kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PairError {
    /// `_screening_radius`: the atomic number is outside the table.
    AtomicNumber(i64),
    /// `sample_pair_reduced_energy`: the photon energy is at or below threshold.
    BelowThreshold,
    /// A Python float division has a zero denominator.
    ZeroDivision,
    /// `sample_pair_reduced_energy`: the proposal limit was reached.
    RejectionLimit,
}

/// PENELOPE screening radius (`pair_production._screening_radius`).
pub fn screening_radius(z: i64) -> Result<f64, PairError> {
    if !(1..=99).contains(&z) {
        return Err(PairError::AtomicNumber(z));
    }
    let index = (z - 1) as usize;
    SCREENING_RADIUS
        .get(index)
        .copied()
        .ok_or(PairError::AtomicNumber(z))
}

/// Davies–Bethe–Maximon correction (`pair_production._coulomb_correction`).
///
/// Validation: pair-production-sampling
pub fn coulomb_correction(z: i64) -> f64 {
    let a2 = python_pow(ALPHA * z as f64, 2.0);
    let series = 0.202059 - 0.03693 * a2 + 0.00835 * python_pow(a2, 2.0)
        - 0.00201 * python_pow(a2, 3.0)
        + 0.00049 * python_pow(a2, 4.0)
        - 0.00012 * python_pow(a2, 5.0)
        + 0.00003 * python_pow(a2, 6.0);
    a2 * (1.0 / (1.0 + a2) + series)
}

/// Empirical F₀ (`pair_production._low_energy_correction`).
///
/// Validation: pair-production-sampling
pub fn low_energy_correction(kappa: f64, z: i64) -> Result<f64, PairError> {
    if kappa == 0.0 {
        return Err(PairError::ZeroDivision);
    }
    let a = ALPHA * z as f64;
    let x = 2.0 / kappa;
    Ok(
        (-1.774 - 12.10 * a + 11.18 * a * a) * x.sqrt() + (8.523 + 73.26 * a - 44.41 * a * a) * x
            - (13.52 + 121.1 * a - 96.41 * a * a) * x.powf(1.5)
            + (8.946 + 62.05 * a - 63.41 * a * a) * x * x,
    )
}

struct Screening {
    radius: f64,
    correction: f64,
}

impl Screening {
    fn new(kappa: f64, z: i64) -> Result<Self, PairError> {
        let radius = screening_radius(z)?;
        let correction =
            4.0 * radius.ln() - 4.0 * coulomb_correction(z) + low_energy_correction(kappa, z)?;
        Ok(Self { radius, correction })
    }

    fn phi(&self, eps: f64, kappa: f64) -> (f64, f64) {
        let b = self.radius / (2.0 * kappa * eps * (1.0 - eps));
        let atan = (1.0 / b).atan();
        let log_b = (b * b).ln_1p();
        let tail = 4.0 - 4.0 * b * atan - 3.0 * (1.0 / (b * b)).ln_1p();
        let g1 = 7.0 / 3.0 - 2.0 * log_b - 6.0 * b * atan - b * b * tail;
        let g2 = 11.0 / 6.0 - 2.0 * log_b - 3.0 * b * atan + 0.5 * b * b * tail;
        let positive = |value: f64| if value <= 0.0 { 0.0 } else { value };
        (
            positive(g1 + self.correction),
            positive(g2 + self.correction),
        )
    }
}

/// Screened Bethe–Heitler terms (`pair_production._phi`).
///
/// Validation: pair-production-sampling
pub fn phi(eps: f64, kappa: f64, z: i64) -> Result<(f64, f64), PairError> {
    Ok(Screening::new(kappa, z)?.phi(eps, kappa))
}

/// Elementwise screened terms of `pair_production._phi`.
///
/// Validation: pair-production-sampling
pub fn phi_array(eps: &[f64], kappa: f64, z: i64) -> Result<(Vec<f64>, Vec<f64>), PairError> {
    let screening = Screening::new(kappa, z)?;
    Ok(eps.iter().map(|&value| screening.phi(value, kappa)).unzip())
}

/// Elementwise unnormalised PDF of `pair_production.pair_reduced_energy_density`.
///
/// Validation: pair-production-sampling
pub fn pair_reduced_energy_density(
    eps: &[f64],
    photon_energy_ev: f64,
    z: i64,
    scalar_eps: bool,
) -> Result<Vec<f64>, PairError> {
    let kappa = photon_energy_ev / ELECTRON_REST_EV;
    if kappa == 0.0 {
        return Err(PairError::ZeroDivision);
    }
    let lo = 1.0 / kappa;
    let screening = Screening::new(kappa, z)?;
    Ok(eps
        .iter()
        .map(|&value| {
            if lo < value && value < 1.0 - lo {
                let (phi1, phi2) = screening.phi(value, kappa);
                let delta = 0.5 - value;
                // The 0-D NumPy subtraction yields a scalar, whose power
                // uses libm. The array square ufunc uses multiplication.
                let square = if scalar_eps {
                    python_pow(delta, 2.0)
                } else {
                    delta * delta
                };
                2.0 * square * phi1 + phi2
            } else {
                0.0
            }
        })
        .collect())
}

/// Draw a reduced energy (`pair_production.sample_pair_reduced_energy`).
///
/// Validation: pair-production-sampling
pub fn sample_pair_reduced_energy<B: BitGenerator>(
    photon_energy_ev: f64,
    z: i64,
    rng: &mut Generator<B>,
) -> Result<f64, PairError> {
    let kappa = photon_energy_ev / ELECTRON_REST_EV;
    if kappa <= 2.0 {
        return Err(PairError::BelowThreshold);
    }
    let lo = 1.0 / kappa;
    let half_width = 0.5 - 1.0 / kappa;
    let screening = Screening::new(kappa, z)?;
    let (phi1_half, phi2_half) = screening.phi(0.5, kappa);
    let u1 = 2.0 / 3.0 * python_pow(half_width, 2.0) * phi1_half;
    let u2 = phi2_half;
    if u1 + u2 <= 0.0 {
        return Ok(lo + 2.0 * half_width * rng.random());
    }
    let p1 = u1 / (u1 + u2);
    for _ in 0..MAX_REJECTIONS {
        let branch_one = rng.random() < p1;
        let xi = 2.0 * rng.random() - 1.0;
        let (eps, accept) = if branch_one {
            let eps = 0.5 + half_width * xi.cbrt();
            (eps, screening.phi(eps, kappa).0 / phi1_half)
        } else {
            let eps = 0.5 + half_width * xi;
            (eps, screening.phi(eps, kappa).1 / phi2_half)
        };
        if rng.random() <= accept {
            return Ok(eps);
        }
    }
    Err(PairError::RejectionLimit)
}

/// Polar cosine inversion (`pair_production.sample_pair_polar_cosine`).
///
/// Validation: pair-production-sampling
pub fn sample_pair_polar_cosine(kinetic_ev: f64, uniform: f64) -> f64 {
    let beta = (kinetic_ev * (kinetic_ev + 2.0 * ELECTRON_REST_EV)).sqrt()
        / (kinetic_ev + ELECTRON_REST_EV);
    let x = 2.0 * uniform - 1.0;
    (x + beta) / (x * beta + 1.0)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(vector: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = vector;
    let norm = dot_accumulate(z, z, dot_accumulate(y, y, x * x)).sqrt();
    vector.map(|component| component / norm)
}

pub(super) fn polar_sine(cos_theta: f64) -> f64 {
    let sine_squared = 1.0 - cos_theta * cos_theta;
    if sine_squared > 0.0 {
        sine_squared.sqrt()
    } else {
        0.0
    }
}

/// Rotate about a sample-frame direction (`pair_production._rotate`).
pub fn rotate(direction: [f64; 3], cos_theta: f64, phi: f64) -> [f64; 3] {
    let direction = unit(direction);
    let reference = if direction[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let transverse = unit(cross(direction, reference));
    let other = cross(direction, transverse);
    let sin_theta = polar_sine(cos_theta);
    // Keep NumPy's separate libm calls. Darwin's sincos can give different bits.
    let cos_phi = phi.cos();
    let sin_phi = std::hint::black_box(phi).sin();
    unit(std::array::from_fn(|i| {
        cos_theta * direction[i] + sin_theta * (cos_phi * transverse[i] + sin_phi * other[i])
    }))
}

/// Sampled electron and positron (`pair_production.PairProducts`).
#[derive(Debug)]
pub struct PairProducts {
    /// Electron kinetic energy in eV (`electron_eV`).
    pub electron_ev: f64,
    /// Positron kinetic energy in eV (`positron_eV`).
    pub positron_ev: f64,
    /// Electron unit direction (`electron_direction`).
    pub electron_direction: [f64; 3],
    /// Positron unit direction (`positron_direction`).
    pub positron_direction: [f64; 3],
}

/// Sample a pair's kinetic energies and directions (`pair_production.sample_pair`).
///
/// Validation: pair-production-sampling
pub fn sample_pair<B: BitGenerator>(
    energy: f64,
    z: i64,
    direction: [f64; 3],
    rng: &mut Generator<B>,
) -> Result<PairProducts, PairError> {
    let eps = sample_pair_reduced_energy(energy, z, rng)?;
    let electron = eps * energy - ELECTRON_REST_EV;
    let electron = if electron < 0.0 { 0.0 } else { electron };
    let positron = energy - PAIR_THRESHOLD_EV - electron;
    let cos_minus = sample_pair_polar_cosine(electron, rng.random());
    let phi_minus = 2.0 * PI * rng.random();
    let cos_plus = sample_pair_polar_cosine(positron, rng.random());
    let phi_plus = 2.0 * PI * rng.random();
    Ok(PairProducts {
        electron_ev: electron,
        positron_ev: positron,
        electron_direction: rotate(direction, cos_minus, phi_minus),
        positron_direction: rotate(direction, cos_plus, phi_plus),
    })
}

/// Key of a converting photon (`pair_production.pair_photon_stream_key`).
///
/// Validation: photon-pair-first-interaction
pub const fn pair_photon_stream_key(parent_key: u64, photon_ordinal: u64) -> u64 {
    daughter_key(parent_key, PROCESS_PAIR_PHOTON, photon_ordinal)
}

// CPython calls libm pow even for constant integer exponents. On macOS its
// pow(x, 2) can round differently from x*x, LLVM's constant-exponent rewrite.
pub(super) fn python_pow(base: f64, exponent: f64) -> f64 {
    base.powf(std::hint::black_box(exponent))
}

// The short BLAS dot used by NumPy rounds each product-plus-accumulator once.
// Use integer significands to preserve those roundings without contraction.
pub(super) fn dot_accumulate(a: f64, b: f64, sum: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !sum.is_finite() || a == 0.0 || b == 0.0 {
        return a * b + sum;
    }
    if sum == 0.0 {
        return a * b;
    }
    let (ma, ea) = significand(a);
    let (mb, eb) = significand(b);
    let (ms, es) = significand(sum);
    let (product, ep) = normalize(ma as u128 * mb as u128, ea + eb);
    let (accumulator, es) = normalize(ms as u128, es);
    let exponent = ep.max(es);
    let product = shift_with_sticky(product, exponent - ep);
    let accumulator = shift_with_sticky(accumulator, exponent - es);
    let product_sign = a.is_sign_negative() ^ b.is_sign_negative();
    let sum_sign = sum.is_sign_negative();
    let (magnitude, sign) = if product_sign == sum_sign {
        (product + accumulator, sum_sign)
    } else if product >= accumulator {
        (product - accumulator, product_sign)
    } else {
        (accumulator - product, sum_sign)
    };
    round_dot(magnitude, exponent, sign)
}

fn significand(value: f64) -> (u64, i32) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    }
}

fn normalize(magnitude: u128, exponent: i32) -> (u128, i32) {
    // Place the leading bit at 126, leaving one bit for addition's carry.
    let shift = magnitude.leading_zeros() - 1;
    (magnitude << shift, exponent - shift as i32)
}

fn shift_with_sticky(magnitude: u128, shift: i32) -> u128 {
    match shift {
        0 => magnitude,
        1..=127 => (magnitude >> shift) | u128::from(magnitude << (128 - shift) != 0),
        _ => 1,
    }
}

fn round_dot(magnitude: u128, exponent: i32, negative: bool) -> f64 {
    if magnitude == 0 {
        return 0.0;
    }
    let sign = u64::from(negative) << 63;
    let top = 127 - magnitude.leading_zeros() as i32;
    let shift = (top - 52).max(-1074 - exponent);
    if shift > 128 {
        return f64::from_bits(sign);
    }
    let mut rounded = if shift <= 0 {
        (magnitude << -shift) as u64
    } else {
        let truncated = magnitude.checked_shr(shift as u32).unwrap_or(0);
        let half = 1_u128 << (shift - 1);
        let remainder = magnitude & (half | (half - 1));
        (truncated + u128::from(remainder > half || (remainder == half && truncated & 1 != 0)))
            as u64
    };
    let mut exponent = exponent + shift + 1075;
    if rounded >= 1 << 53 {
        rounded >>= 1;
        exponent += 1;
    }
    let bits = if rounded < 1 << 52 {
        rounded
    } else if exponent >= 0x7ff {
        0x7ff0_0000_0000_0000
    } else {
        ((exponent as u64) << 52) | (rounded & ((1 << 52) - 1))
    };
    f64::from_bits(sign | bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_python() {
        assert_eq!(ELECTRON_REST_EV.to_bits(), 0x411f_305b_cccc_cccd);
        assert_eq!(PAIR_THRESHOLD_EV.to_bits(), 0x412f_305b_cccc_cccd);
        assert_eq!(ALPHA.to_bits(), 0x3f7d_e3d4_2a1e_89a9);
        assert_eq!(MAX_REJECTIONS, 100_000);
        assert_eq!(PI.to_bits(), 0x4009_21fb_5444_2d18);
        assert_eq!(PROCESS_PAIR_PHOTON, 0x8e3c_5b2f_17a6_d094);
        assert_eq!(
            SCREENING_RADIUS.map(f64::to_bits),
            [
                0x405e_b3d7_0a3d_70a4,
                0x4052_4ab0_20c4_9ba6,
                0x4051_4e97_8d4f_df3b,
                0x4050_d343_9581_0625,
                0x4050_2c8b_4395_8106,
                0x404e_9d2f_1a9f_be77,
                0x404c_c312_6e97_8d50,
                0x404b_0439_5810_624e,
                0x4049_64bc_6a7e_f9db,
                0x4047_eced_9168_72b0,
                0x4047_2fbe_76c8_b439,
                0x4046_b353_f7ce_d917,
                0x4046_4062_4dd2_f1aa,
                0x4045_e851_eb85_1eb8,
                0x4045_8978_d4fd_f3b6,
                0x4045_2916_872b_020c,
                0x4044_cb02_0c49_ba5e,
                0x4044_79fb_e76c_8b44,
                0x4044_4312_6e97_8d50,
                0x4044_20c4_9ba5_e354,
                0x4043_e0c4_9ba5_e354,
                0x4043_926e_978d_4fdf,
                0x4043_3b22_d0e5_6042,
                0x4042_e395_8106_24dd,
                0x4042_9645_a1ca_c083,
                0x4042_54dd_2f1a_9fbe,
                0x4041_fe35_3f7c_ed91,
                0x4041_a893_74bc_6a7f,
                0x4041_5810_624d_d2f2,
                0x4041_1937_4bc6_a7f0,
                0x4040_e49b_a5e3_53f8,
                0x4040_b604_1893_74bc,
                0x4040_88b4_3958_1062,
                0x4040_5eb8_51eb_851f,
                0x4040_3810_624d_d2f2,
                0x4040_124d_d2f1_a9fc,
                0x403f_e24d_d2f1_a9fc,
                0x403f_9f3b_645a_1cac,
                0x403f_7020_c49b_a5e3,
                0x403f_245a_1cac_0831,
                0x403e_f333_3333_3333,
                0x403e_c20c_49ba_5e35,
                0x403e_8f9d_b22d_0e56,
                0x403e_48f5_c28f_5c29,
                0x403e_18d4_fdf3_b646,
                0x403d_d4fd_f3b6_45a2,
                0x403d_94bc_6a7e_f9db,
                0x403d_6937_4bc6_a7f0,
                0x403d_3f3b_645a_1cac,
                0x403d_15c2_8f5c_28f6,
                0x403c_ee14_7ae1_47ae,
                0x403c_b893_74bc_6a7f,
                0x403c_947a_e147_ae14,
                0x403c_7126_e978_d4fe,
                0x403c_4fdf_3b64_5a1d,
                0x403c_2395_8106_24dd,
                0x403b_f916_872b_020c,
                0x403b_d1a9_fbe7_6c8b,
                0x403b_accc_cccc_cccd,
                0x403b_7ef9_db22_d0e5,
                0x403b_48f5_c28f_5c29,
                0x403b_17ce_d916_872b,
                0x403a_e937_4bc6_a7f0,
                0x403a_b47a_e147_ae14,
                0x403a_8418_9374_bc6a,
                0x403a_4dd2_f1a9_fbe7,
                0x403a_1ba5_e353_f7cf,
                0x4039_edd2_f1a9_fbe7,
                0x4039_bae1_47ae_147b,
                0x4039_93b6_45a1_cac1,
                0x4039_672b_020c_49ba,
                0x4039_3eb8_51eb_851f,
                0x4039_1999_9999_999a,
                0x4038_f0e5_6041_8937,
                0x4038_ca3d_70a3_d70a,
                0x4038_a7ae_147a_e148,
                0x4038_8189_374b_c6a8,
                0x4038_6418_9374_bc6a,
                0x4038_4312_6e97_8d50,
                0x4038_251e_b851_eb85,
                0x4038_09fb_e76c_8b44,
                0x4037_ec08_3126_e979,
                0x4037_d020_c49b_a5e3,
                0x4037_b645_a1ca_c083,
                0x4037_9ef9_db22_d0e5,
                0x4037_85e3_53f7_ced9,
                0x4037_6e14_7ae1_47ae,
                0x4037_54bc_6a7e_f9db,
                0x4037_3ced_9168_72b0,
                0x4037_2395_8106_24dd,
                0x4037_0c49_ba5e_353f,
                0x4036_f78d_4fdf_3b64,
                0x4036_d53f_7ced_9168,
                0x4036_b1a9_fbe7_6c8b,
                0x4036_9fbe_76c8_b439,
                0x4036_8b85_1eb8_51ec,
                0x4036_722d_0e56_0419,
                0x4036_5ba5_e353_f7cf,
                0x4036_4395_8106_24dd,
            ],
        );
    }
}
