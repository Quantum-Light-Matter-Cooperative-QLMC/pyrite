//! Positron annihilation from `montecarlo/transport/annihilation.py`.
//!
//! Validation: heitler-annihilation, positron-annihilation-at-rest

use std::f64::consts::PI;

use pyrite_rng::generator::{BitGenerator, Generator};
use pyrite_rng::lineage::{
    PROCESS_ANNIHILATION_EMISSION, PROCESS_ANNIHILATION_IN_FLIGHT, daughter_key,
};

use crate::pair_production::{dot_accumulate, polar_sine, python_pow, rotate};

const ELECTRON_REST_KEV: f64 = 510.99895;
const CLASSICAL_RADIUS_ANG: f64 = 2.8179403262e-5;
const PI_RE2_ANG2: f64 = PI * (CLASSICAL_RADIUS_ANG * CLASSICAL_RADIUS_ANG);
const MAX_REJECTIONS: usize = 100_000;

// NumPy leggauss(8), mapped to [0, 1] by annihilation.py.
const GL_X: [f64; 8] = [
    0.019855071751231912,
    0.10166676129318664,
    0.2372337950418355,
    0.40828267875217505,
    0.591717321247825,
    0.7627662049581645,
    0.8983332387068134,
    0.9801449282487681,
];
const GL_W: [f64; 8] = [
    0.05061426814518826,
    0.11119051722668723,
    0.15685332293894358,
    0.1813418916891809,
    0.1813418916891809,
    0.15685332293894358,
    0.11119051722668723,
    0.05061426814518826,
];

/// At-rest event kind (`annihilation.ANNIHILATION_AT_REST`).
pub const ANNIHILATION_AT_REST: u8 = 0;
/// In-flight event kind (`annihilation.ANNIHILATION_IN_FLIGHT`).
pub const ANNIHILATION_IN_FLIGHT: u8 = 1;

/// Errors raised by the Python Heitler kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeitlerError {
    /// A Python float division has a zero denominator.
    ZeroDivision,
    /// `sample_heitler_zeta`: the proposal limit was reached.
    RejectionLimit,
}

/// Optical-depth budget or emission key (`annihilation.annihilation_stream_keys`).
///
/// Validation: heitler-annihilation, positron-annihilation-at-rest
pub const fn annihilation_stream_keys(
    parent_key: u64,
    photon_ordinal: u64,
    in_flight: bool,
) -> u64 {
    let process = if in_flight {
        PROCESS_ANNIHILATION_IN_FLIGHT
    } else {
        PROCESS_ANNIHILATION_EMISSION
    };
    daughter_key(parent_key, process, photon_ordinal)
}

/// Lorentz factor (`annihilation._gamma`).
pub fn gamma(kinetic_kev: f64) -> f64 {
    1.0 + kinetic_kev / ELECTRON_REST_KEV
}

/// Annihilation cross section in Å² per electron (`annihilation.heitler_cross_section_ang2`).
///
/// Validation: heitler-annihilation
pub fn heitler_cross_section_ang2(kinetic_kev: f64) -> f64 {
    let g = gamma(kinetic_kev);
    let s2 = g * g - 1.0;
    let s = s2.sqrt();
    PI_RE2_ANG2 / ((g + 1.0) * s2) * ((g * g + 4.0 * g + 1.0) * (g + s).ln() - (3.0 + g) * s)
}

/// Lower photon energy fraction (`annihilation._zeta_min`).
pub fn zeta_min(g: f64) -> f64 {
    1.0 / (g + 1.0 + (g * g - 1.0).sqrt())
}

fn s_with_square(zeta: f64, g: f64, square: f64) -> f64 {
    -square + (g * g + 4.0 * g + 1.0) / zeta - 1.0 / (zeta * zeta)
}

/// One Heitler DCS term (`annihilation._S`).
///
/// Python scalar division can raise, while NumPy scalar/array division uses
/// IEEE values. NumPy array powers of two use a single multiplication.
pub fn s(zeta: f64, g: f64, python_zeta: bool, scalar_g: bool) -> Result<f64, HeitlerError> {
    let gp1 = g + 1.0;
    let square = if scalar_g {
        python_pow(gp1, 2.0)
    } else {
        gp1 * gp1
    };
    if python_zeta && zeta * zeta == 0.0 {
        return Err(HeitlerError::ZeroDivision);
    }
    Ok(s_with_square(zeta, g, square))
}

/// Normalised photon energy density (`annihilation.heitler_zeta_density`).
///
/// Validation: heitler-annihilation
pub fn heitler_zeta_density(
    zeta: impl IntoIterator<Item = f64>,
    kinetic_kev: f64,
) -> Result<Vec<f64>, HeitlerError> {
    let g = gamma(kinetic_kev);
    let denominator = (g + 1.0) * (g * g - 1.0);
    if denominator == 0.0 {
        return Err(HeitlerError::ZeroDivision);
    }
    let lo = zeta_min(g);
    let square = python_pow(g + 1.0, 2.0);
    let sigma = heitler_cross_section_ang2(kinetic_kev);
    Ok(zeta
        .into_iter()
        .map(|value| {
            if lo <= value && value <= 0.5 {
                let dcs = PI_RE2_ANG2 / denominator
                    * (s_with_square(value, g, square) + s_with_square(1.0 - value, g, square));
                dcs / sigma
            } else {
                0.0
            }
        })
        .collect())
}

/// Draw a Heitler photon energy fraction (`annihilation.sample_heitler_zeta`).
///
/// Validation: heitler-annihilation
pub fn sample_heitler_zeta<B: BitGenerator>(
    kinetic_kev: f64,
    rng: &mut Generator<B>,
) -> Result<f64, HeitlerError> {
    let g = gamma(kinetic_kev);
    let zeta_min = zeta_min(g);
    if zeta_min == 0.0 {
        return Err(HeitlerError::ZeroDivision);
    }
    let ratio = (1.0 - zeta_min) / zeta_min;
    let a = g * g + 4.0 * g + 1.0;
    let g_max = g * g + 2.0 * g - 1.0;
    let square = python_pow(g + 1.0, 2.0);
    for _ in 0..MAX_REJECTIONS {
        let upsilon = zeta_min * ratio.powf(rng.random());
        let lhs = rng.random() * g_max;
        if upsilon == 0.0 {
            return Err(HeitlerError::ZeroDivision);
        }
        if lhs <= a - square * upsilon - 1.0 / upsilon {
            let complement = 1.0 - upsilon;
            return Ok(if complement < upsilon {
                complement
            } else {
                upsilon
            });
        }
    }
    Err(HeitlerError::RejectionLimit)
}

fn clip_cosine(cosine: f64) -> f64 {
    // Python max(-1, nan) returns -1, which clamp does not do.
    let lower = if cosine > -1.0 { cosine } else { -1.0 };
    if lower < 1.0 { lower } else { 1.0 }
}

/// Draw photon energies in keV and directions (`annihilation.sample_heitler`).
///
/// Validation: heitler-annihilation
pub fn sample_heitler<B: BitGenerator>(
    kinetic_kev: f64,
    direction: [f64; 3],
    rng: &mut Generator<B>,
) -> Result<([f64; 2], [[f64; 3]; 2]), HeitlerError> {
    let g = 1.0 + kinetic_kev / ELECTRON_REST_KEV;
    let s = (g * g - 1.0).sqrt();
    let zeta = sample_heitler_zeta(kinetic_kev, rng)?;
    let phi = 2.0 * PI * rng.random();
    let total = kinetic_kev + 2.0 * ELECTRON_REST_KEV;
    let low = zeta * total;
    let cos_minus = clip_cosine((g + 1.0 - 1.0 / zeta) / s);
    let cos_plus = clip_cosine((g + 1.0 - 1.0 / (1.0 - zeta)) / s);
    Ok((
        [low, total - low],
        [
            rotate(direction, cos_minus, phi),
            rotate(direction, cos_plus, phi + PI),
        ],
    ))
}

/// Draw an isotropic back-to-back pair (`annihilation.sample_at_rest_directions`).
///
/// Validation: positron-annihilation-at-rest
pub fn sample_at_rest_directions<B: BitGenerator>(rng: &mut Generator<B>) -> [[f64; 3]; 2] {
    let cos_theta = 2.0 * rng.random() - 1.0;
    let phi = 2.0 * PI * rng.random();
    let sin_theta = polar_sine(cos_theta);
    // Keep NumPy's separate sin and cos evaluations, as in pair_production._rotate.
    let axis = [
        sin_theta * phi.cos(),
        sin_theta * std::hint::black_box(phi).sin(),
        cos_theta,
    ];
    [axis, axis.map(|component| -component)]
}

/// Eight-point mean cross section in `annihilation.row_optical_depth`.
///
/// Validation: heitler-annihilation
pub fn row_mean_cross_section(
    e_start_kev: f64,
    e_end_kev: f64,
    fraction: f64,
    single_row: bool,
) -> f64 {
    let delta = (e_end_kev - e_start_kev) * fraction;
    let sigma = GL_X.map(|x| heitler_cross_section_ang2(e_start_kev + delta * x));
    if single_row {
        // NumPy matmul reduces a one-row matrix using the short BLAS dot.
        return sigma
            .into_iter()
            .zip(GL_W)
            .fold(0.0, |sum, (value, weight)| {
                dot_accumulate(value, weight, sum)
            });
    }
    // Multi-row matmul uses the locked OpenBLAS Vortex matrix-vector kernel.
    let [a, b, c, d, e, f, g, h] = std::array::from_fn(|i| sigma[i] * GL_W[i]);
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

/// Scale the mean cross section to optical depth (`annihilation.row_optical_depth`).
///
/// Validation: heitler-annihilation
pub fn row_optical_depth(electron_density: f64, l_ang: f64, fraction: f64, mean: f64) -> f64 {
    electron_density * l_ang * fraction * mean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_python() {
        assert_eq!(ELECTRON_REST_KEV.to_bits(), 0x407f_effb_b2fe_c56d);
        assert_eq!(CLASSICAL_RADIUS_ANG.to_bits(), 0x3efd_8c59_d8ce_4422);
        assert_eq!(PI_RE2_ANG2.to_bits(), 0x3e25_6dd7_8001_aadf);
        assert_eq!(ANNIHILATION_AT_REST, 0);
        assert_eq!(ANNIHILATION_IN_FLIGHT, 1);
        assert_eq!(MAX_REJECTIONS, 100_000);
        assert_eq!(PI.to_bits(), 0x4009_21fb_5444_2d18);
        assert_eq!(PROCESS_ANNIHILATION_EMISSION, 0xe527_4c9d_3a1b_60f8);
        assert_eq!(PROCESS_ANNIHILATION_IN_FLIGHT, 0x71d3_f0a8_b6c2_e957);
        assert_eq!(
            GL_X.map(f64::to_bits),
            [
                0x3f94_54e3_4f53_39a0,
                0x3fba_06d5_36d8_2f88,
                0x3fce_5dad_4f9a_f698,
                0x3fda_214d_ac30_e32e,
                0x3fe2_ef59_29e7_8e69,
                0x3fe8_6894_ac19_425a,
                0x3fec_bf25_5924_fa0f,
                0x3fef_5d58_e585_6633,
            ],
        );
        assert_eq!(
            GL_W.map(f64::to_bits),
            [
                0x3fa9_ea1d_04ca_0387,
                0x3fbc_76fb_531d_2b95,
                0x3fc4_13c5_0a25_5613,
                0x3fc7_3636_0b19_9340,
                0x3fc7_3636_0b19_9340,
                0x3fc4_13c5_0a25_5613,
                0x3fbc_76fb_531d_2b95,
                0x3fa9_ea1d_04ca_0387,
            ],
        );
    }
}
