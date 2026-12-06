//! Urban energy-loss fluctuation sampler (`montecarlo/transport/straggling.py`).
//!
//! Source: Geant4 Physics Reference Manual, "Energy loss fluctuations", Urban
//! model (`G4UniversalFluctuation`), after Bichsel, Rev. Mod. Phys. 60, 663
//! (1988). The atom is two excitation levels plus an ionisation continuum; the
//! loss over a step `s` is the compound Poisson sum
//!
//! `dE = n_1 E_1 + n_2 E_2 + sum_{k=1}^{n_3} E_k`, `n_i ~ Poisson(s Sigma_i)`,
//!
//! with the continuum quanta drawn from `1/E^2` on `[E_0, T_up]`. The model
//! takes `C = |dE/dx|` as its normalisation, so `<dE> = C s` exactly. The full
//! derivation, assumptions and limits are documented on the Python module; this
//! is a line-for-line port.
//!
//! Units: energies in keV, lengths in Angstrom, rates in Angstrom^-1.
//!
//! Randomness: the sampler draws from its own SplitMix64 key domain
//! ([`urban_stream_key`], [`urban_flight_key`]), consuming one uniform per
//! non-empty Poisson chunk and one per continuum quantum, and returns the
//! advanced counter.

use ferrite_rng::counter::{GOLDEN, splitmix64, stream_uniform};

use crate::stopping::{MC2_KEV, spliced_element};

/// `_URBAN_STREAM_SALT`: keeps the straggling domain disjoint from the
/// electron's own stream.
pub const URBAN_STREAM_SALT: u64 = 0xD6E8_FEB8_6659_FD93;
/// `_URBAN_E0_KEV`: ionisation threshold `E_0 = 10 eV`.
pub const URBAN_E0_KEV: f64 = 1.0e-2;
/// `_URBAN_E2_KEV_PER_Z2`: `E_2 = 10 Z^2 eV`.
pub const URBAN_E2_KEV_PER_Z2: f64 = 1.0e-2;
/// `_URBAN_RATE`: `r`, the share of the mean carried by the continuum.
pub const URBAN_RATE: f64 = 0.55;
/// `_URBAN_POISSON_CHUNK_MAX`: larger Poisson means are split into chunks.
pub const URBAN_POISSON_CHUNK_MAX: f64 = 64.0;

/// Per-electron straggling key (`_urban_stream_key_scalar`).
#[inline]
#[must_use]
pub const fn urban_stream_key(stream_key: u64) -> u64 {
    splitmix64(stream_key ^ URBAN_STREAM_SALT)
}

/// Per-`(flight, substep)` straggling key (`_urban_flight_key_scalar`).
///
/// `flight` and `substep` are the bit patterns of Numba's `int64` arguments;
/// they pack 32/32 into one word.
#[inline]
#[must_use]
pub const fn urban_flight_key(urban_key: u64, flight: u64, substep: u64) -> u64 {
    let combined = (flight << 32).wrapping_add(substep);
    splitmix64(urban_key.wrapping_add(GOLDEN.wrapping_mul(combined)))
}

/// Urban's per-unit-length channels for one element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels {
    /// `Sigma_1` [Angstrom^-1], loosely bound level.
    pub sigma_1: f64,
    /// `E_1` [keV].
    pub e_1: f64,
    /// `Sigma_2` [Angstrom^-1], K-shell level.
    pub sigma_2: f64,
    /// `E_2` [keV].
    pub e_2: f64,
    /// `Sigma_3` [Angstrom^-1], ionisation continuum.
    pub sigma_3: f64,
}

/// Urban's `(f_1, E_1, f_2, E_2)` with the single-level re-solve (`_urban_levels_scalar`).
///
/// Validation: energy-loss-straggling
fn levels(z: f64, j_kev: f64, t_up: f64, two_mc2_bg2: f64, beta_sq: f64) -> (f64, f64, f64, f64) {
    let e_2 = URBAN_E2_KEV_PER_Z2 * z * z;
    let f_2 = if z > 2.0 { 2.0 / z } else { 1.0 };
    if z > 2.0 && e_2 < t_up && (two_mc2_bg2 / e_2).ln() - beta_sq > 0.0 {
        let f_1 = 1.0 - f_2;
        let e_1 = ((j_kev.ln() - f_2 * e_2.ln()) / f_1).exp();
        if (two_mc2_bg2 / e_1).ln() - beta_sq > 0.0 {
            return (f_1, e_1, f_2, e_2);
        }
    }
    (1.0, j_kev, 0.0, e_2)
}

/// Urban's channel rates for one element (`_urban_channels_scalar`).
///
/// `c_kev_per_ang` is `|dE/dx|` of this element alone. Returns `None` where the
/// parameterisation has no admissible form (Python's `valid == 0.0`): the
/// continuum needs `T_up > E_0` and every level a positive logarithmic factor.
///
/// Validation: energy-loss-straggling
#[must_use]
pub fn channels(z: f64, j_kev: f64, c_kev_per_ang: f64, e_kev: f64) -> Option<Channels> {
    let tau = e_kev / MC2_KEV;
    let gamma = 1.0 + tau;
    let beta_sq = 1.0 - 1.0 / (gamma * gamma);
    let two_mc2_bg2 = 2.0 * MC2_KEV * tau * (tau + 2.0);
    let t_up = 0.5 * e_kev;

    if t_up <= URBAN_E0_KEV || c_kev_per_ang <= 0.0 {
        return None;
    }
    let l_i = (two_mc2_bg2 / j_kev).ln() - beta_sq;
    if l_i <= 0.0 {
        return None;
    }

    let (f_1, e_1, f_2, e_2) = levels(z, j_kev, t_up, two_mc2_bg2, beta_sq);
    let soft = c_kev_per_ang * (1.0 - URBAN_RATE) / l_i;
    let sigma_1 = soft * (f_1 / e_1) * ((two_mc2_bg2 / e_1).ln() - beta_sq);
    let mut sigma_2 = 0.0;
    if f_2 > 0.0 {
        sigma_2 = soft * (f_2 / e_2) * ((two_mc2_bg2 / e_2).ln() - beta_sq);
    }
    let sigma_3 = c_kev_per_ang * URBAN_RATE * (t_up - URBAN_E0_KEV)
        / (URBAN_E0_KEV * t_up * (t_up / URBAN_E0_KEV).ln());
    Some(Channels {
        sigma_1,
        e_1,
        sigma_2,
        e_2,
        sigma_3,
    })
}

/// Analytic `(mean, variance)` of one element's loss [keV, keV^2]
/// (`_urban_moments_element_scalar`).
///
/// Validation: energy-loss-straggling
#[must_use]
pub fn moments_element(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
    s_ang: f64,
) -> (f64, f64) {
    let Some(ch) = channels(z, j_kev, c_kev_per_ang, e_kev) else {
        return (c_kev_per_ang * s_ang, 0.0);
    };
    let t_up = 0.5 * e_kev;
    let mean_3 = URBAN_E0_KEV * t_up * (t_up / URBAN_E0_KEV).ln() / (t_up - URBAN_E0_KEV);
    let mean = s_ang * (ch.sigma_1 * ch.e_1 + ch.sigma_2 * ch.e_2 + ch.sigma_3 * mean_3);
    let var = s_ang
        * (ch.sigma_1 * ch.e_1 * ch.e_1
            + ch.sigma_2 * ch.e_2 * ch.e_2
            + ch.sigma_3 * URBAN_E0_KEV * t_up);
    (mean, var)
}

/// Poisson variate with mean `lam`, returning `(n, counter)` (`_urban_poisson_scalar`).
///
/// Inverse CDF per chunk of mean at most [`URBAN_POISSON_CHUNK_MAX`], one
/// uniform per chunk. Returns `None` where Numba raises instead of sampling
/// and the bindings turn that into a `ValueError`: a positive `lam` whose
/// `lam / 64` rounds to zero (Numba's `lam / n_chunks` then raises
/// `ZeroDivisionError`), a non-finite `lam`, and a chunk count that does not
/// fit in an `i64` (Numba's conversion is undefined there; the saturating
/// cast would otherwise schedule a near-endless loop).
///
/// Validation: energy-loss-straggling
#[must_use]
pub fn poisson(lam: f64, key: u64, mut counter: u64) -> Option<(i64, u64)> {
    if lam <= 0.0 {
        return Some((0, counter));
    }
    if !lam.is_finite() {
        return None;
    }
    // Python's int() truncates; ceil() has already made the value integral.
    let n_chunks_f = (lam / URBAN_POISSON_CHUNK_MAX).ceil();
    // 2**63 is the first value that does not fit in an i64 loop count.
    if !(1.0..9_223_372_036_854_775_808.0).contains(&n_chunks_f) {
        return None;
    }
    let n_chunks = n_chunks_f as i64;
    let chunk_lam = lam / n_chunks as f64;
    let mut total: i64 = 0;
    for _ in 0..n_chunks {
        let u = stream_uniform(key, counter);
        counter = counter.wrapping_add(1);
        let mut p = (-chunk_lam).exp();
        let mut cdf = p;
        let mut k: i64 = 0;
        while u >= cdf {
            k += 1;
            let k_f = k as f64;
            p = p * chunk_lam / k_f;
            let next_cdf = cdf + p;
            if next_cdf <= cdf {
                break;
            }
            cdf = next_cdf;
        }
        total += k;
    }
    Some((total, counter))
}

/// Inverse CDF of the `1/E^2` continuum on `[E_0, T_up]` [keV] (`_urban_ionisation_keV`).
///
/// Validation: energy-loss-straggling
#[inline]
#[must_use]
pub fn ionisation_kev(u: f64, t_up: f64) -> f64 {
    URBAN_E0_KEV / (1.0 - u * (t_up - URBAN_E0_KEV) / t_up)
}

/// Sample one element's loss over `s_ang`, returning `(dE, counter)` (`_urban_sample_element_keV`).
///
/// `dE` is a positive loss in keV. Where the parameterisation has no admissible
/// form, or `s_ang <= 0`, the deterministic `C s` is returned and no draw is
/// consumed. Returns `None` where a Poisson mean is unsampleable (see
/// [`poisson`]), which the bindings raise as `ValueError`.
///
/// Validation: energy-loss-straggling
#[must_use]
pub fn sample_element(
    z: f64,
    j_kev: f64,
    c_kev_per_ang: f64,
    e_kev: f64,
    s_ang: f64,
    key: u64,
    counter: u64,
) -> Option<(f64, u64)> {
    let Some(ch) = channels(z, j_kev, c_kev_per_ang, e_kev) else {
        return Some((c_kev_per_ang * s_ang, counter));
    };
    if s_ang <= 0.0 {
        return Some((c_kev_per_ang * s_ang, counter));
    }

    let (n_1, counter) = poisson(ch.sigma_1 * s_ang, key, counter)?;
    let (n_2, counter) = poisson(ch.sigma_2 * s_ang, key, counter)?;
    let (n_3, mut counter) = poisson(ch.sigma_3 * s_ang, key, counter)?;

    let mut de = n_1 as f64 * ch.e_1 + n_2 as f64 * ch.e_2;
    let t_up = 0.5 * e_kev;
    for _ in 0..n_3 {
        let u = stream_uniform(key, counter);
        counter = counter.wrapping_add(1);
        de += ionisation_kev(u, t_up);
    }
    Some((de, counter))
}

/// Per-element parameters of a compound (`urban_element_table`).
#[derive(Clone, Copy, Debug)]
pub struct ElementTable<'a> {
    /// Atomic numbers.
    pub z: &'a [f64],
    /// Mean excitation energies [keV].
    pub j_kev: &'a [f64],
    /// Joy--Luo `k` factors.
    pub k: &'a [f64],
    /// Stopping coefficients `n_i Z_i / 0.602214076`.
    pub coeff: &'a [f64],
    /// Joy--Luo/Berger--Seltzer crossover energies [keV].
    pub e_cross_kev: &'a [f64],
}

impl<'a> ElementTable<'a> {
    /// A table whose columns all have the same length, or `None`.
    #[must_use]
    pub fn new(
        z: &'a [f64],
        j_kev: &'a [f64],
        k: &'a [f64],
        coeff: &'a [f64],
        e_cross_kev: &'a [f64],
    ) -> Option<Self> {
        let n = z.len();
        let same = [j_kev.len(), k.len(), coeff.len(), e_cross_kev.len()]
            .iter()
            .all(|&len| len == n);
        same.then_some(Self {
            z,
            j_kev,
            k,
            coeff,
            e_cross_kev,
        })
    }
}

/// Sample a compound's loss over `s_ang`, returning `(dE, counter)` (`_urban_sample_compound_keV`).
///
/// Bragg-additive: one independent Urban draw per element with that element's
/// own spliced `|dE/dx|`, scaled by `stopping_scale`. Returns `None` where any
/// element's Poisson mean is unsampleable (see [`poisson`]).
///
/// Validation: energy-loss-straggling
#[must_use]
pub fn sample_compound(
    table: &ElementTable<'_>,
    delta: f64,
    e_kev: f64,
    s_ang: f64,
    key: u64,
    mut counter: u64,
    stopping_scale: f64,
) -> Option<(f64, u64)> {
    let mut de = 0.0;
    for i in 0..table.z.len() {
        let mut c_i = -spliced_element(
            table.j_kev[i],
            table.k[i],
            table.coeff[i],
            table.e_cross_kev[i],
            delta,
            e_kev,
        );
        c_i *= stopping_scale;
        let (loss, next) =
            sample_element(table.z[i], table.j_kev[i], c_i, e_kev, s_ang, key, counter)?;
        counter = next;
        de += loss;
    }
    Some((de, counter))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urban_keys_known_answers() {
        let stream_key = 0x6e74_11b0_6820_371c;
        let urban = urban_stream_key(stream_key);
        assert_eq!(urban, 0x9385_c7f6_424b_cc6b);
        assert_eq!(urban_flight_key(urban, 3, 2), 0xfe50_8931_ae0d_0378);
        assert_eq!(urban_flight_key(urban, 1 << 31, 0), 0xef7e_c1e9_38cf_b60e);
    }

    #[test]
    fn poisson_consumes_one_draw_per_chunk() {
        assert_eq!(poisson(0.0, 1, 5), Some((0, 5)));
        assert_eq!(poisson(-1.0, 1, 5), Some((0, 5)));
        assert_eq!(poisson(-f64::INFINITY, 1, 5), Some((0, 5)));
        assert_eq!(poisson(0.5, 1, 5).map(|(_, c)| c), Some(6));
        assert_eq!(poisson(64.0, 1, 0).map(|(_, c)| c), Some(1));
        assert_eq!(poisson(64.5, 1, 0).map(|(_, c)| c), Some(2));
    }

    #[test]
    fn poisson_is_none_where_numba_raises() {
        // lam / 64 rounds to zero: Numba divides by the zero chunk count.
        assert_eq!(poisson(5e-324, 1, 5), None);
        assert_eq!(poisson(1e-323, 1, 5), None);
        // Non-finite means and chunk counts that do not fit an i64.
        assert_eq!(poisson(f64::NAN, 1, 5), None);
        assert_eq!(poisson(f64::INFINITY, 1, 5), None);
        assert_eq!(poisson(1.0e300, 1, 5), None);
    }

    #[test]
    fn poisson_mean_is_close() {
        let lam = 2.5;
        let n = 200_000_u64;
        let mut total = 0_i64;
        for e in 0..n {
            total += poisson(lam, ferrite_rng::counter::stream_key(42, e), 0)
                .unwrap()
                .0;
        }
        let mean = total as f64 / n as f64;
        // Standard error sqrt(lam / n) = 0.0035; allow six of them.
        assert!((mean - lam).abs() < 0.022, "mean {mean}");
    }

    #[test]
    fn moments_close_on_the_stopping_power() {
        // <dE> = C s exactly, by the closure identity, up to rounding.
        let (z, j, c, e, s) = (14.0, 0.173, 0.05, 20.0, 100.0);
        let (mean, var) = moments_element(z, j, c, e, s);
        assert!(((mean - c * s) / (c * s)).abs() < 1e-12);
        assert!(var > 0.0);
    }

    #[test]
    fn inadmissible_channels_fall_back_to_deterministic_loss() {
        // Below 20 eV the continuum has no room (T_up <= E_0).
        assert!(channels(6.0, 0.078, 0.1, 0.02).is_none());
        assert_eq!(
            sample_element(6.0, 0.078, 0.1, 0.02, 3.0, 1, 9),
            Some((0.1 * 3.0, 9))
        );
        assert_eq!(
            sample_element(6.0, 0.078, 0.1, 10.0, 0.0, 1, 9),
            Some((0.0, 9))
        );
    }
}
