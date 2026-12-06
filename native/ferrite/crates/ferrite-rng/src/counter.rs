//! Counter-addressed SplitMix64 streams (`montecarlo/transport/kinematics.py`).
//!
//! A stream is identified by a 64-bit key; draw `c` of stream `k` is the
//! SplitMix64 finalizer of `k + GOLDEN * (c + 1)`. Nothing is carried between
//! draws, so any draw can be computed on its own. SplitMix64's finalizer is a
//! bijection on 64 bits and passes BigCrush as a counter-mode generator
//! (Steele, Lea & Flood, OOPSLA 2014).
//!
//! All arithmetic wraps modulo 2^64, exactly as NumPy `uint64` does.

/// SplitMix64 increment `0x9E3779B97F4A7C15` (`_SM64_GOLDEN`).
pub const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX2: u64 = 0x94D0_49BB_1331_11EB;

/// `2**-53` (`_U53_SCALE`): maps a 53-bit integer onto `[0, 1)`.
pub const U53_SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;
/// `2**-52` (`_U52_SCALE`): the scale of the open-interval construction.
pub const U52_SCALE: f64 = 1.0 / 4_503_599_627_370_496.0;

/// SplitMix64 finalizer, used as a counter-based hash (`_splitmix64`).
#[inline]
#[must_use]
pub const fn splitmix64(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(MIX1);
    let x = (x ^ (x >> 27)).wrapping_mul(MIX2);
    x ^ (x >> 31)
}

/// Word `index` of the stream keyed `key`: `splitmix64(key + GOLDEN * (index + 1))`.
#[inline]
#[must_use]
pub const fn address(key: u64, index: u64) -> u64 {
    splitmix64(key.wrapping_add(GOLDEN.wrapping_mul(index.wrapping_add(1))))
}

/// Stream key of electron `elec_id` under `seed` (`_stream_key_scalar`, `stream_keys`).
///
/// Both arguments are the bit patterns of the Python values, as Numba's
/// `np.uint64(int64)` reinterprets them, so a negative value wraps.
#[inline]
#[must_use]
pub const fn stream_key(seed: u64, elec_id: u64) -> u64 {
    address(seed, elec_id)
}

/// Draw `counter` of stream `key` in `[0, 1)` with 53 random bits
/// (`_stream_uniform_scalar`, `keyed_uniforms`).
#[inline]
#[must_use]
pub fn stream_uniform(key: u64, counter: u64) -> f64 {
    // The shifted value is below 2^53, so the conversion and product are exact.
    (address(key, counter) >> 11) as f64 * U53_SCALE
}

/// Draw `counter` of stream `key` in the open interval `(0, 1)` (`counter_uniforms`).
///
/// Keeps 52 bits so that `(m + 1/2) * 2**-52` is exact; the inverse normal CDF
/// needs the open interval.
#[inline]
#[must_use]
pub fn open_uniform(key: u64, counter: u64) -> f64 {
    ((address(key, counter) >> 12) as f64 + 0.5) * U52_SCALE
}

#[cfg(test)]
mod tests {
    use super::*;

    // Known answers recorded from the Numba and NumPy implementations
    // (Python 3.14.5, Numba 0.68.1, NumPy 2.5.4).
    #[test]
    fn splitmix64_known_answers() {
        assert_eq!(splitmix64(0), 0);
        assert_eq!(splitmix64(1), 0x5692_161d_100b_05e5);
        assert_eq!(splitmix64(GOLDEN), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64(u64::MAX), 0xb4d0_55fc_f2cb_bd7b);
        assert_eq!(splitmix64(12345), 0xf36c_f116_4265_dd51);
    }

    #[test]
    fn stream_key_known_answers() {
        assert_eq!(stream_key(0, 0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(stream_key(12345, 0), 0x2211_8258_a9d1_11a0);
        assert_eq!(stream_key(12345, 7), 0x6e74_11b0_6820_371c);
        let max = i64::MAX as u64;
        assert_eq!(stream_key(max, max), 0xb4d0_55fc_f2cb_bd7b);
        assert_eq!(
            stream_key(-1_i64 as u64, -5_i64 as u64),
            0x13e7_2363_2ca2_39f9
        );
    }

    #[test]
    fn stream_uniform_known_answers() {
        let key = 0x6e74_11b0_6820_371c;
        assert_eq!(
            stream_uniform(key, 0).to_bits(),
            0.997_192_087_985_941_5_f64.to_bits()
        );
        assert_eq!(
            stream_uniform(key, 1).to_bits(),
            0.020_959_478_998_000_88_f64.to_bits()
        );
        assert_eq!(
            stream_uniform(key, 2).to_bits(),
            0.996_829_806_597_556_9_f64.to_bits()
        );
        assert_eq!(
            stream_uniform(key, u64::MAX).to_bits(),
            0.692_231_073_613_527_3_f64.to_bits()
        );
    }

    #[test]
    fn open_uniform_known_answers() {
        // kinematics.counter_uniforms(99, 2, 2, start=3), row-major.
        let expected: [u64; 4] = [
            0x3fd6_6206_89ab_77f6,
            0x3fe6_38fa_40f8_e7a3,
            0x3fc2_ff6c_66a2_0bac,
            0x3fee_7148_35b2_e8b9,
        ];
        let mut got = [0_u64; 4];
        for (row, electron) in (3_u64..5).enumerate() {
            let key = stream_key(99, electron);
            for counter in 0..2 {
                got[2 * row + counter as usize] = open_uniform(key, counter).to_bits();
            }
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn uniforms_stay_in_range() {
        for counter in 0..10_000 {
            let u = stream_uniform(7, counter);
            assert!((0.0..1.0).contains(&u));
            let v = open_uniform(7, counter);
            assert!(v > 0.0 && v < 1.0);
        }
    }
}
