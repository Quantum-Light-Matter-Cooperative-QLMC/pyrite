//! NumPy's PCG64 bit generator (PCG XSL RR 128/64).

// Ported from NumPy v2.5.5, numpy/random/src/pcg64/{pcg64.h,pcg64.c}
// and the NumPy PCG64 wrapper, numpy/random/_pcg64.pyx.
// The wrapper is copyright (c) 2005-2025, NumPy Developers, under BSD-3-Clause.
// See the full NumPy license in THIRD-PARTY-NOTICES.md.
//
// The upstream PCG64 code carries this MIT license:
// Copyright 2014 Melissa O'Neill <oneill@pcg-random.org>
// Copyright 2015 Robert Kern <robert.kern@gmail.com>
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
// FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
// IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
// CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use crate::seed_sequence::SeedSequence;

const MULTIPLIER: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341;

/// NumPy's PCG64 state and pending high half of a 32-bit draw.
#[derive(Clone, Debug)]
pub struct Pcg64 {
    state: u128,
    increment: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    /// Seed as NumPy's `PCG64(seed)` does for an unsigned 64-bit integer.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_sequence(&SeedSequence::from_seed(seed))
    }

    /// Seed from the four uint64 words NumPy requests from a `SeedSequence`.
    #[must_use]
    pub fn from_seed_sequence(seed: &SeedSequence) -> Self {
        let words = seed.generate_state_u64(4);
        let initial_state = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let stream = (u128::from(words[2]) << 64) | u128::from(words[3]);
        let mut rng = Self {
            state: 0,
            increment: (stream << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initial_state);
        rng.step();
        rng
    }

    /// Return the LCG state and odd increment, in that order.
    #[must_use]
    pub const fn state(&self) -> (u128, u128) {
        (self.state, self.increment)
    }

    /// Return whether a high half is pending and the last buffered high half.
    #[must_use]
    pub const fn uint32_state(&self) -> (bool, u32) {
        (self.has_uint32, self.uinteger)
    }

    const fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
    }

    /// Advance the LCG and return its XSL-RR output.
    pub const fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        let low = self.state as u64;
        (high ^ low).rotate_right((self.state >> 122) as u32)
    }

    /// Return the low half of a new draw, then its high half on the next call.
    /// A pending high half survives intervening 64-bit draws.
    pub const fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let raw = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (raw >> 32) as u32;
        raw as u32
    }

    /// Draw a uniform float64 in [0, 1) from the top 53 bits of a 64-bit draw.
    pub const fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Restore NumPy PCG64 state, including its buffered 32-bit draw.
    #[must_use]
    pub const fn from_state(state: u128, increment: u128, has_uint32: bool, uinteger: u32) -> Self {
        Self {
            state,
            increment,
            has_uint32,
            uinteger,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pcg64;

    #[test]
    fn seed_and_raw_known_answers() {
        // NumPy 2.5.5: np.random.PCG64(0).state and .random_raw(4).
        let mut rng = Pcg64::from_seed(0);
        assert_eq!(
            rng.state(),
            (
                35_399_562_948_360_463_058_890_781_895_381_311_971,
                87_136_372_517_582_989_555_478_159_403_783_844_777,
            )
        );
        assert_eq!(
            core::array::from_fn(|_| rng.next_u64()),
            [
                0xa30f_ebcf_d9c2_825f,
                0x4510_bdf8_82d9_d721,
                0x0a7d_3da9_4ecd_e8b8,
                0x043b_27b6_1342_f01d,
            ]
        );
    }

    #[test]
    fn high_half_survives_a_raw_draw() {
        let mut rng = Pcg64::from_seed(0);
        assert_eq!(rng.next_u32(), 0xd9c2_825f);
        assert_eq!(rng.next_u64(), 0x4510_bdf8_82d9_d721);
        assert_eq!(rng.next_u32(), 0xa30f_ebcf);
        assert_eq!(rng.next_u32(), 0x4ecd_e8b8);
        assert_eq!(rng.next_u32(), 0x0a7d_3da9);
    }
}
