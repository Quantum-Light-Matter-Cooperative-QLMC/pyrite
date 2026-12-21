//! NumPy's Philox4x64-10 bit generator.

// Ported from NumPy v2.5.5, numpy/random/src/philox/{philox.h,philox.c}
// and numpy/random/_philox.pyx.
//
// Copyright (c) 2005-2025, NumPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
//        notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above
//        copyright notice, this list of conditions and the following
//        disclaimer in the documentation and/or other materials provided
//        with the distribution.
//
//     * Neither the name of the NumPy Developers nor the names of any
//        contributors may be used to endorse or promote products derived
//        from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// Copyright 2010-2012, D. E. Shaw Research.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// * Redistributions of source code must retain the above copyright
//   notice, this list of conditions, and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions, and the following disclaimer in the
//   documentation and/or other materials provided with the distribution.
//
// * Neither the name of D. E. Shaw Research nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use crate::seed_sequence::SeedSequence;

const BUFFER_SIZE: usize = 4;
const MULTIPLIER_0: u128 = 0xd2e7_470e_e14c_6c93;
const MULTIPLIER_1: u128 = 0xca5a_8263_9512_1157;
const WEYL_0: u64 = 0x9e37_79b9_7f4a_7c15;
const WEYL_1: u64 = 0xbb67_ae85_84ca_a73b;

/// Complete NumPy Philox state, including both output buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiloxState {
    /// Counter words, least significant first.
    pub counter: [u64; 4],
    /// Key words, least significant first.
    pub key: [u64; 2],
    /// The last block of four generated words.
    pub buffer: [u64; 4],
    /// Index of the next word, or four when the block is exhausted.
    pub buffer_pos: usize,
    /// Whether the high half of a 32-bit draw is pending.
    pub has_uint32: bool,
    /// The last buffered high half, retained after it has been consumed.
    pub uinteger: u32,
}

/// NumPy's buffered Philox4x64-10 stream.
#[derive(Clone, Debug)]
pub struct Philox {
    state: PhiloxState,
}

impl Philox {
    /// Seed as NumPy's `Philox(seed)` does for an unsigned 64-bit integer.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_sequence(&SeedSequence::from_seed(seed))
    }

    /// Use the two uint64 words NumPy requests from a `SeedSequence`.
    #[must_use]
    pub fn from_seed_sequence(seed: &SeedSequence) -> Self {
        let words = seed.generate_state_u64(2);
        Self::from_key_words([words[0], words[1]])
    }

    /// Use a direct 128-bit key, with the low word first as in NumPy.
    #[must_use]
    pub const fn from_key(key: u128) -> Self {
        Self::from_key_words([key as u64, (key >> 64) as u64])
    }

    const fn from_key_words(key: [u64; 2]) -> Self {
        Self {
            state: PhiloxState {
                counter: [0; 4],
                key,
                buffer: [0; BUFFER_SIZE],
                buffer_pos: BUFFER_SIZE,
                has_uint32: false,
                uinteger: 0,
            },
        }
    }

    /// Restore a snapshot, or return `None` for an invalid buffer position.
    #[must_use]
    pub const fn from_state(state: PhiloxState) -> Option<Self> {
        if state.buffer_pos < 1 || state.buffer_pos > BUFFER_SIZE {
            return None;
        }
        Some(Self { state })
    }

    /// Return a copy of the complete state.
    #[must_use]
    pub const fn state(&self) -> PhiloxState {
        self.state
    }

    /// Replace the state, returning `None` for an invalid buffer position.
    pub const fn set_state(&mut self, state: PhiloxState) -> Option<()> {
        if let Some(restored) = Self::from_state(state) {
            *self = restored;
            Some(())
        } else {
            None
        }
    }

    /// Draw from the current block, incrementing the counter before a refill.
    pub fn next_u64(&mut self) -> u64 {
        if self.state.buffer_pos == BUFFER_SIZE {
            for word in &mut self.state.counter {
                *word = word.wrapping_add(1);
                if *word != 0 {
                    break;
                }
            }
            self.state.buffer = block(self.state.counter, self.state.key);
            self.state.buffer_pos = 0;
        }
        let value = self.state.buffer[self.state.buffer_pos];
        self.state.buffer_pos += 1;
        value
    }

    /// Draw the low half of a new word or the pending high half of an earlier word.
    pub fn next_u32(&mut self) -> u32 {
        if self.state.has_uint32 {
            self.state.has_uint32 = false;
            return self.state.uinteger;
        }
        let raw = self.next_u64();
        self.state.has_uint32 = true;
        self.state.uinteger = (raw >> 32) as u32;
        raw as u32
    }

    /// Draw a uniform float64 in [0, 1) from the top 53 bits of a word.
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn block(mut counter: [u64; 4], mut key: [u64; 2]) -> [u64; 4] {
    for _ in 0..10 {
        let product_0 = MULTIPLIER_0 * u128::from(counter[0]);
        let product_1 = MULTIPLIER_1 * u128::from(counter[2]);
        counter = [
            (product_1 >> 64) as u64 ^ counter[1] ^ key[0],
            product_1 as u64,
            (product_0 >> 64) as u64 ^ counter[3] ^ key[1],
            product_0 as u64,
        ];
        key[0] = key[0].wrapping_add(WEYL_0);
        key[1] = key[1].wrapping_add(WEYL_1);
    }
    counter
}
