//! NumPy's `SeedSequence`, bit for bit (`numpy/random/bit_generator.pyx`).
//!
//! PyRITE roots each host-side beam and bunch stream in a child of the run
//! seed (`child_stream_root`), so the child tree is part of the
//! reproducibility contract. This port covers integer entropy, spawn keys,
//! `spawn` and `generate_state`; it uses NumPy's default pool size of four
//! words.

// Ported from NumPy v2.5.5, numpy/random/bit_generator.pyx.
// NumPy license (BSD-3-Clause):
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
//
// The upstream SeedSequence source also carries this MIT notice:
//
// Copyright (c) 2015 Melissa E. O'Neill
// Copyright (c) 2019 NumPy Developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use alloc::{collections::TryReserveError, vec::Vec};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

/// NumPy's `DEFAULT_POOL_SIZE`, in 32-bit words.
pub const POOL_SIZE: usize = 4;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// The 32-bit words of a non-negative integer, least significant first
/// (NumPy's `_int_to_uint32_array`); zero is one zero word.
#[must_use]
pub fn int_words(mut n: u64) -> Vec<u32> {
    let mut words = Vec::new();
    if n == 0 {
        words.push(0);
    }
    while n > 0 {
        words.push((n & 0xFFFF_FFFF) as u32);
        n >>= 32;
    }
    words
}

/// A `SeedSequence` with integer entropy and an integer spawn key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    entropy: Vec<u32>,
    spawn_key: Vec<u64>,
    pool: [u32; POOL_SIZE],
    n_children_spawned: u64,
}

impl SeedSequence {
    /// `SeedSequence(entropy, spawn_key=spawn_key)`, with `entropy` already
    /// split into words by [`int_words`].
    #[must_use]
    pub fn new(entropy: Vec<u32>, spawn_key: Vec<u64>) -> Self {
        let mut pool = [0_u32; POOL_SIZE];
        mix_entropy(&mut pool, &assembled_entropy(&entropy, &spawn_key));
        Self {
            entropy,
            spawn_key,
            pool,
            n_children_spawned: 0,
        }
    }

    /// `SeedSequence(seed)` for an integer seed.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        Self::new(int_words(seed), Vec::new())
    }

    /// The child `SeedSequence(entropy, spawn_key=self.spawn_key + (index,))`,
    /// which `spawn` returns at position `index` of a fresh sequence.
    #[must_use]
    pub fn child(&self, index: u64) -> Self {
        let mut spawn_key = self.spawn_key.clone();
        spawn_key.push(index);
        Self::new(self.entropy.clone(), spawn_key)
    }

    /// `spawn(n_children)`: the next `n_children` children.
    pub fn spawn(&mut self, n_children: u64) -> Vec<Self> {
        let start = self.n_children_spawned;
        let children = (start..start + n_children).map(|i| self.child(i)).collect();
        self.n_children_spawned += n_children;
        children
    }

    /// The mixed entropy pool.
    #[must_use]
    pub const fn pool(&self) -> [u32; POOL_SIZE] {
        self.pool
    }

    /// `generate_state(n_words, np.uint32)`.
    #[must_use]
    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        self.try_generate_state_u32(n_words)
            .expect("failed to allocate SeedSequence state")
    }

    /// Generate uint32 state words with a fallible allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested output cannot be allocated.
    pub fn try_generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>, TryReserveError> {
        let mut words = Vec::new();
        words.try_reserve_exact(n_words)?;
        let mut hash_const = INIT_B;
        words.extend((0..n_words).map(|i| {
            let mut value = self.pool[i % POOL_SIZE] ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            value = value.wrapping_mul(hash_const);
            value ^ (value >> XSHIFT)
        }));
        Ok(words)
    }

    /// `generate_state(n_words, np.uint64)`: pairs of 32-bit words read as
    /// little-endian 64-bit words.
    #[must_use]
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let words = self.generate_state_u32(2 * n_words);
        let (pairs, _) = words.as_chunks::<2>();
        pairs
            .iter()
            .map(|&[low, high]| u64::from(low) | (u64::from(high) << 32))
            .collect()
    }
}

/// NumPy's `get_assembled_entropy`: run entropy, zero-padded to the pool size
/// when a spawn key is present, followed by the spawn key's words.
fn assembled_entropy(entropy: &[u32], spawn_key: &[u64]) -> Vec<u32> {
    let spawn_words: Vec<u32> = spawn_key.iter().flat_map(|&k| int_words(k)).collect();
    let mut words = entropy.to_vec();
    if !spawn_words.is_empty() && words.len() < POOL_SIZE {
        words.resize(POOL_SIZE, 0);
    }
    words.extend(spawn_words);
    words
}

/// NumPy's `mix_entropy`.
fn mix_entropy(pool: &mut [u32; POOL_SIZE], entropy: &[u32]) {
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hash_const);
    }
    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hash_const));
            }
        }
    }
    for &word in entropy.iter().skip(POOL_SIZE) {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(word, &mut hash_const));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // Known answers from `np.random.SeedSequence(seed, spawn_key=...)` (NumPy 2.5.4).
    #[test]
    fn generate_state_matches_numpy() {
        let cases: [(u64, &[u64], [u32; 5]); 6] = [
            (
                0,
                &[],
                [
                    0xb0f4_78be,
                    0xdb2c_d7e7,
                    0x2c71_ba49,
                    0xabf4_641a,
                    0x9d7b_8d41,
                ],
            ),
            (
                12345,
                &[],
                [
                    0xa03d_837c,
                    0xb5ae_6482,
                    0xfa1f_7a2f,
                    0xbbe2_996f,
                    0x3715_8f94,
                ],
            ),
            (
                (1 << 40) + 3,
                &[],
                [
                    0xa646_74f4,
                    0x5418_c9b7,
                    0x305b_b452,
                    0x6b87_af38,
                    0x6253_d291,
                ],
            ),
            (
                12345,
                &[2],
                [
                    0x264c_db38,
                    0xe51d_c942,
                    0x6981_dfd6,
                    0x6475_4994,
                    0x7830_b4b4,
                ],
            ),
            (
                7,
                &[1, 4],
                [
                    0x3d19_14ba,
                    0xd55b_2694,
                    0x081a_251d,
                    0xf594_27d2,
                    0xd217_44b4,
                ],
            ),
            (
                1 << 33,
                &[(1 << 32) + 1],
                [
                    0xf36e_5452,
                    0xb22f_4656,
                    0x2651_b8f5,
                    0x841e_cdb0,
                    0x94a8_d864,
                ],
            ),
        ];
        for (seed, spawn_key, expected) in cases {
            let sequence = SeedSequence::new(int_words(seed), spawn_key.to_vec());
            assert_eq!(
                sequence.generate_state_u32(5),
                expected.to_vec(),
                "seed {seed}"
            );
            let wide = sequence.generate_state_u64(2);
            let pairs = [
                u64::from(expected[0]) | (u64::from(expected[1]) << 32),
                u64::from(expected[2]) | (u64::from(expected[3]) << 32),
            ];
            assert_eq!(wide, pairs.to_vec(), "seed {seed}");
        }
    }

    #[test]
    fn spawn_matches_child() {
        let mut parent = SeedSequence::from_seed(1000);
        let first = parent.spawn(6);
        let second = parent.spawn(2);
        assert_eq!(first[5], parent.child(5));
        assert_eq!(second[1], parent.child(7));
        // kinematics.child_stream_root(1000, 6, 5)
        assert_eq!(first[5].generate_state_u64(1), vec![0x7387_32aa_c0af_9873]);
    }

    #[test]
    fn int_words_matches_numpy() {
        assert_eq!(int_words(0), vec![0]);
        assert_eq!(int_words(5), vec![5]);
        assert_eq!(int_words((1 << 32) + 1), vec![1, 1]);
        assert_eq!(int_words(u64::MAX), vec![u32::MAX, u32::MAX]);
    }
}
