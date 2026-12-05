// Port of include/xsf/cephes/{k0,k1,i0,i1,chbevl}.h from SciPy 1.18.1's
// xsf submodule (f7b85f505a94fd398024478d2e747b01dd2d7a6d).
// Cephes Math Library, Copyright 1984, 1985, 1987, 2000 by Stephen L. Moshier.
// Translated into C++ by SciPy developers in 2024. The original Cephes
// BSD-3-Clause notice is in THIRD-PARTY-NOTICES.md.
//
// BSD 3-Clause License
//
// Copyright (c) 2024, SciPy
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Cephes modified Bessel functions of the second kind.

// Keep the upstream decimal coefficient literals for direct comparison.
#![allow(clippy::excessive_precision)]

use pyrite_reference::{Site, fma};

// K0(x) + log(x/2) I0(x) on [0, 2].
const K0_A: [f64; 10] = [
    1.37446543561352307156e-16,
    4.25981614279661018399e-14,
    1.03496952576338420167e-11,
    1.90451637722020886025e-9,
    2.53479107902614945675e-7,
    2.28621210311945178607e-5,
    1.26461541144692592338e-3,
    3.59799365153615016266e-2,
    3.44289899924628486886e-1,
    -5.35327393233902768720e-1,
];

// exp(x) sqrt(x) K0(x) on the inverted interval [2, infinity].
const K0_B: [f64; 25] = [
    5.30043377268626276149e-18,
    -1.64758043015242134646e-17,
    5.21039150503902756861e-17,
    -1.67823109680541210385e-16,
    5.51205597852431940784e-16,
    -1.84859337734377901440e-15,
    6.34007647740507060557e-15,
    -2.22751332699166985548e-14,
    8.03289077536357521100e-14,
    -2.98009692317273043925e-13,
    1.14034058820847496303e-12,
    -4.51459788337394416547e-12,
    1.85594911495471785253e-11,
    -7.95748924447710747776e-11,
    3.57739728140030116597e-10,
    -1.69753450938905987466e-9,
    8.57403401741422608519e-9,
    -4.66048989768794782956e-8,
    2.76681363944501510342e-7,
    -1.83175552271911948767e-6,
    1.39498137188764993662e-5,
    -1.28495495816278026384e-4,
    1.56988388573005337491e-3,
    -3.14481013119645005427e-2,
    2.44030308206595545468e0,
];

// x (K1(x) - log(x/2) I1(x)) on [0, 2].
const K1_A: [f64; 11] = [
    -7.02386347938628759343e-18,
    -2.42744985051936593393e-15,
    -6.66690169419932900609e-13,
    -1.41148839263352776110e-10,
    -2.21338763073472585583e-8,
    -2.43340614156596823496e-6,
    -1.73028895751305206302e-4,
    -6.97572385963986435018e-3,
    -1.22611180822657148235e-1,
    -3.53155960776544875667e-1,
    1.52530022733894777053e0,
];

// exp(x) sqrt(x) K1(x) on the inverted interval [2, infinity].
const K1_B: [f64; 25] = [
    -5.75674448366501715755e-18,
    1.79405087314755922667e-17,
    -5.68946255844285935196e-17,
    1.83809354436663880070e-16,
    -6.05704724837331885336e-16,
    2.03870316562433424052e-15,
    -7.01983709041831346144e-15,
    2.47715442448130437068e-14,
    -8.97670518232499435011e-14,
    3.34841966607842919884e-13,
    -1.28917396095102890680e-12,
    5.13963967348173025100e-12,
    -2.12996783842756842877e-11,
    9.21831518760500529508e-11,
    -4.19035475934189648750e-10,
    2.01504975519703286596e-9,
    -1.03457624656780970260e-8,
    5.74108412545004946722e-8,
    -3.50196060308781257119e-7,
    2.40648494783721712015e-6,
    -1.93619797416608296024e-5,
    1.95215518471351631108e-4,
    -2.85781685962277938680e-3,
    1.03923736576817238437e-1,
    2.72062619048444266945e0,
];

// exp(-x) I0(x) on [0, 8].
const I0_A: [f64; 30] = [
    -4.41534164647933937950e-18,
    3.33079451882223809783e-17,
    -2.43127984654795469359e-16,
    1.71539128555513303061e-15,
    -1.16853328779934516808e-14,
    7.67618549860493561688e-14,
    -4.85644678311192946090e-13,
    2.95505266312963983461e-12,
    -1.72682629144155570723e-11,
    9.67580903537323691224e-11,
    -5.18979560163526290666e-10,
    2.65982372468238665035e-9,
    -1.30002500998624804212e-8,
    6.04699502254191894932e-8,
    -2.67079385394061173391e-7,
    1.11738753912010371815e-6,
    -4.41673835845875056359e-6,
    1.64484480707288970893e-5,
    -5.75419501008210370398e-5,
    1.88502885095841655729e-4,
    -5.76375574538582365885e-4,
    1.63947561694133579842e-3,
    -4.32430999505057594430e-3,
    1.05464603945949983183e-2,
    -2.37374148058994688156e-2,
    4.93052842396707084878e-2,
    -9.49010970480476444210e-2,
    1.71620901522208775349e-1,
    -3.04682672343198398683e-1,
    6.76795274409476084995e-1,
];

// exp(-x) I1(x) / x on [0, 8].
const I1_A: [f64; 29] = [
    2.77791411276104639959e-18,
    -2.11142121435816608115e-17,
    1.55363195773620046921e-16,
    -1.10559694773538630805e-15,
    7.60068429473540693410e-15,
    -5.04218550472791168711e-14,
    3.22379336594557470981e-13,
    -1.98397439776494371520e-12,
    1.17361862988909016308e-11,
    -6.66348972350202774223e-11,
    3.62559028155211703701e-10,
    -1.88724975172282928790e-9,
    9.38153738649577178388e-9,
    -4.44505912879632808065e-8,
    2.00329475355213526229e-7,
    -8.56872026469545474066e-7,
    3.47025130813767847674e-6,
    -1.32731636560394358279e-5,
    4.78156510755005422638e-5,
    -1.61760815825896745588e-4,
    5.12285956168575772895e-4,
    -1.51357245063125314899e-3,
    4.15642294431288815669e-3,
    -1.05640848946261981558e-2,
    2.47264490306265168283e-2,
    -5.29459812080949914269e-2,
    1.02643658689847095384e-1,
    -1.76416518357834055153e-1,
    2.52587186443633654823e-1,
];

fn chbevl(x: f64, coefficients: &[f64]) -> f64 {
    let (mut b0, mut b1, mut b2) = (coefficients[0], 0.0, 0.0);
    for &coefficient in &coefficients[1..] {
        (b1, b2) = (b0, b1);
        // xsf contracts the subtraction before adding the next coefficient.
        b0 = fma(Site::Scipy, x, b1, -b2) + coefficient;
    }
    0.5 * (b0 - b2)
}

// K0 and K1 only need the positive, small-argument branches of I0 and I1.
fn i0_small(x: f64) -> f64 {
    x.exp() * chbevl(x / 2.0 - 2.0, &I0_A)
}

fn i1_small(x: f64) -> f64 {
    chbevl(x / 2.0 - 2.0, &I1_A) * x * x.exp()
}

/// Modified Bessel function of the second kind of order zero.
#[must_use]
pub fn k0(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        let y = fma(Site::Scipy, x, x, -2.0);
        return fma(Site::Scipy, -(0.5 * x).ln(), i0_small(x), chbevl(y, &K0_A));
    }
    (-x).exp() * chbevl(8.0 / x - 2.0, &K0_B) / x.sqrt()
}

/// Modified Bessel function of the second kind of order one.
#[must_use]
pub fn k1(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        let y = fma(Site::Scipy, x, x, -2.0);
        return fma(
            Site::Scipy,
            (0.5 * x).ln(),
            i1_small(x),
            chbevl(y, &K1_A) / x,
        );
    }
    (-x).exp() * chbevl(8.0 / x - 2.0, &K1_B) / x.sqrt()
}

#[cfg(test)]
mod tests {
    use super::{k0, k1};

    #[test]
    fn singularities_and_limits() {
        for k in [k0, k1] {
            assert_eq!(k(0.0), f64::INFINITY);
            assert_eq!(k(-0.0), f64::INFINITY);
            assert_eq!(k(f64::INFINITY).to_bits(), 0);
            assert_eq!(k(1e300).to_bits(), 0);
            assert!(k(-1.0).is_nan());
            assert!(k(f64::NEG_INFINITY).is_nan());
            assert!(k(f64::NAN).is_nan());
        }
    }

    #[test]
    fn cephes_split_and_large_argument() {
        // At x = 2 the logarithmic term vanishes exactly.
        assert_eq!(k0(2.0).to_bits(), 0x3fbd_2826_1aac_8d55);
        assert_eq!(k1(2.0).to_bits(), 0x3fc1_e720_0e1d_3483);
        assert!((k0(3.5) - 0.019_598_897_170_368_49).abs() < 1e-16);
        assert!((k1(3.5) - 0.022_239_392_925_923_83).abs() < 1e-16);
    }
}
