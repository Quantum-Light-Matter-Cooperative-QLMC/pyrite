#![forbid(unsafe_code)]
//! PyRITE's EDS detector-response numerics, ported bit for bit from
//! `pyrite.detectors.response` (and the array-numeric parts of
//! `pyrite.detectors._si_sensor` and `pyrite.detectors._tabulated`), ADR-0024.
//!
//! Parity rules followed throughout:
//!
//! * every expression keeps the Python operation order and grouping, so
//!   nothing is reassociated, simplified or factored, and Rust never fuses a
//!   multiply and an add on its own (no `mul_add`, no fast-math) -- except
//!   where the installed NumPy/SciPy/OpenBLAS build demonstrably fuses, which
//!   is called out per site and was verified on macOS arm64 only (the
//!   conda-forge NumPy 2.5.5 / SciPy 1.18.1 / OpenBLAS builds locked in
//!   `pixi.lock` on Apple Silicon):
//!   * `np.exp`, `np.log`, `np.sqrt` on float64 lower to the platform libm,
//!     so Rust's `f64::exp`/`ln`/`sqrt` match bit for bit on this build;
//!   * array `a ** 2` in NumPy is `a * a` (a scalar `x ** 2` is libm `pow`),
//!     so array squares are plain multiplies here;
//!   * `np.sum`/`arr.sum()` on a contiguous float64 array is NumPy's scalar
//!     pairwise summation ([`response::pairwise_sum`]);
//!   * `scipy.ndimage.gaussian_filter1d(..., mode="constant", cval=0.0)` runs
//!     SciPy's `NI_Correlate1D` symmetric-kernel path, reproduced in
//!     [`response::correlate1d_constant`]: the center tap is a plain multiply,
//!     the scalar pair loop contracts `(left + right) * w` into an FMA, and
//!     the 8-pair vector loop uses plain adds/multiplies (disassembled from
//!     `_nd_image.cpython-313-darwin.so`, verified empirically on many inputs);
//!   * `scipy.special.ndtr` is the xsf Cephes port already verified bit for
//!     bit in `pyrite-special` (`pyrite_special::cephes::ndtr`);
//!   * `flattened @ kernel.T` on the nonuniform path is OpenBLAS: a single
//!     row is a `dgemv` 8-lane FMA tree ([`response::gemv_accumulate`]), and a
//!     multi-row matrix up to 512 columns is a sequential FMA chain
//!     ([`response::matmul_transposed`]);
//!   * `np.interp`'s compiled interior loop is FMA-contracted
//!     ([`tabulated::np_interp`]);
//! * Python's `min`/`max` are *not* `f64::min`/`f64::max`: they return the
//!   first argument unless the second compares strictly greater, and do not
//!   propagate NaN, so they are ported as [`py_max2`];
//! * NumPy semantics reproduced where observable: `np.nan_to_num`,
//!   `np.clip(x, 0.0, None)` (= `np.maximum(x, 0.0)`), `np.median`,
//!   `np.ptp`, `np.spacing`, `np.diff`;
//! * every module constant is pinned as a Rust constant with the exact
//!   float64 bits Python holds, asserted by unit tests.
//!
//! The Henke attenuation coefficients that `detector_efficiency` gets from
//! `_mu_total_inv_ang` stay in Python (they need the pinned EPDL dataset), so
//! [`response::detector_efficiency`] takes the per-element `mu` arrays as
//! inputs. The BLAS packed-`dgemm` regime (more than one spectrum row on a
//! nonuniform grid with more than 512 nodes) is *not* reproduced; the
//! binding refuses it with an error instead of returning wrong bits.

pub mod response;
pub mod si_sensor;
pub mod tabulated;

use core::fmt;

/// Python's `max(a, b)`: `b` only when strictly greater, NaN not propagated
/// (the first argument wins ties and NaN comparisons).
#[must_use]
pub fn py_max2(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Input-validation and regime errors of the detector kernels; the `pyrite-py`
/// binding maps them to the Python exception the twin raises.
#[derive(Debug)]
pub enum DetectorError {
    /// `node_bin_edges_and_widths` on a grid that is not 1-D with at least
    /// two nodes.
    GridNot1DOrShort,
    /// `node_bin_edges_and_widths` on non-finite or non-increasing nodes.
    GridNotFiniteIncreasing,
    /// `E[1]` on a grid shorter than two nodes, as `convolve_detector` does.
    GridIndexOutOfBounds {
        /// The grid length Python's `IndexError` message formats.
        size: usize,
    },
    /// `int()` on NaN in `gaussian_filter1d`'s radius.
    RadiusNaN,
    /// `int()` on an infinity in `gaussian_filter1d`'s radius.
    RadiusInfinite,
    /// Negative radius in `gaussian_filter1d`.
    RadiusNegative,
    /// Kernel longer than the port allocates.
    KernelTooLarge,
    /// `spec`'s last dimension differs from the energy grid.
    SpecShapeMismatch {
        /// The last dimension of `spec`.
        spec_last: usize,
        /// The energy-grid node count.
        grid: usize,
    },
    /// `detected_per_s` length differs from the energy grid.
    DensityShapeMismatch {
        /// The density length.
        density: usize,
        /// The energy-grid node count.
        grid: usize,
    },
    /// The unported BLAS packed-`dgemm` regime: several spectrum rows on a
    /// nonuniform grid wider than 512 nodes.
    NonuniformMatrixTooLarge {
        /// The spectrum row count.
        rows: usize,
        /// The grid node count.
        nodes: usize,
    },
}

impl DetectorError {
    /// The exception message of the binding.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::GridNot1DOrShort => "energy grid must be 1-D with at least two nodes".to_string(),
            Self::GridNotFiniteIncreasing => {
                "energy-grid nodes must be finite and strictly increasing".to_string()
            }
            Self::GridIndexOutOfBounds { size } => {
                format!("index 1 is out of bounds for axis 0 with size {size}")
            }
            Self::RadiusNaN => "cannot convert float NaN to integer".to_string(),
            Self::RadiusInfinite => "cannot convert float infinity to integer".to_string(),
            Self::RadiusNegative => "Radius must be a nonnegative integer.".to_string(),
            Self::KernelTooLarge => "Gaussian kernel radius is too large to allocate".to_string(),
            Self::SpecShapeMismatch { spec_last, grid } => {
                format!("spec last dimension {spec_last} != energy grid size {grid}")
            }
            Self::DensityShapeMismatch { density, grid } => {
                format!("detected density shape ({density},) != energy grid ({grid},)")
            }
            Self::NonuniformMatrixTooLarge { rows, nodes } => format!(
                "nonuniform convolution of {rows} spectra on {nodes} nodes exceeds the \
                 ported BLAS regime (rows > 1 and nodes > 512)"
            ),
        }
    }
}

impl fmt::Display for DetectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for DetectorError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn constants_hold_the_python_bits() {
        // Pinned against `pyrite.detectors.response` / `pyrite._grid_semantics`
        // / `pyrite.detectors._si_sensor` on NumPy 2.5.5 (probed values).
        assert_eq!(response::SIGMA_DENOM.to_bits(), 0x4002_d6ab_e44a_fc43);
        assert_eq!((2.0 * PI).sqrt().to_bits(), 0x4004_0d93_1ff6_2705);
        assert_eq!(response::TRUNCATE.to_bits(), 0x4010_0000_0000_0000);
        assert_eq!(response::RADIUS_HALF.to_bits(), 0x3fe0_0000_0000_0000);
        assert_eq!(response::NM_TO_ANGSTROM.to_bits(), 0x4024_0000_0000_0000);
        assert_eq!(
            response::DEFAULT_UNIFORM_RTOL.to_bits(),
            0x3e11_2e0b_e826_d695
        );
        assert_eq!(
            response::REPRESENTATION_ULPS.to_bits(),
            0x4030_0000_0000_0000
        );
        assert_eq!(response::COUNT_C, 22.0);
        assert_eq!(response::COUNT_H, 10.0);
        assert_eq!(response::COUNT_N, 2.0);
        assert_eq!(response::COUNT_O, 5.0);
        assert_eq!(si_sensor::W_EHP_EV.to_bits(), 0x400d_3333_3333_3333);
        assert_eq!(si_sensor::FANO_SI.to_bits(), 0x3fbd_70a3_d70a_3d71);
        assert_eq!(si_sensor::SI_DENSITY_G_CM3.to_bits(), 0x4002_a1ca_c083_126f);
        assert_eq!(si_sensor::SI_A.to_bits(), 0x403c_15c2_8f5c_28f6);
        assert_eq!(si_sensor::N_A_1E_24.to_bits(), 0x3fe3_4556_7433_8c27);
        assert_eq!(si_sensor::SI_N_PER_ANG3.to_bits(), 0x3fa9_91b2_65bb_0762);
    }

    #[test]
    fn sigma_denominator_matches_numpy_expression() {
        // `2.0 * np.sqrt(2.0 * np.log(2.0))` = 0x4002d6abe44afc43 and
        // `200.0 / that` = 0x40553ba8d66c6c11 on this build.
        assert_eq!(response::SIGMA_DENOM, 2.0 * (2.0 * 2.0f64.ln()).sqrt());
        assert_eq!(
            response::sigma_from_fwhm(200.0).to_bits(),
            0x4055_3ba8_d66c_6c11
        );
    }

    #[test]
    fn pairwise_sum_matches_numpy_blocks() {
        // NumPy's scalar pairwise_sum: n < 8 sequential, n <= 128 eight
        // accumulators combined as a fixed tree, else split at a multiple
        // of 8. Spot-check the block boundaries.
        let a: Vec<f64> = (0..300).map(|i| (i as f64 * 0.37).sin() * 1e3).collect();
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 255, 256, 300] {
            let slice = &a[..n];
            // Reference: the documented recursion evaluated independently.
            fn reference(b: &[f64]) -> f64 {
                let n = b.len();
                if n < 8 {
                    let mut r = 0.0;
                    for &x in b {
                        r += x;
                    }
                    r
                } else if n <= 128 {
                    let mut r = [0.0; 8];
                    r.copy_from_slice(&b[..8]);
                    let mut i = 8;
                    while i < n - (n % 8) {
                        for j in 0..8 {
                            r[j] += b[i + j];
                        }
                        i += 8;
                    }
                    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                    while i < n {
                        res += b[i];
                        i += 1;
                    }
                    res
                } else {
                    let mut n2 = n / 2;
                    n2 -= n2 % 8;
                    reference(&b[..n2]) + reference(&b[n2..])
                }
            }
            assert_eq!(
                response::pairwise_sum(slice).to_bits(),
                reference(slice).to_bits()
            );
        }
    }
}
