#![forbid(unsafe_code)]
//! PyRITE's machine-independent numeric core: the continuum energy-grid node
//! placement of `pyrite._continuum_grid`, ported bit for bit (ADR-0024).
//!
//! The continuum grid is part of case identity (`CONTINUUM_GRID_MODEL`
//! `refined-geometric-v3/...` and every result digest built on it), so the port
//! reproduces every node bit for bit. The Python module was written to avoid
//! libm on the identity path (`_exp_series`, `_deterministic_geometric_nodes`),
//! and those functions use only correctly rounded IEEE `+`, `-`, `*`, `/`, so
//! they are exact on every platform. The one place the Python module does call
//! a transcendental is `geometric_continuum_grid`'s `np.geomspace`, whose
//! `log10`/`pow` lower to the same platform libm calls as NumPy's float64
//! ufuncs on the same machine (verified: `np.log10`, `np.log`, `np.power(10, y)`
//! match the platform libm bit for bit on this build), so parity there is
//! same-machine, exactly as for the `pyrite-spectrum` kernels.
//!
//! Parity rules followed throughout:
//!
//! * every expression keeps the Python operation order and grouping, so
//!   nothing is reassociated, simplified or factored, and Rust never fuses a
//!   multiply and an add on its own (no `mul_add`, no fast-math);
//! * Python's `min`/`max` are *not* `f64::min`/`f64::max`: they return the first
//!   argument unless the second compares strictly smaller/greater, and do not
//!   propagate NaN, so they are ported as [`continuum_grid`] helpers `py_min2`;
//! * NumPy semantics are reproduced exactly where they are observable:
//!   `np.unique` (sort with NaN last, `-0.0` before `0.0`, then deduplicate
//!   equal-or-NaN neighbours), `np.searchsorted` (side `left`, NaN queries the
//!   array length), `np.isin` (`==` membership, so NaN never matches),
//!   `np.argsort(kind="stable")`, `np.diff`, boolean masks, `np.floor` + `int()`
//!   casts, and `np.geomspace`/`np.linspace`/`np.logspace` in
//!   [`continuum_grid::geomspace`];
//! * every module constant is pinned as a Rust constant with the exact float64
//!   bits Python holds, asserted by unit tests.

pub mod continuum_grid;
pub mod energy_grid;
pub mod peaks;

use core::fmt;

/// Input-validation error of a continuum-grid kernel; the `pyrite-py` binding
/// maps it to the Python exception the twin in `pyrite._continuum_grid` raises.
#[derive(Debug)]
pub enum GridError {
    /// `baseline` has fewer than two nodes.
    BaselineTooShort,
    /// `baseline` is not finite and strictly increasing.
    BaselineNotStrictlyIncreasing,
    /// `floor` is not finite.
    FloorNotFinite,
    /// `stop` is not finite or not above `floor`.
    StopNotAboveFloor {
        /// The resolved floor the message formats with Python's `{:.6g}`.
        floor: f64,
    },
    /// `int(num)` on NaN, as `geometric_continuum_grid` does.
    NumNaN,
    /// `int(num)` on an infinity, as `geometric_continuum_grid` does.
    NumInfinite,
    /// `num` is not an integer of at least 2.
    NumNotInteger,
    /// `num` does not fit the node allocation.
    NumTooLarge,
    /// `np.geomspace` would include zero.
    GeomspaceZero,
    /// `endpoint_eV` is not a finite positive energy.
    EndpointNotPositive,
    /// `log_step` is not a finite positive number.
    StepNotPositive,
    /// `endpoint * ratio` is not above the floor.
    EndpointBelowFloor {
        /// The endpoint the message formats with Python's `{:.6g}`.
        endpoint: f64,
        /// The floor the message formats with Python's `{:.6g}`.
        floor: f64,
    },
    /// `int(np.floor(...))` on NaN in `RefinementMark.nodes`.
    CountNaN,
    /// `int(np.floor(...))` on an infinity in `RefinementMark.nodes`.
    CountInfinite,
    /// The neighbourhood sample count of `RefinementMark.nodes` is too large.
    CountTooLarge,
    /// `min()` over an empty sequence in `RefinementMark.nodes`.
    MinEmptySequence,
}

impl GridError {
    /// The exception message of the binding.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::BaselineTooShort => {
                "baseline grid must be 1-D with at least two nodes".to_string()
            }
            Self::BaselineNotStrictlyIncreasing => {
                "baseline nodes must be finite and strictly increasing".to_string()
            }
            Self::FloorNotFinite => "floor_eV must be finite".to_string(),
            Self::StopNotAboveFloor { floor } => {
                format!(
                    "stop_eV must be finite and above the floor {} eV",
                    format_g(*floor, 6)
                )
            }
            Self::NumNaN => "cannot convert float NaN to integer".to_string(),
            Self::NumInfinite => "cannot convert float infinity to integer".to_string(),
            Self::NumNotInteger => "num must be an integer of at least 2".to_string(),
            Self::NumTooLarge => "num is too large to tabulate".to_string(),
            Self::GeomspaceZero => "Geometric sequence cannot include zero".to_string(),
            Self::EndpointNotPositive => "endpoint_eV must be a finite positive energy".to_string(),
            Self::StepNotPositive => "log_step must be a finite positive number".to_string(),
            Self::EndpointBelowFloor { endpoint, floor } => format!(
                "endpoint {} eV is not above the continuum floor {} eV",
                format_g(*endpoint, 6),
                format_g(*floor, 6)
            ),
            Self::CountNaN => "cannot convert float NaN to integer".to_string(),
            Self::CountInfinite => "cannot convert float infinity to integer".to_string(),
            Self::CountTooLarge => "refinement neighbourhood sample count is too large".to_string(),
            Self::MinEmptySequence => "min() arg is an empty sequence".to_string(),
        }
    }
}

impl fmt::Display for GridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for GridError {}

/// Python's `f"{x:.{precision}g}"`, used for the `ValueError` messages that
/// format a float with `{:.6g}` in `pyrite._continuum_grid`.
///
/// Rounds to `precision` significant digits (round-half-even, like Python's
/// float formatting), then picks scientific notation when the decimal exponent
/// is below -4 or at least `precision`, strips trailing zeros, and pads the
/// exponent to at least two digits.
#[must_use]
pub fn format_g(x: f64, precision: usize) -> String {
    let precision = precision.max(1);
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let scientific = format!("{:.*e}", precision - 1, x);
    let (mantissa, exponent) = match scientific.split_once('e') {
        Some(parts) => parts,
        None => (scientific.as_str(), "0"),
    };
    let exp: i32 = exponent.parse().unwrap_or(0);
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits_raw: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let trimmed = digits_raw.trim_end_matches('0');
    let digits: &str = if trimmed.is_empty() { "0" } else { trimmed };
    let mantissa = if digits.len() == 1 {
        digits.to_string()
    } else {
        format!("{}.{}", &digits[..1], &digits[1..])
    };
    if exp < -4 || exp >= precision as i32 {
        format!("{sign}{mantissa}e{exp:+03}")
    } else if exp >= 0 {
        let e = exp as usize;
        if e + 1 >= digits.len() {
            format!("{sign}{}{}", digits, "0".repeat(e + 1 - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..e + 1], &digits[e + 1..])
        }
    } else {
        format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_hold_the_python_bits() {
        // Pinned against `pyrite._continuum_grid` on NumPy 2.5.5.
        assert_eq!(
            continuum_grid::CONTINUUM_LOG_STEP.to_bits(),
            0x3f64_7ae1_47ae_147b
        );
        assert_eq!(
            continuum_grid::MERGE_FRACTION.to_bits(),
            0x3fd0_0000_0000_0000
        );
        assert_eq!(
            continuum_grid::CONTINUUM_RATIO.to_bits(),
            0x3ff0_0a40_b833_4610
        );
    }

    #[test]
    fn exp_series_matches_python_terms() {
        // (x, terms, Python `_exp_series(x, terms)` bits).
        let cases: [(f64, usize, u64); 9] = [
            (0.0025, 14, 0x3ff0_0a40_b833_4610),
            (0.0025, 1, 0x3ff0_0a3d_70a3_d70a),
            (0.0025, 0, 0x3ff0_0000_0000_0000),
            (-0.75, 20, 0x3fde_3b40_ebef_cd80),
            (1.0, 14, 0x4005_bf0a_8b14_503e),
            (2.5, 30, 0x4028_5d6f_d931_e0ba),
            (1e-8, 14, 0x3ff0_0000_02af_31dc),
            (-3.0, 5, 0xbfe4_cccc_cccc_cccc),
            (0.1, 100, 0x3ff1_aec7_b35a_00d2),
        ];
        for (x, terms, bits) in cases {
            assert_eq!(
                continuum_grid::exp_series(x, terms).to_bits(),
                bits,
                "exp_series({x}, {terms})"
            );
        }
    }

    #[test]
    fn format_g_matches_python_g_format() {
        // Python `f"{x:.6g}"` outputs.
        let cases: [(f64, &str); 12] = [
            (29000.0, "29000"),
            (250.0, "250"),
            (1e20, "1e+20"),
            (999999.5, "1e+06"),
            (0.00001, "1e-05"),
            (0.0001, "0.0001"),
            (1.5e-7, "1.5e-07"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.0, "0"),
            (-3.25, "-3.25"),
            (1e-300, "1e-300"),
        ];
        for (x, expected) in cases {
            assert_eq!(format_g(x, 6), expected, "format_g({x}, 6)");
        }
    }
}
