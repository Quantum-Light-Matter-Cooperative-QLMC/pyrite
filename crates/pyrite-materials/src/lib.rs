//! Crystallography kernels from `pyrite.materials.crystal` and
//! `pyrite.materials._structure_factors`.
//!
//! CIF parsing, catalog records and atomic form-factor tables are decoded by
//! Python. The kernels preserve the reference operation order, including the
//! fusion measured with NumPy 2.5.5 and OpenBLAS 0.3.34 on macOS arm64.
//! BLAS and libm implementations can differ across platforms.

#![forbid(unsafe_code)]

pub mod attenuation;
pub mod chantler;
pub mod crystal;
pub mod photon;
pub mod spline;
pub mod thermal;

/// Input-validation error for the `materials.crystal` and
/// `materials._structure_factors` kernels.
#[derive(Debug)]
pub enum MaterialsError {
    /// Positions and per-atom form factors must correspond one to one.
    FormFactorLength,
    /// Decoded bonding-charge keys and corrections must correspond one to one.
    BondingTableLength,
    /// A decoded measured reflection needs at least one basis atom.
    EmptyBasis,
    /// The correction lookup cannot convert a NaN index to an integer.
    NanMillerIndex,
    /// The correction lookup cannot convert an infinite index to an integer.
    InfiniteMillerIndex,
}

impl MaterialsError {
    /// Python exception message for invalid numerical inputs to these kernels.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::FormFactorLength => "positions and form factors must have the same atom count",
            Self::BondingTableLength => "bonding keys and corrections must have the same length",
            Self::EmptyBasis => "a measured reflection requires a nonempty basis",
            Self::NanMillerIndex => "cannot convert float NaN to integer",
            Self::InfiniteMillerIndex => "cannot convert float infinity to integer",
        }
    }
}

impl core::fmt::Display for MaterialsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for MaterialsError {}
