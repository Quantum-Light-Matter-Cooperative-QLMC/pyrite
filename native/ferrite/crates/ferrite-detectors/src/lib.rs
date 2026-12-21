#![forbid(unsafe_code)]
//! CPU detector numerics adapted from Ferrite's `pyrite-detectors` crate.
//!
//! Source: 56dc57a7607bb6fc78db136081ed79a12fab8113. The kernels preserve
//! the portable arithmetic and allocation strategies of PyRITE's existing
//! qualification ports.

pub mod gaussian;
pub mod graded;
pub mod si_sensor;
pub mod tabulated;
pub mod timepix;
