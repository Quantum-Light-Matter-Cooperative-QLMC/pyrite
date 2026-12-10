//! SciPy special functions from Ferrite
//! 21c7cced2f58978ae3889a20cd4e023a3cb9874c (crates/pyrite-special).
//!
//! The archive calibrated each multiply-add against the installed SciPy. Here
//! every expression is evaluated as written, without fused multiply-adds, and
//! callers hold the results to per-function ULP budgets against SciPy.

#![forbid(unsafe_code)]

pub mod cephes;
