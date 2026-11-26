//! Electron transport kernels ported from `pyrite.montecarlo.transport`.
//!
//! P0 spike scope (ADR-0024): collision stopping powers and the Urban
//! energy-loss straggling sampler, each bit-exact against its Numba kernel on
//! the same machine.
//!
//! Parity rules followed throughout:
//!
//! * every expression keeps the Python operation order, so nothing is
//!   reassociated, and Rust never fuses a multiply and an add on its own;
//! * `f64::ln`, `f64::exp` and `f64::ceil` lower to the same LLVM intrinsics as
//!   Numba's `np.log`, `np.exp` and `np.ceil`, and so to the same platform
//!   libm calls. That makes the results machine-dependent, exactly as the
//!   Numba results are.

#![forbid(unsafe_code)]

pub mod stopping;
pub mod straggling;
