//! Counter streams, cascade lineage and NumPy-compatible generators from
//! Ferrite 061da137324ce077e2d108e1075ac501777c3e58 (crates/pyrite-rng).
//!
//! * [`counter`]: counter-addressed SplitMix64 streams.
//! * [`lineage`]: cascade daughter keys from a parent key.
//! * [`seed_sequence`]: NumPy's `SeedSequence`.
//! * [`pcg64`] and [`philox`]: NumPy's PCG64 and Philox4x64-10 bit generators.
//! * `generator` (default `std` feature): NumPy `Generator` uniform,
//!   standard-normal, bounded-integer and choice draws.
//!
//! Every stream here is bit-exact with NumPy 2.5.5; constants and operation
//! order are part of the reproducibility contract.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod counter;
#[cfg(feature = "std")]
pub mod generator;
pub mod lineage;
pub mod pcg64;
pub mod philox;
pub mod seed_sequence;
