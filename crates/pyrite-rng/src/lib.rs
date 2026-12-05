//! PyRITE's random streams, ported from `pyrite.montecarlo.transport`.
//!
//! * [`counter`]: counter-addressed SplitMix64 streams. A draw is a pure
//!   function of `(key, counter)`, so threads, blocks and devices reproduce
//!   each other's numbers bit for bit.
//! * [`seed_sequence`]: NumPy's `SeedSequence`, for the host-side child tree
//!   that roots the beam and bunch streams.
//! * [`pcg64`]: NumPy's PCG64 bit generator, seeded from a `SeedSequence`.
//! * [`philox`]: NumPy's Philox4x64-10 bit generator.
//!   The default `std` feature adds `generator` for NumPy-compatible
//!   uniform, standard-normal, bounded integer, and choice draws.
//!
//! [`lineage`] derives cascade daughter keys from a parent key.
//!
//! Every constant, salt and operation order here is part of the
//! reproducibility contract: changing one changes simulation output and needs a
//! `*_MODEL` marker bump. Disable the `std` feature to use the crate in
//! `no_std` code.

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
