//! PyRITE's random streams, ported from `pyrite.montecarlo.transport`.
//!
//! Two mechanisms, as `docs/computation/random-streams.md` describes:
//!
//! * [`counter`]: counter-addressed SplitMix64 streams. A draw is a pure
//!   function of `(key, counter)`, so threads, blocks and devices reproduce
//!   each other's numbers bit for bit.
//! * [`seed_sequence`]: NumPy's `SeedSequence`, for the host-side child tree
//!   that roots the beam and bunch streams.
//!
//! [`lineage`] derives cascade daughter keys from a parent key.
//!
//! Every constant, salt and operation order here is part of the
//! reproducibility contract: changing one changes simulation output and needs a
//! `*_MODEL` marker bump. The crate is `no_std` so that device code can share
//! it.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod counter;
pub mod lineage;
pub mod seed_sequence;
