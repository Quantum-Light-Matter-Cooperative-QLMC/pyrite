//! Rayon thread pools for the parallel spectrum kernels.
//!
//! The pools live in the workspace crate `pyrite-parallel`, which holds the
//! one process-wide pool cache shared by every kernel crate; this module
//! re-exports it so the call sites read `parallel::for_each_mut` and friends.
//!
//! The Numba twins run their `prange` loops on `numba.get_num_threads()`
//! workers; the Rust ports run the same loops on a rayon pool of the same
//! size, so the routed call sites pass Numba's thread count through the
//! `threads` argument of every parallel binding.
//!
//! Pools are built once per size and cached for the process lifetime, never
//! one per call. With `threads <= 1` nothing runs on rayon's global pool:
//! the `for_each_*` helpers run inline and `run_parallel` uses a cached
//! single-worker pool.
//!
//! Every parallelized loop writes only disjoint output slices per iteration
//! and keeps every sum in per-iteration locals, so the results are
//! bit-identical to the sequential execution for any thread count.

pub use pyrite_parallel::{for_each_chunks_mut, for_each_mut, for_each3_mut, pool, run_parallel};
