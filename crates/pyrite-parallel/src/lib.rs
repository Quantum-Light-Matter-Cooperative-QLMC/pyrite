//! The one process-wide cache of rayon thread pools shared by every PyRITE
//! kernel crate (`pyrite-quantum`, `pyrite-spectrum`, `pyrite-transport`).
//!
//! The Numba twins run their `prange` loops on `numba.get_num_threads()`
//! workers; the Rust ports run the same loops on a rayon pool of the same
//! size, so the routed call sites pass Numba's thread count through the
//! `threads` argument of every parallel binding.
//!
//! Pools are built once per size and cached for the process lifetime, never
//! one per call. With `threads <= 1` nothing runs on rayon's global pool
//! (which spans every core): the `for_each_*` helpers run inline on the
//! caller's thread with plain iterators, and [`run_parallel`] runs its closure
//! on a cached single-worker pool, so rayon parallel iterators inside it run
//! serially. A process-pool worker held to one thread stays at one.
//!
//! Every parallelized loop writes only disjoint output slices per iteration
//! and keeps every sum in per-iteration locals, so the results are
//! bit-identical to the sequential execution for any thread count.

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// The process-wide pool cache, keyed by worker count.
fn pools() -> &'static Mutex<HashMap<usize, Arc<ThreadPool>>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    POOLS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The shared rayon pool with `threads` workers, built on first use and
/// reused afterwards; `Ok(None)` when `threads <= 1` (the caller runs
/// inline) and `Err` when the pool cannot be built (the caller decides its
/// own fallback).
pub fn pool_built(threads: usize) -> Result<Option<Arc<ThreadPool>>, rayon::ThreadPoolBuildError> {
    if threads <= 1 {
        return Ok(None);
    }
    let mut pools = pools()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = pools.get(&threads) {
        return Ok(Some(Arc::clone(pool)));
    }
    let built = ThreadPoolBuilder::new().num_threads(threads).build()?;
    let pool = Arc::new(built);
    pools.insert(threads, Arc::clone(&pool));
    Ok(Some(pool))
}

/// The shared rayon pool with `threads` workers, built on first use and
/// reused afterwards; `None` when `threads <= 1` (the caller runs inline) or
/// when the pool cannot be built (the caller also runs inline).
#[must_use]
pub fn pool(threads: usize) -> Option<Arc<ThreadPool>> {
    pool_built(threads).ok().flatten()
}

/// The cached single-worker pool [`run_parallel`] uses at `threads <= 1` (or
/// when a larger pool cannot be built); `None` only if even that pool cannot
/// be built.
fn serial_pool() -> Option<&'static ThreadPool> {
    static SERIAL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    SERIAL
        .get_or_init(|| ThreadPoolBuilder::new().num_threads(1).build().ok())
        .as_ref()
}

/// Run `f` with `threads` rayon workers: on the shared pool of that size via
/// `ThreadPool::install` when `threads > 1`, else on the cached single-worker
/// pool, so a rayon parallel iterator inside `f` runs serially and never on
/// rayon's global pool. Only if no pool can be built does `f` run inline.
pub fn run_parallel<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    match pool(threads) {
        Some(pool) => pool.install(f),
        None => match serial_pool() {
            Some(serial) => serial.install(f),
            None => f(),
        },
    }
}

/// Call `body(i, slot)` for every `out[i]`, inline when `threads <= 1` and on
/// the shared pool of `threads` workers otherwise.
///
/// The inline branch deliberately uses plain iterators: a `par_iter_mut`
/// outside a pool would run on rayon's global pool even at `threads == 1`.
/// `body` must only touch its own `slot` (plus shared read-only inputs), so
/// the parallel result is bit-identical to the inline one.
pub fn for_each_mut<T: Send>(
    threads: usize,
    out: &mut [T],
    body: impl Fn(usize, &mut T) + Sync + Send,
) {
    if threads > 1 {
        run_parallel(threads, || {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(i, slot)| body(i, slot));
        });
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            body(i, slot);
        }
    }
}

/// Call `body(i, chunk)` for every `out.chunks_mut(chunk)` slab `i`, inline
/// when `threads <= 1` and on the shared pool otherwise. A zero `chunk` is a
/// no-op (`chunks_mut(0)` would panic).
pub fn for_each_chunks_mut<T: Send>(
    threads: usize,
    out: &mut [T],
    chunk: usize,
    body: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    if chunk == 0 {
        return;
    }
    if threads > 1 {
        run_parallel(threads, || {
            out.par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(i, slab)| body(i, slab));
        });
    } else {
        for (i, slab) in out.chunks_mut(chunk).enumerate() {
            body(i, slab);
        }
    }
}

/// Call `body(i, a[i], b[i], c[i])` for the three equal-length slices, inline
/// when `threads <= 1` and on the shared pool otherwise.
pub fn for_each3_mut<T: Send>(
    threads: usize,
    a: &mut [T],
    b: &mut [T],
    c: &mut [T],
    body: impl Fn(usize, &mut T, &mut T, &mut T) + Sync + Send,
) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(b.len(), c.len());
    if threads > 1 {
        run_parallel(threads, || {
            a.par_iter_mut()
                .zip(b.par_iter_mut())
                .zip(c.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((x, y), z))| body(i, x, y, z));
        });
    } else {
        for (i, ((x, y), z)) in a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()).enumerate() {
            body(i, x, y, z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn pool_is_cached_per_size() {
        let first = pool(3).expect("a 3-worker pool");
        let second = pool(3).expect("the cached 3-worker pool");
        assert!(Arc::ptr_eq(&first, &second));
        assert!(pool(1).is_none());
        assert!(pool(0).is_none());
        assert!(pool(4).is_some());
        // `pool_built` distinguishes the inline case from a build failure.
        assert!(pool_built(1).unwrap().is_none());
        assert!(pool_built(5).unwrap().is_some());
    }

    #[test]
    fn run_parallel_runs_serially_for_one_thread() {
        let counter = AtomicUsize::new(0);
        let value = run_parallel(1, || {
            counter.fetch_add(1, Ordering::Relaxed);
            41 + 1
        });
        assert_eq!(value, 42);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        // A pool size runs the closure and returns its value.
        assert_eq!(run_parallel(4, || 7), 7);
        // A rayon parallel iterator inside the one-thread path sees a single
        // worker, never rayon's global pool.
        for threads in [0, 1] {
            let workers: std::collections::HashSet<Option<usize>> = run_parallel(threads, || {
                assert_eq!(rayon::current_num_threads(), 1);
                (0..4096)
                    .into_par_iter()
                    .map(|_| rayon::current_thread_index())
                    .collect()
            });
            assert_eq!(workers.len(), 1);
        }
        assert_eq!(run_parallel(3, rayon::current_num_threads), 3);
    }

    #[test]
    fn one_thread_path_runs_on_the_caller_thread() {
        // Inside the item closure of the `threads == 1` path no rayon worker
        // is involved: `rayon::current_thread_index()` is `None` on a
        // non-pool thread.
        let seen = AtomicUsize::new(0);
        let mut out = vec![0.0; 64];
        for_each_mut(1, &mut out, |i, slot| {
            assert_eq!(rayon::current_thread_index(), None);
            seen.fetch_add(1, Ordering::Relaxed);
            *slot = i as f64;
        });
        assert_eq!(seen.load(Ordering::Relaxed), 64);
        for_each_chunks_mut(1, &mut out, 8, |_, slab| {
            assert_eq!(rayon::current_thread_index(), None);
            for slot in slab.iter_mut() {
                *slot += 1.0;
            }
        });
        let (mut a, mut b, mut c) = (vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]);
        for_each3_mut(1, &mut a, &mut b, &mut c, |i, x, y, z| {
            assert_eq!(rayon::current_thread_index(), None);
            *x = i as f64;
            *y = i as f64;
            *z = i as f64;
        });
        assert_eq!(a, b);
    }

    #[test]
    fn multi_thread_path_runs_inside_the_cached_pool() {
        // At `threads > 1` the item closure runs inside the shared pool:
        // `rayon::current_thread_index()` is `Some(..)` on every call, and
        // the pool of that size is the cached one.
        let cached = pool(3).expect("a 3-worker pool");
        let mut out = vec![0.0; 512];
        for_each_mut(3, &mut out, |i, slot| {
            assert!(rayon::current_thread_index().is_some());
            *slot = i as f64 * 2.0;
        });
        assert_eq!(out[7], 14.0);
        // The same cached pool serves a later call of the same size.
        assert!(Arc::ptr_eq(&pool(3).unwrap(), &cached));
        let mut chunks = vec![0.0; 100];
        for_each_chunks_mut(3, &mut chunks, 10, |_, slab| {
            assert!(rayon::current_thread_index().is_some());
            for slot in slab.iter_mut() {
                *slot += 1.0;
            }
        });
        assert!(chunks.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn for_each_helpers_are_thread_count_invariant() {
        let mut reference: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
        for threads in [1usize, 2, 7] {
            let (mut x, mut y, mut z) = (vec![0.0; 37], vec![0.0; 37], vec![0.0; 37]);
            for_each3_mut(threads, &mut x, &mut y, &mut z, |i, a, b, c| {
                *a = i as f64 * 0.5;
                *b = i as f64 - 1.0;
                *c = 2.0 * i as f64 + 0.25;
            });
            match &reference {
                None => reference = Some((x, y, z)),
                Some((rx, ry, rz)) => {
                    assert_eq!(&x, rx);
                    assert_eq!(&y, ry);
                    assert_eq!(&z, rz);
                }
            }
        }
        // Chunk helper: slabs of 5 over 23 elements (ragged last slab).
        let mut out = vec![0.0; 23];
        for_each_chunks_mut(5, &mut out, 5, |i, slab| {
            for slot in slab.iter_mut() {
                *slot = i as f64 + 0.5;
            }
        });
        for_each_chunks_mut(3, &mut out, 5, |i, slab| {
            for slot in slab.iter_mut() {
                *slot += i as f64;
            }
        });
        let mut seq = vec![0.0; 23];
        for_each_chunks_mut(1, &mut seq, 5, |i, slab| {
            for slot in slab.iter_mut() {
                *slot = i as f64 + 0.5;
            }
        });
        for_each_chunks_mut(1, &mut seq, 5, |i, slab| {
            for slot in slab.iter_mut() {
                *slot += i as f64;
            }
        });
        assert_eq!(out, seq);
        // Zero chunk size is a no-op, not a panic.
        let mut empty: Vec<f64> = Vec::new();
        for_each_chunks_mut(4, &mut empty, 0, |_, _| panic!("never called"));
        let mut buf = [0.0; 4];
        for_each_mut(4, &mut buf, |i, slot| *slot = i as f64);
        assert_eq!(buf, [0.0, 1.0, 2.0, 3.0]);
    }
}
