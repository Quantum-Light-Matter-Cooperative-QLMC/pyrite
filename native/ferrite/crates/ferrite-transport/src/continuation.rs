//! Host run/byte copies of staged continuation rounds
//! (`montecarlo/transport/_continuation_join.py`).
//! Source: Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//!
//! Pure data movement: the same bytes land in the same positions as the Numba
//! twins, so results are bitwise unchanged. Every out-of-range run is reported
//! as `None` instead of panicking; the Python binding raises `ValueError`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

// The archived parallel helper cached one pool per worker budget. These
// copies are the only clients of Rayon here, so keep the cache local.
fn pool(threads: usize) -> Option<Arc<ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS.get_or_init(Mutex::default).lock().ok()?;
    if let Some(pool) = pools.get(&threads) {
        return Some(Arc::clone(pool));
    }
    let pool = Arc::new(ThreadPoolBuilder::new().num_threads(threads).build().ok()?);
    pools.insert(threads, Arc::clone(&pool));
    Some(pool)
}

/// `dst[dst_start[r] : dst_start[r] + length[r]] = src[src_start[r] : src_start[r] + length[r]]`
/// for every run `r` with offsets and lengths in units of `row_bytes`.
/// Returns `None` when a
/// run falls outside `dst` or `src` (negative start or length, or an end past
/// the array), tables have unequal lengths, or the worker pool fails to
/// start. One thread runs inline. Overlapping runs retain serial write order.
#[must_use]
pub fn copy_runs(
    dst: &mut [u8],
    src: &[u8],
    dst_start: &[i64],
    src_start: &[i64],
    length: &[i64],
    row_bytes: usize,
    threads: usize,
) -> Option<()> {
    if dst_start.len() != src_start.len()
        || dst_start.len() != length.len()
        || row_bytes == 0
        || threads == 0
    {
        return None;
    }
    let mut runs = Vec::with_capacity(length.len());
    for ((&d, &s), &n) in dst_start.iter().zip(src_start).zip(length) {
        let d = usize::try_from(d).ok()?.checked_mul(row_bytes)?;
        let s = usize::try_from(s).ok()?.checked_mul(row_bytes)?;
        let n = usize::try_from(n).ok()?.checked_mul(row_bytes)?;
        let end = d.checked_add(n)?;
        let source = src.get(s..s.checked_add(n)?)?;
        dst.get(d..end)?;
        if n != 0 {
            runs.push((d, end, source));
        }
    }
    if threads == 1 || runs.len() < 2 {
        for (start, end, source) in runs {
            dst[start..end].copy_from_slice(source);
        }
        return Some(());
    }
    // Keep original order available for callers whose runs overlap.
    let mut order: Vec<_> = (0..runs.len()).collect();
    order.sort_unstable_by_key(|&i| runs[i].0);
    if order.windows(2).any(|p| runs[p[0]].1 > runs[p[1]].0) {
        for (start, end, source) in runs {
            dst[start..end].copy_from_slice(source);
        }
        return Some(());
    }
    let mut remaining = dst;
    let mut offset = 0;
    let mut copies = Vec::with_capacity(order.len());
    for i in order {
        let (start, end, source) = runs[i];
        let (prefix, tail) = remaining.split_at_mut(end - offset);
        remaining = tail;
        copies.push((&mut prefix[start - offset..], source));
        offset = end;
    }
    pool(threads)?.install(|| {
        copies
            .into_par_iter()
            .for_each(|(target, source)| target.copy_from_slice(source));
    });
    Some(())
}

/// `dst[:] = src` for two flat byte arrays of equal size
/// (`_continuation_join._copy_bytes`). One thread runs inline; otherwise
/// workers copy disjoint 1 MiB blocks. Returns `None` on a size mismatch or
/// worker pool failure.
#[must_use]
pub fn copy_bytes(dst: &mut [u8], src: &[u8], threads: usize) -> Option<()> {
    const BLOCK: usize = 1 << 20;
    if dst.len() != src.len() || threads == 0 {
        return None;
    }
    if threads == 1 || dst.len() <= BLOCK {
        dst.copy_from_slice(src);
    } else {
        pool(threads)?.install(|| {
            dst.par_chunks_mut(BLOCK)
                .zip(src.par_chunks(BLOCK))
                .for_each(|(target, source)| target.copy_from_slice(source));
        });
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_runs_places_each_run() {
        let mut dst = [0_u8; 10];
        let src = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let ok = copy_runs(&mut dst, &src, &[0, 5, 8], &[0, 4, 10], &[3, 3, 2], 1, 2);
        assert_eq!(ok, Some(()));
        assert_eq!(dst, [1, 2, 3, 0, 0, 5, 6, 7, 11, 12]);
    }

    #[test]
    fn copy_runs_accepts_zero_length_runs() {
        let mut dst = [9_u8; 2];
        let src = [1_u8; 2];
        let ok = copy_runs(&mut dst, &src, &[1, 0], &[0, 0], &[0, 0], 1, 2);
        assert_eq!(ok, Some(()));
        assert_eq!(dst, [9, 9]);
    }

    #[test]
    fn copy_runs_rejects_out_of_range_runs() {
        let mut dst = [0_u8; 4];
        let src = [1_u8; 4];
        // End past dst.
        assert_eq!(copy_runs(&mut dst, &src, &[3], &[0], &[2], 1, 2), None);
        // End past src.
        assert_eq!(copy_runs(&mut dst, &src, &[0], &[3], &[2], 1, 2), None);
        // Negative start or length.
        assert_eq!(copy_runs(&mut dst, &src, &[-1], &[0], &[1], 1, 2), None);
        assert_eq!(copy_runs(&mut dst, &src, &[0], &[-1], &[1], 1, 2), None);
        assert_eq!(copy_runs(&mut dst, &src, &[0], &[0], &[-1], 1, 2), None);
        // Overflowing end.
        assert_eq!(
            copy_runs(&mut dst, &src, &[0], &[0], &[i64::MAX], 1, 2),
            None
        );
    }

    #[test]
    fn copy_bytes_requires_equal_sizes() {
        let mut dst = [0_u8; 3];
        assert_eq!(copy_bytes(&mut dst, &[7, 8, 9], 2), Some(()));
        assert_eq!(dst, [7, 8, 9]);
        assert_eq!(copy_bytes(&mut dst, &[1, 2], 2), None);
        assert_eq!(dst, [7, 8, 9]);
    }
}
