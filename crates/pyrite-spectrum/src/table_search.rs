//! An exact, accelerated `np.searchsorted(grid, x, side="left")` over one
//! ascending table, for the CXR kernels that search the line-table mesh once
//! or more per pair (`line_interp::line_bracket`, `line_interp::interp_index`
//! and the in-medium root of `cxr_block`).
//!
//! The line-table mesh has thousands of nodes (a 1 eV mesh near absorption
//! edges, a 0.1 % geometric mesh elsewhere), so a binary search spends about
//! thirteen unpredictable branches per query, which dominated the in-medium
//! root. The index here buckets queries by the top bits of their IEEE-754
//! pattern: for positive finite `x` the bit pattern grows with `x`, so
//! `x.to_bits() >> shift` is a monotone, roughly logarithmic bucket key,
//! computed without rounding. Each bucket stores the lower bound of its
//! smallest member, which brackets the lower bound of every query in the
//! bucket; a query then counts the few nodes inside its bracket. The answer
//! is the lower bound itself, the count of nodes strictly below `x`, so it
//! equals the binary search's for every query: no tolerance and no platform
//! dependence.
//!
//! Tables the index cannot bracket (a non-positive first node, a non-finite
//! last node, nodes out of order or NaN), short tables and small workloads
//! keep the plain binary search, unchanged.

/// Bucket keys keep at most this many mantissa bits: `2^20` buckets per
/// octave before the node budget coarsens them.
const MAX_MANTISSA_BITS: u32 = 20;
/// Buckets holding at most this many nodes are counted without branches.
const LINEAR_COUNT: usize = 16;
/// Tables shorter than this keep the binary search (a few levels at most).
const MIN_NODES: usize = 32;

/// `np.searchsorted(grid, x, side="left")` by the plain binary search: the
/// count of nodes strictly below `x`, with NaN sorted to the end. This is the
/// reference the bucket index reproduces, and the search for tables it does
/// not take.
#[inline]
#[must_use]
pub(crate) fn plain_lower_bound(grid: &[f64], x: f64) -> usize {
    if x.is_nan() {
        return grid.len();
    }
    let (mut lo, mut hi) = (0usize, grid.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if grid[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The bucket index of one ascending table with a positive first node.
#[derive(Debug)]
struct Buckets {
    /// `starts[k]`: the count of nodes strictly below the smallest positive
    /// float whose key is `key_lo + k`; the last entry is the node count.
    starts: Vec<u32>,
    /// The key of the first node.
    key_lo: u64,
    /// The right shift that turns a bit pattern into a key.
    shift: u32,
}

impl Buckets {
    /// The index of `grid`, or `None` when the table cannot be bracketed.
    fn new(grid: &[f64]) -> Option<Self> {
        let n = grid.len();
        let (first, last) = (*grid.first()?, *grid.last()?);
        // A NaN first node fails `first > 0.0` like a non-positive one.
        if first.is_nan() || first <= 0.0 || !last.is_finite() || u32::try_from(n).is_err() {
            return None;
        }
        // Ascending (non-decreasing); a NaN node fails the comparison too.
        if !grid.windows(2).all(|w| w[0] <= w[1]) {
            return None;
        }
        // The finest keys whose bucket count stays within the node budget.
        let budget = (n as u64).max(64);
        let mut shift = 52 - MAX_MANTISSA_BITS;
        while shift < 63 && (last.to_bits() >> shift) - (first.to_bits() >> shift) + 1 > budget {
            shift += 1;
        }
        let key_lo = first.to_bits() >> shift;
        let count = usize::try_from((last.to_bits() >> shift) - key_lo + 1).ok()?;
        let mut starts = Vec::with_capacity(count + 1);
        let mut p = 0usize;
        for k in 0..count {
            // The smallest positive float with key `key_lo + k`; the first
            // edge is at or below `first`, so `starts[0] == 0`.
            let edge = f64::from_bits((key_lo + k as u64) << shift);
            while p < n && grid[p] < edge {
                p += 1;
            }
            starts.push(u32::try_from(p).ok()?);
        }
        starts.push(u32::try_from(n).ok()?);
        Some(Self {
            starts,
            key_lo,
            shift,
        })
    }

    /// The lower bound of `x` in `grid`, the table this index was built from.
    #[inline]
    fn lower_bound(&self, grid: &[f64], x: f64) -> usize {
        let n = grid.len();
        if x.is_nan() {
            return n;
        }
        if x <= grid[0] {
            return 0;
        }
        if x > grid[n - 1] {
            return n;
        }
        // `grid[0] < x <= grid[n - 1]`, so `x` is positive and finite and its
        // key lies between the first and the last node's. Every node below
        // `starts[k]` is below the bucket's smallest member and so below `x`;
        // every node from `starts[k + 1]` on is at or above the next bucket's
        // smallest member and so above `x`.
        let k = usize::try_from((x.to_bits() >> self.shift) - self.key_lo).unwrap_or(0);
        let lo = self.starts[k] as usize;
        let hi = self.starts[k + 1] as usize;
        let nodes = &grid[lo..hi];
        lo + if nodes.len() <= LINEAR_COUNT {
            nodes.iter().map(|&g| usize::from(g < x)).sum::<usize>()
        } else {
            nodes.partition_point(|&g| g < x)
        }
    }
}

/// `np.searchsorted(grid, x, side="left")` over one ascending table, through
/// the bucket index when the table and the workload admit one.
#[derive(Debug)]
pub(crate) struct TableSearch<'a> {
    grid: &'a [f64],
    buckets: Option<Buckets>,
}

impl<'a> TableSearch<'a> {
    /// The search of `grid` for about `queries` lookups. The index costs about
    /// two passes over the table, so it is built only when the lookups
    /// outnumber a quarter of the nodes and the table has at least
    /// `MIN_NODES` nodes.
    #[must_use]
    pub(crate) fn new(grid: &'a [f64], queries: usize) -> Self {
        let buckets = if grid.len() >= MIN_NODES && queries >= grid.len() / 4 {
            Buckets::new(grid)
        } else {
            None
        };
        Self { grid, buckets }
    }

    /// The plain binary search of `grid`, without an index.
    #[must_use]
    pub(crate) fn plain(grid: &'a [f64]) -> Self {
        Self {
            grid,
            buckets: None,
        }
    }

    /// The searched table.
    #[must_use]
    pub(crate) fn grid(&self) -> &'a [f64] {
        self.grid
    }

    /// The count of nodes strictly below `x`, with NaN sorted to the end.
    #[inline]
    #[must_use]
    pub(crate) fn lower_bound(&self, x: f64) -> usize {
        match &self.buckets {
            Some(b) => b.lower_bound(self.grid, x),
            None => plain_lower_bound(self.grid, x),
        }
    }

    /// `np.clip(np.searchsorted(grid, x, side="left"), 1, n - 1)`, as
    /// `_interp_index` computes `idx`; the table has at least two nodes.
    #[inline]
    #[must_use]
    pub(crate) fn left_clipped(&self, x: f64) -> i64 {
        let n = self.grid.len() as i64;
        (self.lower_bound(x) as i64).clamp(1, n - 1)
    }

    /// True when the bucket index is in use (for tests).
    #[cfg(test)]
    fn indexed(&self) -> bool {
        self.buckets.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line-table mesh shape: a 1 eV mesh up to 1 keV and inside 3 %
    /// windows around `edges`, a 0.1 % geometric mesh elsewhere.
    fn line_mesh(lo: f64, hi: f64, edges: &[f64]) -> Vec<f64> {
        let mut nodes: Vec<f64> = Vec::new();
        let mut e = lo;
        while e <= 1000.0_f64.min(hi) {
            nodes.push(e);
            e += 1.0;
        }
        let mut g = 1000.0_f64.max(lo);
        while g < hi * 1.001 {
            if !edges.iter().any(|&edge| (g - edge).abs() < 0.03 * edge) {
                nodes.push(g);
            }
            g *= 1.001;
        }
        for &edge in edges {
            let mut e = (edge * 0.97).floor();
            while e <= (edge * 1.03).ceil() {
                nodes.push(e);
                e += 1.0;
            }
        }
        nodes.sort_by(f64::total_cmp);
        nodes.dedup();
        nodes
    }

    /// xorshift64: reproducible bit patterns.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            lo + (hi - lo) * u
        }
    }

    /// Every node, its float neighbours and midpoints, values beyond both
    /// ends, the special values and `extra` random draws.
    fn queries(grid: &[f64], rng: &mut Rng, extra: usize) -> Vec<f64> {
        let mut q = vec![
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            5e-324,
            -1.0,
            f64::MAX,
        ];
        for w in grid.windows(2) {
            q.extend([w[0], w[0].next_down(), w[0].next_up(), 0.5 * (w[0] + w[1])]);
        }
        let last = grid[grid.len() - 1];
        q.extend([last, last.next_down(), last.next_up(), 2.0 * last]);
        let (lo, hi) = (grid[0], last);
        for _ in 0..extra {
            q.push(rng.uniform(0.5 * lo, 1.5 * hi));
        }
        q
    }

    fn assert_matches_plain(grid: &[f64], q: &[f64]) {
        let search = TableSearch::new(grid, usize::MAX);
        for &x in q {
            assert_eq!(
                search.lower_bound(x),
                plain_lower_bound(grid, x),
                "x = {x:e} ({:#018x})",
                x.to_bits()
            );
            if grid.len() >= 2 {
                let n = grid.len() as i64;
                assert_eq!(
                    search.left_clipped(x),
                    (plain_lower_bound(grid, x) as i64).clamp(1, n - 1)
                );
            }
        }
    }

    #[test]
    fn index_matches_binary_search_on_the_line_mesh() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let grid = line_mesh(1000.0, 120_000.0, &[2472.0, 20_000.0, 24_000.0, 60_000.0]);
        assert!(grid.len() > 8000);
        assert!(TableSearch::new(&grid, grid.len()).indexed());
        let q = queries(&grid, &mut rng, 200_000);
        assert_matches_plain(&grid, &q);
        // A mesh that starts on the 1 eV part below 1 keV.
        let low = line_mesh(5.0, 30_000.0, &[284.0, 1839.0]);
        assert_matches_plain(&low, &queries(&low, &mut rng, 50_000));
    }

    #[test]
    fn index_matches_binary_search_on_duplicates_and_wide_ranges() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        // Repeated nodes, including at both ends.
        let mut dup: Vec<f64> = (0..200).map(|i| 1.0 + f64::from(i / 3)).collect();
        dup.insert(0, 1.0);
        dup.push(dup[dup.len() - 1]);
        assert!(TableSearch::new(&dup, usize::MAX).indexed());
        assert_matches_plain(&dup, &queries(&dup, &mut rng, 10_000));
        // Log-uniform nodes over 600 decades (coarse keys, shift past 52).
        let mut wide: Vec<f64> = (0..400)
            .map(|_| 10f64.powf(rng.uniform(-300.0, 300.0)))
            .collect();
        wide.sort_by(f64::total_cmp);
        assert!(TableSearch::new(&wide, usize::MAX).indexed());
        assert_matches_plain(&wide, &queries(&wide, &mut rng, 20_000));
        // Subnormal first node, a node at the largest finite float.
        let mut edge_case: Vec<f64> = (0..64).map(|i| f64::from(i + 1) * 1e3).collect();
        edge_case[0] = 5e-324;
        let n = edge_case.len();
        edge_case[n - 1] = f64::MAX;
        assert!(TableSearch::new(&edge_case, usize::MAX).indexed());
        assert_matches_plain(&edge_case, &queries(&edge_case, &mut rng, 10_000));
        // Every table length around the node threshold.
        for n in 1..80 {
            let t: Vec<f64> = (0..n).map(|i| 10.0 + f64::from(i) * 0.75).collect();
            assert_matches_plain(&t, &queries(&t, &mut rng, 200));
        }
    }

    #[test]
    fn unindexable_tables_keep_the_binary_search() {
        let mut rng = Rng(7);
        let ascending: Vec<f64> = (0..100).map(|i| f64::from(i) + 1.0).collect();
        let mut zero_first = ascending.clone();
        zero_first[0] = 0.0;
        let mut negative = ascending.clone();
        negative[0] = -5.0;
        let mut unsorted = ascending.clone();
        unsorted.swap(10, 11);
        let mut with_nan = ascending.clone();
        with_nan[50] = f64::NAN;
        let mut inf_last = ascending.clone();
        inf_last[99] = f64::INFINITY;
        for t in [&zero_first, &negative, &unsorted, &with_nan, &inf_last] {
            let search = TableSearch::new(t, usize::MAX);
            assert!(!search.indexed());
            for x in queries(&ascending, &mut rng, 1000) {
                assert_eq!(search.lower_bound(x), plain_lower_bound(t, x));
            }
        }
        // Few lookups, or a short table, keep the binary search too.
        assert!(!TableSearch::new(&ascending, 10).indexed());
        assert!(!TableSearch::new(&ascending[..20], usize::MAX).indexed());
        assert!(!TableSearch::plain(&ascending).indexed());
    }

    #[test]
    fn plain_lower_bound_is_numpy_side_left() {
        let g = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert_eq!(plain_lower_bound(&g, f64::NAN), 5);
        assert_eq!(plain_lower_bound(&g, f64::NEG_INFINITY), 0);
        assert_eq!(plain_lower_bound(&g, 2.0), 1);
        assert_eq!(plain_lower_bound(&g, 3.0), 2);
        assert_eq!(plain_lower_bound(&g, 16.0), 4);
        assert_eq!(plain_lower_bound(&g, 17.0), 5);
    }
}
