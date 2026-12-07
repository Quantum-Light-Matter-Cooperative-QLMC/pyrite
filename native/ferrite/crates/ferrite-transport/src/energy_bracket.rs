//! Source: Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Bracket search for nearby electron energies on ordered grids.

#[cfg(test)]
pub(crate) fn is_ordered(nodes: &[f64]) -> bool {
    nodes.windows(2).all(|pair| pair[0] <= pair[1])
}

/// Gate hints on an ordered grid. Interior nodes satisfying the predicate
/// form a prefix. The legacy search treats the first/last nodes as sentinels,
/// so the answer is the final true node before the first false node, even
/// for flat runs, NaN queries, or queries beyond the sentinels.
#[inline]
pub(crate) fn bracket<const INCLUSIVE: bool>(
    nodes: &[f64],
    query: f64,
    hint: Option<&mut usize>,
) -> usize {
    let before = |node| {
        if INCLUSIVE {
            node <= query
        } else {
            node < query
        }
    };
    let (mut lo, mut hi) = (0, nodes.len() - 1);
    if let Some(hint) = hint {
        // Check the hint and one neighbor in either direction. For larger
        // jumps, narrow the bisection using the same true/false invariant.
        if *hint < hi {
            let mut probe = *hint;
            if probe != 0 && !before(nodes[probe]) {
                hi = probe;
                probe -= 1;
                if probe == 0 || before(nodes[probe]) {
                    lo = probe;
                }
            } else {
                lo = probe;
                probe += 1;
                if probe < hi {
                    if before(nodes[probe]) {
                        lo = probe;
                    } else {
                        hi = probe;
                    }
                }
            }
        }
        lo = bisect(nodes, lo, hi, before);
        *hint = lo;
        lo
    } else {
        bisect(nodes, lo, hi, before)
    }
}

#[inline]
fn bisect(nodes: &[f64], mut lo: usize, mut hi: usize, before: impl Fn(f64) -> bool) -> usize {
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if before(nodes[mid]) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(nodes: &[f64], query: f64, hint: usize) {
        let last = nodes.len() - 1;
        let upper = nodes[1..last].partition_point(|&node| node <= query);
        let lower = nodes[1..last].partition_point(|&node| node < query);
        let mut right_hint = hint;
        let mut left_hint = hint;
        assert_eq!(bracket::<true>(nodes, query, None), upper);
        assert_eq!(bracket::<false>(nodes, query, None), lower);
        assert_eq!(bracket::<true>(nodes, query, Some(&mut right_hint)), upper);
        assert_eq!(bracket::<false>(nodes, query, Some(&mut left_hint)), lower);
        assert_eq!((right_hint, left_hint), (upper, lower));
    }

    #[test]
    fn hints_match_bisection_for_adversarial_grids() {
        for nodes in [
            &[0.0, 0.0][..],
            &[0.0, 0.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0],
            &[
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                -0.0,
                0.0,
                f64::INFINITY,
                f64::INFINITY,
            ],
        ] {
            for query in [
                f64::NEG_INFINITY,
                -1.0,
                -0.0,
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                f64::INFINITY,
                f64::NAN,
            ] {
                for hint in (0..nodes.len() + 2).chain([usize::MAX]) {
                    check(nodes, query, hint);
                }
            }
        }
        assert!(!is_ordered(&[0.0, f64::NAN, 1.0]));
        assert!(!is_ordered(&[1.0, 0.0]));
    }

    #[test]
    fn hints_match_bisection_for_random_grids() {
        let mut state = 1469_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in 2..200 {
            let mut node = -100;
            let nodes: Vec<_> = (0..len)
                .map(|_| {
                    node += (next() % 4) as i32;
                    f64::from(node)
                })
                .collect();
            for _ in 0..100 {
                let query = f64::from((next() % 1000) as i32) * 0.5 - 150.0;
                check(&nodes, query, next() as usize % (len + 4));
            }
        }
    }
}
