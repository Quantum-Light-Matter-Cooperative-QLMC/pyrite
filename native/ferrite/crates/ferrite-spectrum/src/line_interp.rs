//! CXR line-table interpolation adapted from Ferrite's
//! `crates/pyrite-spectrum/src/line_interp.rs` at
//! 56dc57a7607bb6fc78db136081ed79a12fab8113.
//!
//! Keep the qualified PyRITE arithmetic and elemental attenuation order. The
//! precomputed log spans are used only by the opt-in spans binding.

use ferrite_parallel::pool_built;
use rayon::prelude::*;

use crate::table_search::TableSearch;

pub struct Bracket {
    pub idx: Vec<i64>,
    pub frac: Vec<f64>,
    pub log_frac: Vec<f64>,
    pub below: Vec<bool>,
    pub above: Vec<bool>,
}

pub struct BracketView<'a> {
    pub idx: &'a [i64],
    pub frac: &'a [f64],
    pub log_frac: &'a [f64],
    pub below: &'a [bool],
    pub above: &'a [bool],
}

/// Bracket energies on a finite, positive, nondecreasing grid.
pub fn line_bracket<const PRECOMPUTE: bool>(
    x: &[f64],
    grid: &[f64],
) -> Result<Bracket, &'static str> {
    line_bracket_iter::<PRECOMPUTE, false>(x.iter().copied(), grid)
}

/// Bracket energies using an exact bucket index when the grid and workload admit it.
pub fn line_bracket_bucketed<const PRECOMPUTE: bool>(
    x: &[f64],
    grid: &[f64],
) -> Result<Bracket, &'static str> {
    line_bracket_iter::<PRECOMPUTE, true>(x.iter().copied(), grid)
}

pub(crate) fn line_bracket_iter<const PRECOMPUTE: bool, const BUCKETED: bool>(
    x: impl ExactSizeIterator<Item = f64>,
    grid: &[f64],
) -> Result<Bracket, &'static str> {
    if grid.len() < 2 {
        return Err("grid must hold at least two nodes");
    }
    let count = x.len();
    let search = if BUCKETED {
        TableSearch::new(grid, count)
    } else {
        TableSearch::plain(grid)
    };
    let log_span = if PRECOMPUTE && count > 0 {
        grid.windows(2)
            .map(|ends| ((ends[1] - ends[0]) / ends[0]).ln_1p())
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let (mut idx, mut frac, mut log_frac, mut below, mut above) = (
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
    );
    let last = grid.len() - 1;
    for e in x {
        let hi = search.left_clipped(e);
        let x0 = grid[hi - 1];
        let x1 = grid[hi];
        let width = x1 - x0;
        idx.push(hi as i64);
        frac.push((e - x0) / width);
        let bounded = if e.is_nan() { e } else { e.max(x0).min(x1) };
        let log_width = if PRECOMPUTE {
            log_span[hi - 1]
        } else {
            (width / x0).ln_1p()
        };
        log_frac.push(((bounded - x0) / x0).ln_1p() / log_width);
        below.push(e <= grid[0]);
        above.push(e >= grid[last]);
    }
    Ok(Bracket {
        idx,
        frac,
        log_frac,
        below,
        above,
    })
}

#[inline]
fn blend(table: &[f64], hi: usize, fraction: f64, below: bool, above: bool) -> f64 {
    if above {
        table[table.len() - 1]
    } else if below {
        table[0]
    } else {
        let f0 = table[hi - 1];
        f0 + fraction * (table[hi] - f0)
    }
}

#[inline]
fn gather_attenuation(
    log_mu: &[f64],
    n_tab: usize,
    hi: usize,
    fraction: f64,
    below: bool,
    above: bool,
) -> f64 {
    let mut attenuation = 0.0;
    for table in log_mu.chunks_exact(n_tab) {
        attenuation += blend(table, hi, fraction, below, above).exp();
    }
    attenuation
}

/// Gather four coupling arrays and the sum of the elemental attenuations.
/// Flattened bracket arrays use row-major order. Each scoring row shares
/// the same mapping from columns to coupling table rows.
pub fn line_gather(
    bracket: BracketView<'_>,
    couplings: [&[f64]; 4],
    log_mu: &[f64],
    table_row: &[i32],
    n_tab: usize,
) -> Result<[Vec<f64>; 5], &'static str> {
    line_gather_with_threads(bracket, couplings, log_mu, table_row, n_tab, 1)
}

/// Gather independent pairs in the cached explicit-width pool. One worker
/// executes inline, and each pair sums its elemental attenuation in order.
pub fn line_gather_with_threads(
    bracket: BracketView<'_>,
    couplings: [&[f64]; 4],
    log_mu: &[f64],
    table_row: &[i32],
    n_tab: usize,
    threads: usize,
) -> Result<[Vec<f64>; 5], &'static str> {
    if threads == 0 {
        return Err("threads must be positive");
    }
    if n_tab < 2
        || !couplings[0].len().is_multiple_of(n_tab)
        || couplings
            .iter()
            .any(|table| table.len() != couplings[0].len())
        || !log_mu.len().is_multiple_of(n_tab)
    {
        return Err("incompatible coupling or log_mu table shape");
    }
    let n_rows = couplings[0].len() / n_tab;
    if (!bracket.idx.is_empty()
        && (table_row.is_empty() || !bracket.idx.len().is_multiple_of(table_row.len())))
        || table_row
            .iter()
            .any(|&row| row < 0 || row as usize >= n_rows)
    {
        return Err("table_row must name one valid table row per column");
    }
    if [
        bracket.frac.len(),
        bracket.log_frac.len(),
        bracket.below.len(),
        bracket.above.len(),
    ]
    .into_iter()
    .any(|len| len != bracket.idx.len())
    {
        return Err("all bracket arrays must have the same shape as idx");
    }
    if bracket.idx.iter().any(|&hi| hi < 1 || hi as usize >= n_tab) {
        return Err("a bracket index falls outside [1, n_tab - 1]");
    }

    let len = bracket.idx.len();
    // Small blocks stay inline so their lengths cannot create additional
    // cached pool widths. Retain the serial loop and its push-only storage.
    if threads == 1 || len < threads {
        let mut values: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(len));
        let mut mu = Vec::with_capacity(len);
        for (i, &hi) in bracket.idx.iter().enumerate() {
            let base = table_row[i % table_row.len()] as usize * n_tab;
            let hi = hi as usize;
            for (out, table) in values.iter_mut().zip(couplings) {
                out.push(blend(
                    &table[base..base + n_tab],
                    hi,
                    bracket.frac[i],
                    bracket.below[i],
                    bracket.above[i],
                ));
            }
            mu.push(gather_attenuation(
                log_mu,
                n_tab,
                hi,
                bracket.log_frac[i],
                bracket.below[i],
                bracket.above[i],
            ));
        }
        let [chi_re, chi_im, u_re, u_im] = values;
        return Ok([chi_re, chi_im, u_re, u_im, mu]);
    }

    let pool = pool_built(threads)
        .map_err(|_| "could not start the CXR gather worker pool")?
        .ok_or("could not start the CXR gather worker pool")?;

    let mut out: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; len]);
    let [chi_re, chi_im, u_re, u_im, mu] = &mut out;
    pool.install(|| {
        (
            chi_re.par_iter_mut(),
            chi_im.par_iter_mut(),
            u_re.par_iter_mut(),
            u_im.par_iter_mut(),
            mu.par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (a, b, c, d, m))| {
                let base = table_row[i % table_row.len()] as usize * n_tab;
                let hi = bracket.idx[i] as usize;
                let below = bracket.below[i];
                let above = bracket.above[i];
                [*a, *b, *c, *d] = couplings.map(|table| {
                    blend(
                        &table[base..base + n_tab],
                        hi,
                        bracket.frac[i],
                        below,
                        above,
                    )
                });
                *m = gather_attenuation(log_mu, n_tab, hi, bracket.log_frac[i], below, above);
            });
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::blend;

    #[test]
    fn blend_uses_table_endpoints_for_out_of_range_queries() {
        let table = [-0.0_f64, 4.0, 8.0];

        assert_eq!(
            blend(&table, 1, f64::NEG_INFINITY, true, false).to_bits(),
            table[0].to_bits()
        );
        assert_eq!(blend(&table, 2, f64::INFINITY, false, true), table[2]);
    }

    #[test]
    fn blend_interpolates_the_selected_interval() {
        let table = [1.0, 4.0, 8.0];

        assert_eq!(blend(&table, 2, 0.25, false, false), 5.0);
        assert!(blend(&table, 2, f64::NAN, false, false).is_nan());
    }
}
