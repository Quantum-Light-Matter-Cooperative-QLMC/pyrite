//! Lookup-table indexing and interpolation (`montecarlo/transport/lut.py`).

/// Lower LUT index and interpolation fraction, clamped to the grid
/// (`lut._lut_index_frac_scalar`). Returns `(i, f)`.
///
/// `n_energy` is the node count; the Numba twin computes with `int64` node
/// indices, so the comparisons and `int(x)` truncation mirror that.
#[must_use]
pub fn lut_index_frac_scalar(
    e_kev: f64,
    log_e_min: f64,
    inv_dlog_e: f64,
    n_energy: i64,
) -> (i64, f64) {
    let x = (e_kev.ln() - log_e_min) * inv_dlog_e;
    let last = n_energy - 1;
    if x >= last as f64 {
        return (last - 1, 1.0);
    }
    if x > 0.0 {
        let i = x as i64;
        return (i, x - i as f64);
    }
    (0, 0.0)
}

/// Linear interpolation of a 1-D table (`lut._lut_lerp_1d`).
#[must_use]
#[inline]
pub fn lut_lerp_1d(table: &[f64], i: usize, f: f64) -> f64 {
    table[i] + f * (table[i + 1] - table[i])
}

/// Linear interpolation of row `row` of a flat row-major 2-D table with
/// `row_len` columns (`lut._lut_lerp_2d`).
#[must_use]
#[inline]
pub fn lut_lerp_2d(table: &[f64], row: usize, row_len: usize, i: usize, f: f64) -> f64 {
    let base = row * row_len;
    table[base + i] + f * (table[base + i + 1] - table[base + i])
}

/// Linear interpolation of element `(row, col)` of a flat row-major 3-D table
/// with shape `(rows, cols, depth)` (`lut._lut_lerp_3d`).
#[must_use]
#[inline]
pub fn lut_lerp_3d(
    table: &[f64],
    cols: usize,
    depth: usize,
    row: usize,
    col: usize,
    i: usize,
    f: f64,
) -> f64 {
    let base = (row * cols + col) * depth;
    table[base + i] + f * (table[base + i + 1] - table[base + i])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_frac_clamps_to_the_grid() {
        // log10-spaced grid starting at 0.1 keV.
        let log_e_min = 0.1_f64.ln();
        let inv_dlog_e = 1.0 / 10.0_f64.ln();
        assert_eq!(
            lut_index_frac_scalar(0.05, log_e_min, inv_dlog_e, 8),
            (0, 0.0)
        );
        assert_eq!(
            lut_index_frac_scalar(1.0e7, log_e_min, inv_dlog_e, 8),
            (6, 1.0)
        );
        let (i, f) = lut_index_frac_scalar(1.5, log_e_min, inv_dlog_e, 8);
        let x = (1.5_f64.ln() - log_e_min) * inv_dlog_e;
        assert_eq!(i, 1);
        assert_eq!(f.to_bits(), (x - 1.0).to_bits());
    }

    #[test]
    fn lerp_is_linear_in_f() {
        let table = [1.0, 3.0, 9.0];
        assert_eq!(lut_lerp_1d(&table, 0, 0.5), 2.0);
        let table2 = [1.0, 3.0, 9.0, 2.0, 4.0, 8.0];
        assert_eq!(lut_lerp_2d(&table2, 1, 3, 1, 0.5), 6.0);
        let table3 = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        assert_eq!(lut_lerp_3d(&table3, 2, 2, 1, 1, 0, 0.25), 7.25);
    }
}
