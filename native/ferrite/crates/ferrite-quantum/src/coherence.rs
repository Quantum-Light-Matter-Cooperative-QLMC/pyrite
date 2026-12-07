//! Planar line coherence transfer adapted from Ferrite 56dc57a7607b,
//! crates/pyrite-quantum/src/coherence.rs.
//! Validation: cr-line-shape, cr-density-matrix-split-operator

use faer::c64 as C64;

/// Unrestricted jump operators in row-major storage.
pub struct CoherenceGrid<'a> {
    /// Dimensions of the forward transform: (Bloch cells, grid points, states).
    pub shape: [usize; 3],
    pub to_grid: &'a [C64],
    pub from_grid: &'a [C64],
    pub keep: &'a [bool],
    /// Inverse FFT of the cell kernel along the Bloch cell axis.
    pub cell_offsets: &'a [C64],
    /// Jump scale divided by the squared number of grid points.
    pub factor: f64,
}

impl CoherenceGrid<'_> {
    fn validate(&self) -> Result<(), &'static str> {
        let [cells, points, states] = self.shape;
        let vectors = cells
            .checked_mul(points)
            .and_then(|size| size.checked_mul(states));
        let offsets = cells
            .checked_mul(points)
            .and_then(|size| size.checked_mul(points));
        if self.shape.contains(&0)
            || vectors != Some(self.to_grid.len())
            || vectors != Some(self.from_grid.len())
            || cells.checked_mul(states) != Some(self.keep.len())
            || offsets != Some(self.cell_offsets.len())
        {
            return Err("inconsistent coherence grid dimensions");
        }
        if !self.factor.is_finite() {
            return Err("coherence grid factor must be finite");
        }
        Ok(())
    }

    /// Read the selected jump elements for one unit source density per column.
    ///
    /// Each column is [source block, lower state, upper state]. The CSR offsets
    /// identify that column's target blocks in `members`. A single source block
    /// reduces the cell transform to a cyclic shift of the inverse kernel. Only
    /// the requested bilinear forms are evaluated; the caller adds detuning and
    /// loss. Width one runs inline with one scratch vector for the whole call.
    pub fn transfer(
        &self,
        columns: &[[usize; 3]],
        offsets: &[usize],
        members: &[usize],
    ) -> Result<Vec<C64>, &'static str> {
        self.validate()?;
        if offsets.len().checked_sub(1) != Some(columns.len())
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&members.len())
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err("coherence offsets must describe one ordered slice per column");
        }

        let [cells, points, states] = self.shape;
        if columns
            .iter()
            .any(|&[source, lower, upper]| source >= cells || lower >= states || upper >= states)
            || members.iter().any(|&member| member >= cells)
        {
            return Err("coherence block or state index out of range");
        }

        let mut scratch = vec![C64::default(); points];
        let mut out = Vec::with_capacity(members.len());
        for (&column, bounds) in columns.iter().zip(offsets.windows(2)) {
            for &member in &members[bounds[0]..bounds[1]] {
                out.push(self.entry(column, member, &mut scratch));
            }
        }
        Ok(out)
    }

    fn entry(&self, [source, lower, upper]: [usize; 3], member: usize, scratch: &mut [C64]) -> C64 {
        let [cells, points, states] = self.shape;
        if !(self.keep[member * states + lower] && self.keep[member * states + upper]) {
            return C64::default();
        }

        let displacement = (member + cells - source) % cells;
        let start = displacement * points * points;
        let kernel = &self.cell_offsets[start..start + points * points];
        let source_upper = (source * states + upper) * points;
        let member_lower = (member * states + lower) * points;
        for (point, value) in scratch.iter_mut().enumerate() {
            *value = self.from_grid[source_upper + point]
                * self.to_grid[(member * points + point) * states + upper];
        }

        let mut total = C64::default();
        for (point, row) in kernel.chunks_exact(points).enumerate() {
            let left = self.from_grid[member_lower + point]
                * self.to_grid[(source * points + point) * states + lower];
            let right: C64 = row.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum();
            total += left * right;
        }
        total * self.factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclic_member_order_respects_target_masks() {
        let one = C64::new(1.0, 0.0);
        let offsets = [C64::new(2.0, 1.0), C64::new(3.0, -1.0), C64::new(5.0, 2.0)];
        let grid = CoherenceGrid {
            shape: [3, 1, 1],
            to_grid: &[one; 3],
            from_grid: &[one; 3],
            keep: &[true, false, true],
            cell_offsets: &offsets,
            factor: 0.5,
        };
        let out = grid.transfer(&[[2, 0, 0], [0, 0, 0]], &[0, 3, 4], &[0, 1, 2, 2]);
        assert_eq!(
            out.unwrap(),
            [
                offsets[1] * 0.5,
                C64::default(),
                offsets[0] * 0.5,
                offsets[2] * 0.5
            ]
        );
        assert!(grid.transfer(&[[2, 0, 0]], &[0, 2], &[0]).is_err());
        assert!(grid.transfer(&[[3, 0, 0]], &[0, 1], &[0]).is_err());
        assert_eq!(grid.transfer(&[], &[0], &[]).unwrap(), []);
    }
}
