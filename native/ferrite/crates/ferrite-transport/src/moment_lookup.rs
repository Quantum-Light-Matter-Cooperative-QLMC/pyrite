//! Packed table lookup adapted from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-transport/src/moment_lookup.rs).
//! Validation: radiative-moment-interpolation

use crate::energy_bracket::bracket;

const MALFORMED: &str = "malformed packed radiative moment table";
const SHORT: &str = "radiative moment table has fewer than two nodes";
const COVERAGE: &str = "radiative moment query outside prepared energy coverage";

pub struct MomentTable<'a> {
    energy: &'a [f64],
    log_energy: &'a [f64],
    values: &'a [[f64; 3]],
}

/// Read a nonnegative integral offset or count produced by the PyRITE packer.
fn header_index(value: f64) -> Result<usize, &'static str> {
    let index = value as usize;
    if !value.is_finite() || value < 0.0 || index as f64 != value {
        return Err(MALFORMED);
    }
    Ok(index)
}

impl<'a> MomentTable<'a> {
    pub fn lookup(&self, energy_ev: f64) -> Result<[f64; 2], &'static str> {
        self.lookup_log(energy_ev, || energy_ev.ln(), None)
    }

    /// `hint` only speeds up the search: any value gives the same bracket.
    pub(crate) fn lookup_log(
        &self,
        energy_ev: f64,
        log_ev: impl FnOnce() -> f64,
        hint: Option<&mut usize>,
    ) -> Result<[f64; 2], &'static str> {
        let last = self.energy.len() - 1;
        if !(energy_ev.is_finite() && self.energy[0] <= energy_ev && energy_ev <= self.energy[last])
        {
            return Err(COVERAGE);
        }
        let at_node = |index: usize| [self.values[index][0], self.values[index][1]];
        if energy_ev == self.energy[0] {
            return Ok(at_node(0));
        }
        if energy_ev == self.energy[last] {
            return Ok(at_node(last));
        }

        let x = log_ev();
        let lo = bracket::<true>(self.log_energy, x, hint);
        let hi = lo + 1;
        let f = ((x - self.log_energy[lo]) / (self.log_energy[hi] - self.log_energy[lo]))
            .clamp(0.0, 1.0);
        Ok([0, 1].map(|col| (1.0 - f) * self.values[lo][col] + f * self.values[hi][col]))
    }
}

pub fn layer_tables(plasma: &[f64], n_layers: usize) -> Result<Vec<MomentTable<'_>>, &'static str> {
    let header_len = n_layers.checked_mul(3).ok_or(MALFORMED)?;
    let (header, data) = plasma.split_at_checked(header_len).ok_or(MALFORMED)?;
    if n_layers == 0 || !data.len().is_multiple_of(5) {
        return Err(MALFORMED);
    }
    let total = data.len() / 5;
    let (energy, rest) = data.split_at(total);
    let (log_energy, values) = rest.split_at(total);
    let values = values.as_chunks::<3>().0;
    (0..n_layers)
        .map(|layer| {
            let start = header_index(header[n_layers + layer])?;
            let count = header_index(header[2 * n_layers + layer])?;
            if count < 2 {
                return Err(SHORT);
            }
            let end = start.checked_add(count).ok_or(MALFORMED)?;
            let range = start..end;
            Ok(MomentTable {
                energy: energy.get(range.clone()).ok_or(MALFORMED)?,
                log_energy: log_energy.get(range.clone()).ok_or(MALFORMED)?,
                values: values.get(range).ok_or(MALFORMED)?,
            })
        })
        .collect()
}

/// Return interleaved soft stopping and hard rate for each packed-table query.
pub fn table_moments_batch(
    plasma: &[f64],
    n_layers: usize,
    layers: &[i64],
    energies_ev: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if layers.len() != energies_ev.len() {
        return Err("radiative moment query arrays must have equal lengths");
    }
    let tables = layer_tables(plasma, n_layers)?;
    let mut out = Vec::with_capacity(2 * energies_ev.len());
    for (&layer, &energy_ev) in layers.iter().zip(energies_ev) {
        let table = usize::try_from(layer)
            .ok()
            .and_then(|layer| tables.get(layer))
            .ok_or("radiative moment layer index is out of range")?;
        out.extend_from_slice(&table.lookup(energy_ev)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers with different node counts, so one layer's hint can be out
    /// of range in the other.
    fn packed() -> Vec<f64> {
        let layers: [&[f64]; 2] = [
            &[1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 40.0, 100.0],
            &[2.0, 3.0, 50.0],
        ];
        let energy: Vec<f64> = layers.concat();
        let mut plasma = vec![0.0, 0.0, 0.0, 8.0, 8.0, 3.0];
        plasma.extend(&energy);
        plasma.extend(energy.iter().map(|value| value.ln()));
        plasma.extend(
            energy
                .iter()
                .flat_map(|value| [value.sqrt(), 1.0 / value, 0.0]),
        );
        plasma
    }

    #[test]
    fn hinted_lookup_matches_the_full_search() {
        let plasma = packed();
        let tables = layer_tables(&plasma, 2).unwrap();
        let mut carried = usize::MAX;
        for energy in [99.0, 40.0, 39.9, 7.5, 3.0, 2.0, 60.0, 2.5, 100.0, 4.0] {
            for table in &tables {
                let expected = table.lookup(energy);
                for mut hint in (0..10).chain([usize::MAX]) {
                    let actual = table.lookup_log(energy, || energy.ln(), Some(&mut hint));
                    assert_eq!(actual, expected, "energy {energy}, hint {hint}");
                }
                let actual = table.lookup_log(energy, || energy.ln(), Some(&mut carried));
                assert_eq!(actual, expected, "energy {energy}, carried hint");
            }
        }
        assert_eq!(tables[1].lookup(60.0), Err(COVERAGE));
    }
}
