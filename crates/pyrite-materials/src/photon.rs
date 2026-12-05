//! EPDL lin-lin interpolation and ordered channel totals.

/// One decoded EPDL channel with matching energy and cross-section knots.
pub struct Channel<'a> {
    energy: &'a [f64],
    sigma: &'a [f64],
}

impl<'a> Channel<'a> {
    /// Pair two arrays of at least two knots. Energies are sorted by the table loader.
    #[must_use]
    pub fn new(energy: &'a [f64], sigma: &'a [f64]) -> Option<Self> {
        (energy.len() >= 2 && energy.len() == sigma.len()).then_some(Self { energy, sigma })
    }

    /// Evaluate the lin-lin law on a grid with a right-continuous edge convention.
    #[must_use]
    pub fn interpolate(&self, energy: &[f64]) -> Vec<f64> {
        let mut interval = 0;
        energy
            .iter()
            .map(|&x| self.sample(x, &mut interval))
            .collect()
    }

    fn sample(&self, x: f64, interval: &mut usize) -> f64 {
        if x < self.energy[0] || x.is_nan() {
            return 0.0;
        }
        // Adjacent samples commonly lie in the same interval. The strict
        // upper bound forces a new right-sided search at every repeated knot.
        let mut i = *interval;
        if x < self.energy[i] || x >= self.energy[i + 1] {
            i = self
                .energy
                .partition_point(|&e| e <= x)
                .saturating_sub(1)
                .min(self.energy.len() - 2);
            *interval = i;
        }
        let (e0, e1) = (self.energy[i], self.energy[i + 1]);
        let (s0, s1) = (self.sigma[i], self.sigma[i + 1]);
        s0 + (x - e0) / (e1 - e0) * (s1 - s0)
    }
}

/// Evaluate five channels on a common energy grid, filling out-of-band values with NaN.
#[must_use]
pub fn cross_sections(
    energy: &[f64],
    channels: &[Channel<'_>; 5],
    band: [f64; 2],
) -> [Vec<f64>; 5] {
    let [lo, hi] = band;
    core::array::from_fn(|i| {
        let mut interval = 0;
        energy
            .iter()
            .map(|&x| {
                if lo <= x && x <= hi {
                    channels[i].sample(x, &mut interval)
                } else {
                    f64::NAN
                }
            })
            .collect()
    })
}

/// Evaluate the total cross section in channel order, starting at positive zero.
#[must_use]
pub fn total(energy: &[f64], channels: &[Channel<'_>; 5], band: [f64; 2]) -> Vec<f64> {
    let [lo, hi] = band;
    let mut intervals = [0; 5];
    energy
        .iter()
        .map(|&x| {
            if lo <= x && x <= hi {
                channels
                    .iter()
                    .zip(&mut intervals)
                    .fold(0.0, |sum, (channel, interval)| {
                        sum + channel.sample(x, interval)
                    })
            } else {
                f64::NAN
            }
        })
        .collect()
}
