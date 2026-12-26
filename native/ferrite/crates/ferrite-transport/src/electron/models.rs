//! Layer borrows for the exact per-electron shell/BremsLib specialization.

use crate::{
    analytic_elastic::{Mott, ScreenedRutherford},
    elsepa::{self, Element},
    hard_inelastic::{log_grid_frac_hinted, sample_hard_collision},
    mixed_elastic::{self, Split},
    moment_lookup::MomentTable,
    radiative::{radiative_moments_scalar, sample_hard_photon_energy_scalar},
    stopping::sbethe_with_hint,
};

use super::{Error, Stream};

pub struct Layer<'a> {
    pub bounds: [f64; 2],
    pub elastic: Vec<Elastic<'a>>,
    pub stopping: (&'a [f64], &'a [f64]),
    pub cutoff_bound: Option<f64>,
    pub shell: Shell<'a>,
    pub radiative: Radiative<'a>,
    pub mixed: Option<Mixed<'a>>,
}

/// Mixed (class II) elastic transport for one ELSEPA layer: `C2`, the layer's
/// step limit [Å] and one split per elastic element.
pub struct Mixed<'a> {
    pub c2: f64,
    pub limit: f64,
    pub splits: Vec<Split<'a>>,
}

impl Layer<'_> {
    pub(super) fn stopping(&self, energy: f64, hint: &mut usize) -> f64 {
        sbethe_with_hint(self.stopping.0, self.stopping.1, energy, Some(hint))
    }

    pub(super) fn midpoint_stopping(
        &self,
        energy: f64,
        hint: &mut usize,
        moment_hint: &mut usize,
        rates: &mut [f64],
    ) -> Result<f64, Error> {
        let (soft, _) = self
            .radiative
            .moments(energy * 1e3, rates, moment_hint, || (energy * 1e3).ln())?;
        Ok(self.stopping(energy, hint) - soft * 1e-3)
    }
}

impl<'a> Layer<'a> {
    fn split(&self, index: usize) -> Result<(&Element<'a>, &Split<'a>), Error> {
        let mixed = self.mixed.as_ref().ok_or(Error::ElasticTable)?;
        match (self.elastic.get(index), mixed.splits.get(index)) {
            (Some(Elastic::Elsepa(element)), Some(split)) => Ok((element, split)),
            _ => Err(Error::ElasticTable),
        }
    }

    /// Match _mixed_has_soft_part without evaluating either moment cubic.
    pub(super) fn has_soft_part(
        &self,
        energy_kev: f64,
        cursor: &mut elsepa::Cursor,
    ) -> Result<bool, Error> {
        for index in 0..self.elastic.len() {
            let (element, split) = self.split(index)?;
            let (row, _) = cursor.locate(element.log_energy, energy_kev);
            if split.has_soft_part(row) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Upper bound [cm⁻¹] of the layer's hard elastic rate on `[low, high]` keV.
    pub(super) fn hard_bound(&self, low: f64, high: f64) -> Result<f64, Error> {
        let mut bound = 0.0;
        for index in 0..self.elastic.len() {
            let (element, split) = self.split(index)?;
            bound += split.hard_rate_bound(element.log_energy, element.log_rate, low, high);
        }
        Ok(bound)
    }

    /// Element whose true hard rate holds `target`, or `None` to reject.
    pub(super) fn hard_element(
        &self,
        target: f64,
        energy_kev: f64,
    ) -> Result<Option<usize>, Error> {
        let mut cumulative = 0.0;
        for index in 0..self.elastic.len() {
            let (element, split) = self.split(index)?;
            cumulative += split.hard_rate(element.log_energy, element.log_rate, energy_kev);
            if target < cumulative {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    /// The layer's soft inverse transport paths [cm⁻¹]; element rates add.
    pub(super) fn soft_rates(&self, energy_kev: f64) -> Result<(f64, f64), Error> {
        let (mut soft_1, mut soft_2) = (0.0, 0.0);
        for index in 0..self.elastic.len() {
            let (element, split) = self.split(index)?;
            let (rate_1, rate_2) =
                split.soft_rates(element.log_energy, element.log_rate, energy_kev);
            soft_1 += rate_1;
            soft_2 += rate_2;
        }
        Ok((soft_1, soft_2))
    }

    /// Polar cosine of element `index` at the event energy; mixed transport
    /// maps the uniform onto the hard part of the quantile first.
    pub(super) fn elastic_cosine(
        &self,
        index: usize,
        energy_kev: f64,
        uniform: f64,
        cursor: &mut elsepa::Cursor,
    ) -> Result<f64, Error> {
        match self.elastic.get(index).ok_or(Error::ElasticTable)? {
            Elastic::Elsepa(element) => {
                let panel = cursor.locate(element.log_energy, energy_kev);
                let xi = if self.mixed.is_some() {
                    self.split(index)?.1.quantile_at(panel.0, uniform)
                } else {
                    uniform
                };
                element.angles.cosine_at(panel, xi)
            }
            Elastic::ScreenedRutherford(element) => Some(element.cosine(energy_kev, uniform)),
            Elastic::Mott(element) => element.cosine(energy_kev, uniform),
        }
        .ok_or(Error::ElasticTable)
    }
}

/// Inelastic hazard bound [Å⁻¹] on a log-energy window of the shell grid.
pub(super) fn shell_bound(shell: &Shell<'_>, log_low: f64, log_high: f64) -> Result<f64, Error> {
    mixed_elastic::grid_rate_bound(shell.hard_rate, shell.grid, log_low, log_high)
        .ok_or(Error::ShellTable)
}

/// One layer element's elastic model: tabulated ELSEPA, analytic
/// screened Rutherford, or the Browning/Mott fit.
pub enum Elastic<'a> {
    Elsepa(Element<'a>),
    ScreenedRutherford(ScreenedRutherford),
    Mott(Mott<'a>),
}

impl Elastic<'_> {
    /// Elastic rate [cm⁻¹] at the step's starting energy [keV].
    pub(super) fn rate(&self, energy_kev: f64, cursor: &mut elsepa::Cursor) -> f64 {
        match self {
            Self::Elsepa(element) => {
                let panel = cursor.locate(element.log_energy, energy_kev);
                elsepa::rate_at(element.log_rate, panel)
            }
            Self::ScreenedRutherford(element) => element.rate(energy_kev),
            Self::Mott(element) => element.rate(energy_kev),
        }
    }
}

pub struct Shell<'a> {
    pub grid: &'a [f64],
    pub hard_rate: &'a [f64],
    pub soft_variance: &'a [f64],
    pub cutoff_ev: f64,
    pub channels: ChannelTable<'a>,
}

pub struct ChannelTable<'a> {
    pub stride: usize,
    pub rate: &'a [f64],
    pub ionization: &'a [f64],
    pub resonance: &'a [f64],
    pub branch: &'a [i64],
    pub code: &'a [i16],
}

pub(super) struct ShellRate {
    lower: usize,
    fraction: f64,
    pub hazard: f64,
    pub variance: f64,
}

pub(super) struct Collision {
    pub energy: f64,
    pub channel: i64,
    pub cosine: f64,
    pub azimuth: f64,
    pub secondary: [f64; 3],
    pub absorbed: bool,
}

impl Shell<'_> {
    pub(super) fn rates(&self, energy: f64, hint: &mut usize) -> Result<ShellRate, Error> {
        let (lower, fraction) =
            log_grid_frac_hinted(self.grid, self.grid.len(), energy.ln(), Some(hint))
                .ok_or(Error::ShellTable)?;
        let interpolate = |row: &[f64]| {
            row.get(lower)
                .zip(row.get(lower + 1))
                .map(|(&lo, &hi)| lo + fraction * (hi - lo))
        };
        Ok(ShellRate {
            lower,
            fraction,
            hazard: interpolate(self.hard_rate).ok_or(Error::ShellTable)?,
            variance: interpolate(self.soft_variance).ok_or(Error::ShellTable)?,
        })
    }

    pub(super) fn collide(
        &self,
        rates: ShellRate,
        energies: [f64; 3],
        [dx, dy, dz]: [f64; 3],
        stream: &mut Stream,
        secondaries: bool,
        thinning: Option<f64>,
    ) -> Result<Option<Collision>, Error> {
        let [initial_kev, end_kev, cutoff_kev] = energies;
        let [u_channel, u_loss, u_recoil, u_azimuth] = std::array::from_fn(|_| stream.uniform());
        // A thinned proposal draws its channel on the step's hazard bound and
        // is rejected above the true hazard at the event energy.
        let target = u_channel * thinning.unwrap_or(rates.hazard);
        if thinning.is_some() && target >= rates.hazard {
            return Ok(None);
        }
        let (energy, channel, cosine, azimuth, sx, sy, sz, absorbed) = sample_hard_collision(
            target,
            initial_kev * 1e3,
            end_kev,
            cutoff_kev,
            u_loss,
            u_recoil,
            u_azimuth,
            dx,
            dy,
            dz,
            self.channels.rate,
            self.channels.stride,
            self.channels.code.len(),
            rates.lower,
            rates.fraction,
            self.channels.ionization,
            self.channels.resonance,
            self.channels.branch,
            self.channels.code,
            self.cutoff_ev,
            secondaries,
        )
        .ok_or(Error::ShellTable)?;
        Ok(Some(Collision {
            energy,
            channel,
            cosine,
            azimuth,
            secondary: [sx, sy, sz],
            absorbed,
        }))
    }
}

pub struct Radiative<'a> {
    pub elements: Vec<BremsElement<'a>>,
    pub cutoff_ev: f64,
    pub plasma_ev: f64,
    pub prepared_moments: Option<&'a MomentTable<'a>>,
}

pub struct BremsElement<'a> {
    pub atomic_number: i32,
    pub density_cm3: f64,
    pub incident: &'a [f64],
    pub nominal: &'a [f64],
    pub top: &'a [f64],
    pub sdcs: &'a [f64],
}

impl Radiative<'_> {
    pub(super) fn moments(
        &self,
        energy_ev: f64,
        rates: &mut [f64],
        hint: &mut usize,
        log_ev: impl FnOnce() -> f64,
    ) -> Result<(f64, f64), Error> {
        if let Some(table) = self.prepared_moments {
            let [soft, hard] = table
                .lookup_log(energy_ev, log_ev, Some(hint))
                .map_err(Error::RadiativeMoments)?;
            return Ok((soft, hard));
        }
        Ok(self.exact_moments(energy_ev, rates))
    }

    fn exact_moments(&self, energy_ev: f64, rates: &mut [f64]) -> (f64, f64) {
        let (mut soft, mut hard) = (0.0, 0.0);
        for (element, slot) in self.elements.iter().zip(rates) {
            let (soft_moment, hard_rate, _) = radiative_moments_scalar(
                element.incident,
                element.nominal,
                element.top,
                element.sdcs,
                f64::from(element.atomic_number),
                energy_ev,
                self.cutoff_ev,
                self.plasma_ev,
            );
            let density = element.density_cm3 * 1e-8;
            soft += density * soft_moment;
            *slot = density * hard_rate;
            hard += *slot;
        }
        (soft, hard)
    }

    pub(super) fn emit(
        &self,
        energy_ev: f64,
        rates: &mut [f64],
        stream: &mut Stream,
        thinning: Option<f64>,
    ) -> Result<Option<(f64, i16)>, Error> {
        let (_, total) = self.exact_moments(energy_ev, rates);
        let uniform = stream.uniform();
        let xi = stream.uniform();
        // A thinned proposal uses the step's bound and is rejected above the
        // true hazard at the event energy.
        let target = uniform * thinning.unwrap_or(total);
        if thinning.is_some() && target >= total {
            return Ok(None);
        }
        let mut cumulative = 0.0;
        let chosen = self.elements.iter().zip(rates).find(|(_, rate)| {
            cumulative += **rate;
            cumulative > target
        });
        let element = chosen
            .map(|(element, _)| element)
            .or_else(|| self.elements.last())
            .ok_or(Error::RadiativeMoments("empty radiative layer"))?;
        let photon = sample_hard_photon_energy_scalar(
            element.incident,
            element.nominal,
            element.top,
            element.sdcs,
            f64::from(element.atomic_number),
            energy_ev,
            self.cutoff_ev,
            xi,
            self.plasma_ev,
        )
        .map_err(|e| Error::RadiativeMoments(e.message()))?;
        let atomic_number = i16::try_from(element.atomic_number)
            .map_err(|_| Error::RadiativeMoments("atomic number does not fit int16"))?;
        Ok(Some((photon, atomic_number)))
    }
}
