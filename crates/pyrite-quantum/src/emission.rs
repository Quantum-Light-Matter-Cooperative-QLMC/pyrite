//! Channeling-radiation yield rates and line-shape assembly.

use core::f64::consts::{FRAC_1_PI, PI, SQRT_2};

use pyrite_special::faddeeva::wofz;

use crate::{Complex, QuantumError, parallel};

fn valid_offsets(offsets: &[usize], rows: usize, entries: usize) -> bool {
    offsets.len().checked_sub(1) == Some(rows)
        && offsets.first() == Some(&0)
        && offsets.last() == Some(&entries)
        && offsets.is_sorted()
}

/// Expected photon yield per unit path for each catalog line.
///
/// `rho` contains `shape[0]` square density blocks in row-major order.
/// `blocks` selects one block per line. `member_offsets` delimits slices
/// into the member columns `lower`, `upper` and `amplitude`. Interference
/// terms are kept for pairs of members with the same final state.
#[allow(clippy::too_many_arguments)]
pub fn rates(
    rho: &[Complex<f64>],
    shape: [usize; 3],
    blocks: &[usize],
    member_offsets: &[usize],
    lower: &[usize],
    upper: &[usize],
    amplitude: &[Complex<f64>],
    threads: usize,
) -> Result<Vec<f64>, QuantumError> {
    let [n_cells, n, cols] = shape;
    let block_size = n.checked_mul(n).ok_or(QuantumError::DensityShape)?;
    if n != cols || n_cells.checked_mul(block_size) != Some(rho.len()) {
        return Err(QuantumError::DensityShape);
    }
    if lower.len() != amplitude.len() || upper.len() != amplitude.len() {
        return Err(QuantumError::MemberLengths);
    }
    if !valid_offsets(member_offsets, blocks.len(), amplitude.len()) {
        return Err(QuantumError::MemberOffsets);
    }
    if blocks.iter().any(|&block| block >= n_cells) {
        return Err(QuantumError::BlockIndexRange);
    }
    if lower.iter().chain(upper).any(|&state| state >= n) {
        return Err(QuantumError::StateIndexRange);
    }

    let mut out = vec![0.0; blocks.len()];
    parallel::for_each_mut(threads.min(out.len()), &mut out, |line, slot| {
        let range = member_offsets[line]..member_offsets[line + 1];
        let block = blocks[line] * block_size;
        let mut sum = 0.0;
        for i in range.clone() {
            let row = block + upper[i] * n;
            for j in range.clone() {
                let selected = if lower[i] == lower[j] { 1.0 } else { 0.0 };
                let pair = (amplitude[i] * selected) * amplitude[j].conj();
                sum += (pair * rho[row + upper[j]]).re;
            }
        }
        *slot = sum;
    });
    Ok(out)
}

/// Static line-group data in CSR order. Matrices are row-major within a group.
pub struct ModeInputs<'a> {
    /// One offset per group boundary into the member and mode columns.
    pub group_offsets: &'a [usize],
    /// One offset per group boundary into the square matrices.
    pub matrix_offsets: &'a [usize],
    /// Catalog yield index for each group member.
    pub members: &'a [usize],
    /// Emission kind (0, 1 or 2) of each group member.
    pub kinds: &'a [usize],
    /// Transition amplitude of each group member.
    pub amplitude: &'a [Complex<f64>],
    /// Generator eigenvalues in inverse angstroms.
    pub eigenvalues: &'a [Complex<f64>],
    /// Right eigenvector matrices.
    pub right: &'a [Complex<f64>],
    /// Inverse right eigenvector matrices.
    pub left: &'a [Complex<f64>],
    /// Per-group hbar times velocity in eV angstroms.
    pub hbar_v: &'a [f64],
    /// Per-group strength-weighted gamma exponent.
    pub exponents: &'a [f64],
}

/// Group masks and flattened lab-frame mode columns for [kind_spectra].
pub struct PackedModes {
    /// One bit per emitting kind, in group order.
    pub masks: Vec<usize>,
    /// Mode centre energies in eV.
    pub centre: Vec<f64>,
    /// Mode half widths in eV.
    pub hwhm: Vec<f64>,
    /// Gaussian RMS energy spreads in eV.
    pub sigma: Vec<f64>,
    /// Complex weights, with three consecutive kinds per mode.
    pub weights: Vec<[Complex<f64>; 3]>,
}

#[derive(Clone, Default)]
struct Mode {
    centre: f64,
    hwhm: f64,
    sigma: f64,
    weights: [Complex<f64>; 3],
}

// Divide by the conjugate amplitude using the larger component as the scale,
// as in NumPy's complex division.
fn source_coherence(yield_: f64, amplitude: Complex<f64>) -> Complex<f64> {
    let Complex { re, im } = amplitude.conj();
    if re.abs() >= im.abs() {
        let ratio = im / re;
        let scale = (re + im * ratio).recip();
        Complex::new(yield_ * scale, (-yield_ * ratio) * scale)
    } else {
        let ratio = re / im;
        let scale = (im + re * ratio).recip();
        Complex::new((yield_ * ratio) * scale, -yield_ * scale)
    }
}

impl ModeInputs<'_> {
    fn validate(&self, yield_count: usize) -> Result<(), &'static str> {
        let groups = self.hbar_v.len();
        let entries = self.members.len();
        if !valid_offsets(self.group_offsets, groups, entries)
            || self.group_offsets.windows(2).any(|b| b[0] == b[1])
        {
            return Err("group_offsets must describe one nonempty slice per hbar_v entry");
        }
        if !valid_offsets(self.matrix_offsets, groups, self.right.len())
            || self
                .group_offsets
                .windows(2)
                .zip(self.matrix_offsets.windows(2))
                .any(|(b, m)| (b[1] - b[0]).checked_pow(2) != Some(m[1] - m[0]))
        {
            return Err("matrix_offsets must describe one square right matrix per group");
        }
        for (actual, expected, message) in [
            (
                self.left.len(),
                self.right.len(),
                "left must match right in length",
            ),
            (
                self.exponents.len(),
                groups,
                "exponents must hold one entry per group",
            ),
            (
                self.amplitude.len(),
                entries,
                "amplitude must hold one entry per member",
            ),
            (
                self.eigenvalues.len(),
                entries,
                "eigenvalues must hold one entry per member",
            ),
            (
                self.kinds.len(),
                entries,
                "kinds must hold one entry per member",
            ),
        ] {
            if actual != expected {
                return Err(message);
            }
        }
        if self.kinds.iter().any(|&kind| kind >= 3) {
            return Err("kinds must be in 0..=2");
        }
        if self.members.iter().any(|&member| member >= yield_count) {
            return Err("members must index yields");
        }
        Ok(())
    }

    fn group_modes(
        &self,
        group: usize,
        yields: &[f64],
        denom: f64,
        kinematic: f64,
        sigma_gamma_rel: f64,
        modes: &mut [Mode],
    ) -> usize {
        let members = self.group_offsets[group]..self.group_offsets[group + 1];
        let matrix = self.matrix_offsets[group]..self.matrix_offsets[group + 1];
        let amplitude = &self.amplitude[members.clone()];
        let kinds = &self.kinds[members.clone()];
        let source: Vec<_> = self.members[members.clone()]
            .iter()
            .zip(amplitude)
            .map(|(&member, &a)| source_coherence(yields[member], a))
            .collect();
        let n = modes.len();
        let mut mask = 0;
        for ((row, &a), &kind) in self.right[matrix.clone()]
            .chunks_exact(n)
            .zip(amplitude)
            .zip(kinds)
        {
            mask |= 1 << kind;
            for (mode, &right) in modes.iter_mut().zip(row) {
                mode.weights[kind] += a.conj() * right;
            }
        }
        let hbar_v = self.hbar_v[group];
        let slope = kinematic + self.exponents[group];
        for ((mode, &eigenvalue), left) in modes
            .iter_mut()
            .zip(&self.eigenvalues[members])
            .zip(self.left[matrix].chunks_exact(n))
        {
            let coherence: Complex<f64> = left.iter().zip(&source).map(|(&l, &s)| l * s).sum();
            for (kind, weight) in mode.weights.iter_mut().enumerate() {
                if mask & (1 << kind) != 0 {
                    *weight *= coherence;
                }
            }
            mode.centre = (hbar_v * eigenvalue.im) / denom;
            mode.hwhm = (-hbar_v * eigenvalue.re) / denom;
            mode.sigma = (mode.centre * slope).abs() * sigma_gamma_rel;
        }
        mask
    }

    /// Project the absorbed yields onto the group modes, in catalog group order.
    ///
    /// Each group partitions the radiating projection by kind and shares the
    /// source projection across kinds. Only disjoint group slices run in
    /// parallel, so the reduction order is independent of the thread count.
    ///
    /// Validation: cr-line-shape, cr-capture-yield
    pub fn pack(
        &self,
        yields: &[f64],
        denom: f64,
        kinematic: f64,
        sigma_gamma_rel: f64,
        threads: usize,
    ) -> Result<PackedModes, &'static str> {
        self.validate(yields.len())?;
        let mut modes = vec![Mode::default(); self.members.len()];
        let mut remaining = modes.as_mut_slice();
        let mut groups: Vec<_> = self
            .group_offsets
            .windows(2)
            .map(|b| {
                let (group, rest) = std::mem::take(&mut remaining).split_at_mut(b[1] - b[0]);
                remaining = rest;
                (group, 0)
            })
            .collect();
        parallel::for_each_mut(
            threads.min(groups.len()),
            &mut groups,
            |i, (group, mask)| {
                *mask = self.group_modes(i, yields, denom, kinematic, sigma_gamma_rel, group);
            },
        );
        let masks = groups.into_iter().map(|(_, mask)| mask).collect();
        let mut packed = PackedModes {
            masks,
            centre: Vec::with_capacity(modes.len()),
            hwhm: Vec::with_capacity(modes.len()),
            sigma: Vec::with_capacity(modes.len()),
            weights: Vec::with_capacity(modes.len()),
        };
        for mode in modes {
            packed.centre.push(mode.centre);
            packed.hwhm.push(mode.hwhm);
            packed.sigma.push(mode.sigma);
            packed.weights.push(mode.weights);
        }
        Ok(packed)
    }
}

struct Profile {
    centre: f64,
    hwhm: f64,
    root: f64,
    normalization: f64,
}

impl Profile {
    fn new(centre: f64, hwhm: f64, sigma: f64) -> Result<Self, QuantumError> {
        if hwhm <= 0.0 && sigma <= 0.0 {
            return Err(QuantumError::ZeroWidth);
        }
        let root = if sigma > 0.0 { SQRT_2 * sigma } else { 0.0 };
        let hwhm = if root > 0.0 { hwhm / root } else { hwhm };
        Ok(Self {
            centre,
            hwhm,
            root,
            normalization: root * PI.sqrt(),
        })
    }

    fn at(&self, energy: f64) -> Complex<f64> {
        let x = energy - self.centre;
        let h = self.hwhm;
        if self.root > 0.0 {
            let (real, imag) = wofz(x / self.root, h);
            return Complex::new(real / self.normalization, imag / self.normalization);
        }
        // (i / pi) / (x + i h), scaled by the larger component as in NumPy's
        // complex division, avoiding the squares of the detuning and width.
        if x.abs() >= h.abs() {
            let ratio = h / x;
            let scale = (x + h * ratio).recip();
            Complex::new((FRAC_1_PI * ratio) * scale, FRAC_1_PI * scale)
        } else {
            let ratio = x / h;
            let scale = (h + x * ratio).recip();
            Complex::new(FRAC_1_PI * scale, (FRAC_1_PI * ratio) * scale)
        }
    }
}

/// Line, capture and free-free spectra in that order, per unit angular density.
///
/// The flattened modes are in group order. `weights` stores three weights
/// per mode, and bit `k` of `kind_masks[group]` marks a contributing kind.
/// Each profile is evaluated once per energy and mode, including when the
/// mode is shared across kinds. Sums are local to each energy and keep the
/// same mode and group order at every thread count.
#[allow(clippy::too_many_arguments)]
pub fn kind_spectra(
    energies: &[f64],
    group_offsets: &[usize],
    kind_masks: &[usize],
    centre: &[f64],
    hwhm: &[f64],
    sigma: &[f64],
    weights: &[[Complex<f64>; 3]],
    threads: usize,
) -> Result<[Vec<f64>; 3], QuantumError> {
    if hwhm.len() != centre.len() || sigma.len() != centre.len() || weights.len() != centre.len() {
        return Err(QuantumError::ModeLengths);
    }
    if !valid_offsets(group_offsets, kind_masks.len(), centre.len()) {
        return Err(QuantumError::GroupOffsets);
    }
    if kind_masks.iter().any(|&mask| !(1..=7).contains(&mask)) {
        return Err(QuantumError::KindMask);
    }
    let profiles: Vec<_> = centre
        .iter()
        .zip(hwhm)
        .zip(sigma)
        .map(|((&c, &h), &s)| Profile::new(c, h, s))
        .collect::<Result<_, _>>()?;
    let groups: Vec<_> = group_offsets
        .windows(2)
        .zip(kind_masks)
        .map(|(bounds, &mask)| {
            let range = bounds[0]..bounds[1];
            let kinds: Vec<_> = (0..3).filter(|&kind| mask & (1 << kind) != 0).collect();
            (&profiles[range.clone()], &weights[range], kinds)
        })
        .collect();

    let [mut line, mut capture, mut free_free] = std::array::from_fn(|_| vec![0.0; energies.len()]);
    parallel::for_each3_mut(
        threads.min(energies.len()),
        &mut line,
        &mut capture,
        &mut free_free,
        |i, line, capture, free_free| {
            let mut total = [0.0; 3];
            for (profiles, weights, kinds) in &groups {
                let mut sum = [0.0; 3];
                for (profile, weight) in profiles.iter().zip(*weights) {
                    let value = profile.at(energies[i]);
                    for &kind in kinds {
                        let w = weight[kind];
                        sum[kind] += w.re * value.re + w.im * value.im;
                    }
                }
                for &kind in kinds {
                    total[kind] += sum[kind];
                }
            }
            [*line, *capture, *free_free] = total;
        },
    );
    Ok([line, capture, free_free])
}
