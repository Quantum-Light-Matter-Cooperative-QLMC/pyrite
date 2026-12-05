//! Plain-number kernels from `materials.crystal` and `materials._structure_factors`.

use pyrite_reference::{
    Site, fma, libm_cos, libm_sin, numpy_complex_abs, numpy_complex_rhs_elision, numpy_exp,
    numpy_scalar_square,
};

use crate::MaterialsError;
use std::f64::consts::PI;

const TWO_PI: f64 = 2.0 * PI;
const FOUR_PI: f64 = 4.0 * PI;
const DEG_TO_RAD: f64 = PI / 180.0;
const SQRT_3: f64 = 1.7320508075688772;
const ELECTRON_REST_EV: f64 = 510998.95;
const HC_EV_ANG: f64 = 12398.4198;
const ELECTRON_RADIUS_ANG: f64 = 2.8179403e-5;
const EXTINCT_ATOL: f64 = 1e-6;
const BONDING_SUM_BLOCK: usize = 64;

/// Cell parameters used by `materials.crystal._direct_lattice_vectors`.
#[derive(Clone, Copy, Debug)]
pub enum Lattice {
    /// Cubic edge length in angstroms.
    Cubic(f64),
    /// Tetragonal edge lengths `[a, c]` in angstroms.
    Tetragonal([f64; 2]),
    /// Orthorhombic edge lengths `[a, b, c]` in angstroms.
    Orthorhombic([f64; 3]),
    /// Hexagonal edge lengths `[a, c]` in angstroms.
    Hexagonal([f64; 2]),
    /// General cell with independent lengths and angles.
    General {
        /// Cell edge lengths `[a, b, c]` in angstroms.
        lengths: [f64; 3],
        /// Interaxial angles `[alpha, beta, gamma]` in degrees.
        angles_deg: [f64; 3],
    },
}

/// Complex amplitudes used by `materials.crystal.structure_factor` and `chi_g`.
#[derive(Clone, Copy, Debug)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    const ZERO: Self = Self::new(0.0, 0.0);

    /// Assemble a complex value for `materials.crystal.structure_factor` or `chi_g`.
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    fn numpy_mul(self, rhs: Self) -> Self {
        Self::new(
            fma(Site::NumpyComplexMul, self.re, rhs.re, -(self.im * rhs.im)),
            fma(Site::NumpyComplexMul, self.re, rhs.im, self.im * rhs.re),
        )
    }

    fn scale(self, factor: f64) -> Self {
        // CPython promotes the real operand to complex. The zero terms
        // matter when a geometric sum has a zero imaginary component.
        Self::new(
            factor * self.re - 0.0 * self.im,
            factor * self.im + 0.0 * self.re,
        )
    }
}

/// Scalar `**2` calls platform pow in CPython and NumPy. A constant
/// exponent in LLVM's pow intrinsic could be folded into multiplication.
fn scalar_square(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

/// Direct lattice vectors in angstroms, as in `materials.crystal._direct_lattice_vectors`.
#[must_use]
pub fn direct_lattice_vectors(lattice: Lattice) -> [[f64; 3]; 3] {
    let (a, b, c) = match lattice {
        Lattice::Cubic(a) => (a, a, a),
        Lattice::Tetragonal([a, c]) => (a, a, c),
        Lattice::Orthorhombic([a, b, c]) => (a, b, c),
        Lattice::Hexagonal([a, c]) => {
            return [
                [a, 0.0, 0.0],
                [-a / 2.0, a * SQRT_3 / 2.0, 0.0],
                [0.0, 0.0, c],
            ];
        }
        Lattice::General {
            lengths: [a, b, c],
            angles_deg,
        } => {
            let [alpha, beta, gamma] = angles_deg.map(|angle| angle * DEG_TO_RAD);
            let cos_beta = beta.cos();
            // NumPy's separate cos and sin ufuncs: no merged sincos.
            let cos_gamma = libm_cos(gamma);
            let sin_gamma = libm_sin(gamma);
            let cx = c * cos_beta;
            let cy = c * (alpha.cos() - cos_beta * cos_gamma) / sin_gamma;
            let cz2 = scalar_square(c) - scalar_square(cx) - scalar_square(cy);
            // Python max(cz2, 0.0) keeps its first operand on ties and NaN.
            let cz = (if cz2 < 0.0 { 0.0 } else { cz2 }).sqrt();
            return [
                [a, 0.0, 0.0],
                [b * cos_gamma, b * sin_gamma, 0.0],
                [cx, cy, cz],
            ];
        }
    };
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

/// Three-vector cross product, as in `materials.crystal._cross3`.
#[must_use]
pub fn cross3(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn dot3(site: Site, u: [f64; 3], v: [f64; 3]) -> f64 {
    let first = u[0] * v[0];
    let first_two = fma(site, u[1], v[1], first);
    0.0 + fma(site, u[2], v[2], first_two)
}

/// Reciprocal basis rows in inverse angstroms, as in `materials.crystal._reciprocal_basis`.
#[must_use]
pub fn reciprocal_basis(lattice: Lattice) -> [[f64; 3]; 3] {
    let [a1, a2, a3] = direct_lattice_vectors(lattice);
    let normal = cross3(a2, a3);
    let volume = dot3(Site::BlasDot, a1, normal);
    [normal, cross3(a3, a1), cross3(a1, a2)].map(|row| row.map(|x| TWO_PI * x / volume))
}

/// Reciprocal vector and magnitude in inverse angstroms, as in
/// `materials.crystal.reciprocal_g_vector`.
#[must_use]
pub fn reciprocal_g_vector(hkl: [f64; 3], lattice: Lattice) -> ([f64; 3], f64) {
    let basis = reciprocal_basis(lattice);
    let g = project_reflection(Site::BlasGemv, hkl, basis);
    // NumPy's default real vector norm takes sqrt(g.dot(g)).
    (g, dot3(Site::BlasDot, g, g).sqrt())
}

fn project_reflection(site: Site, hkl: [f64; 3], basis: [[f64; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| dot3(site, hkl, basis.map(|row| row[axis])))
}

/// Relativistic speed as a fraction of light speed, as in `materials.crystal.beta_from_Ee`.
#[must_use]
pub fn beta_from_ee(energy_ev: f64) -> f64 {
    let gamma = 1.0 + energy_ev / ELECTRON_REST_EV;
    (1.0 - 1.0 / scalar_square(gamma)).sqrt()
}

/// Reciprocal magnitude from the plane spacing in angstroms, as in `materials.crystal.g_mag`.
#[must_use]
pub fn g_mag(d_ang: f64) -> f64 {
    TWO_PI / d_ang
}

/// Amplitude Debye-Waller factor, as in `materials.crystal.debye_waller`.
///
/// Validation: structure-factor
#[must_use]
pub fn debye_waller(g_invang: f64, b_ang2: f64) -> f64 {
    debye_exponent(g_invang, b_ang2, scalar_square).exp()
}

fn debye_exponent(g_invang: f64, b_ang2: f64, square: impl FnOnce(f64) -> f64) -> f64 {
    let s = g_invang / FOUR_PI;
    -b_ang2 * square(s)
}

fn phase(angle: f64) -> Complex {
    // NumPy complex exp on the imaginary axis. Its real exponential is 1
    // and its zero-angle branch returns a positive imaginary zero.
    if angle == 0.0 {
        Complex::new(1.0, 0.0)
    } else {
        // NumPy's complex exp calls libm cos and sin separately.
        Complex::new(libm_cos(angle), libm_sin(angle))
    }
}

fn reflection_phase(angle: f64) -> Complex {
    if angle == 0.0 {
        return Complex::new(1.0, 0.0);
    }
    // NumPy's complex exp calls libm cos and sin independently; a merged
    // sincos rounds the sine differently below 1 radian.
    Complex::new(libm_cos(angle), libm_sin(angle))
}

/// Debye-Waller-weighted unit-cell amplitude from `materials.crystal.structure_factor`.
///
/// `g_invang` is the reciprocal magnitude used to look up the supplied per-atom
/// complex form factors. Positions are fractional cell coordinates. `bonding`
/// holds the optional static correction in electrons per cell.
///
/// Validation: structure-factor
///
/// Validation: debye-waller-catalog-provenance
///
/// Validation: bonding-charge-structure-factors
pub fn structure_factor(
    hkl: [f64; 3],
    positions: &[[f64; 3]],
    form_factors: &[Complex],
    g_invang: f64,
    b_ang2: f64,
    bonding: Option<Complex>,
) -> Result<Complex, MaterialsError> {
    if positions.len() != form_factors.len() {
        return Err(MaterialsError::FormFactorLength);
    }
    let dwf = Complex::new(debye_waller(g_invang, b_ang2), 0.0);
    let mut sum = Complex::ZERO;
    for (&position, &form_factor) in positions.iter().zip(form_factors) {
        let phase = phase(TWO_PI * dot3(Site::BlasDot, hkl, position));
        sum = sum.add(form_factor.numpy_mul(phase).numpy_mul(dwf));
    }
    if let Some(correction) = bonding {
        sum = sum.add(correction.numpy_mul(dwf));
    }
    Ok(sum)
}

/// Convert the amplitude to dimensionless susceptibility, as in `materials.crystal.chi_g`.
///
/// Set `array_energy` for elements of a NumPy energy array, where `**2`
/// uses the elementwise square loop. Scalar energies use platform pow.
///
/// Validation: pxr-amplitude
#[must_use]
pub fn chi_g(s: Complex, photon_energy_ev: f64, volume_ang3: f64, array_energy: bool) -> Complex {
    Complex::new(chi_scale(photon_energy_ev, volume_ang3, array_energy), 0.0).numpy_mul(s)
}

fn chi_scale(photon_energy_ev: f64, volume_ang3: f64, array_energy: bool) -> f64 {
    let wavelength = HC_EV_ANG / photon_energy_ev;
    let wavelength_squared = if array_energy {
        wavelength * wavelength
    } else {
        scalar_square(wavelength)
    };
    -ELECTRON_RADIUS_ANG * wavelength_squared / (PI * volume_ang3)
}

/// Look up a decoded bonding table as in `materials.crystal.bonding_charge_correction`.
///
/// Validation: bonding-charge-structure-factors
pub fn bonding_charge_correction(
    hkl: [f64; 3],
    keys: &[[i64; 3]],
    corrections: &[Complex],
) -> Result<Complex, MaterialsError> {
    if keys.len() != corrections.len() {
        return Err(MaterialsError::BondingTableLength);
    }
    if keys.is_empty() {
        return Ok(Complex::ZERO);
    }
    // np.rint followed by int conversion and exact equality with the input.
    let mut key = [0; 3];
    let mut matches = true;
    for (index, value) in key.iter_mut().zip(hkl) {
        if value.is_nan() {
            return Err(MaterialsError::NanMillerIndex);
        }
        if value.is_infinite() {
            return Err(MaterialsError::InfiniteMillerIndex);
        }
        let rounded = value.round_ties_even();
        // i64::MAX rounds to 2^63 as f64, making the upper bound exclusive.
        matches &= value == rounded && ((i64::MIN as f64)..(i64::MAX as f64)).contains(&rounded);
        *index = rounded as i64;
    }
    if !matches {
        return Ok(Complex::ZERO);
    }
    let correction = keys.iter().zip(corrections).rev().find(|(h, _)| **h == key);
    Ok(correction.map_or(Complex::ZERO, |(_, &value)| value))
}

// NumPy complex128 .sum() groups a contiguous block into four complex lanes;
// the cutoff is 128 real components. Match its tree and its scalar tail.
fn phase_sum(phases: &[Complex]) -> Complex {
    if phases.len() > BONDING_SUM_BLOCK {
        let mid = (phases.len() / 2) / 4 * 4;
        let (left, right) = phases.split_at(mid);
        return phase_sum(left).add(phase_sum(right));
    }
    let (blocks, tail) = phases.as_chunks::<4>();
    let mut sum = if let Some((first, rest)) = blocks.split_first() {
        let mut lanes = *first;
        for block in rest {
            for (lane, &value) in lanes.iter_mut().zip(block) {
                *lane = lane.add(value);
            }
        }
        lanes[0].add(lanes[1]).add(lanes[2].add(lanes[3]))
    } else {
        Complex::new(-0.0, -0.0)
    };
    for &phase in tail {
        sum = sum.add(phase);
    }
    sum
}

/// Compute static bonding charge for one expanded family member of a decoded
/// record, as in `materials._structure_factors.bonding_corrections`.
///
/// Provide the measured per-atom amplitude, source B-factor and fractional
/// origin, plus the elastic form factor at this member's reciprocal magnitude.
/// For an IAM-extinct reflection the source origin fixes the phase.
///
/// Validation: bonding-charge-structure-factors
pub fn bonding_corrections(
    hkl: [f64; 3],
    positions: &[[f64; 3]],
    g_invang: f64,
    f0: f64,
    measured_f: f64,
    source_b_ang2: f64,
    origin: [f64; 3],
) -> Result<Complex, MaterialsError> {
    if positions.is_empty() {
        return Err(MaterialsError::EmptyBasis);
    }
    let s = g_invang / FOUR_PI;
    let undo = (source_b_ang2 * s * s).exp();
    // Python evaluates (2j*pi * positions) @ h before the complex exp.
    let phases: Vec<_> = positions
        .iter()
        .map(|row| phase(dot3(Site::BlasGemv, row.map(|x| TWO_PI * x), hkl)))
        .collect();
    let geom = Complex::ZERO.add(phase_sum(&phases));
    if geom.re.hypot(geom.im) > EXTINCT_ATOL {
        Ok(geom.scale(measured_f * undo - f0))
    } else {
        let origin_phase = phase(TWO_PI * dot3(Site::BlasDot, hkl, origin));
        Ok(origin_phase.scale(positions.len() as f64 * measured_f * undo))
    }
}

/// Reciprocal magnitudes for the scalar-GEMV coupling-table path.
pub fn reflection_magnitudes(hkl: &[[f64; 3]], basis: [[f64; 3]; 3]) -> Vec<f64> {
    hkl.iter()
        .map(|&h| {
            let g = project_reflection(Site::BlasGemv, h, basis);
            dot3(Site::BlasDot, g, g).sqrt()
        })
        .collect()
}

/// Reciprocal vectors for a batch of reflections; each row is the `g` of
/// [`reciprocal_g_vector`] with the given basis, in input order.
#[must_use]
pub fn reflection_vectors(hkl: &[[f64; 3]], basis: [[f64; 3]; 3]) -> Vec<[f64; 3]> {
    hkl.iter()
        .map(|&h| project_reflection(Site::BlasGemv, h, basis))
        .collect()
}

/// Catalog inputs for one element, in first basis occurrence order.
pub struct ReflectionElement<'a> {
    /// Nuclear charge of the element.
    pub atomic_number: f64,
    /// Elastic form factor for each reflection.
    pub elastic: &'a [f64],
    /// Optional anomalous real and imaginary corrections on the energy grid.
    pub dispersion: Option<[&'a [f64]; 2]>,
}

/// Decoded cell and form-factor inputs for the reflection coupling tables.
pub struct ReflectionCell<'a> {
    /// Fractional positions and their element indices, in basis order.
    pub sites: &'a [([f64; 3], usize)],
    /// Form factors indexed by the element indices in `sites`.
    pub elements: &'a [ReflectionElement<'a>],
    /// Unit-cell volume in cubic angstroms.
    pub volume_ang3: f64,
    /// Sorted or unsorted Miller keys and corrections, if bonding is enabled.
    pub bonding: Option<(&'a [[i64; 3]], &'a [Complex])>,
}

/// Fill the real and imaginary susceptibility and static potential tables.
///
/// Inputs must share their respective reflection, energy and element axes.
///
/// Validation: line-reflection-coupling-tables, bonding-charge-structure-factors
pub fn reflection_coupling_tables(
    hkl: &[[f64; 3]],
    g_mag: &[f64],
    energy: &[f64],
    b_ang2: f64,
    cell: &ReflectionCell<'_>,
) -> Result<[Vec<f64>; 4], MaterialsError> {
    let e2_ev_ang = (1.0 / 137.035999) * 1973.269804;
    let u_scale = FOUR_PI * e2_ev_ang / cell.volume_ang3 / ELECTRON_REST_EV;
    let chi_scale: Vec<_> = energy
        .iter()
        .map(|&e| chi_scale(e, cell.volume_ang3, true))
        .collect();
    let size = hkl.len().saturating_mul(energy.len());
    let [mut chi_re, mut chi_im, mut u_re, mut u_im] =
        std::array::from_fn(|_| Vec::with_capacity(size));
    let mut weights = vec![Complex::ZERO; cell.elements.len()];
    for (i, (&h, &g)) in hkl.iter().zip(g_mag).enumerate() {
        let dwf = numpy_exp(debye_exponent(g, b_ang2, numpy_scalar_square));
        let u_coef = u_scale * (dwf / numpy_scalar_square(g));
        weights.fill(Complex::ZERO);
        for &(position, el) in cell.sites {
            weights[el] =
                weights[el].add(reflection_phase(TWO_PI * dot3(Site::BlasDot, h, position)));
        }
        let (mut c, mut a) = (Complex::ZERO, Complex::ZERO);
        for (&w, el) in weights.iter().zip(cell.elements) {
            let f0 = el.elastic[i];
            c = c.add(w.numpy_mul(Complex::new(f0, 0.0)));
            a = a.add(w.numpy_mul(Complex::new(el.atomic_number - f0, 0.0)));
        }
        if let Some((keys, corrections)) = cell.bonding {
            let delta = bonding_charge_correction(h, keys, corrections)?;
            c = c.add(delta);
            a = Complex::new(a.re - delta.re, a.im - delta.im);
        }
        let start = chi_re.len();
        chi_re.resize(start + energy.len(), c.re);
        chi_im.resize(start + energy.len(), c.im);
        let (s_re, s_im) = (&mut chi_re[start..], &mut chi_im[start..]);
        for (&w, el) in weights.iter().zip(cell.elements) {
            if let Some([fp, fpp]) = el.dispersion {
                for ((s_re, s_im), (&fp, &fpp)) in
                    s_re.iter_mut().zip(s_im.iter_mut()).zip(fp.iter().zip(fpp))
                {
                    *s_re += w.re * fp - w.im * fpp;
                    *s_im += w.im * fp + w.re * fpp;
                }
            }
        }
        for ((s_re, s_im), &scale) in s_re.iter_mut().zip(s_im).zip(&chi_scale) {
            *s_re = (*s_re * dwf) * scale;
            *s_im = (*s_im * dwf) * scale;
        }
        u_re.resize(start + energy.len(), u_coef * a.re);
        u_im.resize(start + energy.len(), u_coef * a.im);
    }
    Ok([chi_re, chi_im, u_re, u_im])
}

/// Miller index domain for enumerating symmetry-family candidates.
pub enum ReflectionDomain {
    /// Full lattice, with direct-lattice vectors in angstroms.
    SingleCrystal([[f64; 3]; 3]),
    /// Multiples of the primitive reciprocal surface axis.
    Fiber([f64; 3]),
}

fn index_bound(value: f64) -> Option<i64> {
    (0.0..(i64::MAX as f64))
        .contains(&value)
        .then(|| value.floor() as i64)
}

/// Enumerate Miller triples and their magnitudes in NumPy mesh order.
///
/// Returns `None` for invalid or unrepresentable index bounds.
///
/// Validation: reflection-yield-tolerance-selector
pub fn reflection_candidates(
    basis: [[f64; 3]; 3],
    domain: ReflectionDomain,
    g_max: f64,
) -> Option<Vec<([f64; 3], f64)>> {
    let (bounds, axis) = match domain {
        ReflectionDomain::Fiber(axis) => {
            let g = project_reflection(Site::BlasGemv, axis, basis);
            let norm = dot3(Site::BlasDot, g, g).sqrt();
            ([index_bound(g_max / norm)?, 0, 0], Some(axis))
        }
        ReflectionDomain::SingleCrystal(direct) => {
            let [h, k, l] =
                direct.map(|a| index_bound(g_max * dot3(Site::BlasDot, a, a).sqrt() / TWO_PI));
            ([h?, k?, l?], None)
        }
    };
    // Check the largest possible output before enumerating the grid.
    bounds
        .iter()
        .try_fold(std::mem::size_of::<([f64; 3], f64)>(), |size, &n| {
            let width = usize::try_from(n).ok()?.checked_mul(2)?.checked_add(1)?;
            size.checked_mul(width)
                .filter(|&bytes| bytes <= isize::MAX as usize)
        })?;
    let [hmax, kmax, lmax] = bounds;
    let mut candidates = Vec::new();
    for h in -hmax..=hmax {
        for k in -kmax..=kmax {
            for l in -lmax..=lmax {
                let hkl = match axis {
                    Some(axis) => axis.map(|x| h as f64 * x),
                    None => [h as f64, k as f64, l as f64],
                };
                let [x, y, z] = project_reflection(Site::BlasGemm, hkl, basis);
                // norm(..., axis=1) uses multiply, add.reduce and sqrt.
                let g = (x * x + y * y + z * z).sqrt();
                if g > 1e-9 && g <= g_max {
                    candidates.push((hkl, g));
                }
            }
        }
    }
    Some(candidates)
}

/// Evaluate family metrics from the kept Miller triples and form factors.
///
/// `factors` is reflection-major, with `elements` entries per reflection.
/// Sites must refer to valid element indices, in basis order.
///
/// Validation: reflection-yield-tolerance-selector
pub fn reflection_metrics(
    hkl: &[[f64; 3]],
    g_mag: &[f64],
    sites: &[([f64; 3], usize)],
    factors: &[Complex],
    elements: usize,
    b_ang2: f64,
) -> Vec<f64> {
    let reverse_operands = numpy_complex_rhs_elision(hkl.len());
    hkl.iter()
        .zip(g_mag)
        .enumerate()
        .map(|(i, (&h, &g))| {
            let dwf = Complex::new(numpy_exp(debye_exponent(g, b_ang2, |s| s * s)), 0.0);
            let mut sum = Complex::ZERO;
            for &(position, el) in sites {
                let phase = reflection_phase(TWO_PI * dot3(Site::BlasGemv, h, position));
                let factor = factors[i * elements + el];
                let term = if reverse_operands {
                    phase.numpy_mul(factor)
                } else {
                    factor.numpy_mul(phase)
                };
                sum = sum.add(term.numpy_mul(dwf));
            }
            numpy_complex_abs(sum.re, sum.im) / (g * g)
        })
        .collect()
}

/// Static potential in eV for one row of a reflection batch, matching
/// `materials.crystal.U_g` with the basis atoms in their original order.
///
/// The coupling tables group phases by element and apply a shared scale.
/// Here every atom is scaled before it enters the sum, as in scalar `U_g`.
/// `potential_scale` is the reference's `4*pi*e^2` prefactor in eV angstroms.
///
/// Validation: cbs-amplitude, debye-waller-catalog-provenance, bonding-charge-structure-factors
pub fn reflection_potential(
    cell: &ReflectionCell<'_>,
    row: usize,
    hkl: [f64; 3],
    g: f64,
    b_ang2: f64,
    potential_scale: f64,
) -> Result<Complex, MaterialsError> {
    let g2 = numpy_scalar_square(g);
    let dwf = numpy_exp(debye_exponent(g, b_ang2, numpy_scalar_square));
    let mut sum = Complex::ZERO;
    for &(position, el) in cell.sites {
        let element = cell
            .elements
            .get(el)
            .ok_or(MaterialsError::FormFactorLength)?;
        let f0 = element
            .elastic
            .get(row)
            .ok_or(MaterialsError::FormFactorLength)?;
        let phase = reflection_phase(TWO_PI * dot3(Site::BlasDot, hkl, position));
        let weighted = phase.numpy_mul(Complex::new(element.atomic_number - f0, 0.0));
        sum = sum.add(numpy_divide_real(weighted, g2).numpy_mul(Complex::new(dwf, 0.0)));
    }
    if let Some((keys, corrections)) = cell.bonding {
        let delta = bonding_charge_correction(hkl, keys, corrections)?;
        // The lookup returns a Python complex. Its division rounds each
        // quotient directly, unlike NumPy complex scalar division.
        let delta = Complex::new(
            (delta.re + delta.im * 0.0) / g2,
            (delta.im - delta.re * 0.0) / g2,
        )
        .scale(dwf);
        sum = Complex::new(sum.re - delta.re, sum.im - delta.im);
    }
    let scaled = Complex::new(potential_scale, 0.0).numpy_mul(sum);
    Ok(numpy_divide_real(scaled, cell.volume_ang3))
}

fn numpy_divide_real(value: Complex, denominator: f64) -> Complex {
    // NumPy complex128 division with a strictly positive real denominator
    // takes the real-dominant branch of complex division.
    let inv = 1.0 / denominator;
    Complex::new(
        (value.re + value.im * 0.0) * inv,
        (value.im - value.re * 0.0) * inv,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_constants() {
        assert_eq!(PI.to_bits(), 0x4009_21fb_5444_2d18);
        assert_eq!(TWO_PI.to_bits(), 0x4019_21fb_5444_2d18);
        assert_eq!(FOUR_PI.to_bits(), 0x4029_21fb_5444_2d18);
        assert_eq!(DEG_TO_RAD.to_bits(), 0x3f91_df46_a252_9d39);
        assert_eq!(SQRT_3.to_bits(), 0x3ffb_b67a_e858_4caa);
        assert_eq!(ELECTRON_REST_EV.to_bits(), 0x411f_305b_cccc_cccd);
        assert_eq!(HC_EV_ANG.to_bits(), 0x40c8_3735_bc01_a36e);
        assert_eq!(ELECTRON_RADIUS_ANG.to_bits(), 0x3efd_8c59_d432_52b3);
        assert_eq!(EXTINCT_ATOL.to_bits(), 0x3eb0_c6f7_a0b5_ed8d);
    }
}
