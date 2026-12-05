//! Shared scalar inputs and sample-frame rotations for photon references
//! (`montecarlo/transport/photon_sampling.py`).
//!
//! Parity notes for the NumPy calls on small arrays, all verified bit-exact
//! against this machine's NumPy 2.5.5 / OpenBLAS build:
//!
//! * `np.linalg.norm` on a 3-vector is `sqrt(x.dot(x))`, and the BLAS `ddot`
//!   computes the nested FMA `fma(x2, x2, fma(x1, x1, x0*x0))` (100% of 2e5
//!   random vectors). [`blas_norm3`] uses the configured BLAS rounding; a
//!   naive sum differs in about 21% of random cases.
//! * `np.cross` on 3-vectors is the plain products and differences with no
//!   FMA contraction (100% of 1e5 random pairs), so [`cross3`] is naive.
//! * `np.interp` computes the interior value as `fma(slope, q - x_lo, f_lo)`
//!   (FMA-contracted in NumPy's build; 100% of 1e4 interior queries), so
//!   [`np_interp`] uses the configured NumPy rounding for both the primary and the NaN
//!   fallback expression.
//!
//! Every other expression keeps the Python operation order; Python scalar
//! `math.*` maps to the same-named `f64` method, and a scalar `x ** 2` is the
//! libm `pow(x, 2.0)` (it differs from `x * x` in about 0.13% of doubles),
//! so [`pow2`] calls `powf` through `std::hint::black_box` to keep LLVM from
//! folding it into a multiply. An *array* `a ** 2`, by contrast, is `a * a`
//! in NumPy's ufunc loop.

use pyrite_reference::{Site, fma, libm_cos, libm_sin};

use std::fmt;

use crate::radiative::py_min;

/// `photon_sampling.MAX_REJECTIONS`.
pub const MAX_REJECTIONS: usize = 100_000;

/// `photon_cross_sections.EPDL_E_MIN_EV`.
pub const EPDL_E_MIN_EV: f64 = 1.0;

/// `photon_cross_sections.EPDL_E_MAX_EV`.
pub const EPDL_E_MAX_EV: f64 = 1.0e11;

/// `materials/crystal.py` `HC_EV_ANG`, h c [eV Angstrom].
pub const HC_EV_ANG: f64 = 12398.4198;

/// `materials/crystal.py` `ALPHA_FS`, the fine-structure constant.
pub const ALPHA_FS: f64 = 1.0 / 137.035999;

/// `materials/crystal.py` `M_E_EV`, the electron rest energy [eV].
pub const M_E_EV: f64 = 510998.95;

/// Errors raised by the ported photon samplers, with the Python exception kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotonError {
    /// Python `ValueError`, with its exact message.
    Value(&'static str),
    /// Python `RuntimeError` (rejection budget exhausted), with its message.
    Runtime(&'static str),
    /// Python `IndexError` (empty clipped table), with its message.
    Index(&'static str),
    /// Python `ZeroDivisionError` of a scalar float division by zero.
    ZeroDivision,
}

impl PhotonError {
    /// The exact message of the Python twin.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::Value(message) | Self::Runtime(message) | Self::Index(message) => message,
            Self::ZeroDivision => "float division by zero",
        }
    }
}

impl fmt::Display for PhotonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for PhotonError {}

/// `photon_sampling.UniformDraws` over an explicit slice of uniforms.
///
/// Draws are validated (finite, in `[0, 1)`) and counted exactly like the
/// Python iterator; exhaustion or an invalid draw raises
/// [`PhotonError::Value`].
pub struct UniformDraws<'a> {
    uniforms: &'a [f64],
    cursor: usize,
    /// `UniformDraws.count`.
    pub count: usize,
}

impl<'a> UniformDraws<'a> {
    /// Wrap an explicit uniform sequence.
    #[must_use]
    pub fn new(uniforms: &'a [f64]) -> Self {
        Self {
            uniforms,
            cursor: 0,
            count: 0,
        }
    }

    /// `UniformDraws.__next__`: validate and count one draw.
    ///
    /// # Errors
    /// Returns the `ValueError` of an exhausted sequence or a non-finite or
    /// out-of-range draw.
    pub fn next_draw(&mut self) -> Result<f64, PhotonError> {
        let draw = *self.uniforms.get(self.cursor).ok_or(PhotonError::Value(
            "photon uniform sequence exhausted or contains a non-scalar",
        ))?;
        if !draw.is_finite() || !(0.0..1.0).contains(&draw) {
            return Err(PhotonError::Value(
                "photon uniforms must be finite and in [0, 1)",
            ));
        }
        self.cursor += 1;
        self.count += 1;
        Ok(draw)
    }
}

/// `np.dot(x, x)` for a 3-vector: the OpenBLAS `ddot` FMA chain
/// `fma(x2, x2, fma(x1, x1, x0*x0))` (see the module notes).
pub(crate) fn blas_dot3_squared(x: [f64; 3]) -> f64 {
    let inner = fma(Site::BlasDot, x[1], x[1], x[0] * x[0]);
    fma(Site::BlasDot, x[2], x[2], inner)
}

/// `np.linalg.norm(x)` for a 3-vector: `sqrt(x.dot(x))` through BLAS.
pub(crate) fn blas_norm3(x: [f64; 3]) -> f64 {
    blas_dot3_squared(x).sqrt()
}

/// `np.cross(a, b)` for 3-vectors: plain products and differences (no FMA).
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `np.maximum(a, b)` on scalars: `b` only when strictly greater, NaN propagates.
pub(crate) fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// `np.max` over a slice, NaN-propagating.
pub(crate) fn np_max(values: &[f64]) -> f64 {
    let mut result = values[0];
    for &value in &values[1..] {
        result = np_maximum(result, value);
    }
    result
}

/// Scalar `x ** 2`: the libm `pow(x, 2.0)` that Python computes for float and
/// `np.float64` scalars (differs from `x * x` in about 0.13% of doubles).
///
/// The exponent goes through `std::hint::black_box` so LLVM cannot fold the
/// `powf` into a multiply. Array `a ** 2` in NumPy *is* `a * a` and must not
/// use this.
pub(crate) fn pow2(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

/// `np.clip(x, lo, hi)`: the ternary ufunc loop (`x < lo` -> `lo`, `x > hi` ->
/// `hi`, else `x`; NaN passes through as NaN).
pub(crate) fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// `np.interp(query, nodes, values)` on an ascending knot table: NumPy's
/// compiled loop, including its FMA-contracted interior expression, exact
/// knots, clamped ends and NaN fallbacks.
pub(crate) fn np_interp(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    if nodes.len() == 1 {
        return values[0];
    }
    if query.is_nan() {
        return query;
    }
    let upper = nodes.partition_point(|&node| node <= query);
    if upper == 0 {
        return values[0];
    }
    let lo = upper - 1;
    if upper == nodes.len() || nodes[lo] == query {
        return values[lo];
    }
    let slope = (values[upper] - values[lo]) / (nodes[upper] - nodes[lo]);
    let mut value = fma(Site::NumpyInterp, slope, query - nodes[lo], values[lo]);
    if value.is_nan() {
        value = fma(
            Site::NumpyInterp,
            slope,
            query - nodes[upper],
            values[upper],
        );
        if value.is_nan() && values[lo] == values[upper] {
            value = values[lo];
        }
    }
    value
}

/// Python scalar float division `a / b`: a zero denominator raises
/// `ZeroDivisionError` instead of producing an infinity.
///
/// # Errors
/// Returns [`PhotonError::ZeroDivision`] when `b` is zero.
pub(crate) fn py_div(a: f64, b: f64) -> Result<f64, PhotonError> {
    if b == 0.0 {
        Err(PhotonError::ZeroDivision)
    } else {
        Ok(a / b)
    }
}

/// `photon_sampling.incident_ray`: validate the scalar energy [eV] and the
/// finite unit direction, and return the direction as `[f64; 3]`.
///
/// # Errors
/// Returns the `ValueError` of an energy outside the EPDL domain or an
/// invalid direction.
pub fn incident_ray(energy_ev: f64, direction: &[f64]) -> Result<[f64; 3], PhotonError> {
    if !energy_ev.is_finite() || !(EPDL_E_MIN_EV..=EPDL_E_MAX_EV).contains(&energy_ev) {
        return Err(PhotonError::Value(
            "photon energy is outside the EPDL domain",
        ));
    }
    if direction.len() != 3 || direction.iter().any(|value| !value.is_finite()) {
        return Err(PhotonError::Value(
            "incident direction must have shape (3,) and be finite",
        ));
    }
    let ray = [direction[0], direction[1], direction[2]];
    // np.isclose(np.linalg.norm(ray), 1, rtol=0, atol=1e-12); the ray is
    // finite, so the norm cannot be NaN and `>` matches the negated `<=`.
    if (blas_norm3(ray) - 1.0).abs() > 1e-12 {
        return Err(PhotonError::Value(
            "incident direction must be a unit vector",
        ));
    }
    Ok(ray)
}

/// `photon_sampling.cumulative_weights`: the running sum of finite
/// non-negative categorical weights with a positive finite total.
///
/// # Errors
/// Returns the `ValueError` of an empty, non-finite, negative or zero-total
/// weight vector.
pub fn cumulative_weights(weights: &[f64]) -> Result<Vec<f64>, PhotonError> {
    if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(PhotonError::Value(
            "interaction weights must be finite and non-negative",
        ));
    }
    let mut cumulative = Vec::with_capacity(weights.len());
    let mut accumulator = weights[0];
    cumulative.push(accumulator);
    for &weight in &weights[1..] {
        accumulator += weight;
        cumulative.push(accumulator);
    }
    let total = cumulative[cumulative.len() - 1];
    if !total.is_finite() || total <= 0.0 {
        return Err(PhotonError::Value(
            "interaction weights must have a positive finite total",
        ));
    }
    Ok(cumulative)
}

/// `np.nextafter(x, 0.0)`: the adjacent float toward zero, sign-preserving.
pub(crate) fn nextafter_zero(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x > 0.0 {
        f64::from_bits(x.to_bits() - 1)
    } else {
        f64::from_bits(x.to_bits() + 1)
    }
}

/// `photon_sampling.select_interval`: strict inverse CDF, including zero
/// weights and the last representable draw (`side="right"` is
/// `partition_point` with `<=`).
///
/// # Errors
/// Returns the `IndexError` of an empty cumulative vector (`cumulative[-1]`).
pub fn select_interval(cumulative: &[f64], draw: f64) -> Result<usize, PhotonError> {
    let total = *cumulative.last().ok_or(PhotonError::Index(
        "index -1 is out of bounds for axis 0 with size 0",
    ))?;
    let threshold = py_min(draw * total, nextafter_zero(total));
    Ok(cumulative.partition_point(|&value| value <= threshold))
}

/// `photon_sampling.scatter_direction`: rotate by `delta = 1 - cos(theta)`
/// and `azimuth` [rad] about a unit ray. Returns the rotated direction and
/// its transverse unit azimuth vector.
///
/// Validation: photon-compton-scattering, photon-rayleigh-scattering,
///     photon-photoelectric-sampling
pub fn scatter_direction(ray: [f64; 3], delta: f64, azimuth: f64) -> ([f64; 3], [f64; 3]) {
    // axis = np.eye(3)[np.argmin(np.abs(ray))]: first minimum wins.
    let mut axis_index = 0;
    let mut axis_abs = ray[0].abs();
    for (index, component) in ray.iter().enumerate().skip(1) {
        let value = component.abs();
        if value < axis_abs {
            axis_abs = value;
            axis_index = index;
        }
    }
    let mut axis = [0.0; 3];
    axis[axis_index] = 1.0;

    let mut tangent = cross3(ray, axis);
    let tangent_norm = blas_norm3(tangent);
    for component in &mut tangent {
        *component /= tangent_norm;
    }

    let ray_cross_tangent = cross3(ray, tangent);
    // NumPy calls libm's cos and sin separately; a merged sincos differs.
    let cosine = libm_cos(azimuth);
    let sine_azimuth = libm_sin(azimuth);
    let mut transverse = [0.0; 3];
    for index in 0..3 {
        transverse[index] = cosine * tangent[index] + sine_azimuth * ray_cross_tangent[index];
    }

    let sine = (delta * (2.0 - delta)).sqrt();
    let mut direction = [0.0; 3];
    for index in 0..3 {
        direction[index] = ray[index] * (1.0 - delta) + transverse[index] * sine;
    }
    (direction, transverse)
}

/// `photon_sampling.clipped_factor_table`: restrict a lin-lin table to
/// `[0, limit]`, retaining its final partial interval.
///
/// # Errors
/// Returns the `IndexError` of an empty clipped grid (`grid[-1]`) or the
/// `ValueError` of non-finite or negative factors.
pub fn clipped_factor_table(
    x: &[f64],
    values: &[f64],
    limit: f64,
) -> Result<(Vec<f64>, Vec<f64>), PhotonError> {
    let stop = x.partition_point(|&node| node <= limit);
    let mut grid: Vec<f64> = x[..stop].to_vec();
    let mut factor: Vec<f64> = values[..stop].to_vec();
    let last = grid.last().ok_or(PhotonError::Index(
        "index -1 is out of bounds for axis 0 with size 0",
    ))?;
    if *last < limit {
        grid.push(limit);
        factor.push(np_interp(limit, x, values));
    }
    if factor.iter().any(|f| !f.is_finite() || *f < 0.0) {
        return Err(PhotonError::Value(
            "scattering factors must be finite and non-negative",
        ));
    }
    Ok((grid, factor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiative::py_max;
    use pyrite_reference::with_mask;

    #[test]
    fn constants_keep_the_python_bit_patterns() {
        assert_eq!(MAX_REJECTIONS, 100_000);
        assert_eq!(EPDL_E_MIN_EV.to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(EPDL_E_MAX_EV.to_bits(), 0x4237_4876_e800_0000);
        assert_eq!(HC_EV_ANG.to_bits(), 0x40c8_3735_bc01_a36e);
        assert_eq!(ALPHA_FS.to_bits(), 0x3f7d_e3d4_2a6d_3ac5);
        assert_eq!(M_E_EV.to_bits(), 0x411f_305b_cccc_cccd);
    }

    #[test]
    fn uniform_draws_validate_and_count() {
        let mut draws = UniformDraws::new(&[0.0, 0.5, f64::NAN]);
        assert_eq!(draws.next_draw().unwrap(), 0.0);
        assert_eq!(draws.next_draw().unwrap(), 0.5);
        assert_eq!(draws.count, 2);
        assert_eq!(
            draws.next_draw().unwrap_err(),
            PhotonError::Value("photon uniforms must be finite and in [0, 1)")
        );
        let mut draws = UniformDraws::new(&[1.0]);
        assert_eq!(
            draws.next_draw().unwrap_err(),
            PhotonError::Value("photon uniforms must be finite and in [0, 1)")
        );
        let mut draws = UniformDraws::new(&[]);
        assert_eq!(
            draws.next_draw().unwrap_err(),
            PhotonError::Value("photon uniform sequence exhausted or contains a non-scalar")
        );
    }

    #[test]
    fn select_interval_matches_searchsorted_right() {
        let cumulative = cumulative_weights(&[0.0, 1.0, 0.0, 3.0]).unwrap();
        assert_eq!(select_interval(&cumulative, 0.0).unwrap(), 1);
        assert_eq!(
            select_interval(&cumulative, f64::from_bits(0x3fefffffffffffff)).unwrap(),
            3
        );
        assert!(select_interval(&[], 0.5).is_err());
    }

    #[test]
    fn clipped_factor_table_appends_the_partial_interval() {
        with_mask(Site::NumpyInterp.bit(), || {
            let (grid, factor) =
                clipped_factor_table(&[0.0, 1.0, 2.0], &[4.0, 2.0, 8.0], 1.5).unwrap();
            assert_eq!(grid, vec![0.0, 1.0, 1.5]);
            // np.interp(1.5, x, values) = fma(6.0, 0.5, 2.0) = 5.0
            assert_eq!(factor, vec![4.0, 2.0, 5.0]);
            assert!(clipped_factor_table(&[1.0], &[1.0], 0.5).is_err());
            assert!(clipped_factor_table(&[0.0], &[-1.0], 1.0).is_err());
        });
    }

    #[test]
    fn scatter_direction_preserves_the_ray_at_zero_delta() {
        with_mask(Site::BlasDot.bit(), || {
            let ray = [1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0];
            let (direction, transverse) = scatter_direction(ray, 0.0, 0.7);
            assert_eq!(direction, ray);
            assert!((blas_norm3(transverse) - 1.0).abs() < 1e-15);
        });
    }

    #[test]
    fn py_min_max_keep_first_argument_on_ties_and_nan() {
        assert_eq!(py_min(0.0, -0.0), 0.0);
        assert_eq!(py_min(-0.0, 0.0), -0.0);
        assert!(py_max(f64::NAN, 0.0).is_nan());
        assert_eq!(py_max(1.0, f64::NAN), 1.0);
    }
}
