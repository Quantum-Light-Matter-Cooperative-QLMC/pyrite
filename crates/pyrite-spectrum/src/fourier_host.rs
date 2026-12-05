//! Host (CPU) Fourier-domain kernels
//! (`montecarlo/spectrum/cxr/_fourier_host.py`).
//!
//! `_es_spread`, `_es_interp`, `_direct_rectangles` and `_node_sum_blocks` are
//! ported with the Python operation order kept expression for expression.
//! Numba lowers `float * complex` to the general complex multiply with the
//! float promoted to `(f, +0.0)` — `re = f*c.re - 0.0*c.im`,
//! `im = f*c.im + 0.0*c.re` (bit-checked against Numba, including signed
//! zeros) — so the complex helpers below write those `0.0 *` terms out.
//! Numba lowers float `%` to CPython's `fmod` plus sign fixup (sign of the
//! divisor), mirrored by [`py_fmod`]; integer `%` with a positive divisor is
//! `rem_euclid`; `np.searchsorted(..., side="right")` is
//! `partition_point(|o| o <= m)`; `int(np.ceil(x))` is the host `fptosi` cast.
//!
//! `prange` classification (all `parallel=True` loops of this module), each
//! run through the `parallel::for_each_*` helpers over disjoint output slices
//! (cached rayon pool at `threads > 1`, plain iterator inline at
//! `threads <= 1`):
//!
//! * `_es_interp` runs `prange` over the points `k`; every iteration writes
//!   only its own `out[k]`, so the result is bit-exact for any thread count;
//! * `_direct_rectangles` runs `prange` over the `(rectangle, mode)` items
//!   `m`; every iteration writes only its own `scratch[m]`, and the serial
//!   second loop adds the scratch slots into `out` in rectangle order — the
//!   serial sum's order — so the result never depends on the thread count;
//!   the scratch loop runs through `parallel::for_each_mut` (pool at
//!   `threads > 1`, inline at `threads <= 1`), the add-back loop stays serial;
//! * `_node_sum_blocks` runs `prange` over the line blocks `b`; every
//!   iteration writes only its own `partial[b]` row, and the caller sums
//!   `partial` over axis 0 in block order, so the result is bit-exact for
//!   any thread count (also exercised with `NUMBA_NUM_THREADS=1`);
//! * `_es_spread` is serial (`nogil`, no `prange`).
//!
//! `threads <= 1` runs each loop inline without a pool.
//!
//! Validation: cxr-line-fourier-reduction

use crate::cpu_reduce::{C64, PI};
use crate::parallel::{for_each_chunks_mut, for_each_mut};

/// `_NODE_SUM_BLOCK` = 1 << 16: lines per `partial` row of `_node_sum_blocks`.
pub const NODE_SUM_BLOCK: i64 = 1 << 16;
/// Series/closed-form switch of `_node_sum_blocks`: `abs(x) < 0.2`.
pub const SERIES_SWITCH: f64 = f64::from_bits(0x3FC9_9999_9999_999A);
/// `2 / 10395`: `csc^2` tail-series coefficient of the `x^8` term.
pub const C2_10395: f64 = f64::from_bits(0x3F29_37E1_1175_F095);
/// `1382 / 58046625`: `csc^2` tail-series coefficient of the `y * x^6` term.
pub const C1382_58046625: f64 = f64::from_bits(0x3EF8_F708_069D_B4EF);
/// `4 / 1403325`: `csc^2` tail-series coefficient of the `y^2 * x^4` term.
pub const C4_1403325: f64 = f64::from_bits(0x3EC7_E921_3FF6_7620);
/// `1 / 3`: leading coefficient of the `csc^2 - 1/x^2` series.
pub const C1_3: f64 = f64::from_bits(0x3FD5_5555_5555_5555);
/// `1 / 15`: `csc^2 - 1/x^2` series coefficient of `y`.
pub const C1_15: f64 = f64::from_bits(0x3FB1_1111_1111_1111);
/// `2 / 189`: `csc^2 - 1/x^2` series coefficient of `y^2`.
pub const C2_189: f64 = f64::from_bits(0x3F85_AC05_6B01_5AC0);
/// `1 / 675`: `csc^2 - 1/x^2` series coefficient of `y^3`.
pub const C1_675: f64 = f64::from_bits(0x3F58_45C8_A0CE_5129);

/// Input-validation error of a host-Fourier kernel; the `pyrite-py` binding
/// maps it to a `ValueError`.
#[derive(Debug)]
pub enum FourierHostError {
    /// Line arrays of different lengths.
    LineArrayLengths,
    /// `sources` is not a `(2, n)` array.
    SourcesShape,
    /// `grid` does not hold `2 * n_fine` entries, or `n_fine` is not positive.
    FineGridInvalid,
    /// `out` does not match the point count.
    OutLength,
    /// `rectangles` is not an `(n, 4)` array.
    RectanglesShape,
    /// A rectangle holds a negative or inverted range, or reaches outside the
    /// line/out arrays.
    RectanglesInvalid,
    /// `partial` does not match the block/node shape.
    PartialShape,
}

impl FourierHostError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::LineArrayLengths => "line arrays must share one length",
            Self::SourcesShape => "sources must be a (2, n) array",
            Self::FineGridInvalid => "grid must be a (2, n_fine) array with n_fine > 0",
            Self::OutLength => "out must hold one entry per point",
            Self::RectanglesShape => "rectangles must be an (n, 4) array",
            Self::RectanglesInvalid => {
                "rectangles must hold ascending (j0, j1, lo, hi) within the line and out arrays"
            }
            Self::PartialShape => "partial must be a (n_blocks, n_nodes) array",
        }
    }
}

impl core::fmt::Display for FourierHostError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for FourierHostError {}

/// Numba's `np.int64(float)` cast: `llvm.fptosi`, whose machine semantics
/// differ by host. On x86-64 it is `cvttsd2si` (truncate toward zero; the
/// "integer indefinite" `i64::MIN` for NaN and out-of-range), on aarch64 it
/// is `fcvtzs` (truncate toward zero; saturating, NaN maps to 0), which is
/// exactly Rust's `as` cast. Same helper as `vector_sin`'s private twin.
#[cfg(target_arch = "x86_64")]
fn fptosi(x: f64) -> i64 {
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if x.is_nan() || x >= TWO_POW_63 || x < -TWO_POW_63 {
        i64::MIN
    } else {
        x as i64
    }
}

/// Numba's `np.int64(float)` cast on aarch64 (`fcvtzs`): see the x86-64 twin.
#[cfg(not(target_arch = "x86_64"))]
fn fptosi(x: f64) -> i64 {
    x as i64
}

/// Python/Numba float `x % y` for `y != 0`: `fmod` plus the sign fixup of
/// CPython's `float_rem` as Numba's `real_divmod` lowers it (nonzero remainder
/// takes the divisor's sign, a zero remainder becomes the divisor's signed
/// zero; NaN passes through).
fn py_fmod(x: f64, y: f64) -> f64 {
    let mut m = x % y; // `frem`
    if m != 0.0 {
        if (y < 0.0) != (m < 0.0) {
            m += y;
        }
    } else if y < 0.0 {
        m = -0.0;
    } else {
        m = 0.0;
    }
    m
}

/// `float * complex` as Numba lowers it: the float is promoted to `(f, +0.0)`
/// and the general complex multiply runs, so the `0.0 *` terms are real.
fn cmul_real(f: f64, c: C64) -> C64 {
    C64 {
        re: f * c.re - 0.0 * c.im,
        im: f * c.im + 0.0 * c.re,
    }
}

/// `complex + complex`: componentwise, as Numba lowers it.
fn cadd(a: C64, b: C64) -> C64 {
    C64 {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}

/// `2 * n_fine` without overflow, or `None`.
fn two_n_fine(n_fine: i64) -> Option<usize> {
    usize::try_from(n_fine).ok()?.checked_mul(2)
}

/// `_es_spread`: ES kernel spreading of the two source rows onto the fine grid.
///
/// Numba twin: `cxr/_fourier_host.py::_es_spread`
/// (`@njit(cache=True, nogil=True)`, no `prange`). Serial loop; ported
/// directly. `sources` is the row-major `(2, n)` complex array, `grid` the
/// row-major `(2, n_fine)` complex array updated in place.
///
/// Validation: cxr-line-fourier-reduction
pub fn es_spread(
    x: &[f64],
    sources: &[C64],
    n_fine: i64,
    width: i64,
    beta: f64,
    grid: &mut [C64],
) -> Result<(), FourierHostError> {
    let n = x.len();
    if sources.len() != n.checked_mul(2).ok_or(FourierHostError::SourcesShape)? {
        return Err(FourierHostError::SourcesShape);
    }
    if n_fine <= 0 || grid.len() != two_n_fine(n_fine).ok_or(FourierHostError::FineGridInvalid)? {
        return Err(FourierHostError::FineGridInvalid);
    }
    let n_fine_us = n_fine as usize;
    let two_pi = 2.0 * PI;
    let step = two_pi / n_fine as f64;
    let half = 0.5 * width as f64;
    for k in 0..n {
        let xk = py_fmod(x[k], two_pi);
        let u = xk / step;
        let l0 = fptosi((u - half).ceil());
        for p in 0..width {
            let index = l0.wrapping_add(p);
            let z = (index as f64 - u) / half;
            let arg = 1.0 - z * z;
            if arg <= 0.0 {
                continue;
            }
            let phi = (beta * (arg.sqrt() - 1.0)).exp();
            let gi = index.rem_euclid(n_fine) as usize;
            grid[gi] = cadd(grid[gi], cmul_real(phi, sources[k]));
            grid[n_fine_us + gi] = cadd(grid[n_fine_us + gi], cmul_real(phi, sources[n + k]));
        }
    }
    Ok(())
}

/// `_es_interp`: ES kernel interpolation of the fine grid at each point.
///
/// Numba twin: `cxr/_fourier_host.py::_es_interp`
/// (`@njit(parallel=True, cache=True)`, no `fastmath`). The `prange` over
/// points runs through `parallel::for_each_mut` — a cached rayon pool when
/// `threads > 1`, a plain iterator on the calling thread when `threads <= 1`:
/// each iteration writes only its own `out[k]`, so no value is reduced across
/// iterations and the result is bit-identical for any thread count. `grid`
/// holds `n_fine` complex entries, `out` one per point.
///
/// Validation: cxr-line-fourier-reduction
pub fn es_interp(
    x: &[f64],
    grid: &[C64],
    width: i64,
    beta: f64,
    out: &mut [C64],
    threads: usize,
) -> Result<(), FourierHostError> {
    let n_fine = grid.len() as i64;
    if n_fine <= 0 {
        return Err(FourierHostError::FineGridInvalid);
    }
    if out.len() != x.len() {
        return Err(FourierHostError::OutLength);
    }
    let two_pi = 2.0 * PI;
    let step = two_pi / n_fine as f64;
    let half = 0.5 * width as f64;
    for_each_mut(threads, out, |k, out_k| {
        let u = py_fmod(x[k], two_pi) / step;
        let l0 = fptosi((u - half).ceil());
        let mut acc = C64 { re: 0.0, im: 0.0 };
        for p in 0..width {
            let index = l0.wrapping_add(p);
            let z = (index as f64 - u) / half;
            let arg = 1.0 - z * z;
            if arg <= 0.0 {
                continue;
            }
            let phi = (beta * (arg.sqrt() - 1.0)).exp();
            acc = cadd(acc, cmul_real(phi, grid[index.rem_euclid(n_fine) as usize]));
        }
        *out_k = acc;
    });
    Ok(())
}

/// `_direct_rectangles`: exact triangle moments of small mode rectangles.
///
/// Numba twin: `cxr/_fourier_host.py::_direct_rectangles`
/// (`@njit(parallel=True, cache=True)`, no `fastmath`). The `prange` over the
/// `(rectangle, mode)` items runs through `parallel::for_each_mut` — a cached
/// rayon pool when `threads > 1`, a plain iterator inline when `threads <= 1`:
/// each iteration writes only its own `scratch[m]`, and the serial second loop
/// adds the scratch slots into `out` in rectangle order — the serial sum's
/// order — so the result never depends on the thread count; the add-back loop
/// stays serial.
/// `rectangles` is the row-major `(n, 4)` int64 array of `(j0, j1, lo, hi)`,
/// `out` the complex array of at least `max(j1)` entries updated in place.
///
/// Validation: cxr-line-fourier-reduction
pub fn direct_rectangles(
    phase: &[f64],
    constant: &[f64],
    linear: &[f64],
    rectangles: &[i64],
    dt: f64,
    out: &mut [C64],
    threads: usize,
) -> Result<(), FourierHostError> {
    let n_lines = phase.len();
    if constant.len() != n_lines || linear.len() != n_lines {
        return Err(FourierHostError::LineArrayLengths);
    }
    if !rectangles.len().is_multiple_of(4) {
        return Err(FourierHostError::RectanglesShape);
    }
    let n = rectangles.len() / 4;
    let mut offsets = vec![0i64; n + 1];
    for r in 0..n {
        let (j0, j1, l0, l1) = (
            rectangles[4 * r],
            rectangles[4 * r + 1],
            rectangles[4 * r + 2],
            rectangles[4 * r + 3],
        );
        if j0 < 0 || j1 < j0 || l0 < 0 || l1 < l0 || l1 > n_lines as i64 || j1 > out.len() as i64 {
            return Err(FourierHostError::RectanglesInvalid);
        }
        offsets[r + 1] = offsets[r]
            .checked_add(j1)
            .and_then(|v| v.checked_sub(j0))
            .ok_or(FourierHostError::RectanglesInvalid)?;
    }
    let total = offsets[n];
    if total < 0 {
        return Err(FourierHostError::RectanglesInvalid);
    }
    let mut scratch = vec![
        C64 { re: 0.0, im: 0.0 };
        usize::try_from(total)
            .map_err(|_| FourierHostError::RectanglesInvalid)?
    ];
    for_each_mut(threads, &mut scratch, |m, slot| {
        // `total` was validated non-negative and `usize`-convertible, so
        // the `usize` index converts back to `i64` exactly.
        let m = m as i64;
        // `np.searchsorted(offsets, m, side="right") - 1`.
        let r = offsets.partition_point(|&o| o <= m) - 1;
        let j0 = rectangles[4 * r];
        let l0 = rectangles[4 * r + 2];
        let l1 = rectangles[4 * r + 3];
        let j = j0.wrapping_add(m).wrapping_sub(offsets[r]);
        let mut re0 = 0.0;
        let mut im0 = 0.0;
        let mut re1 = 0.0;
        let mut im1 = 0.0;
        for k in l0 as usize..l1 as usize {
            let angle = -(j as f64) * phase[k];
            let c = angle.cos();
            let s = angle.sin();
            re0 += constant[k] * c;
            im0 += constant[k] * s;
            re1 += linear[k] * c;
            im1 += linear[k] * s;
        }
        let dtj = dt * (j as f64);
        *slot = C64 {
            re: re0 - dtj * re1,
            im: im0 - dtj * im1,
        };
    });
    // Serial add-back in rectangle order (the serial sum's order).
    for r in 0..n {
        let j0 = rectangles[4 * r];
        let j1 = rectangles[4 * r + 1];
        let base = offsets[r].wrapping_sub(j0);
        for j in j0..j1 {
            let idx = base.wrapping_add(j) as usize;
            out[j as usize] = cadd(out[j as usize], scratch[idx]);
        }
    }
    Ok(())
}

/// `_node_sum_blocks`: per-block `sum_l q_l (csc^2 x - 1/x^2)` partial sums.
///
/// Numba twin: `cxr/_fourier_host.py::_node_sum_blocks`
/// (`@njit(parallel=True, cache=True)`, no `fastmath`). The `prange` over
/// blocks runs through `parallel::for_each_chunks_mut` (cached pool at
/// `threads > 1`, plain iterator inline at `threads <= 1`): each iteration
/// writes only its own `partial[b]` row, and the caller sums `partial` over
/// axis 0 in block order, so the result is bit-identical for any thread count
/// (the parity test also runs under `NUMBA_NUM_THREADS=1`). `partial` is the
/// row-major `(n_blocks, n_nodes)` array filled in place, with
/// `n_blocks = ceil(E.len() / NODE_SUM_BLOCK)`.
///
/// Validation: cxr-line-fourier-reduction
pub fn node_sum_blocks(
    e: &[f64],
    q: &[f64],
    nodes: &[f64],
    scale: f64,
    partial: &mut [f64],
    threads: usize,
) -> Result<(), FourierHostError> {
    if e.len() != q.len() {
        return Err(FourierHostError::LineArrayLengths);
    }
    let n_blocks = e.len().div_ceil(NODE_SUM_BLOCK as usize);
    if partial.len()
        != n_blocks
            .checked_mul(nodes.len())
            .ok_or(FourierHostError::PartialShape)?
    {
        return Err(FourierHostError::PartialShape);
    }
    // `nodes.is_empty()` leaves `partial` empty and the block loop a no-op; the
    // helper treats a zero chunk size as a no-op (`chunks_mut(0)` would panic).
    for_each_chunks_mut(threads, partial, nodes.len(), |b, row| {
        let lo = (b as i64).wrapping_mul(NODE_SUM_BLOCK);
        let hi = lo.wrapping_add(NODE_SUM_BLOCK).min(e.len() as i64);
        for (i, slot) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for k in lo as usize..hi as usize {
                let x = scale * (nodes[i] - e[k]);
                let y = x * x;
                let g = if x.abs() < SERIES_SWITCH {
                    let tail = C2_10395 + y * (C1382_58046625 + y * C4_1403325);
                    C1_3 + y * (C1_15 + y * (C2_189 + y * (C1_675 + y * tail)))
                } else {
                    let sx = x.sin();
                    1.0 / (sx * sx) - 1.0 / y
                };
                acc += q[k] * g;
            }
            *slot = acc;
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_hold_the_python_bits() {
        assert_eq!(NODE_SUM_BLOCK, 1 << 16);
        assert_eq!(SERIES_SWITCH.to_bits(), 0x3FC9_9999_9999_999A);
        assert_eq!(C2_10395.to_bits(), 0x3F29_37E1_1175_F095);
        assert_eq!(C1382_58046625.to_bits(), 0x3EF8_F708_069D_B4EF);
        assert_eq!(C4_1403325.to_bits(), 0x3EC7_E921_3FF6_7620);
        assert_eq!(C1_3.to_bits(), 0x3FD5_5555_5555_5555);
        assert_eq!(C1_15.to_bits(), 0x3FB1_1111_1111_1111);
        assert_eq!(C2_189.to_bits(), 0x3F85_AC05_6B01_5AC0);
        assert_eq!(C1_675.to_bits(), 0x3F58_45C8_A0CE_5129);
        assert_eq!(PI.to_bits(), 0x4009_21FB_5444_2D18);
        assert_eq!(2.0 * PI, f64::from_bits(0x4019_21FB_5444_2D18));
    }

    #[test]
    fn py_fmod_follows_python_semantics() {
        let two_pi = 2.0 * PI;
        // fmod plus sign fixup: the remainder takes the divisor's sign.
        assert_eq!(py_fmod(-1.0, two_pi), two_pi - 1.0);
        assert_eq!(py_fmod(1.0, two_pi), 1.0);
        assert_eq!(py_fmod(two_pi, two_pi).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_fmod(-two_pi, two_pi).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_fmod(7.0 * two_pi, two_pi).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_fmod(-7.0 * two_pi, two_pi).to_bits(), 0.0_f64.to_bits());
        // A zero remainder becomes the divisor's signed zero.
        assert_eq!(py_fmod(-0.0, two_pi).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_fmod(0.0, two_pi).to_bits(), 0.0_f64.to_bits());
        assert!(py_fmod(f64::NAN, two_pi).is_nan());
        assert!(py_fmod(f64::INFINITY, two_pi).is_nan());
    }

    #[test]
    fn complex_helpers_match_numbas_promoted_multiply() {
        let c = C64 { re: -0.0, im: 3.0 };
        let got = cmul_real(-1.5, c);
        // re = -1.5 * -0.0 - 0.0 * 3.0 = 0.0 - 0.0 = 0.0; im = -1.5 * 3.0 + 0.0 * -0.0
        assert_eq!(got.re.to_bits(), (0.0_f64).to_bits());
        assert_eq!(got.im, -4.5 + 0.0 * -0.0);
        let sum = cadd(C64 { re: 1.0, im: -0.0 }, C64 { re: -0.0, im: 2.0 });
        assert_eq!(sum.re.to_bits(), 1.0_f64.to_bits());
        assert_eq!(sum.im, 2.0);
    }

    #[test]
    fn node_sum_blocks_series_and_closed_form() {
        // scale = 1: x = node - E. node = 0.2 hits the switch exactly (closed
        // form), its predecessor below hits the series.
        let e = [0.0, 1.0];
        let q = [1.0, 2.0];
        let nodes = [0.2, 0.199_999_999_999_999_98, 0.5];
        let mut partial = [0.0; 3];
        node_sum_blocks(&e, &q, &nodes, 1.0, &mut partial, 1).unwrap();
        let x = 0.2_f64;
        let g_closed = 1.0 / (x.sin() * x.sin()) - 1.0 / (x * x);
        let x1 = 0.2_f64 - 1.0;
        let g1 = 1.0 / (x1.sin() * x1.sin()) - 1.0 / (x1 * x1);
        assert_eq!(partial[0], 1.0 * g_closed + 2.0 * g1);
        let x0 = 0.199_999_999_999_999_98_f64;
        let y = x0 * x0;
        let tail = C2_10395 + y * (C1382_58046625 + y * C4_1403325);
        let g_series = C1_3 + y * (C1_15 + y * (C2_189 + y * (C1_675 + y * tail)));
        let x2 = x0 - 1.0;
        let g2 = 1.0 / (x2.sin() * x2.sin()) - 1.0 / (x2 * x2);
        assert_eq!(partial[1], 1.0 * g_series + 2.0 * g2);
        assert!(partial[2] != 0.0);
        // Any thread count gives bit-identical blocks (disjoint `partial[b]`).
        let mut par = [0.0; 3];
        node_sum_blocks(&e, &q, &nodes, 1.0, &mut par, 7).unwrap();
        assert_eq!(par, partial);
        // Bad partial shape is rejected, not panicked on.
        assert_eq!(
            node_sum_blocks(&e, &q, &nodes, 1.0, &mut [0.0; 2], 1)
                .unwrap_err()
                .message(),
            FourierHostError::PartialShape.message()
        );
    }

    #[test]
    fn direct_rectangles_rejects_out_of_range_rows() {
        let phase = [0.1, 0.2];
        let constant = [1.0, 1.0];
        let linear = [0.5, 0.5];
        let mut out = [C64 { re: 0.0, im: 0.0 }; 4];
        // j1 beyond out.
        let rects = [1, 5, 0, 2, 2, 3, 0, 1];
        assert_eq!(
            direct_rectangles(&phase, &constant, &linear, &rects, 0.1, &mut out, 1)
                .unwrap_err()
                .message(),
            FourierHostError::RectanglesInvalid.message()
        );
        // l1 beyond the line arrays.
        let rects = [1, 2, 0, 3];
        assert_eq!(
            direct_rectangles(&phase, &constant, &linear, &rects, 0.1, &mut out, 1)
                .unwrap_err()
                .message(),
            FourierHostError::RectanglesInvalid.message()
        );
        // A valid run is thread-count invariant (disjoint `scratch[m]`, serial
        // add-back in rectangle order).
        let rects = [0, 2, 0, 2, 1, 3, 0, 1];
        let mut seq = [C64 { re: 0.0, im: 0.0 }; 3];
        let mut par = [C64 { re: 0.0, im: 0.0 }; 3];
        direct_rectangles(&phase, &constant, &linear, &rects, 0.1, &mut seq, 1).unwrap();
        direct_rectangles(&phase, &constant, &linear, &rects, 0.1, &mut par, 7).unwrap();
        for (a, b) in seq.iter().zip(par.iter()) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
    }
}
