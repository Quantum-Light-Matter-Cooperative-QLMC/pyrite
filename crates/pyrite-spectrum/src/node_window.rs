//! Support-windowed incoherent node scoring kernels
//! (`montecarlo/spectrum/cxr/_node_window.py`).
//!
//! `_cluster_heads`, `_tail_value`, `_tail_correction`, `_sincsq_window_reduce`,
//! its fast-math twin `_sincsq_window_reduce_fast` and `_grouped_window_reduce`
//! are ported with the Python operation order kept expression for expression.
//!
//! `prange` classification (all `parallel=True` loops of this module), each
//! run through the `parallel::for_each_*` helpers over disjoint output slices
//! (cached rayon pool at `threads > 1`, plain iterator inline at
//! `threads <= 1`):
//!
//! * `_sincsq_window_reduce` and `_sincsq_window_reduce_fast` run `prange` over
//!   the chunk index `c`; every iteration writes only its own `out[c]` slab and
//!   its own per-iteration `buf`, and keeps every sum in per-iteration locals,
//!   so no value is reduced across iterations: bit-exact for any thread count;
//! * `_grouped_window_reduce` runs `prange` over `c` the same way, each
//!   iteration writing only `out[c]`: bit-exact for any thread count.
//!
//! `threads <= 1` runs the chunk loop inline without a pool, so the parity
//! test can pin the sequential path as well.
//!
//! `_sincsq_window_reduce_fast` is compiled by Numba with
//! `fast={"contract"}`, so LLVM may fuse any multiply feeding an add. That
//! kernel cannot be bit-exact and is ported as a bounded-parity kernel: every
//! source-visible `a * b + c` form of the sinc^2 evaluation (the inlined
//! `sinc2_fast` Horner chain and its final `d + s * (u * d)`) and of the tail
//! correction (`b[i] += -_tail_value(...)` and the inner `m4*inv + m3`,
//! `(m3 + m4*inv)*inv + m2` forms) plus the `out[i] += wt * b[i]` accumulation
//! uses the configured contraction policy where the Numba twin's
//! LLVM carries `contract` flags (checked by inspecting its IR). The measured
//! maximum relative difference against the Numba fast twin is far below the
//! 1e-12 parity budget (see the parity test). The chunk parallelism itself is
//! exact: each chunk writes only its own `out[c]` slab.
//!
//! Validation: node-support-window-tail

use pyrite_reference::{Site, fma};

use crate::cpu_reduce::{C64, PI};
use crate::parallel::for_each_chunks_mut;
use crate::vector_sin::{
    INVPI, PI_1, PI_2, PI_3, ROUND, U1, U2, U3, U4, U5, U6, U7, U8, U9, VECTOR_SIN_LIMIT,
    vector_sin_kernel, vector_sin_reduce,
};
use std::sync::Mutex;

/// `_CLUSTER_TOL` = 1.0e-3: maximum phase drift of a cluster member against
/// its representative. Pinned by its exact bit pattern.
pub const CLUSTER_TOL: f64 = f64::from_bits(0x3F50_624D_D2F1_A9FC);
/// The sinc^2 loop's exact-zero guard `1.0e-20`.
pub const ZERO_GUARD: f64 = f64::from_bits(0x3BC7_9CA1_0C92_4223);
/// `_MODE_CONV` = 0: window scored by convolution plus tail correction.
pub const MODE_CONV: i64 = 0;
/// `_MODE_DIRECT` = 1: full-grid reference plus the analytic tail outside.
pub const MODE_DIRECT: i64 = 1;
/// `_MODE_FAR` = 2: skipped here, deposited into the far tail instead.
pub const MODE_FAR: i64 = 2;

/// Input-validation error of a node-window kernel; the `pyrite-py` binding
/// maps it to a `ValueError`.
#[derive(Debug)]
pub enum NodeWindowError {
    /// Line arrays of different lengths.
    LineArrayLengths,
    /// `weights` is not an `(n_targets, n_lines)` array.
    WeightsShape,
    /// `mu` is not a `(3, n_lines)` array.
    MuShape,
    /// `bounds` is empty or holds a value outside `[0, n_lines]`.
    BoundsInvalid,
    /// A scored window reaches outside `E_grid`.
    WindowOutOfRange,
    /// `out` does not match the chunk/target/grid shape.
    OutShape,
    /// Row arrays of different lengths.
    RowArrayLengths,
    /// `coefs` is not an `(n_pol, n_rows)` array.
    CoefsShape,
    /// `starts` is empty, negative, decreasing, or beyond the row count.
    StartsInvalid,
    /// Flight arrays of different lengths.
    FlightArrayLengths,
    /// `mom` is not a `(3, n_flights)` array.
    MomShape,
    /// Grid arrays disagree with `E_grid`.
    GridLengths,
    /// A flight index lies outside `e_span`/`dom_span`.
    FlightOutOfRange,
}

impl NodeWindowError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::LineArrayLengths => "line arrays must share one length",
            Self::WeightsShape => "weights must be an (n_targets, n_lines) array",
            Self::MuShape => "mu must be a (3, n_lines) array",
            Self::BoundsInvalid => "bounds must be non-empty and within [0, n_lines]",
            Self::WindowOutOfRange => "a scored window lo..=hi must lie within E_grid",
            Self::OutShape => "out must be a (n_chunks, n_targets, n_E) array",
            Self::RowArrayLengths => "row arrays must share one length",
            Self::CoefsShape => "coefs must be an (n_pol, n_rows) array",
            Self::StartsInvalid => "starts must be non-decreasing and within the row count",
            Self::FlightArrayLengths => {
                "flight, kappa, lam, e_span and dom_span must share one length"
            }
            Self::MomShape => "mom must be a (3, n_flights) array",
            Self::GridLengths => "omega_grid and delta_omega_grid must match E_grid",
            Self::FlightOutOfRange => "flight values must index e_span and dom_span",
        }
    }
}

impl core::fmt::Display for NodeWindowError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for NodeWindowError {}

/// Python's `max(a, b)`: `b` when `b > a`, else `a` (NaN and -0.0 included).
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `_tail_value`: `(m2 + (m3 + m4 * inv) * inv) * inv * inv` with `inv = 1/x`.
///
/// Numba twin: `cxr/_node_window.py::_tail_value`
/// (`@njit(inline="always", cache=True)`, no `fastmath`).
///
/// Validation: node-support-window-tail
#[must_use]
pub fn tail_value(m2: f64, m3: f64, m4: f64, x: f64) -> f64 {
    let inv = 1.0 / x;
    (m2 + (m3 + m4 * inv) * inv) * inv * inv
}

/// `_tail_correction`: `-K` at window node `e` under convolution, else `0.0`.
///
/// Numba twin: `cxr/_node_window.py::_tail_correction`
/// (`@njit(inline="always", cache=True)`, no `fastmath`); `n_e` is unused there
/// as well and kept for signature fidelity.
///
/// Validation: node-support-window-tail
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn tail_correction(
    e: i64,
    node: i64,
    step: f64,
    mode: i64,
    m2: f64,
    m3: f64,
    m4: f64,
    _n_e: i64,
) -> f64 {
    if mode != MODE_CONV || e == node {
        return 0.0;
    }
    -tail_value(m2, m3, m4, e.wrapping_sub(node) as f64 * step)
}

/// `_cluster_heads`: indices where a new endpoint cluster starts.
///
/// Numba twin: `cxr/_node_window.py::_cluster_heads` (`@njit(cache=True)`, no
/// `prange`). Serial loop; ported directly.
///
/// Validation: node-support-window-tail
pub fn cluster_heads(
    flight: &[i64],
    kappa: &[f64],
    lam: &[f64],
    e_span: &[f64],
    dom_span: &[f64],
) -> Result<Vec<i64>, NodeWindowError> {
    let n = flight.len();
    if kappa.len() != n || lam.len() != n || e_span.len() != n || dom_span.len() != n {
        return Err(NodeWindowError::FlightArrayLengths);
    }
    for &f in flight {
        if f < 0 || f >= n as i64 {
            return Err(NodeWindowError::FlightOutOfRange);
        }
    }
    let mut heads = vec![0i64];
    let mut first = 0usize;
    for i in 1..n {
        let f = flight[i] as usize;
        let phase_drift =
            (kappa[i] - kappa[first]).abs() * e_span[f] + (lam[i] - lam[first]).abs() * dom_span[f];
        if flight[i] != flight[first] || phase_drift > CLUSTER_TOL {
            heads.push(i as i64);
            first = i;
        }
    }
    Ok(heads)
}

/// Shared window-range validation of the sinc^2 reducers: every scored window
/// (`mode != FAR`, `hi >= lo`) must lie inside `E_grid`, else Numba's slice
/// semantics would differ from a safe Rust slice.
fn check_windows(n_e: usize, lo: &[i64], hi: &[i64], mode: &[i64]) -> Result<(), NodeWindowError> {
    for j in 0..lo.len() {
        if mode[j] != MODE_FAR && hi[j] >= lo[j] && (lo[j] < 0 || hi[j] >= n_e as i64) {
            return Err(NodeWindowError::WindowOutOfRange);
        }
    }
    Ok(())
}

/// `a * b` without overflow, or `None`.
fn checked2(a: usize, b: usize) -> Option<usize> {
    a.checked_mul(b)
}

/// Shared bounds validation: every entry lies in `[0, n]` (the callers build
/// `bounds` from `_chunk_bounds`, which caps at `n`); empty `bounds` is the
/// no-op `prange(-1)` of the Numba twins and yields zero chunks.
fn check_bounds(bounds: &[i64], n: usize) -> Result<usize, NodeWindowError> {
    if bounds.iter().any(|&b| b < 0 || b > n as i64) {
        return Err(NodeWindowError::BoundsInvalid);
    }
    Ok(bounds.len().saturating_sub(1))
}

/// Window points processed per chunk of the `sin()` and fast-twin sinc^2
/// fills and the accumulation loops. The loops walk the window in
/// `LANES`-point chunks held in fixed-size arrays (`&[f64; LANES]`), so LLVM
/// unrolls the per-lane `for k in 0..LANES` bodies and SLP-vectorizes them
/// into NEON `*.2d` ops (two 128-bit lanes per op after unrolling; the
/// scalar remainder loop handles a tail shorter than `LANES`). The
/// per-element operations and their order are exactly the plain scalar
/// loop's, so every output bit is unchanged; only the grouping into chunks
/// is new.
const LANES: usize = 4;

/// The reduced arguments of [`fill_sincsq_vector_sin`]'s middle pass, one
/// slot per window point; grown on demand, never read before written.
struct SinScratch {
    r: Vec<f64>,
    tail: Vec<f64>,
    q: Vec<i64>,
}

impl SinScratch {
    fn new(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            tail: vec![0.0; n],
            q: vec![0; n],
        }
    }

    fn reserve(&mut self, n: usize) {
        if self.r.len() < n {
            *self = Self::new(n);
        }
    }
}

/// sinc^2 of one `LANES`-point window chunk on the `sin()` path (windows
/// reaching `VECTOR_SIN_LIMIT`). Per lane, exactly the scalar loop's
/// operations in the same order: `x = aj * (e - ej) / PI`, the exact-zero
/// guard `x == 0.0 -> ZERO_GUARD`, `y = PI * x`, `s = y.sin() / y`,
/// `b = s * s`.
#[inline(always)]
fn sincsq_lanes_sin(es: &[f64; LANES], aj: f64, ej: f64) -> [f64; LANES] {
    let mut x = [0.0f64; LANES];
    for k in 0..LANES {
        x[k] = aj * (es[k] - ej) / PI;
    }
    for xk in x.iter_mut() {
        if *xk == 0.0 {
            *xk = ZERO_GUARD;
        }
    }
    let mut b = [0.0f64; LANES];
    for k in 0..LANES {
        let y = PI * x[k];
        let s = y.sin() / y;
        b[k] = s * s;
    }
    b
}

/// sinc^2 of one `LANES`-point window chunk on the fast twin's contracted
/// path. Per lane, exactly the scalar loop's operations: `y = aj * (e - ej)`,
/// the zero guard `y == 0.0 -> PI * ZERO_GUARD`, then
/// `sinc2_fast_contracted(y)`.
#[inline(always)]
fn sincsq_lanes_fast(es: &[f64; LANES], aj: f64, ej: f64) -> [f64; LANES] {
    let mut b = [0.0f64; LANES];
    for k in 0..LANES {
        let mut y = aj * (es[k] - ej);
        if y == 0.0 {
            y = PI * ZERO_GUARD;
        }
        b[k] = sinc2_fast_contracted(y);
    }
    b
}

/// Fill `b` with the `vector_sin`-path sinc^2 of the window `es`. Per point
/// these are exactly the Numba loop's operations in the same order:
/// `x = aj * (e - ej) / PI`, the exact-zero guard `x == 0.0 -> ZERO_GUARD`,
/// `y = PI * x`, `s = vector_sin(y) / y`, `b = s * s`. Only the loop
/// structure differs: three passes over the window, the argument `y` into
/// `b`, [`vector_sin_reduce`] of `y` into `scratch`, then
/// [`vector_sin_kernel`], the division and the square back into `b`. Each
/// pass vectorizes into NEON `*.2d` ops with a short dependency chain, so
/// the core keeps more of them in flight than the one long chain of the
/// fused loop: 1.4x on one thread on the reducer's own `mos2_5mev` and
/// `layered` inputs, same bits. Kept out of line: inlined into the
/// reducer's chunk closure, LLVM ran out of vector registers and
/// re-broadcast 17 of the polynomial constants in every iteration of the
/// two passes, which cost most of the gain. Only the first
/// `min(es.len(), b.len())` entries of `b` are written.
#[inline(never)]
fn fill_sincsq_vector_sin(es: &[f64], b: &mut [f64], scratch: &mut SinScratch, aj: f64, ej: f64) {
    let n = es.len().min(b.len());
    scratch.reserve(n);
    let b = &mut b[..n];
    for (bi, &ei) in b.iter_mut().zip(&es[..n]) {
        let mut x = aj * (ei - ej) / PI;
        if x == 0.0 {
            x = ZERO_GUARD;
        }
        *bi = PI * x;
    }
    let rs = &mut scratch.r[..n];
    let tails = &mut scratch.tail[..n];
    let qs = &mut scratch.q[..n];
    for (((&arg, r), tail), q) in b
        .iter()
        .zip(rs.iter_mut())
        .zip(tails.iter_mut())
        .zip(qs.iter_mut())
    {
        (*r, *tail, *q) = vector_sin_reduce(arg);
    }
    for (((bi, &r), &tail), &q) in b.iter_mut().zip(rs.iter()).zip(tails.iter()).zip(qs.iter()) {
        let s = vector_sin_kernel(r, tail, q) / *bi;
        *bi = s * s;
    }
}

/// Fill `b` with the `sin()`-path sinc^2 of the window `es`, `LANES` points
/// at a time, then the scalar remainder (a window shorter than `LANES`, or
/// its last `< LANES` points). Only the first `min(es.len(), b.len())`
/// entries are written, like the `zip` loop it replaces.
fn fill_sincsq_sin(es: &[f64], b: &mut [f64], aj: f64, ej: f64) {
    let n = es.len().min(b.len());
    let mut rest_es = &es[..n];
    let mut rest_b = &mut b[..n];
    while rest_es.len() >= LANES {
        let (e, tail_es) = rest_es.split_first_chunk::<LANES>().unwrap();
        let (bc, tail_b) = rest_b.split_first_chunk_mut::<LANES>().unwrap();
        rest_es = tail_es;
        rest_b = tail_b;
        bc.copy_from_slice(&sincsq_lanes_sin(e, aj, ej));
    }
    for (bi, &ei) in rest_b.iter_mut().zip(rest_es.iter()) {
        let mut x = aj * (ei - ej) / PI;
        if x == 0.0 {
            x = ZERO_GUARD;
        }
        let y = PI * x;
        let s = y.sin() / y;
        *bi = s * s;
    }
}

/// Fill `b` with the fast twin's contracted sinc^2 of the window `es`; same
/// chunking as [`fill_sincsq_sin`].
fn fill_sincsq_fast(es: &[f64], b: &mut [f64], aj: f64, ej: f64) {
    let n = es.len().min(b.len());
    let mut rest_es = &es[..n];
    let mut rest_b = &mut b[..n];
    while rest_es.len() >= LANES {
        let (e, tail_es) = rest_es.split_first_chunk::<LANES>().unwrap();
        let (bc, tail_b) = rest_b.split_first_chunk_mut::<LANES>().unwrap();
        rest_es = tail_es;
        rest_b = tail_b;
        bc.copy_from_slice(&sincsq_lanes_fast(e, aj, ej));
    }
    for (bi, &ei) in rest_b.iter_mut().zip(rest_es.iter()) {
        let mut y = aj * (ei - ej);
        if y == 0.0 {
            y = PI * ZERO_GUARD;
        }
        *bi = sinc2_fast_contracted(y);
    }
}

/// Accumulate `wt * b` into the window `o`, `LANES` points at a time, then
/// the scalar remainder. Per point exactly `*o += wt * b` of the `zip` loop
/// it replaces (a multiply then an add; Rust never contracts them).
fn accumulate_window(o: &mut [f64], b: &[f64], wt: f64) {
    let n = o.len().min(b.len());
    let mut rest_o = &mut o[..n];
    let mut rest_b = &b[..n];
    while rest_o.len() >= LANES {
        let (oc, tail_o) = rest_o.split_first_chunk_mut::<LANES>().unwrap();
        let (bc, tail_b) = rest_b.split_first_chunk::<LANES>().unwrap();
        rest_o = tail_o;
        rest_b = tail_b;
        for k in 0..LANES {
            oc[k] += wt * bc[k];
        }
    }
    for (o_i, &b_i) in rest_o.iter_mut().zip(rest_b.iter()) {
        *o_i += wt * b_i;
    }
}

/// The fast twin's accumulation: per point exactly
/// `fma(Site::NumbaFastmath, wt, b, o)` of the `zip` loop it replaces.
fn accumulate_window_fast(o: &mut [f64], b: &[f64], wt: f64) {
    let n = o.len().min(b.len());
    let mut rest_o = &mut o[..n];
    let mut rest_b = &b[..n];
    while rest_o.len() >= LANES {
        let (oc, tail_o) = rest_o.split_first_chunk_mut::<LANES>().unwrap();
        let (bc, tail_b) = rest_b.split_first_chunk::<LANES>().unwrap();
        rest_o = tail_o;
        rest_b = tail_b;
        for k in 0..LANES {
            oc[k] = fma(Site::NumbaFastmath, wt, bc[k], oc[k]);
        }
    }
    for (o_i, &b_i) in rest_o.iter_mut().zip(rest_b.iter()) {
        *o_i = fma(Site::NumbaFastmath, wt, b_i, *o_i);
    }
}

/// `_sincsq_window_reduce`: per-chunk windowed `sinc^2` scoring with the tail
/// correction inside convolution windows and the analytic tail on direct rows.
///
/// Numba twin: `cxr/_node_window.py::_sincsq_window_reduce`
/// (`@njit(parallel=True, cache=True)`, no `fastmath`). The `prange` over
/// chunks runs through `parallel::for_each_chunks_mut` — a cached rayon pool
/// when `threads > 1`, a plain iterator on the calling thread when
/// `threads <= 1`: each chunk writes only its own `out[c]` slab, so no value
/// is reduced across iterations and the result is bit-identical for any
/// thread count.
///
/// `weights` is the row-major `(n_targets, n_lines)` array, `mu` the row-major
/// `(3, n_lines)` array, `out` the row-major `(n_chunks, n_targets, n_E)`
/// array updated in place.
///
/// Validation: node-support-window-tail
#[allow(clippy::too_many_arguments)]
pub fn sincsq_window_reduce(
    e_r: &[f64],
    a_width: &[f64],
    weights: &[f64],
    n_targets: usize,
    e_grid: &[f64],
    node: &[i64],
    lo: &[i64],
    hi: &[i64],
    mode: &[i64],
    mu: &[f64],
    step: f64,
    bounds: &[i64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), NodeWindowError> {
    let n_l = e_r.len();
    if a_width.len() != n_l
        || node.len() != n_l
        || lo.len() != n_l
        || hi.len() != n_l
        || mode.len() != n_l
    {
        return Err(NodeWindowError::LineArrayLengths);
    }
    if weights.len() != checked2(n_targets, n_l).ok_or(NodeWindowError::WeightsShape)? {
        return Err(NodeWindowError::WeightsShape);
    }
    if mu.len() != checked2(3, n_l).ok_or(NodeWindowError::MuShape)? {
        return Err(NodeWindowError::MuShape);
    }
    let n_e = e_grid.len();
    let n_chunks = check_bounds(bounds, n_l)?;
    let slab = checked2(n_targets, n_e).ok_or(NodeWindowError::OutShape)?;
    if out.len() != checked2(n_chunks, slab).ok_or(NodeWindowError::OutShape)? {
        return Err(NodeWindowError::OutShape);
    }
    check_windows(n_e, lo, hi, mode)?;
    // `slab == 0` leaves `out` empty and the chunk loop a no-op; the helper
    // treats a zero chunk size as a no-op (`chunks_mut(0)` would panic).
    //
    // One scratch buffer per worker, checked out per chunk and pushed back:
    // only `buf[..hi-lo+1]` of a chunk's window is ever read, and the sinc^2
    // loop writes that whole prefix before anything reads it, so reusing a
    // buffer across chunks cannot change a single bit (Numba's `np.empty`
    // per chunk is equally unread-before-written).
    let n_bufs = if n_chunks == 0 {
        0
    } else {
        threads.max(1).min(n_chunks)
    };
    let scratch = Mutex::new(
        (0..n_bufs)
            .map(|_| (vec![0.0; n_e], SinScratch::new(n_e)))
            .collect::<Vec<_>>(),
    );
    for_each_chunks_mut(threads, out, slab, |c, chunk| {
        let (mut buf, mut sin_scratch) = match scratch.lock() {
            Ok(mut guard) => guard.pop(),
            Err(poisoned) => poisoned.into_inner().pop(),
        }
        .unwrap_or_else(|| (vec![0.0; n_e], SinScratch::new(n_e)));
        let c_lo = bounds[c] as usize;
        let c_hi = bounds[c + 1] as usize;
        for j in c_lo..c_hi {
            if j >= n_l || mode[j] == MODE_FAR {
                continue;
            }
            let lo_j = lo[j];
            let hi_j = hi[j];
            let nd = node[j];
            let m2 = mu[j];
            let m3 = mu[n_l + j];
            let m4 = mu[2 * n_l + j];
            if hi_j >= lo_j {
                let aj = a_width[j];
                let ej = e_r[j];
                let w0 = lo_j as usize;
                let w1 = hi_j as usize + 1;
                let es = &e_grid[w0..w1];
                let b = &mut buf[..w1 - w0];
                if aj.abs() * py_max((es[0] - ej).abs(), (es[w1 - w0 - 1] - ej).abs())
                    < VECTOR_SIN_LIMIT
                {
                    fill_sincsq_vector_sin(es, b, &mut sin_scratch, aj, ej);
                } else {
                    fill_sincsq_sin(es, b, aj, ej);
                }
                if mode[j] == MODE_CONV {
                    for (i, bi) in b.iter_mut().enumerate() {
                        *bi += tail_correction(
                            lo_j.wrapping_add(i as i64),
                            nd,
                            step,
                            MODE_CONV,
                            m2,
                            m3,
                            m4,
                            n_e as i64,
                        );
                    }
                }
                for t in 0..n_targets {
                    let wt = weights[t * n_l + j];
                    let base = t * n_e;
                    let o = &mut chunk[base + w0..base + w1];
                    accumulate_window(o, b, wt);
                }
            }
            if mode[j] == MODE_DIRECT {
                for e in 0..lo_j.min(n_e as i64) {
                    let v = tail_value(m2, m3, m4, e.wrapping_sub(nd) as f64 * step);
                    for t in 0..n_targets {
                        chunk[t * n_e + e as usize] += weights[t * n_l + j] * v;
                    }
                }
                for e in hi_j.wrapping_add(1).max(0)..n_e as i64 {
                    let v = tail_value(m2, m3, m4, e.wrapping_sub(nd) as f64 * step);
                    for t in 0..n_targets {
                        chunk[t * n_e + e as usize] += weights[t * n_l + j] * v;
                    }
                }
            }
        }
        match scratch.lock() {
            Ok(mut guard) => guard.push((buf, sin_scratch)),
            Err(poisoned) => poisoned.into_inner().push((buf, sin_scratch)),
        }
    });
    Ok(())
}

/// `sinc2_fast` with configurable contraction at every source-visible `a * b + c`
/// form, mirroring the `contract` flags LLVM puts on the inlined `sinc2_fast`
/// inside the Numba fast twin: the Horner chain, the final `d + s * (u * d)`
/// and the quadrant round `(y * INVPI + ROUND)`.
fn sinc2_fast_contracted(y: f64) -> f64 {
    let n = fma(Site::NumbaFastmath, y, INVPI, ROUND) - ROUND;
    let d = ((y - n * PI_1) - n * PI_2) - n * PI_3;
    let s = d * d;
    let mut u = U9;
    u = fma(Site::NumbaFastmath, u, s, U8);
    u = fma(Site::NumbaFastmath, u, s, U7);
    u = fma(Site::NumbaFastmath, u, s, U6);
    u = fma(Site::NumbaFastmath, u, s, U5);
    u = fma(Site::NumbaFastmath, u, s, U4);
    u = fma(Site::NumbaFastmath, u, s, U3);
    u = fma(Site::NumbaFastmath, u, s, U2);
    u = fma(Site::NumbaFastmath, u, s, U1);
    let r = fma(Site::NumbaFastmath, s, u * d, d) / y;
    r * r
}

/// The fast twin's tail correction folded into `b[i] += _tail_correction(...)`:
/// with `contract`, LLVM fuses the add against the tail value's last multiply,
/// `b[i] + (-(t * inv))` into `fma(-t, inv, b[i])`, and the inner
/// `m4 * inv + m3` / `(m3 + m4*inv) * inv + m2` forms into `mul_add`.
fn add_tail_correction_contracted(
    b: &mut f64,
    e: i64,
    nd: i64,
    step: f64,
    m2: f64,
    m3: f64,
    m4: f64,
) {
    if e == nd {
        // `_tail_correction` returns 0.0 here; no multiply to contract.
        *b += 0.0;
        return;
    }
    let x = e.wrapping_sub(nd) as f64 * step;
    let inv = 1.0 / x;
    let a = fma(Site::NumbaFastmath, m4, inv, m3);
    let bb = fma(Site::NumbaFastmath, a, inv, m2);
    let t = bb * inv;
    *b = fma(Site::NumbaFastmath, -t, inv, *b);
}

/// `_sincsq_window_reduce_fast`: the `mode_njit(fast={"contract"})` twin.
///
/// Numba twin: `cxr/_node_window.py::_sincsq_window_reduce_fast`
/// (`@mode_njit(fast={"contract"}, parallel=True, cache=True)`). Bounded-parity
/// kernel, not bit-exact against Numba: LLVM's `contract` fuses multiply-adds
/// where it chooses, so this port mirrors the twin's source-visible `a * b + c`
/// forms with configurable contraction (inlined `sinc2_fast` Horner chain and
/// final term, the tail correction, the `out[i] += wt * b[i]` accumulation and
/// the direct-mode `out[c, t, e] += weights[t, j] * v`). The `prange` over
/// chunks runs through `parallel::for_each_chunks_mut` (cached pool at
/// `threads > 1`, plain iterator inline at `threads <= 1`; each chunk writes
/// only its own `out[c]` slab), which is exact. The parity test
/// bounds the result against the Numba fast twin at a relative tolerance of
/// 1e-12, at several thread counts.
///
/// Validation: node-support-window-tail
#[allow(clippy::too_many_arguments)]
pub fn sincsq_window_reduce_fast(
    e_r: &[f64],
    a_width: &[f64],
    weights: &[f64],
    n_targets: usize,
    e_grid: &[f64],
    node: &[i64],
    lo: &[i64],
    hi: &[i64],
    mode: &[i64],
    mu: &[f64],
    step: f64,
    bounds: &[i64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), NodeWindowError> {
    let n_l = e_r.len();
    if a_width.len() != n_l
        || node.len() != n_l
        || lo.len() != n_l
        || hi.len() != n_l
        || mode.len() != n_l
    {
        return Err(NodeWindowError::LineArrayLengths);
    }
    if weights.len() != checked2(n_targets, n_l).ok_or(NodeWindowError::WeightsShape)? {
        return Err(NodeWindowError::WeightsShape);
    }
    if mu.len() != checked2(3, n_l).ok_or(NodeWindowError::MuShape)? {
        return Err(NodeWindowError::MuShape);
    }
    let n_e = e_grid.len();
    let n_chunks = check_bounds(bounds, n_l)?;
    let slab = checked2(n_targets, n_e).ok_or(NodeWindowError::OutShape)?;
    if out.len() != checked2(n_chunks, slab).ok_or(NodeWindowError::OutShape)? {
        return Err(NodeWindowError::OutShape);
    }
    check_windows(n_e, lo, hi, mode)?;
    // `slab == 0` leaves `out` empty and the chunk loop a no-op; the helper
    // treats a zero chunk size as a no-op (`chunks_mut(0)` would panic).
    // One scratch buffer per worker, checked out per chunk and pushed back
    // (see `sincsq_window_reduce`): reuse cannot change a bit.
    let n_bufs = if n_chunks == 0 {
        0
    } else {
        threads.max(1).min(n_chunks)
    };
    let scratch = Mutex::new((0..n_bufs).map(|_| vec![0.0; n_e]).collect::<Vec<_>>());
    for_each_chunks_mut(threads, out, slab, |c, chunk| {
        let mut buf = match scratch.lock() {
            Ok(mut guard) => guard.pop(),
            Err(poisoned) => poisoned.into_inner().pop(),
        }
        .unwrap_or_else(|| vec![0.0; n_e]);
        let c_lo = bounds[c] as usize;
        let c_hi = bounds[c + 1] as usize;
        for j in c_lo..c_hi {
            if j >= n_l || mode[j] == MODE_FAR {
                continue;
            }
            let lo_j = lo[j];
            let hi_j = hi[j];
            let nd = node[j];
            let m2 = mu[j];
            let m3 = mu[n_l + j];
            let m4 = mu[2 * n_l + j];
            if hi_j >= lo_j {
                let aj = a_width[j];
                let ej = e_r[j];
                let w0 = lo_j as usize;
                let w1 = hi_j as usize + 1;
                let es = &e_grid[w0..w1];
                let b = &mut buf[..w1 - w0];
                if aj.abs() * py_max((es[0] - ej).abs(), (es[w1 - w0 - 1] - ej).abs())
                    < VECTOR_SIN_LIMIT
                {
                    fill_sincsq_fast(es, b, aj, ej);
                } else {
                    fill_sincsq_sin(es, b, aj, ej);
                }
                if mode[j] == MODE_CONV {
                    for (i, bi) in b.iter_mut().enumerate() {
                        add_tail_correction_contracted(
                            bi,
                            lo_j.wrapping_add(i as i64),
                            nd,
                            step,
                            m2,
                            m3,
                            m4,
                        );
                    }
                }
                for t in 0..n_targets {
                    let wt = weights[t * n_l + j];
                    let base = t * n_e;
                    let o = &mut chunk[base + w0..base + w1];
                    accumulate_window_fast(o, b, wt);
                }
            }
            if mode[j] == MODE_DIRECT {
                for e in 0..lo_j.min(n_e as i64) {
                    let v = tail_value(m2, m3, m4, e.wrapping_sub(nd) as f64 * step);
                    for t in 0..n_targets {
                        let idx = t * n_e + e as usize;
                        chunk[idx] = fma(Site::NumbaFastmath, weights[t * n_l + j], v, chunk[idx]);
                    }
                }
                for e in hi_j.wrapping_add(1).max(0)..n_e as i64 {
                    let v = tail_value(m2, m3, m4, e.wrapping_sub(nd) as f64 * step);
                    for t in 0..n_targets {
                        let idx = t * n_e + e as usize;
                        chunk[idx] = fma(Site::NumbaFastmath, weights[t * n_l + j], v, chunk[idx]);
                    }
                }
            }
        }
        match scratch.lock() {
            Ok(mut guard) => guard.push(buf),
            Err(poisoned) => poisoned.into_inner().push(buf),
        }
    });
    Ok(())
}

/// `_grouped_window_reduce`: per-chunk windowed flight-grouped formation
/// intensity with the tail correction inside convolution windows and the
/// analytic tail on direct rows.
///
/// Numba twin: `cxr/_node_window.py::_grouped_window_reduce`
/// (`@njit(parallel=True, cache=True)`, no `fastmath`). The `prange` over
/// chunks runs through `parallel::for_each_chunks_mut` — a cached rayon pool
/// when `threads > 1`, a plain iterator on the calling thread when
/// `threads <= 1`: each chunk writes only its own `out[c]` row, so no value
/// is reduced across iterations and the result is bit-identical for any
/// thread count.
///
/// The row arrays (`e_vac` .. `l_esc`) hold `n_rows` entries, `coefs` the
/// row-major `(n_pol, n_rows)` complex array, `starts` the `n_flights + 1`
/// group offsets, the grids `n_E` entries, `mom` the row-major `(3, n_flights)`
/// array and `out` the row-major `(n_chunks, n_E)` array updated in place.
///
/// Validation: node-support-window-tail
/// Validation: coherent-formation-absorption
#[allow(clippy::too_many_arguments)]
pub fn grouped_window_reduce(
    e_vac: &[f64],
    a_vac: &[f64],
    half_dl: &[f64],
    apb: &[f64],
    bma: &[f64],
    q: &[f64],
    d: &[f64],
    g_phase: &[f64],
    l_esc: &[f64],
    coefs: &[C64],
    starts: &[i64],
    e_grid: &[f64],
    omega_grid: &[f64],
    delta_omega_grid: &[f64],
    series_w2: f64,
    node: &[i64],
    lo: &[i64],
    hi: &[i64],
    mode: &[i64],
    mom: &[f64],
    step: f64,
    bounds: &[i64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), NodeWindowError> {
    let n_rows = e_vac.len();
    for arr in [a_vac, half_dl, apb, bma, q, d, g_phase, l_esc] {
        if arr.len() != n_rows {
            return Err(NodeWindowError::RowArrayLengths);
        }
    }
    let n_pol = if n_rows == 0 {
        if coefs.is_empty() {
            0
        } else {
            return Err(NodeWindowError::CoefsShape);
        }
    } else {
        if coefs.is_empty() || !coefs.len().is_multiple_of(n_rows) {
            return Err(NodeWindowError::CoefsShape);
        }
        coefs.len() / n_rows
    };
    if starts.is_empty() {
        return Err(NodeWindowError::StartsInvalid);
    }
    for &s in starts {
        if s < 0 || s > n_rows as i64 {
            return Err(NodeWindowError::StartsInvalid);
        }
    }
    for pair in starts.windows(2) {
        if pair[0] > pair[1] {
            return Err(NodeWindowError::StartsInvalid);
        }
    }
    let n_e = e_grid.len();
    if omega_grid.len() != n_e || delta_omega_grid.len() != n_e {
        return Err(NodeWindowError::GridLengths);
    }
    let n_f = starts.len() - 1;
    if node.len() != n_f || lo.len() != n_f || hi.len() != n_f || mode.len() != n_f {
        return Err(NodeWindowError::FlightArrayLengths);
    }
    if mom.len() != checked2(3, n_f).ok_or(NodeWindowError::MomShape)? {
        return Err(NodeWindowError::MomShape);
    }
    let n_chunks = check_bounds(bounds, n_f)?;
    if out.len() != checked2(n_chunks, n_e).ok_or(NodeWindowError::OutShape)? {
        return Err(NodeWindowError::OutShape);
    }
    check_windows(n_e, lo, hi, mode)?;
    // `n_e == 0` leaves `out` empty and the chunk loop a no-op; the helper
    // treats a zero chunk size as a no-op (`chunks_mut(0)` would panic).
    for_each_chunks_mut(threads, out, n_e, |c, acc| {
        for f in bounds[c] as usize..bounds[c + 1] as usize {
            if mode[f] == MODE_FAR {
                continue;
            }
            for e in lo[f]..hi[f].wrapping_add(1) {
                let e_us = e as usize;
                let big_e = e_grid[e_us];
                let om = omega_grid[e_us];
                let dom = delta_omega_grid[e_us];
                let (mut s_re, mut s_im, mut p_re, mut p_im) = (0.0, 0.0, 0.0, 0.0);
                for j in starts[f] as usize..starts[f + 1] as usize {
                    let v = a_vac[j] * (big_e - e_vac[j]) - half_dl[j] * dom;
                    let qj = q[j];
                    let w2 = qj * qj + v * v;
                    let (f_re, f_im) = if w2 < series_w2 {
                        let h = 0.5 * apb[j];
                        (h * (1.0 - qj * qj / 3.0 - v * v / 6.0), -h * qj * v / 3.0)
                    } else {
                        let sv = v.sin();
                        let cv = v.cos();
                        let inv = 1.0 / (2.0 * w2);
                        (
                            (v * apb[j] * sv - qj * bma[j] * cv) * inv,
                            -(v * bma[j] * cv + qj * apb[j] * sv) * inv,
                        )
                    };
                    let arg = d[j] * om - g_phase[j] - l_esc[j] * dom;
                    let ca = arg.cos();
                    let sa = arg.sin();
                    let x_re = f_re * ca - f_im * sa;
                    let x_im = f_re * sa + f_im * ca;
                    let cc = coefs[j];
                    s_re += cc.re * x_re - cc.im * x_im;
                    s_im += cc.re * x_im + cc.im * x_re;
                    if n_pol > 1 {
                        let cc = coefs[n_rows + j];
                        p_re += cc.re * x_re - cc.im * x_im;
                        p_im += cc.re * x_im + cc.im * x_re;
                    }
                }
                acc[e_us] += (s_re * s_re + s_im * s_im + p_re * p_re + p_im * p_im)
                    + tail_correction(
                        e,
                        node[f],
                        step,
                        mode[f],
                        mom[f],
                        mom[n_f + f],
                        mom[2 * n_f + f],
                        n_e as i64,
                    );
            }
            if mode[f] == MODE_DIRECT {
                for (e, acc_e) in acc.iter_mut().enumerate() {
                    let e_i = e as i64;
                    if e_i < lo[f] || e_i > hi[f] {
                        *acc_e += tail_value(
                            mom[f],
                            mom[n_f + f],
                            mom[2 * n_f + f],
                            e_i.wrapping_sub(node[f]) as f64 * step,
                        );
                    }
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector_sin::{sinc2_fast, vector_sin};
    use pyrite_reference::with_mask;

    #[test]
    fn constants_hold_the_python_bits() {
        assert_eq!(CLUSTER_TOL.to_bits(), 0x3F50_624D_D2F1_A9FC);
        assert_eq!(ZERO_GUARD.to_bits(), 0x3BC7_9CA1_0C92_4223);
        assert_eq!(PI * ZERO_GUARD, f64::from_bits(0x3BE2_8B70_CAA3_E9F8));
        assert_eq!(MODE_CONV, 0);
        assert_eq!(MODE_DIRECT, 1);
        assert_eq!(MODE_FAR, 2);
        // `np.pi` is pinned by `cpu_reduce`'s own test; check the reuse here.
        assert_eq!(PI.to_bits(), 0x4009_21FB_5444_2D18);
        assert_eq!(VECTOR_SIN_LIMIT.to_bits(), 0x40F8_6A00_0000_0000);
    }

    #[test]
    fn tail_value_and_correction_follow_the_source() {
        let (m2, m3, m4, x) = (1.5, -2.0, 0.25, 3.0);
        let inv = 1.0 / x;
        let expect = (m2 + (m3 + m4 * inv) * inv) * inv * inv;
        assert_eq!(tail_value(m2, m3, m4, x), expect);
        assert_eq!(
            tail_correction(7, 5, 0.5, MODE_CONV, m2, m3, m4, 10),
            -tail_value(m2, m3, m4, (7 - 5) as f64 * 0.5)
        );
        // mode != CONV or e == node gives exactly 0.0.
        assert_eq!(tail_correction(7, 5, 0.5, MODE_DIRECT, m2, m3, m4, 10), 0.0);
        assert_eq!(tail_correction(5, 5, 0.5, MODE_CONV, m2, m3, m4, 10), 0.0);
    }

    #[test]
    fn cluster_heads_split_on_flight_and_drift() {
        let flight = [0, 0, 0, 1, 1, 1];
        let kappa = [0.0, 1.0e-4, 2.0, 0.0, 0.0, 0.0];
        let lam = [0.0; 6];
        let e_span = [1.0; 6];
        let dom_span = [0.0; 6];
        // i=1: drift 1e-4 <= tol, same flight -> same cluster.
        // i=2: drift 2.0 > tol -> new head. i=3: new flight -> new head.
        assert_eq!(
            cluster_heads(&flight, &kappa, &lam, &e_span, &dom_span).unwrap(),
            vec![0, 2, 3]
        );
        // Empty input returns [0], exactly like the Numba twin.
        assert_eq!(cluster_heads(&[], &[], &[], &[], &[]).unwrap(), vec![0]);
        assert!(cluster_heads(&[5], &[0.0], &[0.0], &[1.0], &[1.0]).is_err());
    }

    #[test]
    fn sincsq_window_reduce_rejects_bad_windows() {
        let e_r = [1.0];
        let a_width = [1.0];
        let weights = [1.0];
        let e_grid = [0.0, 1.0, 2.0];
        let node = [1];
        let lo = [0];
        let hi = [5]; // beyond E_grid
        let mode = [MODE_CONV];
        let mu = [1.0, 2.0, 3.0];
        let mut out = [0.0; 3];
        let err = sincsq_window_reduce(
            &e_r,
            &a_width,
            &weights,
            1,
            &e_grid,
            &node,
            &lo,
            &hi,
            &mode,
            &mu,
            1.0,
            &[0, 1],
            &mut out,
            1,
        )
        .unwrap_err();
        assert_eq!(err.message(), NodeWindowError::WindowOutOfRange.message());
    }

    #[test]
    fn window_reducers_are_thread_count_invariant() {
        with_mask(Site::NumbaFastmath.bit(), || {
            // A small plan with conv/direct/far modes: every thread count must
            // give bit-identical output, for the reproducible and the fast twin.
            let e_r = [1.0, 2.0, 3.0];
            let a_width = [1.0, 2.0, 0.5];
            let weights = [1.0, -0.5, 0.25, 0.75, 0.125, -1.0];
            let e_grid = [0.0, 1.0, 2.0, 3.0, 4.0];
            let node = [1, 2, 3];
            let lo = [0, 1, 2];
            let hi = [4, 3, 2];
            let mode = [MODE_CONV, MODE_DIRECT, MODE_FAR];
            let mu = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
            let bounds = [0, 1, 3];
            let start: Vec<f64> = (1..=20).map(|i| i as f64).collect();
            let mut seq = start.clone();
            sincsq_window_reduce(
                &e_r, &a_width, &weights, 2, &e_grid, &node, &lo, &hi, &mode, &mu, 0.5, &bounds,
                &mut seq, 1,
            )
            .unwrap();
            let mut fast_seq = start.clone();
            sincsq_window_reduce_fast(
                &e_r,
                &a_width,
                &weights,
                2,
                &e_grid,
                &node,
                &lo,
                &hi,
                &mode,
                &mu,
                0.5,
                &bounds,
                &mut fast_seq,
                1,
            )
            .unwrap();
            for threads in [2usize, 7] {
                let mut out = start.clone();
                sincsq_window_reduce(
                    &e_r, &a_width, &weights, 2, &e_grid, &node, &lo, &hi, &mode, &mu, 0.5,
                    &bounds, &mut out, threads,
                )
                .unwrap();
                assert_eq!(out, seq);
                let mut out_fast = start.clone();
                sincsq_window_reduce_fast(
                    &e_r,
                    &a_width,
                    &weights,
                    2,
                    &e_grid,
                    &node,
                    &lo,
                    &hi,
                    &mode,
                    &mu,
                    0.5,
                    &bounds,
                    &mut out_fast,
                    threads,
                )
                .unwrap();
                assert_eq!(out_fast, fast_seq);
            }
        });
    }

    #[test]
    fn fast_twin_uses_mul_add_where_the_source_shows_it() {
        // The contracted sinc^2 differs from the plain one by at most a few
        // ulp but is not required to be bit-equal.
        let y = 1.2345;
        let plain = sinc2_fast(y);
        assert_eq!(with_mask(0, || sinc2_fast_contracted(y)), plain);
        let contracted = with_mask(Site::NumbaFastmath.bit(), || sinc2_fast_contracted(y));
        assert!((plain - contracted).abs() <= 4.0 * f64::EPSILON * plain.abs());
    }

    /// xorshift64* PRNG: reproducible pseudo-random f64 bit patterns.
    struct XorShift(u64);

    impl XorShift {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A uniform-ish value in `[-scale, scale]`.
        fn scaled(&mut self, scale: f64) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (2.0 * u - 1.0) * scale
        }
    }

    /// Assert two f64 slices have identical bits (NaN payloads included).
    fn assert_bits_eq(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{what}[{i}]: {g:e} ({:#x}) != {w:e} ({:#x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    /// Plain scalar reference of the `vector_sin` fill loop.
    fn scalar_fill_vector_sin(es: &[f64], b: &mut [f64], aj: f64, ej: f64) {
        for (bi, &ei) in b.iter_mut().zip(es.iter()) {
            let mut x = aj * (ei - ej) / PI;
            if x == 0.0 {
                x = ZERO_GUARD;
            }
            let y = PI * x;
            let s = vector_sin(y) / y;
            *bi = s * s;
        }
    }

    /// Plain scalar reference of the `sin()` fill loop.
    fn scalar_fill_sin(es: &[f64], b: &mut [f64], aj: f64, ej: f64) {
        for (bi, &ei) in b.iter_mut().zip(es.iter()) {
            let mut x = aj * (ei - ej) / PI;
            if x == 0.0 {
                x = ZERO_GUARD;
            }
            let y = PI * x;
            let s = y.sin() / y;
            *bi = s * s;
        }
    }

    /// Plain scalar reference of the fast twin's fill loop.
    fn scalar_fill_fast(es: &[f64], b: &mut [f64], aj: f64, ej: f64) {
        for (bi, &ei) in b.iter_mut().zip(es.iter()) {
            let mut y = aj * (ei - ej);
            if y == 0.0 {
                y = PI * ZERO_GUARD;
            }
            *bi = sinc2_fast_contracted(y);
        }
    }

    /// Plain scalar reference of the accumulation loop.
    fn scalar_accumulate(o: &mut [f64], b: &[f64], wt: f64) {
        for (o_i, &b_i) in o.iter_mut().zip(b.iter()) {
            *o_i += wt * b_i;
        }
    }

    /// Plain scalar reference of the fast twin's accumulation loop.
    fn scalar_accumulate_fast(o: &mut [f64], b: &[f64], wt: f64) {
        for (o_i, &b_i) in o.iter_mut().zip(b.iter()) {
            *o_i = fma(Site::NumbaFastmath, wt, b_i, *o_i);
        }
    }

    #[test]
    fn chunked_window_loops_match_the_scalar_reference_bit_for_bit() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let specials = [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0e-300,
            1.0e300,
            VECTOR_SIN_LIMIT,
        ];
        // Window lengths covering full chunks, every possible tail
        // (0..LANES-1) and the empty window.
        for n in 0..=(2 * LANES + 3) {
            for case in 0..32 {
                // Widths and line energies: small (vector_sin branch),
                // exactly at the VECTOR_SIN_LIMIT boundary
                // (|aj| * max|ei - ej| == 1e5), beyond it (sin branch), and
                // degenerate/NaN ones.
                let aj = match case % 8 {
                    0 => 0.0,
                    1 => VECTOR_SIN_LIMIT / PI, // y == +-1e5 exactly at ei-ej = +-1
                    2 => -VECTOR_SIN_LIMIT / PI,
                    3 => 1.0e6 / PI, // |y| past the limit
                    4 => specials[case % specials.len()],
                    5 => rng.scaled(1.0e-3),
                    6 => rng.scaled(1.0),
                    _ => rng.scaled(1.0e6),
                };
                let ej = match case % 4 {
                    0 => 0.0,
                    1 => specials[(case + 2) % specials.len()],
                    2 => rng.scaled(1.0e4),
                    _ => rng.scaled(1.0e-2),
                };
                let mut es: Vec<f64> = (0..n)
                    .map(|i| {
                        if i % 3 == 0 {
                            specials[(case + i) % specials.len()]
                        } else {
                            rng.scaled(1.0e4)
                        }
                    })
                    .collect();
                if n > 0 && case % 3 == 0 {
                    // An exact grid hit: x == 0.0 and the ZERO_GUARD fires.
                    es[case % n] = ej;
                }
                if n > 1 && case % 5 == 0 {
                    // ei - ej == 1 exactly: y == aj * PI on the boundary.
                    es[1] = ej + 1.0;
                }

                let mut b_vec_ref = vec![0.0f64; n];
                let mut b_vec_new = vec![0.0f64; n];
                scalar_fill_vector_sin(&es, &mut b_vec_ref, aj, ej);
                fill_sincsq_vector_sin(&es, &mut b_vec_new, &mut SinScratch::new(0), aj, ej);
                assert_bits_eq(&b_vec_new, &b_vec_ref, "fill_sincsq_vector_sin");

                let mut b_ref = vec![0.0f64; n];
                let mut b_new = vec![0.0f64; n];
                scalar_fill_sin(&es, &mut b_ref, aj, ej);
                fill_sincsq_sin(&es, &mut b_new, aj, ej);
                assert_bits_eq(&b_new, &b_ref, "fill_sincsq_sin");

                for mask in [0, Site::NumbaFastmath.bit()] {
                    with_mask(mask, || {
                        let mut b_ref = vec![0.0f64; n];
                        let mut b_new = vec![0.0f64; n];
                        scalar_fill_fast(&es, &mut b_ref, aj, ej);
                        fill_sincsq_fast(&es, &mut b_new, aj, ej);
                        assert_bits_eq(&b_new, &b_ref, "fill_sincsq_fast");

                        let wt = rng.scaled(10.0);
                        let mut o_ref: Vec<f64> = (0..n).map(|_| rng.scaled(1.0e3)).collect();
                        let mut o_new = o_ref.clone();
                        scalar_accumulate_fast(&mut o_ref, &b_ref, wt);
                        accumulate_window_fast(&mut o_new, &b_ref, wt);
                        assert_bits_eq(&o_new, &o_ref, "accumulate_window_fast");
                    });
                }

                let wt = rng.scaled(10.0);
                let b_src: Vec<f64> = (0..n).map(|_| rng.scaled(1.0)).collect();
                let o_init: Vec<f64> = (0..n).map(|_| rng.scaled(1.0e3)).collect();
                let mut o_ref = o_init.clone();
                let mut o_new = o_init.clone();
                scalar_accumulate(&mut o_ref, &b_src, wt);
                accumulate_window(&mut o_new, &b_src, wt);
                assert_bits_eq(&o_new, &o_ref, "accumulate_window");

                if case % 7 == 0 && n > 0 {
                    // A scratch buffer longer than the window: only the
                    // first n entries may be touched.
                    let mut b_long = vec![-7.0f64; n + 3];
                    fill_sincsq_vector_sin(&es, &mut b_long, &mut SinScratch::new(n + 3), aj, ej);
                    assert_bits_eq(&b_long[..n], &b_vec_new[..], "fill long buffer head");
                    assert!(b_long[n..].iter().all(|&v| v == -7.0));
                    let mut o_long = o_init.clone();
                    o_long.extend([-9.0f64; 3]);
                    accumulate_window(&mut o_long, &b_src, wt);
                    assert_bits_eq(&o_long[..n], &o_ref[..], "acc long buffer head");
                    assert!(o_long[n..].iter().all(|&v| v == -9.0));
                }
            }
        }
    }
}
