//! Fused CPU block kernels of the batched CXR line scorer:
//! `montecarlo/spectrum/cxr/_kernels.py::_in_medium_kinematics` (the
//! in-medium resonance root) and `montecarlo/spectrum/cxr/_batched.py::_line_amplitudes`
//! (the two-polarization line amplitude).
//!
//! Both kernels fuse a whole host NumPy chain into one pass over the broadcast
//! grid, reusing the per-element twins of `line_interp` (the `searchsorted`
//! bracket and the 1-D gather), `polarization` (the polarization terms) and
//! `recoil` (the quantum line factors), so every expression keeps the NumPy
//! operation order and grouping — no `mul_add`, no fast-math, no
//! reassociation — and Rust never fuses a multiply and an add on its own. The
//! loops run through `parallel::run_parallel` (cached rayon pool at
//! `threads > 1`, a single-worker pool at `threads <= 1`); every iteration writes
//! only its own output element and keeps every intermediate in per-iteration
//! locals, so the outputs are bit-identical for any thread count.
//!
//! On a 2-D grid (`(nb, N_g)`, the production shape) whose arguments all have
//! a column stride of 0 or 1 — every broadcast argument of a 2-D grid does —
//! `line_amplitudes` and `block_kinematics` additionally take a lane path:
//! each row is processed in fixed `[f64; 4]` lanes of columns (one broadcast
//! value or four contiguous values per argument), parallel over rows, which
//! lets the inner loops vectorize. Every lane evaluates the identical
//! per-element expression per lane, so the lane path is bit-identical to the
//! per-element path, which stays for every other layout. Bit-identity
//! covers every non-NaN output and every NaN position. When two NaNs meet in
//! one addition or multiplication the result carries the first operand's NaN,
//! and compiled code (scalar or vector, each inlined copy) may order such
//! commutative operands differently from NumPy's ufunc loops, so where NaNs
//! of both signs meet, a NaN's sign and payload are unspecified, as Rust
//! leaves them; with one NaN source they follow it on every path.
//!
//! Validation: xray-in-medium-resonance, line-kinematics-precision,
//! line-recoil-in-medium-root, cbs-amplitude

use crate::lanes::{
    LANES, lane_add, lane_div, lane_mul, lane_mul_left, lane_neg, lane_rows, lane_sqrt, lane_sub,
    lane_sub_left, lanes_at, load_lanes,
};
use crate::line_interp::{bracket_elem, gather1d_elem};
use crate::parallel::run_parallel;
use crate::polarization::polarization_terms_elem;
use crate::recoil::{
    BcastArg, BcastGrid, SpectrumHostError, check_args, check_args_refs, quantum_line_factors_elem,
};
use rayon::prelude::*;

/// The `(denom, delta)` outputs of [`in_medium_root`], one pair per grid element.
#[derive(Debug)]
pub struct InMediumRoot {
    /// `denom` at the root, NaN where the fixed point did not settle.
    pub denom: Vec<f64>,
    /// `delta` sampled at the root (the last fixed-point pass's gather).
    pub delta: Vec<f64>,
}

/// `cxr/_kernels.py::_in_medium_kinematics`: the in-medium resonance root in
/// one pass over the broadcast grid.
///
/// Three fixed-point passes of `E_res = hbarc * (v_dot_g / denom)`, the shared
/// `interp_index` bracket of `E_res` against `e_tab` and the `interp_gather1d`
/// of `delta_tab`, then `denom = denom_vac - delta * v_dot_grad`. The settled
/// test is `|denom - previous| <= rtol * |denom|` (NaN compares False and stays
/// NaN), tightened by `2 * |delta| * grad2 < 1` when `grad2` is given, and the
/// unsettled elements are filled with NaN. With `v_dot_grad` omitted the bulk
/// default `v_dot_grad = denom_vac - 1` applies. `denom_vac`, `v_dot_g` and the
/// optional `v_dot_grad`/`grad2` broadcast over `grid` with NumPy's rules
/// (block arrays `(nb, N_g)`, rows `(1, N_g)`, columns `(nb, 1)`, scalars);
/// `delta_tab` and `e_tab` are the 1-D tables (`e_tab` ascending, at least two
/// nodes, same length as `delta_tab`).
///
/// NumPy twin: `cxr/_kernels.py::_in_medium_kinematics`. Every iteration writes
/// only its own output pair, so the result is bit-identical for any `threads`.
///
/// Validation: xray-in-medium-resonance, line-kinematics-precision,
/// line-recoil-in-medium-root
#[allow(clippy::too_many_arguments)]
pub fn in_medium_root(
    denom_vac: &BcastArg<'_>,
    v_dot_g: &BcastArg<'_>,
    v_dot_grad: Option<&BcastArg<'_>>,
    grad2: Option<&BcastArg<'_>>,
    delta_tab: &[f64],
    e_tab: &[f64],
    hbarc: f64,
    rtol: f64,
    grid: &BcastGrid,
    threads: usize,
) -> Result<InMediumRoot, SpectrumHostError> {
    if e_tab.len() < 2 {
        return Err(SpectrumHostError::GridTooShort);
    }
    if delta_tab.len() != e_tab.len() {
        return Err(SpectrumHostError::TableLengthMismatch);
    }
    let mut arg_refs: Vec<&BcastArg<'_>> = vec![denom_vac, v_dot_g];
    if let Some(a) = v_dot_grad {
        arg_refs.push(a);
    }
    if let Some(a) = grad2 {
        arg_refs.push(a);
    }
    check_args_refs(&arg_refs, grid, arg_refs.len())?;
    let n = grid.len();
    // Three fixed-point passes search `e_tab` once each per element.
    let search = crate::table_search::TableSearch::new(e_tab, n.saturating_mul(3));
    let mut root = InMediumRoot {
        denom: vec![0.0f64; n],
        delta: vec![0.0f64; n],
    };
    // Both outputs are written in place, in parallel.
    let outputs = (root.denom.par_iter_mut(), root.delta.par_iter_mut());
    run_parallel(threads, || {
        outputs.into_par_iter().enumerate().for_each(|(i, o)| {
            let c = grid.split(i);
            let dv = denom_vac.at_c(grid, &c);
            let vg = v_dot_g.at_c(grid, &c);
            // The bulk default `v_dot_grad = denom_vac - 1` when omitted.
            let vdg = match v_dot_grad {
                Some(a) => a.at_c(grid, &c),
                None => dv - 1.0,
            };
            let g2 = grad2.map(|a| a.at_c(grid, &c));
            (*o.0, *o.1) = in_medium_elem(dv, vg, vdg, g2, delta_tab, &search, hbarc, rtol);
        });
    });
    Ok(root)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn in_medium_elem(
    dv: f64,
    vg: f64,
    vdg: f64,
    g2: Option<f64>,
    delta_tab: &[f64],
    search: &crate::table_search::TableSearch<'_>,
    hbarc: f64,
    rtol: f64,
) -> (f64, f64) {
    let mut denom = dv;
    let mut previous = denom;
    let mut delta = 0.0;
    for _ in 0..3 {
        let e_res = hbarc * (vg / denom);
        let (idx, frac, below, above) = bracket_elem(search, e_res);
        delta = gather1d_elem(idx, frac, below, above, delta_tab);
        previous = denom;
        denom = dv - delta * vdg;
    }
    // An unsettled or NaN denominator rejects the pair.
    let mut settled = (denom - previous).abs() <= rtol * denom.abs();
    if let Some(g2) = g2 {
        settled = settled && (2.0 * delta.abs() * g2 < 1.0);
    }
    (if settled { denom } else { f64::NAN }, delta)
}

/// The `(A2, A2_pxr, A2_cbs)` outputs of [`line_amplitudes`]; the PXR/CBS
/// components are `None` unless `with_components`.
#[derive(Debug)]
pub struct LineAmplitudes {
    /// `|A|^2` summed over both polarizations (the first seeds the sum).
    pub a2: Vec<f64>,
    /// `|A_PXR|^2` summed over both polarizations, with components only.
    pub a2_pxr: Option<Vec<f64>>,
    /// `|A_CBS|^2` summed over both polarizations, with components only.
    pub a2_cbs: Option<Vec<f64>>,
}

/// The argument count of [`line_amplitudes`].
pub const LINE_AMPLITUDE_ARGS: usize = 28;

/// `cxr/_batched.py::_line_amplitudes`: the two-polarization line amplitude in
/// one pass over the broadcast grid.
///
/// For each polarization (s first, then p) the polarization terms, the quantum
/// line factors and the `|A|^2` tail are computed exactly as the reference
/// does per element, and the results are summed over both polarizations in the
/// reference order: the first polarization seeds each sum. With
/// `with_components`, `A2_pxr` and `A2_cbs` are accumulated exactly as
/// `_cxr_amp_sq_core` computes them.
///
/// `args` holds the 28 arguments in the reference's order — `vx, vy, vz,
/// ex_s, ey_s, ez_s, ex_p, ey_p, ez_p, g0, g1, g2_grad, omega_res, delta,
/// g_dot_es, g_dot_ep, chi_re, chi_im, u_re, u_im, g2, om, vdg, k_dot_g,
/// k_dot_v, gamma, detuning, h` — each broadcast over `grid` with NumPy's
/// rules (`(nb, N_g)` blocks, `(nb, 1)` columns, `(1, N_g)` rows, scalars).
///
/// On a 2-D grid with lane-shaped arguments (see [`lane_rows`]) the row lane
/// path runs: each row is processed in fixed `[f64; LANES]` lanes of columns
/// through [`amp_lanes`], parallel over rows, which lets the inner loops
/// vectorize; every lane evaluates the identical per-element expression, so
/// the bits are the per-element bits. Every other layout takes the
/// per-element path [`line_amplitudes_elem`]. Both paths write only disjoint
/// output slices per iteration, so the result is bit-identical for any
/// `threads`.
///
/// NumPy twins: `cxr/_batched.py::_line_amplitudes`,
/// `cxr/_batched.py::_polarization_terms`, `cxr/_recoil.py::_quantum_line_factors`,
/// `cxr/_line_amplitude.py::_cxr_amp_sq_total_core` and
/// `cxr/_kernels.py::_cxr_amp_sq_core`.
///
/// Validation: cbs-amplitude
pub fn line_amplitudes(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    with_components: bool,
    threads: usize,
) -> Result<LineAmplitudes, SpectrumHostError> {
    check_args(args, grid, LINE_AMPLITUDE_ARGS)?;
    let n = grid.len();
    // Each output is written in place by whichever path runs: no interleaved
    // buffer to split afterwards on one thread.
    let mut a2 = vec![0.0f64; n];
    let (mut a2_pxr, mut a2_cbs) = if with_components {
        (vec![0.0f64; n], vec![0.0f64; n])
    } else {
        (Vec::new(), Vec::new())
    };
    if lane_rows(args, grid) {
        line_amplitudes_lane(
            args,
            grid,
            with_components,
            threads,
            &mut a2,
            &mut a2_pxr,
            &mut a2_cbs,
        );
    } else {
        line_amplitudes_elem(
            args,
            grid,
            with_components,
            threads,
            &mut a2,
            &mut a2_pxr,
            &mut a2_cbs,
        );
    }
    Ok(LineAmplitudes {
        a2,
        a2_pxr: with_components.then_some(a2_pxr),
        a2_cbs: with_components.then_some(a2_cbs),
    })
}

/// Lane-array copy of [`polarization_terms_elem`]: the identical operations in
/// the identical order, per lane of the `[f64; LANES]` arguments.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn polarization_terms_lanes(
    vx: [f64; LANES],
    vy: [f64; LANES],
    vz: [f64; LANES],
    ex: [f64; LANES],
    ey: [f64; LANES],
    ez: [f64; LANES],
    g0: [f64; LANES],
    g1: [f64; LANES],
    g2: [f64; LANES],
    omega_res: [f64; LANES],
    delta: [f64; LANES],
) -> ([f64; LANES], [f64; LANES]) {
    let v_dot_e = lane_add(
        lane_add(lane_mul(vx, ex), lane_mul(vy, ey)),
        lane_mul(vz, ez),
    );
    let k_dot_e = lane_mul(
        lane_mul(omega_res, delta),
        lane_add(
            lane_add(lane_mul(g0, ex), lane_mul(g1, ey)),
            lane_mul(g2, ez),
        ),
    );
    (v_dot_e, k_dot_e)
}

/// Lane-array copy of [`quantum_line_factors_elem`]: the identical operations
/// in the identical order, per lane of the ten `[f64; LANES]` arguments.
#[inline(always)]
fn quantum_line_factors_lanes(a: &[[f64; LANES]; 10]) -> ([f64; LANES], [f64; LANES]) {
    let [
        h,
        gamma,
        vdg,
        k_dot_v,
        k_dot_g,
        g2,
        k2,
        v_dot_e,
        g_dot_e,
        k_dot_e,
    ] = *a;
    let gg = lane_mul(gamma, gamma);
    let n_1 = lane_sub(lane_mul(h, g2), lane_mul(lane_mul_left(2.0, gamma), vdg));
    let n_2 = lane_add(n_1, lane_mul(lane_mul_left(2.0, h), k_dot_g));
    let n_f = lane_sub(
        lane_mul(h, lane_add(lane_add(g2, lane_mul_left(2.0, k_dot_g)), k2)),
        lane_mul(lane_mul_left(2.0, gamma), lane_add(vdg, k_dot_v)),
    );
    let e_1 = lane_sqrt(lane_add(gg, lane_mul(h, n_1)));
    let e_2 = lane_sqrt(lane_add(
        gg,
        lane_mul(
            h,
            lane_sub(
                lane_mul(h, k2),
                lane_mul(lane_mul_left(2.0, gamma), k_dot_v),
            ),
        ),
    ));
    let e_f = lane_sqrt(lane_add(gg, lane_mul(h, n_f)));
    let s_if = lane_add(gamma, e_f);
    let ge_ke = lane_add(g_dot_e, k_dot_e);
    let pxr_num = lane_div(
        lane_sub(
            // `-n_f * ge_ke` is `(-n_f) * ge_ke` (unary minus binds first,
            // in Rust as in NumPy's reference): the grouping decides which
            // NaN a NaN product carries.
            lane_mul(lane_neg(n_f), ge_ke),
            lane_mul(
                k2,
                lane_sub(
                    lane_mul(lane_mul_left(2.0, gamma), v_dot_e),
                    lane_mul(h, ge_ke),
                ),
            ),
        ),
        s_if,
    );
    let s_1 = lane_add(e_1, gamma);
    let s_3 = lane_add(e_1, e_f);
    let s_4 = lane_add(gamma, e_2);
    let x = lane_sub(
        lane_mul(lane_mul_left(2.0, gamma), v_dot_e),
        lane_mul(h, k_dot_e),
    );
    let sigma = lane_add(lane_add(s_if, e_1), e_2);
    let f_cbs = lane_add(
        lane_div(
            lane_mul(lane_mul_left(2.0, g_dot_e), s_1),
            lane_mul(s_3, n_1),
        ),
        lane_div(
            lane_mul(
                x,
                lane_sub(
                    lane_mul(lane_mul(n_1, lane_div(n_f, s_if)), sigma),
                    lane_mul(lane_mul(lane_mul_left(2.0, s_1), s_4), k_dot_g),
                ),
            ),
            lane_mul(lane_mul(lane_mul(s_3, s_4), n_1), n_2),
        ),
    );
    (pxr_num, f_cbs)
}

/// The `(A2, A2_pxr, A2_cbs)` of one grid element from its 28 argument values
/// in the reference's order (see [`line_amplitudes`]). The per-element twin
/// that the lane path re-runs per lane: identical operations in identical
/// order, so the bits match in every lane grouping.
#[inline(always)]
pub(crate) fn amp_elem(v: &[f64; LINE_AMPLITUDE_ARGS]) -> (f64, f64, f64) {
    let [
        vx,
        vy,
        vz,
        ex_s,
        ey_s,
        ez_s,
        ex_p,
        ey_p,
        ez_p,
        g0,
        g1,
        g2_grad,
        omega_res,
        delta,
        g_dot_es,
        g_dot_ep,
        chi_re,
        chi_im,
        u_re,
        u_im,
        g2,
        om,
        vdg,
        k_dot_g,
        k_dot_v,
        gamma,
        detuning,
        h,
    ] = *v;
    let mut a2_sum = 0.0;
    let mut a2_pxr_sum = 0.0;
    let mut a2_cbs_sum = 0.0;
    for pol in 0..2 {
        let (ex, ey, ez, g_dot_e) = match pol {
            0 => (ex_s, ey_s, ez_s, g_dot_es),
            _ => (ex_p, ey_p, ez_p, g_dot_ep),
        };
        let (v_dot_e, k_dot_e) =
            polarization_terms_elem(vx, vy, vz, ex, ey, ez, g0, g1, g2_grad, omega_res, delta);
        let q = [
            h,
            gamma,
            vdg,
            k_dot_v,
            k_dot_g,
            g2,
            om * om,
            v_dot_e,
            g_dot_e,
            k_dot_e,
        ];
        let (pxr_num, f_cbs) = quantum_line_factors_elem(&q);
        let f_pxr = pxr_num / detuning;
        let re = chi_re * f_pxr + u_re * f_cbs;
        let im = chi_im * f_pxr + u_im * f_cbs;
        let a2 = re * re + im * im;
        let a2_pxr = (chi_re * chi_re + chi_im * chi_im) * f_pxr * f_pxr;
        let a2_cbs = (u_re * u_re + u_im * u_im) * f_cbs * f_cbs;
        if pol == 0 {
            // The first polarization seeds each sum.
            a2_sum = a2;
            a2_pxr_sum = a2_pxr;
            a2_cbs_sum = a2_cbs;
        } else {
            a2_sum += a2;
            a2_pxr_sum += a2_pxr;
            a2_cbs_sum += a2_cbs;
        }
    }
    (a2_sum, a2_pxr_sum, a2_cbs_sum)
}

/// The per-element path's element: [`amp_elem`] at flat index `i`, loading
/// every argument through `BcastArg::at_c` with `grid.split(i)`.
#[inline(always)]
fn amp_elem_at(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize) -> (f64, f64, f64) {
    let c = grid.split(i);
    let v = std::array::from_fn(|k| args[k].at_c(grid, &c));
    amp_elem(&v)
}

/// The `(A2, A2_pxr, A2_cbs)` lanes of one `[f64; LANES]` group of columns of
/// one row: the lane-array copies of the per-element expressions (see
/// [`amp_elem`]), so each lane's bits are the per-element bits and no
/// reduction is reordered. Kept as its own function (not always inlined) so
/// the lane group vectorizes as a compact body.
#[inline]
pub(crate) fn amp_lanes(
    a: &[[f64; LANES]; LINE_AMPLITUDE_ARGS],
) -> ([f64; LANES], [f64; LANES], [f64; LANES]) {
    let [
        vx,
        vy,
        vz,
        ex_s,
        ey_s,
        ez_s,
        ex_p,
        ey_p,
        ez_p,
        g0,
        g1,
        g2_grad,
        omega_res,
        delta,
        g_dot_es,
        g_dot_ep,
        chi_re,
        chi_im,
        u_re,
        u_im,
        g2,
        om,
        vdg,
        k_dot_g,
        k_dot_v,
        gamma,
        detuning,
        h,
    ] = *a;
    let mut a2_sum = [0.0f64; LANES];
    let mut a2_pxr_sum = [0.0f64; LANES];
    let mut a2_cbs_sum = [0.0f64; LANES];
    for pol in 0..2 {
        let (ex, ey, ez, g_dot_e) = match pol {
            0 => (ex_s, ey_s, ez_s, g_dot_es),
            _ => (ex_p, ey_p, ez_p, g_dot_ep),
        };
        let (v_dot_e, k_dot_e) =
            polarization_terms_lanes(vx, vy, vz, ex, ey, ez, g0, g1, g2_grad, omega_res, delta);
        let q = [
            h,
            gamma,
            vdg,
            k_dot_v,
            k_dot_g,
            g2,
            lane_mul(om, om),
            v_dot_e,
            g_dot_e,
            k_dot_e,
        ];
        let (pxr_num, f_cbs) = quantum_line_factors_lanes(&q);
        let f_pxr = lane_div(pxr_num, detuning);
        let re = lane_add(lane_mul(chi_re, f_pxr), lane_mul(u_re, f_cbs));
        let im = lane_add(lane_mul(chi_im, f_pxr), lane_mul(u_im, f_cbs));
        let a2 = lane_add(lane_mul(re, re), lane_mul(im, im));
        let a2_pxr = lane_mul(
            lane_mul(
                lane_add(lane_mul(chi_re, chi_re), lane_mul(chi_im, chi_im)),
                f_pxr,
            ),
            f_pxr,
        );
        let a2_cbs = lane_mul(
            lane_mul(lane_add(lane_mul(u_re, u_re), lane_mul(u_im, u_im)), f_cbs),
            f_cbs,
        );
        if pol == 0 {
            // The first polarization seeds each sum.
            a2_sum = a2;
            a2_pxr_sum = a2_pxr;
            a2_cbs_sum = a2_cbs;
        } else {
            a2_sum = lane_add(a2_sum, a2);
            a2_pxr_sum = lane_add(a2_pxr_sum, a2_pxr);
            a2_cbs_sum = lane_add(a2_cbs_sum, a2_cbs);
        }
    }
    (a2_sum, a2_pxr_sum, a2_cbs_sum)
}

/// One row of the lane path of [`line_amplitudes`]: the full `[f64; LANES]`
/// column groups through [`amp_lanes`], then the `< LANES` tail columns
/// through the per-element [`amp_elem_at`]. Writes only this row's slices of
/// the three outputs.
fn amp_row(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    row: usize,
    with_components: bool,
    outs: (&mut [f64], &mut [f64], &mut [f64]),
) {
    let n_g = grid.shape()[1];
    let (a2, a2_pxr, a2_cbs) = outs;
    let mut col = 0;
    while col + LANES <= n_g {
        let lanes = std::array::from_fn(|k| {
            let a = &args[k];
            lanes_at(
                a.data(),
                row * a.axis_strides()[0],
                a.axis_strides()[1],
                col,
            )
        });
        let (s, p, c) = amp_lanes(&lanes);
        a2[col..col + LANES].copy_from_slice(&s);
        if with_components {
            a2_pxr[col..col + LANES].copy_from_slice(&p);
            a2_cbs[col..col + LANES].copy_from_slice(&c);
        }
        col += LANES;
    }
    while col < n_g {
        let (s, p, c) = amp_elem_at(args, grid, row * n_g + col);
        a2[col] = s;
        if with_components {
            a2_pxr[col] = p;
            a2_cbs[col] = c;
        }
        col += 1;
    }
}

/// The per-element path of [`line_amplitudes`]: one pass over the flat
/// broadcast grid with `grid.split(i)` and `BcastArg::at_c` per argument per
/// element. Every iteration writes only its own output element, so the result
/// is bit-identical for any `threads`.
fn line_amplitudes_elem(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    with_components: bool,
    threads: usize,
    a2: &mut [f64],
    a2_pxr: &mut [f64],
    a2_cbs: &mut [f64],
) {
    run_parallel(threads, || {
        if with_components {
            (
                a2.par_iter_mut(),
                a2_pxr.par_iter_mut(),
                a2_cbs.par_iter_mut(),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(i, (a, p, c))| {
                    let (x, y, z) = amp_elem_at(args, grid, i);
                    *a = x;
                    *p = y;
                    *c = z;
                });
        } else {
            a2.par_iter_mut()
                .enumerate()
                .for_each(|(i, a)| *a = amp_elem_at(args, grid, i).0);
        }
    });
}

/// The 2-D lane path of [`line_amplitudes`]: each row in fixed
/// `[f64; LANES]` lanes of columns (see [`amp_row`]), parallel over rows
/// through `par_chunks_mut(n_g)` zipped over the outputs. Each row writes
/// only its own output slices, so the bits never depend on the thread count.
/// Only entered when [`lane_rows`] holds.
fn line_amplitudes_lane(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    with_components: bool,
    threads: usize,
    a2: &mut [f64],
    a2_pxr: &mut [f64],
    a2_cbs: &mut [f64],
) {
    let n_g = grid.shape()[1];
    run_parallel(threads, || {
        if with_components {
            (
                a2.par_chunks_mut(n_g),
                a2_pxr.par_chunks_mut(n_g),
                a2_cbs.par_chunks_mut(n_g),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(row, outs)| amp_row(args, grid, row, true, outs));
        } else {
            a2.par_chunks_mut(n_g)
                .enumerate()
                .for_each(|(row, a)| amp_row(args, grid, row, false, (a, &mut [], &mut [])));
        }
    });
}

/// The six `_cxr_kin_core` outputs of [`block_kinematics`], one per grid element.
#[derive(Debug)]
pub struct BlockKinematics {
    /// `omega_res = (v.g - r_num) / denom`.
    pub omega_res: Vec<f64>,
    /// `v.g = vx gx + vy gy + vz gz`.
    pub v_dot_g: Vec<f64>,
    /// `g^2 + 2 k.g`.
    pub detuning: Vec<f64>,
    /// `k.g = omega_res (n.g shifted)`.
    pub k_dot_g: Vec<f64>,
    /// `v.(k + g) = v.g + k.v`.
    pub v_dot_kg: Vec<f64>,
    /// `k.v = omega_res ((1 - denom) + r_den)`.
    pub k_dot_v: Vec<f64>,
}

/// The argument count of [`block_kinematics`].
pub const BLOCK_KINEMATICS_ARGS: usize = 15;

/// `cxr/_block_prologue.py::block_n_dot_g` followed by
/// `cxr/_kernels.py::_cxr_kin_core`, in one pass over the broadcast grid.
///
/// `args` holds `vx, vy, vz, gx, gy, gz, g0, g1, g2_grad, n_dot_g, delta,
/// denom, g2, r_num, r_den` (the grad components `g0, g1, g2_grad`, the
/// unshifted `n_dot_g` and `g2` as the reference passes them), each broadcast
/// over `grid` with NumPy's rules. Per element, in the reference's order:
/// `grad.g = (g0 gx + g1 gy) + g2_grad gz`, the shifted
/// `n.g' = n_dot_g + delta grad.g`, `v.g = (vx gx + vy gy) + vz gz`,
/// `omega = (v.g - r_num) / denom`, `k.v = omega ((1 - denom) + r_den)`,
/// `k.g = omega n.g'`, `v.(k+g) = v.g + k.v` and `detuning = g2 + 2 k.g`.
///
/// On a 2-D grid with lane-shaped arguments (see [`lane_rows`]) the row lane
/// path runs: each row is processed in fixed `[f64; LANES]` lanes of columns
/// through [`kin_lanes`], parallel over rows, which lets the inner loops
/// vectorize; every lane evaluates the identical per-element expression, so
/// the bits are the per-element bits. Every other layout takes the
/// per-element path [`block_kinematics_elem`]. Both paths write only disjoint
/// output slices per iteration, so the result is bit-identical for any
/// `threads`.
///
/// NumPy twins: `block_n_dot_g` and `_cxr_kin_core`.
///
/// Validation: line-recoil-in-medium-root, xray-in-medium-resonance
pub fn block_kinematics(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
) -> Result<BlockKinematics, SpectrumHostError> {
    check_args(args, grid, BLOCK_KINEMATICS_ARGS)?;
    let n = grid.len();
    let mut kin = BlockKinematics {
        omega_res: vec![0.0; n],
        v_dot_g: vec![0.0; n],
        detuning: vec![0.0; n],
        k_dot_g: vec![0.0; n],
        v_dot_kg: vec![0.0; n],
        k_dot_v: vec![0.0; n],
    };
    if lane_rows(args, grid) {
        block_kinematics_lane(args, grid, threads, &mut kin);
    } else {
        block_kinematics_elem(args, grid, threads, &mut kin);
    }
    Ok(kin)
}

/// The six outputs of one grid element from its 15 argument values in the
/// reference's order (see [`block_kinematics`]), in the output order
/// `(omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg, k_dot_v)`. The
/// per-element twin that the lane path re-runs per lane: identical operations
/// in identical order, so the bits match in every lane grouping.
#[inline(always)]
pub(crate) fn kin_elem(v: &[f64; BLOCK_KINEMATICS_ARGS]) -> [f64; 6] {
    let [
        vx,
        vy,
        vz,
        gx,
        gy,
        gz,
        g0,
        g1,
        g2_grad,
        n_dot_g,
        delta,
        denom,
        g2,
        r_num,
        r_den,
    ] = *v;
    let grad_dot_g = g0 * gx + g1 * gy + g2_grad * gz;
    let n_dot_g_blk = n_dot_g + delta * grad_dot_g;
    let v_dot_g = vx * gx + vy * gy + vz * gz;
    let omega_res = (v_dot_g - r_num) / denom;
    let k_dot_v = omega_res * ((1.0 - denom) + r_den);
    let k_dot_g = omega_res * n_dot_g_blk;
    let v_dot_kg = v_dot_g + k_dot_v;
    let detuning = g2 + 2.0 * k_dot_g;
    [omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg, k_dot_v]
}

/// The per-element path's element: [`kin_elem`] at flat index `i`, loading
/// every argument through `BcastArg::at_c` with `grid.split(i)`.
#[inline(always)]
fn kin_elem_at(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize) -> [f64; 6] {
    let c = grid.split(i);
    let v = std::array::from_fn(|k| args[k].at_c(grid, &c));
    kin_elem(&v)
}

/// The six output lanes of one `[f64; LANES]` group of columns of one row:
/// the lane-array copy of [`kin_elem`] (identical operations in identical
/// order per lane), so each lane's bits are the per-element bits. Kept as its
/// own function (not always inlined) so the lane group vectorizes as a
/// compact body.
#[inline]
pub(crate) fn kin_lanes(a: &[[f64; LANES]; BLOCK_KINEMATICS_ARGS]) -> [[f64; LANES]; 6] {
    let [
        vx,
        vy,
        vz,
        gx,
        gy,
        gz,
        g0,
        g1,
        g2_grad,
        n_dot_g,
        delta,
        denom,
        g2,
        r_num,
        r_den,
    ] = *a;
    let grad_dot_g = lane_add(
        lane_add(lane_mul(g0, gx), lane_mul(g1, gy)),
        lane_mul(g2_grad, gz),
    );
    let n_dot_g_blk = lane_add(n_dot_g, lane_mul(delta, grad_dot_g));
    let v_dot_g = lane_add(
        lane_add(lane_mul(vx, gx), lane_mul(vy, gy)),
        lane_mul(vz, gz),
    );
    let omega_res = lane_div(lane_sub(v_dot_g, r_num), denom);
    let k_dot_v = lane_mul(omega_res, lane_add(lane_sub_left(1.0, denom), r_den));
    let k_dot_g = lane_mul(omega_res, n_dot_g_blk);
    let v_dot_kg = lane_add(v_dot_g, k_dot_v);
    let detuning = lane_add(g2, lane_mul_left(2.0, k_dot_g));
    [omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg, k_dot_v]
}

/// One row of the lane path of [`block_kinematics`]: the full
/// `[f64; LANES]` column groups through [`kin_lanes`], then the `< LANES`
/// tail columns through the per-element [`kin_elem_at`]. Writes only this
/// row's slices of the six outputs.
#[allow(clippy::type_complexity)]
fn kin_row(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    row: usize,
    outs: (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ),
) {
    let n_g = grid.shape()[1];
    let mut outs = [outs.0, outs.1, outs.2, outs.3, outs.4, outs.5];
    let mut col = 0;
    while col + LANES <= n_g {
        let lanes = std::array::from_fn(|k| {
            let a = &args[k];
            lanes_at(
                a.data(),
                row * a.axis_strides()[0],
                a.axis_strides()[1],
                col,
            )
        });
        let o = kin_lanes(&lanes);
        for (slot, vals) in outs.iter_mut().zip(o.iter()) {
            slot[col..col + LANES].copy_from_slice(vals);
        }
        col += LANES;
    }
    while col < n_g {
        let o = kin_elem_at(args, grid, row * n_g + col);
        for (slot, val) in outs.iter_mut().zip(o.iter()) {
            slot[col] = *val;
        }
        col += 1;
    }
}

/// The per-element path of [`block_kinematics`]: one pass over the flat
/// broadcast grid with `grid.split(i)` and `BcastArg::at_c` per argument per
/// element. Every iteration writes only its own output element, so the result
/// is bit-identical for any `threads`.
fn block_kinematics_elem(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
    kin: &mut BlockKinematics,
) {
    // Each output is written in place, in parallel: no interleaved buffer to
    // split afterwards on one thread.
    let outputs = (
        kin.omega_res.par_iter_mut(),
        kin.v_dot_g.par_iter_mut(),
        kin.detuning.par_iter_mut(),
        kin.k_dot_g.par_iter_mut(),
        kin.v_dot_kg.par_iter_mut(),
        kin.k_dot_v.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs.into_par_iter().enumerate().for_each(|(i, o)| {
            let [omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg, k_dot_v] =
                kin_elem_at(args, grid, i);
            *o.0 = omega_res;
            *o.1 = v_dot_g;
            *o.2 = detuning;
            *o.3 = k_dot_g;
            *o.4 = v_dot_kg;
            *o.5 = k_dot_v;
        });
    });
}

/// The 2-D lane path of [`block_kinematics`]: each row in fixed
/// `[f64; LANES]` lanes of columns (see [`kin_row`]), parallel over rows
/// through `par_chunks_mut(n_g)` zipped over the six outputs. Each row writes
/// only its own output slices, so the bits never depend on the thread count.
/// Only entered when [`lane_rows`] holds.
fn block_kinematics_lane(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
    kin: &mut BlockKinematics,
) {
    let n_g = grid.shape()[1];
    let outputs = (
        kin.omega_res.par_chunks_mut(n_g),
        kin.v_dot_g.par_chunks_mut(n_g),
        kin.detuning.par_chunks_mut(n_g),
        kin.k_dot_g.par_chunks_mut(n_g),
        kin.v_dot_kg.par_chunks_mut(n_g),
        kin.k_dot_v.par_chunks_mut(n_g),
    );
    run_parallel(threads, || {
        outputs
            .into_par_iter()
            .enumerate()
            .for_each(|(row, outs)| kin_row(args, grid, row, outs));
    });
}

/// The argument count of [`slope_allowed`].
pub const SLOPE_ALLOWED_ARGS: usize = 4;

/// `cxr/_block_prologue.py::block_slope_keep` without the final `keep &`: the
/// sinc slope `denom * (1 / (1 - omega inv_E))` and the positive-mass-shell
/// guard `(denom > 0) & (omega inv_E <= 1 - 1/gamma)`, in one pass.
///
/// `args` holds `denom, omega_res, inv_E, gamma`, each broadcast over `grid`
/// with NumPy's rules. NaN compares False in the guard, as in NumPy.
/// Lane-compatible 2-D grids use fixed-width column groups within each row.
///
/// NumPy twins: `cxr/_recoil.py::_recoil_slope_factor` and
/// `_recoil_line_allowed`. Every iteration writes only its own output pair,
/// so the result is bit-identical for any `threads`.
///
/// Validation: line-recoil-in-medium-root
pub fn slope_allowed(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
) -> Result<(Vec<f64>, Vec<bool>), SpectrumHostError> {
    check_args(args, grid, SLOPE_ALLOWED_ARGS)?;
    let n = grid.len();
    let mut slope = vec![0.0f64; n];
    let mut allowed = vec![false; n];
    if lane_rows(args, grid) {
        let args = args.try_into().expect("validated slope argument count");
        let n_g = grid.shape()[1];
        run_parallel(threads, || {
            (slope.par_chunks_mut(n_g), allowed.par_chunks_mut(n_g))
                .into_par_iter()
                .enumerate()
                .for_each(|(row, (s, a))| {
                    let mut col = 0;
                    while col + LANES <= n_g {
                        let [denom, omega, inv_e, gamma] = load_lanes(args, row, col);
                        let fraction = lane_mul(omega, inv_e);
                        let reciprocal = lane_div([1.0; LANES], lane_sub_left(1.0, fraction));
                        let limit = lane_sub_left(1.0, lane_div([1.0; LANES], gamma));
                        s[col..col + LANES].copy_from_slice(&lane_mul(denom, reciprocal));
                        let mask: [bool; LANES] =
                            std::array::from_fn(|k| (denom[k] > 0.0) & (fraction[k] <= limit[k]));
                        a[col..col + LANES].copy_from_slice(&mask);
                        col += LANES;
                    }
                    for col in col..n_g {
                        (s[col], a[col]) = slope_allowed_at(args, grid, row * n_g + col);
                    }
                });
        });
    } else {
        run_parallel(threads, || {
            (slope.par_iter_mut(), allowed.par_iter_mut())
                .into_par_iter()
                .enumerate()
                .for_each(|(i, (s, a))| (*s, *a) = slope_allowed_at(args, grid, i));
        });
    }
    Ok((slope, allowed))
}

#[inline(always)]
fn slope_allowed_at(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize) -> (f64, bool) {
    let c = grid.split(i);
    let [denom, omega, inv_e, gamma] = std::array::from_fn(|k| args[k].at_c(grid, &c));
    slope_allowed_elem(denom, omega, inv_e, gamma)
}

#[inline(always)]
pub(crate) fn slope_allowed_elem(denom: f64, omega: f64, inv_e: f64, gamma: f64) -> (f64, bool) {
    (
        denom * (1.0 / (1.0 - omega * inv_e)),
        (denom > 0.0) & (omega * inv_e <= 1.0 - 1.0 / gamma),
    )
}

/// The five outputs of [`escape_weights`], one per grid element.
#[derive(Debug)]
pub struct EscapeWeights {
    /// `T_abs = T_raw * piece_fraction`.
    pub t_abs: Vec<f64>,
    /// `pref = alpha_fs * omega / pref_c1 * (t_L * t_L) * T_abs`.
    pub pref: Vec<f64>,
    /// `a_width = denom * t_L / two_hbarc * 1`.
    pub a_width: Vec<f64>,
    /// `weight = pref * A2 * WM`.
    pub weight: Vec<f64>,
    /// `isfinite(weight) & (weight > 0)`.
    pub ok: Vec<bool>,
}

/// The argument count of [`escape_weights`].
pub const ESCAPE_WEIGHTS_ARGS: usize = 10;

/// `cxr/_batched.py::_escape_weights` after the transmission call, in one
/// pass over the broadcast grid.
///
/// `args` holds `omega_res, t_L, T_raw, piece_fraction, denom, A2, WM,
/// alpha_fs, pref_c1, two_hbarc`, each broadcast over `grid` with NumPy's
/// rules. Per element, in the reference's order: `T_abs = T_raw *
/// piece_fraction` (the in-place `T_abs *= piece_fraction`), `pref =
/// alpha_fs * omega / pref_c1 * (t_L * t_L) * T_abs` (`_cxr_weight_core`),
/// `a_width = denom * t_L / two_hbarc * 1.0` (the reference multiplies by
/// `ones_like`), `weight = pref * A2 * WM` and `ok = isfinite(weight) &
/// (weight > 0)`; the caller applies `keep & ok`.
///
/// NumPy twins: `_escape_weights` and `cxr/_kernels.py::_cxr_weight_core`.
/// Every iteration writes only its own output element, so the result is
/// bit-identical for any `threads`.
///
/// Validation: segment-escape-average
pub fn escape_weights(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
) -> Result<EscapeWeights, SpectrumHostError> {
    check_args(args, grid, ESCAPE_WEIGHTS_ARGS)?;
    let n = grid.len();
    let mut out = EscapeWeights {
        t_abs: vec![0.0; n],
        pref: vec![0.0; n],
        a_width: vec![0.0; n],
        weight: vec![0.0; n],
        ok: vec![false; n],
    };
    let outputs = (
        out.t_abs.par_iter_mut(),
        out.pref.par_iter_mut(),
        out.a_width.par_iter_mut(),
        out.weight.par_iter_mut(),
        out.ok.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (t_abs, pref, a_width, weight, ok))| {
                let c = grid.split(i);
                let [
                    omega,
                    t_l,
                    t_raw,
                    fraction,
                    denom,
                    a2,
                    wm,
                    alpha_fs,
                    pref_c1,
                    two_hbarc,
                ] = std::array::from_fn(|k| args[k].at_c(grid, &c));
                let t = t_raw * fraction;
                let p = alpha_fs * omega / pref_c1 * (t_l * t_l) * t;
                let w = p * a2 * wm;
                *t_abs = t;
                *pref = p;
                *a_width = denom * t_l / two_hbarc * 1.0;
                *weight = w;
                *ok = w.is_finite() & (w > 0.0);
            });
    });
    Ok(out)
}

/// The argument count of [`recoil_pair_tail`].
pub const RECOIL_PAIR_TAIL_ARGS: usize = 9;

/// The tail of `cxr/_block_prologue.py::block_recoil_pair`: `(denom_vac,
/// v_dot_g)` with `denom_vac = denom_row + r_den` and `v_dot_g = (vx gx + vy
/// gy + vz gz) - r_num`, in one pass over the broadcast grid.
///
/// `args` holds `vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den`, each
/// broadcast over `grid` with NumPy's rules. Lane-compatible 2-D grids use
/// fixed-width column groups within each row. Every iteration writes only
/// its own output pair, so the result is bit-identical for any `threads`.
///
/// Validation: line-recoil-in-medium-root
pub fn recoil_pair_tail(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), SpectrumHostError> {
    check_args(args, grid, RECOIL_PAIR_TAIL_ARGS)?;
    let n = grid.len();
    let mut denom_vac = vec![0.0f64; n];
    let mut v_dot_g = vec![0.0f64; n];
    if lane_rows(args, grid) {
        let args = args
            .try_into()
            .expect("validated recoil pair argument count");
        let n_g = grid.shape()[1];
        run_parallel(threads, || {
            (denom_vac.par_chunks_mut(n_g), v_dot_g.par_chunks_mut(n_g))
                .into_par_iter()
                .enumerate()
                .for_each(|(row, (d, v))| {
                    let mut col = 0;
                    while col + LANES <= n_g {
                        let [vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den] =
                            load_lanes(args, row, col);
                        let dot = lane_add(
                            lane_add(lane_mul(vx, gx), lane_mul(vy, gy)),
                            lane_mul(vz, gz),
                        );
                        d[col..col + LANES].copy_from_slice(&lane_add(denom_row, r_den));
                        v[col..col + LANES].copy_from_slice(&lane_sub(dot, r_num));
                        col += LANES;
                    }
                    for col in col..n_g {
                        (d[col], v[col]) = recoil_pair_tail_at(args, grid, row * n_g + col);
                    }
                });
        });
    } else {
        run_parallel(threads, || {
            (denom_vac.par_iter_mut(), v_dot_g.par_iter_mut())
                .into_par_iter()
                .enumerate()
                .for_each(|(i, (d, v))| (*d, *v) = recoil_pair_tail_at(args, grid, i));
        });
    }
    Ok((denom_vac, v_dot_g))
}

#[inline(always)]
fn recoil_pair_tail_at(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize) -> (f64, f64) {
    let c = grid.split(i);
    let [vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den] =
        std::array::from_fn(|k| args[k].at_c(grid, &c));
    recoil_pair_tail_elem([vx, vy, vz], [gx, gy, gz], r_num, denom_row, r_den)
}

#[inline(always)]
pub(crate) fn recoil_pair_tail_elem(
    [vx, vy, vz]: [f64; 3],
    [gx, gy, gz]: [f64; 3],
    r_num: f64,
    denom_row: f64,
    r_den: f64,
) -> (f64, f64) {
    (denom_row + r_den, vx * gx + vy * gy + vz * gz - r_num)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::tests::{Key, assert_same_bits, broadcast_args, special};

    #[test]
    fn recoil_pair_tail_lanes_match_per_element() {
        for cols in 1..=11 {
            let lane_grid = BcastGrid::new(vec![19, cols]).unwrap();
            let elem_grid = BcastGrid::new(vec![1, 19, cols]).unwrap();
            for shift in 0..4 {
                let value = |k, i| special(i + 3 * k + 7 * shift);
                let lane_args = broadcast_args(&lane_grid, RECOIL_PAIR_TAIL_ARGS, shift, value);
                let elem_args = broadcast_args(&elem_grid, RECOIL_PAIR_TAIL_ARGS, shift, value);
                assert!(lane_rows(&lane_args, &lane_grid));
                assert!(!lane_rows(&elem_args, &elem_grid));
                let want = recoil_pair_tail(&elem_args, &elem_grid, 1).unwrap();
                for threads in [1, 4, 11] {
                    let got = recoil_pair_tail(&lane_args, &lane_grid, threads).unwrap();
                    let elem = recoil_pair_tail(&elem_args, &elem_grid, threads).unwrap();
                    assert_same_bits(&got.0, &want.0);
                    assert_same_bits(&got.1, &want.1);
                    assert_same_bits(&elem.0, &want.0);
                    assert_same_bits(&elem.1, &want.1);
                }
            }
        }
    }

    #[test]
    fn slope_allowed_lanes_match_per_element() {
        for cols in 1..=11 {
            let lane_grid = BcastGrid::new(vec![19, cols]).unwrap();
            let elem_grid = BcastGrid::new(vec![1, 19, cols]).unwrap();
            for shift in 0..4 {
                let value = |k, i| special(i + k + shift);
                let lane_args = broadcast_args(&lane_grid, SLOPE_ALLOWED_ARGS, shift, value);
                let elem_args = broadcast_args(&elem_grid, SLOPE_ALLOWED_ARGS, shift, value);
                assert!(lane_rows(&lane_args, &lane_grid));
                assert!(!lane_rows(&elem_args, &elem_grid));
                let want = slope_allowed(&elem_args, &elem_grid, 1).unwrap();
                for threads in [1, 4, 11] {
                    let got = slope_allowed(&lane_args, &lane_grid, threads).unwrap();
                    let elem = slope_allowed(&elem_args, &elem_grid, threads).unwrap();
                    assert_same_bits(&got.0, &want.0);
                    assert_eq!(got.1, want.1);
                    assert_same_bits(&elem.0, &want.0);
                    assert_eq!(elem.1, want.1);
                }
            }
        }
    }

    #[test]
    fn escape_weights_and_recoil_tail_keep_the_reference_order() {
        let grid_ab = BcastGrid::new(vec![3, 4]).unwrap();
        let col = |values: Vec<f64>| BcastArg::new(grid_ab.shape(), &[3, 1], values).unwrap();
        let row = |values: Vec<f64>| BcastArg::new(grid_ab.shape(), &[1, 4], values).unwrap();
        let block = |f: fn(usize) -> f64| {
            BcastArg::new(
                grid_ab.shape(),
                &[3, 4],
                (0..12).map(f).collect::<Vec<f64>>(),
            )
            .unwrap()
        };
        let scalar = |v: f64| BcastArg::scalar(v, 2);
        let args = vec![
            block(|i| 1.0e3 + 37.0 * i as f64),
            col(vec![12.0, 0.5, 3.25]),
            block(|i| if i == 5 { f64::NAN } else { 0.1 * i as f64 }),
            col(vec![0.25, 1.0, 0.75]),
            block(|i| 1.0e-5 * (i as f64 - 3.0)),
            block(|i| {
                if i == 7 {
                    f64::INFINITY
                } else {
                    2.0 + i as f64
                }
            }),
            row(vec![0.5, 1.0, -1.0, 0.0]),
            scalar(1.0 / 137.035_999_084),
            scalar(39.478_417_604_357_43),
            scalar(3_946.539_6),
        ];
        let one = escape_weights(&args, &grid_ab, 1).unwrap();
        for i in 0..12 {
            let at = |k: usize| args[k].at(&grid_ab, i);
            let t = at(2) * at(3);
            let p = at(7) * at(0) / at(8) * (at(1) * at(1)) * t;
            let w = p * at(5) * at(6);
            assert_eq!(one.t_abs[i].to_bits(), t.to_bits());
            assert_eq!(one.pref[i].to_bits(), p.to_bits());
            assert_eq!(
                one.a_width[i].to_bits(),
                (at(4) * at(1) / at(9) * 1.0).to_bits()
            );
            assert_eq!(one.weight[i].to_bits(), w.to_bits());
            assert_eq!(one.ok[i], w.is_finite() && w > 0.0);
        }
        let many = escape_weights(&args, &grid_ab, 5).unwrap();
        assert!(
            one.weight
                .iter()
                .zip(&many.weight)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let tail_args = vec![
            col(vec![0.1, 0.2, 0.3]),
            col(vec![0.4, 0.5, 0.6]),
            col(vec![0.7, 0.8, 0.9]),
            row(vec![1.0, 2.0, 3.0, 4.0]),
            row(vec![-1.0, 0.5, 0.25, 2.0]),
            row(vec![3.0, -2.0, 1.0, 0.0]),
            block(|i| 1.0e-9 * i as f64),
            col(vec![1.0e-4, 2.0e-4, 3.0e-4]),
            block(|i| 2.0e-9 * i as f64),
        ];
        let (denom_vac, v_dot_g) = recoil_pair_tail(&tail_args, &grid_ab, 3).unwrap();
        for i in 0..12 {
            let at = |k: usize| tail_args[k].at(&grid_ab, i);
            let v = at(0) * at(3) + at(1) * at(4) + at(2) * at(5) - at(6);
            assert_eq!(v_dot_g[i].to_bits(), v.to_bits());
            assert_eq!(denom_vac[i].to_bits(), (at(7) + at(8)).to_bits());
        }
    }

    #[test]
    fn block_kinematics_keeps_the_reference_order_for_any_threads() {
        let grid_ab = BcastGrid::new(vec![3, 4]).unwrap();
        let col = |values: Vec<f64>| BcastArg::new(grid_ab.shape(), &[3, 1], values).unwrap();
        let row = |values: Vec<f64>| BcastArg::new(grid_ab.shape(), &[1, 4], values).unwrap();
        let block = |f: fn(usize) -> f64| {
            BcastArg::new(
                grid_ab.shape(),
                &[3, 4],
                (0..12).map(f).collect::<Vec<f64>>(),
            )
            .unwrap()
        };
        let args = vec![
            col(vec![0.1, 0.2, -0.3]),
            col(vec![0.05, -0.1, 0.2]),
            col(vec![0.99, 0.97, 0.95]),
            row(vec![1.1, -2.2, 3.3, 0.0]),
            row(vec![0.4, 0.5, -0.6, 1.0]),
            row(vec![2.0, -1.0, 0.5, 3.0]),
            col(vec![0.0, 0.3, -0.7]),
            col(vec![1.0, -0.2, 0.1]),
            col(vec![0.5, 0.5, -0.25]),
            row(vec![0.7, 0.8, -0.9, 0.1]),
            block(|i| 1.0e-6 * (i as f64 + 1.0)),
            block(|i| 1.0e-5 + 1.0e-7 * i as f64),
            row(vec![9.0, 8.0, 7.0, 6.0]),
            block(|i| 1.0e-9 * i as f64),
            block(|i| 2.0e-9 * i as f64),
        ];
        let one = block_kinematics(&args, &grid_ab, 1).unwrap();
        for i in 0..12 {
            let at = |k: usize| args[k].at(&grid_ab, i);
            let v_dot_g = at(0) * at(3) + at(1) * at(4) + at(2) * at(5);
            let omega = (v_dot_g - at(13)) / at(11);
            let n_dot_g = at(9) + at(10) * (at(6) * at(3) + at(7) * at(4) + at(8) * at(5));
            let k_dot_v = omega * ((1.0 - at(11)) + at(14));
            let k_dot_g = omega * n_dot_g;
            assert_eq!(one.omega_res[i].to_bits(), omega.to_bits());
            assert_eq!(one.v_dot_g[i].to_bits(), v_dot_g.to_bits());
            assert_eq!(one.k_dot_v[i].to_bits(), k_dot_v.to_bits());
            assert_eq!(one.k_dot_g[i].to_bits(), k_dot_g.to_bits());
            assert_eq!(one.v_dot_kg[i].to_bits(), (v_dot_g + k_dot_v).to_bits());
            assert_eq!(
                one.detuning[i].to_bits(),
                (at(12) + 2.0 * k_dot_g).to_bits()
            );
        }
        let many = block_kinematics(&args, &grid_ab, 7).unwrap();
        assert!(
            one.detuning
                .iter()
                .zip(&many.detuning)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(matches!(
            block_kinematics(&args[..14], &grid_ab, 1),
            Err(SpectrumHostError::BroadcastShape)
        ));
    }

    #[test]
    fn slope_allowed_matches_the_guard_and_its_nan_handling() {
        let grid_ab = BcastGrid::new(vec![5]).unwrap();
        let arg = |values: Vec<f64>| BcastArg::new(grid_ab.shape(), &[5], values).unwrap();
        let args = vec![
            arg(vec![1.0e-5, -1.0e-5, f64::NAN, 2.0e-5, 0.0]),
            arg(vec![3.0e3, 3.0e3, 3.0e3, 5.0e8, 1.0e3]),
            arg(vec![1.0e-7, 1.0e-7, 1.0e-7, 1.0e-7, 0.0]),
            arg(vec![40.0, 40.0, 40.0, 1.5, 2.0]),
        ];
        let (slope, allowed) = slope_allowed(&args, &grid_ab, 3).unwrap();
        assert_eq!(allowed, vec![true, false, false, false, false]);
        assert_eq!(
            slope[0].to_bits(),
            (1.0e-5_f64 * (1.0 / (1.0 - 3.0e3 * 1.0e-7))).to_bits()
        );
        assert!(slope[2].is_nan());
    }

    fn grid() -> Vec<f64> {
        vec![1.0e3, 2.0e3, 4.0e3, 8.0e3, 1.6e4, 3.2e4]
    }

    fn delta_tab() -> Vec<f64> {
        vec![1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6, 5.0e-6, 6.0e-6]
    }

    #[test]
    fn root_is_thread_count_invariant() {
        let g = grid();
        let d = delta_tab();
        // The production layouts: (4, 5) blocks with (4, 1) columns.
        let grid_ab = BcastGrid::new(vec![4, 5]).unwrap();
        let block = |f: fn(usize) -> f64| {
            BcastArg::new(
                grid_ab.shape(),
                &[4, 5],
                (0..20).map(f).collect::<Vec<f64>>(),
            )
            .unwrap()
        };
        let col = |f: fn(usize) -> f64| {
            BcastArg::new(
                grid_ab.shape(),
                &[4, 1],
                (0..4).map(f).collect::<Vec<f64>>(),
            )
            .unwrap()
        };
        let dv = block(|i| 0.9 + 0.01 * i as f64);
        let vg = block(|i| 3.0 + 0.2 * i as f64);
        let vdg = col(|i| 0.05 * i as f64 - 0.1);
        let g2 = col(|i| 0.3 * i as f64);
        let mut reference: Option<InMediumRoot> = None;
        for threads in [1usize, 2, 7] {
            let got = in_medium_root(
                &dv,
                &vg,
                Some(&vdg),
                Some(&g2),
                &d,
                &g,
                1973.269804,
                1.0e-3,
                &grid_ab,
                threads,
            )
            .expect("valid inputs");
            match &reference {
                None => reference = Some(got),
                Some(want) => {
                    assert_eq!(
                        got.denom.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.denom.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(got.delta, want.delta);
                }
            }
        }
        // The bulk default when v_dot_grad is omitted: vdg = dv - 1 per element.
        let got = in_medium_root(
            &dv,
            &vg,
            None,
            Some(&g2),
            &d,
            &g,
            1973.269804,
            1.0e-3,
            &grid_ab,
            3,
        )
        .expect("valid inputs");
        let bulk = block(|i| (0.9 + 0.01 * i as f64) - 1.0);
        let want = in_medium_root(
            &dv,
            &vg,
            Some(&bulk),
            Some(&g2),
            &d,
            &g,
            1973.269804,
            1.0e-3,
            &grid_ab,
            1,
        )
        .expect("valid inputs");
        assert_eq!(got.denom, want.denom);
        assert_eq!(got.delta, want.delta);
    }

    #[test]
    fn root_hand_computed_single_element() {
        // One element, no grad2: three passes of the fixed point, hand-computed.
        let g = vec![1.0, 2.0, 4.0];
        let d = vec![0.1, 0.2, 0.3];
        let grid0 = BcastGrid::new(vec![1]).unwrap();
        let dv = BcastArg::scalar(1.0, 1);
        let vg = BcastArg::scalar(3.0, 1);
        let vdg = BcastArg::scalar(0.5, 1);
        let got = in_medium_root(&dv, &vg, Some(&vdg), None, &d, &g, 2.0, 1.0e-3, &grid0, 1)
            .expect("valid inputs");
        let hbarc = 2.0;
        let mut denom = 1.0f64;
        let mut previous = denom;
        let mut delta = 0.0f64;
        for _ in 0..3 {
            let e_res = hbarc * (3.0 / denom);
            let (idx, frac, below, above) = bracket_elem(&g, e_res);
            delta = gather1d_elem(idx, frac, below, above, &d);
            previous = denom;
            denom = 1.0 - delta * 0.5;
        }
        let settled = (denom - previous).abs() <= 1.0e-3 * denom.abs();
        assert_eq!(got.delta[0], delta);
        assert_eq!(
            got.denom[0].to_bits(),
            (if settled { denom } else { f64::NAN }).to_bits()
        );
        // Unsettled (rtol = 0 with a root that moves every pass): NaN fill.
        let d_osc = vec![0.1, 0.9, 0.3];
        let unsettled =
            in_medium_root(&dv, &vg, Some(&vdg), None, &d_osc, &g, 0.5, 0.0, &grid0, 1).unwrap();
        assert!(unsettled.denom[0].is_nan());
    }

    #[test]
    fn root_rejects_bad_tables_not_panics() {
        let grid0 = BcastGrid::new(vec![2]).unwrap();
        let dv = BcastArg::scalar(1.0, 1);
        let vg = BcastArg::scalar(3.0, 1);
        let g = grid();
        assert!(matches!(
            in_medium_root(
                &dv,
                &vg,
                None,
                None,
                &delta_tab(),
                &[1.0],
                1.0,
                1.0e-3,
                &grid0,
                1
            ),
            Err(SpectrumHostError::GridTooShort)
        ));
        assert!(matches!(
            in_medium_root(
                &dv,
                &vg,
                None,
                None,
                &[0.1, 0.2],
                &g,
                1.0,
                1.0e-3,
                &grid0,
                1
            ),
            Err(SpectrumHostError::TableLengthMismatch)
        ));
    }

    /// The 28 amplitude arguments over a (2, 3) grid: v/grad columns, e rows,
    /// the rest full-grid, h scalar.
    fn amp_args(rng_values: &[f64]) -> (BcastGrid, Vec<BcastArg<'static>>) {
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        let mut args = Vec::new();
        let mut k = 0;
        let mut take = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let v: Vec<f64> = rng_values[k..k + n].to_vec();
            k += n;
            BcastArg::new(grid.shape(), shape, v).unwrap()
        };
        // vx, vy, vz (2,1)
        for _ in 0..3 {
            args.push(take(&[2, 1]));
        }
        // ex_s..ez_p (1,3) x6
        for _ in 0..6 {
            args.push(take(&[1, 3]));
        }
        // g0, g1, g2_grad (2,1) x3
        for _ in 0..3 {
            args.push(take(&[2, 1]));
        }
        // omega_res, delta (2,3) x2
        for _ in 0..2 {
            args.push(take(&[2, 3]));
        }
        // g_dot_es, g_dot_ep (1,3) x2
        for _ in 0..2 {
            args.push(take(&[1, 3]));
        }
        // chi_re, chi_im, u_re, u_im, g2, om, vdg, k_dot_g, k_dot_v, detuning (2,3) x10
        for _ in 0..10 {
            args.push(take(&[2, 3]));
        }
        // gamma (2,1)
        args.push(take(&[2, 1]));
        // h scalar
        args.push(BcastArg::scalar(rng_values[k], 2));
        assert_eq!(args.len(), LINE_AMPLITUDE_ARGS);
        (grid, args)
    }

    #[test]
    fn amplitudes_are_thread_count_invariant() {
        let values: Vec<f64> = (0..120).map(|i| 0.01 * (i as f64 - 60.0)).collect();
        let (grid, args) = amp_args(&values);
        for with_components in [false, true] {
            let mut reference: Option<LineAmplitudes> = None;
            for threads in [1usize, 2, 7] {
                let got = line_amplitudes(&args, &grid, with_components, threads).unwrap();
                match &reference {
                    None => reference = Some(got),
                    Some(want) => {
                        assert_eq!(
                            got.a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            want.a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                        assert_eq!(got.a2_pxr.is_some(), want.a2_pxr.is_some());
                        if let (Some(g), Some(w)) = (&got.a2_pxr, &want.a2_pxr) {
                            assert_eq!(g, w);
                        }
                        if let (Some(g), Some(w)) = (&got.a2_cbs, &want.a2_cbs) {
                            assert_eq!(g, w);
                        }
                    }
                }
            }
            let want = reference.unwrap();
            assert_eq!(want.a2_pxr.is_some(), with_components);
            assert_eq!(want.a2_cbs.is_some(), with_components);
        }
    }

    #[test]
    fn amplitudes_match_a_hand_computed_element() {
        // One element (1,1) grid, all scalars: hand-compute one polarization pair.
        let grid0 = BcastGrid::new(vec![1, 1]).unwrap();
        let vals = |v: f64| BcastArg::scalar(v, 2);
        let args: Vec<BcastArg<'_>> = vec![
            vals(0.5),                   // vx
            vals(-0.2),                  // vy
            vals(0.1),                   // vz
            vals(1.0),                   // ex_s
            vals(0.0),                   // ey_s
            vals(0.0),                   // ez_s
            vals(0.0),                   // ex_p
            vals(1.0),                   // ey_p
            vals(0.0),                   // ez_p
            vals(0.3),                   // g0
            vals(-0.1),                  // g1
            vals(0.2),                   // g2_grad
            vals(2.0),                   // omega_res
            vals(1.0e-5),                // delta
            vals(0.4),                   // g_dot_es
            vals(-0.3),                  // g_dot_ep
            vals(1.0e-4),                // chi_re
            vals(2.0e-5),                // chi_im
            vals(3.0e-3),                // u_re
            vals(-1.0e-3),               // u_im
            vals(5.0),                   // g2
            vals(2.0),                   // om
            vals(1.5),                   // vdg
            vals(0.2),                   // k_dot_g
            vals(0.1),                   // k_dot_v
            vals(1.05),                  // gamma
            vals(4.9),                   // detuning
            vals(0.0038620751509868307), // h
        ];
        assert_eq!(args.len(), LINE_AMPLITUDE_ARGS);
        let got = line_amplitudes(&args, &grid0, true, 1).unwrap();
        // Hand-compute both polarizations.
        let mut a2 = 0.0;
        let mut a2p = 0.0;
        let mut a2c = 0.0;
        for pol in 0..2 {
            let (ex, ey, ez, g_dot_e) = match pol {
                0 => (1.0, 0.0, 0.0, 0.4),
                _ => (0.0, 1.0, 0.0, -0.3),
            };
            let v_dot_e = 0.5 * ex + -0.2 * ey + 0.1 * ez;
            let k_dot_e = 2.0 * 1.0e-5 * (0.3 * ex + -0.1 * ey + 0.2 * ez);
            let q = [
                0.0038620751509868307,
                1.05,
                1.5,
                0.1,
                0.2,
                5.0,
                2.0 * 2.0,
                v_dot_e,
                g_dot_e,
                k_dot_e,
            ];
            let (pxr_num, f_cbs) = quantum_line_factors_elem(&q);
            let f_pxr = pxr_num / 4.9;
            let re = 1.0e-4 * f_pxr + 3.0e-3 * f_cbs;
            let im = 2.0e-5 * f_pxr + -1.0e-3 * f_cbs;
            let a2_ = re * re + im * im;
            let a2p_ = (1.0e-4 * 1.0e-4 + 2.0e-5 * 2.0e-5) * f_pxr * f_pxr;
            let a2c_ = (3.0e-3 * 3.0e-3 + -1.0e-3 * -1.0e-3) * f_cbs * f_cbs;
            if pol == 0 {
                a2 = a2_;
                a2p = a2p_;
                a2c = a2c_;
            } else {
                a2 += a2_;
                a2p += a2p_;
                a2c += a2c_;
            }
        }
        assert_eq!(got.a2[0].to_bits(), a2.to_bits());
        assert_eq!(got.a2_pxr.as_ref().unwrap()[0].to_bits(), a2p.to_bits());
        assert_eq!(got.a2_cbs.as_ref().unwrap()[0].to_bits(), a2c.to_bits());
    }

    #[test]
    fn amplitudes_reject_wrong_argument_count() {
        let grid0 = BcastGrid::new(vec![2]).unwrap();
        let args: Vec<BcastArg<'_>> = (0..10).map(|_| BcastArg::scalar(1.0, 1)).collect();
        assert!(matches!(
            line_amplitudes(&args, &grid0, false, 1),
            Err(SpectrumHostError::BroadcastShape)
        ));
    }

    /// Deterministic pseudo-random f64 in `[-0.5, 0.5)` from an LCG.
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    /// Special values: signed zeros, NaN, both infinities, a negative value
    /// (a `sqrt` argument can go negative), zero denominators, and extreme
    /// magnitudes.
    const SPECIALS: [f64; 10] = [
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        1.0e-300,
        1.0e300,
        0.5,
        -2.5,
    ];

    /// A pseudo-random value, with every seventh slot a special value.
    fn pick(state: &mut u64, i: usize) -> f64 {
        if i % 7 == 3 {
            SPECIALS[i % SPECIALS.len()]
        } else {
            lcg(state)
        }
    }

    /// `count` arguments over a 2-D `grid`, cycling through the production
    /// layouts: a `(nb, N_g)` block, an `(nb, 1)` column, a `(1, N_g)` row, a
    /// 1-D `(N_g,)` row and a scalar.
    fn mixed_args(grid: &BcastGrid, count: usize, state: &mut u64) -> Vec<BcastArg<'static>> {
        let nb = grid.shape()[0];
        let n_g = grid.shape()[1];
        (0..count)
            .map(|k| {
                let mut data = |n: usize| {
                    (0..n)
                        .map(|i| pick(state, k * 131 + i))
                        .collect::<Vec<f64>>()
                };
                match (k + n_g) % 5 {
                    0 => BcastArg::new(grid.shape(), &[nb, n_g], data(nb * n_g)).unwrap(),
                    1 => BcastArg::new(grid.shape(), &[nb, 1], data(nb)).unwrap(),
                    2 => BcastArg::new(grid.shape(), &[1, n_g], data(n_g)).unwrap(),
                    3 => BcastArg::scalar(pick(state, k), 2),
                    _ => BcastArg::new(grid.shape(), &[n_g], data(n_g)).unwrap(),
                }
            })
            .collect()
    }

    #[test]
    fn line_amplitudes_lane_path_matches_the_per_element_path_bit_for_bit() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        // Row lengths 1 to 11 cover every lane-group tail.
        for n_g in 1..=11usize {
            for nb in [1usize, 2, 5] {
                let grid = BcastGrid::new(vec![nb, n_g]).unwrap();
                assert!(lane_rows(
                    &mixed_args(&grid, LINE_AMPLITUDE_ARGS, &mut state),
                    &grid
                ));
                let args = mixed_args(&grid, LINE_AMPLITUDE_ARGS, &mut state);
                for with_components in [false, true] {
                    let n = grid.len();
                    let mut lane = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
                    let mut elem = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
                    for threads in [1usize, 3, 8] {
                        let [l0, l1, l2] = &mut lane;
                        let [e0, e1, e2] = &mut elem;
                        line_amplitudes_lane(&args, &grid, with_components, threads, l0, l1, l2);
                        line_amplitudes_elem(&args, &grid, with_components, threads, e0, e1, e2);
                        for k in 0..3 {
                            for i in 0..n {
                                assert_eq!(
                                    lane[k][i].key(),
                                    elem[k][i].key(),
                                    "n_g={n_g} nb={nb} wc={with_components} threads={threads} out={k} i={i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn line_amplitudes_public_routes_lane_on_2d_and_element_otherwise() {
        let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
        // A 2-D grid: the public entry point takes the lane path, and the
        // result is the per-element path's bits.
        let grid = BcastGrid::new(vec![3, 7]).unwrap();
        let args = mixed_args(&grid, LINE_AMPLITUDE_ARGS, &mut state);
        for with_components in [false, true] {
            let got = line_amplitudes(&args, &grid, with_components, 4).unwrap();
            let n = grid.len();
            let mut a2 = vec![0.0; n];
            let mut pxr = vec![0.0; n];
            let mut cbs = vec![0.0; n];
            line_amplitudes_elem(
                &args,
                &grid,
                with_components,
                1,
                &mut a2,
                &mut pxr,
                &mut cbs,
            );
            assert_eq!(
                got.a2.iter().map(|v| v.key()).collect::<Vec<_>>(),
                a2.iter().map(|v| v.key()).collect::<Vec<_>>()
            );
            match (got.a2_pxr, with_components) {
                (Some(g), true) => assert_eq!(
                    g.iter().map(|v| v.key()).collect::<Vec<_>>(),
                    pxr.iter().map(|v| v.key()).collect::<Vec<_>>()
                ),
                (None, false) => {}
                _ => panic!("component presence must follow with_components"),
            }
        }
        // A 1-D grid and a 3-D grid: not lane-eligible, the per-element path
        // runs, and the public result still matches it bit for bit.
        for shape in [vec![13usize], vec![2, 3, 4]] {
            let grid = BcastGrid::new(shape.clone()).unwrap();
            let count = shape.iter().product::<usize>();
            let args: Vec<BcastArg<'_>> = (0..LINE_AMPLITUDE_ARGS)
                .map(|k| {
                    BcastArg::new(grid.shape(), &shape, {
                        let mut s = state;
                        (0..count)
                            .map(|i| pick(&mut s, k * 17 + i))
                            .collect::<Vec<f64>>()
                    })
                    .unwrap()
                })
                .collect();
            assert!(!lane_rows(&args, &grid));
            let got = line_amplitudes(&args, &grid, true, 3).unwrap();
            let mut e0 = vec![0.0; count];
            let mut e1 = vec![0.0; count];
            let mut e2 = vec![0.0; count];
            line_amplitudes_elem(&args, &grid, true, 1, &mut e0, &mut e1, &mut e2);
            let elem = [e0, e1, e2];
            let got_all = [
                &got.a2,
                got.a2_pxr.as_ref().unwrap(),
                got.a2_cbs.as_ref().unwrap(),
            ];
            for (g, e) in got_all.iter().zip(elem.iter()) {
                assert_eq!(
                    g.iter().map(|v| v.key()).collect::<Vec<_>>(),
                    e.iter().map(|v| v.key()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn block_kinematics_lane_path_matches_the_per_element_path_bit_for_bit() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        // Row lengths 1 to 11 cover every lane-group tail.
        for n_g in 1..=11usize {
            for nb in [1usize, 4] {
                let grid = BcastGrid::new(vec![nb, n_g]).unwrap();
                let args = mixed_args(&grid, BLOCK_KINEMATICS_ARGS, &mut state);
                assert!(lane_rows(&args, &grid));
                let n = grid.len();
                let zero = || BlockKinematics {
                    omega_res: vec![0.0; n],
                    v_dot_g: vec![0.0; n],
                    detuning: vec![0.0; n],
                    k_dot_g: vec![0.0; n],
                    v_dot_kg: vec![0.0; n],
                    k_dot_v: vec![0.0; n],
                };
                let mut lane = zero();
                let mut elem = zero();
                for threads in [1usize, 3, 8] {
                    block_kinematics_lane(&args, &grid, threads, &mut lane);
                    block_kinematics_elem(&args, &grid, threads, &mut elem);
                    for (l, e) in [
                        (&lane.omega_res, &elem.omega_res),
                        (&lane.v_dot_g, &elem.v_dot_g),
                        (&lane.detuning, &elem.detuning),
                        (&lane.k_dot_g, &elem.k_dot_g),
                        (&lane.v_dot_kg, &elem.v_dot_kg),
                        (&lane.k_dot_v, &elem.k_dot_v),
                    ] {
                        for i in 0..n {
                            assert_eq!(
                                l[i].key(),
                                e[i].key(),
                                "n_g={n_g} nb={nb} threads={threads} i={i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn block_kinematics_public_routes_lane_on_2d_and_element_otherwise() {
        let mut state = 0x0F0F_0F0F_1111_2222u64;
        // 2-D grid: public entry point takes the lane path.
        let grid = BcastGrid::new(vec![4, 9]).unwrap();
        let args = mixed_args(&grid, BLOCK_KINEMATICS_ARGS, &mut state);
        let got = block_kinematics(&args, &grid, 5).unwrap();
        let n = grid.len();
        let mut elem = BlockKinematics {
            omega_res: vec![0.0; n],
            v_dot_g: vec![0.0; n],
            detuning: vec![0.0; n],
            k_dot_g: vec![0.0; n],
            v_dot_kg: vec![0.0; n],
            k_dot_v: vec![0.0; n],
        };
        block_kinematics_elem(&args, &grid, 1, &mut elem);
        for (g, e) in [
            (&got.omega_res, &elem.omega_res),
            (&got.v_dot_g, &elem.v_dot_g),
            (&got.detuning, &elem.detuning),
            (&got.k_dot_g, &elem.k_dot_g),
            (&got.v_dot_kg, &elem.v_dot_kg),
            (&got.k_dot_v, &elem.k_dot_v),
        ] {
            assert_eq!(
                g.iter().map(|v| v.key()).collect::<Vec<_>>(),
                e.iter().map(|v| v.key()).collect::<Vec<_>>()
            );
        }
        // 1-D and 3-D grids: the per-element path runs.
        for shape in [vec![11usize], vec![2, 2, 3]] {
            let grid = BcastGrid::new(shape.clone()).unwrap();
            let count = shape.iter().product::<usize>();
            let args: Vec<BcastArg<'_>> = (0..BLOCK_KINEMATICS_ARGS)
                .map(|k| {
                    BcastArg::new(grid.shape(), &shape, {
                        let mut s = state;
                        (0..count)
                            .map(|i| pick(&mut s, k * 29 + i))
                            .collect::<Vec<f64>>()
                    })
                    .unwrap()
                })
                .collect();
            assert!(!lane_rows(&args, &grid));
            let got = block_kinematics(&args, &grid, 2).unwrap();
            let mut elem = BlockKinematics {
                omega_res: vec![0.0; count],
                v_dot_g: vec![0.0; count],
                detuning: vec![0.0; count],
                k_dot_g: vec![0.0; count],
                v_dot_kg: vec![0.0; count],
                k_dot_v: vec![0.0; count],
            };
            block_kinematics_elem(&args, &grid, 1, &mut elem);
            assert_eq!(
                got.omega_res.iter().map(|v| v.key()).collect::<Vec<_>>(),
                elem.omega_res.iter().map(|v| v.key()).collect::<Vec<_>>()
            );
            assert_eq!(
                got.k_dot_v.iter().map(|v| v.key()).collect::<Vec<_>>(),
                elem.k_dot_v.iter().map(|v| v.key()).collect::<Vec<_>>()
            );
        }
    }
}
