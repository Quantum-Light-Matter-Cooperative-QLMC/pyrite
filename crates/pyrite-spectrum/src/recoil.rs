//! Host (CPU) electron-recoil line kinematics and the CXR polarization terms
//! (`montecarlo/spectrum/cxr/_recoil.py`, `_batched.py`).
//!
//! `_quantum_line_factors`, `_line_recoil_terms` and the polarization terms are
//! elementwise float64 arithmetic plus `sqrt`, which is IEEE-exact on both
//! sides; the Python operation order and grouping is kept expression for
//! expression, and Rust never fuses a multiply and an add, so no value is
//! rounded differently. Every argument is broadcast over the output grid with
//! NumPy's rules (`np.broadcast_shapes`), reading each input through its own
//! strides -- zero strides of a `np.broadcast_to` view included -- without
//! materializing the broadcast on either side. The loops run through the
//! `parallel::for_each_*` helpers over disjoint output slices (cached rayon
//! pool at `threads > 1`, plain iterator inline at `threads <= 1`): every
//! iteration writes only its own output element, so the result is
//! bit-identical for any thread count.
//!
//! Validation: cbs-amplitude
//! Validation: line-recoil-in-medium-root

use std::borrow::Cow;

use crate::lanes::{LANES, lane_div, lane_mul, lane_mul_left, lane_rows, load_lanes};
use crate::parallel::{for_each_mut, for_each3_mut, run_parallel};
use rayon::prelude::*;

/// `HBARC_EV_ANG` = 1973.269804 (hbar c [eV Angstrom]), pinned by its exact
/// float64 bit pattern, asserted by a unit test against the Python constant.
pub const HBARC_EV_ANG: f64 = f64::from_bits(0x409E_D514_477F_F152);

/// `M_E_EV` = 510998.95 (electron rest energy [eV]), pinned by its exact
/// float64 bit pattern.
pub const M_E_EV: f64 = f64::from_bits(0x411F_305B_CCCC_CCCD);

/// Input-validation error of a spectrum host routine; the `pyrite-py`
/// binding maps it to a `ValueError`.
#[derive(Debug)]
pub enum SpectrumHostError {
    /// Row arrays of different lengths.
    RowArrayLengths,
    /// A grid array is too short for the interpolation bracket.
    GridTooShort,
    /// `rows` holds an out-of-range node index.
    RowsOutOfRange,
    /// A 3-D profile array does not match the `(rows, theta, k)` shape.
    ProfileShape,
    /// A 2-D transmission array does not match the `(rows, columns)` shape.
    TransmissionShape,
    /// Per-piece arrays disagree with the piece/layer counts.
    PieceShape,
    /// The argument shapes do not broadcast together, or an argument's data
    /// does not match its shape.
    BroadcastShape,
    /// The decrement table does not match the tabulation grid in length.
    TableLengthMismatch,
}

impl SpectrumHostError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::RowArrayLengths => "row arrays must share one length",
            Self::GridTooShort => "a node grid must hold at least two nodes",
            Self::RowsOutOfRange => "rows must index the kernel's g nodes",
            Self::ProfileShape => "the profile array must be (rows, theta, k)",
            Self::TransmissionShape => "the transmission array must be (rows, columns)",
            Self::PieceShape => "fraction, path_start and path_end must share the piece count",
            Self::BroadcastShape => "the arguments do not broadcast together",
            Self::TableLengthMismatch => {
                "the decrement table must match the tabulation grid in length"
            }
        }
    }
}

impl core::fmt::Display for SpectrumHostError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SpectrumHostError {}

/// NumPy's `broadcast_shapes` of `shapes`: right-aligned, each axis equal on
/// both sides or `1` on one of them; `Err` when they cannot broadcast.
pub fn broadcast_shape(shapes: &[&[usize]]) -> Result<Vec<usize>, SpectrumHostError> {
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; ndim];
    for s in shapes {
        for k in 0..s.len() {
            let d = s[s.len() - 1 - k];
            let o = &mut out[ndim - 1 - k];
            if *o == 1 {
                *o = d;
            } else if d != 1 && d != *o {
                return Err(SpectrumHostError::BroadcastShape);
            }
        }
    }
    Ok(out)
}

/// The broadcast output grid of a host routine: the output shape with its
/// row-major element strides.
pub struct BcastGrid {
    shape: Vec<usize>,
    strides: Vec<usize>,
    len: usize,
}

impl BcastGrid {
    /// The grid of `shape`; `Err` when the element count overflows.
    pub fn new(shape: Vec<usize>) -> Result<Self, SpectrumHostError> {
        let mut strides = vec![1usize; shape.len()];
        for k in (0..shape.len().saturating_sub(1)).rev() {
            strides[k] = strides[k + 1]
                .checked_mul(shape[k + 1])
                .ok_or(SpectrumHostError::BroadcastShape)?;
        }
        let len = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(SpectrumHostError::BroadcastShape)?;
        Ok(Self {
            shape,
            strides,
            len,
        })
    }

    /// The output shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of dimensions of the output shape.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// The row-major element strides of the output shape.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The number of output elements (`0` when an axis is empty, `1` for a
    /// 0-d grid).
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the grid has no elements (an axis is empty).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The per-axis coordinates of flat index `i`, computed once per element
    /// and shared by every argument's [`BcastArg::at_c`]. Grids of more than
    /// [`COORD_AXES`] axes keep only the flat index, and `at_c` then falls
    /// back to [`BcastArg::at`]. `i` must be a valid index (`i < len`).
    #[inline]
    #[must_use]
    pub fn split(&self, i: usize) -> Coord {
        let ndim = self.shape.len();
        let mut axes = [0usize; COORD_AXES];
        if ndim > COORD_AXES {
            return Coord {
                i,
                axes,
                split: false,
            };
        }
        // Row-major: the last axis varies fastest. The first axis needs no
        // modulo, since `i < len` bounds what is left of it.
        let mut rest = i;
        for k in (1..ndim).rev() {
            let dim = self.shape[k];
            axes[k] = rest % dim;
            rest /= dim;
        }
        if ndim > 0 {
            axes[0] = rest;
        }
        Coord {
            i,
            axes,
            split: true,
        }
    }
}

/// The largest grid rank [`BcastGrid::split`] splits into coordinates.
pub const COORD_AXES: usize = 4;

/// One grid element's flat index and per-axis coordinates (see
/// [`BcastGrid::split`]).
#[derive(Clone, Copy, Debug)]
pub struct Coord {
    i: usize,
    axes: [usize; COORD_AXES],
    split: bool,
}

/// One argument broadcast over a [`BcastGrid`]: its values in row-major order
/// of its own shape, plus per-output-axis element strides (`0` on the axes
/// the argument broadcasts over). The values are borrowed when the caller
/// already holds them in logical order (a C-contiguous input), copied
/// otherwise.
pub struct BcastArg<'a> {
    data: Cow<'a, [f64]>,
    strides: Vec<usize>,
    direct: bool,
}

impl<'a> BcastArg<'a> {
    /// A scalar broadcast over an `ndim`-dimensional grid.
    #[must_use]
    pub fn scalar(value: f64, ndim: usize) -> Self {
        Self {
            data: Cow::Owned(vec![value]),
            strides: vec![0; ndim],
            direct: ndim == 0,
        }
    }

    /// An array of `shape` with row-major `data` (its logical order, whatever
    /// the input strides were), broadcast over `out_shape` per NumPy's rules.
    /// `data` borrows when it is already a slice in logical order.
    pub fn new(
        out_shape: &[usize],
        shape: &[usize],
        data: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, SpectrumHostError> {
        let data = data.into();
        let ndim = out_shape.len();
        if shape.len() > ndim {
            return Err(SpectrumHostError::BroadcastShape);
        }
        let own = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(SpectrumHostError::BroadcastShape)?;
        if data.len() != own {
            return Err(SpectrumHostError::BroadcastShape);
        }
        // Row-major strides of the argument's own shape.
        let mut own_strides = vec![1usize; shape.len()];
        for k in (0..shape.len().saturating_sub(1)).rev() {
            own_strides[k] = own_strides[k + 1] * shape[k + 1];
        }
        let pad = ndim - shape.len();
        let mut strides = vec![0usize; ndim];
        let mut direct = true;
        for k in 0..ndim {
            let dim = if k < pad { 1 } else { shape[k - pad] };
            if dim == 1 {
                strides[k] = 0; // broadcast axis
                direct = direct && out_shape[k] == 1;
            } else {
                strides[k] = own_strides[k - pad];
                direct = direct && out_shape[k] == dim;
            }
        }
        Ok(Self {
            data,
            strides,
            direct,
        })
    }

    /// The argument's values in row-major order of its own shape (borrowed
    /// when the caller already holds them in logical order).
    pub(crate) fn data(&self) -> &[f64] {
        &self.data
    }

    /// The per-output-axis element strides (`0` on the broadcast axes).
    pub(crate) fn axis_strides(&self) -> &[usize] {
        &self.strides
    }

    /// The element at `c`, a coordinate of `grid` from [`BcastGrid::split`]:
    /// the same element as [`BcastArg::at`] at `c`'s flat index, found with
    /// multiplications only (no division per argument).
    #[inline]
    pub fn at_c(&self, grid: &BcastGrid, c: &Coord) -> f64 {
        if self.direct {
            return self.data[c.i];
        }
        if !c.split {
            return self.at(grid, c.i);
        }
        let mut off = 0;
        for (&axis, &stride) in c.axes.iter().zip(&self.strides) {
            off += axis * stride;
        }
        self.data[off]
    }

    /// The element at flat output index `i` of `grid`.
    #[inline]
    pub fn at(&self, grid: &BcastGrid, i: usize) -> f64 {
        if self.direct {
            return self.data[i];
        }
        let mut off = 0;
        for ((&s, &gs), &gd) in self.strides.iter().zip(grid.strides()).zip(grid.shape()) {
            if s != 0 {
                off += (i / gs % gd) * s;
            }
        }
        self.data[off]
    }
}

/// Guard the kernels against malformed arguments: every argument must carry
/// one stride per output axis and exactly as many values as its own
/// (non-broadcast) shape, so `BcastArg::at` can never index out of bounds.
pub(crate) fn check_args(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    n: usize,
) -> Result<(), SpectrumHostError> {
    let refs: Vec<&BcastArg<'_>> = args.iter().collect();
    check_args_refs(&refs, grid, n)
}

/// The reference-held form of [`check_args`], for kernels that keep their
/// arguments as `&BcastArg` (optional arguments included).
pub(crate) fn check_args_refs(
    args: &[&BcastArg<'_>],
    grid: &BcastGrid,
    n: usize,
) -> Result<(), SpectrumHostError> {
    if args.len() != n || args.iter().any(|a| a.strides.len() != grid.ndim()) {
        return Err(SpectrumHostError::BroadcastShape);
    }
    for arg in args {
        let expected: usize = (0..grid.ndim())
            .map(|k| {
                if arg.strides[k] == 0 {
                    1
                } else {
                    grid.shape()[k]
                }
            })
            .product();
        if arg.data.len() != expected {
            return Err(SpectrumHostError::BroadcastShape);
        }
    }
    Ok(())
}

/// The per-element twin of `_quantum_line_factors`: the ten kinematic
/// arguments in the reference's order (`h, gamma, vdg, k_dot_v, k_dot_g, g2,
/// k2, v_dot_e, g_dot_e, k_dot_e`) as one array, returning `(pxr_num, f_cbs)`.
/// Shared by `quantum_line_factors` and the fused line amplitude of
/// `cxr_block`, so both keep the identical operation order. Always inlined:
/// the fused block kernels call it per lane of their vectorized row path.
#[inline(always)]
pub(crate) fn quantum_line_factors_elem(a: &[f64; 10]) -> (f64, f64) {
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
    let gg = gamma * gamma;
    let n_1 = h * g2 - 2.0 * gamma * vdg;
    let n_2 = n_1 + 2.0 * h * k_dot_g;
    let n_f = h * (g2 + 2.0 * k_dot_g + k2) - 2.0 * gamma * (vdg + k_dot_v);
    let e_1 = (gg + h * n_1).sqrt();
    let e_2 = (gg + h * (h * k2 - 2.0 * gamma * k_dot_v)).sqrt();
    let e_f = (gg + h * n_f).sqrt();
    let s_if = gamma + e_f;
    let ge_ke = g_dot_e + k_dot_e;
    let pxr_num = (-n_f * ge_ke - k2 * (2.0 * gamma * v_dot_e - h * ge_ke)) / s_if;
    let s_1 = e_1 + gamma;
    let s_3 = e_1 + e_f;
    let s_4 = gamma + e_2;
    let x = 2.0 * gamma * v_dot_e - h * k_dot_e;
    let sigma = s_if + e_1 + e_2;
    let f_cbs = 2.0 * g_dot_e * s_1 / (s_3 * n_1)
        + x * (n_1 * (n_f / s_if) * sigma - 2.0 * s_1 * s_4 * k_dot_g) / (s_3 * s_4 * n_1 * n_2);
    (pxr_num, f_cbs)
}

/// `_quantum_line_factors`: elementwise over the broadcast grid.
///
/// NumPy twin: `cxr/_recoil.py::_quantum_line_factors`. `args` holds the ten
/// kinematic arguments in the reference's order (`h, gamma, vdg, k_dot_v,
/// k_dot_g, g2, k2, v_dot_e, g_dot_e, k_dot_e`), each broadcast over `grid`;
/// the outputs `(pxr_num, f_cbs)` are written into `out`, which holds
/// `grid.len()` pairs. The `prange`-free NumPy loop is elementwise, so the
/// rayon loop over disjoint `out[i]` slots is bit-identical for any `threads`.
///
/// Validation: cbs-amplitude
#[allow(clippy::too_many_arguments)]
pub fn quantum_line_factors(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    out: &mut [(f64, f64)],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    check_args(args, grid, 10)?;
    if out.len() != grid.len() {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    for_each_mut(threads, out, |i, slot| {
        let c = grid.split(i);
        let a = [
            args[0].at_c(grid, &c),
            args[1].at_c(grid, &c),
            args[2].at_c(grid, &c),
            args[3].at_c(grid, &c),
            args[4].at_c(grid, &c),
            args[5].at_c(grid, &c),
            args[6].at_c(grid, &c),
            args[7].at_c(grid, &c),
            args[8].at_c(grid, &c),
            args[9].at_c(grid, &c),
        ];
        *slot = quantum_line_factors_elem(&a);
    });
    Ok(())
}

/// `_line_recoil_terms`: `(0.5 * g2 * inv_E, n_dot_g * inv_E, inv_E)` with
/// `inv_E = HBARC_EV_ANG / (gamma * M_E_EV)`, elementwise over the broadcast
/// grid.
///
/// NumPy twin: `cxr/_recoil.py::_line_recoil_terms` (via
/// `_recoil_inverse_energy`). `args` holds `(gamma, g2, n_dot_g)`, each
/// broadcast over `grid`. Lane-compatible 2-D grids use fixed-width column
/// groups within each row. Both paths write to disjoint slots, so the result
/// is bit-identical for any `threads`.
///
/// Validation: line-recoil-in-medium-root
pub fn line_recoil_terms(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    r_num: &mut [f64],
    r_den: &mut [f64],
    inv_e: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    check_args(args, grid, 3)?;
    let n = grid.len();
    if r_num.len() != n || r_den.len() != n || inv_e.len() != n {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    if lane_rows(args, grid) {
        let args = args
            .try_into()
            .expect("validated line recoil argument count");
        let n_g = grid.shape()[1];
        run_parallel(threads, || {
            (
                r_num.par_chunks_mut(n_g),
                r_den.par_chunks_mut(n_g),
                inv_e.par_chunks_mut(n_g),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(row, (r_num, r_den, inv_e))| {
                    let mut col = 0;
                    while col + LANES <= n_g {
                        let [gamma, g2, n_dot_g] = load_lanes(args, row, col);
                        let inv = lane_div([HBARC_EV_ANG; LANES], lane_mul(gamma, [M_E_EV; LANES]));
                        let group = col..col + LANES;
                        r_num[group.clone()]
                            .copy_from_slice(&lane_mul(lane_mul_left(0.5, g2), inv));
                        r_den[group.clone()].copy_from_slice(&lane_mul(n_dot_g, inv));
                        inv_e[group].copy_from_slice(&inv);
                        col += LANES;
                    }
                    for col in col..n_g {
                        (r_num[col], r_den[col], inv_e[col]) =
                            line_recoil_terms_at(args, grid, row * n_g + col);
                    }
                });
        });
    } else {
        for_each3_mut(threads, r_num, r_den, inv_e, |i, r_num, r_den, inv_e| {
            (*r_num, *r_den, *inv_e) = line_recoil_terms_at(args, grid, i);
        });
    }
    Ok(())
}

#[inline(always)]
fn line_recoil_terms_at(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize) -> (f64, f64, f64) {
    let c = grid.split(i);
    let [gamma, g2, n_dot_g] = std::array::from_fn(|k| args[k].at_c(grid, &c));
    let inv = inverse_energy_elem(gamma);
    let (r_num, r_den) = line_recoil_elem(g2, n_dot_g, inv);
    (r_num, r_den, inv)
}

#[inline(always)]
pub(crate) fn inverse_energy_elem(gamma: f64) -> f64 {
    HBARC_EV_ANG / (gamma * M_E_EV)
}

#[inline(always)]
pub(crate) fn line_recoil_elem(g2: f64, n_dot_g: f64, inv_e: f64) -> (f64, f64) {
    (0.5 * g2 * inv_e, n_dot_g * inv_e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::tests::{assert_same_bits, broadcast_args, special};

    #[test]
    fn line_recoil_terms_lanes_match_per_element() {
        for cols in 1..=11 {
            let lane_grid = BcastGrid::new(vec![19, cols]).unwrap();
            let elem_grid = BcastGrid::new(vec![1, 19, cols]).unwrap();
            for shift in 0..4 {
                let value = |k, i| special(i + 3 * k + 7 * shift);
                let lane_args = broadcast_args(&lane_grid, 3, shift, value);
                let elem_args = broadcast_args(&elem_grid, 3, shift, value);
                assert!(lane_rows(&lane_args, &lane_grid));
                assert!(!lane_rows(&elem_args, &elem_grid));
                let run = |args: &[BcastArg<'_>], grid: &BcastGrid, threads| {
                    let mut out = std::array::from_fn(|_| vec![f64::NAN; grid.len()]);
                    let [num, den, inv_e] = &mut out;
                    line_recoil_terms(args, grid, num, den, inv_e, threads).unwrap();
                    out
                };
                let want = run(&elem_args, &elem_grid, 1);
                for threads in [1, 4, 11] {
                    let got = run(&lane_args, &lane_grid, threads);
                    let elem = run(&elem_args, &elem_grid, threads);
                    for (k, want) in want.iter().enumerate() {
                        assert_same_bits(&got[k], want);
                        assert_same_bits(&elem[k], want);
                    }
                }
            }
        }
    }

    #[test]
    fn at_c_matches_at_for_every_rank_and_layout() {
        let shapes: [&[usize]; 6] = [
            &[],
            &[5],
            &[3, 4],
            &[2, 3, 4],
            &[2, 1, 3, 2],
            &[2, 2, 1, 2, 3],
        ];
        for shape in shapes {
            let grid = BcastGrid::new(shape.to_vec()).unwrap();
            let nd = shape.len();
            let mut layouts: Vec<Vec<usize>> = (0..(1usize << nd))
                .map(|mask| {
                    (0..nd)
                        .map(|k| if mask >> k & 1 == 1 { shape[k] } else { 1 })
                        .collect()
                })
                .collect();
            // Lower-rank arguments pad on the left.
            for drop in 1..=nd {
                layouts.push(shape[drop..].to_vec());
            }
            for arg_shape in layouts {
                let n: usize = arg_shape.iter().product();
                let data: Vec<f64> = (0..n).map(|v| v as f64 + 0.5).collect();
                let arg = BcastArg::new(grid.shape(), &arg_shape, data).unwrap();
                for i in 0..grid.len() {
                    let c = grid.split(i);
                    assert_eq!(arg.at_c(&grid, &c).to_bits(), arg.at(&grid, i).to_bits());
                }
            }
            let scalar = BcastArg::scalar(7.0, nd);
            for i in 0..grid.len() {
                assert_eq!(scalar.at_c(&grid, &grid.split(i)), 7.0);
            }
        }
    }

    /// A broadcast grid over `shape` with one full-grid argument per `values`.
    fn grid_with(shape: &[usize], values: &[f64]) -> (BcastGrid, Vec<BcastArg<'static>>) {
        let grid = BcastGrid::new(shape.to_vec()).unwrap();
        let args = values
            .iter()
            .map(|v| BcastArg::new(grid.shape(), shape, vec![*v; grid.len()]).unwrap())
            .collect();
        (grid, args)
    }

    #[test]
    fn constants_match_the_python_bit_patterns() {
        assert_eq!(HBARC_EV_ANG.to_bits(), 0x409E_D514_477F_F152);
        assert_eq!(M_E_EV.to_bits(), 0x411F_305B_CCCC_CCCD);
        assert_eq!(HBARC_EV_ANG, 1973.269804);
        assert_eq!(M_E_EV, 510998.95);
    }

    #[test]
    fn broadcast_shape_follows_numpy_rules() {
        assert_eq!(
            broadcast_shape(&[&[3, 4], &[4], &[1, 1]]).unwrap(),
            vec![3, 4]
        );
        assert_eq!(broadcast_shape(&[&[3, 1], &[4]]).unwrap(), vec![3, 4]);
        assert_eq!(broadcast_shape(&[&[], &[5]]).unwrap(), vec![5]);
        assert_eq!(broadcast_shape(&[&[], &[]]).unwrap(), Vec::<usize>::new());
        assert!(broadcast_shape(&[&[3], &[4]]).is_err());
        assert!(broadcast_shape(&[&[2, 3, 4], &[2, 1]]).is_err());
        assert_eq!(broadcast_shape(&[&[0, 3], &[1, 3]]).unwrap(), vec![0, 3]);
    }

    #[test]
    fn bcast_arg_reads_broadcast_and_strided_inputs() {
        // A (1, 3) row broadcast over a (2, 3) grid, and a (2, 1) column.
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        let row = BcastArg::new(grid.shape(), &[1, 3], vec![10.0, 20.0, 30.0]).unwrap();
        let col = BcastArg::new(grid.shape(), &[2, 1], vec![1.0, 2.0]).unwrap();
        let full = BcastArg::new(
            grid.shape(),
            &[2, 3],
            (0..6).map(|i| i as f64).collect::<Vec<f64>>(),
        )
        .unwrap();
        let scalar = BcastArg::scalar(7.0, 2);
        for i in 0..6 {
            let r = i % 3;
            let c = i / 3;
            assert_eq!(row.at(&grid, i), [10.0, 20.0, 30.0][r]);
            assert_eq!(col.at(&grid, i), [1.0, 2.0][c]);
            assert_eq!(full.at(&grid, i), i as f64);
            assert_eq!(scalar.at(&grid, i), 7.0);
        }
        // A 0-d grid: the single element of a 0-d argument and of a scalar.
        let grid0 = BcastGrid::new(vec![]).unwrap();
        let arg0 = BcastArg::new(&[], &[], vec![42.0]).unwrap();
        assert_eq!(arg0.at(&grid0, 0), 42.0);
        assert_eq!(BcastArg::scalar(9.0, 0).at(&grid0, 0), 9.0);
    }

    #[test]
    fn factors_are_thread_count_invariant() {
        let n = 37;
        let (grid, args) = grid_with(
            &[n],
            &[0.003862, 1.06, 0.4, 0.1, -0.2, 2.5, 0.09, 0.3, -0.1, 0.0],
        );
        let mut reference = vec![(0.0, 0.0); n];
        quantum_line_factors(&args, &grid, &mut reference, 1).unwrap();
        for threads in [2usize, 7] {
            let mut out = vec![(0.0, 0.0); n];
            quantum_line_factors(&args, &grid, &mut out, threads).unwrap();
            assert_eq!(out, reference);
        }
    }

    #[test]
    fn factors_match_a_hand_computed_broadcast_row() {
        // (2, 3) grid: gamma is a (2, 1) column, g2 a (1, 3) row, rest scalars.
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        let args = vec![
            BcastArg::scalar(0.0038620751509868307, 2),
            BcastArg::new(grid.shape(), &[2, 1], vec![1.06, 1.07]).unwrap(),
            BcastArg::scalar(0.4, 2),
            BcastArg::scalar(0.1, 2),
            BcastArg::scalar(-0.2, 2),
            BcastArg::new(grid.shape(), &[1, 3], vec![2.5, 3.5, 4.5]).unwrap(),
            BcastArg::scalar(0.09, 2),
            BcastArg::scalar(0.3, 2),
            BcastArg::scalar(-0.1, 2),
            BcastArg::scalar(0.0, 2),
        ];
        let mut out = vec![(0.0, 0.0); grid.len()];
        quantum_line_factors(&args, &grid, &mut out, 1).unwrap();
        let mut scalar_args = vec![
            BcastArg::scalar(0.0038620751509868307, 0),
            BcastArg::scalar(1.06, 0),
            BcastArg::scalar(0.4, 0),
            BcastArg::scalar(0.1, 0),
            BcastArg::scalar(-0.2, 0),
            BcastArg::scalar(2.5, 0),
            BcastArg::scalar(0.09, 0),
            BcastArg::scalar(0.3, 0),
            BcastArg::scalar(-0.1, 0),
            BcastArg::scalar(0.0, 0),
        ];
        let grid0 = BcastGrid::new(vec![]).unwrap();
        let mut single = vec![(0.0, 0.0); 1];
        quantum_line_factors(&scalar_args, &grid0, &mut single, 1).unwrap();
        assert_eq!(out[0], single[0]);
        scalar_args[1] = BcastArg::scalar(1.07, 0);
        scalar_args[5] = BcastArg::scalar(4.5, 0);
        quantum_line_factors(&scalar_args, &grid0, &mut single, 1).unwrap();
        assert_eq!(out[5], single[0]);
    }

    #[test]
    fn recoil_terms_match_a_hand_computed_row() {
        let gamma = [1.06];
        let g2 = [2.5];
        let n_dot_g = [-0.2];
        let grid = BcastGrid::new(vec![1]).unwrap();
        let args = vec![
            BcastArg::new(grid.shape(), &[1], gamma.to_vec()).unwrap(),
            BcastArg::new(grid.shape(), &[1], g2.to_vec()).unwrap(),
            BcastArg::new(grid.shape(), &[1], n_dot_g.to_vec()).unwrap(),
        ];
        let (mut r_num, mut r_den, mut inv_e) = (vec![0.0], vec![0.0], vec![0.0]);
        line_recoil_terms(&args, &grid, &mut r_num, &mut r_den, &mut inv_e, 1).unwrap();
        let inv = HBARC_EV_ANG / (1.06 * M_E_EV);
        assert_eq!(r_num[0], 0.5 * 2.5 * inv);
        assert_eq!(r_den[0], -0.2 * inv);
        assert_eq!(inv_e[0], inv);
    }

    #[test]
    fn empty_grid_is_a_no_op() {
        let grid = BcastGrid::new(vec![0, 3]).unwrap();
        assert_eq!(grid.len(), 0);
        assert!(grid.is_empty());
        let args: Vec<BcastArg<'_>> = (0..10).map(|_| BcastArg::scalar(1.0, 2)).collect();
        let mut out = Vec::new();
        quantum_line_factors(&args, &grid, &mut out, 4).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn malformed_arguments_are_rejected_not_panicked() {
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        // Wrong argument count.
        let args: Vec<BcastArg<'_>> = (0..9).map(|_| BcastArg::scalar(1.0, 2)).collect();
        assert!(quantum_line_factors(&args, &grid, &mut [(0.0, 0.0); 6], 1).is_err());
        // Data shorter than the shape promises.
        assert!(matches!(
            BcastArg::new(grid.shape(), &[2, 3], vec![1.0; 5]),
            Err(SpectrumHostError::BroadcastShape)
        ));
        // Stride count off the grid's ndim.
        let args = vec![BcastArg::new(grid.shape(), &[6], vec![0.0; 6]).unwrap()];
        let mut out = vec![(0.0, 0.0); 6];
        assert!(quantum_line_factors(&args, &grid, &mut out, 1).is_err());
    }
}
