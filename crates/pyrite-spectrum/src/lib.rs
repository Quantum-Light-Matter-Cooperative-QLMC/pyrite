//! CPU coherent-X-ray (CXR) scoring kernels ported from
//! `pyrite.montecarlo.spectrum`.
//!
//! P0 spike scope (ADR-0024): the Numba kernels of
//! `montecarlo/spectrum/cxr/_vector_sin.py`, `_bin_mean_jit.py`,
//! `_cpu_reduce.py` and `montecarlo/spectrum/_population_tail.py`, each
//! bit-exact against its Numba twin on the same machine.
//!
//! Parity rules followed throughout:
//!
//! * every expression keeps the Python operation order and grouping, so
//!   nothing is reassociated, simplified or factored, and Rust never fuses a
//!   multiply and an add on its own (no `mul_add`, no fast-math);
//! * `f64::sin`, `f64::cos` and the other math methods lower to the same LLVM
//!   intrinsics as Numba's `np.sin`/`np.cos`, and so to the same platform
//!   libm calls; results are machine-dependent, exactly as the Numba results
//!   are;
//! * every module constant is pinned as a Rust constant with the exact float64
//!   (or float32) bits Python holds, asserted by unit tests;
//! * Numba `prange(parallel=True)` loops run through the `parallel::for_each_*`
//!   helpers over disjoint output slices (cached rayon pool at `threads > 1`,
//!   plain iterator inline at `threads <= 1`): each of the parallel kernels
//!   (`near_far_bins`, `sincsq_reduce`, `grouped_formation_reduce`, the three
//!   node-window reducers, `es_interp`, `direct_rectangles`, `node_sum_blocks`,
//!   `spectrum_tile`, `band_rows`) writes only its own output elements per
//!   iteration and keeps every sum in per-iteration locals, so no value is
//!   reduced across iterations and the result never depends on the thread
//!   count or on the chunking rayon picks.
//!
//! None of the ported Numba functions is compiled with `fastmath` (checked:
//! their decorators are `cache`, `parallel`, `nogil`, `inline` only), so the
//! IEEE operation-by-operation order is the compiled order on both sides.

#![forbid(unsafe_code)]

pub mod bin_mean;
pub mod brem_cpu_fused;
pub mod cpu_reduce;
pub mod cxr_block;
pub mod cxr_incoherent;
pub mod cxr_survivors;
pub mod escape;
pub mod formation;
pub mod fourier_host;
mod lanes;
pub mod lattice_share;
pub mod laue_modes;
pub mod line_interp;
pub mod node_window;
pub mod parallel;
pub mod polarization;
pub mod population_tail;
pub mod recoil;
mod table_search;
pub mod vector_sin;
pub mod window_plan;

/// Input-validation error of a spectrum kernel; the `pyrite-py` binding maps
/// it to a `ValueError`.
#[derive(Debug)]
pub enum SpectrumError {
    /// Line arrays of different lengths.
    LineArrayLengths,
    /// `edges` is empty.
    EdgesEmpty,
    /// `head`/`carry` do not match `edges`.
    EdgeArrayLengths,
    /// `inv_width`/`out` do not have `edges.len() - 1` entries.
    BinArrayLengths,
    /// `coefficients` is empty.
    CoefficientsEmpty,
    /// `weights` is not a `(3, n_lines)` array.
    WeightsShape,
    /// `out` does not match the grid length.
    OutLength,
    /// Row arrays of different lengths.
    RowArrayLengths,
    /// Per-layer arrays disagree with the layer count.
    LayerArrays,
    /// `coefs` is not an `(n_pol, n_rows)` array.
    CoefsShape,
    /// `starts` is empty, negative, decreasing, or beyond the row count.
    StartsInvalid,
    /// Grid arrays disagree with `E_grid`.
    GridLengths,
    /// `out` is shorter than the line arrays.
    OutTooShort,
}

impl SpectrumError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::LineArrayLengths => "line arrays must share one length",
            Self::EdgesEmpty => "edges must hold at least one edge",
            Self::EdgeArrayLengths => "head and carry must match edges",
            Self::BinArrayLengths => "inv_width and out must have edges.len() - 1 entries",
            Self::CoefficientsEmpty => "coefficients must hold at least one value",
            Self::WeightsShape => "weights must be a (3, n_lines) array",
            Self::OutLength => "out must match the grid length",
            Self::RowArrayLengths => "row arrays must share one length",
            Self::LayerArrays => "per-layer arrays must match the layer count",
            Self::CoefsShape => "coefs must be an (n_pol, n_rows) array",
            Self::StartsInvalid => "starts must be non-decreasing and within the row count",
            Self::GridLengths => "omega_grid and out must match E_grid",
            Self::OutTooShort => "out must hold at least as many entries as the line arrays",
        }
    }
}

impl core::fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SpectrumError {}
