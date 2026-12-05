//! Quantum-channeling kernels of the PyRITE Rust core.
//!
//! The coherence-transfer generators used by
//! `montecarlo/channeling/emission.py::emission_lines` builds by applying the
//! full Lindblad jump (`DensityMatrixSolver._jump`) to single-entry density
//! matrices and reading back one entry per member block. With a single source
//! block `b` and `rho[b, lower, upper] = 1`, the jump's FFT / cell-kernel /
//! inverse-FFT round trip along the cell axis reduces to an elementwise
//! product with `Kc = ifft(cell_kernel, axis=0)`, so every read entry
//! `inside[r, lower, upper]` is one bilinear form of size `n_grid^2`,
//!
//! `factor * keep[r, lower] * keep[r, upper] * sum_{x, x'}
//! from_grid[r, lower, x] * to_grid[b, x, lower] * Kc[(r - b) mod n_cells, x, x']
//! * from_grid[b, upper, x'] * to_grid[r, x', upper]`,
//!
//! instead of a full jump over every block per column.
//!
//! Parity of this family is bounded, not bit-exact: the reference computes
//! the round trip in Fourier space while the kernel evaluates the equivalent
//! cyclic convolution directly, so the two agree only to rounding. Tests
//! bound the relative error against the largest entry of each generator.
//! The emission kernels also use bounded parity for yield and profile sums.

#![forbid(unsafe_code)]

pub mod axial_catalog;
pub mod axial_dissipator;
pub mod axial_step;
pub mod bloch;
pub mod coherence;
pub mod density;
pub mod disk;
pub mod emission;
pub mod expm;
pub mod fft;
pub mod mcwf;
pub mod parallel;
pub mod propagator;
pub mod spatial;
pub mod vortex;

pub use num_complex::Complex;

fn row_major(matrix: faer::MatRef<'_, Complex<f64>>) -> Vec<Complex<f64>> {
    (0..matrix.nrows())
        .flat_map(|i| (0..matrix.ncols()).map(move |j| matrix[(i, j)]))
        .collect()
}

/// Input-validation error of a quantum kernel; the `pyrite-py` binding maps
/// it to a `ValueError`.
#[derive(Debug)]
pub enum QuantumError {
    /// `to_grid` does not hold `n_cells * n_grid * n` entries.
    ToGridLength,
    /// `from_grid` does not hold `n_cells * n * n_grid` entries.
    FromGridLength,
    /// `keep` does not hold `n_cells * n` entries.
    KeepLength,
    /// `kc` does not hold `n_cells * n_grid * n_grid` entries.
    KcLength,
    /// The per-column arrays disagree in length.
    ColumnLengths,
    /// `col_start` does not start at 0, decrease, or end at `member_block.len()`.
    ColumnStartsInvalid,
    /// `out` does not hold one slot per member entry.
    OutLength,
    /// A column state index is `>= n`.
    StateIndexRange,
    /// A source or member block index is `>= n_cells`.
    BlockIndexRange,
    /// The density matrix must have square blocks.
    DensityShape,
    /// A density-step argument has invalid dimensions or slot indices.
    DensityInput(&'static str),
    /// A disk-interpolation input is invalid.
    DiskInput(&'static str),
    /// A fused vortex-projection input is invalid.
    VortexInput(&'static str),
    /// A Bloch input is invalid or its Hermitian eigensolve failed.
    BlochInput(&'static str),
    /// The input or an intermediate of the matrix exponential is invalid.
    ExpmInput(&'static str),
    /// The member arrays disagree in length.
    MemberLengths,
    /// Member offsets do not describe the catalog's line slices.
    MemberOffsets,
    /// The centre, half-width, spread and weight arrays disagree in length.
    ModeLengths,
    /// Group offsets do not describe the mode slices.
    GroupOffsets,
    /// A group does not have a valid mask over the three emission kinds.
    KindMask,
    /// A mode has neither a positive half width nor a positive spread.
    ZeroWidth,
    /// An MCWF run input is invalid.
    McwfInput(&'static str),
}

impl QuantumError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::ToGridLength => "to_grid must hold n_cells * n_grid * n entries",
            Self::FromGridLength => "from_grid must hold n_cells * n * n_grid entries",
            Self::KeepLength => "keep must hold n_cells * n entries",
            Self::KcLength => "kc must hold n_cells * n_grid * n_grid entries",
            Self::ColumnLengths => {
                "col_lower, col_upper, col_block and col_start must agree in length"
            }
            Self::ColumnStartsInvalid => {
                "col_start must start at 0, be non-decreasing and end at member_block length"
            }
            Self::OutLength => "out must hold one slot per member entry",
            Self::StateIndexRange => "column state indices must be below n",
            Self::BlockIndexRange => "block indices must be below n_cells",
            Self::DensityShape => "rho must hold n_cells square density blocks",
            Self::DensityInput(message) | Self::BlochInput(message) | Self::ExpmInput(message) => {
                message
            }
            Self::DiskInput(message) => message,
            Self::VortexInput(message) => message,
            Self::MemberLengths => "lower, upper and amplitude must agree in length",
            Self::MemberOffsets => {
                "member_offsets must describe one slice per line, start at 0, be non-decreasing and end at member length"
            }
            Self::ModeLengths => "centre, hwhm, sigma and weights must agree in mode count",
            Self::GroupOffsets => {
                "group_offsets must describe one slice per group, start at 0, be non-decreasing and end at mode count"
            }
            Self::KindMask => "kind_masks must be nonzero masks over the three emission kinds",
            Self::ZeroWidth => {
                "line has zero width: supply a scattering kernel or a beam energy spread"
            }
            Self::McwfInput(message) => message,
        }
    }
}

impl core::fmt::Display for QuantumError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for QuantumError {}

pub mod planar_catalog;
pub mod planar_spectrum;
