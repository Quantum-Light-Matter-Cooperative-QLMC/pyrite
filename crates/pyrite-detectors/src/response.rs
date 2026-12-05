//! The EDS detector-response numerics of `pyrite/detectors/response.py`, ported
//! bit for bit.
//!
//! Python twins: `detector_efficiency` (with the Henke `mu` arrays that
//! `_mu_total_inv_ang` returns passed in, since they need the pinned EPDL
//! dataset), `_gaussian_outside_mass`, `convolve_detector` on both of its
//! paths, plus the `pyrite._grid_semantics` helpers those paths call
//! (`node_bin_edges_and_widths`, `spacing_spread`, `is_uniform_grid`) and the
//! SciPy internals they lower to (`_gaussian_kernel1d`, `correlate1d` in
//! `scipy/ndimage/src/ni_filters.c`).

use pyrite_reference::{Site, fma};

use std::f64::consts::PI;

use pyrite_special::cephes::ndtr;

use crate::{DetectorError, py_max2};

/// `2.0 * np.sqrt(2.0 * np.log(2.0))`, the FWHM-to-sigma denominator of
/// `convolve_detector` (`sigma_eV = fwhm_eV / (2.0 * np.sqrt(2.0 * np.log(2.0)))`).
/// Pinned to the float64 bits of that NumPy expression on this build
/// (0x4002d6abe44afc43; `ln`/`sqrt` are not `const`, so the literal is used
/// and the expression is asserted in the crate tests).
pub const SIGMA_DENOM: f64 = f64::from_bits(0x4002_d6ab_e44a_fc43);

/// `truncate` of `gaussian_filter1d` (the kernel radius rule
/// `lw = int(truncate * sigma + 0.5)`).
pub const TRUNCATE: f64 = 4.0;

/// The `+ 0.5` of the kernel radius rule.
pub const RADIUS_HALF: f64 = 0.5;

/// `polymer_nm * 10.0` / `al_nm * 10.0`: nm to Angstrom in `detector_efficiency`.
pub const NM_TO_ANGSTROM: f64 = 10.0;

/// `DEFAULT_UNIFORM_RTOL` of `pyrite._grid_semantics`.
pub const DEFAULT_UNIFORM_RTOL: f64 = 1.0e-9;

/// `_REPRESENTATION_ULPS` of `pyrite._grid_semantics.spacing_spread`.
pub const REPRESENTATION_ULPS: f64 = 16.0;

/// Polyimide stoichiometry counts of `detector_efficiency`
/// (`C22 H10 N2 O5`): `sum(count * mu_el for ...)`.
pub const COUNT_C: f64 = 22.0;
/// See [`COUNT_C`].
pub const COUNT_H: f64 = 10.0;
/// See [`COUNT_C`].
pub const COUNT_N: f64 = 2.0;
/// See [`COUNT_C`].
pub const COUNT_O: f64 = 5.0;

/// The largest kernel this crate will allocate (2 * radius + 1 doubles,
/// about 2 GiB): beyond it the binding raises instead of relying on the
/// allocator, so a Python input can never OOM-kill the process.
const MAX_KERNEL_LEN: u64 = 1 << 28;

/// `sigma_eV = fwhm_eV / (2.0 * np.sqrt(2.0 * np.log(2.0)))`
/// (`convolve_detector`).
#[must_use]
#[allow(non_snake_case)]
pub fn sigma_from_fwhm(fwhm_eV: f64) -> f64 {
    fwhm_eV / SIGMA_DENOM
}

/// NumPy's scalar pairwise summation of a contiguous float64 array, the
/// reduction behind `arr.sum()` and `np.sum(a, axis=-1)` on this build
/// (verified bit for bit on macOS arm64 NumPy 2.5.5): `n < 8` sums
/// sequentially, `n <= 128` keeps eight accumulators combined as
/// `((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))` plus a sequential rest, and larger
/// arrays split at a multiple of 8 and recurse.
#[must_use]
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `pyrite._grid_semantics.node_bin_edges_and_widths`: midpoint bin edges and
/// local widths of the evaluation nodes, with one-sided half-widths at the
/// outer edges.
///
/// # Errors
/// Returns the `ValueError`s the Python twin raises: a grid with fewer than
/// two nodes, or non-finite / non-strictly-increasing nodes.
pub fn node_bin_edges_and_widths(e: &[f64]) -> Result<(Vec<f64>, Vec<f64>), DetectorError> {
    if e.len() < 2 {
        return Err(DetectorError::GridNot1DOrShort);
    }
    if !e.iter().all(|x| x.is_finite()) || !e.windows(2).all(|w| w[1] > w[0]) {
        return Err(DetectorError::GridNotFiniteIncreasing);
    }
    let n = e.len();
    let mut edges = vec![0.0; n + 1];
    for i in 0..n - 1 {
        edges[i + 1] = 0.5 * (e[i] + e[i + 1]);
    }
    edges[0] = e[0] - 0.5 * (e[1] - e[0]);
    edges[n] = e[n - 1] + 0.5 * (e[n - 1] - e[n - 2]);
    let widths = (0..n).map(|i| edges[i + 1] - edges[i]).collect();
    Ok((edges, widths))
}

/// `np.spacing(x)` for the non-negative `x` that `spacing_spread` feeds it
/// (`np.max(np.abs(E))`): the distance to the next larger float64, `5e-324`
/// in the zero/denormal range, NaN for NaN and infinities.
#[must_use]
pub fn np_spacing_nonneg(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let bits = x.to_bits();
    let biased_exp = (bits >> 52) & 0x7ff;
    if x == 0.0 || biased_exp == 0 {
        return f64::from_bits(1);
    }
    f64::from_bits((biased_exp - 52) << 52)
}

/// `np.max` over a slice, NaN-propagating (NumPy's `maximum` reduction).
fn np_max(values: &[f64]) -> f64 {
    let mut result = values[0];
    for &value in &values[1..] {
        if value.is_nan() || result.is_nan() {
            result = f64::NAN;
        } else if value > result {
            result = value;
        }
    }
    result
}

/// `np.min` over a slice, NaN-propagating.
fn np_min(values: &[f64]) -> f64 {
    let mut result = values[0];
    for &value in &values[1..] {
        if value.is_nan() || result.is_nan() {
            result = f64::NAN;
        } else if value < result {
            result = value;
        }
    }
    result
}

/// `np.median` of a non-empty slice: the middle value, or the mean of the two
/// middle values as `fl(fl(a + b) / 2)`.
fn np_median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// `pyrite._grid_semantics.spacing_spread` for a float64 1-D grid: relative
/// spread of the adjacent spacings net of the representation floor.
#[must_use]
pub fn spacing_spread(e: &[f64]) -> f64 {
    if e.len() < 3 {
        return 0.0;
    }
    let d: Vec<f64> = (0..e.len() - 1).map(|i| e[i + 1] - e[i]).collect();
    let reference = np_median(&d.iter().map(|x| x.abs()).collect::<Vec<_>>());
    if !reference.is_finite() || reference <= 0.0 {
        return f64::INFINITY;
    }
    let largest = np_max(&e.iter().map(|x| x.abs()).collect::<Vec<_>>());
    let floor = REPRESENTATION_ULPS * np_spacing_nonneg(largest);
    py_max2(np_max(&d) - np_min(&d) - floor, 0.0) / reference
}

/// `pyrite._grid_semantics.is_uniform_grid`.
#[must_use]
pub fn is_uniform_grid(e: &[f64], rtol: f64) -> bool {
    spacing_spread(e) <= rtol
}

/// `scipy.ndimage._filters._gaussian_kernel1d(sigma, 0, radius)`: the
/// un-normalized Gaussian `exp(-0.5 / sigma2 * x ** 2)` on the integer range
/// `-radius..=radius` (an int64 square, cast to float64), normalized by its
/// pairwise sum. The `[::-1]` reversal in `gaussian_filter1d` is a no-op:
/// the kernel is exactly symmetric.
///
/// The `-0.5 / sigma2` division is the `np.float64` one `convolve_detector`
/// exercises (IEEE, so `sigma == 0` yields -inf and a NaN kernel, as NumPy
/// does there).
///
/// # Errors
/// Returns [`DetectorError::KernelTooLarge`] when the kernel cannot be
/// allocated.
pub fn gaussian_kernel1d(sigma: f64, radius: usize) -> Result<Vec<f64>, DetectorError> {
    let len = 2 * radius as u64 + 1;
    if len > MAX_KERNEL_LEN {
        return Err(DetectorError::KernelTooLarge);
    }
    let sigma2 = sigma * sigma;
    let c = -0.5 / sigma2;
    let lw = radius as i64;
    let mut phi: Vec<f64> = Vec::new();
    phi.try_reserve_exact(len as usize)
        .map_err(|_| DetectorError::KernelTooLarge)?;
    for x in -lw..=lw {
        let square = x.wrapping_mul(x);
        phi.push((c * (square as f64)).exp());
    }
    let sum = pairwise_sum(&phi);
    Ok(phi.iter().map(|p| p / sum).collect())
}

/// The kernel radius rule of `gaussian_filter1d`: `lw = int(truncate * sd +
/// 0.5)` with Python's `int()` (truncate toward zero, NaN and infinities
/// raising).
///
/// # Errors
/// Returns the `ValueError`/`OverflowError` of Python's `int()` and the
/// negative-radius `ValueError` of `gaussian_filter1d`.
pub fn gaussian_radius(sigma: f64) -> Result<usize, DetectorError> {
    let t = TRUNCATE * sigma + RADIUS_HALF;
    if t.is_nan() {
        return Err(DetectorError::RadiusNaN);
    }
    if t.is_infinite() {
        return Err(DetectorError::RadiusInfinite);
    }
    let lw = t.trunc();
    if lw < 0.0 {
        return Err(DetectorError::RadiusNegative);
    }
    if lw >= MAX_KERNEL_LEN as f64 / 2.0 {
        return Err(DetectorError::KernelTooLarge);
    }
    Ok(lw as usize)
}

/// `NI_Correlate1D` for a symmetric kernel, `mode="constant"`, `cval=0.0`,
/// `origin=0` (the path `gaussian_filter1d` always takes): the output at
/// `i` is the center tap `line[i] * w[nh]` (a plain multiply) plus the pairs
/// `(line[i-k] + line[i+k]) * w[nh-k]`, accumulated from the outermost pair
/// inwards. With fewer than 8 pairs the scalar loop contracts each pair into
/// an FMA; with 8 or more, the 8-pair vector loop uses plain multiplies and
/// adds (no FMA), and the remaining `nh % 8` innermost pairs go back to the
/// FMA loop. Out-of-range taps contribute `cval = 0.0`. Reproduced from the
/// disassembly of the installed `_nd_image` extension and verified
/// empirically against `gaussian_filter1d` on many inputs (macOS arm64,
/// SciPy 1.18.1).
#[must_use]
pub fn correlate1d_constant(line: &[f64], kernel: &[f64]) -> Vec<f64> {
    let n = line.len();
    let nh = kernel.len() / 2;
    // The extended line buffer: cval padding of nh zeros on each side.
    let mut buf = vec![0.0; n + 2 * nh];
    buf[nh..nh + n].copy_from_slice(line);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let c = nh + i;
        let mut acc = buf[c] * kernel[nh];
        if nh < 8 {
            for k in (1..=nh).rev() {
                let pair = buf[c - k] + buf[c + k];
                acc = fma(Site::NdimageCorrelate, pair, kernel[nh - k], acc);
            }
        } else {
            let nvec = nh & !7;
            let mut g = 0;
            while g < nvec {
                for j in 0..8 {
                    let k = nh - g - j;
                    let pair = buf[c - k] + buf[c + k];
                    let product = pair * kernel[nh - k];
                    acc += product;
                }
                g += 8;
            }
            for k in (1..=(nh - nvec)).rev() {
                let pair = buf[c - k] + buf[c + k];
                acc = fma(Site::NdimageCorrelate, pair, kernel[nh - k], acc);
            }
        }
        out.push(acc);
    }
    out
}

/// `scipy.ndimage.gaussian_filter1d(values, sigma, mode="constant", cval=0.0)`
/// along the last axis, one line at a time: radius by the truncate rule, the
/// normalized kernel, then [`correlate1d_constant`].
///
/// # Errors
/// Returns the radius-rule errors of [`gaussian_radius`] and the allocation
/// error of [`gaussian_kernel1d`].
pub fn gaussian_filter1d_constant_line(
    line: &[f64],
    sigma: f64,
) -> Result<Vec<f64>, DetectorError> {
    let radius = gaussian_radius(sigma)?;
    let kernel = gaussian_kernel1d(sigma, radius)?;
    Ok(correlate1d_constant(line, &kernel))
}

/// The OpenBLAS `dgemv` accumulation of `K @ v` on this build (verified on
/// macOS arm64 only): eight round-robin FMA lanes over the main `n - n % 8`
/// taps, combined as the pairwise tree `((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7))`,
/// then the remaining taps accumulated sequentially with FMA.
#[must_use]
pub fn gemv_accumulate(row: &[f64], v: &[f64]) -> f64 {
    debug_assert_eq!(row.len(), v.len());
    let n = row.len();
    let main = n - (n % 8);
    let mut lanes = [0.0f64; 8];
    for i in 0..main {
        let j = i % 8;
        lanes[j] = fma(Site::BlasGemv, row[i], v[i], lanes[j]);
    }
    let mut acc = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for i in main..n {
        acc = fma(Site::BlasGemv, row[i], v[i], acc);
    }
    acc
}

/// `flattened @ kernel.T` for one spectrum row (`rows == 1`): the OpenBLAS
/// `dgemv` of `kernel @ row`, see [`gemv_accumulate`].
#[must_use]
pub fn matmul_transposed_single(row: &[f64], kernel: &[f64], nodes: usize) -> Vec<f64> {
    (0..nodes)
        .map(|j| gemv_accumulate(&kernel[j * nodes..(j + 1) * nodes], row))
        .collect()
}

/// `flattened @ kernel.T` for several rows on a grid of at most 512 nodes:
/// the OpenBLAS small-`dgemm` path, a sequential FMA chain over `k`
/// (verified on macOS arm64 only).
///
/// # Errors
/// Returns [`DetectorError::NonuniformMatrixTooLarge`] beyond the ported
/// regime (rows > 1 and nodes > 512), where OpenBLAS switches to a packed
/// kernel whose accumulation is not reproduced.
pub fn matmul_transposed(
    flat: &[f64],
    rows: usize,
    nodes: usize,
    kernel: &[f64],
) -> Result<Vec<f64>, DetectorError> {
    if rows == 1 {
        return Ok(matmul_transposed_single(&flat[..nodes], kernel, nodes));
    }
    if nodes > 512 {
        return Err(DetectorError::NonuniformMatrixTooLarge { rows, nodes });
    }
    let mut out = vec![0.0; rows * nodes];
    for i in 0..rows {
        let row = &flat[i * nodes..(i + 1) * nodes];
        for j in 0..nodes {
            let mut acc = 0.0;
            let krow = &kernel[j * nodes..(j + 1) * nodes];
            for k in 0..nodes {
                acc = fma(Site::BlasGemm, row[k], krow[k], acc);
            }
            out[i * nodes + j] = acc;
        }
    }
    Ok(out)
}

/// `detector_efficiency`'s window transmission core, with the per-element
/// `mu` arrays (`_mu_total_inv_ang([(el, n_f)], E)` per element, in the
/// Python order C, H, N, O, Al) passed in:
/// `mu_poly = sum(count * mu_el)` over C22 H10 N2 O5 (the `sum()` starts at
/// int 0), `mu_al` direct, both `nan_to_num`-ed to zero, then
/// `grid_open * exp(-mu_poly * polymer_nm * 10.0 - mu_al * al_nm * 10.0)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn detector_efficiency(
    mu_c: &[f64],
    mu_h: &[f64],
    mu_n: &[f64],
    mu_o: &[f64],
    mu_al: &[f64],
    polymer_nm: f64,
    al_nm: f64,
    grid_open: f64,
) -> Vec<f64> {
    let n = mu_c.len();
    (0..n)
        .map(|i| {
            let mut mu_poly = 0.0 + COUNT_C * mu_c[i];
            mu_poly += COUNT_H * mu_h[i];
            mu_poly += COUNT_N * mu_n[i];
            mu_poly += COUNT_O * mu_o[i];
            let mu_poly = nan_to_num_zero(mu_poly);
            let mu_al = nan_to_num_zero(mu_al[i]);
            grid_open
                * (-mu_poly * polymer_nm * NM_TO_ANGSTROM - mu_al * al_nm * NM_TO_ANGSTROM).exp()
        })
        .collect()
}

/// `np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)` on one value (NaN of
/// either sign and both infinities become `+0.0`; `-0.0` is preserved).
#[must_use]
pub fn nan_to_num_zero(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        0.0
    } else {
        x
    }
}

/// `_gaussian_outside_mass(E, values, sigma_eV)`: the Gaussian-blurred source
/// mass below and above the grid's midpoint-cell edges, per leading row of
/// `values` (rows of `n` flattened samples). `ndtr` is the verified Cephes
/// port; the row sums are NumPy's pairwise summation.
///
/// # Errors
/// Returns the validation errors of [`node_bin_edges_and_widths`].
#[allow(non_snake_case)]
pub fn gaussian_outside_mass(
    e: &[f64],
    values: &[f64],
    rows: usize,
    sigma_eV: f64,
) -> Result<(Vec<f64>, Vec<f64>), DetectorError> {
    let (edges, widths) = node_bin_edges_and_widths(e)?;
    let n = e.len();
    let below_prob: Vec<f64> = e.iter().map(|&x| ndtr((edges[0] - x) / sigma_eV)).collect();
    let above_prob: Vec<f64> = e.iter().map(|&x| ndtr((x - edges[n]) / sigma_eV)).collect();
    let mut below = Vec::with_capacity(rows);
    let mut above = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &values[r * n..(r + 1) * n];
        let terms_below: Vec<f64> = (0..n)
            .map(|j| (row[j] * widths[j]) * below_prob[j])
            .collect();
        let terms_above: Vec<f64> = (0..n)
            .map(|j| (row[j] * widths[j]) * above_prob[j])
            .collect();
        below.push(pairwise_sum(&terms_below));
        above.push(pairwise_sum(&terms_above));
    }
    Ok((below, above))
}

/// The nonuniform path of `convolve_detector`: the kernel
/// `exp(-0.5 * ((E[i] - E[j]) / sigma_eV) ** 2) * (widths[j] / (sigma_eV *
/// sqrt(2*pi)))`, row-major `(n, n)`.
///
/// # Errors
/// Returns the validation errors of [`node_bin_edges_and_widths`].
#[allow(non_snake_case)]
pub fn response_kernel(
    e: &[f64],
    widths: &[f64],
    sigma_eV: f64,
) -> Result<Vec<f64>, DetectorError> {
    let n = e.len();
    let norm = sigma_eV * (2.0 * PI).sqrt();
    let scaled: Vec<f64> = widths.iter().map(|w| w / norm).collect();
    let mut kernel = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let t = (e[i] - e[j]) / sigma_eV;
            let t2 = t * t;
            kernel.push((-0.5 * t2).exp() * scaled[j]);
        }
    }
    Ok(kernel)
}

/// `convolve_detector(E_grid_eV, spec, fwhm_eV)`'s blurred spectrum, flattened
/// to `rows x n` (the caller reshapes to `spec`'s shape). On a uniform grid
/// this is the `gaussian_filter1d` path; on a graded grid the direct
/// quadrature with [`response_kernel`] and [`matmul_transposed`].
///
/// # Errors
/// Returns the radius/allocation errors of the uniform path, the grid
/// validation of the nonuniform path, the `IndexError` of `E[1]` on a
/// single-node grid, and the unported-regime error of [`matmul_transposed`].
#[allow(non_snake_case)]
pub fn convolve_detector_flat(
    e: &[f64],
    values: &[f64],
    rows: usize,
    fwhm_eV: f64,
) -> Result<Vec<f64>, DetectorError> {
    let n = e.len();
    let sigma_eV = sigma_from_fwhm(fwhm_eV);
    if is_uniform_grid(e, DEFAULT_UNIFORM_RTOL) {
        if n < 2 {
            return Err(DetectorError::GridIndexOutOfBounds { size: n });
        }
        let d_e = e[1] - e[0];
        let sigma_bins = sigma_eV / d_e;
        let radius = gaussian_radius(sigma_bins)?;
        let kernel = gaussian_kernel1d(sigma_bins, radius)?;
        let mut out = Vec::with_capacity(rows * n);
        for r in 0..rows {
            let line = &values[r * n..(r + 1) * n];
            out.extend(correlate1d_constant(line, &kernel));
        }
        Ok(out)
    } else {
        let (_edges, widths) = node_bin_edges_and_widths(e)?;
        let kernel = response_kernel(e, &widths, sigma_eV)?;
        matmul_transposed(values, rows, n, &kernel)
    }
}
