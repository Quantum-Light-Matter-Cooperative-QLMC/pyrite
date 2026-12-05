//! Numeric assembly of the axial real-space Lindblad dissipator.
//!
//! The electronic Gaussian quadrature is reduced in transfer-node order. TDS
//! uses unscaled inverse FFTs for Fourier series and a normalized inverse for
//! the oversampled second moment. Independent harmonics, transfer nodes and
//! source slabs can run in parallel with the same per-output arithmetic.
//!
//! Validation: cr-axial-realspace-dissipator

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use crate::fft::Fft2;

use crate::{Complex, parallel};

type C64 = Complex<f64>;
type InputError = &'static str;

/// The supercell, its FFT sampling, and the underlying crystal cell periods.
pub struct Grid {
    shape: [usize; 2],
    cells: [usize; 2],
    period: [f64; 2],
    points: usize,
}

impl Grid {
    /// Validate the shape, cell counts and periods in angstroms.
    pub fn new(shape: [usize; 2], cells: [usize; 2], period: [f64; 2]) -> Result<Self, InputError> {
        if shape.iter().any(|&size| size < 2) {
            return Err("shape must have at least two samples on each axis");
        }
        let points = size_product(&shape, "shape is too large")?;
        if cells.contains(&0) {
            return Err("cells must be positive");
        }
        if !period.iter().all(|&p| p.is_finite() && p > 0.0) {
            return Err("period must be finite and positive");
        }
        Ok(Self {
            shape,
            cells,
            period,
            points,
        })
    }

    fn image_count(&self) -> Result<usize, InputError> {
        size_product(&self.cells, "cells is too large")
    }

    fn tiled(&self) -> bool {
        let [nx, ny] = self.shape;
        let [cx, cy] = self.cells;
        nx.is_multiple_of(cx) && ny.is_multiple_of(cy)
    }

    fn extent(&self) -> [f64; 2] {
        std::array::from_fn(|i| self.period[i] * self.cells[i] as f64)
    }

    fn reciprocal(&self) -> [f64; 2] {
        self.period.map(|p| std::f64::consts::TAU / p)
    }

    fn fold_index(&self, [m, n]: [i64; 2]) -> usize {
        let [nx, ny] = self.shape;
        let [cx, cy] = self.cells;
        let row = (i128::from(m) * cx as i128).rem_euclid(nx as i128) as usize;
        let col = (i128::from(n) * cy as i128).rem_euclid(ny as i128) as usize;
        row * ny + col
    }
}

fn size_product(dims: &[usize], error: InputError) -> Result<usize, InputError> {
    dims.iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .filter(|&size| size <= isize::MAX as usize / size_of::<C64>())
        .ok_or(error)
}

/// The electronic density coefficients and transfer quadrature.
pub struct ElectronicInput<'a> {
    /// Row-major harmonic array in ascending signed order, centered on zero.
    pub density: &'a [C64],
    /// Shape of the harmonic array, odd on both axes.
    pub density_shape: [usize; 2],
    /// Transfer nodes in inverse angstroms, in quadrature order.
    pub q_nodes: &'a [f64],
    /// The positive quadrature weights, in square angstroms.
    pub q_weights: &'a [f64],
}

/// The table samples and cell strings used for thermal diffuse scattering.
pub struct TdsInput<'a> {
    /// One grid of projected atomic potentials per element.
    pub potentials: &'a [f64],
    /// In-plane mean-square displacement for each element.
    pub displacements: &'a [f64],
    /// Row-major pairs of signed cell harmonic orders inside the radial cutoff.
    pub tds_orders: &'a [[i64; 2]],
    /// The full-diagonal transform at each cutoff harmonic, grouped by element.
    pub tds_transforms: &'a [f64],
    /// Element index of each string in the primitive cell.
    pub source_elements: &'a [i64],
    /// Row-major triples of (x, y, linear density) for strings in the primitive cell.
    pub source_data: &'a [[f64; 3]],
}

/// Row-major arrays of the electronic dissipator.
pub struct ElectronicOutput {
    /// The rate diagonal sampled on the supercell grid.
    pub rate: Vec<f64>,
    /// The in-band electron density coefficients in FFT order, divided by grid size.
    pub density: Vec<C64>,
    /// The Gaussian weight for each transfer node at each nonzero density bin.
    pub damping: Vec<f64>,
    /// The number of nonzero density bins, or columns of the damping matrix.
    pub live: usize,
}

/// Row-major arrays of the thermal diffuse scattering dissipator.
pub struct TdsOutput {
    /// The sum of the in-band rates over strings and images.
    pub grid_rate: Vec<f64>,
    /// The clamped difference between the full and in-band rates.
    pub sink_rate: Vec<f64>,
    /// The rate at each base source, or at every image for an untiled grid.
    pub base_rates: Vec<f64>,
    /// The conjugate FFT of each base rate.
    pub base_spectra: Vec<C64>,
    /// The phase spectrum of each element, in input order.
    pub phase_spectra: Vec<f64>,
}

/// Assemble both dissipator mechanisms. Empty quadrature and element arrays
/// disable the corresponding rates. The electron density is always placed.
pub fn build(
    grid: &Grid,
    hbar_v: f64,
    electronic: &ElectronicInput<'_>,
    tds: &TdsInput<'_>,
    threads: usize,
) -> Result<(ElectronicOutput, TdsOutput), InputError> {
    if !hbar_v.is_finite() || hbar_v <= 0.0 {
        return Err("hbar_v must be finite and positive");
    }
    let [mx, my] = electronic.density_shape;
    if mx % 2 != 1 || my % 2 != 1 || mx.checked_mul(my) != Some(electronic.density.len()) {
        return Err("density must have odd dimensions");
    }
    if !electronic.q_nodes.iter().all(|&q| q.is_finite() && q > 0.0) {
        return Err("q_nodes must be finite and positive");
    }
    if electronic.q_weights.len() != electronic.q_nodes.len() {
        return Err("q_weights must have the same length as q_nodes");
    }
    let elements = tds.displacements.len();
    let sources = tds.source_elements.len();
    if elements.checked_mul(grid.points) != Some(tds.potentials.len()) {
        return Err("potentials must hold one grid per displacement");
    }
    if elements.checked_mul(tds.tds_orders.len()) != Some(tds.tds_transforms.len()) {
        return Err("tds_transforms must hold one row of orders per element");
    }
    if !tds
        .source_elements
        .iter()
        .all(|&i| i >= 0 && (i as usize) < elements)
    {
        return Err("source_elements contains an out-of-range element index");
    }
    if sources != tds.source_data.len() {
        return Err("source_data must hold one triple per source element");
    }
    let images = if sources > 0 && !grid.tiled() {
        grid.image_count()?
    } else {
        1
    };
    let base_points = size_product(
        &[sources, images, grid.points],
        "source_data is too large for shape and cells",
    )?;
    if elements > 0 {
        size_product(
            &[elements, 4, grid.points],
            "shape is too large for the oversampled TDS grid",
        )?;
    }

    let fft = Fft2::new(grid.shape);
    let axes = momenta(grid.shape, grid.extent());
    let el = electronic_terms(grid, electronic, &axes, &fft, threads)?;
    let thermal = if elements == 0 {
        TdsOutput {
            grid_rate: vec![0.0; grid.points],
            sink_rate: vec![0.0; grid.points],
            base_rates: Vec::new(),
            base_spectra: Vec::new(),
            phase_spectra: Vec::new(),
        }
    } else {
        let fine = Fft2::new(grid.shape.map(|n| 2 * n));
        tds_terms(
            grid,
            hbar_v,
            tds,
            &axes,
            &fft,
            &fine,
            base_points,
            images,
            threads,
        )
    };
    Ok((el, thermal))
}

fn fft_order(i: usize, n: usize) -> i64 {
    if i < n.div_ceil(2) {
        i as i64
    } else {
        i as i64 - n as i64
    }
}

fn momenta(shape: [usize; 2], extent: [f64; 2]) -> [Vec<f64>; 2] {
    std::array::from_fn(|i| {
        let n = shape[i];
        let step = 1.0 / (n as f64 * (extent[i] / n as f64));
        (0..n)
            .map(|j| std::f64::consts::TAU * (fft_order(j, n) as f64 * step))
            .collect()
    })
}

fn indices(values: impl Iterator<Item = f64>) -> (Vec<f64>, Vec<usize>) {
    // Equal radii share an exponential. First occurrence assigns the index;
    // output order never depends on the hash map iteration order.
    let mut lookup = HashMap::new();
    let mut unique = Vec::new();
    let index = values
        .map(|value| {
            *lookup.entry(value.to_bits()).or_insert_with(|| {
                unique.push(value);
                unique.len() - 1
            })
        })
        .collect();
    (unique, index)
}

fn electronic_terms(
    grid: &Grid,
    input: &ElectronicInput<'_>,
    [kx, ky]: &[Vec<f64>; 2],
    fft: &Fft2,
    threads: usize,
) -> Result<ElectronicOutput, InputError> {
    let [nx, ny] = grid.shape;
    let [cx, cy] = grid.cells;
    let [mx, my] = input.density_shape;
    let orders = || {
        (0..mx).flat_map(|i| {
            (0..my).map(move |j| [i as i64 - (mx / 2) as i64, j as i64 - (my / 2) as i64])
        })
    };
    let mut density = vec![C64::default(); grid.points];
    for ([m, n], &value) in orders().zip(input.density) {
        // This placement excludes Nyquist and does not alias out-of-band terms.
        if m.unsigned_abs() as usize <= (nx - 1) / 2 / cx
            && n.unsigned_abs() as usize <= (ny - 1) / 2 / cy
        {
            density[grid.fold_index([m, n])] = value;
        }
    }
    let (k2, k_index) = indices(
        density
            .iter()
            .enumerate()
            .filter(|&(_, &value)| value != C64::default())
            .map(|(i, _)| kx[i / ny].powi(2) + ky[i % ny].powi(2)),
    );
    let live = k_index.len();
    for value in &mut density {
        *value /= grid.points as f64;
    }

    let mut rate = vec![0.0; grid.points];
    let mut damping = vec![
        0.0;
        size_product(
            &[input.q_nodes.len(), live],
            "q_nodes is too large for shape"
        )?
    ];
    if !input.q_nodes.is_empty() {
        let [gx, gy] = grid.reciprocal();
        let (g, g_index) = indices(orders().map(|[m, n]| (m as f64 * gx).hypot(n as f64 * gy)));
        let mut transform = vec![0.0; g.len()];
        parallel::for_each_mut(threads, &mut transform, |i, value| {
            *value = input
                .q_nodes
                .iter()
                .zip(input.q_weights)
                .map(|(&q, &w)| w * (-0.5 * (g[i] / q).powi(2)).exp())
                .sum();
        });
        let mut spectrum = vec![C64::default(); grid.points];
        for ((order, &rho), i) in orders().zip(input.density).zip(g_index) {
            spectrum[grid.fold_index(order)] += rho * transform[i];
        }
        fft.apply(&mut spectrum, true, &mut fft.workspace());
        for (value, c) in rate.iter_mut().zip(spectrum) {
            *value = c.re;
        }
        parallel::for_each_chunks_mut(threads, &mut damping, live, |i, row| {
            let q2 = input.q_nodes[i].powi(2);
            let unique: Vec<_> = k2.iter().map(|&k| (-0.5 * k / q2).exp()).collect();
            for (value, &index) in row.iter_mut().zip(&k_index) {
                *value = unique[index];
            }
        });
    }
    Ok(ElectronicOutput {
        rate,
        density,
        damping,
        live,
    })
}

fn in_band(i: usize, n: usize) -> bool {
    // Match the reference's fftfreq(n) * n comparison, including its rounding
    // at Nyquist for lengths whose reciprocal is not exactly representable.
    (fft_order(i, n) as f64 * (1.0 / n as f64) * n as f64).abs() < n as f64 / 2.0
}

fn pad_index(i: usize, n: usize) -> usize {
    fft_order(i, n).rem_euclid(2 * n as i64) as usize
}

fn phase_data(
    grid: &Grid,
    input: &TdsInput<'_>,
    hbar_v: f64,
    fine: &Fft2,
    threads: usize,
) -> (Vec<C64>, Vec<C64>) {
    let [nx, ny] = grid.shape;
    let [lx, ly] = grid.extent();
    let area = lx * ly;
    let mut phases = vec![C64::default(); input.potentials.len()];
    let fine_points = 4 * grid.points;
    let mut squares = vec![C64::default(); input.displacements.len() * fine_points];
    parallel::for_each_chunks_mut(threads, &mut phases, grid.points, |element, phase| {
        let potential = &input.potentials[element * grid.points..][..grid.points];
        for (i, (v, &p)) in phase.iter_mut().zip(potential).enumerate() {
            if in_band(i / ny, nx) && in_band(i % ny, ny) {
                v.re = -p / hbar_v / area;
            }
        }
    });
    parallel::for_each_chunks_mut(threads, &mut squares, fine_points, |element, square| {
        let phase = &phases[element * grid.points..][..grid.points];
        for (i, row) in phase.chunks_exact(ny).enumerate() {
            let offset = pad_index(i, nx) * 2 * ny;
            for (j, &value) in row.iter().enumerate() {
                square[offset + pad_index(j, ny)] = value;
            }
        }
        let mut work = fine.workspace();
        fine.apply(square, true, &mut work);
        for value in square.iter_mut() {
            *value = C64::new(value.re.powi(2), 0.0);
        }
        fine.apply(square, false, &mut work);
    });
    (phases, squares)
}

fn displaced(spectrum: &[C64], [kx, ky]: &[Vec<f64>; 2], x: f64, y: f64, a2: f64) -> Vec<C64> {
    kx.iter()
        .flat_map(|&kx| ky.iter().map(move |&ky| (kx, ky)))
        .zip(spectrum)
        .map(|((kx, ky), &value)| {
            let damp = (-0.5 * a2 * (kx.powi(2) + ky.powi(2))).exp();
            value * damp * C64::cis(-(kx * x + ky * y))
        })
        .collect()
}

fn grid_rates(grid: &Grid, base_rates: &[f64]) -> Vec<f64> {
    let [nx, ny] = grid.shape;
    let [cx, cy] = if grid.tiled() { grid.cells } else { [1, 1] };
    let [sx, sy] = [nx / cx, ny / cy];
    let mut cell = vec![0.0; sx * sy];
    for base in base_rates.chunks_exact(grid.points) {
        for (i, row) in base.chunks_exact(ny).enumerate() {
            let cell_row = &mut cell[(i % sx) * sy..][..sy];
            for image_row in row.chunks_exact(sy) {
                for (v, &r) in cell_row.iter_mut().zip(image_row) {
                    *v += r;
                }
            }
        }
    }
    (0..nx * ny)
        .map(|i| cell[(i / ny % sx) * sy + i % ny % sy])
        .collect()
}

fn full_diagonal(
    grid: &Grid,
    hbar_v: f64,
    input: &TdsInput<'_>,
    fft: &Fft2,
    threads: usize,
) -> Vec<C64> {
    let [gx, gy] = grid.reciprocal();
    let [px, py] = grid.period;
    let scale = (std::f64::consts::TAU * hbar_v).powi(2);
    let orders = input.tds_orders;
    let mut full = vec![C64::default(); orders.len()];
    let count = full.len();
    parallel::for_each_mut(threads, &mut full, |i, value| {
        let [gx, gy] = [orders[i][0] as f64 * gx, orders[i][1] as f64 * gy];
        for (&element, source) in input.source_elements.iter().zip(input.source_data) {
            let transform = input.tds_transforms[element as usize * count + i];
            let phase = C64::cis(-(gx * source[0] + gy * source[1]));
            *value += phase * (source[2] / (px * py)) * transform / scale;
        }
    });
    let mut folded = vec![C64::default(); grid.points];
    for (&order, value) in orders.iter().zip(full) {
        folded[grid.fold_index(order)] += value;
    }
    fft.apply(&mut folded, true, &mut fft.workspace());
    folded
}

#[allow(clippy::too_many_arguments)]
fn tds_terms(
    grid: &Grid,
    hbar_v: f64,
    input: &TdsInput<'_>,
    axes: &[Vec<f64>; 2],
    fft: &Fft2,
    fine: &Fft2,
    base_points: usize,
    images: usize,
    threads: usize,
) -> TdsOutput {
    let [_, ny] = grid.shape;
    let fine_points = 4 * grid.points;
    let (phase_spectra, squares) = phase_data(grid, input, hbar_v, fine, threads);
    let fine_axes = momenta(fine.shape, grid.extent());
    let mut base_rates = vec![0.0; base_points];
    parallel::for_each_chunks_mut(threads, &mut base_rates, grid.points, |i, rates| {
        let source = i / images;
        let image = i % images;
        let cy = grid.cells[1];
        let element = input.source_elements[source] as usize;
        let site = input.source_data[source];
        let x = site[0] + (image / cy) as f64 * grid.period[0];
        let y = site[1] + (image % cy) as f64 * grid.period[1];
        let a2 = input.displacements[element];
        let phase = &phase_spectra[element * grid.points..][..grid.points];
        let square = &squares[element * fine_points..][..fine_points];
        let mut mean = displaced(phase, axes, x, y, a2);
        let mut second = displaced(square, &fine_axes, x, y, a2);
        fft.apply(&mut mean, true, &mut fft.workspace());
        fine.apply(&mut second, true, &mut fine.workspace());
        for (j, (rate, m)) in rates.iter_mut().zip(mean).enumerate() {
            let second = second[(j / ny) * 4 * ny + 2 * (j % ny)].re / fine_points as f64;
            *rate = site[2] * (second - m.re.powi(2));
        }
    });
    let grid_rate = grid_rates(grid, &base_rates);
    let full = full_diagonal(grid, hbar_v, input, fft, threads);
    let sink_rate = full
        .iter()
        .zip(&grid_rate)
        .map(|(f, g)| (f.re - g).max(0.0))
        .collect();
    let mut base_spectra: Vec<_> = base_rates.iter().map(|&r| C64::new(r, 0.0)).collect();
    parallel::for_each_chunks_mut(threads, &mut base_spectra, grid.points, |_, spec| {
        fft.apply(spec, false, &mut fft.workspace());
        for value in spec {
            *value = value.conj();
        }
    });
    TdsOutput {
        grid_rate,
        sink_rate,
        base_rates,
        base_spectra,
        phase_spectra: phase_spectra.into_iter().map(|c| c.re).collect(),
    }
}

const ENVELOPE_SIDE: usize = 131;
const ENVELOPE_BLOCK_ROWS: usize = 24;

/// FFT plans and momentum grids for the axial TDS displacement sampler.
///
/// Validation: cr-axial-realspace-dissipator
pub struct TdsJump {
    grid: Grid,
    axes: [Vec<f64>; 2],
    fine_axes: [Vec<f64>; 2],
    coarse: Fft2,
    fine: Fft2,
    lattice: Mutex<Option<Arc<EnvelopeLattice>>>,
}

impl TdsJump {
    /// Plan the coarse and twice-sampled transforms for a supercell.
    pub fn new(shape: [usize; 2], extent: [f64; 2]) -> Result<Self, InputError> {
        if !extent.iter().all(|&l| l.is_finite() && l > 0.0) {
            return Err("extent must be finite and positive");
        }
        let grid = Grid::new(shape, [1, 1], extent)?;
        size_product(&[4, grid.points], "shape is too large for the TDS spectrum")?;
        let fine_shape = shape.map(|n| 2 * n);
        Ok(Self {
            grid,
            axes: momenta(shape, extent),
            fine_axes: momenta(fine_shape, extent),
            coarse: Fft2::new(shape),
            fine: Fft2::new(fine_shape),
            lattice: Mutex::new(None),
        })
    }

    /// Shape of the coarse phase and density grids.
    pub fn shape(&self) -> [usize; 2] {
        self.grid.shape
    }

    /// Fine Fourier coefficients of the density-weighted squared jump.
    pub fn tds_weight_spectrum(
        &self,
        spectrum: &[C64],
        density: &[f64],
        position: [f64; 2],
        displacement: f64,
        threads: usize,
    ) -> Result<Vec<C64>, InputError> {
        self.validate_source(spectrum, position, displacement)?;
        if density.len() != self.grid.points {
            return Err("density must have the grid shape");
        }
        let [nx, ny] = self.shape();
        let [x, y] = position;
        let mut work = self.coarse.workspace();
        let mut mean = displaced(spectrum, &self.axes, x, y, displacement);
        self.coarse.apply(&mut mean, true, &mut work);
        let mut overlap: Vec<_> = density.iter().map(|&d| C64::new(d, 0.0)).collect();
        self.coarse.apply(&mut overlap, false, &mut work);
        let mut cross: Vec<_> = density
            .iter()
            .zip(&mean)
            .map(|(&d, m)| C64::new(d * m.re, 0.0))
            .collect();
        self.coarse.apply(&mut cross, false, &mut work);

        let padded_indices = || {
            (0..nx).flat_map(move |i| {
                (0..ny).map(move |j| pad_index(i, nx) * 2 * ny + pad_index(j, ny))
            })
        };
        let mut out = vec![C64::default(); 4 * self.grid.points];
        for (i, &s) in padded_indices().zip(spectrum) {
            out[i] = s;
        }
        let mut work = self.fine.workspace();
        self.fine.apply(&mut out, true, &mut work);
        // The unscaled inverse gives the Fourier series directly.
        let inv_points = 1.0 / out.len() as f64;
        for v in &mut out {
            *v = *v * *v * inv_points;
        }
        self.fine.apply(&mut out, false, &mut work);
        for (i, v) in out.iter_mut().enumerate() {
            let row = i / (2 * ny);
            let col = i % (2 * ny);
            // A signed fine harmonic aliases onto its coarse FFT bin.
            *v *= overlap[(row % nx) * ny + col % ny].conj();
        }
        for ((i, &s), c) in padded_indices().zip(spectrum).zip(cross) {
            out[i] -= 2.0 * s * c.conj();
        }
        let [kx, ky] = &self.fine_axes;
        let [lx, ly] = self.grid.extent();
        let area = lx * ly / self.grid.points as f64;
        let threads = if out.len() >= 4096 { threads } else { 1 };
        parallel::for_each_mut(threads, &mut out, |i, v| {
            *v = C64::cis(-(kx[i / (2 * ny)] * x + ky[i % (2 * ny)] * y)) * *v * area;
        });
        out[0].re += area
            * density
                .iter()
                .zip(mean)
                .map(|(&d, m)| d * m.re.powi(2))
                .sum::<f64>();
        Ok(out)
    }

    /// Evaluate the real Fourier series at a batch of displacement pairs.
    pub fn tds_weight(
        &self,
        coefficients: &[C64],
        shape: [usize; 2],
        offsets: &[[f64; 2]],
        threads: usize,
    ) -> Result<Vec<f64>, InputError> {
        let axes = self.evaluation_axes(coefficients, shape)?;
        let [kx, ky] = axes.as_ref();
        let mut out = vec![0.0; offsets.len()];
        parallel::for_each_mut(threads, &mut out, |i, weight| {
            let [x, y] = offsets[i];
            let ey: Vec<_> = ky.iter().map(|&k| C64::cis(-y * k)).collect();
            *weight = kx
                .iter()
                .zip(coefficients.chunks_exact(ky.len()))
                .map(|(&k, row)| {
                    let projection: C64 = row.iter().zip(&ey).map(|(&v, &e)| v * e).sum();
                    (C64::cis(-x * k) * projection).re
                })
                .sum();
        });
        Ok(out)
    }

    /// Bound each widened annulus maximum by the lattice maximum plus Lipschitz slack.
    pub fn tds_weight_envelope(
        &self,
        coefficients: &[C64],
        shape: [usize; 2],
        edges: &[f64],
        threads: usize,
    ) -> Result<Vec<f64>, InputError> {
        let axes = self.evaluation_axes(coefficients, shape)?;
        if edges.len() < 2
            || edges.iter().any(|&r| !r.is_finite() || r < 0.0)
            || edges.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err("edges must contain at least two finite nonnegative, ordered radii");
        }
        let delta = edges[edges.len() - 1] / 64.0;
        let reach = delta / 2.0_f64.sqrt();
        size_product(
            &[ENVELOPE_SIDE, shape[0].max(shape[1])],
            "coefficients is too large",
        )?;
        let lattice = {
            let mut cached = self.lattice.lock().unwrap_or_else(|err| err.into_inner());
            match cached.as_ref() {
                Some(lattice) if lattice.shape == shape && lattice.delta == delta => {
                    Arc::clone(lattice)
                }
                _ => {
                    let lattice = Arc::new(EnvelopeLattice::new(shape, axes.as_ref(), delta));
                    *cached = Some(Arc::clone(&lattice));
                    lattice
                }
            }
        };
        let values = lattice.values(coefficients, threads);
        let slack = coefficients
            .iter()
            .zip(&lattice.momentum_norms)
            .map(|(c, &k)| c.norm() * k)
            .sum::<f64>()
            * delta
            / 2.0_f64.sqrt();
        edges
            .windows(2)
            .map(|edge| {
                lattice
                    .maximum(&values, edge[0] - reach, edge[1] + reach)
                    .map(|m| m + slack)
            })
            .collect()
    }

    /// Evaluate the displaced, mean-subtracted real phase at each grid sample.
    pub fn tds_phase(
        &self,
        spectrum: &[C64],
        position: [f64; 2],
        displacement: f64,
        offsets: &[[f64; 2]],
        threads: usize,
    ) -> Result<Vec<f64>, InputError> {
        self.validate_source(spectrum, position, displacement)?;
        let [x, y] = position;
        let base = displaced(spectrum, &self.axes, x, y, 0.0);
        let [kx, ky] = &self.axes;
        let points = size_product(&[offsets.len(), self.grid.points], "offsets is too large")?;
        let mut out = vec![0.0; points];
        parallel::for_each_chunks_mut(threads, &mut out, self.grid.points, |i, slab| {
            let [dx, dy] = offsets[i];
            let mut moved: Vec<_> = kx
                .iter()
                .flat_map(|&a| ky.iter().map(move |&b| (a, b)))
                .zip(&base)
                .map(|((a, b), &v)| {
                    let mean = (-0.5 * displacement * (a.powi(2) + b.powi(2))).exp();
                    v * (C64::cis(-(a * dx + b * dy)) - mean)
                })
                .collect();
            self.coarse
                .apply(&mut moved, true, &mut self.coarse.workspace());
            for (v, m) in slab.iter_mut().zip(moved) {
                *v = m.re;
            }
        });
        Ok(out)
    }

    fn validate_source(
        &self,
        spectrum: &[C64],
        position: [f64; 2],
        displacement: f64,
    ) -> Result<(), InputError> {
        if spectrum.len() != self.grid.points {
            return Err("spectrum must have the grid shape");
        }
        if !position.iter().all(|x| x.is_finite()) {
            return Err("position must be finite");
        }
        if !displacement.is_finite() || displacement < 0.0 {
            return Err("displacement must be finite and nonnegative");
        }
        Ok(())
    }

    fn evaluation_axes(
        &self,
        coefficients: &[C64],
        shape: [usize; 2],
    ) -> Result<Cow<'_, [Vec<f64>; 2]>, InputError> {
        if shape.iter().any(|&n| n < 2)
            || shape[0].checked_mul(shape[1]) != Some(coefficients.len())
        {
            return Err("coefficients must have at least two samples per axis");
        }
        if shape == self.fine.shape {
            Ok(Cow::Borrowed(&self.fine_axes))
        } else {
            Ok(Cow::Owned(momenta(shape, self.grid.extent())))
        }
    }
}

struct EnvelopeLattice {
    shape: [usize; 2],
    delta: f64,
    ex: Vec<C64>,
    ey: Vec<C64>,
    radial_order: Vec<(f64, usize)>,
    momentum_norms: Vec<f64>,
}

impl EnvelopeLattice {
    fn new(shape: [usize; 2], [kx, ky]: &[Vec<f64>; 2], delta: f64) -> Self {
        let axis: Vec<_> = (-65..=65).map(|i| f64::from(i) * delta).collect();
        let basis = |ks: &[f64]| {
            axis.iter()
                .flat_map(|&x| ks.iter().map(move |&k| C64::cis(-x * k)))
                .collect()
        };
        let mut radial_order: Vec<_> = axis
            .iter()
            .flat_map(|&x| axis.iter().map(move |&y| x.hypot(y)))
            .enumerate()
            .map(|(i, r)| (r, i))
            .collect();
        radial_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            shape,
            delta,
            ex: basis(kx),
            ey: basis(ky),
            radial_order,
            momentum_norms: kx
                .iter()
                .flat_map(|&x| ky.iter().map(move |&y| x.hypot(y)))
                .collect(),
        }
    }

    fn values(&self, coefficients: &[C64], threads: usize) -> Vec<C64> {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};

        let [nx, ny] = self.shape;
        let spectrum = MatRef::from_row_major_slice(coefficients, nx, ny);
        let ey_t = MatRef::from_row_major_slice(&self.ey, ENVELOPE_SIDE, ny).transpose();
        let mut values = vec![C64::default(); ENVELOPE_SIDE * ENVELOPE_SIDE];
        let one = C64::new(1.0, 0.0);
        // Fixed row blocks keep both products identical for every thread count.
        parallel::for_each_chunks_mut(
            threads,
            &mut values,
            ENVELOPE_BLOCK_ROWS * ENVELOPE_SIDE,
            |block, slab| {
                let rows = slab.len() / ENVELOPE_SIDE;
                let start = block * ENVELOPE_BLOCK_ROWS * nx;
                let ex = MatRef::from_row_major_slice(&self.ex[start..][..rows * nx], rows, nx);
                let mut intermediate = vec![C64::default(); rows * ny];
                matmul(
                    MatMut::from_row_major_slice_mut(&mut intermediate, rows, ny),
                    Accum::Replace,
                    ex,
                    spectrum,
                    one,
                    Par::Seq,
                );
                matmul(
                    MatMut::from_row_major_slice_mut(slab, rows, ENVELOPE_SIDE),
                    Accum::Replace,
                    MatRef::from_row_major_slice(&intermediate, rows, ny),
                    ey_t,
                    one,
                    Par::Seq,
                );
            },
        );
        values
    }

    fn maximum(&self, values: &[C64], lo: f64, hi: f64) -> Result<f64, InputError> {
        let first = self.radial_order.partition_point(|&(r, _)| r < lo);
        let end = self.radial_order.partition_point(|&(r, _)| r <= hi);
        self.radial_order[first..end]
            .iter()
            .map(|&(_, i)| values[i].re)
            .reduce(f64::max)
            .ok_or("edges describe an annulus with no reachable lattice points")
    }
}
