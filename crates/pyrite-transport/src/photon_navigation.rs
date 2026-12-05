//! NumPy first-flight kernels from `montecarlo/transport/photon_navigation.py`.
//! EPDL interpolation remains on the Python side. The OpenBLAS contraction
//! in the box coordinate transform was verified on macOS arm64 only.

use pyrite_reference::{Site, fma, maximum, minimum};

use std::cmp::Ordering;

use crate::photon_sampling::{EPDL_E_MAX_EV, EPDL_E_MIN_EV, PhotonError, nextafter_zero};

const CHANNELS: usize = 5;
const BAD_SHAPE: PhotonError = PhotonError::Value("incompatible photon array shapes");

/// Paired origin and direction rows used by `photon_navigation._validate_rays`.
pub struct Rays<'a> {
    origins: &'a [[f64; 3]],
    directions: &'a [[f64; 3]],
}

impl<'a> Rays<'a> {
    /// Check the row counts of the two `_validate_rays` inputs.
    pub fn new(origins: &'a [[f64; 3]], directions: &'a [[f64; 3]]) -> Result<Self, PhotonError> {
        if origins.len() != directions.len() {
            return Err(PhotonError::Value(
                "origins and directions must both have shape (N, 3)",
            ));
        }
        Ok(Self {
            origins,
            directions,
        })
    }

    fn validate(&self) -> Result<(), PhotonError> {
        if self
            .origins
            .iter()
            .chain(self.directions)
            .flatten()
            .any(|x| !x.is_finite())
        {
            return Err(PhotonError::Value("origins and directions must be finite"));
        }
        // norm(axis=1) squares the array then reduces three elements, without BLAS.
        if self.directions.iter().any(|&[x, y, z]| {
            let norm = ((x * x + y * y) + z * z).sqrt();
            (norm - 1.0).abs() > 1e-12
        }) {
            return Err(PhotonError::Value("directions must be unit vectors"));
        }
        Ok(())
    }
}

/// A slab and its number densities, as read by `photon_navigation._validate_layers`.
pub struct Layer {
    /// First two entries of a Python layer (top, bottom).
    pub faces: [f64; 2],
    /// Number densities in the layer composition.
    pub densities: Vec<f64>,
}

/// Geometric fields of a validated `photon_navigation.PhotonBox`.
pub struct PhotonBox {
    /// Sample-frame center (`center_ang`).
    pub center: [f64; 3],
    /// Rows of the local frame (`axes`).
    pub axes: [[f64; 3]; 3],
    /// Positive local half sizes (`half_extent_ang`).
    pub half: [f64; 3],
}

/// One (axis, lower, upper) entry of `photon_navigation._clip_axes`.
pub struct AxisBounds<'a> {
    /// Coordinate index.
    pub axis: usize,
    /// Scalar or per-region lower faces.
    pub lower: &'a [f64],
    /// Scalar or per-region upper faces.
    pub upper: &'a [f64],
}

/// Forward entry and exit matrices of `photon_navigation._clip_axes`.
pub struct Intervals {
    rows: usize,
    columns: usize,
    start: Vec<f64>,
    end: Vec<f64>,
}

impl Intervals {
    /// Wrap row-major start and end arrays for `_collision_distances` or
    /// `_interval_first_interactions`.
    pub fn new(
        rows: usize,
        columns: usize,
        start: Vec<f64>,
        end: Vec<f64>,
    ) -> Result<Self, PhotonError> {
        if rows.checked_mul(columns) != Some(start.len()) || start.len() != end.len() {
            return Err(BAD_SHAPE);
        }
        Ok(Self {
            rows,
            columns,
            start,
            end,
        })
    }

    fn zeros(rows: usize, columns: usize) -> Result<Self, PhotonError> {
        let size = rows.checked_mul(columns).ok_or(BAD_SHAPE)?;
        if size > isize::MAX as usize / size_of::<f64>() {
            return Err(BAD_SHAPE);
        }
        Self::new(rows, columns, vec![0.0; size], vec![0.0; size])
    }

    /// Return (rows, columns, start, end) for the NumPy twin's two matrices.
    pub fn into_parts(self) -> (usize, usize, Vec<f64>, Vec<f64>) {
        (self.rows, self.columns, self.start, self.end)
    }
}

fn clip_axis(
    (start, end): (f64, f64),
    coordinate: f64,
    direction: f64,
    lower: f64,
    upper: f64,
) -> (f64, f64) {
    // The unused np.where arm can produce NaN when parallel and on a face.
    let (near, far) = if direction == 0.0 {
        let inside = coordinate >= lower && coordinate < upper;
        (
            f64::NEG_INFINITY,
            if inside {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
        )
    } else {
        let a = (lower - coordinate) / direction;
        let b = (upper - coordinate) / direction;
        (minimum(a, b), maximum(a, b))
    };
    (maximum(start, near), minimum(end, far))
}

fn forward_interval(
    origin: [f64; 3],
    direction: [f64; 3],
    bounds: &[AxisBounds<'_>],
    region: usize,
) -> (f64, f64) {
    let mut interval = (0.0, f64::INFINITY);
    for bound in bounds {
        interval = clip_axis(
            interval,
            origin[bound.axis],
            direction[bound.axis],
            bound.lower[if bound.lower.len() == 1 { 0 } else { region }],
            bound.upper[if bound.upper.len() == 1 { 0 } else { region }],
        );
    }
    if interval.1 > interval.0 {
        interval
    } else {
        (0.0, 0.0)
    }
}

/// `photon_navigation._clip_axes`: clip rays against ordered half-open bands.
///
/// Validation: photon-scene-navigation
pub fn clip_axes(
    rays: &Rays<'_>,
    bounds: &[AxisBounds<'_>],
    k: usize,
) -> Result<Intervals, PhotonError> {
    for bound in bounds {
        if bound.axis >= 3 {
            return Err(PhotonError::Index(
                "axis is out of bounds for rays with shape (N, 3)",
            ));
        }
        if (bound.lower.len() != 1 && bound.lower.len() != k)
            || (bound.upper.len() != 1 && bound.upper.len() != k)
        {
            return Err(BAD_SHAPE);
        }
    }
    let mut intervals = Intervals::zeros(rays.origins.len(), k)?;
    for (row, (&origin, &direction)) in rays.origins.iter().zip(rays.directions).enumerate() {
        for j in 0..k {
            let cell = row * k + j;
            (intervals.start[cell], intervals.end[cell]) =
                forward_interval(origin, direction, bounds, j);
        }
    }
    Ok(intervals)
}

fn validate_layers(layers: &[Layer]) -> Result<(), PhotonError> {
    let mut previous = f64::NEG_INFINITY;
    for layer in layers {
        let [top, bottom] = layer.faces;
        if !top.is_finite() || !bottom.is_finite() || top < previous || bottom <= top {
            return Err(PhotonError::Value(
                "layers must be finite, ordered and non-overlapping with top < bottom",
            ));
        }
        previous = bottom;
        if layer.densities.iter().any(|&x| !x.is_finite() || x < 0.0) {
            return Err(PhotonError::Value(
                "number densities must be finite and non-negative",
            ));
        }
    }
    Ok(())
}

fn validate_dimensions(
    width: Option<f64>,
    height: Option<f64>,
) -> Result<Option<[f64; 2]>, PhotonError> {
    match (width, height) {
        (None, None) => Ok(None),
        (Some(w), Some(h)) if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 => {
            Ok(Some([w, h]))
        }
        (Some(_), Some(_)) => Err(PhotonError::Value(
            "width and height must be finite and strictly positive in Ang",
        )),
        _ => Err(PhotonError::Value(
            "width and height must both be specified in Ang",
        )),
    }
}

/// `photon_navigation._layer_intervals` on already validated data.
pub fn layer_intervals(
    rays: &Rays<'_>,
    layers: &[Layer],
    footprint: Option<[f64; 2]>,
) -> Result<Intervals, PhotonError> {
    let lower: Vec<_> = layers.iter().map(|layer| layer.faces[0]).collect();
    let upper: Vec<_> = layers.iter().map(|layer| layer.faces[1]).collect();
    let [width, height] = footprint.unwrap_or([0.0, 0.0]);
    let bounds = [
        AxisBounds {
            axis: 2,
            lower: &lower,
            upper: &upper,
        },
        AxisBounds {
            axis: 0,
            lower: &[-width / 2.0],
            upper: &[width / 2.0],
        },
        AxisBounds {
            axis: 1,
            lower: &[-height / 2.0],
            upper: &[height / 2.0],
        },
    ];
    let used = if footprint.is_some() { 3 } else { 1 };
    clip_axes(rays, &bounds[..used], layers.len())
}

/// `photon_navigation.ray_layer_intervals` with the ray, layer and size checks.
///
/// Validation: photon-channel-first-interaction
pub fn ray_layer_intervals(
    rays: &Rays<'_>,
    layers: &[Layer],
    width: Option<f64>,
    height: Option<f64>,
) -> Result<Intervals, PhotonError> {
    rays.validate()?;
    validate_layers(layers)?;
    layer_intervals(rays, layers, validate_dimensions(width, height)?)
}

// The multi-row DGEMM adds its accumulator to a zero output.
fn local_components(vector: [f64; 3], axes: &[[f64; 3]; 3], singleton: bool) -> [f64; 3] {
    let site = if singleton {
        Site::BlasGemv
    } else {
        Site::BlasGemm
    };
    axes.map(|axis| {
        let first = fma(site, vector[0], axis[0], 0.0);
        let second = fma(site, vector[1], axis[1], first);
        let third = fma(site, vector[2], axis[2], second);
        if singleton { third } else { third + 0.0 }
    })
}

/// `photon_navigation._box_intervals` on already validated data.
pub fn box_intervals(rays: &Rays<'_>, boxes: &[PhotonBox]) -> Result<Intervals, PhotonError> {
    let mut intervals = Intervals::zeros(rays.origins.len(), boxes.len())?;
    let singleton = rays.origins.len() == 1;
    for (j, b) in boxes.iter().enumerate() {
        let [x, y, z] = b.half;
        let bounds = [
            AxisBounds {
                axis: 0,
                lower: &[-x],
                upper: &[x],
            },
            AxisBounds {
                axis: 1,
                lower: &[-y],
                upper: &[y],
            },
            AxisBounds {
                axis: 2,
                lower: &[-z],
                upper: &[z],
            },
        ];
        for (row, (&o, &d)) in rays.origins.iter().zip(rays.directions).enumerate() {
            let offset = [o[0] - b.center[0], o[1] - b.center[1], o[2] - b.center[2]];
            let local_o = local_components(offset, &b.axes, singleton);
            let local_d = local_components(d, &b.axes, singleton);
            let cell = row * boxes.len() + j;
            (intervals.start[cell], intervals.end[cell]) =
                forward_interval(local_o, local_d, &bounds, 0);
        }
    }
    Ok(intervals)
}

/// `photon_navigation.ray_box_intervals`, including ray validation.
/// Boxes are already validated by the Python `PhotonBox` constructor.
///
/// Validation: photon-scene-navigation
pub fn ray_box_intervals(rays: &Rays<'_>, boxes: &[PhotonBox]) -> Result<Intervals, PhotonError> {
    rays.validate()?;
    box_intervals(rays, boxes)
}

fn numpy_order(a: f64, b: f64) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) => order,
        None => a.is_nan().cmp(&b.is_nan()), // NumPy sorts NaNs last.
    }
}

/// `photon_navigation._collision_distances`: stable interval order and strict
/// optical-depth comparison. Returns distances and original region indices.
pub fn collision_distances(
    intervals: &Intervals,
    mu: &[f64],
    optical_depth: &[f64],
) -> Result<(Vec<f64>, Vec<i64>), PhotonError> {
    if mu.len() != intervals.start.len() || optical_depth.len() != intervals.rows {
        return Err(BAD_SHAPE);
    }
    if intervals.columns == 0 {
        return Err(PhotonError::Value(
            "attempt to get argmax of an empty sequence",
        ));
    }
    let mut distances = vec![f64::INFINITY; intervals.rows];
    let mut layers = vec![-1; intervals.rows];
    let mut order = Vec::new();
    for (row, &tau) in optical_depth.iter().enumerate() {
        let base = row * intervals.columns;
        order.clear();
        order.extend(0..intervals.columns);
        order.sort_by(|&a, &b| numpy_order(intervals.start[base + a], intervals.start[base + b]));
        let mut cumulative = 0.0;
        for &region in &order {
            let i = base + region;
            let (start, end, rate) = (intervals.start[i], intervals.end[i], mu[i]);
            let depth = if end > start && rate > 0.0 {
                rate * (end - start)
            } else {
                0.0
            };
            let before = cumulative;
            cumulative += depth;
            // argmax on the boolean mask chooses the first True.
            if cumulative > tau && depth > 0.0 {
                distances[row] = start + (tau - before) / rate;
                layers[row] = region as i64;
                break;
            }
        }
    }
    Ok((distances, layers))
}

/// A row-major rate matrix produced by `photon_navigation._coefficients`.
pub struct Coefficients<'a> {
    /// Number of rays.
    pub rows: usize,
    /// Number of element-major, channel-minor columns.
    pub columns: usize,
    /// Macroscopic rates in inverse Angstroms.
    pub values: &'a [f64],
}

/// Columns of the dictionary from `photon_navigation._interval_first_interactions`.
pub struct FirstInteractions {
    /// `distance_ang`: first material collision or positive infinity.
    pub distance: Vec<f64>,
    /// `layer`: region index, or -1 for escape.
    pub layer: Vec<i64>,
    /// `channel`: EPDL channel index, or -1 for escape.
    pub channel: Vec<i64>,
    /// `element`: index in the selected region's composition, or -1 for escape.
    pub element: Vec<i64>,
}

// np.sum on the contiguous (fast) axis uses eight interleaved accumulators
// in blocks up to 128 elements, with a split aligned to a multiple of eight.
fn pairwise_sum(row: &[f64]) -> f64 {
    match row.len() {
        0..=7 => row.iter().fold(-0.0, |sum, value| sum + value),
        8..=128 => {
            let (blocks, tail) = row.as_chunks::<8>();
            let mut sums = blocks[0];
            for block in &blocks[1..] {
                for (sum, value) in sums.iter_mut().zip(block) {
                    *sum += value;
                }
            }
            let [a, b, c, d, e, f, g, h] = sums;
            let subtotal = ((a + b) + (c + d)) + ((e + f) + (g + h));
            tail.iter().fold(subtotal, |sum, value| sum + value)
        }
        n => {
            let split = (n / 2) & !7;
            pairwise_sum(&row[..split]) + pairwise_sum(&row[split..])
        }
    }
}

fn rate_row<'a>(region: &Coefficients<'a>, row: usize) -> &'a [f64] {
    let start = row * region.columns;
    &region.values[start..start + region.columns]
}

/// `photon_navigation._interval_first_interactions` with Python-built EPDL rates.
///
/// Validation: photon-scene-navigation
pub fn interval_first_interactions(
    intervals: &Intervals,
    coefficients: &[Coefficients<'_>],
    energies: &[f64],
    uniforms: &[[f64; 2]],
) -> Result<FirstInteractions, PhotonError> {
    let n = energies.len();
    if uniforms.len() != n || intervals.rows != n || intervals.columns != coefficients.len() {
        return Err(BAD_SHAPE);
    }
    let mut channel = vec![-1; n];
    let mut element = vec![-1; n];
    if n == 0 || coefficients.is_empty() {
        return Ok(FirstInteractions {
            distance: vec![f64::INFINITY; n],
            layer: vec![-1; n],
            channel,
            element,
        });
    }
    for rates in coefficients {
        if rates.rows != n
            || n.checked_mul(rates.columns) != Some(rates.values.len())
            || rates.columns % CHANNELS != 0
        {
            return Err(BAD_SHAPE);
        }
        if rates.values.iter().any(|&x| !x.is_finite() || x < 0.0) {
            return Err(PhotonError::Value(
                "photon cross sections must be finite and non-negative",
            ));
        }
    }
    let mut mu = Vec::with_capacity(intervals.start.len());
    for row in 0..n {
        for region in coefficients {
            let total = 0.0 + pairwise_sum(rate_row(region, row));
            if !total.is_finite() {
                return Err(PhotonError::Value("total photon rates must be finite"));
            }
            mu.push(total);
        }
    }
    // np.log1p on this NumPy/arm64 build matches the scalar libm operation.
    let optical_depth: Vec<_> = uniforms.iter().map(|u| -(-u[0]).ln_1p()).collect();
    let (distance, layer) = collision_distances(intervals, &mu, &optical_depth)?;
    let mut cumulative = Vec::new();
    for (row, &region) in layer.iter().enumerate() {
        if region < 0 {
            continue;
        }
        let rates = rate_row(&coefficients[region as usize], row);
        cumulative.clear();
        cumulative.extend(rates.iter().copied());
        for i in 1..cumulative.len() {
            cumulative[i] += cumulative[i - 1];
        }
        let total = *cumulative
            .last()
            .ok_or(PhotonError::Index("empty photon rates"))?;
        let threshold = minimum(uniforms[row][1] * total, nextafter_zero(total));
        let selected = cumulative.iter().filter(|&&x| x <= threshold).count();
        channel[row] = (selected % CHANNELS) as i64;
        element[row] = (selected / CHANNELS) as i64;
    }
    Ok(FirstInteractions {
        distance,
        layer,
        channel,
        element,
    })
}

/// Arguments shared by `photon_first_interactions` and `scene_first_interactions`.
pub struct Flights<'a> {
    /// Sample-frame origins and directions.
    pub rays: Rays<'a>,
    /// EPDL-domain photon energies in eV.
    pub energies: &'a [f64],
    /// Optical depth and channel uniforms, in that order.
    pub uniforms: &'a [[f64; 2]],
}

impl Flights<'_> {
    fn validate(&self) -> Result<(), PhotonError> {
        self.rays.validate()?;
        let n = self.rays.origins.len();
        if self.energies.len() != n || self.uniforms.len() != n {
            return Err(PhotonError::Value(
                "energies must have shape (N,) and uniforms (N, 2)",
            ));
        }
        if self
            .energies
            .iter()
            .any(|e| !(EPDL_E_MIN_EV..=EPDL_E_MAX_EV).contains(e))
        {
            return Err(PhotonError::Value(
                "photon energy is outside the EPDL2025 attenuation domain",
            ));
        }
        if self
            .uniforms
            .iter()
            .flatten()
            .any(|u| !(0.0..1.0).contains(u))
        {
            return Err(PhotonError::Value("uniforms must be finite and in [0, 1)"));
        }
        Ok(())
    }
}

/// `photon_navigation.photon_first_interactions` for a stack or prism.
///
/// Validation: photon-channel-first-interaction
pub fn photon_first_interactions(
    flights: &Flights<'_>,
    layers: &[Layer],
    coefficients: &[Coefficients<'_>],
    width: Option<f64>,
    height: Option<f64>,
) -> Result<FirstInteractions, PhotonError> {
    scene_first_interactions(flights, layers, &[], coefficients, width, height)
}

/// `photon_navigation.scene_first_interactions` through layers followed by boxes.
///
/// Validation: photon-scene-navigation
pub fn scene_first_interactions(
    flights: &Flights<'_>,
    layers: &[Layer],
    boxes: &[PhotonBox],
    coefficients: &[Coefficients<'_>],
    width: Option<f64>,
    height: Option<f64>,
) -> Result<FirstInteractions, PhotonError> {
    flights.validate()?;
    validate_layers(layers)?;
    let footprint = validate_dimensions(width, height)?;
    let layer_intervals = layer_intervals(&flights.rays, layers, footprint)?;
    let intervals = if boxes.is_empty() {
        layer_intervals
    } else {
        let box_intervals = box_intervals(&flights.rays, boxes)?;
        let mut joined = Intervals::zeros(layer_intervals.rows, layers.len() + boxes.len())?;
        for row in 0..joined.rows {
            let layer_start = row * layers.len();
            let box_start = row * boxes.len();
            let output_start = row * joined.columns;
            for (output, left, right) in [
                (
                    &mut joined.start,
                    &layer_intervals.start,
                    &box_intervals.start,
                ),
                (&mut joined.end, &layer_intervals.end, &box_intervals.end),
            ] {
                let (dst_layers, dst_boxes) =
                    output[output_start..output_start + joined.columns].split_at_mut(layers.len());
                dst_layers.copy_from_slice(&left[layer_start..layer_start + layers.len()]);
                dst_boxes.copy_from_slice(&right[box_start..box_start + boxes.len()]);
            }
        }
        joined
    };
    interval_first_interactions(&intervals, coefficients, flights.energies, flights.uniforms)
}
