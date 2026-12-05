//! Python tuple adapters for the exact Numba transport core, grooved or not.

use std::ops::Range;

use numpy::{Element, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{
    PyIndexError, PyMemoryError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyTuple};
use pyrite_rng::{generator::Generator, pcg64::Pcg64};
use pyrite_transport::radiative::PackedShapes;
use pyrite_transport::scattering::ElsepaAngles;
use pyrite_transport::straggling::ElementTable;
use pyrite_transport::transport_core::{
    self, Control, CoreAxes, CoreError, Counts, ElasticTables, Geometry, Groove, Inelastic, Layer,
    Lut, Materials, Mixed, PerElectronOutput, Radiative, Sbethe, Schedule, Segments, Split, State,
    Straggling,
};

type Tuple<'py> = Bound<'py, PyTuple>;
type CoreCounts = (usize, usize, usize, usize, usize, usize);
type GroovedCounts = (usize, usize, usize, usize, usize, usize, usize);

fn value_error(name: &str, message: &str) -> PyErr {
    PyValueError::new_err(format!("{name} {message}"))
}

fn core_error(error: CoreError) -> PyErr {
    match error {
        CoreError::Index(name) => PyIndexError::new_err(format!("{name} index out of bounds")),
        CoreError::Allocation(error) => PyMemoryError::new_err(error.to_string()),
        CoreError::ThreadPool(error) => PyRuntimeError::new_err(error.to_string()),
        CoreError::ZeroDivision => PyZeroDivisionError::new_err("division by zero"),
        CoreError::SegmentBufferExhausted => PyRuntimeError::new_err("segment buffer exhausted"),
        CoreError::GrooveSurfaceEventLimit => {
            PyRuntimeError::new_err("grooved surface event limit exhausted")
        }
        CoreError::GrooveZeroLengthSurfaceEvents => {
            PyRuntimeError::new_err("repeated zero-length grooved surface events")
        }
        CoreError::UnsupportedAxes(message) => PyNotImplementedError::new_err(message),
        CoreError::InvalidTable(message) => PyValueError::new_err(message),
        CoreError::Radiative(error) => PyValueError::new_err(error.message()),
    }
}

fn check_tuple(tuple: &Tuple<'_>, name: &str, len: usize) -> PyResult<()> {
    if tuple.len() != len {
        return Err(value_error(name, &format!("must contain {len} entries")));
    }
    Ok(())
}

fn array<'py, T: Element>(
    value: &Bound<'py, PyAny>,
    name: &str,
    shape: &[Option<usize>],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let array = value.cast::<PyArrayDyn<T>>().map_err(|_| {
        value_error(
            name,
            &format!(
                "must be a NumPy array of dtype {}",
                T::get_dtype(value.py())
            ),
        )
    })?;
    if array.dtype().is_native_byteorder() == Some(false) {
        return Err(value_error(name, "must use native byte order"));
    }
    if !array.is_c_contiguous() {
        return Err(value_error(name, "must be C-contiguous"));
    }
    if array.ndim() != shape.len()
        || shape
            .iter()
            .zip(array.shape())
            .any(|(expected, &actual)| expected.is_some_and(|expected| expected != actual))
    {
        return Err(value_error(
            name,
            &format!("has invalid shape {:?}", array.shape()),
        ));
    }
    Ok(array.clone())
}

fn copy_array<T: Element + Copy>(array: &Bound<'_, PyArrayDyn<T>>, name: &str) -> PyResult<Vec<T>> {
    let borrow = array
        .try_readonly()
        .map_err(|_| value_error(name, "could not be borrowed"))?;
    Ok(borrow
        .as_slice()
        .map_err(|_| value_error(name, "must be C-contiguous"))?
        .to_vec())
}

fn input<T: Element + Copy>(
    tuple: &Tuple<'_>,
    index: usize,
    name: &str,
    shape: &[Option<usize>],
) -> PyResult<Vec<T>> {
    copy_array(&array(&tuple.get_item(index)?, name, shape)?, name)
}

struct Output<'py, T: Element> {
    array: Bound<'py, PyArrayDyn<T>>,
    values: Vec<T>,
    name: &'static str,
}

impl<'py, T: Element + Copy> Output<'py, T> {
    fn new(
        tuple: &Tuple<'py>,
        index: usize,
        name: &'static str,
        shape: &[Option<usize>],
    ) -> PyResult<Self> {
        Self::read(tuple, index, name, shape, true)
    }

    fn read(
        tuple: &Tuple<'py>,
        index: usize,
        name: &'static str,
        shape: &[Option<usize>],
        writable: bool,
    ) -> PyResult<Self> {
        let array = array(&tuple.get_item(index)?, name, shape)?;
        let values = copy_array(&array, name)?;
        if writable {
            array
                .try_readwrite()
                .map_err(|_| value_error(name, "must be writable"))?;
        }
        Ok(Self {
            array,
            values,
            name,
        })
    }

    fn write(&self) -> PyResult<()> {
        write_array(&self.array, &self.values, self.name)
    }

    fn restore(&mut self) -> PyResult<()> {
        self.values = copy_array(&self.array, self.name)?;
        Ok(())
    }
}

fn write_array<T: Element + Copy>(
    array: &Bound<'_, PyArrayDyn<T>>,
    values: &[T],
    name: &str,
) -> PyResult<()> {
    let mut borrow = array
        .try_readwrite()
        .map_err(|_| value_error(name, "must be writable"))?;
    let dest = borrow
        .as_slice_mut()
        .map_err(|_| value_error(name, "must be C-contiguous"))?;
    if dest.len() != values.len() {
        return Err(value_error(name, "changed size during transport"));
    }
    dest.copy_from_slice(values);
    Ok(())
}

struct Triples<'py> {
    array: Bound<'py, PyArrayDyn<f64>>,
    rows: Vec<[f64; 3]>,
    name: &'static str,
}

impl<'py> Triples<'py> {
    fn new(
        tuple: &Tuple<'py>,
        index: usize,
        name: &'static str,
        n: Option<usize>,
    ) -> PyResult<Self> {
        let Output {
            array,
            values,
            name,
        } = Output::new(tuple, index, name, &[n, Some(3)])?;
        let rows = values.as_chunks::<3>().0.to_vec();
        Ok(Self { array, rows, name })
    }

    fn write(&self) -> PyResult<()> {
        write_array(&self.array, self.rows.as_flattened(), self.name)
    }

    fn restore(&mut self) -> PyResult<()> {
        self.rows = copy_array(&self.array, self.name)?
            .as_chunks::<3>()
            .0
            .to_vec();
        Ok(())
    }
}

struct CoreState<'py> {
    alive: Output<'py, bool>,
    clock: Output<'py, f64>,
    pos: Triples<'py>,
    dirs: Triples<'py>,
    energy: Output<'py, f64>,
    cutoff: Vec<f64>,
}

impl<'py> CoreState<'py> {
    fn new(tuple: &Tuple<'py>, ne: Option<usize>) -> PyResult<Self> {
        check_tuple(tuple, "state", 6)?;
        let alive = Output::read(tuple, 0, "alive", &[ne], ne.is_some())?;
        let n = Some(alive.values.len());
        Ok(Self {
            alive,
            clock: Output::new(tuple, 1, "clock", &[n])?,
            pos: Triples::new(tuple, 2, "pos", n)?,
            dirs: Triples::new(tuple, 3, "dirs", n)?,
            energy: Output::new(tuple, 4, "E_keV", &[n])?,
            cutoff: input(tuple, 5, "E_cut_by_electrons", &[n])?,
        })
    }

    fn slices(&mut self) -> State<'_> {
        State {
            alive: &mut self.alive.values,
            clock: &mut self.clock.values,
            pos: &mut self.pos.rows,
            dirs: &mut self.dirs.rows,
            energy: &mut self.energy.values,
            cutoff: &self.cutoff,
        }
    }

    fn restore(&mut self) -> PyResult<()> {
        self.pos.restore()?;
        self.dirs.restore()?;
        self.energy.restore()?;
        self.clock.restore()
    }

    fn write(&self, lockstep: bool) -> PyResult<()> {
        if lockstep {
            self.alive.write()?;
        }
        self.pos.write()?;
        self.dirs.write()?;
        self.energy.write()?;
        self.clock.write()
    }
}

// The core writes every enabled column in each completed row. Zero-filled
// scratch avoids reading reserved NumPy pages. Only completed rows go back.
struct SegmentOutput<'py, T: Element> {
    array: Bound<'py, PyArrayDyn<T>>,
    values: Vec<T>,
    name: &'static str,
    stride: usize,
}

impl<'py, T: Element + Copy + Default> SegmentOutput<'py, T> {
    fn new(
        tuple: &Tuple<'py>,
        index: usize,
        name: &'static str,
        shape: &[Option<usize>],
    ) -> PyResult<Self> {
        Self::read(tuple, index, name, shape, true)
    }

    fn read(
        tuple: &Tuple<'py>,
        index: usize,
        name: &'static str,
        shape: &[Option<usize>],
        writable: bool,
    ) -> PyResult<Self> {
        let array = array(&tuple.get_item(index)?, name, shape)?;
        let values = if writable {
            array
                .try_readwrite()
                .map_err(|_| value_error(name, "must be writable"))?;
            vec![T::default(); array.len()]
        } else {
            Vec::new()
        };
        Ok(Self {
            array,
            values,
            name,
            stride: if shape.len() == 2 { 3 } else { 1 },
        })
    }

    fn write(&self, ranges: &[Range<usize>]) -> PyResult<()> {
        if self.values.is_empty() || ranges.is_empty() {
            return Ok(());
        }
        let mut borrow = self
            .array
            .try_readwrite()
            .map_err(|_| value_error(self.name, "must be writable"))?;
        let dest = borrow
            .as_slice_mut()
            .map_err(|_| value_error(self.name, "must be C-contiguous"))?;
        if dest.len() != self.values.len() {
            return Err(value_error(self.name, "changed size during transport"));
        }
        for range in ranges {
            let slots = range.start * self.stride..range.end * self.stride;
            dest[slots.clone()].copy_from_slice(&self.values[slots]);
        }
        Ok(())
    }
}

struct CoreSegments<'py> {
    dir: SegmentOutput<'py, f64>,
    mid: SegmentOutput<'py, f64>,
    len: SegmentOutput<'py, f64>,
    energy: SegmentOutput<'py, f64>,
    t0: SegmentOutput<'py, f64>,
    id: SegmentOutput<'py, i64>,
    layer: SegmentOutput<'py, i16>,
    energy_end: SegmentOutput<'py, f64>,
    t_end: SegmentOutput<'py, f64>,
    flight: SegmentOutput<'py, i64>,
    substep: SegmentOutput<'py, i64>,
    event: SegmentOutput<'py, i8>,
    hard_w: Option<SegmentOutput<'py, f64>>,
    hard_ch: Option<SegmentOutput<'py, i16>>,
    hard_dir: Option<SegmentOutput<'py, f64>>,
    rad_k: Option<SegmentOutput<'py, f64>>,
    rad_z: Option<SegmentOutput<'py, i16>>,
}

fn end_column<'py, T: Element + Copy + Default>(
    tuple: &Tuple<'py>,
    index: usize,
    name: &'static str,
    n: Option<usize>,
    midpoint: bool,
) -> PyResult<SegmentOutput<'py, T>> {
    let column = SegmentOutput::read(
        tuple,
        index,
        name,
        &[if midpoint { n } else { None }],
        midpoint,
    )?;
    if !midpoint && !column.array.is_empty() && Some(column.array.len()) != n {
        return Err(value_error(name, "must be empty or match seg_dir"));
    }
    Ok(column)
}

impl<'py> CoreSegments<'py> {
    fn new(tuple: &Tuple<'py>, midpoint: bool, inelastic: bool, radiative: bool) -> PyResult<Self> {
        check_tuple(
            tuple,
            "segments",
            12 + if inelastic { 3 } else { 0 } + if radiative { 2 } else { 0 },
        )?;
        let dir = SegmentOutput::new(tuple, 0, "seg_dir", &[None, Some(3)])?;
        let n = Some(dir.values.len() / 3);
        let (hard_w, hard_ch, hard_dir) = if inelastic {
            (
                Some(end_column(tuple, 12, "seg_hard_W", n, midpoint)?),
                Some(end_column(tuple, 13, "seg_hard_ch", n, midpoint)?),
                {
                    let column =
                        SegmentOutput::read(tuple, 14, "seg_hard_dir", &[None, Some(3)], midpoint)?;
                    if !column.array.is_empty() && Some(column.array.len() / 3) != n {
                        return Err(value_error(
                            "seg_hard_dir",
                            "must be empty or match seg_dir",
                        ));
                    }
                    Some(column)
                },
            )
        } else {
            (None, None, None)
        };
        // The radiative columns follow any hard-inelastic ones (segments[12:14]
        // without the shell axis, segments[15:17] with it).
        let rad_base = if inelastic { 15 } else { 12 };
        let (rad_k, rad_z) = if radiative {
            (
                Some(end_column(tuple, rad_base, "seg_rad_k", n, midpoint)?),
                Some(end_column(tuple, rad_base + 1, "seg_rad_Z", n, midpoint)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            dir,
            mid: SegmentOutput::new(tuple, 1, "seg_mid", &[n, Some(3)])?,
            len: SegmentOutput::new(tuple, 2, "seg_len", &[n])?,
            energy: SegmentOutput::new(tuple, 3, "seg_E", &[n])?,
            t0: SegmentOutput::new(tuple, 4, "seg_t0", &[n])?,
            id: SegmentOutput::new(tuple, 5, "seg_id", &[n])?,
            layer: SegmentOutput::new(tuple, 6, "seg_lay", &[n])?,
            energy_end: end_column(tuple, 7, "seg_E_end", n, midpoint)?,
            t_end: end_column(tuple, 8, "seg_t_end", n, midpoint)?,
            flight: end_column(tuple, 9, "seg_flight", n, midpoint)?,
            substep: end_column(tuple, 10, "seg_substep", n, midpoint)?,
            event: end_column(tuple, 11, "seg_event", n, midpoint)?,
            hard_w,
            hard_ch,
            hard_dir,
            rad_k,
            rad_z,
        })
    }

    fn slices(&mut self) -> Segments<'_> {
        let secondaries = self.hard_dir.as_ref().is_some_and(|o| !o.array.is_empty());
        Segments {
            dir: self.dir.values.as_chunks_mut::<3>().0,
            mid: self.mid.values.as_chunks_mut::<3>().0,
            len: &mut self.len.values,
            energy: &mut self.energy.values,
            t0: &mut self.t0.values,
            id: &mut self.id.values,
            layer: &mut self.layer.values,
            energy_end: &mut self.energy_end.values,
            t_end: &mut self.t_end.values,
            flight: &mut self.flight.values,
            substep: &mut self.substep.values,
            event: &mut self.event.values,
            hard_w: self.hard_w.as_mut().map_or(&mut [], |o| &mut o.values),
            hard_ch: self.hard_ch.as_mut().map_or(&mut [], |o| &mut o.values),
            hard_dir: self
                .hard_dir
                .as_mut()
                .map_or(&mut [], |o| o.values.as_chunks_mut::<3>().0),
            secondaries,
            rad_k: self.rad_k.as_mut().map_or(&mut [], |o| &mut o.values),
            rad_z: self.rad_z.as_mut().map_or(&mut [], |o| &mut o.values),
        }
    }

    fn write(&self, midpoint: bool, ranges: &[Range<usize>]) -> PyResult<()> {
        self.dir.write(ranges)?;
        self.mid.write(ranges)?;
        self.len.write(ranges)?;
        self.energy.write(ranges)?;
        self.t0.write(ranges)?;
        self.id.write(ranges)?;
        self.layer.write(ranges)?;
        if midpoint {
            self.energy_end.write(ranges)?;
            self.t_end.write(ranges)?;
            self.flight.write(ranges)?;
            self.substep.write(ranges)?;
            self.event.write(ranges)?;
            if let Some(hard_w) = &self.hard_w {
                hard_w.write(ranges)?;
            }
            if let Some(hard_ch) = &self.hard_ch {
                hard_ch.write(ranges)?;
            }
            if let Some(hard_dir) = &self.hard_dir {
                hard_dir.write(ranges)?;
            }
            if let Some(rad_k) = &self.rad_k {
                rad_k.write(ranges)?;
            }
            if let Some(rad_z) = &self.rad_z {
                rad_z.write(ranges)?;
            }
        }
        Ok(())
    }
}

struct CoreGeometry {
    bounds: Vec<f64>,
    top: Vec<f64>,
    bottom: Vec<f64>,
    z_total: f64,
    finite: bool,
    width: f64,
    height: f64,
    elements: Vec<i32>,
}

impl CoreGeometry {
    fn new(tuple: &Tuple<'_>) -> PyResult<Self> {
        check_tuple(tuple, "geometry", 9)?;
        let n: usize = tuple.get_item(0)?.extract()?;
        let interior = n
            .checked_sub(1)
            .ok_or_else(|| value_error("n_layers", "must be positive"))?;
        Ok(Self {
            bounds: input(tuple, 1, "internal_bounds", &[Some(interior)])?,
            z_total: tuple.get_item(2)?.extract()?,
            finite: tuple.get_item(3)?.extract()?,
            width: tuple.get_item(4)?.extract()?,
            height: tuple.get_item(5)?.extract()?,
            elements: input(tuple, 6, "L_nel", &[Some(n)])?,
            top: input(tuple, 7, "L_top", &[Some(n)])?,
            bottom: input(tuple, 8, "L_bot", &[Some(n)])?,
        })
    }

    fn slices(&self) -> Geometry<'_> {
        Geometry {
            internal_bounds: &self.bounds,
            top: &self.top,
            bottom: &self.bottom,
            z_total: self.z_total,
            finite_footprint: self.finite,
            width: self.width,
            height: self.height,
            elements: &self.elements,
        }
    }
}

/// Owned `groove` tuple of the grooved specializations: the four profile
/// scalars, the vacuum capacity, and the five vacuum output buffers.
struct CoreGroove<'py> {
    spacing: f64,
    depth: f64,
    sin_tilt: f64,
    cos_tilt: f64,
    max_vac: i64,
    vac_start: Triples<'py>,
    vac_end: Triples<'py>,
    vac_energy: Output<'py, f64>,
    vac_t0: Output<'py, f64>,
    vac_id: Output<'py, i64>,
}

impl<'py> CoreGroove<'py> {
    fn new(tuple: &Tuple<'py>) -> PyResult<Self> {
        check_tuple(tuple, "groove", 10)?;
        let vac_start = Triples::new(tuple, 5, "vac_start", None)?;
        let rows = Some(vac_start.rows.len());
        Ok(Self {
            spacing: tuple.get_item(0)?.extract()?,
            depth: tuple.get_item(1)?.extract()?,
            sin_tilt: tuple.get_item(2)?.extract()?,
            cos_tilt: tuple.get_item(3)?.extract()?,
            max_vac: tuple.get_item(4)?.extract()?,
            vac_end: Triples::new(tuple, 6, "vac_end", rows)?,
            vac_energy: Output::new(tuple, 7, "vac_E", &[rows])?,
            vac_t0: Output::new(tuple, 8, "vac_t0", &[rows])?,
            vac_id: Output::new(tuple, 9, "vac_id", &[rows])?,
            vac_start,
        })
    }

    fn slices(&mut self) -> Groove<'_> {
        Groove {
            spacing: self.spacing,
            depth: self.depth,
            sin_tilt: self.sin_tilt,
            cos_tilt: self.cos_tilt,
            max_vac: self.max_vac,
            vac_start: &mut self.vac_start.rows,
            vac_end: &mut self.vac_end.rows,
            vac_energy: &mut self.vac_energy.values,
            vac_t0: &mut self.vac_t0.values,
            vac_id: &mut self.vac_id.values,
        }
    }

    fn restore(&mut self) -> PyResult<()> {
        self.vac_start.restore()?;
        self.vac_end.restore()?;
        self.vac_energy.restore()?;
        self.vac_t0.restore()?;
        self.vac_id.restore()
    }

    fn write(&self) -> PyResult<()> {
        self.vac_start.write()?;
        self.vac_end.write()?;
        self.vac_energy.write()?;
        self.vac_t0.write()?;
        self.vac_id.write()
    }
}

fn control(tuple: &Tuple<'_>) -> PyResult<Control> {
    check_tuple(tuple, "control", 5)?;
    Ok(Control {
        max_steps: tuple.get_item(0)?.extract()?,
        max_segments: tuple.get_item(1)?.extract()?,
        elastic_model_code: tuple.get_item(2)?.extract()?,
        energy_model_code: tuple.get_item(3)?.extract()?,
        max_de_frac: tuple.get_item(4)?.extract()?,
    })
}

fn matrix_input<T: Element + Copy>(
    tuple: &Tuple<'_>,
    index: usize,
    name: &str,
    rows: Option<usize>,
    cols: Option<usize>,
) -> PyResult<(Vec<T>, usize, usize)> {
    let a = array(&tuple.get_item(index)?, name, &[rows, cols])?;
    Ok((copy_array(&a, name)?, a.shape()[0], a.shape()[1]))
}

/// Read a flat row-major 3-D array `(rows, cols, depth)`.
fn tensor_input<T: Element + Copy>(
    tuple: &Tuple<'_>,
    index: usize,
    name: &str,
    rows: Option<usize>,
    depth: Option<usize>,
) -> PyResult<(Vec<T>, usize, usize)> {
    let a = array(&tuple.get_item(index)?, name, &[rows, None, depth])?;
    let shape = a.shape();
    Ok((copy_array(&a, name)?, shape[0], shape[1]))
}

/// Read a flat row-major array of any rank with per-axis optional shape checks.
fn volume_input<T: Element + Copy>(
    tuple: &Tuple<'_>,
    index: usize,
    name: &str,
    dims: &[Option<usize>],
) -> PyResult<(Vec<T>, Vec<usize>)> {
    let a = array(&tuple.get_item(index)?, name, dims)?;
    Ok((copy_array(&a, name)?, a.shape().to_vec()))
}

const MATERIAL_COLUMNS: [&str; 11] = [
    "L_Js",
    "L_Zs",
    "L_ks",
    "L_coeffs",
    "L_E_cross",
    "L_ncm3",
    "L_sr_rate_numer",
    "L_mott_numer",
    "L_mott_denom1",
    "L_mott_denom2",
    "L_sr_joy_numer",
];

struct CoreMaterials {
    columns: [Vec<f64>; 11],
    ranges: Vec<std::ops::Range<usize>>,
    sbethe_on: bool,
    counts: Vec<i64>,
    width: usize,
    log_energy: Vec<f64>,
    log_stopping: Vec<f64>,
    lut: bool,
}

impl CoreMaterials {
    fn new(tuple: &Tuple<'_>, per_electron: bool, geometry: &CoreGeometry) -> PyResult<Self> {
        check_tuple(tuple, "materials", 15)?;
        let n = geometry.elements.len();
        let mut columns: [Vec<f64>; 11] = std::array::from_fn(|_| Vec::new());
        let mut ranges = Vec::with_capacity(n);
        if per_electron {
            let (z, _, width) = matrix_input(tuple, 1, "L_Zs", Some(n), None)?;
            columns[1] = z;
            for (i, &count) in geometry.elements.iter().enumerate() {
                let count = usize::try_from(count)
                    .ok()
                    .filter(|&v| v <= width)
                    .ok_or_else(|| value_error("L_nel", "contains an invalid element count"))?;
                let first = i * width;
                ranges.push(first..first + count);
            }
            for (i, name) in MATERIAL_COLUMNS.iter().enumerate() {
                if i != 1 {
                    columns[i] = input(tuple, i, name, &[Some(n), Some(width)])?;
                }
            }
        } else {
            let lengths = ragged_column(tuple, 1, n, &[], &mut columns[1])?;
            let mut first = 0;
            for &len in &lengths {
                ranges.push(first..first + len);
                first += len;
            }
            for (i, column) in columns.iter_mut().enumerate() {
                if i != 1 {
                    ragged_column(tuple, i, n, &lengths, column)?;
                }
            }
        }
        Self::finish(tuple, n, columns, ranges, false)
    }

    /// The LUT cores' `materials` tuple: five element columns plus the SBETHE group.
    fn new_lut(tuple: &Tuple<'_>, per_electron: bool, geometry: &CoreGeometry) -> PyResult<Self> {
        check_tuple(tuple, "materials", 9)?;
        let n = geometry.elements.len();
        let mut columns: [Vec<f64>; 11] = std::array::from_fn(|_| Vec::new());
        let mut ranges = Vec::with_capacity(n);
        if per_electron {
            // The padded per-element rows; L_nel bounds every element loop.
            let (z, _, width) = matrix_input(tuple, 1, "L_Zs", Some(n), None)?;
            columns[1] = z;
            for i in 0..n {
                let first = i * width;
                ranges.push(first..first + width);
            }
            for (i, column) in columns.iter_mut().enumerate().take(5) {
                if i != 1 {
                    *column = input(tuple, i, MATERIAL_COLUMNS[i], &[Some(n), Some(width)])?;
                }
            }
        } else {
            let lengths = ragged_column(tuple, 1, n, &[], &mut columns[1])?;
            let mut first = 0;
            for &len in &lengths {
                ranges.push(first..first + len);
                first += len;
            }
            for (i, column) in columns.iter_mut().enumerate().take(5) {
                if i != 1 {
                    ragged_column(tuple, i, n, &lengths, column)?;
                }
            }
        }
        Self::finish(tuple, n, columns, ranges, true)
    }

    fn finish(
        tuple: &Tuple<'_>,
        n: usize,
        columns: [Vec<f64>; 11],
        ranges: Vec<std::ops::Range<usize>>,
        lut: bool,
    ) -> PyResult<Self> {
        let sbethe_index = if lut { 5 } else { 11 };
        let sbethe_on = tuple.get_item(sbethe_index)?.extract()?;
        let counts = input::<i32>(tuple, sbethe_index + 1, "L_sbethe_n", &[Some(n)])?;
        let (log_energy, _, width) =
            matrix_input(tuple, sbethe_index + 2, "L_sbethe_logE", Some(n), None)?;
        let log_stopping = input(
            tuple,
            sbethe_index + 3,
            "L_sbethe_logS",
            &[Some(n), Some(width)],
        )?;
        if counts
            .iter()
            .any(|&count| count < 0 || count as usize > width)
        {
            return Err(value_error("L_sbethe_n", "contains an invalid node count"));
        }
        Ok(Self {
            columns,
            ranges,
            sbethe_on,
            counts: counts.into_iter().map(i64::from).collect(),
            width,
            log_energy,
            log_stopping,
            lut,
        })
    }

    fn layers(&self) -> Vec<Layer<'_>> {
        self.ranges
            .iter()
            .map(|range| {
                let row = |i: usize| &self.columns[i][range.clone()];
                let elements = ElementTable {
                    z: row(1),
                    j_kev: row(0),
                    k: row(2),
                    coeff: row(3),
                    e_cross_kev: row(4),
                };
                if self.lut {
                    // The LUT cores read no per-element rate columns.
                    Layer {
                        elements,
                        sr_rate_numer: &[],
                        mott_numer: &[],
                        mott_denom1: &[],
                        mott_denom2: &[],
                        sr_joy_numer: &[],
                    }
                } else {
                    Layer {
                        elements,
                        sr_rate_numer: row(6),
                        mott_numer: row(7),
                        mott_denom1: row(8),
                        mott_denom2: row(9),
                        sr_joy_numer: row(10),
                    }
                }
            })
            .collect()
    }

    fn sbethe(&self) -> Option<Sbethe<'_>> {
        self.sbethe_on.then_some(Sbethe {
            counts: &self.counts,
            width: self.width,
            log_energy: &self.log_energy,
            log_stopping: &self.log_stopping,
        })
    }
}

fn ragged_column(
    tuple: &Tuple<'_>,
    index: usize,
    n: usize,
    widths: &[usize],
    values: &mut Vec<f64>,
) -> PyResult<Vec<usize>> {
    let name = MATERIAL_COLUMNS[index];
    let column = tuple.get_item(index)?;
    if column.len().ok() != Some(n) {
        return Err(value_error(name, "must have one array per layer"));
    }
    let mut lengths = Vec::with_capacity(n);
    for (row, value) in column.try_iter()?.enumerate() {
        let row_name = format!("{name}[{row}]");
        let array = array::<f64>(&value?, &row_name, &[widths.get(row).copied()])?;
        let copy = copy_array(&array, &row_name)?;
        lengths.push(copy.len());
        values.extend(copy);
    }
    if lengths.len() != n {
        return Err(value_error(name, "must have one array per layer"));
    }
    Ok(lengths)
}

struct CoreElastic {
    mott_has: Vec<bool>,
    mott_start: Vec<i64>,
    mott_len: Vec<i64>,
    mott_width: usize,
    mott_log_energy: Vec<f64>,
    mott_log_alpha: Vec<f64>,
    elsepa_start: Vec<i64>,
    elsepa_len: Vec<i64>,
    elsepa_width: usize,
    elsepa_log_energy: Vec<f64>,
    elsepa_log_rate: Vec<f64>,
    cdf: Vec<f64>,
    pdf: Vec<f64>,
    mu: Vec<f64>,
    guide: Vec<i32>,
    guide_width: usize,
}

impl CoreElastic {
    fn new(tuple: &Tuple<'_>, materials: &CoreMaterials, elastic_model: i64) -> PyResult<Self> {
        check_tuple(tuple, "mott", 14)?;
        let n = Some(materials.ranges.len());
        let width = materials.ranges.iter().map(std::ops::Range::len).max();
        let (mott_has, _, mott_width) = matrix_input(tuple, 0, "mott_has_table", n, width)?;
        let mott_shape = &[n, Some(mott_width)];
        let mott_log_energy = input::<f64>(tuple, 3, "mott_logE_flat", &[None])?;
        let elsepa_shape = if elastic_model == 2 {
            (n, width)
        } else {
            (None, None)
        };
        let (_, elsepa_rows, elsepa_width) =
            matrix_input::<bool>(tuple, 5, "el_has", elsepa_shape.0, elsepa_shape.1)?;
        let elsepa_shape = &[Some(elsepa_rows), Some(elsepa_width)];
        let elsepa_log_energy = input::<f64>(tuple, 8, "el_logE", &[None])?;
        let energy_n = Some(elsepa_log_energy.len());
        let mu = input::<f64>(tuple, 12, "el_mu", &[None])?;
        let angular_shape = &[energy_n, Some(mu.len())];
        let (guide, _, guide_width) = matrix_input(tuple, 13, "el_guide", energy_n, None)?;
        Ok(Self {
            mott_has,
            mott_width,
            mott_start: input(tuple, 1, "mott_start", mott_shape)?,
            mott_len: input(tuple, 2, "mott_len", mott_shape)?,
            mott_log_alpha: input(tuple, 4, "mott_logA_flat", &[Some(mott_log_energy.len())])?,
            mott_log_energy,
            elsepa_start: input(tuple, 6, "el_start", elsepa_shape)?,
            elsepa_len: input(tuple, 7, "el_len", elsepa_shape)?,
            elsepa_width,
            elsepa_log_energy,
            elsepa_log_rate: input(tuple, 9, "el_log_rate", &[energy_n])?,
            cdf: input(tuple, 10, "el_cdf", angular_shape)?,
            pdf: input(tuple, 11, "el_pdf", angular_shape)?,
            mu,
            guide,
            guide_width,
        })
    }

    fn slices(&self) -> ElasticTables<'_> {
        ElasticTables {
            mott_has: &self.mott_has,
            mott_start: &self.mott_start,
            mott_len: &self.mott_len,
            mott_width: self.mott_width,
            mott_log_energy: &self.mott_log_energy,
            mott_log_alpha: &self.mott_log_alpha,
            elsepa_start: &self.elsepa_start,
            elsepa_len: &self.elsepa_len,
            elsepa_width: self.elsepa_width,
            elsepa_log_energy: &self.elsepa_log_energy,
            elsepa_log_rate: &self.elsepa_log_rate,
            elsepa_angles: ElsepaAngles {
                cdf: &self.cdf,
                pdf: &self.pdf,
                mu: &self.mu,
                guide: &self.guide,
                guide_width: self.guide_width,
            },
        }
    }

    /// Empty elastic tables for the LUT cores, which read no `mott` tuple.
    fn empty() -> Self {
        Self {
            mott_has: Vec::new(),
            mott_start: Vec::new(),
            mott_len: Vec::new(),
            mott_width: 0,
            mott_log_energy: Vec::new(),
            mott_log_alpha: Vec::new(),
            elsepa_start: Vec::new(),
            elsepa_len: Vec::new(),
            elsepa_width: 0,
            elsepa_log_energy: Vec::new(),
            elsepa_log_rate: Vec::new(),
            cdf: Vec::new(),
            pdf: Vec::new(),
            mu: Vec::new(),
            guide: Vec::new(),
            guide_width: 0,
        }
    }
}

/// Borrowed `lut_args` tuple of the LUT specializations.
struct CoreLut {
    log_e_min: f64,
    inv_dlog_e: f64,
    n_energy: i64,
    total_rate: Vec<f64>,
    d_eds: Vec<f64>,
    inv_beta: Vec<f64>,
    cdf: Vec<f64>,
    alpha: Vec<f64>,
    max_el: usize,
}

impl CoreLut {
    fn new(tuple: &Tuple<'_>, layers: usize) -> PyResult<Self> {
        check_tuple(tuple, "lut_args", 8)?;
        let log_e_min: f64 = tuple.get_item(0)?.extract()?;
        let inv_dlog_e: f64 = tuple.get_item(1)?.extract()?;
        let n_energy: i64 = tuple.get_item(2)?.extract()?;
        let nodes = usize::try_from(n_energy)
            .map_err(|_| value_error("lut_n_energy", "must be a positive node count"))?;
        let (total_rate, rows, cols) =
            matrix_input(tuple, 3, "lut_total_rate", Some(layers), None)?;
        if rows != layers || cols != nodes {
            return Err(value_error("lut_total_rate", "has an invalid shape"));
        }
        let (d_eds, rows, cols) = matrix_input(tuple, 4, "lut_dEds", Some(layers), None)?;
        if rows != layers || cols != nodes {
            return Err(value_error("lut_dEds", "has an invalid shape"));
        }
        let inv_beta = input(tuple, 5, "lut_inv_beta", &[Some(nodes)])?;
        let (cdf, _, max_el) = tensor_input(tuple, 6, "lut_cdf", Some(layers), Some(nodes))?;
        let (alpha, _, alpha_el) = tensor_input(tuple, 7, "lut_alpha", Some(layers), Some(nodes))?;
        if alpha_el != max_el {
            return Err(value_error("lut_alpha", "has an invalid shape"));
        }
        Ok(Self {
            log_e_min,
            inv_dlog_e,
            n_energy,
            total_rate,
            d_eds,
            inv_beta,
            cdf,
            alpha,
            max_el,
        })
    }

    fn slices(&self) -> Lut<'_> {
        Lut {
            log_e_min: self.log_e_min,
            inv_dlog_e: self.inv_dlog_e,
            n_energy: self.n_energy,
            total_rate: &self.total_rate,
            d_eds: &self.d_eds,
            inv_beta: &self.inv_beta,
            cdf: &self.cdf,
            alpha: &self.alpha,
            max_el: self.max_el,
        }
    }
}

/// Borrowed `inelastic_args` tuple of the shell soft/hard axis.
struct CoreInelastic {
    keys: Vec<u64>,
    cutoff_ev: f64,
    n_grid: Vec<i64>,
    log_e: Vec<f64>,
    rate: Vec<f64>,
    omega2: Vec<f64>,
    grid_width: usize,
    n_channels: Vec<i64>,
    channel_rate: Vec<f64>,
    channel_u: Vec<f64>,
    channel_w: Vec<f64>,
    channel_branch: Vec<i64>,
    channel_code: Vec<i64>,
    max_ch: usize,
}

impl CoreInelastic {
    fn new(tuple: &Tuple<'_>, ne: usize, layers: usize) -> PyResult<Self> {
        check_tuple(tuple, "inelastic_args", 12)?;
        let keys = input::<u64>(tuple, 0, "il_keys", &[Some(ne)])?;
        let cutoff_ev: f64 = tuple.get_item(1)?.extract()?;
        let n_grid: Vec<i64> = input::<i32>(tuple, 2, "il_n", &[Some(layers)])?
            .into_iter()
            .map(i64::from)
            .collect();
        let (log_e, _, grid_width) = matrix_input(tuple, 3, "il_logE", Some(layers), None)?;
        let rate = input(tuple, 4, "il_rate", &[Some(layers), Some(grid_width)])?;
        let omega2 = input(tuple, 5, "il_omega2", &[Some(layers), Some(grid_width)])?;
        let n_channels: Vec<i64> = input::<i32>(tuple, 6, "il_nch", &[Some(layers)])?
            .into_iter()
            .map(i64::from)
            .collect();
        let (channel_rate, _, max_ch) =
            tensor_input(tuple, 7, "il_ch_rate", Some(layers), Some(grid_width))?;
        let channel_u = input(tuple, 8, "il_ch_U", &[Some(layers), Some(max_ch)])?;
        let channel_w = input(tuple, 9, "il_ch_W", &[Some(layers), Some(max_ch)])?;
        let channel_branch =
            input::<i64>(tuple, 10, "il_ch_branch", &[Some(layers), Some(max_ch)])?;
        let channel_code: Vec<i64> =
            input::<i16>(tuple, 11, "il_ch_code", &[Some(layers), Some(max_ch)])?
                .into_iter()
                .map(i64::from)
                .collect();
        Ok(Self {
            keys,
            cutoff_ev,
            n_grid,
            log_e,
            rate,
            omega2,
            grid_width,
            n_channels,
            channel_rate,
            channel_u,
            channel_w,
            channel_branch,
            channel_code,
            max_ch,
        })
    }

    fn slices(&self) -> Inelastic<'_> {
        Inelastic {
            keys: &self.keys,
            cutoff_ev: self.cutoff_ev,
            n_grid: &self.n_grid,
            log_e: &self.log_e,
            rate: &self.rate,
            omega2: &self.omega2,
            grid_width: self.grid_width,
            n_channels: &self.n_channels,
            channel_rate: &self.channel_rate,
            channel_u: &self.channel_u,
            channel_w: &self.channel_w,
            channel_branch: &self.channel_branch,
            channel_code: &self.channel_code,
            max_ch: self.max_ch,
        }
    }
}

/// Owned `radiative_args` tuple of the coupled radiative axis
/// (`hard_radiative.radiative_core_args`): stream keys, cutoff, then the flat
/// packed layer tables and the plasma/moment buffer.
struct CoreRadiative {
    keys: Vec<u64>,
    cutoff_ev: f64,
    n_elements: Vec<i32>,
    n_elements_wide: Vec<i64>,
    n_incident: Vec<i32>,
    atomic_number: Vec<i32>,
    density: Vec<f64>,
    incident: Vec<f64>,
    nominal: Vec<f64>,
    top: Vec<f64>,
    sdcs: Vec<f64>,
    plasma: Vec<f64>,
    shapes: PackedShapes,
    n_layers: usize,
    table: bool,
}

impl CoreRadiative {
    fn new(tuple: &Tuple<'_>, ne: usize, layers: usize) -> PyResult<Self> {
        check_tuple(tuple, "radiative_args", 11)?;
        if layers == 0 {
            return Err(value_error("radiative_args", "needs at least one layer"));
        }
        let keys = input::<u64>(tuple, 0, "rad_keys", &[Some(ne)])?;
        let cutoff_ev: f64 = tuple.get_item(1)?.extract()?;
        let n_elements = input::<i32>(tuple, 2, "rad_nel", &[Some(layers)])?;
        let (n_incident, nt_shape) =
            volume_input::<i32>(tuple, 3, "rad_nT", &[Some(layers), None])?;
        let max_elements = *nt_shape
            .get(1)
            .ok_or_else(|| value_error("rad_nT", "must be a 2-D table"))?;
        if max_elements == 0 {
            return Err(value_error(
                "rad_nT",
                "must hold at least one element column",
            ));
        }
        let (atomic_number, _) =
            volume_input::<i32>(tuple, 4, "rad_Z", &[Some(layers), Some(max_elements)])?;
        let (density, _) =
            volume_input::<f64>(tuple, 5, "rad_ncm3", &[Some(layers), Some(max_elements)])?;
        let (incident, incident_shape) = volume_input::<f64>(
            tuple,
            6,
            "rad_incident",
            &[Some(layers), Some(max_elements), None],
        )?;
        let max_incident = *incident_shape
            .get(2)
            .ok_or_else(|| value_error("rad_incident", "must be a 3-D table"))?;
        let (nominal, nominal_shape) = volume_input::<f64>(
            tuple,
            7,
            "rad_nominal",
            &[Some(layers), Some(max_elements), None],
        )?;
        let n_reduced = *nominal_shape
            .get(2)
            .ok_or_else(|| value_error("rad_nominal", "must be a 3-D table"))?;
        if n_reduced < 2 {
            return Err(value_error(
                "rad_nominal",
                "must hold at least two reduced-energy nodes",
            ));
        }
        let (top, _) = volume_input::<f64>(
            tuple,
            8,
            "rad_top",
            &[Some(layers), Some(max_elements), Some(max_incident)],
        )?;
        let (sdcs, _) = volume_input::<f64>(
            tuple,
            9,
            "rad_chi",
            &[
                Some(layers),
                Some(max_elements),
                Some(max_incident),
                Some(n_reduced),
            ],
        )?;
        let plasma = input::<f64>(tuple, 10, "rad_plasma", &[None])?;
        let table = plasma.len() != layers;
        if !table && plasma.len() < layers {
            return Err(value_error(
                "rad_plasma",
                "must hold at least one entry per layer",
            ));
        }
        let per_element = layers * max_elements;
        let per_row = per_element * max_incident;
        let per_sdcs = per_row * n_reduced;
        if n_incident.len() != per_element
            || atomic_number.len() != per_element
            || density.len() != per_element
            || incident.len() != per_row
            || top.len() != per_row
            || nominal.len() != per_element * n_reduced
            || sdcs.len() != per_sdcs
        {
            return Err(value_error(
                "radiative_args",
                "has inconsistent packed table shapes",
            ));
        }
        Ok(Self {
            n_elements_wide: n_elements.iter().map(|&count| i64::from(count)).collect(),
            keys,
            cutoff_ev,
            n_elements,
            n_incident,
            atomic_number,
            density,
            incident,
            nominal,
            top,
            sdcs,
            plasma,
            shapes: PackedShapes {
                max_elements,
                max_incident,
                n_reduced,
            },
            n_layers: layers,
            table,
        })
    }

    fn slices(&self) -> Radiative<'_> {
        Radiative {
            keys: &self.keys,
            cutoff_ev: self.cutoff_ev,
            n_elements: &self.n_elements,
            n_elements_wide: &self.n_elements_wide,
            n_incident: &self.n_incident,
            atomic_number: &self.atomic_number,
            density: &self.density,
            incident: &self.incident,
            nominal: &self.nominal,
            top: &self.top,
            sdcs: &self.sdcs,
            shapes: self.shapes,
            plasma: &self.plasma,
            n_layers: self.n_layers,
            table: self.table,
        }
    }
}

struct CoreStraggling<'py> {
    enabled: bool,
    keys: Vec<u64>,
    loss: Output<'py, f64>,
}

impl<'py> CoreStraggling<'py> {
    fn new(tuple: &Tuple<'py>, ne: usize, per_electron: bool) -> PyResult<Self> {
        check_tuple(tuple, "straggling", if per_electron { 2 } else { 3 })?;
        let enabled: bool = tuple.get_item(0)?.extract()?;
        let n = enabled.then_some(ne);
        let keys = if per_electron {
            Vec::new()
        } else {
            input(tuple, 1, "stream_keys_arr", &[n])?
        };
        let loss = Output::read(tuple, tuple.len() - 1, "stragg_dE", &[n], enabled)?;
        Ok(Self {
            enabled,
            keys,
            loss,
        })
    }

    fn slices(&mut self) -> Straggling<'_> {
        Straggling {
            enabled: self.enabled,
            keys: &self.keys,
            loss: &mut self.loss.values,
        }
    }
}

/// Owned `split_args` 16-tuple of the cone-split axis
/// (`cone_split._ConeSplitPass.core_args`): the cone scalars, policy, keys and
/// capacity, then the eight per-electron and copy-row output buffers.
struct CoreSplit<'py> {
    cone: [f64; 3],
    cos_c: f64,
    sin_c: f64,
    policy: [f64; 3],
    keys: Vec<u64>,
    capacity: i64,
    count: Output<'py, i64>,
    killed: Output<'py, bool>,
    pos: Triples<'py>,
    dir: Triples<'py>,
    energy: Output<'py, f64>,
    time: Output<'py, f64>,
    weight: Output<'py, f64>,
    flight: Output<'py, i64>,
}

impl<'py> CoreSplit<'py> {
    fn new(tuple: &Tuple<'py>, ne: usize) -> PyResult<Self> {
        check_tuple(tuple, "split_args", 16)?;
        let cone = [
            tuple.get_item(0)?.extract()?,
            tuple.get_item(1)?.extract()?,
            tuple.get_item(2)?.extract()?,
        ];
        let cos_c: f64 = tuple.get_item(3)?.extract()?;
        let sin_c: f64 = tuple.get_item(4)?.extract()?;
        let policy: [f64; 3] = input::<f64>(tuple, 5, "sp_policy", &[Some(3)])?
            .try_into()
            .map_err(|_| value_error("sp_policy", "must contain three values"))?;
        let keys = input::<u64>(tuple, 6, "sp_keys", &[Some(ne)])?;
        let capacity: i64 = tuple.get_item(7)?.extract()?;
        let rows = ne
            .checked_mul(
                usize::try_from(capacity)
                    .map_err(|_| value_error("sp_cap", "must be non-negative"))?,
            )
            .ok_or_else(|| value_error("sp_cap", "overflows the copy row count"))?;
        Ok(Self {
            cone,
            cos_c,
            sin_c,
            policy,
            keys,
            capacity,
            count: Output::new(tuple, 8, "sp_count", &[Some(ne)])?,
            killed: Output::new(tuple, 9, "sp_killed", &[Some(ne)])?,
            pos: Triples::new(tuple, 10, "sp_pos", Some(rows))?,
            dir: Triples::new(tuple, 11, "sp_dir", Some(rows))?,
            energy: Output::new(tuple, 12, "sp_E", &[Some(rows)])?,
            time: Output::new(tuple, 13, "sp_t", &[Some(rows)])?,
            weight: Output::new(tuple, 14, "sp_w", &[Some(rows)])?,
            flight: Output::new(tuple, 15, "sp_flight", &[Some(rows)])?,
        })
    }

    fn slices(&mut self) -> Split<'_> {
        Split {
            cone: self.cone,
            cos_c: self.cos_c,
            sin_c: self.sin_c,
            policy: self.policy,
            keys: &self.keys,
            capacity: self.capacity,
            count: &mut self.count.values,
            killed: &mut self.killed.values,
            pos: &mut self.pos.rows,
            dir: &mut self.dir.rows,
            energy: &mut self.energy.values,
            time: &mut self.time.values,
            weight: &mut self.weight.values,
            flight: &mut self.flight.values,
        }
    }

    fn restore(&mut self) -> PyResult<()> {
        self.count.restore()?;
        self.killed.restore()?;
        self.pos.restore()?;
        self.dir.restore()?;
        self.energy.restore()?;
        self.time.restore()?;
        self.weight.restore()?;
        self.flight.restore()
    }

    fn write(&self) -> PyResult<()> {
        self.count.write()?;
        self.killed.write()?;
        self.pos.write()?;
        self.dir.write()?;
        self.energy.write()?;
        self.time.write()?;
        self.weight.write()?;
        self.flight.write()
    }
}

/// Names of the six `mix_tables` columns of `mixed_args`.
const MIXED_TABLE_NAMES: [&str; 6] = [
    "mix_hard_fraction",
    "mix_t1_lo",
    "mix_t1_hi",
    "mix_t2_lo",
    "mix_t2_cross",
    "mix_t2_hi",
];

/// Owned `mixed_args` tuple of the mixed-elastic axis
/// (`mixed_elastic.mixed_core_args`): `c2`, the per-layer step limits and the
/// six flat split tables.
struct CoreMixed {
    c2: f64,
    limit: Vec<f64>,
    tables: [Vec<f64>; 6],
}

impl CoreMixed {
    fn new(tuple: &Tuple<'_>, layers: usize, energy_rows: usize) -> PyResult<Self> {
        check_tuple(tuple, "mixed_args", 3)?;
        let c2: f64 = tuple.get_item(0)?.extract()?;
        let limit = input::<f64>(tuple, 1, "mix_limit", &[Some(layers)])?;
        let tables_value = tuple.get_item(2)?;
        let columns = tables_value
            .cast::<PyTuple>()
            .map_err(|_| value_error("mix_tables", "must be a tuple of six arrays"))?;
        if columns.len() != 6 {
            return Err(value_error("mix_tables", "must contain six arrays"));
        }
        let mut tables: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
        for (i, table) in tables.iter_mut().enumerate() {
            *table = input::<f64>(columns, i, MIXED_TABLE_NAMES[i], &[Some(energy_rows)])?;
        }
        Ok(Self { c2, limit, tables })
    }

    fn slices(&self) -> Mixed<'_> {
        Mixed {
            c2: self.c2,
            limit: &self.limit,
            tables: [
                &self.tables[0],
                &self.tables[1],
                &self.tables[2],
                &self.tables[3],
                &self.tables[4],
                &self.tables[5],
            ],
        }
    }
}

struct CoreCall<'py> {
    axes: CoreAxes,
    control: Control,
    geometry: CoreGeometry,
    groove: Option<CoreGroove<'py>>,
    materials: CoreMaterials,
    elastic: CoreElastic,
    lut: Option<CoreLut>,
    inelastic: Option<CoreInelastic>,
    radiative: Option<CoreRadiative>,
    split: Option<CoreSplit<'py>>,
    mixed: Option<CoreMixed>,
    state: CoreState<'py>,
    segments: CoreSegments<'py>,
    straggling: CoreStraggling<'py>,
}

impl<'py> CoreCall<'py> {
    /// The exact (non-LUT) cores: `materials` carries 15 columns plus `mott`;
    /// the grooved specializations additionally carry the `groove` tuple.
    #[allow(clippy::too_many_arguments)]
    fn new_exact(
        ne: Option<usize>,
        lazy_cutoff: bool,
        inelastic: bool,
        radiative: bool,
        groove_tuple: Option<&Tuple<'py>>,
        control_tuple: &Tuple<'py>,
        geometry: &Tuple<'py>,
        materials: &Tuple<'py>,
        mott: &Tuple<'py>,
        state: &Tuple<'py>,
        segments: &Tuple<'py>,
        straggling: &Tuple<'py>,
        inelastic_args: Option<&Bound<'py, PyAny>>,
        radiative_args: Option<&Bound<'py, PyAny>>,
        cone_split: bool,
        mixed: bool,
        split_args: Option<&Bound<'py, PyAny>>,
        mixed_args: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let per_electron = ne.is_none();
        let grooved = groove_tuple.is_some();
        let axes = CoreAxes::new(
            grooved,
            per_electron,
            false,
            inelastic,
            radiative,
            lazy_cutoff,
            cone_split,
            mixed,
        )
        .map_err(core_error)?;
        let control = control(control_tuple)?;
        let geometry = CoreGeometry::new(geometry)?;
        let groove = groove_tuple.map(CoreGroove::new).transpose()?;
        let materials = CoreMaterials::new(materials, per_electron, &geometry)?;
        let elastic = CoreElastic::new(mott, &materials, control.elastic_model_code)?;
        let state = CoreState::new(state, ne)?;
        let inelastic_tables = parse_inelastic(
            inelastic_args,
            state.alive.values.len(),
            geometry.elements.len(),
        )?;
        let radiative_tables = parse_radiative(
            radiative_args,
            state.alive.values.len(),
            geometry.elements.len(),
        )?;
        let split_tables = match (cone_split, split_args) {
            (true, Some(args)) => Some(CoreSplit::new(
                args.cast::<PyTuple>()?,
                state.alive.values.len(),
            )?),
            (false, None) => None,
            (true, None) => {
                return Err(value_error(
                    "split_args",
                    "is required for the cone_split axis",
                ));
            }
            (false, Some(_)) => {
                return Err(value_error(
                    "split_args",
                    "is only valid for the cone_split axis",
                ));
            }
        };
        let mixed_tables = match (mixed, mixed_args) {
            (true, Some(args)) => Some(CoreMixed::new(
                args.cast::<PyTuple>()?,
                geometry.elements.len(),
                elastic.elsepa_log_energy.len(),
            )?),
            (false, None) => None,
            (true, None) => {
                return Err(value_error("mixed_args", "is required for the mixed axis"));
            }
            (false, Some(_)) => {
                return Err(value_error(
                    "mixed_args",
                    "is only valid for the mixed axis",
                ));
            }
        };
        let segments = CoreSegments::new(
            segments,
            control.energy_model_code == 1,
            inelastic,
            radiative,
        )?;
        let straggling = CoreStraggling::new(straggling, state.alive.values.len(), per_electron)?;
        Ok(Self {
            axes,
            control,
            geometry,
            groove,
            materials,
            elastic,
            lut: None,
            inelastic: inelastic_tables,
            radiative: radiative_tables,
            split: split_tables,
            mixed: mixed_tables,
            state,
            segments,
            straggling,
        })
    }

    /// The LUT cores: `lut_args` replaces `mott`, `materials` carries 9 columns.
    #[allow(clippy::too_many_arguments)]
    fn new_lut(
        ne: Option<usize>,
        lazy_cutoff: bool,
        inelastic: bool,
        control_tuple: &Tuple<'py>,
        geometry: &Tuple<'py>,
        lut_args: &Tuple<'py>,
        materials: &Tuple<'py>,
        state: &Tuple<'py>,
        segments: &Tuple<'py>,
        straggling: &Tuple<'py>,
        inelastic_args: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let per_electron = ne.is_none();
        let axes = CoreAxes::new(
            false,
            per_electron,
            true,
            inelastic,
            false,
            lazy_cutoff,
            false,
            false,
        )
        .map_err(core_error)?;
        let control = control(control_tuple)?;
        let geometry = CoreGeometry::new(geometry)?;
        let materials = CoreMaterials::new_lut(materials, per_electron, &geometry)?;
        let lut = CoreLut::new(lut_args, geometry.elements.len())?;
        let state = CoreState::new(state, ne)?;
        let inelastic_tables = parse_inelastic(
            inelastic_args,
            state.alive.values.len(),
            geometry.elements.len(),
        )?;
        let segments =
            CoreSegments::new(segments, control.energy_model_code == 1, inelastic, false)?;
        let straggling = CoreStraggling::new(straggling, state.alive.values.len(), per_electron)?;
        Ok(Self {
            axes,
            control,
            geometry,
            groove: None,
            materials,
            elastic: CoreElastic::empty(),
            lut: Some(lut),
            inelastic: inelastic_tables,
            radiative: None,
            split: None,
            mixed: None,
            state,
            segments,
            straggling,
        })
    }

    fn execute(
        &mut self,
        py: Python<'py>,
        schedule: &mut Schedule<'_>,
        written: &mut [usize],
        threads: usize,
    ) -> Result<Option<Counts>, CoreError> {
        let schedule = match schedule {
            Schedule::Lockstep { ne, rng } => Schedule::Lockstep { ne: *ne, rng },
            Schedule::PerElectron {
                start,
                count,
                capacity,
                keys,
                out,
            } => Schedule::PerElectron {
                start: *start,
                count: *count,
                capacity: *capacity,
                keys,
                out: PerElectronOutput {
                    segment_count: out.segment_count,
                    exit_code: out.exit_code,
                    vac_count: out.vac_count.as_deref_mut(),
                },
            },
        };
        let layers = self.materials.layers();
        let materials = Materials {
            layers: &layers,
            sbethe: self.materials.sbethe(),
            elastic: self.elastic.slices(),
        };
        let bounds = self.geometry.slices();
        let groove = self.groove.as_mut().map(CoreGroove::slices);
        let lut = self.lut.as_ref().map(CoreLut::slices);
        let inelastic = self.inelastic.as_ref().map(CoreInelastic::slices);
        let radiative = self.radiative.as_ref().map(CoreRadiative::slices);
        let split = self.split.as_mut().map(CoreSplit::slices);
        let mixed = self.mixed.as_ref().map(CoreMixed::slices);
        let state = self.state.slices();
        let segments = self.segments.slices();
        let straggling = self.straggling.slices();
        let axes = self.axes;
        let control = self.control;
        py.detach(move || {
            transport_core::run(
                axes, schedule, control, bounds, groove, lut, materials, inelastic, radiative,
                split, mixed, state, segments, written, straggling, threads,
            )
        })
    }

    fn run(
        mut self,
        py: Python<'py>,
        mut schedule: Schedule<'_>,
        threads: usize,
    ) -> PyResult<Option<Counts>> {
        let lockstep = matches!(schedule, Schedule::Lockstep { .. });
        let (capacity, histories) = match &schedule {
            Schedule::Lockstep { .. } => (self.segments.dir.values.len() / 3, 1),
            Schedule::PerElectron {
                capacity, count, ..
            } => (*capacity, *count),
        };
        let mut written = vec![0; histories];
        let snapshot = match &schedule {
            Schedule::PerElectron { out, .. } if threads > 1 => Some((
                out.segment_count.to_vec(),
                out.exit_code.to_vec(),
                out.vac_count.as_deref().map(<[_]>::to_vec),
            )),
            _ => None,
        };

        let mut result = self.execute(py, &mut schedule, &mut written, threads);
        if result
            .as_ref()
            .is_err_and(|err| !matches!(err, CoreError::ThreadPool(_)))
            && let Some((counts, exits, vacuum)) = snapshot
            && let Schedule::PerElectron { out, .. } = &mut schedule
        {
            // An error can leave later blocks ahead of the failing history. Replay
            // serially from NumPy's untouched arrays to retain the same mutations.
            self.state.restore()?;
            if let Some(groove) = &mut self.groove {
                groove.restore()?;
            }
            if let Some(split) = &mut self.split {
                split.restore()?;
            }
            if self.straggling.enabled {
                self.straggling.loss.restore()?;
            }
            out.segment_count.copy_from_slice(&counts);
            out.exit_code.copy_from_slice(&exits);
            if let (Some(out), Some(original)) = (&mut out.vac_count, vacuum) {
                out.copy_from_slice(&original);
            }
            written.fill(0);
            result = self.execute(py, &mut schedule, &mut written, 1);
        }

        self.state.write(lockstep)?;
        let ranges: Vec<_> = written
            .into_iter()
            .enumerate()
            .filter(|&(_, rows)| rows != 0)
            .map(|(i, rows)| i * capacity..i * capacity + rows)
            .collect();
        self.segments
            .write(self.control.energy_model_code == 1, &ranges)?;
        if let Some(groove) = &self.groove {
            groove.write()?;
        }
        if let Some(split) = &self.split {
            split.write()?;
        }
        if self.straggling.enabled {
            self.straggling.loss.write()?;
        }
        result.map_err(core_error)
    }
}

/// Whether a non-empty `inelastic_args` tuple was passed.
fn inelastic_present(inelastic_args: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    Ok(match inelastic_args {
        None => false,
        Some(args) => !args.cast::<PyTuple>()?.is_empty(),
    })
}

/// Parse a non-empty `inelastic_args` tuple into owned shell tables.
fn parse_inelastic(
    inelastic_args: Option<&Bound<'_, PyAny>>,
    ne: usize,
    layers: usize,
) -> PyResult<Option<CoreInelastic>> {
    let Some(args) = inelastic_args else {
        return Ok(None);
    };
    let tuple = args.cast::<PyTuple>()?;
    if tuple.is_empty() {
        return Ok(None);
    }
    Ok(Some(CoreInelastic::new(tuple, ne, layers)?))
}

/// Whether a non-empty `radiative_args` tuple was passed.
fn radiative_present(radiative_args: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    Ok(match radiative_args {
        None => false,
        Some(args) => !args.cast::<PyTuple>()?.is_empty(),
    })
}

/// Parse a non-empty `radiative_args` tuple into owned radiative tables.
fn parse_radiative(
    radiative_args: Option<&Bound<'_, PyAny>>,
    ne: usize,
    layers: usize,
) -> PyResult<Option<CoreRadiative>> {
    let Some(args) = radiative_args else {
        return Ok(None);
    };
    let tuple = args.cast::<PyTuple>()?;
    if tuple.is_empty() {
        return Ok(None);
    }
    Ok(Some(CoreRadiative::new(tuple, ne, layers)?))
}

/// Run the per-electron exact specialization of `adapt_cpu_transport_core`.
#[pyfunction]
#[pyo3(
    signature = (run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args=None, radiative_args=None, *, lazy_cutoff=true, threads=1),
    text_signature = "(run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args=(), radiative_args=None, *, lazy_cutoff=True, threads=1)"
)]
#[allow(clippy::too_many_arguments)]
fn transport_core_per_electron<'py>(
    py: Python<'py>,
    run: &Tuple<'py>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    radiative_args: Option<&Bound<'py, PyAny>>,
    lazy_cutoff: bool,
    threads: usize,
) -> PyResult<()> {
    let inelastic = inelastic_present(inelastic_args)?;
    let radiative = radiative_present(radiative_args)?;
    let call = CoreCall::new_exact(
        None,
        lazy_cutoff,
        inelastic,
        radiative,
        None,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        inelastic_args,
        radiative_args,
        false,
        false,
        None,
        None,
    )?;
    run_per_electron_call(py, call, run, pe_out, threads)
}

/// Drive one per-electron batch call with its `run` and `pe_out` tuples:
/// owned-copy keys, batch-local outputs, GIL released, results written back.
fn run_per_electron_call<'py>(
    py: Python<'py>,
    call: CoreCall<'py>,
    run: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    threads: usize,
) -> PyResult<()> {
    check_tuple(run, "run", 4)?;
    let grooved = call.groove.is_some();
    check_tuple(pe_out, "pe_out", if grooved { 3 } else { 2 })?;
    if threads == 0 {
        return Err(value_error("threads", "must be a positive integer"));
    }
    let start: usize = run.get_item(0)?.extract()?;
    let count: usize = run.get_item(1)?.extract()?;
    let capacity: usize = run.get_item(2)?.extract()?;
    let keys = input(run, 3, "stream_key", &[Some(call.state.alive.values.len())])?;
    let mut segment_count = Output::new(pe_out, 0, "seg_count", &[Some(count)])?;
    let mut exit_code = Output::new(pe_out, 1, "exit_code", &[Some(count)])?;
    let mut vac_count = grooved
        .then(|| Output::new(pe_out, 2, "vac_count", &[Some(count)]))
        .transpose()?;
    let result = call.run(
        py,
        Schedule::PerElectron {
            start,
            count,
            capacity,
            keys: &keys,
            out: PerElectronOutput {
                segment_count: &mut segment_count.values,
                exit_code: &mut exit_code.values,
                vac_count: vac_count.as_mut().map(|out| out.values.as_mut_slice()),
            },
        },
        threads,
    );
    segment_count.write()?;
    exit_code.write()?;
    if let Some(vac_count) = vac_count {
        vac_count.write()?;
    }
    result.map(|_| ())
}

/// Run the per-electron cone-split specialization of `adapt_cpu_transport_core`
/// (`make_cpu_transport_core(per_electron=True, cone_split=True)`), with the
/// `split_args` 16-tuple's copy buffers written back as outputs.
#[pyfunction]
#[pyo3(
    signature = (run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args, radiative_args, split_args, *, lazy_cutoff=true, threads=1),
    text_signature = "(run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args, radiative_args, split_args, *, lazy_cutoff=True, threads=1)"
)]
#[allow(clippy::too_many_arguments)]
fn transport_core_per_electron_cone_split<'py>(
    py: Python<'py>,
    run: &Tuple<'py>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    radiative_args: Option<&Bound<'py, PyAny>>,
    split_args: &Tuple<'py>,
    lazy_cutoff: bool,
    threads: usize,
) -> PyResult<()> {
    let inelastic = inelastic_present(inelastic_args)?;
    let radiative = radiative_present(radiative_args)?;
    let call = CoreCall::new_exact(
        None,
        lazy_cutoff,
        inelastic,
        radiative,
        None,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        inelastic_args,
        radiative_args,
        true,
        false,
        Some(split_args),
        None,
    )?;
    run_per_electron_call(py, call, run, pe_out, threads)
}

/// Run the per-electron mixed-elastic specialization of `adapt_cpu_transport_core`
/// (`make_cpu_transport_core(per_electron=True, mixed=True)`), with the
/// `mixed_args` tuple of `c2`, step limits and split tables.
#[pyfunction]
#[pyo3(
    signature = (run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args, radiative_args, mixed_args, *, lazy_cutoff=true, threads=1),
    text_signature = "(run, control, geometry, materials, mott, state, segments, pe_out, straggling, inelastic_args, radiative_args, mixed_args, *, lazy_cutoff=True, threads=1)"
)]
#[allow(clippy::too_many_arguments)]
fn transport_core_per_electron_mixed<'py>(
    py: Python<'py>,
    run: &Tuple<'py>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    radiative_args: Option<&Bound<'py, PyAny>>,
    mixed_args: &Tuple<'py>,
    lazy_cutoff: bool,
    threads: usize,
) -> PyResult<()> {
    let inelastic = inelastic_present(inelastic_args)?;
    let radiative = radiative_present(radiative_args)?;
    let call = CoreCall::new_exact(
        None,
        lazy_cutoff,
        inelastic,
        radiative,
        None,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        inelastic_args,
        radiative_args,
        false,
        true,
        None,
        Some(mixed_args),
    )?;
    run_per_electron_call(py, call, run, pe_out, threads)
}

/// Run the per-electron LUT specialization of `adapt_cpu_transport_core`.
#[pyfunction]
#[pyo3(
    signature = (run, control, geometry, lut_args, materials, state, segments, pe_out, straggling, inelastic_args=None, *, lazy_cutoff=true, threads=1),
    text_signature = "(run, control, geometry, lut_args, materials, state, segments, pe_out, straggling, inelastic_args=(), *, lazy_cutoff=True, threads=1)"
)]
#[allow(clippy::too_many_arguments)]
fn transport_core_per_electron_lut<'py>(
    py: Python<'py>,
    run: &Tuple<'py>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    lut_args: &Tuple<'py>,
    materials: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    lazy_cutoff: bool,
    threads: usize,
) -> PyResult<()> {
    let inelastic = inelastic_present(inelastic_args)?;
    let call = CoreCall::new_lut(
        None,
        lazy_cutoff,
        inelastic,
        control,
        geometry,
        lut_args,
        materials,
        state,
        segments,
        straggling,
        inelastic_args,
    )?;
    run_per_electron_call(py, call, run, pe_out, threads)
}

fn dict_field<'py, T: for<'a> FromPyObject<'a, 'py>>(
    state: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<T> {
    state
        .get_item(name)?
        .ok_or_else(|| value_error(name, "missing from PCG64 state"))?
        .extract()
        .map_err(Into::into)
}

fn with_pcg64<'py, T>(
    rng: &Bound<'py, PyAny>,
    run: impl FnOnce(&mut Generator) -> PyResult<T>,
) -> PyResult<T> {
    let random = rng.py().import("numpy.random")?;
    if !rng.is_instance(&random.getattr("Generator")?)? {
        return Err(PyTypeError::new_err("rng must be a numpy.random.Generator"));
    }
    let bitgen = rng.getattr("bit_generator")?;
    if !bitgen.is_exact_instance(&random.getattr("PCG64")?) {
        return Err(PyTypeError::new_err(
            "rng.bit_generator must be numpy.random.PCG64",
        ));
    }
    let lock = bitgen.getattr("lock")?;
    lock.call_method0("acquire")?;
    let result = (|| {
        let snapshot = bitgen.getattr("state")?.cast_into::<PyDict>()?;
        let internal: Bound<'_, PyDict> = dict_field(&snapshot, "state")?;
        let state = dict_field(&internal, "state")?;
        let inc = dict_field(&internal, "inc")?;
        let has_uint32: u32 = dict_field(&snapshot, "has_uint32")?;
        let uinteger = dict_field(&snapshot, "uinteger")?;
        let mut generator =
            Generator::new(Pcg64::from_state(state, inc, has_uint32 != 0, uinteger));
        let result = run(&mut generator);
        let (state, inc) = generator.bit_generator().state();
        let (has_uint32, uinteger) = generator.bit_generator().uint32_state();
        snapshot.set_item("bit_generator", "PCG64")?;
        internal.set_item("state", state)?;
        internal.set_item("inc", inc)?;
        snapshot.set_item("has_uint32", u32::from(has_uint32))?;
        snapshot.set_item("uinteger", uinteger)?;
        bitgen.setattr("state", snapshot)?;
        result
    })();
    lock.call_method0("release")?;
    result
}

/// Run the exact lockstep specialization of `adapt_cpu_transport_core`.
#[pyfunction(name = "transport_core_lockstep")]
#[pyo3(
    signature = (Ne, rng, control, geometry, materials, mott, state, segments, straggling, inelastic_args=None, radiative_args=None, *, lazy_cutoff=true),
    text_signature = "(Ne, rng, control, geometry, materials, mott, state, segments, straggling, inelastic_args=(), radiative_args=None, *, lazy_cutoff=True)"
)]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn transport_core_lockstep<'py>(
    py: Python<'py>,
    Ne: usize,
    rng: &Bound<'py, PyAny>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    radiative_args: Option<&Bound<'py, PyAny>>,
    lazy_cutoff: bool,
) -> PyResult<CoreCounts> {
    let inelastic = inelastic_present(inelastic_args)?;
    let radiative = radiative_present(radiative_args)?;
    let call = CoreCall::new_exact(
        Some(Ne),
        lazy_cutoff,
        inelastic,
        radiative,
        None,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        inelastic_args,
        radiative_args,
        false,
        false,
        None,
        None,
    )?;
    let counts = with_pcg64(rng, |rng| {
        call.run(py, Schedule::Lockstep { ne: Ne, rng }, 1)
    })?;
    let counts =
        counts.ok_or_else(|| PyRuntimeError::new_err("lockstep core did not return counts"))?;
    let Counts::Plain([nseg, back, trans, side, cutoff, alive]) = counts else {
        return Err(PyRuntimeError::new_err(
            "lockstep core returned grooved counts",
        ));
    };
    Ok((nseg, back, trans, side, cutoff, alive))
}

/// Run the lockstep LUT specialization of `adapt_cpu_transport_core`.
#[pyfunction(name = "transport_core_lockstep_lut")]
#[pyo3(
    signature = (Ne, rng, control, geometry, lut_args, materials, state, segments, straggling, inelastic_args=None, *, lazy_cutoff=true),
    text_signature = "(Ne, rng, control, geometry, lut_args, materials, state, segments, straggling, inelastic_args=(), *, lazy_cutoff=True)"
)]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn transport_core_lockstep_lut<'py>(
    py: Python<'py>,
    Ne: usize,
    rng: &Bound<'py, PyAny>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    lut_args: &Tuple<'py>,
    materials: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    straggling: &Tuple<'py>,
    inelastic_args: Option<&Bound<'py, PyAny>>,
    lazy_cutoff: bool,
) -> PyResult<CoreCounts> {
    let inelastic = inelastic_present(inelastic_args)?;
    let call = CoreCall::new_lut(
        Some(Ne),
        lazy_cutoff,
        inelastic,
        control,
        geometry,
        lut_args,
        materials,
        state,
        segments,
        straggling,
        inelastic_args,
    )?;
    let counts = with_pcg64(rng, |rng| {
        call.run(py, Schedule::Lockstep { ne: Ne, rng }, 1)
    })?;
    let counts =
        counts.ok_or_else(|| PyRuntimeError::new_err("lockstep core did not return counts"))?;
    let Counts::Plain([nseg, back, trans, side, cutoff, alive]) = counts else {
        return Err(PyRuntimeError::new_err(
            "lockstep core returned grooved counts",
        ));
    };
    Ok((nseg, back, trans, side, cutoff, alive))
}

/// Run the grooved per-electron exact specialization of `adapt_cpu_transport_core`
/// (`make_cpu_transport_core(grooved=True, per_electron=True)`).
///
/// `pe_out` carries the extra per-batch vacuum-count array; overflow is
/// reported through the count for capacity replay.
#[pyfunction]
#[pyo3(
    signature = (run, control, geometry, groove, materials, mott, state, segments, pe_out, straggling, *, lazy_cutoff=true, threads=1),
    text_signature = "(run, control, geometry, groove, materials, mott, state, segments, pe_out, straggling, *, lazy_cutoff=True, threads=1)"
)]
#[allow(clippy::too_many_arguments)]
fn transport_core_per_electron_grooved<'py>(
    py: Python<'py>,
    run: &Tuple<'py>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    groove: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    pe_out: &Tuple<'py>,
    straggling: &Tuple<'py>,
    lazy_cutoff: bool,
    threads: usize,
) -> PyResult<()> {
    let call = CoreCall::new_exact(
        None,
        lazy_cutoff,
        false,
        false,
        Some(groove),
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        None,
        None,
        false,
        false,
        None,
        None,
    )?;
    run_per_electron_call(py, call, run, pe_out, threads)
}

/// Run the grooved lockstep exact specialization of `adapt_cpu_transport_core`
/// (`make_cpu_transport_core(grooved=True)`), returning
/// `(nseg, nvac, n_back, n_trans, n_side, n_cutoff, n_alive)`.
#[pyfunction(name = "transport_core_lockstep_grooved")]
#[pyo3(
    signature = (Ne, rng, control, geometry, groove, materials, mott, state, segments, straggling, *, lazy_cutoff=true),
    text_signature = "(Ne, rng, control, geometry, groove, materials, mott, state, segments, straggling, *, lazy_cutoff=True)"
)]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn transport_core_lockstep_grooved<'py>(
    py: Python<'py>,
    Ne: usize,
    rng: &Bound<'py, PyAny>,
    control: &Tuple<'py>,
    geometry: &Tuple<'py>,
    groove: &Tuple<'py>,
    materials: &Tuple<'py>,
    mott: &Tuple<'py>,
    state: &Tuple<'py>,
    segments: &Tuple<'py>,
    straggling: &Tuple<'py>,
    lazy_cutoff: bool,
) -> PyResult<GroovedCounts> {
    let call = CoreCall::new_exact(
        Some(Ne),
        lazy_cutoff,
        false,
        false,
        Some(groove),
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        straggling,
        None,
        None,
        false,
        false,
        None,
        None,
    )?;
    let counts = with_pcg64(rng, |rng| {
        call.run(py, Schedule::Lockstep { ne: Ne, rng }, 1)
    })?;
    let counts =
        counts.ok_or_else(|| PyRuntimeError::new_err("lockstep core did not return counts"))?;
    let Counts::Grooved([nseg, nvac, back, trans, side, cutoff, alive]) = counts else {
        return Err(PyRuntimeError::new_err(
            "lockstep core returned ungrooved counts",
        ));
    };
    Ok((nseg, nvac, back, trans, side, cutoff, alive))
}

/// Register the eight ported `adapt_cpu_transport_core` entry points.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(transport_core_per_electron, module)?)?;
    module.add_function(wrap_pyfunction!(
        transport_core_per_electron_cone_split,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(transport_core_per_electron_mixed, module)?)?;
    module.add_function(wrap_pyfunction!(transport_core_lockstep, module)?)?;
    module.add_function(wrap_pyfunction!(transport_core_per_electron_lut, module)?)?;
    module.add_function(wrap_pyfunction!(transport_core_lockstep_lut, module)?)?;
    module.add_function(wrap_pyfunction!(
        transport_core_per_electron_grooved,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(transport_core_lockstep_grooved, module)?)?;
    Ok(())
}
