//! Exact per-electron SBETHE shell and BremsLib transport with ELSEPA,
//! screened-Rutherford or Mott elastic scattering.
//!
//! Flight ordering follows the archived specialization at Ferrite
//! 56dc57a7607bb6fc78db136081ed79a12fab8113, transport_core/mod.rs and inputs.rs.
//! Scope is the ungrooved midpoint electron path with all three hazards.
//!
//! Validation: transport-midpoint-stopping
//! Validation: shell-soft-hard-transport
//! Validation: shell-secondary-transport
//! Validation: bremslib-radiative-partition

mod models;

pub use models::{BremsElement, ChannelTable, Elastic, Layer, Radiative, Shell};

use ferrite_rng::counter::stream_uniform;

use crate::{
    cutoff_bound::cutoff_solve_idle,
    geometry::{Z_MAX, Z_MIN, prism_exit, rotate},
    hard_inelastic::soft_loss_sample_kev,
    stopping::beta,
    straggling::{urban_flight_key, urban_stream_key},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Layer,
    ElasticTable,
    ShellTable,
    RadiativeMoments(&'static str),
}

#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Elastic = 0,
    Substep = 1,
    LayerBoundary = 2,
    ExitTop = 4,
    ExitBottom = 5,
    ExitSide = 6,
    Cutoff = 7,
    Shell = 8,
    Photon = 9,
}

impl Event {
    fn exit(self) -> Option<Exit> {
        match self {
            Self::Cutoff => Some(Exit::Cutoff),
            Self::ExitTop => Some(Exit::Backscattered),
            Self::ExitBottom => Some(Exit::Transmitted),
            Self::ExitSide => Some(Exit::Side),
            _ => None,
        }
    }
}

#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    Cutoff = 0,
    Backscattered = 1,
    Transmitted = 2,
    Side = 3,
    StepLimited = 4,
    NotEntered = 5,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub position: [f64; 3],
    pub direction: [f64; 3],
    pub energy: f64,
    pub clock: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub direction: [f64; 3],
    pub midpoint: [f64; 3],
    pub length: f64,
    pub energy: f64,
    pub clock: f64,
    pub layer: usize,
    pub end_energy: f64,
    pub end_clock: f64,
    pub flight: u64,
    pub substep: u64,
    pub event: Event,
    pub hard_loss: f64,
    pub channel: i64,
    pub secondary: [f64; 3],
    pub photon_energy: f64,
    pub photon_z: i16,
    pub counters: [u64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub state: State,
    pub count: usize,
    pub exit: Exit,
    pub straggling_loss: f64,
    pub counters: [u64; 3],
}

pub struct Entrance {
    pub state: State,
    pub alive: bool,
    pub cutoff: f64,
    pub keys: [u64; 3],
}

pub struct Stack<'a> {
    pub layers: &'a [Layer<'a>],
    pub interfaces: &'a [f64],
    pub thickness: f64,
    pub footprint: Option<[f64; 2]>,
}

pub struct Control {
    pub max_steps: usize,
    pub max_de_frac: f64,
    pub secondaries: bool,
    pub straggling: bool,
}

/// The per-flight clocks are independent and keyed by their original stream.
/// Numerical substeps debit every clock without advancing its draw counter.
struct Stream {
    key: u64,
    counter: u64,
    remaining: f64,
}

impl Stream {
    fn new(key: u64) -> Self {
        Self {
            key,
            counter: 0,
            remaining: -1.0,
        }
    }

    fn uniform(&mut self) -> f64 {
        let draw = stream_uniform(self.key, self.counter);
        self.counter = self.counter.wrapping_add(1);
        draw
    }

    fn depth(&mut self) -> f64 {
        if self.remaining < 0.0 {
            self.remaining = -self.uniform().ln();
        }
        self.remaining
    }

    fn debit(&mut self, depth: f64) {
        self.remaining -= depth;
        if self.remaining < 0.0 {
            self.remaining = 0.0;
        }
    }
}

pub struct Scratch {
    elastic: Vec<f64>,
    radiative: Vec<f64>,
}

impl Scratch {
    pub fn new(stack: &Stack<'_>) -> Self {
        Self {
            elastic: vec![
                0.0;
                stack
                    .layers
                    .iter()
                    .map(|layer| layer.elastic.len())
                    .max()
                    .unwrap_or(0)
            ],
            radiative: vec![
                0.0;
                stack
                    .layers
                    .iter()
                    .map(|layer| layer.radiative.elements.len())
                    .max()
                    .unwrap_or(0)
            ],
        }
    }
}

struct History {
    streams: [Stream; 3],
    state: State,
    straggling_loss: f64,
    flight: u64,
    substep: u64,
    shell_hint: usize,
    stopping_hint: usize,
}

impl History {
    fn counts(&self) -> [u64; 3] {
        self.streams.each_ref().map(|stream| stream.counter)
    }

    fn advance(&mut self, row: &Row, recoil: [f64; 3]) {
        self.state.position = position_after(self.state, row.length);
        self.state.energy = row.end_energy;
        self.state.clock = row.end_clock;
        if row.event == Event::Substep {
            self.substep += 1;
            return;
        }
        if row.event.exit().is_some() {
            return;
        }
        self.flight += 1;
        self.substep = 0;
        for stream in &mut self.streams {
            stream.remaining = -1.0;
        }
        if row.event == Event::LayerBoundary {
            self.state.position[2] += if recoil[2] > 0.0 { 1e-6 } else { -1e-6 };
        }
        self.state.energy -= row.hard_loss;
        self.state.energy -= row.photon_energy * 1e-3;
        self.state.direction = recoil;
    }
}

fn position_after(state: State, step: f64) -> [f64; 3] {
    std::array::from_fn(|axis| state.position[axis] + step * state.direction[axis])
}

impl Stack<'_> {
    fn boundary(&self, layer: &Layer<'_>, state: State) -> (f64, Event) {
        let [top, bottom] = layer.bounds;
        let (distance, face) = if self.footprint.is_some() {
            prism_exit::<true>(
                state.position,
                state.direction,
                layer.bounds,
                self.footprint,
            )
        } else {
            let z = state.position[2];
            let dz = state.direction[2];
            if dz < 0.0 {
                ((z - top) / (-dz), Z_MIN)
            } else if dz > 0.0 {
                ((bottom - z) / dz, Z_MAX)
            } else {
                (f64::INFINITY, Z_MAX)
            }
        };
        let event = match face {
            Z_MIN if top <= 0.0 => Event::ExitTop,
            Z_MAX if bottom >= self.thickness => Event::ExitBottom,
            Z_MIN | Z_MAX => Event::LayerBoundary,
            _ => Event::ExitSide,
        };
        (distance, event)
    }
}

struct Step {
    length: f64,
    event: Event,
}

impl Step {
    fn compete(&mut self, length: f64, event: Event) {
        if length < self.length {
            *self = Self { length, event };
        }
    }

    fn geometry(&self) -> bool {
        matches!(
            self.event,
            Event::ExitTop | Event::ExitBottom | Event::ExitSide | Event::LayerBoundary
        )
    }

    fn cap_energy_loss(&mut self, fraction: f64, energy: f64, stopping: f64) {
        if fraction > 0.0 && self.event != Event::Cutoff {
            self.compete(fraction * energy / (-stopping), Event::Substep);
        }
    }
}

fn end_energy(
    h: &mut History,
    layer: &Layer<'_>,
    step: &mut Step,
    cutoff: f64,
    control: &Control,
    (soft_radiative, variance): (f64, f64),
    rad_scratch: &mut [f64],
) -> Result<f64, Error> {
    let initial = h.state.energy;
    let rad_stopping = soft_radiative * 1e-3;
    let stopping = layer.stopping(initial, &mut h.stopping_hint) - rad_stopping;
    if control.straggling {
        step.cap_energy_loss(control.max_de_frac, initial, stopping);
        let key = urban_flight_key(urban_stream_key(h.streams[0].key), h.flight, h.substep);
        let (collision, _) = soft_loss_sample_kev(
            -(stopping + rad_stopping) * step.length,
            variance * step.length,
            key,
            0,
        );
        let loss = collision + rad_stopping * step.length;
        h.straggling_loss += loss;
        let delta = initial - cutoff;
        if loss > delta || (loss == delta && !step.geometry()) {
            step.length = if loss > 0.0 {
                step.length * (delta / loss)
            } else {
                0.0
            };
            step.event = Event::Cutoff;
            return Ok(cutoff);
        }
        return Ok(initial - loss);
    }

    if !cutoff_solve_idle(
        layer.cutoff_bound.is_some(),
        layer.cutoff_bound.unwrap_or(0.0),
        initial,
        cutoff,
        step.length,
    ) {
        let rate =
            layer.midpoint_stopping(0.5 * (initial + cutoff), &mut h.stopping_hint, rad_scratch)?;
        let distance = (cutoff - initial) / rate;
        if distance < step.length || (distance == step.length && !step.geometry()) {
            *step = Step {
                length: distance,
                event: Event::Cutoff,
            };
            return Ok(cutoff);
        }
    }
    step.cap_energy_loss(control.max_de_frac, initial, stopping);
    let midpoint = 0.5 * (initial + (initial + stopping * step.length));
    let rate = layer.midpoint_stopping(midpoint, &mut h.stopping_hint, rad_scratch)?;
    Ok(initial + step.length * rate)
}

fn elastic_direction(
    state: State,
    end_energy: f64,
    layer: &Layer<'_>,
    rates: &[f64],
    total: f64,
    stream: &mut Stream,
) -> Result<[f64; 3], Error> {
    let (first, more) = layer.elastic.split_first().ok_or(Error::ElasticTable)?;
    let chosen = if more.is_empty() {
        first
    } else {
        let target = stream.uniform() * total;
        let mut cumulative = 0.0;
        layer
            .elastic
            .iter()
            .zip(rates)
            .find(|(_, rate)| {
                cumulative += **rate;
                cumulative > target
            })
            .map(|(element, _)| element)
            .unwrap_or_else(|| more.last().unwrap())
    };
    let cosine = chosen
        .cosine(end_energy, stream.uniform())
        .ok_or(Error::ElasticTable)?;
    let azimuth = std::f64::consts::TAU * stream.uniform();
    Ok(rotate(state.direction, cosine, azimuth))
}

fn material_row(
    h: &mut History,
    control: &Control,
    stack: &Stack<'_>,
    scratch: &mut Scratch,
    cutoff: f64,
) -> Result<(Row, [f64; 3]), Error> {
    let state = h.state;
    let layer_id = stack
        .interfaces
        .partition_point(|&z| z <= state.position[2]);
    let layer = stack.layers.get(layer_id).ok_or(Error::Layer)?;
    let shell = layer.shell.rates(state.energy, &mut h.shell_hint)?;
    let (soft_radiative, hard_radiative) = layer
        .radiative
        .moments(state.energy * 1e3, &mut scratch.radiative)?;
    let mut total = 0.0;
    for (element, slot) in layer.elastic.iter().zip(&mut scratch.elastic) {
        *slot = element.rate(state.energy);
        total += *slot;
    }
    let mean_free_path = 1e8 / total;
    let mut step = Step {
        length: h.streams[0].depth() * mean_free_path,
        event: Event::Elastic,
    };
    let hard_depth = h.streams[1].depth();
    if shell.hazard > 0.0 {
        step.compete(hard_depth / shell.hazard, Event::Shell);
    }
    let photon_depth = h.streams[2].depth();
    if hard_radiative > 0.0 {
        step.compete(photon_depth / hard_radiative, Event::Photon);
    }
    let (distance, boundary) = stack.boundary(layer, state);
    step.compete(distance, boundary);
    let end = end_energy(
        h,
        layer,
        &mut step,
        cutoff,
        control,
        (soft_radiative, shell.variance),
        &mut scratch.radiative,
    )?;

    let mut row = Row {
        direction: state.direction,
        midpoint: position_after(state, 0.5 * step.length),
        length: step.length,
        energy: state.energy,
        clock: state.clock,
        layer: layer_id,
        end_energy: end,
        end_clock: state.clock + step.length / beta(0.5 * (state.energy + end)),
        flight: h.flight,
        substep: h.substep,
        event: step.event,
        hard_loss: 0.0,
        channel: -1,
        secondary: [0.0; 3],
        photon_energy: 0.0,
        photon_z: 0,
        counters: [0; 3],
    };

    let mut direction = state.direction;
    let hard_hazard = shell.hazard;
    match row.event {
        Event::Shell => {
            let collision = layer.shell.collide(
                shell,
                [state.energy, end, cutoff],
                direction,
                &mut h.streams[1],
                control.secondaries,
            )?;
            row.hard_loss = collision.energy;
            row.channel = collision.channel;
            row.secondary = collision.secondary;
            if collision.absorbed {
                row.event = Event::Cutoff;
            } else {
                direction = rotate(direction, collision.cosine, collision.azimuth);
            }
        }
        Event::Photon => {
            (row.photon_energy, row.photon_z) =
                layer
                    .radiative
                    .emit(end * 1e3, &mut scratch.radiative, &mut h.streams[2])?;
            if end - row.photon_energy * 1e-3 <= cutoff {
                row.event = Event::Cutoff;
            }
        }
        Event::Elastic => {
            direction = elastic_direction(
                state,
                end,
                layer,
                &scratch.elastic,
                total,
                &mut h.streams[0],
            )?;
        }
        _ => {}
    }

    h.streams[0].debit(step.length / mean_free_path);
    h.streams[1].debit(step.length * hard_hazard);
    h.streams[2].debit(step.length * hard_radiative);
    row.counters = h.counts();
    Ok((row, direction))
}

/// Run one history. Record the prefix that fits and count every row for replay.
/// The caller owns the history index and output slots.
pub fn run(
    entrance: Entrance,
    control: &Control,
    stack: &Stack<'_>,
    scratch: &mut Scratch,
    capacity: usize,
    mut write_row: impl FnMut(usize, Row),
) -> Result<Outcome, Error> {
    let mut h = History {
        streams: entrance.keys.map(Stream::new),
        state: entrance.state,
        straggling_loss: 0.0,
        flight: 0,
        substep: 0,
        shell_hint: usize::MAX,
        stopping_hint: usize::MAX,
    };
    let mut count = 0;
    let mut exit = Exit::NotEntered;
    if entrance.alive {
        exit = Exit::StepLimited;
        for index in 0..control.max_steps {
            let (row, recoil) = material_row(&mut h, control, stack, scratch, entrance.cutoff)?;
            h.advance(&row, recoil);
            count += 1;
            if index < capacity {
                write_row(index, row);
            }
            if let Some(code) = row.event.exit() {
                exit = code;
                break;
            }
        }
    }
    Ok(Outcome {
        state: h.state,
        count,
        exit,
        straggling_loss: h.straggling_loss,
        counters: h.counts(),
    })
}
