//! Exact per-electron SBETHE shell and BremsLib transport with ELSEPA,
//! screened-Rutherford or Mott elastic scattering, and opt-in mixed (class II)
//! ELSEPA transport with a random hinge. Opt-in detector-cone splitting
//! copies ELSEPA elastic events into the detector cone.
//!
//! Flight ordering follows the archived specialization at Ferrite
//! 56dc57a7607bb6fc78db136081ed79a12fab8113, transport_core/mod.rs and inputs.rs.
//! Scope is the ungrooved midpoint electron path with all three hazards.
//!
//! Validation: transport-midpoint-stopping
//! Validation: shell-soft-hard-transport
//! Validation: shell-secondary-transport
//! Validation: bremslib-radiative-partition
//! Validation: mixed-elastic-split
//! Validation: mixed-elastic-hinge
//! Validation: detector-cone-variance-reduction

mod models;

pub use models::{BremsElement, ChannelTable, Elastic, Layer, Mixed, Radiative, Shell};

use ferrite_rng::counter::stream_uniform;

use crate::{
    cone_split::{cone_split_event, event_key},
    cutoff_bound::cutoff_solve_idle,
    elsepa::Cursor,
    geometry::{Z_MAX, Z_MIN, prism_exit, rotate},
    hard_inelastic::soft_loss_sample_kev,
    mixed_elastic::{self, StepEnd},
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
    /// A mixed step ended without a hard event (`EVENT_DELTA`).
    Delta = 10,
    /// A mixed step's random hinge (`EVENT_SOFT_HINGE`).
    Hinge = 13,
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
    /// The analog outcome of an elastic event entered the detector cone
    /// (`cone_split.EXIT_CONE_SPLIT`).
    ConeSplit = 6,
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
    /// Detector-cone copies made, including any the caller did not keep.
    pub copies: usize,
}

pub struct Entrance {
    pub state: State,
    pub alive: bool,
    pub cutoff: f64,
    pub keys: [u64; 3],
    /// Detector-cone split key (`cone_split.split_stream_keys`); unused without a cone.
    pub split_key: u64,
}

/// Detector-cone splitting request: the unit axis, `cos` and `sin` of the
/// half-angle and the `[target_weight, E_min, u_ref]` policy.
pub struct Cone {
    pub axis: [f64; 3],
    pub cos_c: f64,
    pub sin_c: f64,
    pub policy: [f64; 3],
}

/// One weighted in-cone copy of an elastic event, at the event's position,
/// energy and clock, with the flight it ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitCopy {
    pub position: [f64; 3],
    pub direction: [f64; 3],
    pub energy: f64,
    pub clock: f64,
    pub weight: f64,
    pub flight: u64,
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
    pub cone: Option<Cone>,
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

/// The running mixed step: remaining length and distance to the hinge
/// (negative when none), full length, hazard bounds and what ends it.
struct MixedStep {
    left: f64,
    hinge: f64,
    length: f64,
    bounds: [f64; 3],
    end: StepEnd,
}

impl MixedStep {
    const IDLE: Self = Self {
        left: -1.0,
        hinge: -1.0,
        length: 0.0,
        bounds: [0.0; 3],
        end: StepEnd::Limit,
    };

    fn event(&self) -> Event {
        if self.hinge >= 0.0 {
            return Event::Hinge;
        }
        match self.end {
            StepEnd::Limit => Event::Delta,
            StepEnd::Elastic => Event::Elastic,
            StepEnd::Inelastic => Event::Shell,
            StepEnd::Radiative => Event::Photon,
        }
    }
}

struct History {
    split_key: u64,
    streams: [Stream; 3],
    mixed: MixedStep,
    state: State,
    straggling_loss: f64,
    flight: u64,
    substep: u64,
    elastic_cursor: Cursor,
    shell_hint: usize,
    stopping_hint: usize,
    moment_hint: usize,
}

impl History {
    fn counts(&self) -> [u64; 3] {
        self.streams.each_ref().map(|stream| stream.counter)
    }

    fn advance(&mut self, row: &Row, recoil: [f64; 3], mixed: bool) {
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
        if mixed {
            match row.event {
                // Fictitious for the hard processes: a hinge opens a new flight
                // with the clocks running; a delta continues the flight.
                Event::Hinge => {
                    self.state.direction = recoil;
                    self.mixed.hinge = -1.0;
                    self.flight += 1;
                    self.substep = 0;
                    return;
                }
                Event::Delta => {
                    // A rejected proposal has used up its clock.
                    let spent = match self.mixed.end {
                        StepEnd::Limit => None,
                        StepEnd::Elastic => Some(0),
                        StepEnd::Inelastic => Some(1),
                        StepEnd::Radiative => Some(2),
                    };
                    if let Some(index) = spent {
                        self.streams[index].remaining = -1.0;
                    }
                    self.mixed.left = -1.0;
                    self.substep += 1;
                    return;
                }
                // A hard event or surface ends the step.
                _ => self.mixed = MixedStep::IDLE,
            }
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
        let rate = layer.midpoint_stopping(
            0.5 * (initial + cutoff),
            &mut h.stopping_hint,
            &mut h.moment_hint,
            rad_scratch,
        )?;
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
    let rate = layer.midpoint_stopping(
        midpoint,
        &mut h.stopping_hint,
        &mut h.moment_hint,
        rad_scratch,
    )?;
    Ok(initial + step.length * rate)
}

fn elastic_direction(
    state: State,
    end_energy: f64,
    layer: &Layer<'_>,
    (rates, total): (&[f64], f64),
    chosen: Option<usize>,
    cursor: &mut Cursor,
    stream: &mut Stream,
) -> Result<([f64; 3], usize), Error> {
    let count = layer.elastic.len();
    if count == 0 {
        return Err(Error::ElasticTable);
    }
    let index = match chosen {
        Some(index) => index,
        None if count == 1 => 0,
        None => {
            let target = stream.uniform() * total;
            let mut cumulative = 0.0;
            rates[..count]
                .iter()
                .position(|rate| {
                    cumulative += *rate;
                    cumulative > target
                })
                .unwrap_or(count - 1)
        }
    };
    let uniform = stream.uniform();
    let azimuth = std::f64::consts::TAU * stream.uniform();
    let cosine = layer.elastic_cosine(index, end_energy, uniform, cursor)?;
    Ok((rotate(state.direction, cosine, azimuth), index))
}

/// What a detector cone did at one elastic event.
#[derive(Default)]
struct ConeEvent {
    copy: Option<([f64; 3], f64)>,
    killed: bool,
}

/// Partition an ELSEPA elastic event at the detector cone (`cone_split_event`):
/// an in-cone copy from the incident direction, and the primary ends when its
/// analog outcome lies in the cone. Draws use the event key, never the
/// transport streams; events below `E_min` stay analog.
fn split_at_cone(
    cone: &Cone,
    element: &Elastic<'_>,
    [incident, outgoing]: [[f64; 3]; 2],
    energy: f64,
    key: u64,
) -> Result<ConeEvent, Error> {
    let Elastic::Elsepa(element) = element else {
        return Ok(ConeEvent::default());
    };
    if energy < cone.policy[1] {
        return Ok(ConeEvent::default());
    }
    let (made, ox, oy, oz, weight) = cone_split_event(
        incident,
        cone.axis,
        cone.cos_c,
        cone.sin_c,
        cone.policy,
        key,
        energy,
        element.log_energy,
        &element.angles.cone_tables(),
        0,
        element.log_energy.len(),
    )
    .ok_or(Error::ElasticTable)?;
    let [nx, ny, nz] = cone.axis;
    Ok(ConeEvent {
        copy: made.then_some(([ox, oy, oz], weight)),
        killed: outgoing[0] * nx + outgoing[1] * ny + outgoing[2] * nz >= cone.cos_c,
    })
}

/// Plan a mixed step at its hazard bounds over the step's energy window
/// (PENELOPE Eqs. 4.96-4.98), with the hinge uniform on its length.
#[allow(clippy::too_many_arguments)]
fn plan_mixed(
    h: &mut History,
    layer: &Layer<'_>,
    mixed: &Mixed<'_>,
    cutoff: f64,
    (hard_radiative, soft_radiative): (f64, f64),
    rad_scratch: &mut [f64],
) -> Result<(), Error> {
    let energy = h.state.energy;
    let low = mixed_elastic::window_low(energy, mixed.c2, cutoff);
    let elastic = layer.hard_bound(low, energy)?;
    let inelastic = models::shell_bound(&layer.shell, low.ln(), energy.ln())?;
    let (_, radiative_low) =
        layer
            .radiative
            .moments(low * 1e3, rad_scratch, &mut h.moment_hint, || {
                (low * 1e3).ln()
            })?;
    let radiative = if radiative_low > hard_radiative {
        radiative_low
    } else {
        hard_radiative
    };
    let bounds = [elastic, inelastic, radiative];
    let distance = |depth: f64, bound: f64| {
        if bound > 0.0 {
            depth / bound
        } else {
            f64::INFINITY
        }
    };
    let stopping = layer.stopping(energy, &mut h.stopping_hint) - soft_radiative * 1e-3;
    let (length, end) = mixed_elastic::plan_step(
        [
            h.streams[0].remaining * 1e8 / elastic,
            distance(h.streams[1].remaining, inelastic),
            distance(h.streams[2].remaining, radiative),
        ],
        bounds,
        mixed_elastic::step_limit(mixed.limit, mixed.c2, energy, stopping),
    );
    h.mixed = MixedStep {
        left: length,
        hinge: length * h.streams[0].uniform(),
        length,
        bounds,
        end,
    };
    Ok(())
}

fn material_row(
    h: &mut History,
    control: &Control,
    stack: &Stack<'_>,
    scratch: &mut Scratch,
    cutoff: f64,
) -> Result<(Row, [f64; 3], ConeEvent), Error> {
    let state = h.state;
    let layer_id = stack
        .interfaces
        .partition_point(|&z| z <= state.position[2]);
    let layer = stack.layers.get(layer_id).ok_or(Error::Layer)?;
    let shell = layer.shell.rates(state.energy, &mut h.shell_hint)?;
    // Prepared soft and hard moments share the row's ELSEPA log and search.
    let (soft_radiative, hard_radiative) = layer.radiative.moments(
        state.energy * 1e3,
        &mut scratch.radiative,
        &mut h.moment_hint,
        || h.elastic_cursor.log_ev(state.energy),
    )?;
    // Draw all three clocks before the hinge, including on a resumed step.
    let elastic_depth = h.streams[0].depth();
    let hard_depth = h.streams[1].depth();
    let photon_depth = h.streams[2].depth();
    if let Some(mixed) = &layer.mixed
        && h.mixed.left < 0.0
        && layer.has_soft_part(state.energy, &mut h.elastic_cursor)?
    {
        plan_mixed(
            h,
            layer,
            mixed,
            cutoff,
            (hard_radiative, soft_radiative),
            &mut scratch.radiative,
        )?;
    }
    let thinned = layer.mixed.is_some() && h.mixed.left >= 0.0;
    let mut total = 0.0;
    let (mut step, mean_free_path, hard_hazard, photon_hazard) = if thinned {
        // Only the bounds enter a mixed row. Element selection uses end energy.
        let [elastic, hard, photon] = h.mixed.bounds;
        let step = Step {
            length: if h.mixed.hinge >= 0.0 {
                h.mixed.hinge
            } else {
                h.mixed.left
            },
            event: h.mixed.event(),
        };
        (step, 1e8 / elastic, hard, photon)
    } else {
        // Single scattering, including mixed panels with unit hard fraction.
        for (element, slot) in layer.elastic.iter().zip(&mut scratch.elastic) {
            *slot = element.rate(state.energy, &mut h.elastic_cursor);
            total += *slot;
        }
        let path = 1e8 / total;
        let mut step = Step {
            length: elastic_depth * path,
            event: Event::Elastic,
        };
        if shell.hazard > 0.0 {
            step.compete(hard_depth / shell.hazard, Event::Shell);
        }
        if hard_radiative > 0.0 {
            step.compete(photon_depth / hard_radiative, Event::Photon);
        }
        (step, path, shell.hazard, hard_radiative)
    };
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

    let mut chosen = None;
    if thinned && row.event == Event::Elastic {
        // One uniform accepts the proposal and picks the element, both at
        // the energy the event happens.
        let target = h.streams[0].uniform() * h.mixed.bounds[0];
        chosen = layer.hard_element(target, end)?;
        if chosen.is_none() {
            row.event = Event::Delta;
        }
    }
    let mut direction = state.direction;
    let mut cone = ConeEvent::default();
    match row.event {
        Event::Shell => {
            // A thinned proposal samples at the row's end, where it is accepted.
            let (rates, initial) = if thinned {
                (layer.shell.rates(end, &mut h.shell_hint)?, end)
            } else {
                (shell, state.energy)
            };
            match layer.shell.collide(
                rates,
                [initial, end, cutoff],
                direction,
                &mut h.streams[1],
                control.secondaries,
                thinned.then_some(hard_hazard),
            )? {
                None => row.event = Event::Delta,
                Some(collision) => {
                    row.hard_loss = collision.energy;
                    row.channel = collision.channel;
                    row.secondary = collision.secondary;
                    if collision.absorbed {
                        row.event = Event::Cutoff;
                    } else {
                        direction = rotate(direction, collision.cosine, collision.azimuth);
                    }
                }
            }
        }
        Event::Photon => match layer.radiative.emit(
            end * 1e3,
            &mut scratch.radiative,
            &mut h.streams[2],
            thinned.then_some(photon_hazard),
        )? {
            None => row.event = Event::Delta,
            Some((energy, atomic_number)) => {
                (row.photon_energy, row.photon_z) = (energy, atomic_number);
                if end - energy * 1e-3 <= cutoff {
                    row.event = Event::Cutoff;
                }
            }
        },
        Event::Elastic => {
            let index;
            (direction, index) = elastic_direction(
                state,
                end,
                layer,
                (&scratch.elastic, total),
                chosen,
                &mut h.elastic_cursor,
                &mut h.streams[0],
            )?;
            if let Some(policy) = &control.cone {
                cone = split_at_cone(
                    policy,
                    &layer.elastic[index],
                    [state.direction, direction],
                    end,
                    event_key(h.split_key, h.flight),
                )?;
            }
        }
        Event::Hinge => {
            let soft = layer.soft_rates(end)?;
            let cosine = mixed_elastic::hinge_cosine(h.mixed.length, soft, h.streams[0].uniform());
            let azimuth = std::f64::consts::TAU * h.streams[0].uniform();
            direction = rotate(direction, cosine, azimuth);
        }
        _ => {}
    }

    h.streams[0].debit(step.length / mean_free_path);
    h.streams[1].debit(step.length * hard_hazard);
    h.streams[2].debit(step.length * photon_hazard);
    if thinned {
        h.mixed.left = mixed_elastic::clamp_remaining(h.mixed.left - step.length);
        if h.mixed.hinge >= 0.0 {
            h.mixed.hinge = mixed_elastic::clamp_remaining(h.mixed.hinge - step.length);
        }
    }
    row.counters = h.counts();
    Ok((row, direction, cone))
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
    mut write_copy: impl FnMut(SplitCopy),
) -> Result<Outcome, Error> {
    let mut h = History {
        split_key: entrance.split_key,
        streams: entrance.keys.map(Stream::new),
        mixed: MixedStep::IDLE,
        state: entrance.state,
        straggling_loss: 0.0,
        flight: 0,
        substep: 0,
        elastic_cursor: Cursor::default(),
        shell_hint: usize::MAX,
        stopping_hint: usize::MAX,
        moment_hint: usize::MAX,
    };
    let mut count = 0;
    let mut copies = 0;
    let mut exit = Exit::NotEntered;
    if entrance.alive {
        exit = Exit::StepLimited;
        for index in 0..control.max_steps {
            let (row, recoil, cone) =
                material_row(&mut h, control, stack, scratch, entrance.cutoff)?;
            h.advance(&row, recoil, stack.layers[row.layer].mixed.is_some());
            count += 1;
            if index < capacity {
                write_row(index, row);
            }
            if let Some((direction, weight)) = cone.copy {
                copies += 1;
                write_copy(SplitCopy {
                    position: h.state.position,
                    direction,
                    energy: h.state.energy,
                    clock: h.state.clock,
                    weight,
                    flight: row.flight,
                });
            }
            if cone.killed {
                exit = Exit::ConeSplit;
                break;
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
        copies,
    })
}
