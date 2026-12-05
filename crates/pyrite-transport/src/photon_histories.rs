//! CPU generation waves and weighted ledgers from `photon_histories.py`.
//!
//! Validation: photon-history-queue, photon-scene-navigation

use pyrite_reference::{Site, fma, libm_cos, libm_sin};

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::PI;

use pyrite_rng::counter::address;
use pyrite_rng::generator::Generator;
use pyrite_rng::philox::Philox;

use crate::pair_production::{PairError, sample_pair};
use crate::photoelectric::{PhotoelectricError, PhotoelectricTables, sample_photoelectric};
use crate::photon_navigation::{
    Coefficients, FirstInteractions, Flights, Layer, PhotonBox, Rays, scene_first_interactions,
};
use crate::photon_sampling::{M_E_EV, PhotonError};
use crate::photon_scattering::{ComptonShells, sample_compton, sample_rayleigh};
use crate::relaxation::{Cascade, Daughters, RelaxationError, Shell, sample_relaxation_cascade};

const CHANNELS: usize = 5;
const PHOTON_HISTORY_SALT: u64 = 0x5BE0_CD19_137E_2179;
const ELECTRON: i64 = 0;
const POSITRON: i64 = 1;
const RELAXATION_CHANNEL: i64 = CHANNELS as i64;

type Vector = [f64; 3];
type Rng = Generator<Philox>;

/// Errors raised in `track_photon_histories` and its conditional samplers.
#[derive(Debug)]
pub enum HistoryError {
    /// Navigation and scattering errors.
    Photon(PhotonError),
    /// Photoelectron and its cascade errors.
    Photoelectric(PhotoelectricError),
    /// Compton vacancy and ledger summation errors.
    Relaxation(RelaxationError),
    /// Pair-kinematics errors.
    Pair(PairError),
    /// Index of a Python table-loading exception, raised when the table is used.
    Table(usize),
    /// A draw prefix could not be allocated.
    Memory,
}

impl From<PhotonError> for HistoryError {
    fn from(error: PhotonError) -> Self {
        Self::Photon(error)
    }
}

impl From<RelaxationError> for HistoryError {
    fn from(error: RelaxationError) -> Self {
        Self::Relaxation(error)
    }
}

impl From<PhotoelectricError> for HistoryError {
    fn from(error: PhotoelectricError) -> Self {
        Self::Photoelectric(error)
    }
}

impl From<PairError> for HistoryError {
    fn from(error: PairError) -> Self {
        Self::Pair(error)
    }
}

/// A staged table or index into the Python packer's saved exceptions.
pub type Staged<T> = Result<T, usize>;

fn table<T>(value: &Staged<T>) -> Result<&T, HistoryError> {
    value.as_ref().map_err(|&index| HistoryError::Table(index))
}

/// A section of `materials.photon_cross_sections` or `photon_differential`.
#[derive(Clone, Copy)]
pub struct Knots<'a> {
    /// Ascending energy or momentum-transfer nodes, including repeated edges.
    pub x: &'a [f64],
    /// Cross sections or scattering factors on the same nodes.
    pub y: &'a [f64],
}

impl Knots<'_> {
    // photon_cross_sections._interpolate: the separate array operations round
    // independently. This is ENDF lin-lin, including the final interval and
    // the post-edge value at repeated knots, rather than np.interp.
    fn rate(self, energy: f64) -> Result<f64, PhotonError> {
        let Some((&first, _)) = self.x.split_first() else {
            return Err(PhotonError::Index("empty photon cross-section table"));
        };
        if energy < first {
            return Ok(0.0);
        }
        if self.x.len() == 1 {
            return Ok(f64::NAN);
        }
        let i = (self.x.partition_point(|&x| x <= energy).saturating_sub(1)).min(self.x.len() - 2);
        Ok(self.y[i]
            + (energy - self.x[i]) / (self.x[i + 1] - self.x[i]) * (self.y[i + 1] - self.y[i]))
    }

    fn validate(self) -> Result<(), PhotonError> {
        if self.x.len() != self.y.len() {
            return Err(PhotonError::Value(
                "photon knot and value counts must match",
            ));
        }
        Ok(())
    }
}

/// The EPDL `PhotoionizationSubshell` columns used by `sample_photoelectric`.
pub struct PhotoShell<'a> {
    /// ENDF vacancy designator.
    pub designator: i64,
    /// EPDL binding energy [eV], checked against EADL on absorption.
    pub binding_ev: f64,
    /// Energy-dependent subshell cross section.
    pub rates: Knots<'a>,
}

/// The supplied `EADLRelaxation` data for a scene element.
pub struct Relaxation {
    /// Atomic number attached to the relaxation record.
    pub atomic_number: i64,
    /// Shells in parent-before-daughter cascade order.
    pub shells: Vec<Shell>,
}

/// Python-built material data shared by all regions containing this element.
pub struct Element<'a> {
    /// The atomic number used by `pair_production.sample_pair`.
    pub atomic_number: i64,
    /// EPDL sections in `PHOTON_CHANNEL_ORDER`.
    pub rates: Staged<[Knots<'a>; CHANNELS]>,
    /// EPDL coherent form factors.
    pub coherent: Staged<Knots<'a>>,
    /// EPDL incoherent scattering function.
    pub incoherent: Staged<Knots<'a>>,
    /// `compton_profiles.ComptonShells` from the default EADL/profile tables.
    pub compton: Staged<ComptonShells<'a>>,
    /// EPDL subshell cross sections in table order.
    pub photoelectric: Staged<Vec<PhotoShell<'a>>>,
    /// EADL cascade data from the selected Python relaxation loader.
    pub relaxation: Staged<Relaxation>,
}

impl Element<'_> {
    fn validate(&self) -> Result<(), PhotonError> {
        for knots in self
            .rates
            .iter()
            .flatten()
            .chain(&self.coherent)
            .chain(&self.incoherent)
            .chain(
                self.photoelectric
                    .iter()
                    .flatten()
                    .map(|shell| &shell.rates),
            )
        {
            knots.validate()?;
        }
        if let Ok(shells) = &self.compton {
            let size = shells.designators.len();
            if [
                shells.electrons,
                shells.binding_energy_ev,
                shells.profile_j0_au,
            ]
            .iter()
            .any(|column| column.len() != size)
            {
                return Err(PhotonError::Value(
                    "Compton shell column lengths must match",
                ));
            }
        }
        Ok(())
    }
}

/// A scene composition entry as read by `photon_navigation._coefficients`.
pub type Component = (usize, f64);

/// The region arguments of `track_photon_histories`, in navigation order.
pub struct Scene<'a> {
    /// Target layers.
    pub layers: &'a [Layer],
    /// Filter boxes.
    pub boxes: &'a [PhotonBox],
    /// Ordered element-index and number-density rows for layers, then boxes.
    pub compositions: &'a [Vec<Component>],
    /// Tables indexed by the composition entries.
    pub elements: &'a [Element<'a>],
    /// Target width and height [Å]; both absent for infinite slabs.
    pub footprint: [Option<f64>; 2],
    /// Optional absorbing detector.
    pub aperture: Option<Aperture>,
}

/// The validated sample-frame fields of `photon_histories.PhotonAperture`.
pub struct Aperture {
    /// Detector center [Å].
    pub center: Vector,
    /// Local x and y axes followed by their cross-product normal.
    pub axes: [Vector; 3],
    /// Half widths along x and y [Å].
    pub half: [f64; 2],
}

impl Aperture {
    fn dot(site: Site, a: Vector, b: Vector) -> f64 {
        fma(
            site,
            a[2],
            b[2],
            fma(site, a[1], b[1], fma(site, a[0], b[0], 0.0)),
        )
    }

    fn forward(&self, p: Photon) -> Option<f64> {
        let normal = self.axes[2];
        let facing = Self::dot(Site::BlasGemv, p.direction, normal);
        if facing <= 0.0 {
            return None;
        }
        let offset = std::array::from_fn(|i| self.center[i] - p.position[i]);
        let distance = Self::dot(Site::BlasGemv, offset, normal) / facing;
        (distance.is_finite() && distance > 0.0).then_some(distance)
    }

    fn local(&self, p: Photon, distance: f64, singleton: bool) -> Option<[f64; 2]> {
        let hit = point(p, distance);
        let offset = std::array::from_fn(|i| hit[i] - self.center[i]);
        let site = if singleton {
            Site::BlasGemv
        } else {
            Site::BlasGemm
        };
        let local = std::array::from_fn(|i| {
            let value = Self::dot(site, offset, self.axes[i]);
            if singleton { value } else { value + 0.0 }
        });
        (local[0].abs() <= self.half[0] && local[1].abs() <= self.half[1]).then_some(local)
    }
}

/// One validated source row of `track_photon_histories`.
pub struct Source {
    /// Source point [Å].
    pub position: Vector,
    /// Unit flight direction.
    pub direction: Vector,
    /// Incident energy [eV].
    pub energy: f64,
    /// Positive statistical weight.
    pub weight: f64,
    /// Primary history label.
    pub history: i64,
    /// Source event label.
    pub event: i64,
    /// Optional explicit `stream_key`.
    pub key: Option<u64>,
    /// Source kind label, including unsigned inputs above int64.
    pub kind: i128,
}

/// Queue limits from `track_photon_histories`.
pub struct Options {
    /// Seed used by `photon_stream_key`.
    pub seed: u64,
    /// Photon daughters at or below this energy deposit locally [eV].
    pub photon_cutoff: f64,
    /// Electron daughters at or below this energy deposit locally [eV].
    pub electron_cutoff: f64,
    /// Reaching this generation books unresolved energy.
    pub max_generations: usize,
}

impl Options {
    fn relaxation_cutoff(&self) -> f64 {
        self.photon_cutoff.min(self.electron_cutoff)
    }
}

/// Common particle fields in `_Photon`, exits and charged handoffs.
#[derive(Clone, Copy)]
pub struct Photon {
    /// Last interaction point or source position [Å].
    pub position: Vector,
    /// Sample-frame direction.
    pub direction: Vector,
    /// Photon or charged kinetic energy [eV].
    pub energy: f64,
    /// Statistical weight inherited from the source.
    pub weight: f64,
    /// Source `history_id`.
    pub history: i64,
    /// Lineage key.
    pub key: u64,
    /// Source kind label.
    pub kind: i128,
    /// Number of generations since the source.
    pub generation: i64,
}

impl Photon {
    fn daughter(self, ordinal: usize, position: Vector, direction: Vector, energy: f64) -> Self {
        Self {
            position,
            direction,
            energy,
            key: address(self.key, ordinal as u64),
            generation: self.generation + 1,
            ..self
        }
    }
}

/// One row of `PhotonHistories.exits`.
pub struct Exit {
    /// Escaped or detected photon.
    pub photon: Photon,
    /// Aperture precedes the next collision.
    pub detected: bool,
    /// Forward aperture coordinates or NaNs [Å].
    pub local: [f64; 2],
}

/// One row of `PhotonHistories.charged`.
pub struct Charged {
    /// Charged particle's phase space and lineage fields.
    pub particle: Photon,
    /// Electron (0) or positron (1).
    pub species: i64,
    /// Producing interaction channel.
    pub channel: i64,
}

/// One row of `PhotonHistories.interactions`.
pub struct Interaction {
    /// Incident photon at the sampled collision point.
    pub photon: Photon,
    /// Region index, layers then boxes.
    pub layer: i64,
    /// Element index within the chosen composition.
    pub element: i64,
    /// Index in `PHOTON_CHANNEL_ORDER`.
    pub channel: i64,
}

/// Energy columns of `PhotonHistories.ledger` in the Python assembly order.
pub const LEDGER_COLUMNS: [&str; 9] = [
    "incident_eV",
    "escaped_eV",
    "detected_eV",
    "deposited_eV",
    "terminal_binding_eV",
    "transition_defect_eV",
    "charged_kinetic_eV",
    "positron_rest_eV",
    "unresolved_eV",
];

#[derive(Clone, Copy)]
enum Term {
    Incident,
    Escaped,
    Detected,
    Deposited,
    TerminalBinding,
    TransitionDefect,
    ChargedKinetic,
    PositronRest,
    Unresolved,
}

/// Rust rows and summed ledger columns for `photon_histories._assemble`.
pub struct Histories {
    /// Escaped and detected photon records, in generation and active order.
    pub exits: Vec<Exit>,
    /// Charged records, in collision and daughter order.
    pub charged: Vec<Charged>,
    /// Interactions, in generation and active order.
    pub interactions: Vec<Interaction>,
    /// Sorted unique primary histories.
    pub history_ids: Vec<i64>,
    /// Energy terms per primary history, in `LEDGER_COLUMNS` order.
    pub ledger: [Vec<f64>; LEDGER_COLUMNS.len()],
}

#[derive(Default)]
struct Queue {
    pending: Vec<Photon>,
    exits: Vec<Exit>,
    charged: Vec<Charged>,
    interactions: Vec<Interaction>,
    terms: BTreeMap<i64, [Vec<f64>; LEDGER_COLUMNS.len()]>,
}

impl Queue {
    fn book(&mut self, term: Term, parent: Photon, energy: f64) {
        self.terms.entry(parent.history).or_default()[term as usize].push(parent.weight * energy);
    }

    fn photon(&mut self, options: &Options, parent: Photon, daughter: Photon) {
        if daughter.energy <= options.photon_cutoff {
            self.book(Term::Deposited, parent, daughter.energy);
        } else {
            self.pending.push(daughter);
        }
    }

    fn particle(
        &mut self,
        options: &Options,
        species: i64,
        channel: i64,
        parent: Photon,
        particle: Photon,
    ) {
        if species == ELECTRON && particle.energy <= options.electron_cutoff {
            self.book(Term::Deposited, parent, particle.energy);
        } else {
            self.book(Term::ChargedKinetic, parent, particle.energy);
            self.charged.push(Charged {
                particle,
                species,
                channel,
            });
        }
    }

    fn emit_relaxation(
        &mut self,
        options: &Options,
        parent: Photon,
        cascade: Cascade,
        rng: &mut Rng,
        first: usize,
    ) {
        for (index, transition) in cascade.transitions.into_iter().enumerate() {
            let daughter = parent.daughter(
                first + index,
                parent.position,
                isotropic(rng),
                transition.energy_ev,
            );
            match transition.daughters {
                Daughters::Radiative(_) => self.photon(options, parent, daughter),
                Daughters::Auger(_, _) => {
                    self.particle(options, ELECTRON, RELAXATION_CHANNEL, parent, daughter);
                }
            }
        }
        self.book(Term::TerminalBinding, parent, cascade.budget[3]);
        self.book(Term::TransitionDefect, parent, cascade.budget[4]);
    }

    fn assemble(self) -> Result<Histories, HistoryError> {
        let mut ledger = std::array::from_fn(|_| Vec::with_capacity(self.terms.len()));
        for (column, output) in ledger.iter_mut().enumerate() {
            for terms in self.terms.values() {
                output.push(fsum(&terms[column])?);
            }
        }
        Ok(Histories {
            exits: self.exits,
            charged: self.charged,
            interactions: self.interactions,
            history_ids: self.terms.into_keys().collect(),
            ledger,
        })
    }
}

/// `photon_histories._isotropic`, whose `np.cos`/`np.sin` call libm apart.
fn isotropic(rng: &mut Rng) -> Vector {
    let cosine = 1.0 - 2.0 * rng.random();
    let azimuth = 2.0 * PI * rng.random();
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    [sine * libm_cos(azimuth), sine * libm_sin(azimuth), cosine]
}

fn point(p: Photon, distance: f64) -> Vector {
    std::array::from_fn(|i| p.position[i] + distance * p.direction[i])
}

const UNIFORM_EXHAUSTED: PhotonError =
    PhotonError::Value("photon uniform sequence exhausted or contains a non-scalar");
const CASCADE_EXHAUSTED: PhotonError =
    PhotonError::Value("uniform sequence exhausted before the relaxation cascade ended");

fn exhausted(error: &HistoryError) -> bool {
    matches!(
        error,
        HistoryError::Photon(UNIFORM_EXHAUSTED)
            | HistoryError::Relaxation(RelaxationError::Photon(CASCADE_EXHAUSTED))
            | HistoryError::Photoelectric(PhotoelectricError::Sampling(RelaxationError::Photon(
                UNIFORM_EXHAUSTED
            )))
    )
}

// The standalone samplers accept a slice. Extend a prefix from a cloned
// stream only on exhaustion, then advance the live stream by the used draws.
fn sample<T>(
    rng: &mut Rng,
    mut run: impl FnMut(&[f64]) -> Result<(T, usize), HistoryError>,
) -> Result<T, HistoryError> {
    let mut tape_rng = rng.clone();
    let mut tape = Vec::new();
    let mut additional = 16;
    loop {
        tape.try_reserve(additional)
            .map_err(|_| HistoryError::Memory)?;
        tape.extend((0..additional).map(|_| tape_rng.random()));
        match run(&tape) {
            Ok((event, used)) => {
                for _ in 0..used {
                    rng.random();
                }
                return Ok(event);
            }
            Err(error) if exhausted(&error) => additional = tape.len(),
            Err(error) => return Err(error),
        }
    }
}

fn photoabsorb(
    queue: &mut Queue,
    options: &Options,
    parent: Photon,
    element: &Element<'_>,
    rng: &mut Rng,
) -> Result<(), HistoryError> {
    let relaxation = table(&element.relaxation)?;
    if element.atomic_number != relaxation.atomic_number {
        return Err(PhotonError::Value(
            "photoelectric element does not match the EADL relaxation data",
        )
        .into());
    }
    let shells = table(&element.photoelectric)?;
    let rates = shells
        .iter()
        .map(|s| Ok((s.designator, s.rates.rate(parent.energy)?)))
        .collect::<Result<Vec<_>, PhotonError>>()?;
    let epdl_bindings: Vec<_> = shells
        .iter()
        .map(|s| (s.designator, s.binding_ev))
        .collect();
    let tables = PhotoelectricTables {
        atomic_number: element.atomic_number,
        relaxation_atomic_number: relaxation.atomic_number,
        shells: &relaxation.shells,
        rates: &rates,
        epdl_bindings: &epdl_bindings,
    };
    let event = sample(rng, |draws| {
        let event = sample_photoelectric(
            &tables,
            parent.energy,
            &parent.direction,
            options.relaxation_cutoff(),
            draws,
        )?;
        let used = event.draws_used;
        Ok((event, used))
    })?;
    let electron = parent.daughter(0, parent.position, event.direction, event.energy_ev);
    queue.particle(options, ELECTRON, 0, parent, electron);
    queue.emit_relaxation(options, parent, event.cascade, rng, 1);
    Ok(())
}

fn compton(
    queue: &mut Queue,
    options: &Options,
    parent: Photon,
    element: &Element<'_>,
    rng: &mut Rng,
) -> Result<(), HistoryError> {
    let relaxation = table(&element.relaxation)?;
    let factor = table(&element.incoherent)?;
    let shells = table(&element.compton)?;
    let event = sample(rng, |draws| {
        let event = sample_compton(
            factor.x,
            factor.y,
            shells,
            parent.energy,
            &parent.direction,
            draws,
        )?;
        let used = event.draws_used;
        Ok((event, used))
    })?;
    let photon = parent.daughter(
        0,
        parent.position,
        event.photon_direction,
        event.photon_energy_ev,
    );
    queue.photon(options, parent, photon);
    let direction = event
        .electron_direction
        .ok_or(PhotonError::Value("missing Compton recoil direction"))?;
    let electron = parent.daughter(1, parent.position, direction, event.electron_energy_ev);
    queue.particle(options, ELECTRON, 2, parent, electron);
    let binding = relaxation
        .shells
        .iter()
        .rev()
        .find(|s| s.designator == event.subshell_designator)
        .map(|s| s.binding_ev);
    if binding != Some(event.binding_energy_ev) {
        return Err(PhotonError::Value(
            "Compton vacancy binding does not match the EADL relaxation data",
        )
        .into());
    }
    let cascade = sample(rng, |draws| {
        let cascade = sample_relaxation_cascade(
            &relaxation.shells,
            event.subshell_designator,
            options.relaxation_cutoff(),
            draws,
        )?;
        let used = cascade.transitions.len();
        Ok((cascade, used))
    })?;
    queue.emit_relaxation(options, parent, cascade, rng, 2);
    Ok(())
}

fn interact(
    queue: &mut Queue,
    options: &Options,
    parent: Photon,
    element: &Element<'_>,
    channel: i64,
    rng: &mut Rng,
) -> Result<(), HistoryError> {
    match channel {
        0 => photoabsorb(queue, options, parent, element, rng)?,
        1 => {
            let form = table(&element.coherent)?;
            let event = sample(rng, |draws| {
                let event =
                    sample_rayleigh(form.x, form.y, parent.energy, &parent.direction, draws)?;
                let used = event.draws_used;
                Ok((event, used))
            })?;
            let daughter = parent.daughter(
                0,
                parent.position,
                event.photon_direction,
                event.photon_energy_ev,
            );
            queue.photon(options, parent, daughter);
        }
        2 => compton(queue, options, parent, element, rng)?,
        _ => {
            let pair = sample_pair(parent.energy, element.atomic_number, parent.direction, rng)?;
            queue.book(Term::PositronRest, parent, 2.0 * M_E_EV);
            let electron = parent.daughter(
                0,
                parent.position,
                pair.electron_direction,
                pair.electron_ev,
            );
            let positron = parent.daughter(
                1,
                parent.position,
                pair.positron_direction,
                pair.positron_ev,
            );
            queue.particle(options, ELECTRON, channel, parent, electron);
            queue.particle(options, POSITRON, channel, parent, positron);
        }
    }
    Ok(())
}

fn coefficients(
    energies: &[f64],
    composition: &[Component],
    elements: &[Element<'_>],
) -> Result<Vec<f64>, HistoryError> {
    let mut rates = Vec::new();
    if energies.is_empty() {
        return Ok(rates);
    }
    rates.resize(energies.len() * composition.len() * CHANNELS, 0.0);
    let columns = composition.len() * CHANNELS;
    for (slot, &(element, density)) in composition.iter().enumerate() {
        let sections = table(&elements[element].rates)?;
        for (rates, &energy) in rates.chunks_exact_mut(columns).zip(energies) {
            for (channel, knots) in sections.iter().enumerate() {
                rates[slot * CHANNELS + channel] = density * knots.rate(energy)?;
            }
        }
    }
    if rates.iter().any(|&rate| !rate.is_finite() || rate < 0.0) {
        return Err(
            PhotonError::Value("photon cross sections must be finite and non-negative").into(),
        );
    }
    Ok(rates)
}

fn flight(
    active: &[Photon],
    scene: &Scene<'_>,
    rngs: &mut [Rng],
) -> Result<FirstInteractions, HistoryError> {
    let origins: Vec<_> = active.iter().map(|p| p.position).collect();
    let directions: Vec<_> = active.iter().map(|p| p.direction).collect();
    let energies: Vec<_> = active.iter().map(|p| p.energy).collect();
    let uniforms: Vec<_> = rngs
        .iter_mut()
        .map(|rng| [rng.random(), rng.random()])
        .collect();
    let rates = scene
        .compositions
        .iter()
        .map(|composition| coefficients(&energies, composition, scene.elements))
        .collect::<Result<Vec<_>, _>>()?;
    let views: Vec<_> = rates
        .iter()
        .zip(scene.compositions)
        .map(|(values, composition)| Coefficients {
            rows: active.len(),
            columns: composition.len() * CHANNELS,
            values,
        })
        .collect();
    let flights = Flights {
        rays: Rays::new(&origins, &directions)?,
        energies: &energies,
        uniforms: &uniforms,
    };
    Ok(scene_first_interactions(
        &flights,
        scene.layers,
        scene.boxes,
        &views,
        scene.footprint[0],
        scene.footprint[1],
    )?)
}

fn score_exits(
    queue: &mut Queue,
    active: &[Photon],
    flight: &FirstInteractions,
    aperture: Option<&Aperture>,
) -> Vec<bool> {
    let forward: Vec<_> = active
        .iter()
        .map(|&p| aperture.and_then(|a| a.forward(p)))
        .collect();
    let singleton = forward.iter().filter(|d| d.is_some()).count() == 1;
    active
        .iter()
        .zip(&flight.distance)
        .zip(forward)
        .map(|((&p, &collision), distance)| {
            let hit = aperture.zip(distance).and_then(|(aperture, distance)| {
                aperture
                    .local(p, distance, singleton)
                    .map(|local| (distance, local))
            });
            let detected = hit.is_some_and(|(distance, _)| distance < collision);
            if !detected && collision.is_finite() {
                return true;
            }
            let term = if detected {
                Term::Detected
            } else {
                Term::Escaped
            };
            queue.book(term, p, p.energy);
            queue.exits.push(Exit {
                photon: p,
                detected,
                local: hit.map_or([f64::NAN; 2], |(_, local)| local),
            });
            false
        })
        .collect()
}

fn collisions(
    queue: &mut Queue,
    active: &[Photon],
    flight: &FirstInteractions,
    collided: &[bool],
    scene: &Scene<'_>,
    options: &Options,
    rngs: &mut [Rng],
) -> Result<(), HistoryError> {
    for (i, (&photon, rng)) in active.iter().zip(rngs).enumerate() {
        if !collided[i] {
            continue;
        }
        let (layer, element, channel) = (flight.layer[i], flight.element[i], flight.channel[i]);
        let &(index, _) = scene
            .compositions
            .get(layer as usize)
            .and_then(|composition| composition.get(element as usize))
            .ok_or(PhotonError::Index(
                "selected photon composition index is out of bounds",
            ))?;
        let parent = Photon {
            position: point(photon, flight.distance[i]),
            ..photon
        };
        queue.interactions.push(Interaction {
            photon: parent,
            layer,
            element,
            channel,
        });
        interact(queue, options, parent, &scene.elements[index], channel, rng)?;
    }
    Ok(())
}

fn roots(queue: &mut Queue, sources: &[Source], seed: u64) -> Result<(), PhotonError> {
    let mut explicit = HashSet::new();
    let mut labels = HashSet::new();
    for source in sources {
        let key = if let Some(key) = source.key {
            if !explicit.insert(key) {
                return Err(PhotonError::Value("stream keys must be unique"));
            }
            key
        } else {
            if !labels.insert((source.history, source.event)) {
                return Err(PhotonError::Value(
                    "(history_id, event_id) pairs must be unique",
                ));
            }
            address(
                address(seed ^ PHOTON_HISTORY_SALT, source.history as u64),
                source.event as u64,
            )
        };
        let photon = Photon {
            position: source.position,
            direction: source.direction,
            energy: source.energy,
            weight: source.weight,
            history: source.history,
            key,
            kind: source.kind,
            generation: 0,
        };
        queue.book(Term::Incident, photon, photon.energy);
        queue.pending.push(photon);
    }
    Ok(())
}

/// `photon_histories.track_photon_histories` for a validated CPU scene.
///
/// Validation: photon-history-queue, photon-scene-navigation
pub fn track(
    sources: &[Source],
    scene: &Scene<'_>,
    options: &Options,
) -> Result<Histories, HistoryError> {
    if scene.compositions.len() != scene.layers.len() + scene.boxes.len()
        || scene
            .compositions
            .iter()
            .flatten()
            .any(|&(i, _)| i >= scene.elements.len())
    {
        return Err(PhotonError::Value("invalid photon scene table indices").into());
    }
    for element in scene.elements {
        element.validate()?;
    }
    let mut queue = Queue::default();
    roots(&mut queue, sources, options.seed)?;
    while !queue.pending.is_empty() {
        let mut active = std::mem::take(&mut queue.pending);
        active.retain(|&p| {
            if p.generation as usize >= options.max_generations {
                queue.book(Term::Unresolved, p, p.energy);
                false
            } else {
                true
            }
        });
        let mut rngs: Vec<_> = active
            .iter()
            .map(|p| Rng::new(Philox::from_key(p.key.into())))
            .collect();
        let flights = flight(&active, scene, &mut rngs)?;
        let collided = score_exits(&mut queue, &active, &flights, scene.aperture.as_ref());
        collisions(
            &mut queue, &active, &flights, &collided, scene, options, &mut rngs,
        )?;
    }
    queue.assemble()
}

// Same CPython two-sum partials and final half-even correction as the
// relaxation energy budget. The ledger also accepts infinities and NaNs.
fn fsum(values: &[f64]) -> Result<f64, RelaxationError> {
    let mut partials = Vec::<f64>::new();
    let mut infinite = 0.0;
    let mut special = 0.0;
    for &original in values {
        let mut x = original;
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if !x.is_finite() {
            if original.is_finite() {
                return Err(RelaxationError::SumOverflow);
            }
            if original.is_infinite() {
                infinite += original;
            }
            special += original;
            partials.clear();
        } else if x != 0.0 {
            partials.push(x);
        }
    }
    if special != 0.0 {
        if infinite.is_nan() {
            return Err(PhotonError::Value("-inf + inf in fsum").into());
        }
        return Ok(special);
    }
    let mut hi = partials.pop().unwrap_or(0.0);
    while let Some(x) = partials.pop() {
        let previous = hi;
        hi = previous + x;
        let lo = x - (hi - previous);
        if lo != 0.0 {
            if partials
                .last()
                .is_some_and(|&next| (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0))
            {
                let twice = lo * 2.0;
                let rounded = hi + twice;
                if rounded - hi == twice {
                    hi = rounded;
                }
            }
            break;
        }
    }
    Ok(hi)
}
