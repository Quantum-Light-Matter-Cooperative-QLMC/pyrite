//! Material flight reference extracted from Ferrite 56dc57a7607b
//! (transport_core/mod.rs, inputs.rs, and core_geometry.rs).
//!
//! Exact per-electron ELSEPA and midpoint SBETHE in an unbounded material.
//! This reference has no geometry, substeps, or competing hard processes.
//!
//! Validation: elsepa-elastic-sampling
//! Validation: sbethe-corrected-stopping
//! Validation: transport-midpoint-stopping

use ferrite_rng::counter::stream_uniform;

use crate::{
    elsepa::{self, Angles},
    stopping::{MC2_KEV, sbethe},
};

pub struct Element<'a> {
    pub log_energy: &'a [f64],
    pub log_rate: &'a [f64],
    pub angles: Angles<'a>,
}

pub struct Flight {
    pub length: f64,
    pub energy: f64,
    pub elapsed: f64,
    pub direction: [f64; 3],
    /// None means cutoff, before any elastic-event draws.
    pub element: Option<usize>,
    pub next_counter: u64,
}

pub struct History {
    pub rows: Vec<Flight>,
    pub count: usize,
    pub cutoff_stopped: bool,
}

pub struct Entrance {
    pub key: u64,
    pub energy: f64,
    pub cutoff: f64,
    pub direction: [f64; 3],
}

pub fn first_flight(
    key: u64,
    energy: f64,
    cutoff: f64,
    direction: [f64; 3],
    stopping: (&[f64], &[f64]),
    elements: &[Element<'_>],
) -> Option<Flight> {
    material_flight(
        &Entrance {
            key,
            energy,
            cutoff,
            direction,
        },
        0,
        stopping,
        elements,
        &mut vec![0.0; elements.len()],
    )
}

/// Report the required capacity while retaining only the prefix that fits.
/// An undersized result can be replayed with the original entrance and key.
pub fn material_history(
    mut entrance: Entrance,
    stopping: (&[f64], &[f64]),
    elements: &[Element<'_>],
    max_flights: usize,
    capacity: usize,
) -> Option<History> {
    let mut rates = vec![0.0; elements.len()];
    let mut rows = Vec::new();
    rows.try_reserve_exact(capacity.min(max_flights)).ok()?;
    let mut counter = 0;
    for count in 1..=max_flights {
        let row = material_flight(&entrance, counter, stopping, elements, &mut rates)?;
        let cutoff_stopped = row.element.is_none();
        entrance.energy = row.energy;
        entrance.direction = row.direction;
        counter = row.next_counter;
        if rows.len() < capacity {
            rows.push(row);
        }
        if cutoff_stopped {
            return Some(History {
                rows,
                count,
                cutoff_stopped,
            });
        }
    }
    Some(History {
        rows,
        count: max_flights,
        cutoff_stopped: false,
    })
}

fn material_flight(
    entrance: &Entrance,
    mut counter: u64,
    stopping: (&[f64], &[f64]),
    elements: &[Element<'_>],
    rates: &mut [f64],
) -> Option<Flight> {
    let Entrance {
        key,
        energy,
        cutoff,
        direction,
    } = *entrance;
    let loss = |e| sbethe(stopping.0, stopping.1, e);
    // Reuse the row-start rates during compound element selection, as in
    // current PyRITE. The archived per-electron core repeated those lookups.
    for (rate, el) in rates.iter_mut().zip(elements) {
        *rate = elsepa::rate(el.log_energy, el.log_rate, energy);
    }
    let total: f64 = rates.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let elastic_distance = -stream_uniform(key, counter).ln() * (1e8 / total);
    counter = counter.wrapping_add(1);
    let cutoff_distance = (cutoff - energy) / loss(0.5 * (energy + cutoff));
    if !cutoff_distance.is_finite() || cutoff_distance <= 0.0 {
        return None;
    }
    if cutoff_distance <= elastic_distance {
        return Some(Flight {
            length: cutoff_distance,
            energy: cutoff,
            elapsed: cutoff_distance / beta(0.5 * (energy + cutoff)),
            direction,
            element: None,
            next_counter: counter,
        });
    }
    let prediction = energy + elastic_distance * loss(energy);
    let end = energy + elastic_distance * loss(0.5 * (energy + prediction));
    let element = if rates.len() == 1 {
        0
    } else {
        let target = stream_uniform(key, counter) * total;
        counter = counter.wrapping_add(1);
        let mut cumulative = 0.0;
        rates
            .iter()
            .position(|rate| {
                cumulative += rate;
                cumulative > target
            })
            .unwrap_or(rates.len() - 1)
    };
    let cos_t = elements[element]
        .angles
        .cosine(end, stream_uniform(key, counter))?;
    let phi = std::f64::consts::TAU * stream_uniform(key, counter.wrapping_add(1));
    Some(Flight {
        length: elastic_distance,
        energy: end,
        elapsed: elastic_distance / beta(0.5 * (energy + end)),
        direction: rotate(direction, cos_t, phi),
        element: Some(element),
        next_counter: counter.wrapping_add(2),
    })
}

fn beta(energy: f64) -> f64 {
    let gamma = 1.0 + energy / MC2_KEV;
    (1.0 - 1.0 / (gamma * gamma)).sqrt()
}

fn rotate([dx, dy, dz]: [f64; 3], cos_t: f64, phi: f64) -> [f64; 3] {
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let (refx, refy) = if dx.abs() < 0.9 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let (ux, uy, uz) = (-dz * refy, dz * refx, dx * refy - dy * refx);
    let u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
    let (ux, uy, uz) = (ux / u_mag, uy / u_mag, uz / u_mag);
    let (wx, wy, wz) = (dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux);
    let (a, b) = (sin_t * phi.cos(), sin_t * phi.sin());
    let (x, y, z) = (
        cos_t * dx + a * ux + b * wx,
        cos_t * dy + a * uy + b * wy,
        cos_t * dz + a * uz + b * wz,
    );
    let mag = (x * x + y * y + z * z).sqrt();
    [x / mag, y / mag, z / mag]
}
