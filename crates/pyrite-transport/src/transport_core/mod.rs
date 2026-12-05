//! Exact CPU histories from `cores.make_cpu_transport_core`, grooved or not.
//!
//! Validation: energy-controlled-propagation
//! Validation: energy-loss-straggling
//! Validation: transport-midpoint-stopping
//! Validation: sbethe-corrected-stopping
//! Validation: gpu-transport-core, blazed-groove-geometry
//! Validation: mixed-elastic-split
//! Validation: mixed-elastic-hinge
//! Validation: shell-secondary-transport
//! Validation: shell-soft-hard-transport
//! Validation: detector-cone-variance-reduction

mod inputs;
mod parallel;

pub use inputs::*;

use crate::cone_split::{cone_split_event, event_key};
use crate::core_geometry::{
    X_MIN, Y_MAX, Z_MAX, Z_MIN, first_prism_exit_scalar, first_surface_event_scalar,
    groove_reentry_scalar, rotate_direction_scalar, searchsorted_right_scalar,
};
use crate::cutoff_bound::{
    cutoff_solve_idle, lut_cutoff_bound, sbethe_cutoff_bound, widen_cutoff_bound,
};
use crate::hard_inelastic::{log_grid_frac_hinted, sample_hard_collision, soft_loss_sample_kev};
use crate::kinematics::beta_from_keV_scalar;
use crate::lut::{lut_index_frac_scalar, lut_lerp_1d, lut_lerp_2d, lut_lerp_3d};
use crate::mixed_elastic::{
    MIXED_STEP_LOSS_MARGIN, STEP_END_ELASTIC, STEP_END_INELASTIC, STEP_END_LIMIT,
    STEP_END_RADIATIVE, grid_rate_bound, hinge_direction, layer_hard_rate_bound, layer_soft_rates,
    mixed_hard_element, mixed_hard_quantile_scalar, plan_mixed_step,
};
use crate::moment_lookup::MomentTable;
use crate::radiative::{py_max, py_min};
use crate::scattering::sample_cos_theta_from_alpha;
use crate::straggling::{sample_compound, urban_flight_key, urban_stream_key};
use pyrite_rng::counter::stream_uniform;

const EPS: f64 = 1e-6;
const EXIT_CUTOFF_STOPPED: i8 = 0;
const EXIT_BACKSCATTERED: i8 = 1;
const EXIT_TRANSMITTED: i8 = 2;
const EXIT_SIDE: i8 = 3;
const EXIT_STEP_LIMITED: i8 = 4;
const EXIT_NOT_ENTERED: i8 = 5;
/// Primary terminated at a cone-entering elastic event (`EXIT_CONE_SPLIT`).
const EXIT_CONE_SPLIT: i8 = 6;

const EVENT_ELASTIC: i8 = 0;
const EVENT_SUBSTEP: i8 = 1;
const EVENT_LAYER_BOUNDARY: i8 = 2;
const EVENT_GROOVE_SURFACE: i8 = 3;
const EVENT_EXIT_TOP: i8 = 4;
const EVENT_EXIT_BOTTOM: i8 = 5;
const EVENT_EXIT_SIDE: i8 = 6;
const EVENT_CUTOFF: i8 = 7;
const EVENT_HARD_INELASTIC: i8 = 8;
const EVENT_HARD_RADIATIVE: i8 = 9;
/// A mixed step ended at its limit with no hard event (`EVENT_DELTA`).
const EVENT_DELTA: i8 = 10;
/// A mixed-transport random hinge (`EVENT_SOFT_HINGE`).
const EVENT_SOFT_HINGE: i8 = 13;

fn divide(numerator: f64, denominator: f64) -> Result<f64, CoreError> {
    nonzero(denominator)?;
    Ok(numerator / denominator)
}

fn nonzero(value: f64) -> Result<(), CoreError> {
    if value == 0.0 {
        return Err(CoreError::ZeroDivision);
    }
    Ok(())
}

/// Run the ported specializations of `make_cpu_transport_core.body`.
///
/// The per-electron specialization writes batch-local counts; lockstep returns
/// [`Counts::Plain`] (row count followed by back, transmitted, side, cutoff
/// and remaining counts) or [`Counts::Grooved`] (with the vacuum-leg count
/// after the row count) when the grooved axis is on. The `lut`, `inelastic`,
/// `radiative`, `grooved`, `cone_split` and `mixed` axes must each be given
/// together with their tables, and nothing else.
/// `written` holds one written-row count per batch history, or one count
/// for the entire lockstep run, including when transport returns an error.
/// `threads` caps Rayon workers for per-electron batches.
///
/// # Errors
/// Returns an error for invalid indices, unsupported axes, zero denominators,
/// lockstep segment exhaustion, a grooved surface-event limit, or a radiative
/// kernel's `ValueError`. Completed mutations are retained.
#[allow(clippy::too_many_arguments)]
pub fn run(
    axes: CoreAxes,
    schedule: Schedule<'_>,
    control: Control,
    geometry: Geometry<'_>,
    groove: Option<Groove<'_>>,
    lut: Option<Lut<'_>>,
    materials: Materials<'_>,
    inelastic: Option<Inelastic<'_>>,
    radiative: Option<Radiative<'_>>,
    split: Option<Split<'_>>,
    mixed: Option<Mixed<'_>>,
    state: State<'_>,
    segments: Segments<'_>,
    written: &mut [usize],
    straggling: Straggling<'_>,
    threads: usize,
) -> Result<Option<Counts>, CoreError> {
    let kernel = Kernel {
        cutoffs: state.cutoff,
        secondaries: segments.secondaries,
        axes,
        control,
        geometry,
        lut,
        materials,
        inelastic,
        radiative,
        mixed,
    };
    let batch = Batch {
        schedule,
        groove,
        split,
        state,
        segments,
        written,
        straggling,
        electron_base: 0,
    };
    if threads > 1 && batch.schedule.is_per_electron() {
        parallel::run(&kernel, batch, threads)
    } else {
        kernel.run(batch)
    }
}

struct Kernel<'a> {
    cutoffs: &'a [f64],
    secondaries: bool,
    axes: CoreAxes,
    control: Control,
    geometry: Geometry<'a>,
    lut: Option<Lut<'a>>,
    materials: Materials<'a>,
    inelastic: Option<Inelastic<'a>>,
    radiative: Option<Radiative<'a>>,
    mixed: Option<Mixed<'a>>,
}

struct Batch<'a> {
    schedule: Schedule<'a>,
    groove: Option<Groove<'a>>,
    split: Option<Split<'a>>,
    state: State<'a>,
    segments: Segments<'a>,
    written: &'a mut [usize],
    straggling: Straggling<'a>,
    electron_base: usize,
}

impl Kernel<'_> {
    fn run(&self, batch: Batch<'_>) -> Result<Option<Counts>, CoreError> {
        let plain = !(self.axes.lut
            || self.axes.grooved
            || self.axes.inelastic
            || self.axes.radiative
            || self.axes.cone_split
            || self.axes.mixed)
            && self.lut.is_none()
            && self.inelastic.is_none()
            && self.radiative.is_none()
            && self.mixed.is_none();
        match (self.axes.per_electron, plain) {
            (true, true) => run_batch::<true, true>(self, batch),
            (true, false) => run_batch::<true, false>(self, batch),
            (false, true) => run_batch::<false, true>(self, batch),
            (false, false) => run_batch::<false, false>(self, batch),
        }
    }
}

fn run_batch<const PER_ELECTRON: bool, const PLAIN: bool>(
    kernel: &Kernel<'_>,
    batch: Batch<'_>,
) -> Result<Option<Counts>, CoreError> {
    let Kernel {
        axes,
        control,
        geometry,
        lut,
        materials,
        inelastic,
        radiative,
        mixed,
        ..
    } = kernel;
    let Batch {
        mut schedule,
        groove,
        split,
        state,
        mut segments,
        written,
        straggling,
        electron_base,
    } = batch;
    let control = *control;
    let per_electron = PER_ELECTRON;
    let grooved = !PLAIN && axes.grooved;
    let lut_on = !PLAIN && axes.lut;
    let inelastic_on = !PLAIN && axes.inelastic;
    let radiative_on = !PLAIN && axes.radiative;
    let cone_split_on = !PLAIN && axes.cone_split;
    let mixed_on = !PLAIN && axes.mixed;
    if per_electron != schedule.is_per_electron() {
        return Err(CoreError::UnsupportedAxes(
            "RNG schedule does not match the per_electron axis",
        ));
    }
    let mut groove = match (grooved, groove) {
        (true, Some(groove)) => {
            groove.check()?;
            Some(groove)
        }
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the grooved axis requires the groove tuple and nothing else",
            ));
        }
    };
    let lut = match (lut_on, if PLAIN { None } else { lut.as_ref() }) {
        (true, Some(lut)) => Some(lut),
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the lut axis requires lut_args and nothing else",
            ));
        }
    };
    let inelastic = match (inelastic_on, if PLAIN { None } else { inelastic.as_ref() }) {
        (true, Some(inelastic)) => Some(inelastic),
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the inelastic axis requires inelastic_args and nothing else",
            ));
        }
    };
    let radiative = match (radiative_on, if PLAIN { None } else { radiative.as_ref() }) {
        (true, Some(radiative)) => Some(radiative),
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the radiative axis requires radiative_args and nothing else",
            ));
        }
    };
    let (ne, mut cursor, stop) = schedule.range(state.alive.len())?;
    let start = cursor;
    if written.len() != if per_electron { stop - start } else { 1 } {
        return Err(CoreError::Index("written segment counts"));
    }
    state.check(ne)?;
    geometry.check(materials.layers.len())?;
    materials
        .layers
        .iter()
        .try_for_each(|layer| layer.check(lut_on))?;
    if let Some(lut) = &lut {
        lut.check(materials.layers.len())?;
    }
    if let Some(inelastic) = &inelastic {
        inelastic.check(materials.layers.len())?;
    }
    let n_layers = materials.layers.len();
    if let Some(radiative) = &radiative {
        radiative.check(n_layers, kernel.cutoffs.len())?;
    }
    let mut split = match (cone_split_on, split) {
        (true, Some(split)) => {
            split.check(ne)?;
            Some(split)
        }
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the cone_split axis requires split_args and nothing else",
            ));
        }
    };
    let mixed = match (mixed_on, if PLAIN { None } else { mixed.as_ref() }) {
        (true, Some(mixed)) => {
            mixed.check(n_layers, materials.elastic.elsepa_log_energy.len())?;
            Some(mixed)
        }
        (false, None) => None,
        _ => {
            return Err(CoreError::UnsupportedAxes(
                "the mixed axis requires mixed_args and nothing else",
            ));
        }
    };
    let midpoint = control.energy_model_code == 1;
    let energy_controlled = control.max_de_frac > 0.0;
    let mut histories = work_array(stop - start, History::INITIAL)?;
    // Only ordered grids admit the hint invariant. Leave other buffers on
    // the original searches and report errors at their original call sites.
    let inelastic_ordered = inelastic.is_some_and(Inelastic::grids_ordered);
    let stopping_ordered = !lut_on && materials.stopping_grids_ordered();
    let elastic_ordered = !lut_on
        && (!mixed_on || control.elastic_model_code == 2)
        && materials.elastic.grids_ordered(control.elastic_model_code);
    let moment_tables: Vec<_> = match radiative {
        Some(rad) if rad.table => (0..n_layers)
            .map(|layer| MomentTable::new(rad.plasma, rad.n_layers, layer))
            .collect(),
        _ => Vec::new(),
    };
    let (mut rad_element_rates, mut rad_scratch_rates) = match &radiative {
        Some(radiative) => (
            work_array(radiative.shapes.max_elements, 0.0)?,
            work_array(radiative.shapes.max_elements, 0.0)?,
        ),
        None => (Vec::new(), Vec::new()),
    };
    let mut cut_bound = work_array(n_layers, 0.0)?;
    let mut cut_lazy = false;
    if axes.lazy_cutoff && midpoint && !straggling.enabled {
        if let Some(lut) = &lut {
            // Axis lut: use the LUT stopping bound here.
            cut_lazy = lut_cutoff_bound(&mut cut_bound, lut.d_eds, lut.energy_nodes()?);
        } else if let Some(table) = &materials.sbethe {
            table.check(n_layers)?;
            cut_lazy = sbethe_cutoff_bound(
                &mut cut_bound,
                true,
                table.counts,
                table.log_stopping,
                table.width,
            );
        }
        if let Some(radiative) = &radiative {
            // Table soft radiative stopping joins the collision bound; the
            // exact quadrature buffer refuses the skip.
            cut_lazy = radiative.add_soft_moment_bound(cut_lazy, &mut cut_bound, kernel.cutoffs);
        }
        cut_lazy = widen_cutoff_bound(cut_lazy, &mut cut_bound);
    }
    let (mut nseg, mut n_back, mut n_trans, mut n_side, mut n_cutoff) = (0, 0, 0, 0, 0);
    let mut nvac: usize = 0;
    let mut n_alive = if per_electron {
        0
    } else {
        state.alive.iter().filter(|&&alive| alive).count()
    };
    // Flat lockstep loops on n_alive, grooved on n_eligible.
    let mut n_eligible = n_alive as i64;
    let mut round_step = 0;
    // The LUT cores read no per-element elastic rates; the exact cores cache them.
    let mut rate_arr = if lut_on || per_electron {
        Vec::new()
    } else {
        work_array(materials.elastic.mott_width, 0.0)?
    };
    // Axis grooved: the surface-event bookkeeping and its position tolerance
    // (`max(64 * eps * spacing, 2e-12 * spacing)`, Python `max` semantics).
    let surface_eps = groove.as_ref().map_or(0.0, |groove| {
        let a = 64.0 * 2.220446049250313e-16 * groove.spacing;
        let b = 2.0e-12 * groove.spacing;
        if b > a { b } else { a }
    });
    if let Schedule::PerElectron { start, out, .. } = &mut schedule {
        for (i, &alive) in state.alive[*start..stop].iter().enumerate() {
            let e = *start + i;
            out.set(i, 0, EXIT_NOT_ENTERED)?;
            // Axis cone_split: reset the copy counts and kill flags per electron.
            if let Some(split) = &mut split {
                *split.count.get_mut(e).ok_or(CoreError::Index("sp_count"))? = 0;
                *split
                    .killed
                    .get_mut(e)
                    .ok_or(CoreError::Index("sp_killed"))? = false;
            }
            if straggling.enabled {
                *straggling
                    .loss
                    .get_mut(e)
                    .ok_or(CoreError::Index("stragg_dE"))? = 0.0;
            }
            if grooved {
                let vac_count = out
                    .vac_count
                    .as_mut()
                    .ok_or(CoreError::UnsupportedAxes("grooved pe_out lacks vac_count"))?;
                *vac_count.get_mut(i).ok_or(CoreError::Index("vac_count"))? = 0;
            }
            if alive {
                out.set(i, 0, EXIT_STEP_LIMITED)?;
            }
        }
    }

    loop {
        if per_electron {
            if cursor >= stop {
                break;
            }
        } else if grooved {
            if n_eligible <= 0 {
                break;
            }
        } else if round_step >= control.max_steps || n_alive == 0 {
            break;
        }
        let e = cursor;
        let history = &mut histories[e - start];
        if let Schedule::PerElectron { start, out, .. } = &mut schedule {
            if !state.alive[e] || i64::from(history.material_steps) >= control.max_steps {
                *out.segment_count
                    .get_mut(e - *start)
                    .ok_or(CoreError::Index("seg_count"))? = history.local_nseg;
                cursor += 1;
                continue;
            }
        } else {
            cursor += 1;
            if cursor >= ne {
                cursor = 0;
                if !grooved {
                    round_step += 1;
                }
            }
            if !state.alive[e]
                || (grooved && i64::from(history.material_steps) >= control.max_steps)
            {
                continue;
            }
        }

        let electron = electron_base + e;
        let e_cut = state.cutoff[e];
        let pos = &mut state.pos[e];
        let dir = &mut state.dirs[e];
        let energy = &mut state.energy[e];
        let clock = &mut state.clock[e];
        let layer_index = if n_layers == 1 {
            0
        } else if per_electron {
            searchsorted_right_scalar(geometry.internal_bounds, pos[2], n_layers - 1)
        } else {
            let z = pos[2];
            geometry
                .internal_bounds
                .partition_point(|&b| b <= z || z.is_nan())
        };
        let layer = materials
            .layers
            .get(layer_index)
            .ok_or(CoreError::Index("material layer"))?;
        // The LUT cores bound every element loop by the geometry's L_nel; the
        // exact cores' layer rows already carry exactly their element count.
        let n_el = if lut_on {
            let count = *geometry
                .elements
                .get(layer_index)
                .ok_or(CoreError::Index("L_nel"))?;
            usize::try_from(count).map_err(|_| CoreError::Index("L_nel"))?
        } else {
            layer.elements.z.len()
        };
        if n_el > layer.elements.z.len() {
            return Err(CoreError::Index("L_nel"));
        }
        let (z_top, z_bot, e_start) = (
            geometry.top[layer_index],
            geometry.bottom[layer_index],
            *energy,
        );
        // Axis lut: the row's energy-grid position, shared by the rate,
        // stopping, CDF and screening lookups below.
        let (lut_i, lut_f) = match &lut {
            Some(lut) => {
                lut_index_frac_scalar(e_start, lut.log_e_min, lut.inv_dlog_e, lut.n_energy)
            }
            None => (0, 0.0),
        };
        let lut_i = lut_i as usize;
        let log_kev =
            (inelastic_on || (!lut_on && materials.sbethe.is_some())).then(|| e_start.ln());
        let energy_ev = e_start * 1e3;
        let moment_table = moment_tables.get(layer_index).and_then(Option::as_ref);
        let log_ev =
            if (!lut_on && control.elastic_model_code == 2) || mixed_on || moment_table.is_some() {
                energy_ev.ln()
            } else {
                0.0
            };
        let mut total_rate = 0.0;
        if let Some(lut) = &lut {
            total_rate = lut_lerp_2d(
                lut.total_rate,
                layer_index,
                lut.energy_nodes()?,
                lut_i,
                lut_f,
            );
        } else {
            for i in 0..n_el {
                // Axis mixed: the elastic rate is the hard fraction of the
                // element's ELSEPA rate.
                let rate = if let Some(mixed) = &mixed {
                    materials.elastic.mixed_rate(
                        layer_index,
                        i,
                        log_ev,
                        mixed.hard_fraction(),
                        elastic_ordered.then_some(&mut history.elastic_hint),
                    )?
                } else {
                    materials.elastic.rate(
                        control,
                        layer,
                        layer_index,
                        i,
                        (e_start, log_ev),
                        elastic_ordered.then_some(&mut history.elastic_hint),
                    )?
                };
                if !per_electron {
                    *rate_arr.get_mut(i).ok_or(CoreError::Index("rate_arr"))? = rate;
                }
                total_rate += rate;
            }
        }
        let mut lam_ang = divide(1e8, total_rate)?;
        if history.tau_left < 0.0 {
            history.tau_left = -schedule.uniform(e, &mut history.draws)?.ln();
        }
        let mut step = history.tau_left * lam_ang;
        if !per_electron && nseg as i64 >= control.max_segments {
            return Err(CoreError::SegmentBufferExhausted);
        }
        // Axis inelastic: the hard optical depth competes with the elastic flight.
        let mut hard = false;
        let mut mu_hard = 0.0;
        let mut il_lo = 0_usize;
        let mut il_f = 0.0;
        if let Some(inelastic) = &inelastic {
            let nodes = inelastic.grid_nodes(layer_index)?;
            let grid = inelastic.grid_row(inelastic.log_e, layer_index)?;
            let (lo, f) = log_grid_frac_hinted(
                grid,
                nodes,
                log_kev.unwrap_or(0.0),
                inelastic_ordered.then_some(&mut history.inelastic_hint),
            )
            .ok_or(CoreError::Index("il_logE"))?;
            let rate = inelastic.grid_row(inelastic.rate, layer_index)?;
            let rate_lo = *rate.get(lo).ok_or(CoreError::Index("il_rate"))?;
            let rate_hi = *rate.get(lo + 1).ok_or(CoreError::Index("il_rate"))?;
            mu_hard = rate_lo + f * (rate_hi - rate_lo);
            il_lo = lo;
            il_f = f;
            let key = *inelastic
                .keys
                .get(electron)
                .ok_or(CoreError::Index("il_keys"))?;
            if history.tau_h < 0.0 {
                history.tau_h = -stream_uniform(key, history.hard_draws).ln();
                history.hard_draws = history.hard_draws.wrapping_add(1);
            }
            if mu_hard > 0.0 && history.tau_h / mu_hard < step {
                step = history.tau_h / mu_hard;
                hard = true;
            }
        }
        // Axis radiative: the soft moments set the stopping contribution and
        // the hard rate competes with the elastic and inelastic optical depths.
        let mut rad_event = false;
        let mut rad_soft = 0.0;
        let mut mu_rad = 0.0;
        if let Some(radiative) = &radiative {
            let (soft, mu) = radiative.moments(
                layer_index,
                energy_ev,
                &mut rad_element_rates,
                moment_table,
                Some(log_ev),
                &mut history.moment_hint,
            )?;
            rad_soft = soft;
            mu_rad = mu;
            if history.tau_rad < 0.0 {
                let key = *radiative
                    .keys
                    .get(electron)
                    .ok_or(CoreError::Index("rad_keys"))?;
                history.tau_rad = -stream_uniform(key, history.rad_draws).ln();
                history.rad_draws = history.rad_draws.wrapping_add(1);
            }
            if mu_rad > 0.0 && history.tau_rad / mu_rad < step {
                step = history.tau_rad / mu_rad;
                rad_event = true;
                hard = false;
            }
        }
        // Axis mixed: plan a new thinned step at its hazard bounds when none is
        // running, then consume it — a hinge proposal competes with the step end.
        let mut hinge = false;
        let mut delta = false;
        let mut mix_element: i64 = -1;
        if let Some(mixed) = &mixed {
            let (start_row, len_row) = materials.elastic.mixed_slots(layer_index, n_el)?;
            // Python `and` short-circuits: the soft rates are read only when no
            // mixed step is running, and only a positive soft rate plans one.
            if history.mix_left < 0.0
                && layer_soft_rates(
                    e_start,
                    0,
                    n_el,
                    materials.elastic.elsepa_log_energy,
                    materials.elastic.elsepa_log_rate,
                    start_row,
                    len_row,
                    mixed.tables,
                )
                .ok_or(CoreError::Index("mix_tables"))?
                .0 > 0.0
            {
                // Hard processes run at upper bounds over the step's energies;
                // a proposal at its end is thinned to the true rate, so only a
                // surface or cutoff shortens the step (PENELOPE Eqs. 4.96-4.98).
                let e_low = py_max(e_start * (1.0 - MIXED_STEP_LOSS_MARGIN * mixed.c2), e_cut);
                history.mix_bound[0] = layer_hard_rate_bound(
                    e_low,
                    e_start,
                    0,
                    n_el,
                    materials.elastic.elsepa_log_energy,
                    materials.elastic.elsepa_log_rate,
                    mixed.hard_fraction(),
                    start_row,
                    len_row,
                )
                .ok_or(CoreError::Index("mix_tables"))?;
                let mut mix_inelastic = f64::INFINITY;
                let mut mix_radiative = f64::INFINITY;
                if inelastic_on {
                    let inelastic = inelastic
                        .as_ref()
                        .ok_or(CoreError::UnsupportedAxes("inelastic axis missing"))?;
                    let nodes = inelastic.grid_nodes(layer_index)?;
                    let grid = inelastic.grid_row(inelastic.log_e, layer_index)?;
                    let rate = inelastic.grid_row(inelastic.rate, layer_index)?;
                    history.mix_bound[1] =
                        grid_rate_bound(rate, grid, nodes, e_low.ln(), log_kev.unwrap_or(0.0))
                            .ok_or(CoreError::Index("il_rate"))?;
                    if history.mix_bound[1] > 0.0 {
                        mix_inelastic = history.tau_h / history.mix_bound[1];
                    }
                }
                if radiative_on {
                    let radiative = radiative
                        .as_ref()
                        .ok_or(CoreError::UnsupportedAxes("radiative axis missing"))?;
                    let (_, mu_low) = radiative.moments(
                        layer_index,
                        e_low * 1e3,
                        &mut rad_scratch_rates,
                        moment_table,
                        None,
                        &mut history.moment_hint,
                    )?;
                    history.mix_bound[2] = py_max(mu_rad, mu_low);
                    if history.mix_bound[2] > 0.0 {
                        mix_radiative = history.tau_rad / history.mix_bound[2];
                    }
                }
                let mut mix_stopping = if materials.sbethe.is_some() {
                    materials.stopping(
                        layer,
                        layer_index,
                        e_start,
                        log_kev,
                        stopping_ordered.then_some(&mut history.stopping_hint),
                    )?
                } else {
                    layer.spliced_stopping(n_el, e_start)?
                };
                if radiative_on {
                    mix_stopping -= rad_soft * 1e-3;
                }
                let limit = *mixed
                    .limit
                    .get(layer_index)
                    .ok_or(CoreError::Index("mix_limit"))?;
                let (length, end) = plan_mixed_step(
                    divide(history.tau_left * 1e8, history.mix_bound[0])?,
                    mix_inelastic,
                    mix_radiative,
                    &history.mix_bound,
                    py_min(limit, divide(mixed.c2 * e_start, -mix_stopping)?),
                )
                .ok_or(CoreError::Index("mix_bound"))?;
                history.mix_length = length;
                history.mix_end = end;
                history.mix_left = length;
                history.mix_hinge = length * schedule.uniform(e, &mut history.draws)?;
            }
            if history.mix_left >= 0.0 {
                // The row consumes optical depth at the step's bounds.
                lam_ang = divide(1e8, history.mix_bound[0])?;
                if inelastic_on {
                    mu_hard = history.mix_bound[1];
                }
                if radiative_on {
                    mu_rad = history.mix_bound[2];
                }
                hard = false;
                rad_event = false;
                if history.mix_hinge >= 0.0 {
                    step = history.mix_hinge;
                    hinge = true;
                } else {
                    step = history.mix_left;
                    delta = history.mix_end == STEP_END_LIMIT;
                    hard = history.mix_end == STEP_END_INELASTIC;
                    rad_event = history.mix_end == STEP_END_RADIATIVE;
                }
            }
        }

        let [dx, dy, dz] = *dir;
        let [px, py, pz] = *pos;
        let (mut cross_up, mut cross_down, mut exit_side) = (false, false, false);
        if geometry.finite_footprint {
            let (distance, face) = first_prism_exit_scalar(
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                z_top,
                z_bot,
                geometry.width,
                geometry.height,
            );
            if step > distance {
                step = distance;
                cross_up = face == Z_MIN;
                cross_down = face == Z_MAX;
                exit_side = (X_MIN..=Y_MAX).contains(&face);
            }
        } else if dz < 0.0 {
            let boundary = (pz - z_top) / (-dz);
            if step > boundary {
                (step, cross_up) = (boundary, true);
            }
        } else if dz > 0.0 {
            let boundary = (z_bot - pz) / dz;
            if step > boundary {
                (step, cross_down) = (boundary, true);
            }
        }
        let mut exit_top = cross_up && z_top <= 0.0;
        let mut exit_bottom = cross_down && z_bot >= geometry.z_total;
        // Axis grooved: the sawtooth facet search competes with the prism
        // boundary; a winning facet clears every boundary flag.
        let mut surface_first = false;
        if let Some(groove) = &groove {
            let s_surface = first_surface_event_scalar(
                px,
                pz,
                dx,
                dz,
                groove.spacing,
                groove.depth,
                groove.sin_tilt,
                groove.cos_tilt,
                1,
            );
            surface_first = s_surface < step;
            if surface_first {
                step = s_surface;
                cross_up = false;
                cross_down = false;
                exit_top = false;
                exit_bottom = false;
                exit_side = false;
            }
        }

        // Axis lut: interpolate stopping power and inverse beta here.
        let (mut deds, inv_beta_j) = match &lut {
            Some(lut) => (
                lut_lerp_2d(lut.d_eds, layer_index, lut.energy_nodes()?, lut_i, lut_f),
                lut_lerp_1d(lut.inv_beta, lut_i, lut_f),
            ),
            None => (
                materials.stopping(
                    layer,
                    layer_index,
                    e_start,
                    log_kev,
                    stopping_ordered.then_some(&mut history.stopping_hint),
                )?,
                0.0,
            ),
        };
        let mut stopping_scale = 1.0;
        if materials.sbethe.is_some() && straggling.enabled && !inelastic_on {
            stopping_scale = divide(deds, layer.spliced_stopping(n_el, e_start)?)?;
        }
        // Soft radiative stopping [keV/Ang] joins after the collision-only
        // scale, exactly as the Numba body subtracts it from `dEds` here.
        let mut rad_deds = 0.0;
        if radiative_on {
            rad_deds = rad_soft * 1e-3;
            deds -= rad_deds;
        }
        let (mut cutoff, mut limited) = (false, false);
        let mut geometry_event = cross_up || cross_down || exit_side || surface_first;
        let e_end;
        let t_end;
        if inelastic_on && straggling.enabled {
            // Soft losses only: the hard tail is explicit, so PENELOPE's
            // two-moment soft sampler replaces Urban's on the same key domain.
            if energy_controlled {
                let step_energy = divide(control.max_de_frac * e_start, -deds)?;
                if step_energy < step {
                    (step, limited) = (step_energy, true);
                    (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                        (false, false, false, false, false);
                    surface_first = false;
                    geometry_event = false;
                }
            }
            let key = schedule.stream_key(e, straggling.keys)?;
            let flight_key = urban_flight_key(
                urban_stream_key(key),
                history.flight_id as u64,
                history.substep_id as u64,
            );
            let inelastic = inelastic
                .as_ref()
                .ok_or(CoreError::UnsupportedAxes("inelastic axis missing"))?;
            let omega_row = inelastic.grid_row(inelastic.omega2, layer_index)?;
            let omega_lo = *omega_row.get(il_lo).ok_or(CoreError::Index("il_omega2"))?;
            let omega_hi = *omega_row
                .get(il_lo + 1)
                .ok_or(CoreError::Index("il_omega2"))?;
            let omega2 = omega_lo + il_f * (omega_hi - omega_lo);
            let (mut loss, _) =
                soft_loss_sample_kev(-(deds + rad_deds) * step, omega2 * step, flight_key, 0);
            loss += rad_deds * step;
            *straggling
                .loss
                .get_mut(e)
                .ok_or(CoreError::Index("stragg_dE"))? += loss;
            let delta_cut = e_start - e_cut;
            if loss > delta_cut || (loss == delta_cut && !geometry_event) {
                step = if loss > 0.0 {
                    step * (delta_cut / loss)
                } else {
                    0.0
                };
                (cutoff, limited) = (true, false);
                (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                    (false, false, false, false, false);
                surface_first = false;
                e_end = e_cut;
            } else {
                e_end = e_start - loss;
            }
            if let Some(lut) = &lut {
                let (clk_i, clk_f) = lut_index_frac_scalar(
                    0.5 * (e_start + e_end),
                    lut.log_e_min,
                    lut.inv_dlog_e,
                    lut.n_energy,
                );
                t_end = *clock + step * lut_lerp_1d(lut.inv_beta, clk_i as usize, clk_f);
            } else {
                t_end = *clock + divide(step, beta_at(0.5 * (e_start + e_end))?)?;
            }
        } else if straggling.enabled {
            if energy_controlled {
                let step_energy = divide(control.max_de_frac * e_start, -deds)?;
                if step_energy < step {
                    (step, limited) = (step_energy, true);
                    (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                        (false, false, false, false, false);
                    surface_first = false;
                    geometry_event = false;
                }
            }
            let key = schedule.stream_key(e, straggling.keys)?;
            let flight_key = urban_flight_key(
                urban_stream_key(key),
                history.flight_id as u64,
                history.substep_id as u64,
            );
            // `None` is a Poisson mean that Numba cannot chunk: it raises
            // ZeroDivisionError (or never returns, for an infinite mean).
            let (mut loss, _) = sample_compound(
                &layer.elements(n_el)?,
                0.0,
                e_start,
                step,
                flight_key,
                0,
                stopping_scale,
            )
            .ok_or(CoreError::ZeroDivision)?;
            loss += rad_deds * step;
            *straggling
                .loss
                .get_mut(e)
                .ok_or(CoreError::Index("stragg_dE"))? += loss;
            let delta_cut = e_start - e_cut;
            if loss > delta_cut || (loss == delta_cut && !geometry_event) {
                step = if loss > 0.0 {
                    step * (delta_cut / loss)
                } else {
                    0.0
                };
                (cutoff, limited) = (true, false);
                (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                    (false, false, false, false, false);
                surface_first = false;
                e_end = e_cut;
            } else {
                e_end = e_start - loss;
            }
            if let Some(lut) = &lut {
                if midpoint {
                    let (clk_i, clk_f) = lut_index_frac_scalar(
                        0.5 * (e_start + e_end),
                        lut.log_e_min,
                        lut.inv_dlog_e,
                        lut.n_energy,
                    );
                    t_end = *clock + step * lut_lerp_1d(lut.inv_beta, clk_i as usize, clk_f);
                } else {
                    t_end = *clock + step * inv_beta_j;
                }
            } else {
                let beta = beta_at(if midpoint {
                    0.5 * (e_start + e_end)
                } else {
                    e_start
                })?;
                t_end = *clock + divide(step, beta)?;
            }
        } else {
            let cutoff_distance =
                if cutoff_solve_idle(cut_lazy, cut_bound[layer_index], e_start, e_cut, step) {
                    f64::INFINITY
                } else if midpoint {
                    let e_mid = 0.5 * (e_start + e_cut);
                    // axis lut: evaluate the LUT cutoff stopping term here.
                    let mut cutoff_rate = if let Some(lut) = &lut {
                        let (cut_i, cut_f) = lut_index_frac_scalar(
                            e_mid,
                            lut.log_e_min,
                            lut.inv_dlog_e,
                            lut.n_energy,
                        );
                        lut_lerp_2d(
                            lut.d_eds,
                            layer_index,
                            lut.energy_nodes()?,
                            cut_i as usize,
                            cut_f,
                        )
                    } else {
                        materials.stopping(
                            layer,
                            layer_index,
                            e_mid,
                            None,
                            stopping_ordered.then_some(&mut history.stopping_hint),
                        )?
                    };
                    if radiative_on {
                        let radiative = radiative
                            .as_ref()
                            .ok_or(CoreError::UnsupportedAxes("radiative axis missing"))?;
                        let rad_cut_soft = radiative
                            .moments(
                                layer_index,
                                e_mid * 1e3,
                                &mut rad_scratch_rates,
                                moment_table,
                                None,
                                &mut history.moment_hint,
                            )?
                            .0;
                        cutoff_rate -= rad_cut_soft * 1e-3;
                    }
                    divide(e_cut - e_start, cutoff_rate)?
                } else {
                    divide(e_cut - e_start, deds)?
                };
            if cutoff_distance < step || (cutoff_distance == step && !geometry_event) {
                (step, cutoff) = (cutoff_distance, true);
                (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                    (false, false, false, false, false);
                surface_first = false;
            }
            if energy_controlled && !cutoff {
                let step_energy = divide(control.max_de_frac * e_start, -deds)?;
                if step_energy < step {
                    (step, limited) = (step_energy, true);
                    (cross_up, cross_down, exit_top, exit_bottom, exit_side) =
                        (false, false, false, false, false);
                    surface_first = false;
                }
            }
            if midpoint {
                e_end = if cutoff {
                    e_cut
                } else {
                    let e_pred = e_start + deds * step;
                    let e_mid = 0.5 * (e_start + e_pred);
                    // axis lut: evaluate the LUT midpoint stopping term here.
                    let mut mid_rate = if let Some(lut) = &lut {
                        let (mid_i, mid_f) = lut_index_frac_scalar(
                            e_mid,
                            lut.log_e_min,
                            lut.inv_dlog_e,
                            lut.n_energy,
                        );
                        lut_lerp_2d(
                            lut.d_eds,
                            layer_index,
                            lut.energy_nodes()?,
                            mid_i as usize,
                            mid_f,
                        )
                    } else {
                        materials.stopping(
                            layer,
                            layer_index,
                            e_mid,
                            None,
                            stopping_ordered.then_some(&mut history.stopping_hint),
                        )?
                    };
                    if radiative_on {
                        let radiative = radiative
                            .as_ref()
                            .ok_or(CoreError::UnsupportedAxes("radiative axis missing"))?;
                        let rad_mid_soft = radiative
                            .moments(
                                layer_index,
                                e_mid * 1e3,
                                &mut rad_scratch_rates,
                                moment_table,
                                None,
                                &mut history.moment_hint,
                            )?
                            .0;
                        mid_rate -= rad_mid_soft * 1e-3;
                    }
                    e_start + step * mid_rate
                };
                if let Some(lut) = &lut {
                    let (clk_i, clk_f) = lut_index_frac_scalar(
                        0.5 * (e_start + e_end),
                        lut.log_e_min,
                        lut.inv_dlog_e,
                        lut.n_energy,
                    );
                    t_end = *clock + step * lut_lerp_1d(lut.inv_beta, clk_i as usize, clk_f);
                } else {
                    t_end = *clock + divide(step, beta_at(0.5 * (e_start + e_end))?)?;
                }
            } else {
                e_end = if cutoff { e_cut } else { e_start + deds * step };
                t_end = if lut.is_some() {
                    *clock + step * inv_beta_j
                } else {
                    *clock + divide(step, beta_at(e_start)?)?
                };
            }
        }

        let mut event = if limited {
            EVENT_SUBSTEP
        } else if cutoff {
            EVENT_CUTOFF
        } else if exit_top {
            EVENT_EXIT_TOP
        } else if exit_bottom {
            EVENT_EXIT_BOTTOM
        } else if exit_side {
            EVENT_EXIT_SIDE
        } else if surface_first {
            EVENT_GROOVE_SURFACE
        } else if cross_up || cross_down {
            EVENT_LAYER_BOUNDARY
        } else if hinge {
            EVENT_SOFT_HINGE
        } else if delta {
            EVENT_DELTA
        } else if inelastic_on && hard {
            EVENT_HARD_INELASTIC
        } else if radiative_on && rad_event {
            EVENT_HARD_RADIATIVE
        } else {
            EVENT_ELASTIC
        };
        // Axis mixed: a proposal at the step's end is thinned to the true rate;
        // one uniform accepts the proposal and picks the element at the row's
        // end energy. With `C1 = 0` no step is planned, nothing is thinned and
        // no extra draws are consumed.
        let mut thinned = false;
        if mixed_on && history.mix_left >= 0.0 {
            thinned = true;
            if event == EVENT_ELASTIC {
                let u = schedule.uniform(e, &mut history.draws)?;
                let (start_row, len_row) = materials.elastic.mixed_slots(layer_index, n_el)?;
                mix_element = mixed_hard_element(
                    u * history.mix_bound[0],
                    e_end,
                    0,
                    n_el,
                    materials.elastic.elsepa_log_energy,
                    materials.elastic.elsepa_log_rate,
                    mixed
                        .as_ref()
                        .ok_or(CoreError::UnsupportedAxes("mixed axis missing"))?
                        .hard_fraction(),
                    start_row,
                    len_row,
                )
                .ok_or(CoreError::Index("mix_tables"))?;
                if mix_element < 0 {
                    event = EVENT_DELTA;
                }
            }
        }
        // Axis inelastic: sample the hard collision on the hard stream.
        let mut hard_w = 0.0;
        let mut hard_code: i64 = -1;
        let mut hard_cos = 1.0;
        let mut hard_phi = 0.0;
        let mut sec_dir = [0.0; 3];
        if inelastic_on && event == EVENT_HARD_INELASTIC {
            let inelastic = inelastic
                .as_ref()
                .ok_or(CoreError::UnsupportedAxes("inelastic axis missing"))?;
            let key = *inelastic
                .keys
                .get(electron)
                .ok_or(CoreError::Index("il_keys"))?;
            // Channel, transfer, recoil, azimuth: four hard-stream draws, all
            // evaluated at the row's start energy, where its hazard was.
            let u_ch = stream_uniform(key, history.hard_draws);
            let u_w = stream_uniform(key, history.hard_draws.wrapping_add(1));
            let u_q = stream_uniform(key, history.hard_draws.wrapping_add(2));
            let u_phi = stream_uniform(key, history.hard_draws.wrapping_add(3));
            history.hard_draws = history.hard_draws.wrapping_add(4);
            let target = u_ch * mu_hard;
            let mut mu_event = mu_hard;
            if thinned {
                // A thinned proposal re-evaluates the hazard at the row's end
                // energy, where its target was accepted.
                let nodes = inelastic.grid_nodes(layer_index)?;
                let grid = inelastic.grid_row(inelastic.log_e, layer_index)?;
                let (lo, f) = log_grid_frac_hinted(
                    grid,
                    nodes,
                    e_end.ln(),
                    inelastic_ordered.then_some(&mut history.inelastic_hint),
                )
                .ok_or(CoreError::Index("il_logE"))?;
                let rate = inelastic.grid_row(inelastic.rate, layer_index)?;
                let rate_lo = *rate.get(lo).ok_or(CoreError::Index("il_rate"))?;
                let rate_hi = *rate.get(lo + 1).ok_or(CoreError::Index("il_rate"))?;
                mu_event = rate_lo + f * (rate_hi - rate_lo);
                il_lo = lo;
                il_f = f;
            }
            if thinned && target >= mu_event {
                // Out-of-range target: a rejected proposal, no collision.
                event = EVENT_DELTA;
            } else {
                let sampled = sample_hard_collision(
                    target,
                    (if thinned { e_end } else { e_start }) * 1.0e3,
                    e_end,
                    e_cut,
                    u_w,
                    u_q,
                    u_phi,
                    dx,
                    dy,
                    dz,
                    inelastic.channel_rate_row(layer_index)?,
                    inelastic.grid_width,
                    inelastic.channels(layer_index)?,
                    il_lo,
                    il_f,
                    inelastic.channel_row(inelastic.channel_u, layer_index)?,
                    inelastic.channel_row(inelastic.channel_w, layer_index)?,
                    inelastic.channel_row(inelastic.channel_branch, layer_index)?,
                    inelastic.channel_row(inelastic.channel_code, layer_index)?,
                    inelastic.cutoff_ev,
                    kernel.secondaries,
                )
                .ok_or(CoreError::Index("il_ch_rate"))?;
                hard_w = sampled.0;
                hard_code = sampled.1;
                hard_cos = sampled.2;
                hard_phi = sampled.3;
                sec_dir = [sampled.4, sampled.5, sampled.6];
                if sampled.7 {
                    // The collision leaves the primary below its cutoff: absorbed
                    // at the collision point, a terminal row.
                    event = EVENT_CUTOFF;
                    cutoff = true;
                }
            }
        }
        // Axis radiative: sample the hard photon on the `rad_keys` stream. The
        // optical depth used the row-start hazard; the photon and its element
        // are conditional on the row's end energy.
        let mut rad_k_ev = 0.0;
        let mut rad_event_z: i32 = 0;
        if radiative_on && event == EVENT_HARD_RADIATIVE {
            let radiative = radiative
                .as_ref()
                .ok_or(CoreError::UnsupportedAxes("radiative axis missing"))?;
            let mu_event =
                radiative.event_moments(layer_index, e_end * 1e3, &mut rad_scratch_rates)?;
            let key = *radiative
                .keys
                .get(electron)
                .ok_or(CoreError::Index("rad_keys"))?;
            let u_el = stream_uniform(key, history.rad_draws);
            let u_k = stream_uniform(key, history.rad_draws.wrapping_add(1));
            history.rad_draws = history.rad_draws.wrapping_add(2);
            let mut target = u_el * mu_event;
            if thinned {
                // A thinned proposal drew against the step's rate bound.
                target = u_el * history.mix_bound[2];
            }
            if thinned && target >= mu_event {
                // Out-of-range target: a rejected proposal, no photon.
                event = EVENT_DELTA;
            } else {
                let sampled = radiative.sample_hard_photon(
                    target,
                    u_k,
                    layer_index,
                    e_end * 1e3,
                    &rad_scratch_rates,
                )?;
                rad_k_ev = sampled.0;
                rad_event_z = sampled.1;
                if e_end - rad_k_ev * 1e-3 <= e_cut {
                    // The photon leaves the primary below its cutoff: absorbed at
                    // the emission point, a terminal row.
                    event = EVENT_CUTOFF;
                    cutoff = true;
                }
            }
        }
        let slot = schedule.slot(e, history.local_nseg, nseg)?;
        if let Some(slot) = slot {
            let sec_on = kernel.secondaries;
            let hard_columns =
                inelastic_on.then_some((hard_w, hard_code, sec_on.then_some(sec_dir)));
            segments.record(
                slot,
                [dx, dy, dz],
                [
                    px + 0.5 * step * dx,
                    py + 0.5 * step * dy,
                    pz + 0.5 * step * dz,
                ],
                step,
                e_start,
                *clock,
                electron,
                layer_index,
                midpoint.then_some((e_end, t_end, history.flight_id, history.substep_id, event)),
                hard_columns,
                radiative_on.then_some((rad_k_ev, rad_event_z as i16)),
            )?;
            written[if per_electron { e - start } else { 0 }] += 1;
        }
        if per_electron {
            history.local_nseg = history.local_nseg.wrapping_add(1);
        } else {
            nseg += 1;
        }
        *pos = [px + step * dx, py + step * dy, pz + step * dz];
        (*energy, *clock) = (e_end, t_end);
        history.tau_left -= divide(step, lam_ang)?;
        if history.tau_left < 0.0 {
            history.tau_left = 0.0;
        }
        if inelastic_on {
            history.tau_h -= step * mu_hard;
            if history.tau_h < 0.0 {
                history.tau_h = 0.0;
            }
        }
        if radiative_on {
            history.tau_rad -= step * mu_rad;
            if history.tau_rad < 0.0 {
                history.tau_rad = 0.0;
            }
        }
        // Axis mixed: the step's remaining length and hinge distance shrink by
        // the row's final step (Python `max(x - step, 0.0)`).
        if mixed_on && history.mix_left >= 0.0 {
            history.mix_left = py_max(history.mix_left - step, 0.0);
            if history.mix_hinge >= 0.0 {
                history.mix_hinge = py_max(history.mix_hinge - step, 0.0);
            }
        }
        // Axis grooved: flight bookkeeping and the vacuum re-entry search run
        // before the exit check; the ungrooved limited substep falls through
        // and charges its step below.
        let mut reentered = false;
        if grooved {
            if limited {
                history.substep_id = history.substep_id.wrapping_add(1);
            } else {
                history.flight_id = history.flight_id.wrapping_add(1);
                (history.substep_id, history.tau_left) = (0, -1.0);
            }
            let active_surface = surface_first && !cutoff;
            if !active_surface {
                history.zero_surface_events = 0;
            } else {
                let groove = groove
                    .as_mut()
                    .ok_or(CoreError::UnsupportedAxes("grooved axis missing"))?;
                let [sx, sy, sz] = *pos;
                let footprint = [
                    geometry.z_total,
                    if geometry.finite_footprint { 1.0 } else { 0.0 },
                    geometry.width,
                    geometry.height,
                ];
                let (entry_distance, side_first) =
                    groove_reentry_scalar(sx, sy, sz, dx, dy, dz, &groove.profile(), &footprint);
                // The Numba body reuses `exit_side_j` for the side-first flag.
                exit_side = side_first;
                reentered = entry_distance.is_finite();
                if reentered {
                    // Count every leg, write those that fit (per-electron
                    // replay reads the count). Lockstep overflows only past
                    // max_steps legs of one history, which raises below.
                    let (vac_slot, write_vac) =
                        if let Schedule::PerElectron { start, out, .. } = &mut schedule {
                            let i = e - *start;
                            let vac_count = out.vac_count.as_mut().ok_or(
                                CoreError::UnsupportedAxes("grooved pe_out lacks vac_count"),
                            )?;
                            let count = *vac_count.get(i).ok_or(CoreError::Index("vac_count"))?;
                            *vac_count.get_mut(i).ok_or(CoreError::Index("vac_count"))? =
                                count.wrapping_add(1);
                            let slot = (i as i64).wrapping_mul(groove.max_vac).wrapping_add(count);
                            (slot, count < groove.max_vac)
                        } else {
                            let slot = nvac as i64;
                            nvac = nvac.wrapping_add(1);
                            (slot, slot < groove.max_vac)
                        };
                    let ex = sx + entry_distance * dx;
                    let ey = sy + entry_distance * dy;
                    let ez = sz + entry_distance * dz;
                    if write_vac {
                        let slot =
                            usize::try_from(vac_slot).map_err(|_| CoreError::Index("vac_start"))?;
                        let vac_start = groove
                            .vac_start
                            .get_mut(slot)
                            .ok_or(CoreError::Index("vac_start"))?;
                        vac_start[0] = sx;
                        vac_start[1] = sy;
                        vac_start[2] = sz;
                        let vac_end = groove
                            .vac_end
                            .get_mut(slot)
                            .ok_or(CoreError::Index("vac_end"))?;
                        vac_end[0] = ex;
                        vac_end[1] = ey;
                        vac_end[2] = ez;
                        *groove
                            .vac_energy
                            .get_mut(slot)
                            .ok_or(CoreError::Index("vac_E"))? = *energy;
                        *groove
                            .vac_t0
                            .get_mut(slot)
                            .ok_or(CoreError::Index("vac_t0"))? = *clock;
                        *groove
                            .vac_id
                            .get_mut(slot)
                            .ok_or(CoreError::Index("vac_id"))? = electron as i64;
                    }
                    *clock += divide(entry_distance, beta_at(*energy)?)?;
                    *pos = [
                        ex + surface_eps * dx,
                        ey + surface_eps * dy,
                        ez + surface_eps * dz,
                    ];
                    history.surface_events = history.surface_events.wrapping_add(1);
                    if i64::from(history.surface_events) > control.max_steps {
                        return Err(CoreError::GrooveSurfaceEventLimit);
                    }
                } else if !side_first {
                    exit_top = true;
                }
                history.zero_surface_events = if step <= EPS {
                    history.zero_surface_events.wrapping_add(1)
                } else {
                    0
                };
                if history.zero_surface_events >= 2 {
                    return Err(CoreError::GrooveZeroLengthSurfaceEvents);
                }
            }
        } else if limited {
            // A grooved substep falls through and charges its step below.
            history.substep_id = history.substep_id.wrapping_add(1);
            if per_electron {
                history.material_steps = history.material_steps.wrapping_add(1);
            }
            continue;
        }
        if exit_top || exit_bottom || exit_side || cutoff {
            if let Schedule::PerElectron { start, out, .. } = &mut schedule {
                let code = if exit_top {
                    EXIT_BACKSCATTERED
                } else if exit_bottom {
                    EXIT_TRANSMITTED
                } else if exit_side {
                    EXIT_SIDE
                } else {
                    EXIT_CUTOFF_STOPPED
                };
                out.set(e - *start, history.local_nseg, code)?;
                cursor += 1;
            } else {
                n_back += usize::from(exit_top);
                n_trans += usize::from(exit_bottom);
                n_side += usize::from(exit_side);
                n_cutoff += usize::from(cutoff);
                state.alive[e] = false;
                n_alive -= 1;
                if grooved {
                    n_eligible = n_eligible.wrapping_sub(1);
                }
            }
            continue;
        }
        let mut full = true;
        if grooved {
            // The grooved row keeps its direction: only a full material row
            // (no boundary, surface, side or substep end) scatters.
            if cross_up || cross_down {
                pos[2] += (if dir[2] > 0.0 { 1.0 } else { -1.0 }) * EPS;
            }
            full = !(cross_up || cross_down || exit_side || surface_first || limited);
        } else {
            if mixed_on {
                if event == EVENT_SOFT_HINGE || event == EVENT_DELTA {
                    // Fictitious for the hard processes. A hinge opens a new
                    // flight; a delta continues it (FLIGHT_CONTINUING).
                    if event == EVENT_SOFT_HINGE {
                        let (start_row, len_row) =
                            materials.elastic.mixed_slots(layer_index, n_el)?;
                        let mixed = mixed
                            .as_ref()
                            .ok_or(CoreError::UnsupportedAxes("mixed axis missing"))?;
                        let key = schedule.stream_key(e, straggling.keys)?;
                        let [hx, hy, hz] = *dir;
                        let (rx, ry, rz) = hinge_direction(
                            hx,
                            hy,
                            hz,
                            history.mix_length,
                            *energy,
                            0,
                            n_el,
                            materials.elastic.elsepa_log_energy,
                            materials.elastic.elsepa_log_rate,
                            start_row,
                            len_row,
                            mixed.tables,
                            key,
                            history.draws,
                        )
                        .ok_or(CoreError::Index("mix_tables"))?;
                        // `_rotate_direction_scalar`'s zero denominators raise
                        // ZeroDivisionError under Numba's Python error model.
                        let transverse = if hx.abs() < 0.9 { hy } else { hx };
                        nonzero(hz * hz + transverse * transverse)?;
                        if !rx.is_finite() || !ry.is_finite() || !rz.is_finite() {
                            return Err(CoreError::ZeroDivision);
                        }
                        *dir = [rx, ry, rz];
                        history.draws = history.draws.wrapping_add(2);
                        history.mix_hinge = -1.0;
                        history.flight_id = history.flight_id.wrapping_add(1);
                        history.substep_id = 0;
                    } else {
                        // A rejected proposal has used up its clock; the other
                        // optical depths keep running.
                        if history.mix_end == STEP_END_ELASTIC {
                            history.tau_left = -1.0;
                        } else if inelastic_on && history.mix_end == STEP_END_INELASTIC {
                            history.tau_h = -1.0;
                        } else if radiative_on && history.mix_end == STEP_END_RADIATIVE {
                            history.tau_rad = -1.0;
                        }
                        history.mix_left = -1.0;
                        history.substep_id = history.substep_id.wrapping_add(1);
                    }
                    history.material_steps = history.material_steps.wrapping_add(1);
                    continue;
                }
                // A hard event or surface ends the step (Sec. 4.4, (vi)).
                history.mix_left = -1.0;
                history.mix_hinge = -1.0;
            }
            history.flight_id = history.flight_id.wrapping_add(1);
            (history.substep_id, history.tau_left) = (0, -1.0);
            if inelastic_on {
                history.tau_h = -1.0;
            }
            if radiative_on {
                history.tau_rad = -1.0;
            }
            if cross_up || cross_down {
                pos[2] += (if dir[2] > 0.0 { 1.0 } else { -1.0 }) * EPS;
                if per_electron {
                    history.material_steps = history.material_steps.wrapping_add(1);
                }
                continue;
            }
            // A hard event ends the step without an elastic scatter: the primary
            // loses the transfer and rotates by the sampled recoil.
            if inelastic_on && event == EVENT_HARD_INELASTIC {
                full = false;
                *energy -= hard_w;
                let (hx, hy, hz) = rotate(dx, dy, dz, hard_cos, hard_phi)?;
                *dir = [hx, hy, hz];
            }
            if radiative_on && event == EVENT_HARD_RADIATIVE {
                full = false;
                *energy -= rad_k_ev * 1e-3;
            }
        }
        if full {
            // Axis mixed: an accepted proposal already picked the element.
            // A single-element layer picks it with no draw, LUT or not.
            let element = if mixed_on && mix_element >= 0 {
                usize::try_from(mix_element).map_err(|_| CoreError::Index("mix_element"))?
            } else if n_el == 1 {
                0
            } else if let Some(lut) = &lut {
                let u = schedule.uniform(e, &mut history.draws)?;
                let mut selected = n_el - 1;
                for k in 0..n_el {
                    if lut_lerp_3d(
                        lut.cdf,
                        lut.max_el,
                        lut.energy_nodes()?,
                        layer_index,
                        k,
                        lut_i,
                        lut_f,
                    ) > u
                    {
                        selected = k;
                        break;
                    }
                }
                selected
            } else {
                let target = schedule.uniform(e, &mut history.draws)? * total_rate;
                let mut cumulative = 0.0;
                let mut selected = n_el - 1;
                for i in 0..n_el {
                    let rate = if mixed_on {
                        materials.elastic.mixed_rate(
                            layer_index,
                            i,
                            log_ev,
                            mixed
                                .as_ref()
                                .ok_or(CoreError::UnsupportedAxes("mixed axis missing"))?
                                .hard_fraction(),
                            elastic_ordered.then_some(&mut history.elastic_hint),
                        )?
                    } else if per_electron {
                        materials.elastic.rate(
                            control,
                            layer,
                            layer_index,
                            i,
                            (e_start, log_ev),
                            elastic_ordered.then_some(&mut history.elastic_hint),
                        )?
                    } else {
                        *rate_arr.get(i).ok_or(CoreError::Index("rate_arr"))?
                    };
                    cumulative += rate;
                    if cumulative > target {
                        selected = i;
                        break;
                    }
                }
                selected
            };
            let alpha = if let Some(lut) = &lut {
                let (alpha_i, alpha_f) =
                    lut_index_frac_scalar(*energy, lut.log_e_min, lut.inv_dlog_e, lut.n_energy);
                lut_lerp_3d(
                    lut.alpha,
                    lut.max_el,
                    lut.energy_nodes()?,
                    layer_index,
                    element,
                    alpha_i as usize,
                    alpha_f,
                )
            } else {
                materials.elastic.alpha(
                    control,
                    layer,
                    layer_index,
                    element,
                    *energy,
                    elastic_ordered.then_some(&mut history.elastic_hint),
                )?
            };
            let cos_u = schedule.uniform(e, &mut history.draws)?;
            let phi_u = schedule.uniform(e, &mut history.draws)?;
            // Axis mixed: remap the polar quantile onto the hard part of the
            // angular distribution (identity when the hard fraction is one).
            let cos_u = if let Some(mixed) = &mixed {
                let (start, len) = materials.elastic.elsepa_range(layer_index, element)?;
                mixed_hard_quantile_scalar(
                    cos_u,
                    *energy,
                    materials.elastic.elsepa_log_energy,
                    mixed.hard_fraction(),
                    start,
                    len,
                )
                .ok_or(CoreError::Index("mix_tables"))?
            } else {
                cos_u
            };
            let cos_t = if lut.is_some() {
                sample_cos_theta_from_alpha(alpha, cos_u)
            } else {
                materials.elastic.cosine(
                    control,
                    layer_index,
                    element,
                    *energy,
                    (alpha, cos_u),
                    elastic_ordered.then_some(&mut history.elastic_hint),
                )?
            };
            // Axis cone_split: the in-cone copy of this ELSEPA event, from the
            // incident direction and chosen element, on the separate split-key
            // draws; the caller applies the policy's minimum energy gate.
            let split_here = if cone_split_on {
                let split = split
                    .as_ref()
                    .ok_or(CoreError::UnsupportedAxes("cone_split axis missing"))?;
                control.elastic_model_code == 2 && *energy >= split.policy[1]
            } else {
                false
            };
            let (cone, cos_c) = match &split {
                Some(split) => (split.cone, split.cos_c),
                None => ([0.0; 3], 1.0),
            };
            if split_here {
                let split = split
                    .as_mut()
                    .ok_or(CoreError::UnsupportedAxes("cone_split axis missing"))?;
                let (start, len) = materials.elastic.elsepa_range(layer_index, element)?;
                let key = *split.keys.get(e).ok_or(CoreError::Index("sp_keys"))?;
                let flight = history.flight_id.wrapping_sub(1);
                let (made, ox, oy, oz, w_copy) = cone_split_event(
                    *dir,
                    split.cone,
                    split.cos_c,
                    split.sin_c,
                    split.policy,
                    event_key(key, flight as u64),
                    *energy,
                    materials.elastic.elsepa_log_energy,
                    &materials.elastic.elsepa_angles,
                    start,
                    len,
                )
                .ok_or(CoreError::Index("cone split tables"))?;
                if made {
                    let k_copy = *split.count.get(e).ok_or(CoreError::Index("sp_count"))?;
                    if k_copy < split.capacity {
                        let row = usize::try_from(
                            (e as i64).wrapping_mul(split.capacity).wrapping_add(k_copy),
                        )
                        .map_err(|_| CoreError::Index("sp_pos"))?;
                        *split.pos.get_mut(row).ok_or(CoreError::Index("sp_pos"))? = *pos;
                        *split.dir.get_mut(row).ok_or(CoreError::Index("sp_dir"))? = [ox, oy, oz];
                        *split.energy.get_mut(row).ok_or(CoreError::Index("sp_E"))? = *energy;
                        *split.time.get_mut(row).ok_or(CoreError::Index("sp_t"))? = *clock;
                        *split.weight.get_mut(row).ok_or(CoreError::Index("sp_w"))? = w_copy;
                        *split
                            .flight
                            .get_mut(row)
                            .ok_or(CoreError::Index("sp_flight"))? = flight;
                    }
                    *split.count.get_mut(e).ok_or(CoreError::Index("sp_count"))? =
                        k_copy.wrapping_add(1);
                }
            }
            let (nx, ny, nz) = rotate(dx, dy, dz, cos_t, 2.0 * std::f64::consts::PI * phi_u)?;
            *dir = [nx, ny, nz];
            if split_here && nx * cone[0] + ny * cone[1] + nz * cone[2] >= cos_c {
                // The analog outcome lies in the cone, which the copies
                // represent: the primary ends after this event.
                if let Some(split) = &mut split {
                    *split
                        .killed
                        .get_mut(e)
                        .ok_or(CoreError::Index("sp_killed"))? = true;
                }
                if let Schedule::PerElectron { start, out, .. } = &mut schedule {
                    let i = e - *start;
                    out.set(i, history.local_nseg, EXIT_CONE_SPLIT)?;
                }
                cursor += 1;
                continue;
            }
        }
        if grooved {
            // A re-entry leg is uncharged; every other row is a material step.
            if !reentered {
                history.material_steps = history.material_steps.wrapping_add(1);
                if i64::from(history.material_steps) >= control.max_steps {
                    n_eligible = n_eligible.wrapping_sub(1);
                }
            }
        } else if per_electron {
            // The per-electron step counter advances on every material row,
            // hard-event rows included.
            history.material_steps = history.material_steps.wrapping_add(1);
        }
    }

    if per_electron {
        return Ok(None);
    }
    Ok(Some(if grooved {
        Counts::Grooved([nseg, nvac, n_back, n_trans, n_side, n_cutoff, n_alive])
    } else {
        Counts::Plain([nseg, n_back, n_trans, n_side, n_cutoff, n_alive])
    }))
}

#[derive(Clone, Copy)]
struct History {
    tau_left: f64,
    flight_id: i64,
    substep_id: i64,
    material_steps: i32,
    draws: u64,
    local_nseg: i64,
    tau_h: f64,
    hard_draws: u64,
    tau_rad: f64,
    rad_draws: u64,
    mix_left: f64,
    mix_hinge: f64,
    mix_length: f64,
    mix_bound: [f64; 3],
    mix_end: i64,
    zero_surface_events: i16,
    surface_events: i32,
    elastic_hint: usize,
    inelastic_hint: usize,
    stopping_hint: usize,
    moment_hint: usize,
}

impl History {
    const INITIAL: Self = Self {
        tau_left: -1.0,
        flight_id: 0,
        substep_id: 0,
        material_steps: 0,
        draws: 0,
        local_nseg: 0,
        tau_h: -1.0,
        hard_draws: 0,
        tau_rad: -1.0,
        rad_draws: 0,
        mix_left: -1.0,
        mix_hinge: -1.0,
        mix_length: 0.0,
        mix_bound: [0.0; 3],
        mix_end: 0,
        zero_surface_events: 0,
        surface_events: 0,
        elastic_hint: usize::MAX,
        inelastic_hint: usize::MAX,
        stopping_hint: usize::MAX,
        moment_hint: usize::MAX,
    };
}

fn work_array<T: Copy>(len: usize, initial: T) -> Result<Vec<T>, CoreError> {
    let mut array = Vec::new();
    array
        .try_reserve_exact(len)
        .map_err(CoreError::Allocation)?;
    array.resize(len, initial);
    Ok(array)
}

fn beta_at(energy: f64) -> Result<f64, CoreError> {
    let g = 1.0 + energy / crate::kinematics::MC2_KEV;
    nonzero(g * g)?;
    Ok(beta_from_keV_scalar(energy))
}

fn rotate(dx: f64, dy: f64, dz: f64, cosine: f64, phi: f64) -> Result<(f64, f64, f64), CoreError> {
    // The first normalization in _rotate_direction_scalar needs a transverse
    // basis. The axis-aligned reference makes its squared norm this pair.
    let transverse = if dx.abs() < 0.9 { dy } else { dx };
    nonzero(dz * dz + transverse * transverse)?;
    let result = rotate_direction_scalar(dx, dy, dz, cosine, phi);
    if result.0.is_infinite() || result.1.is_infinite() || result.2.is_infinite() {
        return Err(CoreError::ZeroDivision);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirror of `core_adapters.validate_core_axes`.
    fn validate_core_axes(
        grooved: bool,
        per_electron: bool,
        lut: bool,
        inelastic: bool,
        radiative: bool,
        cone_split: bool,
        mixed: bool,
    ) -> bool {
        !(grooved && lut)
            && !(grooved && inelastic)
            && !(radiative && (grooved || lut))
            && !(cone_split && (grooved || lut || !per_electron))
            && !(mixed && (grooved || lut || cone_split || !per_electron))
    }

    #[test]
    fn core_axes_accepts_every_validate_core_axes_combination() {
        for bits in 0..256_u32 {
            let grooved = bits & 1 != 0;
            let per_electron = bits & 2 != 0;
            let lut = bits & 4 != 0;
            let inelastic = bits & 8 != 0;
            let radiative = bits & 16 != 0;
            let cone_split = bits & 32 != 0;
            let mixed = bits & 64 != 0;
            let expected = validate_core_axes(
                grooved,
                per_electron,
                lut,
                inelastic,
                radiative,
                cone_split,
                mixed,
            );
            let accepted = CoreAxes::new(
                grooved,
                per_electron,
                lut,
                inelastic,
                radiative,
                true,
                cone_split,
                mixed,
            )
            .is_ok();
            assert_eq!(accepted, expected, "axis bits {bits:07b}");
        }
    }
}
