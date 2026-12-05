use pyrite_rng::{counter::stream_uniform, generator::Generator};

use crate::cutoff_bound::add_soft_moment_bound;
use crate::energy_bracket::is_ordered;
use crate::moment_lookup::{MomentTable, table_moments};
use crate::radiative::{self, PackedShapes, RadiativeError};
use crate::scattering::{
    ElsepaAngles, alpha_sr_joy_scalar, elsepa_bracket_hinted, elsepa_cosine_at_bracket,
    elsepa_rate_at_bracket, interp_mott_log_alpha_hinted, sample_cos_theta_from_alpha,
    scatter_rates_mott_scalar, scatter_rates_sr_scalar,
};
use crate::stopping::{MC2_KEV, sbethe_at_log_energy, spliced_compound};
use crate::straggling::ElementTable;

use super::nonzero;

/// Errors from `make_cpu_transport_core.body` or its axis validator.
#[derive(Debug)]
pub enum CoreError {
    /// An array access in the transport body was outside its input.
    Index(&'static str),
    /// A work array for the transport body could not be allocated.
    Allocation(std::collections::TryReserveError),
    /// Rayon could not create the requested worker pool.
    ThreadPool(rayon::ThreadPoolBuildError),
    /// A scalar division would trigger Numba's Python error model.
    ZeroDivision,
    /// Lockstep reached the configured segment limit.
    SegmentBufferExhausted,
    /// A grooved history exceeded `max_steps` surface events.
    GrooveSurfaceEventLimit,
    /// A grooved history repeated zero-length surface events.
    GrooveZeroLengthSurfaceEvents,
    /// A flag combination has no implementation in this port.
    UnsupportedAxes(&'static str),
    /// A scalar kernel received an invalid interpolation table.
    InvalidTable(&'static str),
    /// A ported radiative kernel raised its Numba `ValueError`.
    Radiative(RadiativeError),
}

impl From<RadiativeError> for CoreError {
    fn from(error: RadiativeError) -> Self {
        Self::Radiative(error)
    }
}

/// Checked flags of the ported `make_cpu_transport_core` specializations.
///
/// Every combination `validate_core_axes` accepts is ported: the exact cores,
/// ungrooved or grooved, each lockstep or per-electron, plus the LUT, the shell
/// soft/hard inelastic axis, the coupled radiative axis, and the two opt-in
/// per-electron axes, detector-cone splitting and mixed elastic scattering.
#[derive(Clone, Copy)]
pub struct CoreAxes {
    pub(super) grooved: bool,
    pub(super) per_electron: bool,
    pub(super) lazy_cutoff: bool,
    pub(super) lut: bool,
    pub(super) inelastic: bool,
    pub(super) radiative: bool,
    pub(super) cone_split: bool,
    pub(super) mixed: bool,
}

impl CoreAxes {
    /// Apply `validate_core_axes` exactly; every combination it accepts is ported.
    ///
    /// # Errors
    /// Returns an error if the combination is invalid per `validate_core_axes`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        grooved: bool,
        per_electron: bool,
        lut: bool,
        inelastic: bool,
        radiative: bool,
        lazy_cutoff: bool,
        cone_split: bool,
        mixed: bool,
    ) -> Result<Self, CoreError> {
        let message = if grooved && lut {
            "grooved transport has no LUT specialization"
        } else if grooved && inelastic {
            "shell soft/hard inelastic transport has no grooved specialization"
        } else if radiative && (grooved || lut) {
            "coupled radiative transport has only exact ungrooved specializations"
        } else if cone_split && (grooved || lut || !per_electron) {
            "detector-cone splitting has only exact per-electron specializations"
        } else if mixed && (grooved || lut || cone_split || !per_electron) {
            "mixed elastic transport has only exact per-electron specializations"
        } else {
            return Ok(Self {
                grooved,
                per_electron,
                lazy_cutoff,
                lut,
                inelastic,
                radiative,
                cone_split,
                mixed,
            });
        };
        Err(CoreError::UnsupportedAxes(message))
    }
}

/// Scalar controls from the Numba core’s `control` tuple.
#[derive(Clone, Copy)]
pub struct Control {
    /// Maximum material steps for one history (`max_steps`).
    pub max_steps: i64,
    /// Global lockstep row limit (`max_segments`).
    pub max_segments: i64,
    /// Elastic model tag (0 Rutherford, 1 Mott, 2 ELSEPA).
    pub elastic_model_code: i64,
    /// Propagation tag (0 frozen, 1 midpoint).
    pub energy_model_code: i64,
    /// Fractional step loss cap (`max_dE_frac`).
    pub max_de_frac: f64,
}

/// Flat layer geometry from the Numba core’s `geometry` tuple.
pub struct Geometry<'a> {
    /// Interior interfaces (`internal_bounds`).
    pub internal_bounds: &'a [f64],
    /// Last slab face (`z_total`).
    pub z_total: f64,
    /// Enable the finite prism (`finite_footprint`).
    pub finite_footprint: bool,
    /// Prism width (`width_ang`).
    pub width: f64,
    /// Prism height (`height_ang`).
    pub height: f64,
    /// Layer top faces (`L_top`).
    pub top: &'a [f64],
    /// Layer bottom faces (`L_bot`).
    pub bottom: &'a [f64],
    /// Elements per layer (`L_nel`); the LUT cores bound every element loop by it.
    pub elements: &'a [i32],
}

/// Borrowed `groove` tuple of the grooved specializations
/// (`cores.make_cpu_transport_core` with `grooved=True`).
pub struct Groove<'a> {
    /// Groove period [Ang] (`groove_spacing`).
    pub spacing: f64,
    /// Groove depth [Ang] (`groove_depth`).
    pub depth: f64,
    /// Sine of the tilt polar angle (`groove_st`).
    pub sin_tilt: f64,
    /// Cosine of the tilt polar angle (`groove_ct`).
    pub cos_tilt: f64,
    /// Vacuum row capacity (`max_vac`).
    pub max_vac: i64,
    /// Vacuum leg start points (`vac_start`).
    pub vac_start: &'a mut [[f64; 3]],
    /// Vacuum leg end points (`vac_end`).
    pub vac_end: &'a mut [[f64; 3]],
    /// Vacuum leg energies [keV] (`vac_E`).
    pub vac_energy: &'a mut [f64],
    /// Vacuum leg start clocks (`vac_t0`).
    pub vac_t0: &'a mut [f64],
    /// Vacuum leg electron ids (`vac_id`).
    pub vac_id: &'a mut [i64],
}

/// Lockstep return tuple of the Numba body (`cores.make_cpu_transport_core`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Counts {
    /// Ungrooved: `(nseg, n_back, n_trans, n_side, n_cutoff, n_alive)`.
    Plain([usize; 6]),
    /// Grooved: `(nseg, nvac, n_back, n_trans, n_side, n_cutoff, n_alive)`.
    Grooved([usize; 7]),
}

/// One active element row from the Numba core’s `materials` tuple.
pub struct Layer<'a> {
    /// Element stopping and Urban columns (`L_Zs`, `L_Js`, `L_ks`, `L_coeffs`, `L_E_cross`).
    pub elements: ElementTable<'a>,
    /// Rutherford rate numerator (`L_sr_rate_numer`).
    pub sr_rate_numer: &'a [f64],
    /// Browning rate numerator (`L_mott_numer`).
    pub mott_numer: &'a [f64],
    /// First Browning denominator coefficient (`L_mott_denom1`).
    pub mott_denom1: &'a [f64],
    /// Second Browning denominator coefficient (`L_mott_denom2`).
    pub mott_denom2: &'a [f64],
    /// Joy screening numerator (`L_sr_joy_numer`).
    pub sr_joy_numer: &'a [f64],
}

/// Packed stopping tables from the Numba core’s `sbethe_on` branch.
pub struct Sbethe<'a> {
    /// Populated nodes per layer (`L_sbethe_n`).
    pub counts: &'a [i64],
    /// Row width of the SBETHE tables.
    pub width: usize,
    /// Packed log energies (`L_sbethe_logE`).
    pub log_energy: &'a [f64],
    /// Packed log stopping powers (`L_sbethe_logS`).
    pub log_stopping: &'a [f64],
}

/// Borrowed `materials` and `mott` tables for the exact Numba core.
pub struct Materials<'a> {
    /// Active elements of each layer in composition order.
    pub layers: &'a [Layer<'a>],
    /// `None` selects the analytic splice.
    pub sbethe: Option<Sbethe<'a>>,
    /// Mott and ELSEPA angular tables (`mott`).
    pub elastic: ElasticTables<'a>,
}

/// Borrowed flattened elastic tables from the Numba core’s `mott` tuple.
pub struct ElasticTables<'a> {
    /// Use tabulated Mott screening (`mott_has_table`).
    pub mott_has: &'a [bool],
    /// First Mott node of each element (`mott_start`).
    pub mott_start: &'a [i64],
    /// Mott nodes per element (`mott_len`).
    pub mott_len: &'a [i64],
    /// Columns of the Mott element index tables.
    pub mott_width: usize,
    /// Concatenated Mott log energy grid (`mott_logE_flat`).
    pub mott_log_energy: &'a [f64],
    /// Concatenated Mott log screening parameters (`mott_logA_flat`).
    pub mott_log_alpha: &'a [f64],
    /// First ELSEPA node of each element (`el_start`).
    pub elsepa_start: &'a [i64],
    /// ELSEPA nodes per element (`el_len`).
    pub elsepa_len: &'a [i64],
    /// Columns of the ELSEPA element index tables.
    pub elsepa_width: usize,
    /// Concatenated ELSEPA log energy grid (`el_logE`).
    pub elsepa_log_energy: &'a [f64],
    /// Concatenated ELSEPA log elastic rates (`el_log_rate`).
    pub elsepa_log_rate: &'a [f64],
    /// Angular inversion tables (`el_cdf`, `el_pdf`, `el_mu`, `el_guide`).
    pub elsepa_angles: ElsepaAngles<'a>,
}

/// Borrowed `lut_args` tuple of the LUT specializations (`cores.make_cpu_transport_core`).
pub struct Lut<'a> {
    /// Grid origin in log energy (`lut_log_E_min`).
    pub log_e_min: f64,
    /// Inverse grid spacing (`lut_inv_dlogE`).
    pub inv_dlog_e: f64,
    /// Node count of the energy grid (`lut_n_energy`).
    pub n_energy: i64,
    /// `lut_total_rate`, flat row-major `(n_layers, n_energy)`.
    pub total_rate: &'a [f64],
    /// `lut_dEds`, flat row-major `(n_layers, n_energy)`.
    pub d_eds: &'a [f64],
    /// `lut_inv_beta`, length `n_energy`.
    pub inv_beta: &'a [f64],
    /// `lut_cdf`, flat row-major `(n_layers, max_el, n_energy)`.
    pub cdf: &'a [f64],
    /// `lut_alpha`, flat row-major `(n_layers, max_el, n_energy)`.
    pub alpha: &'a [f64],
    /// Element columns of the 3-D tables (`max_el`).
    pub max_el: usize,
}

/// Borrowed `inelastic_args` tuple of the shell soft/hard axis
/// (`shell_transport.ShellInelasticTables.core_args`).
pub struct Inelastic<'a> {
    /// Per-electron hard-event stream keys (`il_keys`).
    pub keys: &'a [u64],
    /// Hard-loss cutoff [eV] (`il_cutoff_eV`).
    pub cutoff_ev: f64,
    /// Grid node counts per layer (`il_n`).
    pub n_grid: &'a [i64],
    /// `il_logE`, flat row-major `(n_layers, grid_width)`.
    pub log_e: &'a [f64],
    /// `il_rate`, flat row-major `(n_layers, grid_width)`.
    pub rate: &'a [f64],
    /// `il_omega2`, flat row-major `(n_layers, grid_width)`.
    pub omega2: &'a [f64],
    /// Columns of the per-layer grid tables.
    pub grid_width: usize,
    /// Channel counts per layer (`il_nch`).
    pub n_channels: &'a [i64],
    /// `il_ch_rate`, flat row-major `(n_layers, max_ch, grid_width)`.
    pub channel_rate: &'a [f64],
    /// `il_ch_U`, flat row-major `(n_layers, max_ch)`.
    pub channel_u: &'a [f64],
    /// `il_ch_W`, flat row-major `(n_layers, max_ch)`.
    pub channel_w: &'a [f64],
    /// `il_ch_branch`, flat row-major `(n_layers, max_ch)`.
    pub channel_branch: &'a [i64],
    /// `il_ch_code`, flat row-major `(n_layers, max_ch)`.
    pub channel_code: &'a [i64],
    /// Channel columns of the channel tables (`max_ch`).
    pub max_ch: usize,
}

/// Borrowed `radiative_args` tuple of the coupled radiative axis
/// (`hard_radiative.radiative_core_args`).
///
/// The packed physical tables are flat row-major copies of
/// `pack_radiative_layer_tables`; `plasma` is either the per-layer plasma
/// energy vector (exact quadrature, `table == false`) or the packed moment
/// buffer of `pack_transport_moments` (`table == true`), whose first
/// `n_layers` entries are the same per-layer plasma energies.
pub struct Radiative<'a> {
    /// Per-electron radiative stream keys (`rad_keys`).
    pub keys: &'a [u64],
    /// Hard-photon cutoff [eV] (`rad_cutoff_eV`).
    pub cutoff_ev: f64,
    /// Elements per layer (`rad_nel`).
    pub n_elements: &'a [i32],
    /// The same counts as `i64` for `add_soft_moment_bound`.
    pub n_elements_wide: &'a [i64],
    /// Padded incident-energy rows per element (`rad_nT`), flat `(n_layers, max_elements)`.
    pub n_incident: &'a [i32],
    /// Atomic numbers (`rad_Z`), flat `(n_layers, max_elements)`.
    pub atomic_number: &'a [i32],
    /// Number densities [cm^-3] (`rad_ncm3`), flat `(n_layers, max_elements)`.
    pub density: &'a [f64],
    /// Incident energy grids in keV (`rad_incident`), flat 3-D.
    pub incident: &'a [f64],
    /// Nominal reduced-energy rows (`rad_nominal`), flat 3-D.
    pub nominal: &'a [f64],
    /// Per-row upper reduced energies (`rad_top`), flat 3-D.
    pub top: &'a [f64],
    /// Scaled SDCS in mb (`rad_chi`), flat 4-D.
    pub sdcs: &'a [f64],
    /// Row counts of the packed tables.
    pub shapes: PackedShapes,
    /// Per-layer plasma energies or the packed moment buffer (`rad_plasma`).
    pub plasma: &'a [f64],
    /// Layer count (`rad_nel.len()`).
    pub n_layers: usize,
    /// Table mode: `rad_plasma.size != n_layers`.
    pub table: bool,
}

/// Electron state slices from the Numba core’s `state` tuple.
pub struct State<'a> {
    /// Entry mask, cleared at lockstep exits (`alive`).
    pub alive: &'a mut [bool],
    /// Transport clock (`clock`).
    pub clock: &'a mut [f64],
    /// Positions (`pos`).
    pub pos: &'a mut [[f64; 3]],
    /// Directions (`dirs`).
    pub dirs: &'a mut [[f64; 3]],
    /// Kinetic energies (`E_keV`).
    pub energy: &'a mut [f64],
    /// Electron cutoff energies (`E_cut_by_electrons`).
    pub cutoff: &'a [f64],
}

/// Segment output slices from the Numba core’s `segments` tuple.
pub struct Segments<'a> {
    /// Pre-event directions (`seg_dir`).
    pub dir: &'a mut [[f64; 3]],
    /// Midpoints (`seg_mid`).
    pub mid: &'a mut [[f64; 3]],
    /// Lengths (`seg_len`).
    pub len: &'a mut [f64],
    /// Start energies (`seg_E`).
    pub energy: &'a mut [f64],
    /// Start times (`seg_t0`).
    pub t0: &'a mut [f64],
    /// Electron indices (`seg_id`).
    pub id: &'a mut [i64],
    /// Layer indices (`seg_lay`).
    pub layer: &'a mut [i16],
    /// End energies (`seg_E_end`).
    pub energy_end: &'a mut [f64],
    /// End times (`seg_t_end`).
    pub t_end: &'a mut [f64],
    /// Physical flight IDs (`seg_flight`).
    pub flight: &'a mut [i64],
    /// Numerical row IDs within a flight (`seg_substep`).
    pub substep: &'a mut [i64],
    /// Row-end event codes (`seg_event`).
    pub event: &'a mut [i8],
    /// Hard-event transfers [keV] (`seg_hard_W`), shell soft/hard axis only.
    pub hard_w: &'a mut [f64],
    /// Hard-event channel codes (`seg_hard_ch`), shell soft/hard axis only.
    pub hard_ch: &'a mut [i16],
    /// Secondary launch directions (`seg_hard_dir`), empty when off.
    pub hard_dir: &'a mut [[f64; 3]],
    /// Whether the supplied schema enables transport of secondaries.
    pub secondaries: bool,
    /// Hard-photon energies [eV] (`seg_rad_k`), coupled radiative axis only.
    pub rad_k: &'a mut [f64],
    /// Emitting atomic numbers (`seg_rad_Z`), coupled radiative axis only.
    pub rad_z: &'a mut [i16],
}

/// Batch-local results from the Numba core’s `pe_out` tuple.
pub struct PerElectronOutput<'a> {
    /// Rows needed per history (`seg_count`), including overflow.
    pub segment_count: &'a mut [i64],
    /// Termination code per history (`exit_code`).
    pub exit_code: &'a mut [i8],
    /// Vacuum legs needed per history (`vac_count`), grooved cores only.
    pub vac_count: Option<&'a mut [i64]>,
}

/// Urban sampling inputs from the Numba core’s `straggling` tuple.
pub struct Straggling<'a> {
    /// Whether to sample losses (`straggle_on`).
    pub enabled: bool,
    /// Lockstep per-history Urban keys (`stream_keys_arr`).
    pub keys: &'a [u64],
    /// Accumulated sampled losses (`stragg_dE`).
    pub loss: &'a mut [f64],
}

/// Borrowed `split_args` 16-tuple of the detector-cone-split axis
/// (`cone_split._ConeSplitPass.core_args`).
///
/// The copy counts and kill flags are indexed by the global electron; the copy
/// rows by `electron * sp_cap + copy`, exactly as the Numba body addresses them.
/// All eight buffers are outputs of the core.
pub struct Split<'a> {
    /// Detector direction in the transport frame (`sp_nx`, `sp_ny`, `sp_nz`).
    pub cone: [f64; 3],
    /// Cosine of the cone half-angle (`sp_cos_c`).
    pub cos_c: f64,
    /// Sine of the cone half-angle (`sp_sin_c`).
    pub sin_c: f64,
    /// Policy `[target_weight, min_energy_keV, angle_scale or 0]` (`sp_policy`).
    pub policy: [f64; 3],
    /// Per-electron split-decision keys (`sp_keys`).
    pub keys: &'a [u64],
    /// Copy rows per electron (`sp_cap`).
    pub capacity: i64,
    /// Copies made per electron, output (`sp_count`).
    pub count: &'a mut [i64],
    /// Primary-killed flags per electron, output (`sp_killed`).
    pub killed: &'a mut [bool],
    /// Copy positions (`sp_pos`).
    pub pos: &'a mut [[f64; 3]],
    /// Copy directions (`sp_dir`).
    pub dir: &'a mut [[f64; 3]],
    /// Copy energies [keV] (`sp_E`).
    pub energy: &'a mut [f64],
    /// Copy clocks (`sp_t`).
    pub time: &'a mut [f64],
    /// Copy weights (`sp_w`).
    pub weight: &'a mut [f64],
    /// Copy flight ids (`sp_flight`).
    pub flight: &'a mut [i64],
}

impl Split<'_> {
    /// Check the per-electron columns against the electron count; the copy
    /// buffers are bounds-checked per write, like the Numba body.
    pub(super) fn check(&self, ne: usize) -> Result<(), CoreError> {
        if self.keys.len() != ne || self.count.len() != ne || self.killed.len() != ne {
            return Err(CoreError::Index("split_args per-electron columns"));
        }
        Ok(())
    }
}

/// Borrowed `mixed_args` tuple of the mixed-elastic axis
/// (`mixed_elastic.mixed_core_args`).
pub struct Mixed<'a> {
    /// Mean fractional soft energy loss per step (`mix_c2`).
    pub c2: f64,
    /// Per-layer step limits [Angstrom] (`mix_limit`).
    pub limit: &'a [f64],
    /// The split tables ``(hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)``
    /// (`mix_tables`), each as long as the flat ELSEPA energy grid.
    pub tables: [&'a [f64]; 6],
}

impl Mixed<'_> {
    /// The hard fraction column (`mix_tables[0]`).
    pub(super) fn hard_fraction(&self) -> &[f64] {
        self.tables[0]
    }

    /// Check the step limits against the layer count and every split table
    /// against the flat ELSEPA energy-row count.
    pub(super) fn check(&self, layers: usize, energy_rows: usize) -> Result<(), CoreError> {
        if self.limit.len() != layers || self.tables.iter().any(|t| t.len() != energy_rows) {
            return Err(CoreError::Index("mixed_args tables"));
        }
        Ok(())
    }
}

/// RNG and output scheduling from the two exact `adapt_cpu_transport_core` signatures.
pub enum Schedule<'a> {
    /// Electron-major counter streams and batch-local outputs.
    PerElectron {
        /// First global electron index (`e_start`).
        start: usize,
        /// Number of electrons in this batch (`e_count`).
        count: usize,
        /// Number of reserved segment slots per electron (`cap`).
        capacity: usize,
        /// Global electron stream keys (`stream_key`).
        keys: &'a [u64],
        /// Batch-local outputs (`pe_out`).
        out: PerElectronOutput<'a>,
    },
    /// Step-major shared NumPy PCG64 stream.
    Lockstep {
        /// Number of electrons in the lockstep run (`Ne`).
        ne: usize,
        /// Shared random stream (`rng`).
        rng: &'a mut Generator,
    },
}

impl Schedule<'_> {
    pub(super) const fn is_per_electron(&self) -> bool {
        matches!(self, Self::PerElectron { .. })
    }

    pub(super) fn range(&self, alive_len: usize) -> Result<(usize, usize, usize), CoreError> {
        match *self {
            Self::PerElectron { start, count, .. } => {
                let stop = start
                    .checked_add(count)
                    .filter(|&stop| stop <= alive_len)
                    .ok_or(CoreError::Index("run electron range"))?;
                Ok((alive_len, start, stop))
            }
            Self::Lockstep { ne, .. } => Ok((ne, 0, ne)),
        }
    }

    pub(super) fn stream_key(&self, e: usize, lockstep_keys: &[u64]) -> Result<u64, CoreError> {
        let keys = match self {
            Self::PerElectron { keys, .. } => keys,
            Self::Lockstep { .. } => lockstep_keys,
        };
        keys.get(e).copied().ok_or(CoreError::Index("stream_key"))
    }

    pub(super) fn uniform(&mut self, e: usize, draws: &mut u64) -> Result<f64, CoreError> {
        match self {
            Self::PerElectron { keys, .. } => {
                let key = *keys.get(e).ok_or(CoreError::Index("stream_key"))?;
                let value = stream_uniform(key, *draws);
                *draws = draws.wrapping_add(1);
                Ok(value)
            }
            Self::Lockstep { rng, .. } => Ok(rng.random()),
        }
    }

    pub(super) fn slot(
        &self,
        e: usize,
        local: i64,
        global: usize,
    ) -> Result<Option<usize>, CoreError> {
        match *self {
            Self::PerElectron {
                start, capacity, ..
            } => {
                let local = local as usize;
                if local >= capacity {
                    return Ok(None);
                }
                (e - start)
                    .checked_mul(capacity)
                    .and_then(|first| first.checked_add(local))
                    .map(Some)
                    .ok_or(CoreError::Index("segment slot"))
            }
            Self::Lockstep { .. } => Ok(Some(global)),
        }
    }
}

impl Geometry<'_> {
    pub(super) fn check(&self, layers: usize) -> Result<(), CoreError> {
        if layers == 0
            || self.top.len() != layers
            || self.bottom.len() != layers
            || self.internal_bounds.len() != layers - 1
            || self.elements.len() != layers
        {
            return Err(CoreError::Index("geometry layer arrays"));
        }
        Ok(())
    }
}

impl Groove<'_> {
    /// The `groove[:4]` slice of `core_geometry::groove_reentry_scalar`.
    pub(super) fn profile(&self) -> [f64; 4] {
        [self.spacing, self.depth, self.sin_tilt, self.cos_tilt]
    }

    /// Check the vacuum output buffers share one row count.
    pub(super) fn check(&self) -> Result<(), CoreError> {
        let rows = self.vac_start.len();
        if self.vac_end.len() != rows
            || self.vac_energy.len() != rows
            || self.vac_t0.len() != rows
            || self.vac_id.len() != rows
        {
            return Err(CoreError::Index("vacuum buffers"));
        }
        Ok(())
    }
}

impl State<'_> {
    pub(super) fn check(&self, ne: usize) -> Result<(), CoreError> {
        if [
            self.alive.len(),
            self.clock.len(),
            self.pos.len(),
            self.dirs.len(),
            self.energy.len(),
            self.cutoff.len(),
        ]
        .into_iter()
        .any(|len| len != ne)
        {
            return Err(CoreError::Index("electron state arrays"));
        }
        Ok(())
    }
}

impl Segments<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        slot: usize,
        dir: [f64; 3],
        mid: [f64; 3],
        len: f64,
        energy: f64,
        t0: f64,
        electron: usize,
        layer: usize,
        end: Option<(f64, f64, i64, i64, i8)>,
        hard: Option<(f64, i64, Option<[f64; 3]>)>,
        rad: Option<(f64, i16)>,
    ) -> Result<(), CoreError> {
        put(self.dir, slot, dir, "seg_dir")?;
        put(self.mid, slot, mid, "seg_mid")?;
        put(self.len, slot, len, "seg_len")?;
        put(self.energy, slot, energy, "seg_E")?;
        put(self.t0, slot, t0, "seg_t0")?;
        put(self.id, slot, electron as i64, "seg_id")?;
        put(self.layer, slot, layer as i16, "seg_lay")?;
        if let Some((energy_end, t_end, flight, substep, event)) = end {
            put(self.energy_end, slot, energy_end, "seg_E_end")?;
            put(self.t_end, slot, t_end, "seg_t_end")?;
            put(self.flight, slot, flight, "seg_flight")?;
            put(self.substep, slot, substep, "seg_substep")?;
            put(self.event, slot, event, "seg_event")?;
            // The Numba body nests the hard-event columns under the midpoint
            // row schema, exactly like the other end columns.
            if let Some((hard_w, hard_code, hard_dir)) = hard {
                put(self.hard_w, slot, hard_w, "seg_hard_W")?;
                put(self.hard_ch, slot, hard_code as i16, "seg_hard_ch")?;
                if let Some(hard_dir) = hard_dir {
                    put(self.hard_dir, slot, hard_dir, "seg_hard_dir")?;
                }
            }
            if let Some((rad_k, rad_z)) = rad {
                put(self.rad_k, slot, rad_k, "seg_rad_k")?;
                put(self.rad_z, slot, rad_z, "seg_rad_z")?;
            }
        }
        Ok(())
    }
}

fn put<T>(column: &mut [T], i: usize, value: T, name: &'static str) -> Result<(), CoreError> {
    *column.get_mut(i).ok_or(CoreError::Index(name))? = value;
    Ok(())
}

impl PerElectronOutput<'_> {
    pub(super) fn set(&mut self, i: usize, count: i64, code: i8) -> Result<(), CoreError> {
        put(self.segment_count, i, count, "seg_count")?;
        put(self.exit_code, i, code, "exit_code")
    }
}

impl Layer<'_> {
    /// Check the layer's element columns; the LUT cores carry no rate columns.
    pub(super) fn check(&self, lut: bool) -> Result<(), CoreError> {
        let el = &self.elements;
        let rates = [
            self.sr_rate_numer.len(),
            self.mott_numer.len(),
            self.mott_denom1.len(),
            self.mott_denom2.len(),
            self.sr_joy_numer.len(),
        ];
        if [
            el.j_kev.len(),
            el.k.len(),
            el.coeff.len(),
            el.e_cross_kev.len(),
        ]
        .into_iter()
        .any(|len| len != el.z.len())
            || (!lut && rates.into_iter().any(|len| len != el.z.len()))
        {
            return Err(CoreError::Index("material element arrays"));
        }
        Ok(())
    }

    /// Spliced Joy--Luo/Berger--Seltzer stopping over the first `n_el`
    /// elements (`_dEds_spliced_packed_scalar` with a ragged row).
    pub(super) fn spliced_stopping(&self, n_el: usize, energy: f64) -> Result<f64, CoreError> {
        let el = &self.elements;
        if n_el > el.z.len() {
            return Err(CoreError::Index("L_nel"));
        }
        let tau = energy / MC2_KEV;
        let gamma = 1.0 + tau;
        nonzero(gamma * gamma)?;
        for i in 0..n_el {
            let j = el.j_kev[i];
            let cross = el.e_cross_kev[i];
            if energy < cross {
                nonzero(j)?;
            } else {
                let i_rel = j / MC2_KEV;
                nonzero(2.0 * i_rel * i_rel)?;
            }
        }
        nonzero(energy)?;
        nonzero(1.0 - 1.0 / (gamma * gamma))?;
        Ok(spliced_compound(
            &el.j_kev[..n_el],
            &el.k[..n_el],
            &el.coeff[..n_el],
            &el.e_cross_kev[..n_el],
            0.0,
            energy,
        ))
    }

    /// The first `n_el` elements as an Urban sampler table.
    pub(super) fn elements(&self, n_el: usize) -> Result<ElementTable<'_>, CoreError> {
        let el = &self.elements;
        if n_el > el.z.len() {
            return Err(CoreError::Index("L_nel"));
        }
        Ok(ElementTable {
            z: &el.z[..n_el],
            j_kev: &el.j_kev[..n_el],
            k: &el.k[..n_el],
            coeff: &el.coeff[..n_el],
            e_cross_kev: &el.e_cross_kev[..n_el],
        })
    }
}

impl Sbethe<'_> {
    pub(super) fn check(&self, layers: usize) -> Result<(), CoreError> {
        let size = layers
            .checked_mul(self.width)
            .ok_or(CoreError::Index("SBETHE shape"))?;
        if self.counts.len() != layers
            || self.log_stopping.len() != size
            || self.log_energy.len() != size
            || self
                .counts
                .iter()
                .any(|&n| n < 0 || n as usize > self.width)
        {
            return Err(CoreError::Index("SBETHE tables"));
        }
        Ok(())
    }
}

impl Materials<'_> {
    pub(super) fn stopping_grids_ordered(&self) -> bool {
        self.sbethe.as_ref().is_some_and(|table| {
            table.counts.iter().enumerate().all(|(row, &count)| {
                row.checked_mul(table.width)
                    .zip(usize::try_from(count).ok())
                    .is_some_and(|(start, count)| ordered_range(table.log_energy, start, count))
            })
        })
    }

    pub(super) fn stopping(
        &self,
        layer: &Layer<'_>,
        row: usize,
        energy: f64,
        log_energy: Option<f64>,
        hint: Option<&mut usize>,
    ) -> Result<f64, CoreError> {
        if let Some(table) = &self.sbethe {
            let n = *table
                .counts
                .get(row)
                .ok_or(CoreError::Index("L_sbethe_n"))?;
            let n = usize::try_from(n).map_err(|_| CoreError::Index("L_sbethe_n"))?;
            if n == 0 || n > table.width {
                return Err(CoreError::Index("L_sbethe_n"));
            }
            let first = row
                .checked_mul(table.width)
                .ok_or(CoreError::Index("SBETHE tables"))?;
            let end = first
                .checked_add(n)
                .ok_or(CoreError::Index("SBETHE tables"))?;
            let nodes = table
                .log_energy
                .get(first..end)
                .ok_or(CoreError::Index("L_sbethe_logE"))?;
            let values = table
                .log_stopping
                .get(first..end)
                .ok_or(CoreError::Index("L_sbethe_logS"))?;
            // The interpolation kernel expects a clamped endpoint or an
            // interior bracket with both neighbors in the row.
            if energy.is_nan() || energy < 0.0 || nodes[0].is_nan() || nodes[n - 1].is_nan() {
                return Err(CoreError::Index("L_sbethe_logE"));
            }
            Ok(sbethe_at_log_energy(
                nodes,
                values,
                log_energy.unwrap_or_else(|| energy.ln()),
                hint,
            ))
        } else {
            // The packed and ragged Numba stopping kernels use the same ordering.
            layer.spliced_stopping(layer.elements.z.len(), energy)
        }
    }
}

fn ordered_range(nodes: &[f64], start: usize, count: usize) -> bool {
    start
        .checked_add(count)
        .and_then(|end| nodes.get(start..end))
        .is_some_and(is_ordered)
}

impl ElasticTables<'_> {
    pub(super) fn grids_ordered(&self, model_code: i64) -> bool {
        let (nodes, starts, lengths) = match model_code {
            1 => (self.mott_log_energy, self.mott_start, self.mott_len),
            2 => (self.elsepa_log_energy, self.elsepa_start, self.elsepa_len),
            _ => return false,
        };
        starts.iter().zip(lengths).all(|(&start, &len)| {
            usize::try_from(start)
                .ok()
                .zip(usize::try_from(len).ok())
                .is_some_and(|(start, len)| ordered_range(nodes, start, len))
        })
    }

    /// The `(start, length)` slot of element `i` of layer `row`
    /// (`el_start[L, i_el]` of the padded row-major table).
    pub(super) fn elsepa_range(&self, row: usize, i: usize) -> Result<(usize, usize), CoreError> {
        table_range(
            self.elsepa_start,
            self.elsepa_len,
            self.elsepa_width,
            row,
            i,
            "ELSEPA tables",
        )
    }

    /// One layer's `(start, length)` row sliced to its first `n_el` elements.
    ///
    /// The mixed kernels index `start`/`length` as ``l * n_el + i_el``; calling
    /// them with ``l = 0`` and these slices reads ``el_start[L, i_el]`` of the
    /// padded table exactly.
    pub(super) fn mixed_slots(
        &self,
        row: usize,
        n_el: usize,
    ) -> Result<(&[i64], &[i64]), CoreError> {
        let first = row
            .checked_mul(self.elsepa_width)
            .ok_or(CoreError::Index("el_start"))?;
        let end = first
            .checked_add(self.elsepa_width)
            .ok_or(CoreError::Index("el_start"))?;
        let start = self
            .elsepa_start
            .get(first..end)
            .ok_or(CoreError::Index("el_start"))?;
        let length = self
            .elsepa_len
            .get(first..end)
            .ok_or(CoreError::Index("el_len"))?;
        if n_el > start.len() || n_el > length.len() {
            return Err(CoreError::Index("L_nel"));
        }
        Ok((&start[..n_el], &length[..n_el]))
    }

    /// Macroscopic hard elastic rate [1/cm] of one element at `energy`
    /// (`mixed_elastic._mixed_hard_rate_scalar` on this element's slot).
    pub(super) fn mixed_rate(
        &self,
        row: usize,
        i: usize,
        log_ev: f64,
        hard_fraction: &[f64],
        hint: Option<&mut usize>,
    ) -> Result<f64, CoreError> {
        let (start, len) = self.elsepa_range(row, i)?;
        let rate = || CoreError::Index("mixed hard rate table");
        let (node, frac) = elsepa_bracket_hinted(log_ev, self.elsepa_log_energy, start, len, hint)
            .ok_or_else(rate)?;
        Ok(
            elsepa_rate_at_bracket(self.elsepa_log_rate, node, frac).ok_or_else(rate)?
                * hard_fraction.get(node).ok_or_else(rate)?,
        )
    }

    pub(super) fn rate(
        &self,
        control: Control,
        layer: &Layer<'_>,
        row: usize,
        i: usize,
        (energy, log_ev): (f64, f64),
        hint: Option<&mut usize>,
    ) -> Result<f64, CoreError> {
        match control.elastic_model_code {
            2 => {
                let (start, len) = self.elsepa_range(row, i)?;
                let error = CoreError::Index("ELSEPA rate table");
                let (node, frac) =
                    elsepa_bracket_hinted(log_ev, self.elsepa_log_energy, start, len, hint)
                        .ok_or(CoreError::Index("ELSEPA rate table"))?;
                elsepa_rate_at_bracket(self.elsepa_log_rate, node, frac).ok_or(error)
            }
            1 => {
                let root = energy.sqrt();
                nonzero(root)?;
                let (numer, d1, d2) = (
                    layer.mott_numer[i],
                    layer.mott_denom1[i],
                    layer.mott_denom2[i],
                );
                nonzero(energy + d1 * root + d2 / root)?;
                Ok(scatter_rates_mott_scalar(energy, numer, d1, d2))
            }
            _ => {
                nonzero(energy)?;
                nonzero(energy + 1024.0)?;
                nonzero(energy * energy)?;
                let joy = layer.sr_joy_numer[i];
                let alpha = alpha_sr_joy_scalar(joy, energy);
                nonzero(alpha * (1.0 + alpha))?;
                Ok(scatter_rates_sr_scalar(energy, layer.sr_rate_numer[i], joy))
            }
        }
    }

    pub(super) fn alpha(
        &self,
        control: Control,
        layer: &Layer<'_>,
        row: usize,
        i: usize,
        energy: f64,
        hint: Option<&mut usize>,
    ) -> Result<f64, CoreError> {
        if control.elastic_model_code == 2 {
            return Ok(0.0);
        }
        if control.elastic_model_code == 1 {
            let slot =
                table_slot(self.mott_width, row, i).ok_or(CoreError::Index("mott_has_table"))?;
            if *self
                .mott_has
                .get(slot)
                .ok_or(CoreError::Index("mott_has_table"))?
            {
                let (start, len) = table_range(
                    self.mott_start,
                    self.mott_len,
                    self.mott_width,
                    row,
                    i,
                    "Mott tables",
                )?;
                if len == 0 {
                    return Err(CoreError::InvalidTable(
                        "Mott interpolation table must contain at least one point",
                    ));
                }
                let log_alpha = interp_mott_log_alpha_hinted(
                    (energy * 1e3).log10(),
                    self.mott_log_energy,
                    self.mott_log_alpha,
                    start,
                    len,
                    hint,
                )
                .ok_or(CoreError::Index("Mott interpolation table"))?;
                return Ok(10.0_f64.powf(log_alpha));
            }
        }
        nonzero(energy)?;
        Ok(alpha_sr_joy_scalar(layer.sr_joy_numer[i], energy))
    }

    pub(super) fn cosine(
        &self,
        control: Control,
        row: usize,
        i: usize,
        energy: f64,
        (alpha, u): (f64, f64),
        hint: Option<&mut usize>,
    ) -> Result<f64, CoreError> {
        if control.elastic_model_code == 2 {
            let (start, len) = self.elsepa_range(row, i)?;
            let (node, frac) = elsepa_bracket_hinted(
                (energy * 1e3).ln(),
                self.elsepa_log_energy,
                start,
                len,
                hint,
            )
            .ok_or(CoreError::Index("ELSEPA angular table"))?;
            elsepa_cosine_at_bracket(&self.elsepa_angles, node, frac, u)
                .ok_or(CoreError::Index("ELSEPA angular table"))
        } else {
            nonzero(1.0 + alpha - u)?;
            Ok(sample_cos_theta_from_alpha(alpha, u))
        }
    }
}

fn table_slot(width: usize, row: usize, i: usize) -> Option<usize> {
    if i >= width {
        return None;
    }
    row.checked_mul(width)?.checked_add(i)
}

fn table_range(
    start: &[i64],
    len: &[i64],
    width: usize,
    row: usize,
    i: usize,
    name: &'static str,
) -> Result<(usize, usize), CoreError> {
    let read = || {
        let slot = table_slot(width, row, i)?;
        Some((
            usize::try_from(*start.get(slot)?).ok()?,
            usize::try_from(*len.get(slot)?).ok()?,
        ))
    };
    read().ok_or(CoreError::Index(name))
}

impl Lut<'_> {
    /// Check the LUT tables against the layer and node counts.
    pub(super) fn check(&self, layers: usize) -> Result<(), CoreError> {
        let n_energy =
            usize::try_from(self.n_energy).map_err(|_| CoreError::Index("lut_n_energy"))?;
        if n_energy < 2 || self.max_el == 0 {
            return Err(CoreError::Index("lut tables"));
        }
        let row = layers
            .checked_mul(n_energy)
            .ok_or(CoreError::Index("lut tables"))?;
        let cube = row
            .checked_mul(self.max_el)
            .ok_or(CoreError::Index("lut tables"))?;
        if self.total_rate.len() != row
            || self.d_eds.len() != row
            || self.inv_beta.len() != n_energy
            || self.cdf.len() != cube
            || self.alpha.len() != cube
        {
            return Err(CoreError::Index("lut tables"));
        }
        Ok(())
    }

    /// Node count of the energy grid as `usize`.
    pub(super) fn energy_nodes(&self) -> Result<usize, CoreError> {
        usize::try_from(self.n_energy).map_err(|_| CoreError::Index("lut_n_energy"))
    }
}

impl Inelastic<'_> {
    pub(super) fn grids_ordered(&self) -> bool {
        self.n_grid.iter().enumerate().all(|(layer, &count)| {
            self.grid_row(self.log_e, layer)
                .ok()
                .zip(usize::try_from(count).ok())
                .and_then(|(grid, count)| grid.get(..count))
                .is_some_and(is_ordered)
        })
    }

    /// Check the shell tables against the layer counts.
    pub(super) fn check(&self, layers: usize) -> Result<(), CoreError> {
        let grid = layers
            .checked_mul(self.grid_width)
            .ok_or(CoreError::Index("il tables"))?;
        let rates = grid
            .checked_mul(self.max_ch)
            .ok_or(CoreError::Index("il tables"))?;
        let channel_columns = layers
            .checked_mul(self.max_ch)
            .ok_or(CoreError::Index("il tables"))?;
        if self.n_grid.len() != layers
            || self.n_channels.len() != layers
            || self.log_e.len() != grid
            || self.rate.len() != grid
            || self.omega2.len() != grid
            || self.channel_rate.len() != rates
            || self.channel_u.len() != channel_columns
            || self.channel_w.len() != channel_columns
            || self.channel_branch.len() != channel_columns
            || self.channel_code.len() != channel_columns
        {
            return Err(CoreError::Index("il tables"));
        }
        Ok(())
    }

    /// One layer's grid row of `table` (`il_logE[L]`/`il_rate[L]`/`il_omega2[L]`).
    pub(super) fn grid_row<'a>(
        &self,
        table: &'a [f64],
        layer: usize,
    ) -> Result<&'a [f64], CoreError> {
        let first = layer
            .checked_mul(self.grid_width)
            .ok_or(CoreError::Index("il tables"))?;
        let end = first
            .checked_add(self.grid_width)
            .ok_or(CoreError::Index("il tables"))?;
        table.get(first..end).ok_or(CoreError::Index("il tables"))
    }

    /// One layer's `il_ch_rate[L]` row, flat `max_ch x grid_width`.
    pub(super) fn channel_rate_row(&self, layer: usize) -> Result<&[f64], CoreError> {
        let row = self
            .max_ch
            .checked_mul(self.grid_width)
            .ok_or(CoreError::Index("il tables"))?;
        let first = layer
            .checked_mul(row)
            .ok_or(CoreError::Index("il tables"))?;
        let end = first
            .checked_add(row)
            .ok_or(CoreError::Index("il tables"))?;
        self.channel_rate
            .get(first..end)
            .ok_or(CoreError::Index("il tables"))
    }

    /// One layer's channel column of `table` (`il_ch_U[L]` etc.).
    pub(super) fn channel_row<'a, T>(
        &self,
        table: &'a [T],
        layer: usize,
    ) -> Result<&'a [T], CoreError> {
        let first = layer
            .checked_mul(self.max_ch)
            .ok_or(CoreError::Index("il tables"))?;
        let end = first
            .checked_add(self.max_ch)
            .ok_or(CoreError::Index("il tables"))?;
        table.get(first..end).ok_or(CoreError::Index("il tables"))
    }

    /// One layer's channel count (`il_nch[L]`).
    pub(super) fn channels(&self, layer: usize) -> Result<usize, CoreError> {
        let count = *self
            .n_channels
            .get(layer)
            .ok_or(CoreError::Index("il_nch"))?;
        usize::try_from(count).map_err(|_| CoreError::Index("il_nch"))
    }

    /// One layer's grid node count (`il_n[L]`).
    pub(super) fn grid_nodes(&self, layer: usize) -> Result<usize, CoreError> {
        let count = *self.n_grid.get(layer).ok_or(CoreError::Index("il_n"))?;
        usize::try_from(count).map_err(|_| CoreError::Index("il_n"))
    }
}

impl Radiative<'_> {
    /// Check the packed tables and keys against the layer and electron counts.
    pub(super) fn check(&self, layers: usize, ne: usize) -> Result<(), CoreError> {
        let per_element = layers
            .checked_mul(self.shapes.max_elements)
            .ok_or(CoreError::Index("radiative tables"))?;
        let per_row = per_element
            .checked_mul(self.shapes.max_incident)
            .ok_or(CoreError::Index("radiative tables"))?;
        let per_sdcs = per_row
            .checked_mul(self.shapes.n_reduced)
            .ok_or(CoreError::Index("radiative tables"))?;
        let per_nominal = per_element
            .checked_mul(self.shapes.n_reduced)
            .ok_or(CoreError::Index("radiative tables"))?;
        if self.n_layers != layers
            || self.n_elements.len() != layers
            || self.n_elements_wide.len() != layers
            || self.keys.len() != ne
            || self.n_incident.len() != per_element
            || self.atomic_number.len() != per_element
            || self.density.len() != per_element
            || self.incident.len() != per_row
            || self.top.len() != per_row
            || self.nominal.len() != per_nominal
            || self.sdcs.len() != per_sdcs
            || self.plasma.len() < layers
            || self.shapes.max_elements == 0
            || self.shapes.n_reduced < 2
            || self.table != (self.plasma.len() != layers)
        {
            return Err(CoreError::Index("radiative tables"));
        }
        Ok(())
    }

    /// The row-start soft/hard moments `(soft eV/Angstrom, hard 1/Angstrom)`
    /// of one layer (`table_moments` in table mode, `exact_moments` otherwise).
    ///
    /// `element_rates` is overwritten on the exact path, exactly as the Numba
    /// body passes `rad_element_rates` there and `rad_scratch_rates` to the
    /// cutoff and midpoint queries.
    pub(super) fn moments(
        &self,
        layer: usize,
        energy_ev: f64,
        element_rates: &mut [f64],
        prepared: Option<&MomentTable<'_>>,
        log_ev: Option<f64>,
        hint: &mut usize,
    ) -> Result<(f64, f64), CoreError> {
        if let Some(table) = prepared {
            Ok(table.lookup(energy_ev, log_ev.unwrap_or_else(|| energy_ev.ln()), hint)?)
        } else if self.table {
            Ok(table_moments(self.plasma, self.n_layers, layer, energy_ev)?)
        } else {
            Ok(radiative::layer_moments_scalar(
                self.n_elements,
                self.n_incident,
                self.atomic_number,
                self.density,
                self.incident,
                self.nominal,
                self.top,
                self.sdcs,
                self.shapes,
                layer,
                energy_ev,
                self.cutoff_ev,
                element_rates,
                *self
                    .plasma
                    .get(layer)
                    .ok_or(CoreError::Index("rad_plasma"))?,
            )?)
        }
    }

    /// The hard-event total rate `mu_event` of one layer at `energy_ev`
    /// (`radiative_layer_moments_scalar` on `rad_scratch_rates`).
    ///
    /// The Numba body passes the whole `rad_plasma` buffer as the per-layer
    /// plasma argument in both modes; its first `n_layers` entries are the
    /// per-layer plasma energies.
    pub(super) fn event_moments(
        &self,
        layer: usize,
        energy_ev: f64,
        scratch: &mut [f64],
    ) -> Result<f64, CoreError> {
        let (_, hard) = radiative::layer_moments_scalar(
            self.n_elements,
            self.n_incident,
            self.atomic_number,
            self.density,
            self.incident,
            self.nominal,
            self.top,
            self.sdcs,
            self.shapes,
            layer,
            energy_ev,
            self.cutoff_ev,
            scratch,
            *self
                .plasma
                .get(layer)
                .ok_or(CoreError::Index("rad_plasma"))?,
        )?;
        Ok(hard)
    }

    /// Photon energy [eV] and emitting `Z` of a hard radiative event
    /// (`_sample_hard_photon`).
    pub(super) fn sample_hard_photon(
        &self,
        target: f64,
        u_k: f64,
        layer: usize,
        energy_ev: f64,
        element_rates: &[f64],
    ) -> Result<(f64, i32), CoreError> {
        Ok(radiative::sample_hard_photon(
            target,
            u_k,
            self.n_elements,
            self.n_incident,
            self.atomic_number,
            self.incident,
            self.nominal,
            self.top,
            self.sdcs,
            self.shapes,
            layer,
            energy_ev,
            self.cutoff_ev,
            element_rates,
            self.plasma,
        )?)
    }

    /// Add the table soft radiative stopping bound (`add_soft_moment_bound`)
    /// to `bound`, or refuse; `cutoff_kev` is `E_cut_by_electrons`.
    pub(super) fn add_soft_moment_bound(
        &self,
        ok: bool,
        bound: &mut [f64],
        cutoff_kev: &[f64],
    ) -> bool {
        add_soft_moment_bound(ok, bound, self.n_elements_wide, self.plasma, cutoff_kev)
    }
}
