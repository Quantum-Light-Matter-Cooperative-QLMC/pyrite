"""
sweep.py
============

Define a parameter sweep and expand it into the typed per-case records that
``montecarlo.run_case`` consumes.

The driver notebook sets ONE :class:`Sweep`. Every physical parameter accepts
**either a single value (fixed) or a sequence/array (swept)**; :func:`build_cases`
takes the Cartesian product over whatever is swept. So

    Sweep(tilt_deg=30.0,               tilt_azim_deg=0.0)          # one case geometry
    Sweep(tilt_deg=np.linspace(1,36,14), tilt_azim_deg=[0,9,18])   # 14*3 geometries

The beam (central energy, transverse spot, longitudinal bunch, rep-rate) lives
on ``Sweep.beam`` as a :class:`BeamSpec`; ``beam.energy_keV`` is the primary
swept axis and accepts a scalar or sequence like any other grid.

are both valid and need no other code changes.

Crystallography (composition, dominant reflections, zone axis, B-factor)
is looked up per material; the detector geometry defaults to the
2x2 Timepix3 quad. Only ``materials.crystal`` and the immutable material catalog
are imported here (no GPU), so this module is cheap to import and test.

Validation: surface-hkl-orientation
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._cascade_rng_policy import CASCADE_RNG_MODEL
from .._cxr_grid_policy import (
    AUTOMATIC_BANDWIDTH_POLICY,
    RESONANCE_BANDWIDTH_POLICY,
    STOP_ROUND_TO_EV,
    CxrGridPolicy,
    CxrGridToleranceError,
    cxr_quadrature_from_payload,
    cxr_start_eV,
    default_bandwidth_policy,
    environment_overrides_present,
    kinematic_cxr_stop_eV,
    resolve_cxr_grid_policy,
)
from .._energy_bins import EnergyBins
from .._energy_grid_encoding import encode_energy_grid
from .._grid_semantics import resolution_num
from .._numerics import (
    DEFAULT_INELASTIC_CUTOFF_EV,
    default_radiative_cutoff,
    resolve_inelastic_numerics,
    validate_bremsstrahlung_model,
    validate_elastic_model,
)
from .._precision import Precision
from ..detectors import Detector
from ..materials import CATALOG, LayerSpec
from ..materials.crystal import reciprocal_g_vector
from ..montecarlo.bunch_front import BunchFrontTilt, resolve_front_tilt
from ..montecarlo.case import Case
from ..montecarlo.transverse import TransverseDistribution, resolve_transverse_distribution
from ._continuum_case_grid import (
    case_brem_resolver,
    floored_brem_case_grid,
)
from .beam_cases import beam_case_keys, beam_distribution_keys
from .bremsstrahlung_cases import (
    radiative_case_keys,
    require_coupled_radiative,
    resolve_auto_bremsstrahlung,
)
from .cost import (  # noqa: F401  (re-exported: pyrite.campaign.sweep is the stable import path)
    _COST_E_CUT_KEV,
    _csda_profile,
    _dEds_magnitude_keV_per_ang,
    _grid_key,
    _mean_segments_per_electron,
    case_cost,
    scan_grid_rows,
    sweep_cost_weights,
)
from .flat_geometry import (  # noqa: F401  (re-exported: pyrite.campaign.sweep is the stable import path)
    _RetiredFlatInput,
    retired_flat_input,
    target_flat_fields,
    target_from_flat,
    target_replace,
)
from .geometry import (  # noqa: F401  (re-exported: pyrite.campaign.sweep is the stable import path)
    BlazedGrooves,
    Footprint,
    Layer,
    LoweredTarget,
    ResolvedCut,
    ScalarOrSeq,
    Slab,
    Stack,
    Target,
    _radiator,
    _reject_banned_angles,
    _seq,
    _unique_angles,
    crystal_params,
    film_on_substrate_layers,
    geometry_table,
    layer_radiator,
    resolve_crystal_cut,
    stack_layers,
    substrate_composition,
    substrate_radiator,
)
from .inelastic_cases import (
    resolve_atomic_electron_deflection,
    resolve_auto_inelastic,
    validate_explicit_shell_cases,
)
from .longitudinal import LongitudinalDistribution
from .mosaic_route import film_crystal_key, mosaic_case_keys
from .reflection_selection import fiber_case_fields, fiber_line_axis, sweep_fiber, with_sources

MATERIAL_LABELS = {key: material.label for key, material in CATALOG.materials.items()}


# ---- beam phase space -------------------------------------------------------
# Speed of light in transport-clock units: the electron clock is sum(L/beta) in
# Angstrom (c=1), so a bunch length in fs converts via c = 2997.924580 Ang/fs.
# Mirrors plots.trajectories.C_ANG_PER_FS (the same physical constant; kept in
# sync so a bunch sampled in fs and an age plotted in fs use one conversion).
C_ANG_PER_FS = 2997.924580

if TYPE_CHECKING:
    from ..montecarlo.gdf import GDFBeam

_UNSET = object()


@dataclass(frozen=True)
class BeamSpec:
    """The full electron-beam phase-space description, in one object.

    A beam is a distribution over the 6-D phase space ``(x, x', y, y', z/t, d)``
    plus its central energy ``E0``. This dataclass owns every *beam* property --
    what describes the electrons *before* they reach the crystal -- so the whole
    beam lives in one place instead of being scattered across ``Sweep`` and
    ``results.Settings``. Fields, staged by what is wired today vs. reserved as a
    documented extension point (inert default -> bit-for-bit legacy):

    * ``energy_keV`` -- central beam kinetic energy, the primary swept axis
      (``build_cases`` products over it). Scalar or sequence.
    * ``transverse_fwhm_x_mm`` / ``_y_mm`` -- per-plane Gaussian spot FWHM [mm]
      (the old isotropic ``Sweep.beam_fwhm_mm``, now elliptical -- decision 8).
      ``None`` on both recovers the legacy point-source beam. Use
      :meth:`isotropic` for the common equal-plane spot.
    * ``bunch_length_fs`` -- RMS longitudinal bunch length [fs] (THIS task).
      ``None`` -> legacy point bunch (all electrons at t=0). ``long_shape`` picks
      the sampling law; ``long_offsets_fs`` supplies explicit per-particle
      offsets (overriding the shape). Incoherent today, so a no-op on the
      spectrum -- the sampled offsets are the input the future coherent form
      factor consumes.
    * ``longitudinal`` -- frozen declarative Gaussian, wavelength-matched
      microtrain, or compressed-bunch policy. It is mutually exclusive with
      the legacy flat bunch fields and resolves per material/energy/geometry
      case without depending on macro-particle count.
    * ``rep_rate_hz`` / ``bunch_charge_pc`` -- pulsed-source rep rate and
      single-bunch charge; a detected-flux multiplier only, and the source of
      truth for average current ``I = bunch_charge_pc * rep_rate_hz``.
    * ``transverse`` -- frozen declarative Courant-Snyder policy, the canonical
      way to give the beam a finite emittance. Normalized emittance is stored
      and the geometric value is derived per case, because geometric emittance
      is not invariant across the swept ``energy_keV`` axis. Mutually exclusive
      with the legacy spot FWHMs, which describe a zero-emittance waist.
    * ``energy_spread_frac`` -- RMS relative energy deviation, sampled as an
      independent uncorrelated draw (no chirp model: ``<t delta> = 0``).
    * Divergence is not a field: it is derived (:meth:`derived_divergence_mrad`)
      from a ``transverse`` policy at the case energy, because the physical RMS
      slope of one beam falls as ``1/sqrt(beta*gamma)``.

    This flat record is the internal lowering target of the public
    :class:`pyrite.Beam`, which holds one sub-object per kind of property.

    Reference plane: every field describes the beam **at the crystal entrance
    face**. There is no space-charge model and no source-to-crystal beamline
    transport, so gun-exit numbers must not be entered here and read as
    physical. See ``docs/physics/beam-transport/beam-phase-space.md``.

    Mean-vs-spread: each phase-space axis has a *mean* set elsewhere (energy mean
    = ``energy_keV``; direction mean = tilt geometry; position mean = origin) and
    a *spread* owned here (``energy_spread_frac``, the ``transverse`` policy, the
    transverse FWHMs). Macro-particle *counts* (``n_electrons``) are numerical
    sampling, NOT a beam property, and deliberately stay out of ``BeamSpec``.
    Charge and rep rate are normalization, not phase space, and stay inert on
    the sampler.
    """

    energy_keV: ScalarOrSeq = (30.0, 45.0, 60.0)
    transverse_fwhm_x_mm: float | None = 1.0
    transverse_fwhm_y_mm: float | None = 1.0
    bunch_length_fs: float | None = None
    long_shape: str = "gaussian"
    long_offsets_fs: tuple[float, ...] | None = None
    longitudinal: LongitudinalDistribution | None = None
    transverse: TransverseDistribution | None = None
    rep_rate_hz: float = 5000.0
    bunch_charge_pc: float = 1.0
    energy_spread_frac: float | None = None
    bunch_front_tilt: BunchFrontTilt | None = None
    source: str = "analytic"
    gdf_shape_only: bool = False
    gdf_path: str | None = None
    gdf_time_s: float | None = None
    gdf_time_tolerance_s: float = 1e-15
    gdf_screen_position_m: float | None = None
    gdf_screen_tolerance_m: float = 1e-9
    gdf_normalization: str = "pyrite_current"
    gdf_z_origin_m: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bunch_front_tilt", resolve_front_tilt(self.bunch_front_tilt))

    def gdf_beam(self) -> GDFBeam | None:
        """Validate source settings and load a GPT snapshot when selected."""
        if not isinstance(self.gdf_shape_only, bool):
            raise ValueError("gdf_shape_only must be a boolean")
        if self.source not in {"analytic", "gpt_gdf"}:
            raise ValueError("beam source must be analytic or gpt_gdf")
        if self.source == "analytic":
            if (
                self.gdf_shape_only
                or self.gdf_path is not None
                or self.gdf_time_s is not None
                or self.gdf_screen_position_m is not None
                or self.gdf_screen_tolerance_m != 1e-9
                or self.gdf_z_origin_m is not None
                or self.gdf_normalization != "pyrite_current"
                or self.gdf_time_tolerance_s != 1e-15
            ):
                raise ValueError("GDF settings require source='gpt_gdf'")
            return None
        if not self.gdf_path:
            raise ValueError("gpt_gdf requires gdf_path")
        if self.gdf_z_origin_m is None or not np.isfinite(self.gdf_z_origin_m):
            raise ValueError(
                "gpt_gdf requires explicit finite gdf_z_origin_m (target origin in GPT lab coordinates)"
            )
        if (
            self.transverse is not None
            or self.longitudinal is not None
            or self.bunch_length_fs is not None
            or self.long_offsets_fs is not None
            or self.energy_spread_frac is not None
            or self.long_shape != "gaussian"
            or self.transverse_fwhm_x_mm is not None
            or self.transverse_fwhm_y_mm is not None
            or self.bunch_front_tilt is not None
        ):
            raise ValueError(
                "gpt_gdf is incompatible with analytic phase-space fields; clear both spot FWHMs"
            )
        rate = self.rep_rate_hz
        if self.gdf_normalization == "gdf_charge":
            if rate is None or not np.isfinite(rate) or rate <= 0:
                raise ValueError("gdf_charge requires finite positive rep_rate_hz")
        from ..montecarlo.gdf import load_gdf_beam

        return load_gdf_beam(
            self.gdf_path,
            self.gdf_time_s,
            self.gdf_time_tolerance_s,
            self.gdf_normalization,
            screen_position_m=self.gdf_screen_position_m,
            screen_tolerance_m=self.gdf_screen_tolerance_m,
        )

    def derived_divergence_mrad(self, energy_keV: float) -> tuple[float, float] | None:
        """Per-plane RMS slope [mrad] at ``energy_keV``, or ``None`` if collimated.

        Divergence is derived rather than stored, because it cannot be right
        across a multi-energy sweep: at fixed normalized emittance the physical
        RMS slope falls as ``1/sqrt(beta*gamma)``.
        """
        if self.transverse is None:
            return None
        resolved = resolve_transverse_distribution(self.transverse, energy_keV=energy_keV)
        return (resolved.x.sigma_slope_rad * 1e3, resolved.y.sigma_slope_rad * 1e3)

    @classmethod
    def isotropic(cls, transverse_fwhm_mm: float | None = 1.0, **kw: Any) -> BeamSpec:
        """Convenience ctor for an azimuthally-symmetric spot (x == y)."""
        return cls(
            transverse_fwhm_x_mm=transverse_fwhm_mm,
            transverse_fwhm_y_mm=transverse_fwhm_mm,
            **kw,
        )

    @classmethod
    def with_transverse(cls, transverse: TransverseDistribution, **kw: Any) -> BeamSpec:
        """Convenience ctor for a Courant-Snyder beam, clearing the legacy spot.

        The spot FWHMs default to 1 mm, and they are mutually exclusive with a
        ``transverse`` policy, so they have to be cleared explicitly. This does
        that in one step rather than making every caller remember it.
        """
        return cls(
            transverse=transverse,
            transverse_fwhm_x_mm=None,
            transverse_fwhm_y_mm=None,
            **kw,
        )


def beam_replace(beam: BeamSpec, **changes: Any) -> BeamSpec:
    """:func:`dataclasses.replace` for a :class:`BeamSpec` that also accepts the
    legacy isotropic aliases ``beam_fwhm_mm`` / ``transverse_fwhm_mm`` (each sets
    BOTH transverse planes). Used to route the historical scalar-spot overrides
    onto the per-plane fields without every call site knowing the split."""
    iso = changes.pop("transverse_fwhm_mm", _UNSET)
    if iso is _UNSET:
        iso = changes.pop("beam_fwhm_mm", _UNSET)
    else:
        changes.pop("beam_fwhm_mm", None)
    if iso is not _UNSET:
        changes.setdefault("transverse_fwhm_x_mm", iso)
        changes.setdefault("transverse_fwhm_y_mm", iso)
    return replace(beam, **changes)


def pm(*hkls: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Return reflections together with their negatives."""
    return [item for hkl in hkls for item in (tuple(hkl), tuple(-x for x in hkl))]


# ---- Timepix3 quad geometry (fixed hardware) --------------------------------
TIMEPIX3_PIXEL_PITCH_M = 55e-6
TIMEPIX3_CHIP_WIDTH_M = 256 * TIMEPIX3_PIXEL_PITCH_M
TIMEPIX3_DISTANCE_M = 0.4
TIMEPIX3_DTHETA_OBS_DEG = float(
    np.degrees(2 * np.arctan((TIMEPIX3_CHIP_WIDTH_M / 2) / TIMEPIX3_DISTANCE_M))
)
TIMEPIX3_DOMEGA_SR = float(TIMEPIX3_CHIP_WIDTH_M**2 / TIMEPIX3_DISTANCE_M**2)


@dataclass(frozen=True)
class SourceDirection:
    """Lowering reference only; no detector acceptance, response or acquisition.

    Source callers supply an explicit common energy grid and replace this
    reference direction during scoring. Targeted longitudinal policies are
    rejected by the source API because they require a single observation.
    """

    observation_angle_deg: float = 90.0


@dataclass
class Sweep:
    """One parameter sweep.

    ``target`` owns the whole geometry: the film, its swept thickness/tilt, the
    footprint, any entrance face, and any layers beneath it. The flat geometry
    spellings (``thickness_ang``, ``tilt_deg``, ``tilt_azim_deg``,
    ``crystal_width_mm``, ``crystal_height_mm``, ``groove_spacing_ang``,
    ``substrate``, ``substrate_thickness_ang``, ``stack``,
    ``allow_normal_incidence``, ``mosaic``) remain accepted as construction-time aliases
    that build that target; they are ``InitVar``s, so they do NOT survive as
    attributes -- read geometry through ``sweep.target`` (or
    :func:`~pyrite.campaign.flat_geometry.target_flat_fields` for the flat view).
    Passing both ``target=`` and any flat geometry input is an error.

    Each of ``target.thickness``, ``beam.energy_keV``, ``target.tilt_deg``, and
    ``target.tilt_azim_deg`` is either a single number (fixed) or a
    sequence/array (swept); build_cases() takes the product. The transverse
    crystal dimensions must be both ``None`` (the infinite slab) or both
    strictly positive full dimensions in mm; they default to a finite 5x5 mm
    footprint.

    ``beam`` is the :class:`BeamSpec` owning EVERY beam property: the swept
    central ``energy_keV`` (moved off ``Sweep`` -- decision 2), the transverse
    spot (the old ``beam_fwhm_mm``, now per-plane -- decision 8), and the
    longitudinal bunch / rep-rate / (future) emittance fields. Defaults to
    ``BeamSpec()`` -- a 1 mm isotropic spot, point bunch, 5 kHz / 1 pC.
    The remaining fields are fixed setup that rarely changes per run.

    Validation: blazed-groove-geometry
    """

    # ``material`` stays a real field: it is the sweep's identity, read far
    # beyond geometry. ``__post_init__`` keeps it == ``target.material``, so it
    # is a mirror of the target rather than a second source of truth.
    material: str | None = None
    thickness_ang: InitVar[ScalarOrSeq] = retired_flat_input("thickness_ang")
    beam: BeamSpec = field(default_factory=BeamSpec)
    tilt_deg: InitVar[ScalarOrSeq] = retired_flat_input("tilt_deg")
    tilt_azim_deg: InitVar[ScalarOrSeq] = retired_flat_input("tilt_azim_deg")
    # Optional electron-count grids (catalog ``[profiles.*]`` settings,
    # ``n_electrons`` / ``n_electrons_brem`` keys): None -> build_cases falls
    # back to the caller's settings-level counts. Single values are typical;
    # multiple values sweep transport statistics like any other grid, and the
    # case name gains a ``ne=<line>/<brem>`` suffix so checkpoint resume
    # (keyed on (name, E0_keV)) never conflates statistics variants.
    n_electrons: ScalarOrSeq | None = None
    n_electrons_brem: ScalarOrSeq | None = None
    groove_spacing_ang: InitVar[float | None] = retired_flat_input("groove_spacing_ang")
    # Blazed sawtooth grooves on the beam-entrance face (docs/superpowers/
    # plans/2026-07-23-blazed-groove-geometry.md). Scalar, not sweepable in
    # v1. Requires tilt_azim_deg == 180, 0 < tilt_deg < 90, theta_obs = 90,
    # and no substrate/stack. A finite footprint IS compatible and is the
    # default -- see geometry.BlazedGrooves, which owns those rules now.
    crystal_width_mm: InitVar[ScalarOrSeq | None] = retired_flat_input("crystal_width_mm")
    crystal_height_mm: InitVar[ScalarOrSeq | None] = retired_flat_input("crystal_height_mm")
    # fixed setup (single values) ------------------------------------------
    theta_obs_deg: InitVar[float | None] = None
    n_families: int | None = None
    # Optional resolved-profile cap applied after catalog-pinned or dynamically
    # selected reflections. None preserves the complete production set.
    max_reflections: int | None = None
    # Measured reflection selection (#1173): the spectrum phase scores
    # |g| shells up to the f0 cap until the estimated in-band tail is at most
    # this fraction of the kept line yield. Both knobs omitted selects 1e-3.
    line_yield_tolerance: float | None = None
    # Full-fiber FiberAverage (#1483, ADR-0024); None: basal. Keyword-only, so
    # legacy positional construction keeps its argument order.
    cxr_fiber: Any = field(default=None, kw_only=True)
    dtheta_obs_deg: InitVar[float | None] = None
    domega_sr: InitVar[float | None] = None
    beam_uvw: tuple | None = None  # None -> per-material default
    # GPU memory knobs: segments per matmul in the spectrum / brem kernels (None
    # -> 40000 / 20000 defaults). Lower them (e.g. 4000) to cap peak GPU memory on
    # a busy or shared device; the cost is only a little extra loop overhead.
    spec_chunk: int | None = None
    brem_chunk: int | None = None
    # crystal mosaicity (the INITIAL ANALYTIC broadening; switchable per run).
    #   mosaic=False (default) -> OFF: perfect crystal, an exact no-op.
    #   mosaic=True            -> apply the per-crystal mosaic_fwhm_deg from
    #       the catalog. Crystals without a value (diamond, silicon, the
    #       TMDs) stay perfect even with mosaic=True, so this is the "optional,
    #       excluding crystals which lack such data" switch -- HOPG has a value (0.8
    #       deg) and so DOES broaden when mosaic=True.
    #   mosaic_fwhm_deg        -> override the per-crystal value for ALL crystals in
    #       the sweep (e.g. HOPG ZYA 0.4 / ZYB 0.8 / ZYH 3.5), or supply one for a
    #       crystal that has none. Ignored unless mosaic=True.
    #   mosaic_grade           -> a named commercial grade of the film crystal
    #       (catalog ``mosaic_grades``; HOPG: ZYA, ZYB, ZYH, HAPG), resolved to its
    #       nominal FWHM; exclusive with mosaic_fwhm_deg. None keeps the catalog
    #       default grade (HOPG ZYB). Ignored unless mosaic=True (#1497).
    # ``mosaic`` is a property of the target crystal, so it lives on
    # ``Sweep.target`` and this is an alias that normalizes onto it. The
    # ``mosaic_fwhm_deg`` override stays here: it is a run-level substitution for
    # the catalog value, not target state.
    mosaic: InitVar[bool] = retired_flat_input("mosaic")
    mosaic_fwhm_deg: float | None = None
    mosaic_grade: str | None = field(default=None, kw_only=True)
    # how the mosaic broadening (when mosaic=True) is applied:
    #   "auto" (default)      -> "mc-sampled" (256 draws/history unless mosaic_nodes
    #       is set) for incoherent emission; "analytic" with a warning for coherent
    #       emission, and "analytic" for full-fiber runs (#1207,
    #       campaign.mosaic_route.MOSAIC_ROUTE_DEFAULT_MODEL).
    #   "analytic"            -> the cheap energy-shift Gaussian added in quadrature
    #       at detector convolution (results.store_result); the response-free source spectrum is
    #       untouched, so one record re-broadens to any grade (plot_mosaic_comparison).
    #   "mc"                  -> the EXACT per-orientation average INSIDE mc_cxr_spectrum
    #       (broadens PXR+CBS, captures the amplitude variation + asymmetric lineshape
    #       and the mosaic yield change); the analytic term is then suppressed so the
    #       broadening is not double-counted. Costs mosaic_nodes**2 x the line hot loop
    #       (serial under CuPy). See docs/physics/materials/crystal-mosaicity.md.
    #   "mc-sampled"          -> that average from mosaic_nodes tilts drawn per history (#1185).
    mosaic_route: str = "auto"
    # "mc": GH nodes/tilt axis (K=nodes^2); "mc-sampled": draws/history. None
    # resolves to 5 or 256 (campaign.mosaic_route, #1207).
    mosaic_nodes: int | None = None
    # Per-call automatic line-grid policy (issue #101). The TOP of the precedence
    # chain together with an explicit ``EnergyBins.cxr``: supplying one here
    # outranks ``PYRITE_ENERGY_GRID_*`` and any stored catalog row. Accepts
    # ``max_spacing_eV``, ``backend_safety_ulps``, ``max_points``, and a
    # per-observable ``rtol`` mapping. ``None`` leaves the chain to env > stored
    # artifact > built-in automatic resolution.
    cxr_grid_policy: dict[str, Any] | None = None
    # film-on-substrate stack (optional; multilayer feature, docs/physics/materials/multilayer-materials.md).
    # substrate=None -> free-standing film (unchanged). Otherwise each case gets an
    # abs_layers stack that drives BOTH multilayer electron transport (substrate
    # backscatter into the film + substrate bremsstrahlung) AND cross-stack
    # self-absorption of the film's lines/brem. Every CRYSTALLINE layer radiates its
    # own coherent PXR/CBS lines (the film, and a crystalline substrate e.g.
    # "silicon" or "sapphire"), summed incoherently; an amorphous substrate ("sio2") adds
    # only brem + absorption.
    # RETIRED in favour of ``target=Stack.on_substrate(...)``: still accepted,
    # but it warns. The catalog TOML keeps its own ``substrate`` key -- that is a
    # data vocabulary, not the object model.
    substrate: InitVar[str | None] = retired_flat_input("substrate")
    substrate_thickness_ang: InitVar[float] = retired_flat_input("substrate_thickness_ang")
    # general N-layer stack under the film (mutually exclusive with substrate=;
    # substrate="x" is sugar for stack=(LayerSpec("x", substrate_thickness_ang),)).
    # Each LayerSpec carries its own thickness + orientation (beam_uvw, azimuth_deg),
    # so e.g. a few-layer film / thin a-SiO2 / thick crystalline Si device stack
    # is stack=(LayerSpec("sio2", 2850), LayerSpec("silicon", 5e6)).
    stack: InitVar[Sequence[LayerSpec] | None] = retired_flat_input("stack")
    # Transport-only escape hatch for the polar tilt_deg==0 ban (issue_notes.md
    # #1). tilt=0 is a degenerate ZERO coherent-line geometry, so emission /
    # line-grid sweeps must never sample it; the penetration-depth study, though,
    # is transport only and uses normal incidence (tilt=0, normal azimuth) as its
    # physical baseline. Only that study sets this True. azimuth==90 stays banned
    # regardless -- no legitimate use, and it carried the azim-90 ranking bug.
    allow_normal_incidence: InitVar[bool] = retired_flat_input("allow_normal_incidence")
    # Canonical detector owner. Kept after existing fields so legacy positional
    # Sweep construction retains its historical argument order.
    energy_bins: EnergyBins = field(default_factory=EnergyBins, kw_only=True)
    # True only when ``energy_bins.brem`` is a catalog/profile uniform band: its
    # start floors to the medium and its stop follows each case's beam energy
    # (issue #256). An explicit grid stays exact (issue #815).
    brem_band: bool = field(default=False, kw_only=True)
    detector: Detector | SourceDirection | None = None
    # Canonical geometry owner. Every flat geometry input above is an InitVar
    # that normalizes onto this field, so the target is the only geometry state
    # a Sweep carries and ``dataclasses.replace`` preserves it.
    target: Target | None = None

    def __post_init__(
        self,
        thickness_ang: ScalarOrSeq,
        tilt_deg: ScalarOrSeq,
        tilt_azim_deg: ScalarOrSeq,
        groove_spacing_ang: float | None,
        crystal_width_mm: ScalarOrSeq | None,
        crystal_height_mm: ScalarOrSeq | None,
        theta_obs_deg: float | None,
        dtheta_obs_deg: float | None,
        domega_sr: float | None,
        mosaic: bool,
        substrate: str | None,
        substrate_thickness_ang: float,
        stack: Sequence[LayerSpec] | None,
        allow_normal_incidence: bool,
    ) -> None:
        """Normalize the legacy flat detector and geometry inputs onto their owners.

        Both follow one shape: a nested object (``detector``, ``target``) is the
        canonical spelling, the flat aliases still construct one, and supplying
        both is an error rather than a silent precedence rule. Geometry lands on
        ``target`` here so an invalid target fails in the user's script instead of
        after profile resolution.
        """
        self.cxr_fiber = sweep_fiber(self)  # FiberAverage or None (#1483)
        lower = getattr(self.beam, "to_spec", None)
        if not isinstance(self.energy_bins, EnergyBins):
            raise TypeError("energy_bins must be an EnergyBins")
        if lower is not None:  # a public Beam lowers to its flat record
            self.beam = lower()
        self._normalize_detector(theta_obs_deg, dtheta_obs_deg, domega_sr)
        # Only the sentinel means "not supplied": an explicit None is a statement
        # (``crystal_width_mm=None`` IS the infinite slab, ``substrate=None`` IS a
        # free-standing film), so it reaches the target like any other value.
        flat: dict[str, Any] = {
            name: value
            for name, value in (
                ("thickness_ang", thickness_ang),
                ("tilt_deg", tilt_deg),
                ("tilt_azim_deg", tilt_azim_deg),
                ("groove_spacing_ang", groove_spacing_ang),
                ("crystal_width_mm", crystal_width_mm),
                ("crystal_height_mm", crystal_height_mm),
                ("substrate", substrate),
                ("substrate_thickness_ang", substrate_thickness_ang),
                ("stack", stack),
                ("allow_normal_incidence", allow_normal_incidence),
                ("mosaic", mosaic),
            )
            if not isinstance(value, _RetiredFlatInput)
        }
        retired = [name for name in ("substrate", "substrate_thickness_ang") if name in flat]
        if retired:
            warnings.warn(
                f"Sweep({'=, '.join(retired)}=) is deprecated; build the target instead: "
                "target=Stack.on_substrate(material, thickness_ang, substrate, "
                "substrate_thickness_ang)",
                DeprecationWarning,
                stacklevel=3,
            )

        if self.target is None:
            if self.material is None:
                raise TypeError("Sweep needs a material= (or a target= carrying one)")
            self.target = target_from_flat(self.material, **flat)
        else:
            if not isinstance(self.target, (Slab, Stack)):
                raise TypeError("target must be a Slab or a Stack")
            if flat:
                joined = ", ".join(sorted(flat))
                raise ValueError(
                    f"conflicting nested target and legacy flat geometry input(s): {joined}; "
                    "supply a Slab/Stack or the flat geometry fields, not both"
                )
            if self.material is not None and self.material != self.target.material:
                # replace(sweep, material=...) is the one flat geometry override
                # that still works, because material is a real field the target
                # mirrors -- it re-selects the film rather than adding a source.
                self.target = target_replace(self.target, material=self.material)
        self.material = self.target.material
        self._check_mosaic_grade()

    def _check_mosaic_grade(self) -> None:
        """Refuse an unknown grade, or a grade beside an explicit FWHM, at construction."""
        if self.mosaic_grade is None:
            return
        if not isinstance(self.mosaic_grade, str):
            raise TypeError("mosaic_grade must be a grade name or None")
        if self.mosaic_fwhm_deg is not None:
            raise ValueError("mosaic_grade and mosaic_fwhm_deg are mutually exclusive")
        assert self.target is not None
        crystal = film_crystal_key(self.target.material)
        if crystal not in CATALOG.crystals:
            raise ValueError(
                f"mosaic_grade needs a catalog crystal; {self.target.material!r} has no grade table"
            )
        CATALOG.crystal(crystal).grade_fwhm_deg(self.mosaic_grade)

    def _normalize_detector(
        self,
        theta_obs_deg: float | None,
        dtheta_obs_deg: float | None,
        domega_sr: float | None,
    ) -> None:
        """Normalize legacy flat detector inputs onto ``detector``.

        A supplied nested detector and flat aliases may coexist only when their
        active values agree. This keeps old construction working while making
        mixed-source mistakes fail at the public boundary.
        """
        supplied = {
            "theta_obs_deg": theta_obs_deg,
            "dtheta_obs_deg": dtheta_obs_deg,
            "domega_sr": domega_sr,
        }
        nested = self.detector
        if isinstance(nested, SourceDirection):
            if any(value is not None for value in supplied.values()):
                raise ValueError("source direction cannot have detector acceptance")
            return
        if nested is not None and not isinstance(nested, Detector):
            raise TypeError("detector must be a Detector")
        base = Detector() if nested is None else nested
        detector_values = {
            "theta_obs_deg": base.observation_angle_deg,
            "dtheta_obs_deg": base.polar_acceptance_deg,
            "domega_sr": base.solid_angle_sr,
        }
        conflicts = [
            name
            for name, value in supplied.items()
            if nested is not None and value is not None and value != detector_values[name]
        ]
        if conflicts:
            joined = ", ".join(conflicts)
            raise ValueError(
                f"conflicting nested detector and legacy flat input(s): {joined}; "
                "supply Detector values or flat theta_obs_deg/dtheta_obs_deg/domega_sr, "
                "not both"
            )
        if nested is None:
            base = Detector(
                observation_angle_deg=(
                    base.observation_angle_deg if theta_obs_deg is None else theta_obs_deg
                ),
                _legacy_acceptance=(
                    base.polar_acceptance_deg if dtheta_obs_deg is None else dtheta_obs_deg,
                    base.solid_angle_sr if domega_sr is None else domega_sr,
                ),
            )
        self.detector = base


def sweep_crystal_params(sweep: Sweep) -> dict[str, Any]:
    """The crystallography mapping a sweep's cases are built from.

    :func:`build_cases` and the reline path (:mod:`pyrite.checkpoints.recompute`)
    must agree on this, since it is the ``cp`` argument
    :func:`_cxr_grid_for_energy` resolves a line grid against.
    """
    assert sweep.target is not None  # Sweep.__post_init__ always resolves one
    cp = crystal_params(sweep.target.material, sweep.n_families or 4)
    if sweep.max_reflections is not None:
        cp["hkl_list"] = cp["hkl_list"][: sweep.max_reflections]
    return cp


def _automatic_cxr_grid_policy(
    sweep: Sweep, cp: dict, energy_keV: float, bandwidth_policy: str = AUTOMATIC_BANDWIDTH_POLICY
) -> CxrGridPolicy:
    """Resolve the automatic case-local line-grid policy for one beam energy.

    Bandwidth is closed form (:func:`kinematic_cxr_stop_eV`) and costs a dot
    product per reflection. Resolution is only *declared* here -- the runner
    measures it from the case's own trajectories -- so building a case starts no
    simulation, reads no checkpoint, and writes nothing to the profile or the
    catalog.

    One axis carries every radiator's lines, so in a layered target the
    bandwidth and data ceiling are taken over the film ``cp`` and each
    crystalline layer beneath it (#1164): the axis stops at the highest
    kinematic stop and below the lowest data ceiling of any radiator.

    Validation: line-grid-emission-ceiling
    Validation: line-grid-kinematic-bandwidth
    """
    from ..montecarlo.runner.reflection_cutoff import F0_RANGE_INVANG
    from ..montecarlo.transport.beam_entry import upper_beam_energy_keV

    fiber_hkls, per_call, fiber_sources = fiber_line_axis(sweep)  # #1489
    radiators = [(cp["crystal"], fiber_hkls or cp["hkl_list"]), *_stack_line_radiators(sweep)]
    # A measured selection's lines reach |g| up to its cap, which bounds the
    # axis before the spectrum phase knows the selected set (#1173).
    magnitudes = (
        [F0_RANGE_INVANG]
        if sweep.line_yield_tolerance is not None
        else [
            reciprocal_g_vector(hkl, CATALOG.crystal(crystal).lattice)[1]
            for crystal, hkl_list in radiators
            for hkl in hkl_list
        ]
    )
    start = cxr_start_eV(energy_keV)
    # Bounds use the declared upper incident energy, E0 (1 + 6 f) for a spread
    # beam: the sampler clamps there, so no electron starts above it.
    upper_keV = upper_beam_energy_keV(energy_keV, sweep.beam.energy_spread_frac)
    stop = kinematic_cxr_stop_eV(magnitudes, upper_keV)
    policy = resolve_cxr_grid_policy(
        start_eV=start,
        stop_eV=stop,
        bandwidth_policy=bandwidth_policy,
        per_call=per_call,
    )
    policy = with_sources(policy, fiber_sources)
    if len(radiators) > 1:
        sources = {**dict(policy.sources), "bandwidth_radiators": STACK_LINE_BANDWIDTH_MODEL}
        policy = replace(policy, sources=tuple(sorted(sources.items())))
    if sweep.line_yield_tolerance is not None:
        sources = {**dict(policy.sources), "bandwidth_reflections": SELECTION_CAP_BANDWIDTH_MODEL}
        policy = replace(policy, sources=tuple(sorted(sources.items())))
    # The classical resonance bound has no electron recoil and can exceed the
    # beam's kinetic energy, which no photon can; and no line is scored at or
    # above the atomic data's end, where its couplings or attenuation are NaN
    # and the line kernels drop it. The axis stops at the lowest of the three.
    # The measured bandwidth takes the same clamped stop as its ceiling: its
    # population stop may not pass a limit the default axis respects (#1243).
    # The data limit rounds DOWN, strictly below its NaN onset: the coherent
    # route evaluates refraction on the output axis itself, so an upward-
    # rounded node past the onset would read NaN. Energy conservation rounds up.
    # Validation: line-grid-emission-ceiling
    from ..materials.crystal import CRYSTALS
    from ..montecarlo.spectrum.cxr import _cxr_emission_ceiling

    # Round each limit by its own rule BEFORE taking the minimum: a kinetic
    # limit just below the data onset would otherwise round up across it.
    data_eV = min(
        [
            _cxr_emission_ceiling(CRYSTALS[cp["crystal"]], cp["composition"]),
            *(
                _cxr_emission_ceiling(CRYSTALS[crystal], list(CATALOG.crystal(crystal).composition))
                for crystal, _hkl in radiators[1:]
            ),
        ]
    )
    limits = {
        "energy conservation": math.ceil(upper_keV * 1.0e3 / STOP_ROUND_TO_EV) * STOP_ROUND_TO_EV,
        # largest node strictly below the onset
        "atomic data ceiling": (
            (math.ceil(data_eV / STOP_ROUND_TO_EV) - 1) * STOP_ROUND_TO_EV
            if math.isfinite(data_eV)
            else math.inf
        ),
    }
    label, cap = min(limits.items(), key=lambda item: item[1])
    if not start < cap < policy.stop_eV:
        return policy
    sources = {**dict(policy.sources), "stop_eV": label}
    return replace(policy, stop_eV=float(cap), sources=tuple(sorted(sources.items())))


#: Provenance of a layered target's automatic line-axis bandwidth, taken over
#: every crystalline layer's reflections rather than the film's alone (#1164).
#: Recorded in the case policy's ``sources`` only when a layer radiates, so a
#: bare slab's policy payload, and therefore its identity, is unchanged.
STACK_LINE_BANDWIDTH_MODEL = "stack-radiator-union-v1"

#: Provenance of an automatic bandwidth bounded by a measured reflection
#: selection's |g| cap rather than the case's own reflections (#1173).
SELECTION_CAP_BANDWIDTH_MODEL = "reflection-selection-cap-v1"


def _stack_line_radiators(sweep: Sweep) -> list[tuple[str, list]]:
    """``(crystal, hkl_list)`` of each crystalline layer beneath the film.

    The same reflections :meth:`~pyrite.campaign.geometry.Stack.lower` gives each
    layer radiator, so the axis is resolved from the lines the case scores.
    """
    assert sweep.target is not None  # Sweep.__post_init__ always resolves one
    radiators = (
        layer_radiator(layer, sweep.n_families or 4) for layer in sweep.target._below_film() or ()
    )
    return [(r["crystal"], r["hkl_list"]) for r in radiators if r is not None]


BARE_SWEEP_GRID_MODEL = "automatic-v1"
"""Bare sweeps use resolved photon grids rather than legacy crystal bands."""


def _cxr_grid_for_energy(
    sweep: Sweep, cp: dict, energy_keV: float, bandwidth_policy: str = AUTOMATIC_BANDWIDTH_POLICY
) -> tuple[np.ndarray, dict | None]:
    """Select this beam energy's line grid, and any automatic policy behind it.

    Precedence, highest first (issue #101):

    1. an explicit user grid -- ``EnergyBins.cxr``, or a per-call
       ``Sweep.line_grid_policy``;
    2. ``PYRITE_ENERGY_GRID_*`` environment policy, which turns automatic
       resolution on even where a stored row exists;
    3. the stored catalog/profile artifact -- this energy's
       ``E_grid_line_by_energy`` row. Legacy v1 artifacts still decode and are
       still used here;
    4. built-in automatic resolution.

    A stored mapping that does not cover this beam energy is no longer an error:
    it falls through to (4). ``pyrite material energy-grid derive`` is an
    inspection and prewarming command, not a prerequisite for running a valid
    material at a supported beam energy. Stored rows were derived for the
    catalog orientation, so a target with a non-catalog ``CrystalCut``
    skips (3) and resolves automatically.

    Returns ``(grid, policy_payload)``. ``policy_payload`` is ``None`` when the
    coordinates are final; otherwise ``grid`` is the coarsest admissible grid
    and the runner refines it under the returned policy, from the case's own
    trajectories.
    """
    assert sweep.detector is not None
    assert sweep.target is not None  # Sweep.__post_init__ always resolves one
    bins = sweep.energy_bins
    override = bool(sweep.cxr_grid_policy) or environment_overrides_present()
    if bins.cxr is not None and not sweep.cxr_grid_policy:
        return np.asarray(bins.cxr, dtype=float), None
    reoriented = bool(
        resolve_crystal_cut(sweep.target._crystal_cut(), cp["beam_uvw"], cp["surface_hkl"]).label
    )
    # Stored rows were derived for the family-truncated set, so a measured
    # selection (lines reach its |g| cap) or fiber domain (#1489) resolves automatically.
    basal_rows = sweep.line_yield_tolerance is None and sweep.cxr_fiber is None
    if not override and not reoriented and basal_rows:
        stored = (bins.cxr_by_energy or {}).get(float(energy_keV))
        if stored is not None:
            return np.asarray(stored, dtype=float), None
    policy = _automatic_cxr_grid_policy(sweep, cp, float(energy_keV), bandwidth_policy)
    num = resolution_num(policy.start_eV, policy.stop_eV, policy.max_spacing_eV)
    if policy.bandwidth_policy == RESONANCE_BANDWIDTH_POLICY:
        # The ceiling only caps a measured edge, so it proves nothing about
        # the budget; the runner refuses after transport instead.
        num = min(num, policy.max_points)
    elif num > policy.max_points:
        raise CxrGridToleranceError(
            f"automatic line grid for {sweep.target.material} at {energy_keV:g} keV "
            f"needs at least {num} coordinates over "
            f"[{policy.start_eV:g}, {policy.stop_eV:g}] eV, even at the "
            f"{policy.max_spacing_eV:g} eV maximum spacing; the budget is "
            f"{policy.max_points}. Increase PYRITE_ENERGY_GRID_MAX_POINTS in "
            "the compute environment or supply a validated explicit grid. "
            "No transport was started."
        )
    grid = np.linspace(policy.start_eV, policy.stop_eV, num)
    payload = policy.payload()
    if bins.cxr_by_energy is None and not override and not reoriented and basal_rows:
        payload["grid_model"] = BARE_SWEEP_GRID_MODEL
    return grid, payload


def _electron_budget(
    sweep: Sweep, precision: Precision | None, n_electrons: Any, n_electrons_brem: Any
) -> tuple[Any, Any]:
    """Return the line/continuum electron counts after adaptive-precision checks."""
    if precision is None:
        return n_electrons, n_electrons_brem
    if not isinstance(precision, Precision):
        raise TypeError("precision must be a Precision or None")
    if sweep.n_electrons is not None or sweep.n_electrons_brem is not None:
        raise ValueError("adaptive precision cannot be combined with electron-count sweep grids")
    return precision.max_histories, precision.max_histories


def _case_energies(sweep: Sweep, gdf: GDFBeam | None) -> np.ndarray:
    """Beam energies the product crosses; a non-shape-only GDF run uses its maximum."""
    if gdf is None or sweep.beam.gdf_shape_only:
        return _seq(sweep.beam.energy_keV)
    return np.array([gdf.energy_keV.max()])


def _brem_grid(sweep: Sweep, energies: np.ndarray, cxr_grids: tuple[np.ndarray, ...]) -> np.ndarray:
    """Return the continuum grid before encoding.

    An explicit ``EnergyBins.brem`` keeps its nodes (a catalog band marked
    ``Sweep.brem_band`` stops per case instead). Otherwise a 50 eV lattice
    starts where the line grids do and extends past the highest beam energy.
    """
    bins = sweep.energy_bins
    if bins.brem is not None:
        return np.asarray(bins.brem, float)
    if bins.cxr is not None:
        brem_start = float(np.atleast_1d(bins.cxr)[0])
    elif bins.cxr_by_energy:
        brem_start = min(float(np.atleast_1d(grid)[0]) for grid in bins.cxr_by_energy.values())
    else:
        # No stored rows: use the resolved automatic line grids.
        brem_start = min(float(np.atleast_1d(grid)[0]) for grid in cxr_grids)
    return np.arange(brem_start, float(energies.max()) * 1e3 + 50.0, 50.0)  # type: ignore[reportArgumentType]


def _detector_acceptance(detector: Detector | SourceDirection) -> tuple[float, float]:
    """Polar acceptance (deg) and solid angle (sr); ``None`` is the Timepix3 reference."""
    if isinstance(detector, SourceDirection):
        return 0.0, 0.0
    dtheta = (
        TIMEPIX3_DTHETA_OBS_DEG
        if detector.polar_acceptance_deg is None
        else detector.polar_acceptance_deg
    )
    domega = TIMEPIX3_DOMEGA_SR if detector.solid_angle_sr is None else detector.solid_angle_sr
    return dtheta, domega


def _sweep_orientation(sweep: Sweep, cp: dict) -> ResolvedCut:
    """Resolve the crystal axis from ``Sweep.beam_uvw`` or the target's cut, never both."""
    assert sweep.target is not None
    beam_uvw = cp["beam_uvw"] if sweep.beam_uvw is None else sweep.beam_uvw
    surface_hkl = cp["surface_hkl"] if sweep.beam_uvw is None else None
    cut = sweep.target._crystal_cut()
    if (
        cut is not None
        and sweep.beam_uvw is not None
        and (cut.beam_uvw is not None or cut.surface_hkl is not None)
    ):
        raise ValueError("give the crystal axis on either Sweep.beam_uvw or Slab.cut, not both")
    return resolve_crystal_cut(cut, beam_uvw, surface_hkl)


def _history_counts(grid: Any, fallback: Any, label: str) -> list[int]:
    if grid is None:
        return [int(fallback)]
    raw = _seq(grid)
    counts = [int(value) for value in raw]
    if any(count <= 0 or count != value for count, value in zip(counts, raw, strict=True)):
        raise ValueError(f"{label} history counts must be positive integers")
    return counts


def _model_case_keys(
    *,
    coherent_emission: bool,
    temporal_profile: bool,
    straggling: bool,
    energy_model: str,
    max_dE_frac: float,
    inelastic_model: str,
    inelastic_cutoff_eV: float | None,
    secondary_threshold_eV: float | None,
    elastic_model: str,
    bremsstrahlung_model: str,
    radiative: dict[str, Any],
) -> dict[str, Any]:
    """Opt-in transport/radiation keys; each is divergence-only.

    An absent key is the historical default, so case payloads (and their
    content keys) stay bit-for-bit. "auto" models join after resolution.
    """
    keys: dict[str, Any] = {}
    # coherent segment sum: absent -> the incoherent default.
    if coherent_emission:
        keys["coherent_emission"] = True
    if temporal_profile:
        keys["temporal_profile"] = True
    if straggling:
        keys["straggling"] = True
    if energy_model == "midpoint":
        keys["energy_model"] = "midpoint"
    if max_dE_frac > 0.0:
        keys["max_dE_frac"] = float(max_dE_frac)
    # Shell soft/hard inelastic mode: continuous stopping stays absent.
    if inelastic_model == "shell-soft-hard":
        keys["inelastic_model"] = inelastic_model
        keys["inelastic_cutoff_eV"] = float(cast(float, inelastic_cutoff_eV))
    # Opt-in secondary transport (#94).
    if secondary_threshold_eV is not None:
        keys["secondary_threshold_eV"] = float(secondary_threshold_eV)
        # Lineage-addressed cascade RNG (#923); joins only cascade cases.
        keys["cascade_rng_model"] = CASCADE_RNG_MODEL
    # Always name the model; only identity hashing retains legacy Mott omission.
    keys["elastic_model"] = elastic_model
    # Opt-in BremsLib continuum, with any coupled radiative keys.
    if bremsstrahlung_model == "bremslib":
        keys.update({"bremsstrahlung_model": "bremslib", **radiative})
    return keys


def _line_grid_case_keys(grid: np.ndarray, policy: dict | None) -> dict[str, Any]:
    """Line-grid fields for one beam energy.

    ``line_grid_policy`` is automatic resolution only: absent keeps every
    explicit/stored-grid case payload bit-for-bit, so existing checkpoints stay
    addressable. ``line_quadrature`` is divergence-only (#116): node sampling
    keeps its payload.
    """
    encoded = encode_energy_grid(grid)
    keys: dict[str, Any] = {"E_grid": encoded, "E_grid_line": encoded}  # E_grid: legacy key
    if policy is not None:
        keys["line_grid_policy"] = policy
    if cxr_quadrature_from_payload(policy) == "bin-mean":
        keys["line_quadrature"] = "bin-mean"
    return keys


def _resolve_case_models(
    cases: list[Case],
    *,
    inelastic_model: str,
    inelastic_cutoff_eV: float | None,
    energy_model: str,
    atomic_electron_deflection: str,
    bremsstrahlung_model: str,
    radiative: dict[str, Any],
    radiative_model: str,
    check_kinematic_validity: bool = True,
) -> list[Case]:
    """Resolve "auto" models; skip photon optics for transport-only consumers."""
    if inelastic_model == "auto":
        cases = resolve_auto_inelastic(
            cases,
            DEFAULT_INELASTIC_CUTOFF_EV
            if inelastic_cutoff_eV is None
            else float(inelastic_cutoff_eV),
            energy_model,
        )
    if inelastic_model == "shell-soft-hard":
        validate_explicit_shell_cases(cases, float(cast(float, inelastic_cutoff_eV)), energy_model)
    cases = resolve_atomic_electron_deflection(cases, atomic_electron_deflection)
    if bremsstrahlung_model == "auto":
        cases = resolve_auto_bremsstrahlung(cases, radiative)
    if check_kinematic_validity:
        from .kinematic_validity import warn_kinematic_validity
    from .thick_target import warn_thick_target

    for case in cases:
        require_coupled_radiative(case, radiative_model)
        if check_kinematic_validity:
            warn_kinematic_validity(case)
        warn_thick_target(case)
    return cases


def build_cases(
    sweep: Sweep,
    n_electrons=450,
    n_electrons_brem=100,
    coherent_emission=False,
    straggling=None,
    energy_model="midpoint",
    max_dE_frac=0.0,
    inelastic_model="shell-soft-hard",
    inelastic_cutoff_eV=None,
    elastic_model="elsepa",
    bremsstrahlung_model="bremslib",
    secondary_threshold_eV=None,
    radiative_model="bremslib-soft-hard",
    radiative_cutoff_eV=None,
    temporal_profile=False,
    pair_production_model=None,
    atomic_electron_deflection="kawrakow",
    positron_transport=False,
    precision: Precision | None = None,
    check_kinematic_validity: bool = True,
    cxr_source: str = "mc",
):
    """Expand a :class:`Sweep` into a list of :class:`montecarlo.Case` records (the Cartesian
    product over the swept thickness / tilt / azimuth / footprint, each
    crossed with every beam energy). ``crystal_width_mm`` and
    ``crystal_height_mm`` are full dimensions: both ``None`` recovers the
    infinite slab, otherwise both must be positive (default: a finite
    5x5 mm footprint). Each case also carries the beam phase-space fields from
    ``sweep.beam`` (:class:`BeamSpec`): ``beam_fwhm_mm`` (x-plane FWHM; default a
    1 mm Gaussian spot, ``None`` recovers the legacy point source), the
    elliptical ``beam_fwhm_y_mm`` and either the legacy longitudinal
    ``bunch_length_fs`` / ``long_shape`` / ``long_offsets_fs`` keys or one
    resolved ``longitudinal_distribution`` record. Declarative policies resolve
    only after material, energy, geometry, and catalog reflection provenance are
    known; sampled offsets never enter case identity. Optional ``n_electrons`` /
    ``n_electrons_brem`` sweep grids (catalog profile settings) cross
    electron-count statistics into the product and suffix the case name with
    ``ne=<line>/<brem>``; ``None`` keeps the scalar counts passed by the caller.
    ``temporal_profile`` adds the opt-in line ``I(t)`` key to every case (#292).
    Returns the ``cases`` list; preview it with :func:`geometry_table`.

    Validation: inelastic-angular-deflection
    """
    from .cxr_off import cxr_source_cases, cxr_source_grids, cxr_source_pairs, cxr_source_sweep

    sweep, automatic_selection = cxr_source_sweep(
        cxr_source, sweep, coherent_emission, temporal_profile
    )
    assert sweep.target is not None  # Sweep.__post_init__ always resolves one
    assert sweep.detector is not None
    n_electrons, n_electrons_brem = _electron_budget(
        sweep, precision, n_electrons, n_electrons_brem
    )
    inelastic_cutoff_eV, straggling = resolve_inelastic_numerics(
        inelastic_model, inelastic_cutoff_eV, straggling, energy_model, secondary_threshold_eV
    )
    validate_elastic_model(elastic_model)
    validate_bremsstrahlung_model(bremsstrahlung_model)
    radiative_cutoff_eV = default_radiative_cutoff(radiative_model, radiative_cutoff_eV)
    # Coupled radiative keys (#172) and pair conversion (#275); "auto" resolves later.
    pair = (pair_production_model, secondary_threshold_eV, positron_transport)
    radiative = radiative_case_keys(
        radiative_model, radiative_cutoff_eV, energy_model, straggling, bremsstrahlung_model, *pair
    )
    target = sweep.target
    cp = sweep_crystal_params(sweep)
    gdf = sweep.beam.gdf_beam()
    if gdf is not None and coherent_emission:
        raise ValueError("gpt_gdf currently supports incoherent emission only")
    energies = _case_energies(sweep, gdf)
    # line grid: fine + narrow (per-material default or detector mapping/fixed
    # binning). brem grid: coarse + wide -- each case spans up to that case's
    # beam energy because brem cuts off at the particle energy.
    bw = default_bandwidth_policy(coherent_emission, max_dE_frac)
    resolved_cxr = cxr_source_grids(cxr_source, sweep, cp, energies, bw)
    brem_grid = _brem_grid(sweep, energies, tuple(grid for grid, _ in resolved_cxr))
    dtheta, domega = _detector_acceptance(sweep.detector)
    orientation = _sweep_orientation(sweep, cp)
    beam_uvw, surface_hkl = orientation.beam_uvw, orientation.surface_hkl
    beam_case = beam_case_keys(sweep, gdf)
    # Case names are persisted: they key the results dict and feed `_case_key`,
    # which `pyrite checkpoint gc` compares against. So they are built from the
    # stable catalog key, never from the display label -- a label is display
    # metadata and editing one must not invalidate stored checkpoints.
    material_spec = CATALOG.materials.get(target.material)
    name_stem = material_spec.key if material_spec is not None else target.material
    brem_case_grid = floored_brem_case_grid(sweep, brem_grid)
    case_brem = case_brem_resolver(sweep, brem_case_grid)
    ne_pairs = cxr_source_pairs(
        cxr_source,
        _history_counts(sweep.n_electrons, n_electrons, "cxr_histories"),
        _history_counts(sweep.n_electrons_brem, n_electrons_brem, "brem_histories"),
    )
    # Explicit grids suffix the persisted case name with ``ne=<line>/<brem>``.
    ne_suffix = sweep.n_electrons is not None or sweep.n_electrons_brem is not None

    # Geometry is owned end to end by the target: it validated itself at Sweep
    # construction, validate_against carries the one target x detector rule, and
    # lower() is the whole geometry product -- so nothing below branches on
    # geometry, it only spreads what the target produced.
    target.validate_against(sweep.detector)
    geometries = target.lower(
        cp,
        name_stem=name_stem,
        beam_uvw=beam_uvw,
        n_families=sweep.n_families or 4,
        orientation=orientation,
    )
    grooved = any(g.case_keys().get("groove_spacing_ang") is not None for g in geometries)
    if gdf is not None and grooved:
        raise ValueError("gpt_gdf currently requires a flat entrance face")
    model_keys = _model_case_keys(
        coherent_emission=coherent_emission,
        temporal_profile=temporal_profile,
        straggling=straggling,
        energy_model=energy_model,
        max_dE_frac=max_dE_frac,
        inelastic_model=inelastic_model,
        inelastic_cutoff_eV=inelastic_cutoff_eV,
        secondary_threshold_eV=secondary_threshold_eV,
        elastic_model=elastic_model,
        bremsstrahlung_model=bremsstrahlung_model,
        radiative=radiative,
    )
    selection_keys = fiber_case_fields(sweep, cp["composition"], bremsstrahlung_model)
    if sweep.line_yield_tolerance is not None:
        from ..montecarlo.runner.reflection_cutoff import reflection_selection_record

        selection_keys["reflection_selection"] = reflection_selection_record(
            sweep.line_yield_tolerance
        )
        if automatic_selection:
            selection_keys["reflection_selection"]["automatic"] = True
    cases = []
    for i_c, geometry in enumerate(geometries):
        for i_e, E0 in enumerate(energies):
            distribution_keys = beam_distribution_keys(sweep, cp, orientation, geometry, float(E0))
            line_grid_keys = _line_grid_case_keys(*resolved_cxr[i_e])
            for i_n, (ne_line, ne_brem) in enumerate(ne_pairs):
                cases.append(
                    Case(
                        name=f"{geometry.name} ne={ne_line}/{ne_brem}"
                        if ne_suffix
                        else geometry.name,
                        crystal=cp["crystal"],
                        composition=cp["composition"],
                        hkl_list=cp["hkl_list"],
                        B_ang2=cp["B_ang2"],
                        E0_keV=float(E0),
                        # thickness, footprint, tilts, stack layers, and the
                        # groove spacing when there is one (absent otherwise)
                        **geometry.case_keys(),
                        **beam_case,
                        **distribution_keys,
                        **line_grid_keys,
                        E_grid_brem=case_brem(float(E0)),
                        theta_obs_rad=np.deg2rad(sweep.detector.observation_angle_deg),
                        **model_keys,
                        beam_uvw=beam_uvw,
                        surface_hkl=surface_hkl,
                        # FWHM on one route + rule
                        **mosaic_case_keys(sweep, cp, coherent_emission),
                        brem_file=None,
                        Ne=ne_line,
                        Ne_brem=ne_brem,
                        **(
                            {} if precision is None else {"adaptive_precision": precision.to_dict()}
                        ),
                        seed=1000 * i_c + 10 * i_e + 1 + 100_000_000 * i_n,
                        spec_chunk=sweep.spec_chunk,  # GPU rows/matmul (None -> run_case default)
                        brem_chunk=sweep.brem_chunk,
                        # used downstream (detector model / unit scaling); ignored by run_case:
                        dtheta_obs_rad=np.deg2rad(dtheta),
                        domega_sr=domega,
                        **selection_keys,
                    )
                )
    return _resolve_case_models(
        cxr_source_cases(cxr_source, sweep, cases),
        inelastic_model=inelastic_model,
        inelastic_cutoff_eV=inelastic_cutoff_eV,
        energy_model=energy_model,
        atomic_electron_deflection=atomic_electron_deflection,
        bremsstrahlung_model=bremsstrahlung_model,
        radiative=radiative,
        radiative_model=radiative_model,
        check_kinematic_validity=check_kinematic_validity,
    )
