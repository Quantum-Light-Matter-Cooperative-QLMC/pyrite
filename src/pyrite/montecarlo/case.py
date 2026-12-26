"""Typed, validated input record for one Monte Carlo simulation case."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import MISSING, dataclass, fields
from os import PathLike
from typing import Any, Literal, cast

import numpy as np

from .._cxr_grid_policy import LOCAL_RESOLUTION_POLICY
from ..quantum._admission import AxialAdmissionError as AxialAdmissionError
from ..quantum._admission import refuse_axial_channeling as refuse_axial_channeling
from ..quantum._admission import refuse_axial_channeling_cases as refuse_axial_channeling_cases
from ..quantum._admission import refuse_axial_directions as refuse_axial_directions
from .realization import TransportRealization, normalize_realization

type Composition = list[tuple[str, float]]
type MillerIndex = tuple[int, int, int]
type EnergyGrid = tuple[float, float, float] | np.ndarray
type AbsorberLayer = tuple[float, float, Composition]
type Radiator = dict[str, object]


class _Absent:
    """Sentinel for legacy keys whose absence is identity-significant."""

    __slots__ = ()

    def __reduce__(self):
        return (_restore_absent, ())


_ABSENT = _Absent()


def _restore_absent() -> _Absent:
    """Return the process-wide absence sentinel when unpickling a Case."""
    return _ABSENT


def _case_values_equal(left: object, right: object) -> bool:
    """Compare case payload values, including NumPy grid coordinates."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and np.array_equal(left, right, equal_nan=True)
        )
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if (
            not isinstance(left, Mapping)
            or not isinstance(right, Mapping)
            or left.keys() != right.keys()
        ):
            return False
        return all(_case_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return False
        return len(left) == len(right) and all(
            _case_values_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


_CASE_KEY_ORDER = (
    "name",
    "crystal",
    "composition",
    "hkl_list",
    "B_ang2",
    "E0_keV",
    "thickness_ang",
    "crystal_width_mm",
    "crystal_height_mm",
    "beam_fwhm_mm",
    "bunch_charge_pc",
    "rep_rate_hz",
    "beam_fwhm_y_mm",
    "energy_spread_frac",
    "long_shape",
    "bunch_length_fs",
    "bunch_front_tilt",
    "long_offsets_fs",
    "longitudinal_distribution",
    "transverse_distribution",
    "gdf_source",
    "E_grid",
    "E_grid_line",
    "E_grid_brem",
    "line_grid_policy",
    "line_quadrature",
    "theta_obs_rad",
    "tilt_deg",
    "tilt_azim_deg",
    "groove_spacing_ang",
    "coherent_emission",
    "temporal_profile",
    "straggling",
    "energy_model",
    "max_dE_frac",
    "inelastic_model",
    "inelastic_cutoff_eV",
    "secondary_threshold_eV",
    "cascade_rng_model",
    "elastic_model",
    "transport_mode",
    "mixed_c1",
    "mixed_c2",
    "mixed_max_step_um",
    "bremsstrahlung_model",
    "radiative_model",
    "radiative_moment_model",
    "radiative_cutoff_eV",
    "pair_production_model",
    "positron_transport",
    "atomic_electron_deflection",
    "shell_ionization_model",
    "channeling",
    "channeling_source",
    "transition_radiation",
    "photon_transport",
    "cherenkov",
    "beam_uvw",
    "surface_hkl",
    "mosaic_fwhm_rad",
    "mosaic_mc_fwhm_rad",
    "mosaic_mc_nodes",
    "mosaic_mc_sampling",
    "mosaic_route_model",
    "mosaic_grade",
    "abs_layers",
    "layer_radiators",
    "brem_file",
    "Ne",
    "Ne_brem",
    "adaptive_precision",
    "seed",
    "spec_chunk",
    "brem_chunk",
    "characteristic_chunk",
    "dtheta_obs_rad",
    "domega_sr",
    # Accepted legacy/manual-only runner controls. ``build_cases`` never emits
    # them, so they serialize after the producer-owned schema when present.
    "azimuth_rad",
    "recip_miscut_rad",
    "E_cut_lines_keV",
    "E_cut_brem_keV",
    "sinc_cutoff",
    "brem_step_eV",
    "coherent_flat_omission_limit",
    "line_roulette",
    "allow_physics_fallback",
    "physics_fallbacks",
    "node_support_cutoff",
    "reflection_selection",
    "cxr_source",
    "transport_realization",
    "cone_split",
    "math",
    "cxr_fiber",
    "cxr_fiber_batch_size",
    "absorption_pruning",
    "entry_sampling",
    "cxr_stokes",
    "photon_reflection_isolation",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Case(Mapping[str, Any]):
    """Frozen input schema for one transport and spectrum calculation.

    Length fields use angstrom unless suffixed ``_mm``; electron and cutoff
    energies use keV, photon grids use eV, angles use their suffix (rad/deg),
    compositions use atoms/angstrom^3, and detector acceptance uses steradian.
    Optional divergence-only fields retain an internal absence sentinel so
    :meth:`to_dict` preserves canonical mapping order and names the elastic model.
    ``transport_realization`` optionally identifies the per-electron CPU core;
    its immutable, versioned record participates in numerical identity.

    Parameters
    ----------
    name, crystal
        Human-readable case name and catalog crystal key.
    composition
        ``(element, number_density)`` pairs in atoms per cubic angstrom.
    hkl_list, B_ang2
        Reflections and isotropic Debye--Waller ``B`` in square angstroms.
    E0_keV, thickness_ang
        Incident energy in keV and film thickness in angstroms.
    crystal_width_mm, crystal_height_mm
        Paired full transverse dimensions in mm, or both ``None``.
    beam_fwhm_mm, beam_fwhm_y_mm
        Entrance-beam Gaussian FWHM values in mm.
    E_grid, E_grid_line, E_grid_brem
        Compatibility, line, and continuum photon-energy grids in eV.
    theta_obs_rad, dtheta_obs_rad, domega_sr
        Observation direction, full polar acceptance, and solid angle.
    tilt_deg, tilt_azim_deg, azimuth_rad, recip_miscut_rad
        Target and crystal-orientation controls in suffix-named units.
    beam_uvw, surface_hkl
        Optional direct-axis or reciprocal-surface orientation.
    mosaic_fwhm_rad, mosaic_mc_fwhm_rad, mosaic_mc_nodes
        Analytic and quadrature mosaic controls.
    mosaic_mc_sampling
        Opt-in ``"history"``: the exact mosaic route draws ``mosaic_mc_nodes``
        crystallite tilts per electron history instead of the Gauss-Hermite
        rule (#1185); absent is the quadrature. Incoherent only.
        Validation: mosaic-mc-sampled
    mosaic_route_model
        Identity-only marker of the default mosaic route
        (``MOSAIC_ROUTE_DEFAULT_MODEL``, #1207), stamped only on cases that
        ``mosaic_route="auto"`` resolves to the sampled average; absent
        otherwise.
    mosaic_grade
        Provenance of an explicit named mosaic grade (``Sweep.mosaic_grade``,
        #1497); the FWHM it resolved to is in the mosaic keys. Absent for the
        catalog default and explicit FWHM overrides. Excluded from content keys.
    abs_layers, layer_radiators
        Optional film-first absorber and coherent-radiator payloads.
    brem_file
        Optional external bremsstrahlung spectrum path.
    Ne, Ne_brem, seed
        Line/background macro-electron counts and random seed.
    spec_chunk, brem_chunk
        Optional spectrum-kernel chunk sizes.
    characteristic_chunk
        Optional characteristic-line segment chunk (#1455); absent selects the
        automatic size. Execution-only, like the other chunks.
    cxr_fiber, cxr_fiber_batch_size
        Opt-in full-fiber CXR domain (#1483): the resolved
        :meth:`~pyrite.montecarlo.spectrum.cxr.fiber.FiberCXRModel.case_record`
        and its execution-only reflection batch size. Absent is the catalog's
        basal-only domain. HOPG, incoherent, single slab, BremsLib, bin-mean
        lines on an explicit or automatic (#1489) line grid.
        Validation: cxr-fiber-intensity-average
    math
        ``"fast"`` when the case was lowered under the fast math mode (#1468);
        absent is ``"reproducible"``. Unlike the chunks it stays in content
        and dataset identity, so cached results never mix modes.
    bunch_charge_pc, rep_rate_hz
        Optional source-normalization values.
    energy_spread_frac, long_shape, bunch_length_fs, long_offsets_fs
        Legacy beam energy and longitudinal-distribution fields.
    longitudinal_distribution, transverse_distribution
        Resolved declarative phase-space policies.
    gdf_source
        Historical imported-beam slot. Holds GPT file selection or a live
        BeamPhysics snapshot with compact provenance, normalization and
        explicit lab-z origin. Absent for analytic beams.
    groove_spacing_ang
        Optional blazed-groove period in angstroms.
    line_quadrature
        Optional ``"bin-mean"`` closed-form bin integration of the incoherent
        ``sinc^2`` lines; absent samples nodes.
    coherent_emission, straggling, energy_model, max_dE_frac
        Result-affecting opt-in transport and radiation policies.
    temporal_profile
        Opt-in line temporal intensity profile ``I(t)`` beside each line
        spectrum (#292); absent computes none.
    inelastic_model, inelastic_cutoff_eV
        Opt-in ``"shell-soft-hard"`` collision-loss scheme and its cutoff in
        eV; both absent is continuous stopping. Requires ``energy_model``.
    secondary_threshold_eV
        Opt-in secondary transport threshold in eV (shell mode only); absent
        transports no secondaries.
    elastic_model
        ``"elsepa"`` tabulated elastic scattering (default, including omitted
        mapping keys), or explicit deprecated ``"mott"``. Stored legacy cases
        with an omitted key are decoded as Mott before reuse.
    transport_mode, mixed_c1, mixed_c2, mixed_max_step_um
        Opt-in ``"mixed"`` elastic transport with a random hinge and its
        parameters (#894); absent is detailed single scattering.
    bremsstrahlung_model
        Opt-in ``"bremslib"`` continuum source with its angular model; absent
        is the fetched EEDL continuum, so existing case keys stay valid.
    allow_physics_fallback, physics_fallbacks
        Optional campaign admission (``True``) and preflight substitution
        records. Absent admission is strict in runner scoring; runtime events
        record per-element affected row counts and electron-energy spans in
        keV. These fields travel to workers and remain distinct in cache keys.
    radiative_model, radiative_cutoff_eV
        Opt-in ``"bremslib-soft-hard"`` coupled radiative transport and its
        hard-photon cutoff in eV; both absent is uncoupled post-hoc scoring.
        Requires BremsLib, ``energy_model``, no grooves, a
        cutoff no higher than the continuum electron cutoff, and a continuum
        cutoff no higher than the line cutoff (the soft scorer cannot reclip).
    pair_production_model
        Opt-in ``"penelope-2024"`` pair conversion of coupled hard photons;
        requires ``secondary_threshold_eV`` and ``radiative_model``. Absent
        converts nothing.
    positron_transport
        Opt-in ``True`` transport of pair positrons (#276); requires
        ``pair_production_model``. Absent records them only.
    atomic_electron_deflection
        ``"kawrakow"`` atomic-electron angular deflection as a ``Z(Z + xi)``
        elastic-rate correction, which :class:`~pyrite.Numerics` lowers to by
        default; absent is elastic-only deflection, so earlier case keys stay
        valid. With shell soft/hard transport it needs
        ``elastic_model="elsepa"``.
    shell_ionization_model
        Opt-in ``"bote-salvat"`` characteristic primary-vacancy cross sections
        (#92); absent is EEDL, so existing case keys stay valid.
    channeling
        Opt-in planar quantum channeling zone (ADR-0018, #506): the resolved
        record ``{"model": "planar", "plane_hkl", "temperature_K",
        "margin_eV", "basis_size", "bloch_cells", "dz_ang", "zone_max_ang",
        "admission"}`` (see :func:`channeling_case_record`); ``admission`` is
        the admission-table entry with its epsilon, or ``{"status":
        "unadmitted"}`` under the opt-in (#1105). Absent is amorphous transport,
        so every pre-channeling case key stays valid. Requires
        ``energy_model``; excludes coupled radiative transport, secondaries,
        coherent emission, grooves, multilayer stacks, mosaic and GDF beams.
    E_cut_lines_keV, E_cut_brem_keV, sinc_cutoff, brem_step_eV
        Legacy/manual cutoff, truncation, and grid controls.
    coherent_flat_omission_limit
        Manual coherent-reducer control: the share of a row's per-electron
        floor the inter-electron blend may omit; absent is the policy default
        and ``0`` the full blend. Validation: coherent-flat-term-omission
    node_support_cutoff
        Dimensionless support width for incoherent node scoring; absent is
        "auto" (x_c=100 on supported routes, unresolved beats and unsupported
        routes kept exact); None retains the full-node reference. Positive
        values window every supported route with analytic tails.
    line_roulette
        Opt-in incoherent line-scoring roulette as a
        :class:`pyrite._line_roulette.LineRoulette` record; absent is analog
        scoring. Validation: line-scoring-roulette
    reflection_selection
        Opt-in measured reflection cutoff (#1173): ``model``, ``tolerance``,
        ``g_max_invang`` and ``shell_width_invang``. The spectrum phase scores
        incoherent lines shell by shell and stops where the estimated in-band
        tail is at most ``tolerance``; ``hkl_list`` then only feeds the
        diffracted-brem and Kossel terms. Absent scores ``hkl_list``.
        Validation: reflection-yield-tolerance-selector
    cxr_source
        ``"none"`` (#1327) opts out of characteristic-line scoring: the
        runner selects no reflections, resolves no line grid and runs no line,
        diffracted-brem or Kossel pass, and ``spec`` is zero on the case's
        line grid. Absent scores lines. Refuses every line-only setting
        (coherent emission, temporal profile, roulette, channeling, transition
        radiation, reflection selection, line-grid policy).
    cone_split
        Opt-in detector-cone splitting (#379) as a
        :class:`pyrite._cone_splitting.ConeSplitting` record; absent is analog
        transport. Validation: detector-cone-variance-reduction
    absorption_pruning
        Opt-in final BremsLib continuum absorption pruning (#1568) as a
        :class:`pyrite._absorption_pruning.AbsorptionPruning` record; absent
        is analog scoring. Validation: absorption-pruning-escape-bound
    entry_sampling
        Opt-in scrambled Sobol beam entrance (#1898) as a
        :class:`pyrite._entry_sampling.EntrySampling` record; absent is the
        ordinary IID entrance. Validation: beam-phase-space-injection
    """

    # Producer-required fields. Their declaration order need not match the
    # legacy mapping: to_dict follows _CASE_KEY_ORDER explicitly.
    name: str
    crystal: str
    composition: Composition
    hkl_list: list[MillerIndex]
    B_ang2: float
    E0_keV: float
    thickness_ang: float
    crystal_width_mm: float | None
    crystal_height_mm: float | None
    beam_fwhm_mm: float | None
    E_grid: EnergyGrid
    E_grid_line: EnergyGrid
    E_grid_brem: EnergyGrid
    theta_obs_rad: float
    tilt_deg: float
    tilt_azim_deg: float
    beam_uvw: MillerIndex | None
    surface_hkl: MillerIndex | None
    mosaic_fwhm_rad: float | None
    mosaic_mc_fwhm_rad: float | None
    mosaic_mc_nodes: int
    abs_layers: list[AbsorberLayer] | None
    layer_radiators: list[Radiator | None] | None
    brem_file: str | PathLike[str] | None
    Ne: int
    Ne_brem: int
    seed: int
    spec_chunk: int | None
    brem_chunk: int | None
    dtheta_obs_rad: float
    domega_sr: float  # zero denotes absent acceptance for detector-free source scoring

    # Producer-conditional fields. `_Absent` is internal and skipped by
    # serialization; explicit None remains a real legacy payload value.
    bunch_charge_pc: float | _Absent = _ABSENT
    rep_rate_hz: float | _Absent = _ABSENT
    beam_fwhm_y_mm: float | _Absent | None = _ABSENT
    energy_spread_frac: float | _Absent = _ABSENT
    long_shape: str | _Absent = _ABSENT
    bunch_length_fs: float | _Absent = _ABSENT
    bunch_front_tilt: dict[str, float] | _Absent = _ABSENT
    long_offsets_fs: tuple[float, ...] | _Absent = _ABSENT
    longitudinal_distribution: dict[str, object] | _Absent = _ABSENT
    transverse_distribution: dict[str, object] | _Absent = _ABSENT
    gdf_source: Mapping[str, object] | _Absent = _ABSENT
    # Automatic case-local line-grid policy (issue #101). Absent means the
    # coordinates in ``E_grid_line`` are final -- an explicit user grid or a
    # stored catalog row. Present means ``E_grid_line`` is the coarsest
    # admissible grid and the runner refines it under this policy from the
    # case's own trajectories; the policy, not the refined coordinates, is what
    # identity hashes, because the refinement is a deterministic function of it.
    line_grid_policy: dict[str, object] | _Absent = _ABSENT
    # Line quadrature (issue #116), divergence-only: absent is node sampling.
    # Its own key rather than only a policy field, so a recompute that pins
    # explicit coordinates and drops the policy keeps the quadrature it used.
    line_quadrature: Literal["bin-mean"] | _Absent = _ABSENT
    # Exact-mosaic orientation rule (#1185): absent is Gauss-Hermite.
    mosaic_mc_sampling: Literal["history"] | _Absent = _ABSENT
    # Default mosaic route model (#1207): identity only, with the sampled rule.
    mosaic_route_model: str | _Absent = _ABSENT
    # Explicit named mosaic grade (#1497): provenance, not a physics input.
    mosaic_grade: str | _Absent = _ABSENT
    groove_spacing_ang: float | _Absent = _ABSENT
    coherent_emission: Literal[True] | _Absent = _ABSENT
    temporal_profile: Literal[True] | _Absent = _ABSENT
    straggling: Literal[True] | _Absent = _ABSENT
    energy_model: Literal["midpoint"] | _Absent = _ABSENT
    max_dE_frac: float | _Absent = _ABSENT
    inelastic_model: Literal["shell-soft-hard"] | _Absent = _ABSENT
    inelastic_cutoff_eV: float | _Absent = _ABSENT
    secondary_threshold_eV: float | _Absent = _ABSENT
    cascade_rng_model: str | _Absent = _ABSENT
    elastic_model: Literal["mott", "elsepa"] = "elsepa"
    transport_mode: Literal["mixed"] | _Absent = _ABSENT
    mixed_c1: float | _Absent = _ABSENT
    mixed_c2: float | _Absent = _ABSENT
    mixed_max_step_um: float | _Absent = _ABSENT
    bremsstrahlung_model: Literal["bremslib"] | _Absent = _ABSENT
    radiative_model: Literal["bremslib-soft-hard"] | _Absent = _ABSENT
    radiative_cutoff_eV: float | _Absent = _ABSENT
    radiative_moment_model: str | _Absent = _ABSENT
    pair_production_model: Literal["penelope-2024"] | _Absent = _ABSENT
    positron_transport: Literal[True] | _Absent = _ABSENT
    atomic_electron_deflection: Literal["kawrakow"] | _Absent = _ABSENT

    # Legacy/manual-only controls accepted during the Mapping support window.
    azimuth_rad: float | _Absent = _ABSENT
    recip_miscut_rad: tuple[float, float] | _Absent | None = _ABSENT
    E_cut_lines_keV: float | _Absent = _ABSENT
    E_cut_brem_keV: float | _Absent = _ABSENT
    sinc_cutoff: float | _Absent | None = _ABSENT
    brem_step_eV: float | _Absent = _ABSENT
    # Append slots to preserve the positional state of older Case pickles.
    adaptive_precision: dict[str, object] | _Absent = _ABSENT
    coherent_flat_omission_limit: float | _Absent = _ABSENT
    channeling: dict[str, object] | _Absent = _ABSENT
    transition_radiation: dict[str, object] | _Absent = _ABSENT
    shell_ionization_model: Literal["bote-salvat"] | _Absent = _ABSENT
    # Appended to retain existing frozen-slot pickle state offsets.
    channeling_source: dict[str, object] | _Absent = _ABSENT

    photon_transport: dict[str, object] | _Absent = _ABSENT
    # Admission/provenance, appended to retain historical pickle offsets.
    allow_physics_fallback: Literal[True] | _Absent = _ABSENT
    physics_fallbacks: list[dict[str, Any]] | _Absent = _ABSENT
    # Opt-in line-scoring roulette, appended to retain historical pickle offsets.
    line_roulette: dict[str, object] | _Absent = _ABSENT
    # Append: frozen-scene pickles retain all historical positional offsets.
    node_support_cutoff: float | Literal["auto"] | _Absent | None = _ABSENT
    # Opt-in measured reflection selection (#1173).
    reflection_selection: dict[str, object] | _Absent = _ABSENT
    # Opt-out of line scoring (#1327), appended for pickle offsets.
    cxr_source: Literal["none"] | _Absent = _ABSENT
    # Append for frozen-slot pickle compatibility; absent preserves legacy keys.
    transport_realization: TransportRealization | Mapping[str, str] | _Absent = _ABSENT
    # Opt-in detector-cone splitting (#379), appended for pickle offsets.
    cone_split: dict[str, object] | _Absent = _ABSENT
    # Characteristic segment chunk (#1455), appended for pickle offsets.
    characteristic_chunk: int | _Absent = _ABSENT
    # Floating-point math mode (#1468), appended for pickle offsets; absent is
    # "reproducible", so existing case keys stay valid.
    math: Literal["fast"] | _Absent = _ABSENT
    # Opt-in full-fiber CXR domain (#1483), appended for pickle offsets; absent
    # is the catalog's basal-only domain, so existing case keys stay valid.
    cxr_fiber: dict[str, object] | _Absent = _ABSENT
    cxr_fiber_batch_size: int | _Absent = _ABSENT
    # Opt-in final-continuum absorption pruning (#1568), otherwise analog.
    absorption_pruning: dict[str, object] | _Absent = _ABSENT
    # Opt-in scrambled Sobol entrance (#1898), otherwise IID.
    entry_sampling: dict[str, object] | _Absent = _ABSENT
    cxr_stokes: Literal[True] | _Absent = _ABSENT
    """Request intrinsic kinematic PXR + CBS Stokes densities on the line grid."""

    photon_reflection_isolation: dict[str, Any] | _Absent = _ABSENT
    """Resolved isolation decision for a joint multi-reflection request."""

    cherenkov: dict[str, Any] | _Absent = _ABSENT
    """Portable calibrated disk measurement, absent when disabled."""

    def __getstate__(self) -> list[Any]:
        """Keep the historical frozen-slot pickle: drop trailing absent appended fields."""
        state = [getattr(self, field.name) for field in fields(self)]
        # The pre-transport_realization layout ends at cxr_source (88 slots).
        # Preserve that entire prefix even when its last fields are absent.
        while len(state) > 88 and state[-1] is _ABSENT:
            state.pop()
        return state

    def __setstate__(self, state: list[Any]) -> None:
        """Restore frozen-slot pickles, filling newly appended optional fields."""
        declared = fields(self)
        if len(state) > len(declared):
            raise ValueError("Case pickle contains unsupported fields")
        for index, field in enumerate(declared):
            value = state[index] if index < len(state) else field.default
            if value is MISSING:
                raise ValueError(f"Case pickle is missing required field {field.name}")
            if field.name == "elastic_model" and (value is _ABSENT or index >= len(state)):
                value = "mott"  # Frozen-slot pickles predate the ELSEPA case default.
            object.__setattr__(self, field.name, value)

    def _validate_execution(self) -> None:
        """Chunk sizes and the math mode (#1468): ``"fast"`` or absent (reproducible)."""
        for name in ("spec_chunk", "brem_chunk", "characteristic_chunk"):
            value = getattr(self, name)
            if value not in (None, _ABSENT):
                _positive_int(name, value)
        if self.math not in (_ABSENT, "fast"):
            raise ValueError("math must be absent (reproducible) or 'fast'")

    def __post_init__(self) -> None:
        """Reject malformed values before they reach transport or identity."""
        self._validate_transport_realization()
        if not self.name or not isinstance(self.name, str):
            raise ValueError("name must be a non-empty string")
        if not self.crystal or not isinstance(self.crystal, str):
            raise ValueError("crystal must be a non-empty string")
        _positive("B_ang2", self.B_ang2, allow_zero=True)
        _positive("E0_keV", self.E0_keV)
        _positive("thickness_ang", self.thickness_ang)
        _paired_positive_optional_dimensions(
            self.crystal_width_mm,
            self.crystal_height_mm,
        )
        _positive_optional("beam_fwhm_mm", self.beam_fwhm_mm)
        if not isinstance(self.beam_fwhm_y_mm, _Absent):
            _positive_optional("beam_fwhm_y_mm", self.beam_fwhm_y_mm)
        for name in ("E_grid", "E_grid_line", "E_grid_brem"):
            _energy_grid(name, getattr(self, name))
        for name in ("theta_obs_rad", "tilt_deg", "tilt_azim_deg", "dtheta_obs_rad"):
            _finite(name, getattr(self, name))
        _positive("domega_sr", self.domega_sr, allow_zero=True)
        _positive_optional("mosaic_fwhm_rad", self.mosaic_fwhm_rad, allow_zero=True)
        _positive_optional("mosaic_mc_fwhm_rad", self.mosaic_mc_fwhm_rad, allow_zero=True)
        _positive_int("mosaic_mc_nodes", self.mosaic_mc_nodes)
        _positive_int("Ne", self.Ne)
        _positive_int("Ne_brem", self.Ne_brem)
        if not isinstance(self.adaptive_precision, _Absent):
            from .._precision import Precision

            precision = Precision.from_dict(
                self.adaptive_precision, source="stored case adaptive_precision"
            )
            precision.validate_case(self)
            if self.Ne != precision.max_histories or self.Ne_brem != precision.max_histories:
                raise ValueError("adaptive case Ne and Ne_brem must equal precision.max_histories")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        self._validate_execution()
        for name in (
            "coherent_emission",
            "cxr_stokes",
            "temporal_profile",
            "straggling",
            "allow_physics_fallback",
        ):
            value = getattr(self, name)
            if value is not _ABSENT and value is not True:
                raise ValueError(f"{name} must be absent or True")
        if self.energy_model is not _ABSENT and self.energy_model != "midpoint":
            raise ValueError("energy_model must be absent or 'midpoint'")
        if self.max_dE_frac is not _ABSENT:
            _positive("max_dE_frac", self.max_dE_frac)
            if self.energy_model != "midpoint":
                raise ValueError("max_dE_frac requires energy_model='midpoint'")
        if (self.inelastic_model is _ABSENT) != (self.inelastic_cutoff_eV is _ABSENT):
            raise ValueError("inelastic_model and inelastic_cutoff_eV are set together")
        if self.inelastic_model is not _ABSENT:
            if self.inelastic_model != "shell-soft-hard":
                raise ValueError("inelastic_model must be absent or 'shell-soft-hard'")
            _positive("inelastic_cutoff_eV", self.inelastic_cutoff_eV)
            if self.energy_model != "midpoint":
                raise ValueError("inelastic_model requires energy_model='midpoint'")
        if self.secondary_threshold_eV is not _ABSENT:
            if self.inelastic_model is _ABSENT:
                raise ValueError("secondary_threshold_eV requires inelastic_model")
            _positive("secondary_threshold_eV", self.secondary_threshold_eV)
        self._validate_cascade_rng_model()
        if self.elastic_model not in {"mott", "elsepa"}:
            raise ValueError("elastic_model must be 'mott' or 'elsepa'")
        self._validate_transport_mode()
        if self.bremsstrahlung_model is not _ABSENT and self.bremsstrahlung_model != "bremslib":
            raise ValueError("bremsstrahlung_model must be absent or 'bremslib'")
        self._validate_radiative_moment_model()
        if (self.radiative_model is _ABSENT) != (self.radiative_cutoff_eV is _ABSENT):
            raise ValueError("radiative_model and radiative_cutoff_eV are set together")
        if self.radiative_model is not _ABSENT:
            self._validate_radiative()
        if self.pair_production_model is not _ABSENT:
            if self.pair_production_model != "penelope-2024":
                raise ValueError("pair_production_model must be absent or 'penelope-2024'")
            if self.secondary_threshold_eV is _ABSENT or self.radiative_model is _ABSENT:
                raise ValueError(
                    "pair_production_model requires secondary_threshold_eV and radiative_model"
                )
        if self.positron_transport is not _ABSENT:
            if self.positron_transport is not True:
                raise ValueError("positron_transport must be absent or True")
            if self.pair_production_model is _ABSENT:
                raise ValueError("positron_transport requires pair_production_model")
        if self.shell_ionization_model not in (_ABSENT, "bote-salvat"):
            raise ValueError("shell_ionization_model must be absent or 'bote-salvat'")
        if self.atomic_electron_deflection is not _ABSENT:
            if self.atomic_electron_deflection != "kawrakow":
                raise ValueError("atomic_electron_deflection must be absent or 'kawrakow'")
            if self.inelastic_model is not _ABSENT and self.elastic_model != "elsepa":
                raise ValueError(
                    "atomic_electron_deflection with inelastic_model needs elastic_model='elsepa'"
                )
        if isinstance(self.line_grid_policy, Mapping):
            resolution = self.line_grid_policy.get("resolution")
            policy = resolution.get("policy") if isinstance(resolution, Mapping) else None
            # Validation: line-grid-resonance-local-spacing
            if policy == LOCAL_RESOLUTION_POLICY and self.line_quadrature != "bin-mean":
                raise ValueError(
                    f"the {policy} line grid needs line_quadrature='bin-mean': node "
                    "quadrature loses unbounded yield at resonance-local spacing joins (#192)"
                )
        if self.channeling is not _ABSENT:
            self._validate_channeling()
        if self.channeling_source is not _ABSENT:
            from .channeling.planar_injection import validate_source_case

            validate_source_case(self)
        self._validate_transition_radiation()
        self._validate_photon_transport()
        self._validate_line_roulette()
        self._validate_cone_split()
        self._validate_absorption_pruning()
        self._validate_entry_sampling()
        self._validate_node_support_cutoff()
        self._validate_reflection_selection()
        self._validate_cxr_source()
        if self.coherent_flat_omission_limit is not _ABSENT:
            _positive(
                "coherent_flat_omission_limit", self.coherent_flat_omission_limit, allow_zero=True
            )
        self._validate_mosaic_sampling()
        self._validate_cxr_fiber()
        if self.line_quadrature is not _ABSENT:
            if self.line_quadrature != "bin-mean":
                raise ValueError("line_quadrature must be absent or 'bin-mean'")
            # Validation: sinc-bin-integration
            if self.coherent_emission is not _ABSENT:
                raise ValueError(
                    "line_quadrature='bin-mean' is incoherent-only; coherent_emission "
                    "squares a sum of amplitudes (#117)"
                )
            if self.max_dE_frac is not _ABSENT:
                raise ValueError(
                    "line_quadrature='bin-mean' is incompatible with max_dE_frac: "
                    "numerical substeps add amplitudes before squaring"
                )

    def _validate_mosaic_sampling(self) -> None:
        """Per-history crystallites need the exact route and incoherent emission.

        Validation: mosaic-mc-sampled
        """
        if self.mosaic_grade is not _ABSENT and (
            not isinstance(self.mosaic_grade, str)
            or (self.mosaic_fwhm_rad is None and self.mosaic_mc_fwhm_rad is None)
        ):
            raise ValueError("mosaic_grade names the grade of a mosaic case's FWHM")
        if self.mosaic_mc_sampling is _ABSENT:
            if self.mosaic_route_model is not _ABSENT:
                raise ValueError("mosaic_route_model marks the sampled mosaic rule only")
            return
        if self.mosaic_route_model is not _ABSENT and not isinstance(self.mosaic_route_model, str):
            raise ValueError("mosaic_route_model must be a string")
        if self.mosaic_mc_sampling != "history":
            raise ValueError("mosaic_mc_sampling must be absent or 'history'")
        if not self.mosaic_mc_fwhm_rad:
            raise ValueError("mosaic_mc_sampling='history' needs mosaic_mc_fwhm_rad")
        if self.coherent_emission is not _ABSENT:
            raise ValueError(
                "mosaic_mc_sampling='history' is incoherent-only: a coherent sum "
                "across histories would interfere different crystallites' fields"
            )

    def _validate_photon_transport(self) -> None:
        """Validate only enabled photon records, preserving legacy omissions."""
        if self.photon_transport is not _ABSENT:
            from .._photon_config import validate_photon_record

            validate_photon_record(self.photon_transport)

    def _validate_channeling(self) -> None:
        record = self.channeling
        if isinstance(record, Mapping) and record.get("model") == "axial":
            self._validate_axial_channeling(record)
            return
        if not isinstance(record, Mapping) or set(record) != set(CHANNELING_RECORD_KEYS):
            raise ValueError(
                "channeling must be a record with keys " + ", ".join(CHANNELING_RECORD_KEYS)
            )
        if record["model"] != "planar":
            raise ValueError("channeling model must be 'planar'")
        hkl = record["plane_hkl"]
        if (
            not isinstance(hkl, tuple)
            or len(hkl) != 3
            or any(isinstance(v, bool) or not isinstance(v, int) for v in hkl)
            or hkl == (0, 0, 0)
        ):
            raise ValueError("channeling plane_hkl must be a nonzero integer triple")
        for key in ("temperature_K", "margin_eV", "dz_ang"):
            _positive(f"channeling {key}", record[key])
        for key in ("basis_size", "bloch_cells"):
            _positive_int(f"channeling {key}", record[key])
        _positive_optional("channeling zone_max_ang", record["zone_max_ang"])
        from .channeling.planar_case import check_admission_record

        check_admission_record(record["admission"])
        self._warn_channeling_line_sampling(hkl)
        if self.energy_model != "midpoint":
            raise ValueError("channeling requires energy_model='midpoint'")
        refused = {
            "radiative_model": "coupled radiative transport",
            "secondary_threshold_eV": "secondary transport",
            "coherent_emission": "coherent emission",
            "temporal_profile": "temporal profiles",
            "groove_spacing_ang": "a grooved entrance face",
            "gdf_source": "GDF beams",
            "adaptive_precision": "adaptive precision",
        }
        for key, what in refused.items():
            if getattr(self, key) is not _ABSENT:
                raise ValueError(f"channeling does not support {what}")
        if self.abs_layers is not None:
            raise ValueError("channeling supports a single-layer slab only")
        if self.mosaic_fwhm_rad or self.mosaic_mc_fwhm_rad:
            raise ValueError("channeling does not support mosaic crystals")

    def _warn_channeling_line_sampling(self, plane_hkl) -> None:
        """Warn before work when narrow native zone lines use node sampling."""
        if self.line_quadrature == "bin-mean":
            return
        if not any(np.any(np.cross(hkl, plane_hkl)) for hkl in self.hkl_list):
            return
        import warnings

        warnings.warn(
            "planar channeling with off-own-row reflections uses node sampling: "
            "narrow zone-row PXR lines can alias; use line_quadrature='bin-mean' "
            "(#1148)",
            UserWarning,
            stacklevel=3,
        )

    def _validate_axial_channeling(self, record: Mapping[str, object]) -> None:
        """Reject uncalibrated, tampered or unsupported v2 fibre records.

        A record's case key or claimed budget alone cannot grant admission:
        re-resolve the physical case and compare the *entire* repository-owned
        payload. :func:`admit_axial_channeling` applies the same check at
        the runner's entry points.
        """
        from .._energy_grid_encoding import decode_energy_grid
        from ..quantum._admission import AxialAdmissionError
        from ..quantum._axial_envelope import check_axial_line_band
        from .channeling.axial_case import admitted_axial_case

        admitted = admitted_axial_case(self)
        if self.energy_model != "midpoint":
            raise AxialAdmissionError("axial fibre requires midpoint transport")
        # Off-axis or finite-aperture observation resolves to the "directional"
        # observable, which no admitted entry matches (#1148).
        if record.get("observable") == "directional" and int(self.Ne) < 2:
            raise AxialAdmissionError(
                f"directional axial scoring needs at least 2 line electrons (Ne={self.Ne}) "
                "for its batch standard error (#1148)"
            )
        check_axial_line_band(admitted, decode_energy_grid(self.E_grid_line))
        if self.coherent_emission is not _ABSENT:
            # Native CBS is scored per flight with or without this flag; the
            # flag adds only bunch-phased scoring, which has no axial contract.
            raise AxialAdmissionError("axial fibre does not support coherent emission")
        for field, label in (
            ("abs_layers", "layer stacks"),
            ("groove_spacing_ang", "grooves"),
            ("gdf_source", "GDF input"),
            ("secondary_threshold_eV", "secondaries"),
            ("adaptive_precision", "adaptive precision"),
            ("temporal_profile", "temporal profiles"),
            ("radiative_model", "coupled radiative transport"),
            ("transition_radiation", "transition radiation"),
            ("photon_transport", "photon transport"),
            ("transport_mode", "mixed transport"),
            ("transverse_distribution", "transverse beam distributions"),
            ("line_grid_policy", "automatic line grids"),
        ):
            value = getattr(self, field)
            if value is not _ABSENT and value is not None:
                raise AxialAdmissionError(f"axial fibre does not support {label}")
        if self.mosaic_fwhm_rad or self.mosaic_mc_fwhm_rad:
            raise AxialAdmissionError("axial fibre does not support mosaic crystals")
        if self.crystal_width_mm is not None or self.crystal_height_mm is not None:
            raise AxialAdmissionError("axial fibre requires a laterally unbounded slab")
        if self.energy_spread_frac is not _ABSENT and self.energy_spread_frac:
            raise AxialAdmissionError("axial fibre does not support beam energy spread")

    def _validate_transport_mode(self) -> None:
        """Mixed transport replaces small-angle structure, so readers of it refuse."""
        parameters = (self.mixed_c1, self.mixed_c2, self.mixed_max_step_um)
        if self.transport_mode is _ABSENT:
            if any(value is not _ABSENT for value in parameters):
                raise ValueError("mixed_c1, mixed_c2 and mixed_max_step_um need transport_mode")
            return
        if self.transport_mode != "mixed":
            raise ValueError("transport_mode must be absent or 'mixed'")
        if self.mixed_c1 is _ABSENT or self.mixed_c2 is _ABSENT:
            raise ValueError("transport_mode='mixed' needs mixed_c1 and mixed_c2")
        from .._mixed_elastic_policy import MIXED_URBAN_REFUSAL, validate_mixed_parameters

        validate_mixed_parameters(
            self.mixed_c1,
            self.mixed_c2,
            None if self.mixed_max_step_um is _ABSENT else self.mixed_max_step_um,
        )
        if self.elastic_model != "elsepa" or self.energy_model is _ABSENT:
            raise ValueError(
                "transport_mode='mixed' requires elastic_model='elsepa' and energy_model='midpoint'"
            )
        if self.straggling is not _ABSENT and self.inelastic_model is _ABSENT:
            raise ValueError(MIXED_URBAN_REFUSAL)
        refused = {
            "coherent_emission": "coherent emission",
            "temporal_profile": "temporal profiles",
            "transition_radiation": "transition radiation",
            "channeling": "channeling",
            "photon_transport": "photon transport",
            "groove_spacing_ang": "a grooved entrance face",
        }
        for key, what in refused.items():
            if getattr(self, key) is not _ABSENT:
                raise ValueError(f"transport_mode='mixed' does not support {what}")

    def _validate_node_support_cutoff(self) -> None:
        """Admit the optional incoherent node-window numerical policy."""
        if self.node_support_cutoff == "auto":
            return
        if self.node_support_cutoff is not _ABSENT and self.node_support_cutoff is not None:
            _positive("node_support_cutoff", self.node_support_cutoff)
            if self.get("coherent_emission", False):
                raise ValueError("node_support_cutoff is incoherent-only")
            if self.get("sinc_cutoff") is not None:
                raise ValueError("node_support_cutoff and sinc_cutoff are exclusive")
            if self.get("line_quadrature", "node") != "node":
                raise ValueError("node_support_cutoff needs line_quadrature='node'")

    def _validate_cxr_source(self) -> None:
        if isinstance(self.cxr_source, _Absent):
            return
        if self.cxr_source != "none":
            raise ValueError("cxr_source must be absent or 'none'")
        scored = (
            "coherent_emission",
            "temporal_profile",
            "line_roulette",
            "channeling",
            "transition_radiation",
            "reflection_selection",
            "line_grid_policy",
            "adaptive_precision",
        )
        for name in scored:
            value = getattr(self, name)
            if name == "adaptive_precision" and not isinstance(value, _Absent):
                from .._precision import Precision

                if set(Precision.from_dict(value).observables) - {"brem", "characteristic"}:
                    raise ValueError(
                        "cxr_source='none' admits only brem and characteristic precision observables"
                    )
            elif name != "adaptive_precision" and not isinstance(value, _Absent):
                raise ValueError(f"cxr_source='none' scores no lines; it refuses {name}")

    def _validate_reflection_selection(self) -> None:
        if isinstance(self.reflection_selection, _Absent):
            return
        from .runner.reflection_cutoff import validate_reflection_selection

        validate_reflection_selection(self.reflection_selection, self)

    def _validate_cxr_fiber(self) -> None:
        if self.cxr_fiber is _ABSENT and self.cxr_fiber_batch_size is _ABSENT:
            return
        if self.cxr_fiber_batch_size is not _ABSENT:
            _positive_int("cxr_fiber_batch_size", self.cxr_fiber_batch_size)
        from .runner.fiber_emission import validate_fiber_case

        validate_fiber_case(self)

    def _validate_cone_split(self) -> None:
        if isinstance(self.cone_split, _Absent):
            return
        from .._cone_splitting import ConeSplitting

        policy = ConeSplitting.from_dict(self.cone_split)
        policy.validate_case(self)
        # One identity per policy: a partial record stores its defaults and model.
        object.__setattr__(self, "cone_split", policy.to_dict())

    def _validate_absorption_pruning(self) -> None:
        if isinstance(self.absorption_pruning, _Absent):
            return
        from .._absorption_pruning import AbsorptionPruning

        policy = AbsorptionPruning.from_dict(self.absorption_pruning)
        policy.validate_case(self)
        # One identity per policy: a partial record stores its defaults and model.
        object.__setattr__(self, "absorption_pruning", policy.to_dict())

    def _validate_entry_sampling(self) -> None:
        if isinstance(self.entry_sampling, _Absent):
            return
        from .._entry_sampling import EntrySampling

        policy = EntrySampling.from_dict(self.entry_sampling)
        policy.validate_case(self)
        # One identity per policy: a partial record stores its defaults and model.
        object.__setattr__(self, "entry_sampling", policy.to_dict())

    def _validate_line_roulette(self) -> None:
        if isinstance(self.line_roulette, _Absent):
            return
        from .._line_roulette import LineRoulette

        LineRoulette.from_dict(self.line_roulette).validate_case(self)

    def _validate_transition_radiation(self) -> None:
        if self.cherenkov is not _ABSENT:
            from .runner.cherenkov_emission import validate_optical_case

            validate_optical_case(self)
        record = self.transition_radiation
        if record is _ABSENT:
            return
        keys = (
            (*TRANSITION_RECORD_KEYS, "lattice_origin_ang")
            if isinstance(record, Mapping) and record.get("model") == "two-beam"
            else TRANSITION_RECORD_KEYS
        )
        if not isinstance(record, Mapping) or set(record) != set(keys):
            raise ValueError(
                "transition_radiation must be a record with keys "
                + ", ".join(TRANSITION_RECORD_KEYS)
            )
        if record["model"] not in ("planar-stack", "two-beam"):
            raise ValueError("transition_radiation model must be 'planar-stack' or 'two-beam'")
        if record["model"] == "two-beam":
            from .runner.dtr_emission import validate_dtr_case

            validate_dtr_case(self)
        if record["coherence"] not in ("history", "bunch"):
            raise ValueError("transition_radiation coherence must be 'history' or 'bunch'")
        if self.energy_model != "midpoint":
            raise ValueError("transition_radiation requires energy_model='midpoint'")
        refused = {
            "groove_spacing_ang": "a grooved entrance face",
            "channeling": "channeling transport",
            "adaptive_precision": "adaptive precision",
            "temporal_profile": "temporal profiles",
        }
        for key, what in refused.items():
            if getattr(self, key) is not _ABSENT:
                raise ValueError(f"transition_radiation does not support {what}")

    def _validate_cascade_rng_model(self) -> None:
        """A recorded cascade RNG marker must name this version's scheme (#923).

        Absence is allowed here; the runner refuses an unmarked cascade.
        """
        if self.cascade_rng_model is _ABSENT:
            return
        from .._cascade_rng_policy import CASCADE_RNG_MODEL

        if self.secondary_threshold_eV is _ABSENT:
            raise ValueError("cascade_rng_model requires secondary_threshold_eV")
        if self.cascade_rng_model != CASCADE_RNG_MODEL:
            raise ValueError(f"cascade_rng_model must be {CASCADE_RNG_MODEL!r}")

    def _validate_radiative_moment_model(self) -> None:
        """Validate the versioned numerical approximation independently of physics."""
        if self.radiative_moment_model is not _ABSENT:
            from .._radiative_moment_policy import RADIATIVE_MOMENT_MODEL

            if self.radiative_model is _ABSENT or self.radiative_moment_model not in (
                "exact",
                RADIATIVE_MOMENT_MODEL,
            ):
                raise ValueError("invalid radiative_moment_model or missing radiative model")

    def _validate_radiative(self) -> None:
        if self.radiative_model != "bremslib-soft-hard":
            raise ValueError("radiative_model must be absent or 'bremslib-soft-hard'")
        _positive("radiative_cutoff_eV", self.radiative_cutoff_eV)
        if self.bremsstrahlung_model != "bremslib":
            raise ValueError("radiative_model requires bremsstrahlung_model='bremslib'")
        if self.energy_model != "midpoint":
            raise ValueError("radiative_model requires energy_model='midpoint'")
        # Runner defaults when the legacy cutoff keys are absent.
        E_cut_brem = (
            1.0 if self.E_cut_brem_keV is _ABSENT else float(cast(float, self.E_cut_brem_keV))
        )
        E_cut_lines = (
            5.0 if self.E_cut_lines_keV is _ABSENT else float(cast(float, self.E_cut_lines_keV))
        )
        if E_cut_brem > E_cut_lines:
            raise ValueError("radiative_model requires E_cut_brem_keV <= E_cut_lines_keV")
        if float(cast(float, self.radiative_cutoff_eV)) > E_cut_brem * 1e3:
            raise ValueError("radiative_cutoff_eV must not exceed the continuum electron cutoff")

    def _validate_transport_realization(self) -> None:
        if self.transport_realization is not _ABSENT:
            object.__setattr__(
                self, "transport_realization", normalize_realization(self.transport_realization)
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the resolved mapping in canonical insertion order.

        Returns
        -------
        dict
            Present fields in canonical order. Internal absence sentinels are
            omitted while explicit ``None`` values are retained.
        """
        payload: dict[str, Any] = {}
        for key in _CASE_KEY_ORDER:
            value = getattr(self, key)
            if value is not _ABSENT:
                payload[key] = dict(value) if isinstance(value, TransportRealization) else value
        return payload

    def __eq__(self, other: object) -> bool:
        """Value equality for mappings whose energy coordinates are arrays."""
        return isinstance(other, Case) and _case_values_equal(self.to_dict(), other.to_dict())

    def __getitem__(self, key: str) -> Any:
        value = getattr(self, key, _ABSENT)
        if value is _ABSENT or key not in _CASE_KEY_ORDER:
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        return (key for key in _CASE_KEY_ORDER if getattr(self, key) is not _ABSENT)

    def __len__(self) -> int:
        return sum(getattr(self, key) is not _ABSENT for key in _CASE_KEY_ORDER)


#: Keys of the resolved ``Case.channeling`` record, in canonical order.
CHANNELING_RECORD_KEYS = (
    "model",
    "plane_hkl",
    "temperature_K",
    "margin_eV",
    "basis_size",
    "bloch_cells",
    "dz_ang",
    "zone_max_ang",
    "admission",
)


#: Keys of the resolved ``Case.transition_radiation`` record, in canonical order.
TRANSITION_RECORD_KEYS = ("model", "coherence")


def transition_case_record(coherence: str) -> dict[str, object]:
    """Resolved ``Case.transition_radiation`` record for ``"history"`` or ``"bunch"``."""
    if coherence == "two-beam":
        return {"model": "two-beam", "coherence": "history", "lattice_origin_ang": [0.0, 0.0, 0.0]}
    return {"model": "planar-stack", "coherence": coherence}


def refuse_transition_radiation(case: Mapping[str, Any], consumer: str) -> None:
    """Raise before any work when ``consumer`` cannot carry ``spec_transition`` (#103).

    Adaptive precision and electron-block transport do not score it.
    """
    if case.get("transition_radiation") is not None:
        raise ValueError(f"{consumer} does not support transition_radiation cases yet (#103)")


def admit_axial_channeling(case: Mapping[str, Any]) -> None:
    """Admit an axial case to the standard runner, or refuse before any work.

    Non-axial cases pass. An axial case passes only as a resolved fibre record
    that equals the repository lookup for its own physical fields and meets
    every envelope condition of :meth:`Case._validate_axial_channeling`
    (observable, line band, free→free owner, unsupported options), and only
    when the repository marks that entry runnable. A raw mapping is validated
    as a :class:`Case`, so no record, key or budget a caller writes can grant
    admission. The runner's private ``_``-prefixed runtime keys (for example
    the retry's ``_spectrum_phase_cache``, #1123) are not case fields and are
    dropped before that validation; no ``Case`` field starts with ``_``.
    """
    from ..quantum._admission import is_axial_channeling, refuse_unverified_axial_run

    if not is_axial_channeling(case):
        return
    record = case.get("channeling")
    if (
        not isinstance(record, Mapping)
        or record.get("model") != "axial"
        or record.get("case_key") is None
    ):
        refuse_unverified_axial_run()
    if isinstance(case, Case):
        case._validate_axial_channeling(record)
    else:
        try:
            Case(**{k: v for k, v in case.items() if not str(k).startswith("_")})
        except TypeError as error:
            raise AxialAdmissionError(
                f"axial case is not a complete case record: {error}"
            ) from error
    from ..quantum import _axial_envelope

    _axial_envelope.require_runnable_axial_case(record.get("case_key"))


def admit_axial_channeling_cases(cases) -> None:
    """Admit a whole batch before any case can read caches, write, or execute."""
    for case in cases:
        admit_axial_channeling(case)


def refuse_channeling(case: Mapping[str, Any], consumer: str) -> None:
    """Raise before any work when ``consumer`` cannot run a channeling case.

    ADR-0017 tier-3 rule: every consumer path either supports the planar
    channeling zone (#506) or refuses it before transport or output writes.
    """
    refuse_axial_channeling(case, consumer)
    if case.get("channeling") is not None:
        raise ValueError(f"{consumer} does not support channeling cases (#506)")


def channeling_case_record(
    plane_hkl: tuple[int, int, int],
    *,
    temperature_K: float,
    margin_eV: float,
    basis_size: int,
    bloch_cells: int,
    dz_ang: float,
    zone_max_ang: float | None,
    admission: Mapping[str, object],
) -> dict[str, object]:
    """Return the canonical ``Case.channeling`` record for a planar zone.

    ``admission`` is ``planar_admission_record(entry)`` or the unadmitted
    record of :mod:`~pyrite.montecarlo.channeling.planar_case` (#1105).
    """
    return {
        "model": "planar",
        "plane_hkl": tuple(int(v) for v in plane_hkl),
        "temperature_K": float(temperature_K),
        "margin_eV": float(margin_eV),
        "basis_size": int(basis_size),
        "bloch_cells": int(bloch_cells),
        "dz_ang": float(dz_ang),
        "zone_max_ang": None if zone_max_ang is None else float(zone_max_ang),
        "admission": dict(admission),
    }


def _finite(name: str, value: object) -> None:
    try:
        finite = math.isfinite(float(cast(Any, value)))
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")


def _positive(name: str, value: object, *, allow_zero: bool = False) -> None:
    _finite(name, value)
    numeric = float(cast(Any, value))
    if numeric < 0.0 if allow_zero else numeric <= 0.0:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")


def _positive_optional(
    name: str,
    value: object | None,
    *,
    allow_zero: bool = False,
) -> None:
    if value is not None:
        _positive(name, value, allow_zero=allow_zero)


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _paired_positive_optional_dimensions(width: float | None, height: float | None) -> None:
    if (width is None) != (height is None):
        raise ValueError("crystal_width_mm and crystal_height_mm must be supplied together")
    _positive_optional("crystal_width_mm", width)
    _positive_optional("crystal_height_mm", height)


def _energy_grid(name: str, value: object) -> None:
    grid = np.asarray(value, dtype=float)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)):
        raise ValueError(f"{name} must be a non-empty finite one-dimensional energy grid")
    if isinstance(value, tuple) and len(value) != 3:
        raise ValueError(f"{name} uniform encoding must be a three-item tuple")


def case_layers(case):
    """Transport layers ``[(z_top, z_bottom, composition)]`` of a case mapping.

    Explicit ``abs_layers`` win; otherwise one slab ``[0, thickness_ang]`` of the
    case composition.
    """
    layers = case.get("abs_layers")
    if layers is not None:
        return list(layers)
    return [(0.0, float(case["thickness_ang"]), case["composition"])]
