"""Type stubs of ``pyrite._native``, the private extension of the Rust core.

Private: no stability promise. The functions mirror one Numba kernel each, for
differential tests, plus coarse array calls that run with the GIL released.
Arrays must be C-contiguous with the stated dtype.
"""

from typing import Any, Literal, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

def build_info() -> dict[str, str]: ...
def noop() -> None: ...

# Counter-addressed SplitMix64 streams (montecarlo/transport/kinematics.py).
def splitmix64(x: int) -> int: ...
def stream_key(seed: int, elec_id: int) -> int: ...
def stream_uniform(key: int, counter: int) -> float: ...
def stream_keys(seed: int, n: int, *, start: int = 0) -> NDArray[np.uint64]: ...
def counter_uniforms(
    root: int, n_electrons: int, n_draws: int, *, start: int = 0
) -> NDArray[np.float64]: ...
def keyed_uniforms(keys: NDArray[np.uint64], n_draws: int) -> NDArray[np.float64]: ...
def daughter_keys(
    parent_keys: NDArray[np.uint64], process: int, ordinal: NDArray[np.uint64]
) -> NDArray[np.uint64]: ...
def seed_sequence_state(
    entropy: int, n_words: int, *, spawn_key: list[int] = ...
) -> NDArray[np.uint32]: ...
def child_stream_root(seed: int, n_children: int, index: int) -> int: ...
def urban_stream_key(stream_key: int) -> int: ...
def urban_flight_key(urban_key: int, flight: int, substep: int) -> int: ...

_ChoiceDtype = TypeVar("_ChoiceDtype", np.int64, np.float64)

class NumpyGenerator:
    def __init__(self, seed: int) -> None: ...
    @staticmethod
    def philox(seed: int | None = None, key: int | None = None) -> NumpyGenerator: ...
    @staticmethod
    def philox_from_state(state_dict: dict[str, Any]) -> NumpyGenerator: ...
    @overload
    def random(self, n: None = None) -> float: ...
    @overload
    def random(self, n: int) -> NDArray[np.float64]: ...
    @overload
    def standard_normal(self, n: None = None) -> float: ...
    @overload
    def standard_normal(self, n: int) -> NDArray[np.float64]: ...
    @overload
    def integers(self, low: int, high: int, n: None = None) -> int: ...
    @overload
    def integers(self, low: int, high: int, n: int) -> NDArray[np.int64]: ...
    def random_raw(self, n: int) -> NDArray[np.uint64]: ...
    @overload
    def choice(
        self, a: int, size: None = None, replace: bool = True, p: ArrayLike | None = None
    ) -> int: ...
    @overload
    def choice(
        self, a: int, size: int, replace: bool = True, p: ArrayLike | None = None
    ) -> NDArray[np.int64]: ...
    @overload
    def choice(
        self,
        a: NDArray[_ChoiceDtype],
        size: None = None,
        replace: bool = True,
        p: ArrayLike | None = None,
    ) -> _ChoiceDtype: ...
    @overload
    def choice(
        self, a: NDArray[_ChoiceDtype], size: int, replace: bool = True, p: ArrayLike | None = None
    ) -> NDArray[_ChoiceDtype]: ...
    def state(self, *, full: bool = False) -> dict[str, Any]: ...

# Collision stopping powers [keV/Angstrom], negative (montecarlo/transport/stopping.py).
def stopping_joy_luo_compound(
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_bethe_compound(
    j_kev: NDArray[np.float64],
    coeff: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_spliced_compound(
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_spliced_element(
    j_kev: float,
    k: float,
    coeff: float,
    e_cross_kev: float,
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_sbethe(
    log_energy_kev: NDArray[np.float64],
    log_stopping: NDArray[np.float64],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_sbethe_packed(
    log_energy_kev: NDArray[np.float64],
    log_stopping: NDArray[np.float64],
    layer: int | np.integer[Any],
    count: int | np.integer[Any],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_bethe_packed(
    j_kev: NDArray[np.float64],
    coeff: NDArray[np.float64],
    deltas: NDArray[np.float64],
    layer: int | np.integer[Any],
    n_el: int | np.integer[Any],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_spliced_packed(
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    layer: int | np.integer[Any],
    n_el: int | np.integer[Any],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...

# Urban energy-loss straggling (montecarlo/transport/straggling.py).
def urban_channels(
    z: float, j_kev: float, c_kev_per_ang: float, e_kev: float
) -> tuple[float, float, float, float, float, float]: ...
def urban_moments_element(
    z: float, j_kev: float, c_kev_per_ang: float, e_kev: float, s_ang: float
) -> tuple[float, float]: ...
def urban_poisson(lam: float, key: int, counter: int) -> tuple[int, int]: ...
def urban_ionisation_kev(u: float, t_up: float) -> float: ...
def urban_sample_element(
    z: float,
    j_kev: float,
    c_kev_per_ang: float,
    e_kev: float,
    s_ang: float,
    key: int,
    counter: int,
) -> tuple[float, int]: ...
def urban_sample_compound(
    z: NDArray[np.float64],
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    e_kev: float,
    s_ang: float,
    key: int,
    counter: int,
    stopping_scale: float = 1.0,
) -> tuple[float, int]: ...
def urban_sample_compound_batch(
    z: NDArray[np.float64],
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
    s_ang: NDArray[np.float64],
    keys: NDArray[np.uint64],
    counters: NDArray[np.uint64],
    stopping_scale: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.uint64]]: ...

# ---- detectors (detectors/response.py) ----
#: Fixed silicon-sensor constants of `detectors/_si_sensor.py`.
detectors_W_EHP_EV: float
detectors_FANO_SI: float
detectors_SI_DENSITY_G_CM3: float
detectors_SI_A: float
detectors_SI_N_PER_ANG3: float

def detectors_detector_efficiency(
    e_eV: NDArray[np.float64],
    mu_c: NDArray[np.float64],
    mu_h: NDArray[np.float64],
    mu_n: NDArray[np.float64],
    mu_o: NDArray[np.float64],
    mu_al: NDArray[np.float64],
    polymer_nm: float = 300.0,
    al_nm: float = 40.0,
    grid_open: float = 0.78,
) -> NDArray[np.float64]: ...
def detectors_gaussian_filter1d(
    values: NDArray[np.float64], sigma: float
) -> NDArray[np.float64]: ...
def detectors_convolve_detector(
    e_grid_eV: NDArray[np.float64],
    spec: NDArray[np.float64],
    fwhm_eV: float,
    return_outside: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], tuple[Any, Any]]: ...
def detectors_gaussian_outside_mass(
    e_grid_eV: NDArray[np.float64],
    values: NDArray[np.float64],
    sigma_eV: float,
) -> tuple[Any, Any]: ...
def detectors_node_bin_edges_and_widths(
    e_grid_eV: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def detectors_spacing_spread(e_grid_eV: NDArray[np.float64]) -> float: ...
def detectors_is_uniform_grid(e_grid_eV: NDArray[np.float64], rtol: float = 1.0e-9) -> bool: ...
def detectors_prep_spectrum(
    spec: NDArray[np.float64], e_grid_eV: NDArray[np.float64], module_name: str
) -> NDArray[np.float64]: ...
def detectors_poisson_expected(
    e_grid_eV: NDArray[np.float64],
    detected_per_s: NDArray[np.float64],
    time_s: float,
) -> NDArray[np.float64]: ...
def detectors_tabulated_call(
    e_eV: NDArray[np.float64],
    energy_eV: NDArray[np.float64],
    value: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def detectors_tabulated_covers(
    e_eV: NDArray[np.float64], low: float, high: float
) -> NDArray[np.bool_]: ...

# (end of detectors)

# ---- continuum grid (_continuum_grid.py) ----
#: A `RefinementMark` as plain inputs: (kind, label, anchors_eV, first_eV,
#: last_eV, spacing_eV, centred).
_MarkSpec = tuple[str, str, NDArray[np.float64], float, float, float, bool]
grids_CONTINUUM_LOG_STEP: float
grids_CONTINUUM_RATIO: float
grids_MERGE_FRACTION: float

def grids_exp_series(x: float, terms: int = 14) -> float: ...
def grids_deterministic_geometric_nodes(
    floor: float, stop: float, ratio: float
) -> NDArray[np.float64]: ...
def grids_geometric_continuum_grid(
    floor_ev: float, stop_ev: float, num: float
) -> NDArray[np.float64]: ...
def grids_baseline_log_step(baseline_ev: NDArray[np.float64]) -> float: ...
def grids_join_overlapping_pairs(
    marks: list[_MarkSpec], lo: float, hi: float
) -> tuple[list[NDArray[np.float64]], int]: ...
def grids_split_mark_nodes(
    marks: list[_MarkSpec], lo: float, hi: float
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def grids_strictly_inside_pairs(
    values: NDArray[np.float64], pairs: NDArray[np.float64]
) -> NDArray[np.bool_]: ...
def grids_refine_continuum_nodes(
    baseline_ev: NDArray[np.float64], marks: list[_MarkSpec]
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...
def grids_refine_baseline(
    baseline_ev: NDArray[np.float64], marks: list[_MarkSpec]
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...
def grids_refined_continuum_grid(
    floor_ev: float,
    stop_ev: float,
    num: float,
    marks: list[_MarkSpec],
    return_summary: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], dict[str, Any]]: ...
def grids_automatic_continuum_grid(
    floor_ev: float, endpoint_ev: float, log_step: float, marks: list[_MarkSpec]
) -> NDArray[np.float64]: ...

_EnergyAxis = NDArray[np.float64]
_EnergyRung = tuple[float, dict[str, float]]

def grids_energy_coverage_energy(
    nodes: _EnergyAxis,
    density: _EnergyAxis,
    coverage: float = 0.9,
    *,
    allow_shortfall: bool = False,
) -> float: ...
def grids_energy_margined_stop(
    raw: float, margin: float = 0.15, round_to: float = 100.0
) -> float: ...
def grids_energy_line_shift_fraction(
    energy_kev: float, spread: float, cos_theta: float = 0.0
) -> float: ...
def grids_energy_spacing_num(start: float, stop: float, target: float = 3.0) -> int: ...
def grids_energy_cxr_start_eV(energy_kev: float) -> float: ...
def grids_energy_floored_lattice_start_eV(floor: float, step: float) -> float: ...
def grids_energy_wide_brem_grid(
    floor: float, stop: float | None = None, step: float = 25.0
) -> _EnergyAxis: ...
def grids_energy_brem_grid_for_rows(
    rows: list[tuple[float, float]], step: float = 25.0
) -> dict[str, float]: ...
def grids_energy_representative_spacing(nodes: _EnergyAxis) -> float: ...
def grids_energy_nested_uniform_ladder(
    start: float, stop: float, spacing: float, rungs: int
) -> list[_EnergyAxis]: ...
def grids_energy_ladder_grids(
    start: float, stop: float, spacings: list[float] | tuple[float, ...]
) -> list[_EnergyAxis]: ...
def grids_energy_continuum_ladder_grids(
    floor: float,
    stop: float,
    counts: list[float] | tuple[float, ...],
    *,
    marks: list[list[_MarkSpec]] | None = None,
) -> list[_EnergyAxis]: ...
def grids_energy_reference_grid(
    start: float, stop: float, spacing: float, *, max_points: int
) -> tuple[_EnergyAxis, float]: ...
def grids_energy_reference_axis(
    measured: _EnergyAxis, ceiling: float, *, spacing_ev: float | None = None
) -> _EnergyAxis: ...
def grids_energy_truncated_fraction(
    nodes: _EnergyAxis, density: _EnergyAxis, stop: float
) -> float: ...
def grids_energy_yield_and_centroid(
    nodes: _EnergyAxis, density: _EnergyAxis
) -> tuple[float, float]: ...
def grids_energy_cells(nodes: _EnergyAxis, quadrature: str) -> _EnergyAxis: ...
def grids_energy_bin_masses(
    nodes: _EnergyAxis, density: _EnergyAxis, edges: _EnergyAxis, *, quadrature: str = "node"
) -> _EnergyAxis: ...
def grids_energy_histogram_deviation(
    reference: _EnergyAxis, candidate: _EnergyAxis
) -> dict[str, float]: ...
def grids_energy_intrinsic_bins(
    reference_nodes: _EnergyAxis,
    reference: _EnergyAxis,
    candidate_nodes: _EnergyAxis,
    candidate: _EnergyAxis,
    *,
    bin_ev: float = 100.0,
    quadrature: str = "node",
) -> dict[str, float | int]: ...
def grids_energy_dominant_fwhm_eV(nodes: _EnergyAxis, density: _EnergyAxis) -> float: ...
def grids_energy_float32_ulp(energy: float) -> float: ...
def grids_energy_ulp_window_grid(
    top: float, spacing_over_ulp: float, window: float, *, off_lattice: bool = True
) -> _EnergyAxis: ...
def grids_energy_cast_statistics(
    nodes: _EnergyAxis, dtype: object = ...
) -> dict[str, float | int]: ...
def grids_energy_loglog_slope(
    ratios: list[float] | tuple[float, ...], values: list[float] | tuple[float, ...]
) -> float: ...
def grids_energy_observable_verdict(
    name: str, values: list[float] | tuple[float, ...], *, rtol: float, atol: float, near_zero: bool
) -> dict[str, float | bool | str]: ...
def grids_energy_coarsest_consistent(
    spacings: list[float] | tuple[float, ...], passed: list[bool] | tuple[bool, ...]
) -> float | None: ...
def grids_energy_richardson_acceptance(
    rungs: list[_EnergyRung],
    *,
    rtol: dict[str, float] | None = None,
    atol: dict[str, float] | None = None,
    gated: dict[str, str] | None = None,
    diagnostics: dict[str, float] | None = None,
    yield_floor: float = 1e-15,
) -> dict[str, Any]: ...
def grids_energy_relative(candidate: float, reference: float, *, signed: bool = False) -> float: ...
def grids_energy_relative_differences(
    candidate: dict[str, float], reference: dict[str, float]
) -> dict[str, float]: ...
def grids_energy_spectrum_observables(
    nodes: _EnergyAxis,
    cxr: _EnergyAxis,
    background: _EnergyAxis,
    *,
    rel_prominence: float = 0.03,
    scored: list[tuple[str, _EnergyAxis, _EnergyAxis]] | None = None,
) -> dict[str, float]: ...
def grids_energy_lineshape_deviation(
    nodes: _EnergyAxis,
    reference: _EnergyAxis,
    candidate: _EnergyAxis,
    *,
    candidate_nodes: _EnergyAxis | None = None,
    rel_prominence: float = 0.03,
) -> dict[str, float]: ...

# (end of continuum grid)

# ---- kinematics (montecarlo/transport/kinematics.py) ----
def kinematics_beta_from_kev_scalar(e_i: float) -> float: ...

# (end of kinematics)

# ---- materials crystal (materials/crystal.py, _structure_factors.py) ----
def materials_direct_lattice_vectors(
    system: str,
    lengths: tuple[float, float, float],
    angles_deg: tuple[float, float, float] = (90.0, 90.0, 90.0),
) -> list[list[float]]: ...
def materials_cross3(
    u: tuple[float, float, float], v: tuple[float, float, float]
) -> list[float]: ...
def materials_reciprocal_basis(
    system: str,
    lengths: tuple[float, float, float],
    angles_deg: tuple[float, float, float] = (90.0, 90.0, 90.0),
) -> list[list[float]]: ...
def materials_reciprocal_g_vector(
    hkl: tuple[float, float, float],
    system: str,
    lengths: tuple[float, float, float],
    angles_deg: tuple[float, float, float] = (90.0, 90.0, 90.0),
) -> tuple[list[float], float]: ...
def materials_beta_from_Ee(energy_ev: float) -> float: ...
def materials_g_mag(d_ang: float) -> float: ...
def materials_debye_waller(g_invang: float, b_ang2: float) -> float: ...
def materials_structure_factor(
    hkl: tuple[float, float, float],
    positions: NDArray[np.float64],
    form_factors: NDArray[np.complex128],
    g_invang: float,
    b_ang2: float,
    bonding: complex | None = None,
) -> complex | NDArray[np.complex128]: ...
@overload
def materials_chi_g(s: complex, photon_energy_ev: float, volume_ang3: float) -> complex: ...
@overload
def materials_chi_g(
    s: complex | NDArray[np.complex128],
    photon_energy_ev: NDArray[np.float64],
    volume_ang3: float,
) -> NDArray[np.complex128]: ...
def materials_bonding_charge_correction(
    hkl: tuple[float, float, float],
    keys: NDArray[np.int64],
    corrections: NDArray[np.complex128],
) -> complex: ...
def materials_bonding_corrections(
    hkl: tuple[float, float, float],
    positions: NDArray[np.float64],
    g_invang: float,
    f0: float,
    measured_f: float,
    source_b_ang2: float,
    origin: tuple[float, float, float],
) -> complex: ...

# (end of materials crystal)

# ---- core geometry (montecarlo/transport/core_geometry.py) ----
def geometry_rotate_direction_scalar(
    dx: float, dy: float, dz: float, cos_t: float, phi: float
) -> tuple[float, float, float]: ...
def geometry_rotate_directions(
    d: NDArray[np.float64], cos_t: NDArray[np.float64], phi: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def geometry_first_prism_exit_scalar(
    px: float,
    py: float,
    pz: float,
    dx: float,
    dy: float,
    dz: float,
    z_min: float,
    z_max: float,
    width: float,
    height: float,
) -> tuple[float, int]: ...
def geometry_searchsorted_right_scalar(bounds: NDArray[np.float64], x: float, n: int) -> int: ...
def geometry_groove_reentry_scalar(
    sx: float,
    sy: float,
    sz: float,
    dx: float,
    dy: float,
    dz: float,
    groove_geometry: NDArray[np.float64],
    footprint: NDArray[np.float64],
) -> tuple[float, bool]: ...

# (end of core geometry)

# ---- host geometry and continuation copies (montecarlo/geometry.py, transport/_continuation_join.py) ----
def geometry_first_prism_exit(
    r: NDArray[np.float64],
    d: NDArray[np.float64],
    z_min_ang: float,
    z_max_ang: float,
    finite_xy: bool,
    width_ang: float,
    height_ang: float,
) -> tuple[NDArray[np.float64], NDArray[np.int8]]: ...
def continuation_copy_runs(
    dst: NDArray[np.uint8],
    src: NDArray[np.uint8],
    dst_start: NDArray[np.int64],
    src_start: NDArray[np.int64],
    length: NDArray[np.int64],
    *,
    threads: int = 1,
) -> None: ...
def continuation_copy_bytes(
    dst: NDArray[np.uint8], src: NDArray[np.uint8], *, threads: int = 1
) -> None: ...

# (end of host geometry and continuation copies)

# ---- lookup tables (montecarlo/transport/lut.py) ----
def lut_lut_index_frac_scalar(
    e_kev: float, log_e_min: float, inv_dlog_e: float, n_energy: int
) -> tuple[int, float]: ...
def lut_lut_lerp_1d(table: NDArray[np.float64], i: int, f: float) -> float: ...
def lut_lut_lerp_2d(table: NDArray[np.float64], row: int, i: int, f: float) -> float: ...
def lut_lut_lerp_3d(table: NDArray[np.float64], row: int, col: int, i: int, f: float) -> float: ...

# (end of lookup tables)

# ---- cutoff bounds (montecarlo/transport/_jit_cutoff_bound.py) ----
def cutoff_cutoff_solve_idle(
    lazy: bool, bound: float, e_kev: float, e_cut_kev: float, step_ang: float
) -> bool: ...
def cutoff_sbethe_cutoff_bound(
    bound: NDArray[np.float64],
    enabled: bool,
    counts: NDArray[np.int64],
    log_stopping: NDArray[np.float64],
) -> tuple[NDArray[np.float64], bool]: ...
def cutoff_lut_cutoff_bound(
    bound: NDArray[np.float64], lut_deds: NDArray[np.float64]
) -> tuple[NDArray[np.float64], bool]: ...
def cutoff_add_soft_moment_bound(
    ok: bool,
    bound: NDArray[np.float64],
    nel: NDArray[np.int64],
    plasma: NDArray[np.float64],
    cutoff_kev: NDArray[np.float64],
) -> tuple[NDArray[np.float64], bool]: ...
def cutoff_widen_cutoff_bound(
    ok: bool, bound: NDArray[np.float64]
) -> tuple[NDArray[np.float64], bool]: ...

# (end of cutoff bounds)

# ---- elastic scattering (montecarlo/transport/scattering.py) ----
def scattering_sigma_browning_cm2(
    z: float, energy_kev: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def scattering_sigma_browning_cm2_scalar(
    numerator: float, denom1: float, denom2: float, energy_kev: float
) -> float: ...
def scattering_alpha_sr_joy_scalar(numerator: float, energy_kev: float) -> float: ...
def scattering_alpha_sr_joy_numba(
    z: float, energy_kev: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def scattering_scatter_rates_mott_scalar(
    energy_kev: float, numerator: float, denom1: float, denom2: float
) -> float: ...
def scattering_scatter_rates_sr_scalar(
    energy_kev: float, rate_numerator: float, joy_numerator: float
) -> float: ...
def scattering_sample_cos_theta_sr_numba(
    z: float, energy_kev: NDArray[np.float64], uniforms: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def scattering_sample_cos_theta_from_alpha(alpha: float, uniform: float) -> float: ...
def scattering_interp_mott_log_alpha_scalar(
    log_energy_ev: float,
    log_energy_flat: NDArray[np.float64],
    log_alpha_flat: NDArray[np.float64],
    start: int,
    length: int,
) -> float: ...
def scattering_sample_cos_theta_joy_scalar(
    z: float, energy_kev: float, uniform: float
) -> float: ...
def scattering_sample_cos_theta_mott_scalar(
    energy_kev: NDArray[np.float64],
    uniforms: NDArray[np.float64],
    log_energy: NDArray[np.float64],
    log_alpha: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def scattering_elsepa_bracket(
    log_energy: float, log_energy_flat: NDArray[np.float64], start: int, length: int
) -> tuple[int, float]: ...
def scattering_elsepa_rate_scalar(
    energy_kev: float,
    log_energy_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    start: int,
    length: int,
) -> float: ...
def scattering_elsepa_panel(
    cdf: NDArray[np.float64], guide: NDArray[np.int32], row: int, xi: float
) -> int: ...
def scattering_elsepa_invert_row(
    cdf: NDArray[np.float64],
    pdf: NDArray[np.float64],
    mu: NDArray[np.float64],
    guide: NDArray[np.int32],
    row: int,
    xi: float,
) -> float: ...
def scattering_sample_cos_theta_elsepa(
    energy_kev: float,
    xi: float,
    log_energy_flat: NDArray[np.float64],
    cdf: NDArray[np.float64],
    pdf: NDArray[np.float64],
    mu: NDArray[np.float64],
    guide: NDArray[np.int32],
    start: int,
    length: int,
) -> float: ...

# (end of elastic scattering)

# ---- radiative family (dielectric_radiative.py, _jit_radiative.py, _jit_moment_lookup.py, radiative_moments.py) ----
def radiative_dielectric_scale_ev(kinetic_ev: float, plasma_energy_ev: float) -> float: ...
def radiative_dielectric_cell_moments(
    left: float, right: float, chi_left: float, chi_right: float, scale_ev: float
) -> tuple[float, float]: ...
def radiative_incident_row(
    incident_kev: NDArray[np.float64], energy_ev: float
) -> tuple[int, float]: ...
def radiative_scaled_sdcs_at(
    reduced: float,
    row: int,
    fraction: float,
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    scaled_sdcs: NDArray[np.float64],
) -> float: ...
def radiative_photon_nodes(
    energy_ev: float,
    cutoff_ev: float,
    row: int,
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def radiative_linear_cell(
    left: float, right: float, chi_left: float, chi_right: float
) -> tuple[float, float]: ...
def radiative_radiative_moments_scalar(
    incident_kev: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    scaled_sdcs: NDArray[np.float64],
    atomic_number: float,
    energy_ev: float,
    cutoff_ev: float,
    plasma_energy_ev: float = 0.0,
) -> tuple[float, float, float]: ...
def radiative_sample_hard_photon_energy_scalar(
    incident_kev: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    scaled_sdcs: NDArray[np.float64],
    atomic_number: float,
    energy_ev: float,
    cutoff_ev: float,
    uniform: float,
    plasma_energy_ev: float = 0.0,
) -> float: ...
def radiative_radiative_layer_moments_scalar(
    n_elements: NDArray[np.int32],
    n_incident: NDArray[np.int32],
    atomic_number: NDArray[np.int32],
    density_cm3: NDArray[np.float64],
    incident_kev: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    scaled_sdcs: NDArray[np.float64],
    layer: int,
    energy_ev: float,
    cutoff_ev: float,
    element_rates: NDArray[np.float64],
    plasma_energy_ev_by_layer: NDArray[np.float64] | None = None,
) -> tuple[float, float]: ...
def radiative_sample_hard_photon(
    target: float,
    u_k: float,
    layer: int,
    n_elements: NDArray[np.int32],
    n_incident: NDArray[np.int32],
    atomic_number: NDArray[np.int32],
    incident_kev: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    scaled_sdcs: NDArray[np.float64],
    energy_ev: float,
    cutoff_ev: float,
    element_rates: NDArray[np.float64],
    plasma: NDArray[np.float64],
) -> tuple[float, int]: ...
def radiative_transport_layer_moments(
    nel: NDArray[np.int32],
    nt: NDArray[np.int32],
    z: NDArray[np.int32],
    density: NDArray[np.float64],
    incident: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    chi: NDArray[np.float64],
    layer: int,
    energy_ev: float,
    cutoff_ev: float,
    element_rates: NDArray[np.float64],
    plasma: NDArray[np.float64],
) -> tuple[float, float]: ...
def radiative_table_moments(
    plasma: NDArray[np.float64], n_layers: int, layer: int, energy_ev: float
) -> tuple[float, float]: ...
def radiative_exact_moments(
    keys: NDArray[np.uint64],
    cutoff_ev: float,
    nel: NDArray[np.int32],
    nt: NDArray[np.int32],
    z: NDArray[np.int32],
    density: NDArray[np.float64],
    incident: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    chi: NDArray[np.float64],
    plasma: NDArray[np.float64],
    layer: int,
    energy_ev: float,
    element_rates: NDArray[np.float64],
) -> tuple[float, float]: ...
def radiative_interpolate_moments(
    energy: NDArray[np.float64],
    log_energy: NDArray[np.float64],
    moments: NDArray[np.float64],
    energy_ev: float,
) -> NDArray[np.float64]: ...
def radiative_exact_layer(
    nel: NDArray[np.int32],
    nt: NDArray[np.int32],
    z: NDArray[np.int32],
    density: NDArray[np.float64],
    incident: NDArray[np.float64],
    nominal: NDArray[np.float64],
    top: NDArray[np.float64],
    chi: NDArray[np.float64],
    plasma: NDArray[np.float64],
    layer: int,
    energies_ev: NDArray[np.float64],
    cutoff_ev: float,
    uncut: bool = False,
) -> NDArray[np.float64]: ...

# (end of radiative family)

# ---- special functions (pyrite-special) ----
def special_ndtr(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_ndtri(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_erf(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_erfc(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_brentq_bracketed(
    coefficients: NDArray[np.float64],
    a: float,
    b: float,
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
) -> tuple[float, int, int, bool]: ...
def special_counter_normals(
    root: int, n_electrons: int, n_draws: int, *, start: int = 0
) -> NDArray[np.float64]: ...

# (end of special functions)

# ---- cone splitting (montecarlo/transport/cone_split.py) ----

def cone_split_policy(
    target_weight: float, min_energy_kev: float, angle_scale: float
) -> NDArray[np.float64]: ...
def cone_split_split_stream_keys(stream_keys: NDArray[np.uint64]) -> NDArray[np.uint64]: ...
def cone_split_event_key(split_key: int, flight: int) -> int: ...
def cone_split_ladder_uniforms(
    split_keys: NDArray[np.uint64], flights: NDArray[np.int64]
) -> NDArray[np.float64]: ...
def cone_split_weight_ladder(
    weights: NDArray[np.float64], split_keys: NDArray[np.uint64], flights: NDArray[np.int64]
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]: ...
def cone_split_copy_stream_keys(
    split_keys: NDArray[np.uint64], flights: NDArray[np.int64] | NDArray[np.uint64]
) -> NDArray[np.uint64]: ...
def cone_split_row_cdf_at(
    cdf: NDArray[np.float64], pdf: NDArray[np.float64], mu: NDArray[np.float64], row: int, m: float
) -> float: ...
def cone_split_mu_of_xi(
    row: int,
    f: float,
    xi: float,
    cdf: NDArray[np.float64],
    pdf: NDArray[np.float64],
    mu: NDArray[np.float64],
    guide: NDArray[np.int32],
) -> float: ...
def cone_split_arc_half_width(
    cos_t: float, sin_t: float, cos_dn: float, sin_dn: float, cos_c: float
) -> float: ...
def cone_split_cone_split_event(
    dx: float,
    dy: float,
    dz: float,
    nx: float,
    ny: float,
    nz: float,
    cos_c: float,
    sin_c: float,
    policy: NDArray[np.float64],
    event_key: int,
    energy_kev: float,
    log_energy_flat: NDArray[np.float64],
    cdf: NDArray[np.float64],
    pdf: NDArray[np.float64],
    mu: NDArray[np.float64],
    guide: NDArray[np.int32],
    start: int,
    length: int,
) -> tuple[bool, float, float, float, float]: ...

# (end of cone splitting)

# ---- hard inelastic (montecarlo/transport/hard_inelastic.py) ----

def hard_inelastic_hard_stream_key_scalar(stream_key: int) -> int: ...
def hard_inelastic_hard_stream_keys(seed: int, n: int, *, start: int = 0) -> NDArray[np.uint64]: ...
def hard_inelastic_hard_keys_from_stream_keys(
    keys: NDArray[np.uint64],
) -> NDArray[np.uint64]: ...
def hard_inelastic_log_grid_frac(
    log_grid: NDArray[np.float64], n: int, log_e: float
) -> tuple[int, float]: ...
def hard_inelastic_triangle_cdf(peak_end: float, lower: float, w: float) -> float: ...
def hard_inelastic_moller_j0(energy_ev: float, prime_ev: float, w: float) -> float: ...
def hard_inelastic_bhabha_j0(energy_ev: float, w: float) -> float: ...
def hard_inelastic_split_branch(branch: int) -> tuple[int, bool]: ...
def hard_inelastic_hard_loss_bounds(
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    cutoff_ev: float,
) -> tuple[float, float, float]: ...
def hard_inelastic_hard_cdf_density(
    kind: int, energy_ev: float, prime_ev: float, peak_end: float, lower: float, w: float
) -> tuple[float, float]: ...
def hard_inelastic_sample_hard_transfer_ev(
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    cutoff_ev: float,
    u: float,
) -> float: ...
def hard_inelastic_sample_hard_transfer_ev_bisection(
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    cutoff_ev: float,
    u: float,
) -> float: ...
def hard_inelastic_qmin_ev_scalar(energy_ev: float, transfer_ev: float) -> float: ...
def hard_inelastic_hard_primary_cosine(
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    transfer_ev: float,
    u: float,
) -> float: ...
def hard_inelastic_hard_secondary_cosine(
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    transfer_ev: float,
    u: float,
) -> float: ...
def hard_inelastic_hard_secondary_direction(
    dx: float,
    dy: float,
    dz: float,
    energy_ev: float,
    ionization_ev: float,
    resonance_ev: float,
    branch: int,
    transfer_ev: float,
    u_q: float,
    u_phi: float,
) -> tuple[float, float, float]: ...
def hard_inelastic_soft_loss_sample_kev(
    mean: float, variance: float, key: int, counter: int
) -> tuple[float, int]: ...
def hard_inelastic_sample_hard_collision(
    target: float,
    e_ev: float,
    e_end_kev: float,
    e_cut_kev: float,
    u_w: float,
    u_q: float,
    u_phi: float,
    dx: float,
    dy: float,
    dz: float,
    channel_rate: NDArray[np.float64],
    n_channels: int,
    lo: int,
    f: float,
    channel_u: NDArray[np.float64],
    channel_w: NDArray[np.float64],
    channel_branch: NDArray[np.int64],
    channel_code: NDArray[np.int64],
    cutoff_ev: float,
    secondaries: bool,
) -> tuple[float, int, float, float, float, float, float, bool]: ...

# (end of hard inelastic)

# ---- mixed elastic (montecarlo/transport/mixed_elastic.py) ----

def mixed_elastic_mixed_hard_rate_scalar(
    e_kev: float,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    hard_fraction: NDArray[np.float64],
    start: int,
    length: int,
) -> float: ...
def mixed_elastic_hard_rate_bound_scalar(
    e_low: float,
    e_high: float,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    hard_fraction: NDArray[np.float64],
    start: int,
    length: int,
) -> float: ...
def mixed_elastic_layer_hard_rate_bound(
    e_low: float,
    e_high: float,
    l: int,
    n_el: int,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    hard_fraction: NDArray[np.float64],
    start: NDArray[np.int64],
    length: NDArray[np.int64],
) -> float: ...
def mixed_elastic_grid_rate_bound(
    rate: NDArray[np.float64],
    log_grid: NDArray[np.float64],
    n: int,
    log_low: float,
    log_high: float,
) -> float: ...
def mixed_elastic_mixed_hard_element(
    target: float,
    e_kev: float,
    l: int,
    n_el: int,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    hard_fraction: NDArray[np.float64],
    start: NDArray[np.int64],
    length: NDArray[np.int64],
) -> int: ...
def mixed_elastic_plan_mixed_step(
    elastic: float, inelastic: float, radiative: float, bounds: NDArray[np.float64], limit: float
) -> tuple[float, int]: ...
def mixed_elastic_mixed_hard_quantile_scalar(
    u: float,
    e_kev: float,
    log_e_flat: NDArray[np.float64],
    hard_fraction: NDArray[np.float64],
    start: int,
    length: int,
) -> float: ...
def mixed_elastic_mixed_soft_rates_scalar(
    e_kev: float,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    t1_lo: NDArray[np.float64],
    t1_hi: NDArray[np.float64],
    t2_lo: NDArray[np.float64],
    t2_cross: NDArray[np.float64],
    t2_hi: NDArray[np.float64],
    start: int,
    length: int,
) -> tuple[float, float]: ...
def mixed_elastic_hinge_moments(
    step_cm: float, soft1_per_cm: float, soft2_per_cm: float
) -> tuple[float, float]: ...
def mixed_elastic_sample_hinge_mu(first: float, second: float, u: float) -> float: ...
def mixed_elastic_layer_soft_rates(
    e_kev: float,
    l: int,
    n_el: int,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    start: NDArray[np.int64],
    length: NDArray[np.int64],
    hard_fraction: NDArray[np.float64],
    t1_lo: NDArray[np.float64],
    t1_hi: NDArray[np.float64],
    t2_lo: NDArray[np.float64],
    t2_cross: NDArray[np.float64],
    t2_hi: NDArray[np.float64],
) -> tuple[float, float]: ...
def mixed_elastic_hinge_direction(
    dx: float,
    dy: float,
    dz: float,
    step_ang: float,
    e_kev: float,
    l: int,
    n_el: int,
    log_e_flat: NDArray[np.float64],
    log_rate_flat: NDArray[np.float64],
    start: NDArray[np.int64],
    length: NDArray[np.int64],
    hard_fraction: NDArray[np.float64],
    t1_lo: NDArray[np.float64],
    t1_hi: NDArray[np.float64],
    t2_lo: NDArray[np.float64],
    t2_cross: NDArray[np.float64],
    t2_hi: NDArray[np.float64],
    key: int,
    draw: int,
) -> tuple[float, float, float]: ...

# (end of mixed elastic)

# ---- photon sampling (montecarlo/transport/photon_sampling.py, photon_scattering.py) ----

# One sampled PhotonScatter as a tuple: (photon_energy_eV, photon_direction,
# electron_energy_eV, electron_direction, one_minus_cosine, draws_used,
# binding_energy_eV, subshell_designator); electron_direction is None for Rayleigh.
_PhotonScatter = tuple[
    float, NDArray[np.float64], float, NDArray[np.float64] | None, float, int, float, int
]

def photon_max_rejections() -> int: ...
def photon_epdl_e_min_ev() -> float: ...
def photon_epdl_e_max_ev() -> float: ...
def photon_hc_ev_ang() -> float: ...
def photon_alpha_fs() -> float: ...
def photon_m_e_ev() -> float: ...
def photon_d1() -> float: ...
def photon_d2() -> float: ...
def photon_incident_ray(
    energy_eV: float, direction: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def photon_clipped_factor_table(
    x: NDArray[np.float64], values: NDArray[np.float64], limit: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def photon_cumulative_weights(weights: NDArray[np.float64]) -> NDArray[np.float64]: ...
def photon_select_interval(cumulative: NDArray[np.float64], draw: float) -> int: ...
def photon_scatter_direction(
    ray: NDArray[np.float64], delta: float, azimuth: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def photon_sample_rayleigh(
    form_x: NDArray[np.float64],
    form_values: NDArray[np.float64],
    energy_eV: float,
    direction: NDArray[np.float64],
    uniforms: NDArray[np.float64],
) -> _PhotonScatter: ...
def photon_compton_proposal(
    alpha: float, uniforms: NDArray[np.float64]
) -> tuple[float, float, int]: ...
def photon_profile_cdf(j0: float, momentum: float) -> float: ...
def photon_profile_inverse(j0: float, level: float) -> float: ...
def photon_projected_momentum(tau: float, tau_c: float, delta: float) -> float: ...
def photon_doppler_ratio(momentum: float, tau_c: float, delta: float, tau_max: float) -> float: ...
def photon_shell_support(
    energy_eV: float,
    alpha: float,
    delta: float,
    electrons: NDArray[np.float64],
    binding_energy_eV: NDArray[np.float64],
    profile_j0_au: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
def photon_doppler_energy(
    energy_eV: float,
    alpha: float,
    delta: float,
    electrons: NDArray[np.float64],
    binding_energy_eV: NDArray[np.float64],
    profile_j0_au: NDArray[np.float64],
    limits: NDArray[np.float64],
    cumulative: NDArray[np.float64],
    uniforms: NDArray[np.float64],
) -> tuple[float, int, int]: ...
def photon_sample_compton(
    s_x: NDArray[np.float64],
    s_values: NDArray[np.float64],
    designators: NDArray[np.int64],
    electrons: NDArray[np.float64],
    binding_energy_eV: NDArray[np.float64],
    profile_j0_au: NDArray[np.float64],
    energy_eV: float,
    direction: NDArray[np.float64],
    uniforms: NDArray[np.float64],
) -> _PhotonScatter: ...

_PhotonComposition = list[tuple[str, float]] | tuple[tuple[str, float], ...]
_PhotonLayer = tuple[float, float, _PhotonComposition]
_PhotonLayers = list[_PhotonLayer] | tuple[_PhotonLayer, ...]
_PhotonIntervals = tuple[NDArray[np.float64], NDArray[np.float64]]
_PhotonInteractions = dict[str, NDArray[np.float64] | NDArray[np.int64]]
_PhotonBoxInput = list[Any] | tuple[Any, ...]
_PhotonRates = list[NDArray[np.float64]] | tuple[NDArray[np.float64], ...]

def photon_clip_axes(
    origins: ArrayLike,
    directions: ArrayLike,
    bounds: list[tuple[int, ArrayLike, ArrayLike]],
    k: int,
) -> _PhotonIntervals: ...
def photon_layer_intervals(
    origins: ArrayLike,
    directions: ArrayLike,
    layers: _PhotonLayers,
    width_ang: float | None = None,
    height_ang: float | None = None,
) -> _PhotonIntervals: ...
def photon_ray_layer_intervals(
    origins: ArrayLike,
    directions: ArrayLike,
    layers: _PhotonLayers,
    *,
    width_ang: float | None = None,
    height_ang: float | None = None,
) -> _PhotonIntervals: ...
def photon_box_intervals(
    origins: ArrayLike, directions: ArrayLike, boxes: _PhotonBoxInput
) -> _PhotonIntervals: ...
def photon_ray_box_intervals(
    origins: ArrayLike, directions: ArrayLike, boxes: _PhotonBoxInput
) -> _PhotonIntervals: ...
def photon_collision_distances(
    start: ArrayLike, end: ArrayLike, mu: ArrayLike, optical_depth: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def photon_interval_first_interactions(
    start: ArrayLike,
    end: ArrayLike,
    rates: _PhotonRates,
    energies_ev: ArrayLike,
    uniforms: ArrayLike,
) -> _PhotonInteractions: ...
def photon_photon_first_interactions(
    origins: ArrayLike,
    directions: ArrayLike,
    energies_ev: ArrayLike,
    uniforms: ArrayLike,
    layers: _PhotonLayers,
    rates: _PhotonRates,
    *,
    width_ang: float | None = None,
    height_ang: float | None = None,
) -> _PhotonInteractions: ...
def photon_scene_first_interactions(
    origins: ArrayLike,
    directions: ArrayLike,
    energies_ev: ArrayLike,
    uniforms: ArrayLike,
    layers: _PhotonLayers,
    boxes: _PhotonBoxInput,
    rates: _PhotonRates,
    *,
    width_ang: float | None = None,
    height_ang: float | None = None,
) -> _PhotonInteractions: ...

# (designator, parent ordinal); (vacancy, kind, row index, daughters, energy_eV).
_PhotonVacancy = tuple[int, int]
_PhotonTransition = tuple[_PhotonVacancy, str, int, list[int], float]
# Primary, photon, electron, terminal binding, transition defect, all in eV.
_PhotonEnergyBudget = tuple[float, float, float, float, float]
_PhotonCascade = tuple[list[_PhotonTransition], list[_PhotonVacancy], _PhotonEnergyBudget, int]
# (primary designator, electron energy, electron direction, cascade, draws used).
_PhotoelectricProducts = tuple[int, float, NDArray[np.float64], _PhotonCascade, int]

def photon_sauter_delta(kinetic_ev: float, uniforms: NDArray[np.float64]) -> tuple[float, int]: ...
def photon_sample_transition(
    shell: Any, draw: float, vacancy: _PhotonVacancy
) -> _PhotonTransition: ...
def photon_sampled_energy_budget(
    binding: dict[int, float],
    primary: int,
    transitions: list[_PhotonTransition],
    terminal: list[_PhotonVacancy],
) -> _PhotonEnergyBudget: ...
def photon_sample_relaxation_cascade(
    relaxation: Any, primary_designator: int, cutoff_ev: float, uniforms: NDArray[np.float64]
) -> _PhotonCascade: ...
def photon_sample_photoelectric(
    atomic_number: int,
    energy_ev: float,
    direction: ArrayLike,
    relaxation: Any,
    cutoff_ev: float,
    uniforms: NDArray[np.float64],
    designators: NDArray[np.int64],
    rates: NDArray[np.float64],
    epdl_bindings: list[tuple[int, float]],
) -> _PhotoelectricProducts: ...

# (end of photon sampling)

# ---- photon histories (montecarlo/transport/photon_histories.py) ----

def photon_track_histories(
    source: tuple[object, ...],
    scene: tuple[object, ...],
    materials: tuple[NDArray[np.float64], list, list[Exception]],
    options: tuple[int, float, float, int],
) -> tuple[dict[str, NDArray], dict[str, NDArray], dict[str, NDArray], dict[str, NDArray]]: ...

# ---- transport core (montecarlo/transport/cores.py) ----

_CoreFloatArray = NDArray[np.float64]
_CoreControl = tuple[int, int, int, int, float]
_CoreGeometry = tuple[
    int,
    _CoreFloatArray,
    float,
    bool,
    float,
    float,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreState = tuple[
    NDArray[np.bool_],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreSegments = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int16],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int8],
]
_CoreElastic = tuple[
    NDArray[np.bool_],
    NDArray[np.int64],
    NDArray[np.int64],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.bool_],
    NDArray[np.int64],
    NDArray[np.int64],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int32],
]
_CoreMaterials = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    bool,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreRaggedColumn = list[_CoreFloatArray] | tuple[_CoreFloatArray, ...]
_CoreRaggedMaterials = tuple[
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    bool,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
]
#: LUT cores' `materials`: five element columns plus the SBETHE group.
_CoreLutMaterials = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    bool,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreLutRaggedMaterials = tuple[
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    _CoreRaggedColumn,
    bool,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreSegmentsHard = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int16],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int8],
    _CoreFloatArray,
    NDArray[np.int16],
    _CoreFloatArray,
]
_CoreLutArgs = tuple[
    float,
    float,
    int,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
]
#: `inelastic_args` of the shell soft/hard axis (12 entries).
_CoreInelasticArgs = tuple[
    NDArray[np.uint64],
    float,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int16],
]
#: `radiative_args` of the coupled radiative axis (11 entries).
_CoreRadiativeArgs = tuple[
    NDArray[np.uint64],
    float,
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
]
_CoreSegmentsRadiative = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int16],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int8],
    _CoreFloatArray,
    NDArray[np.int16],
]
_CoreSegmentsHardRadiative = tuple[
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int16],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int8],
    _CoreFloatArray,
    NDArray[np.int16],
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int16],
]
_CoreSegmentsAny = (
    _CoreSegments | _CoreSegmentsHard | _CoreSegmentsRadiative | _CoreSegmentsHardRadiative
)

def transport_core_per_electron(
    run: tuple[int, int, int, NDArray[np.uint64]],
    control: _CoreControl,
    geometry: _CoreGeometry,
    materials: _CoreMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegmentsAny,
    pe_out: tuple[NDArray[np.int64], NDArray[np.int8]],
    straggling: tuple[bool, _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs = (),
    radiative_args: None | _CoreRadiativeArgs = None,
    *,
    lazy_cutoff: bool = True,
    threads: int = 1,
) -> None: ...

#: `split_args` 16-tuple of the cone-split axis (cone scalars, policy, keys,
#: capacity, then the per-electron counts/kill flags and the copy-row buffers).
_CoreSplitArgs = tuple[
    float,
    float,
    float,
    float,
    float,
    _CoreFloatArray,
    NDArray[np.uint64],
    int,
    NDArray[np.int64],
    NDArray[np.bool_],
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
]
#: `mixed_args` of the mixed-elastic axis: `c2`, per-layer limits, six tables.
_CoreMixedArgs = tuple[float, _CoreFloatArray, tuple[_CoreFloatArray, ...]]

def transport_core_per_electron_cone_split(
    run: tuple[int, int, int, NDArray[np.uint64]],
    control: _CoreControl,
    geometry: _CoreGeometry,
    materials: _CoreMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegmentsAny,
    pe_out: tuple[NDArray[np.int64], NDArray[np.int8]],
    straggling: tuple[bool, _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs,
    radiative_args: None | _CoreRadiativeArgs,
    split_args: _CoreSplitArgs,
    *,
    lazy_cutoff: bool = True,
    threads: int = 1,
) -> None: ...
def transport_core_per_electron_mixed(
    run: tuple[int, int, int, NDArray[np.uint64]],
    control: _CoreControl,
    geometry: _CoreGeometry,
    materials: _CoreMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegmentsAny,
    pe_out: tuple[NDArray[np.int64], NDArray[np.int8]],
    straggling: tuple[bool, _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs,
    radiative_args: None | _CoreRadiativeArgs,
    mixed_args: _CoreMixedArgs,
    *,
    lazy_cutoff: bool = True,
    threads: int = 1,
) -> None: ...
def transport_core_lockstep(
    Ne: int,
    rng: np.random.Generator,
    control: _CoreControl,
    geometry: _CoreGeometry,
    materials: _CoreRaggedMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegmentsAny,
    straggling: tuple[bool, NDArray[np.uint64], _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs = (),
    radiative_args: None | _CoreRadiativeArgs = None,
    *,
    lazy_cutoff: bool = True,
) -> tuple[int, int, int, int, int, int]: ...
def transport_core_per_electron_lut(
    run: tuple[int, int, int, NDArray[np.uint64]],
    control: _CoreControl,
    geometry: _CoreGeometry,
    lut_args: _CoreLutArgs,
    materials: _CoreLutMaterials,
    state: _CoreState,
    segments: _CoreSegments | _CoreSegmentsHard,
    pe_out: tuple[NDArray[np.int64], NDArray[np.int8]],
    straggling: tuple[bool, _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs = (),
    *,
    lazy_cutoff: bool = True,
    threads: int = 1,
) -> None: ...
def transport_core_lockstep_lut(
    Ne: int,
    rng: np.random.Generator,
    control: _CoreControl,
    geometry: _CoreGeometry,
    lut_args: _CoreLutArgs,
    materials: _CoreLutRaggedMaterials,
    state: _CoreState,
    segments: _CoreSegments | _CoreSegmentsHard,
    straggling: tuple[bool, NDArray[np.uint64], _CoreFloatArray],
    inelastic_args: tuple[()] | _CoreInelasticArgs = (),
    *,
    lazy_cutoff: bool = True,
) -> tuple[int, int, int, int, int, int]: ...

#: `groove` tuple of the grooved specializations: profile scalars, vacuum
#: capacity, then the five vacuum output buffers.
_CoreGroove = tuple[
    float,
    float,
    float,
    float,
    int,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    _CoreFloatArray,
    NDArray[np.int64],
]

def transport_core_per_electron_grooved(
    run: tuple[int, int, int, NDArray[np.uint64]],
    control: _CoreControl,
    geometry: _CoreGeometry,
    groove: _CoreGroove,
    materials: _CoreMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegments,
    pe_out: tuple[NDArray[np.int64], NDArray[np.int8], NDArray[np.int64]],
    straggling: tuple[bool, _CoreFloatArray],
    *,
    lazy_cutoff: bool = True,
    threads: int = 1,
) -> None: ...
def transport_core_lockstep_grooved(
    Ne: int,
    rng: np.random.Generator,
    control: _CoreControl,
    geometry: _CoreGeometry,
    groove: _CoreGroove,
    materials: _CoreRaggedMaterials,
    mott: _CoreElastic,
    state: _CoreState,
    segments: _CoreSegments,
    straggling: tuple[bool, NDArray[np.uint64], _CoreFloatArray],
    *,
    lazy_cutoff: bool = True,
) -> tuple[int, int, int, int, int, int, int]: ...

# (end of transport core)

# ---- spectrum CXR (montecarlo/spectrum/cxr/, _population_tail.py) ----
# The kernels ported from `prange` Numba loops take `threads: int = 1`: 1 runs
# inline, a larger count runs on a cached rayon pool of that size; the results
# are bit-identical for any thread count.
def spectrum_vector_sin(x: float) -> float: ...
def spectrum_sinc2_fast(y: float) -> float: ...
def spectrum_horner(z: float, coefficients: NDArray[np.float64]) -> float: ...
def spectrum_si_rational_complement(t: float) -> float: ...
def spectrum_si_minus_half_pi(t: float) -> float: ...
def spectrum_sincsq_tail(x: float) -> float: ...
def spectrum_near_far_bins(
    E: NDArray[np.float64],
    a: NDArray[np.float64],
    w: NDArray[np.float64],
    e_head: NDArray[np.float32],
    e_carry: NDArray[np.float32],
    scale32: NDArray[np.float32],
    edges: NDArray[np.float64],
    head: NDArray[np.float32],
    carry: NDArray[np.float32],
    inv_width: NDArray[np.float64],
    limit: float,
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_sincsq_reduce(
    E_r: NDArray[np.float64],
    a_width: NDArray[np.float64],
    weights: NDArray[np.float64],
    E_grid: NDArray[np.float64],
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_grouped_formation_reduce(
    E_vac: NDArray[np.float64],
    a_vac: NDArray[np.float64],
    half_dL: NDArray[np.float64],
    apb: NDArray[np.float64],
    bma: NDArray[np.float64],
    q: NDArray[np.float64],
    d: NDArray[np.float64],
    g_phase: NDArray[np.float64],
    L_esc: NDArray[np.float64],
    coefs: NDArray[np.complex128],
    starts: NDArray[np.int64],
    E_grid: NDArray[np.float64],
    omega_grid: NDArray[np.float64],
    delta_omega_grid: NDArray[np.float64],
    series_w2: float,
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_tail_products_kernel(
    energy: NDArray[np.float32] | NDArray[np.float64],
    weight: NDArray[np.float32] | NDArray[np.float64],
    width: NDArray[np.float32] | NDArray[np.float64],
    stop: float,
    out: NDArray[np.float64],
) -> int: ...
def spectrum_cluster_heads(
    flight: NDArray[np.int64],
    kappa: NDArray[np.float64],
    lam: NDArray[np.float64],
    e_span: NDArray[np.float64],
    dom_span: NDArray[np.float64],
) -> NDArray[np.int64]: ...
def spectrum_tail_value(m2: float, m3: float, m4: float, x: float) -> float: ...
def spectrum_tail_correction(
    e: int,
    node: int,
    step: float,
    mode: int,
    m2: float,
    m3: float,
    m4: float,
    n_E: int,
) -> float: ...
def spectrum_sincsq_window_reduce(
    E_r: NDArray[np.float64],
    a_width: NDArray[np.float64],
    weights: NDArray[np.float64],
    E_grid: NDArray[np.float64],
    node: NDArray[np.int64],
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    mode: NDArray[np.int64],
    mu: NDArray[np.float64],
    step: float,
    bounds: NDArray[np.int64],
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_sincsq_window_reduce_fast(
    E_r: NDArray[np.float64],
    a_width: NDArray[np.float64],
    weights: NDArray[np.float64],
    E_grid: NDArray[np.float64],
    node: NDArray[np.int64],
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    mode: NDArray[np.int64],
    mu: NDArray[np.float64],
    step: float,
    bounds: NDArray[np.int64],
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_grouped_window_reduce(
    E_vac: NDArray[np.float64],
    a_vac: NDArray[np.float64],
    half_dL: NDArray[np.float64],
    apb: NDArray[np.float64],
    bma: NDArray[np.float64],
    q: NDArray[np.float64],
    d: NDArray[np.float64],
    g_phase: NDArray[np.float64],
    L_esc: NDArray[np.float64],
    coefs: NDArray[np.complex128],
    starts: NDArray[np.int64],
    E_grid: NDArray[np.float64],
    omega_grid: NDArray[np.float64],
    delta_omega_grid: NDArray[np.float64],
    series_w2: float,
    node: NDArray[np.int64],
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    mode: NDArray[np.int64],
    mom: NDArray[np.float64],
    step: float,
    bounds: NDArray[np.int64],
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_es_spread(
    x: NDArray[np.float64],
    sources: NDArray[np.complex128],
    n_fine: int,
    width: int,
    beta: float,
    grid: NDArray[np.complex128],
) -> None: ...
def spectrum_es_interp(
    x: NDArray[np.float64],
    grid: NDArray[np.complex128],
    width: int,
    beta: float,
    out: NDArray[np.complex128],
    threads: int = 1,
) -> None: ...
def spectrum_direct_rectangles(
    phase: NDArray[np.float64],
    constant: NDArray[np.float64],
    linear: NDArray[np.float64],
    rectangles: NDArray[np.int64],
    dt: float,
    out: NDArray[np.complex128],
    threads: int = 1,
) -> None: ...
def spectrum_node_sum_blocks(
    E: NDArray[np.float64],
    q: NDArray[np.float64],
    nodes: NDArray[np.float64],
    scale: float,
    partial: NDArray[np.float64],
    threads: int = 1,
) -> None: ...

# (end of spectrum CXR)

# ---- spectrum bremsstrahlung (montecarlo/spectrum/_brem_cpu_fused.py) ----
# The `rows` tuple of `_staged_rows`: T_keV, fraction, top_lo, top_hi,
# lower_values, upper_values, path_start, path_end -- all float64.
_BremRows = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
# The `table` tuple of `accumulate_bremslib_fused`: nominal (n_el, n_nodes),
# Z (n_el,), plasma_eV.
_BremTable = tuple[NDArray[np.float64], NDArray[np.float64], float]

def spectrum_brem_lower_node(reduced: float, nominal: NDArray[np.float64]) -> int: ...
def spectrum_brem_scaled_along(
    reduced: float,
    lower: int,
    top: float,
    values: NDArray[np.float64],
    el: int,
    r: int,
    nominal: NDArray[np.float64],
) -> float: ...
def spectrum_brem_cross_section(
    el: int,
    r: int,
    k: float,
    reduced: float,
    rows: _BremRows,
    table: _BremTable,
) -> float: ...
def spectrum_brem_transmission(
    r: int,
    e: int,
    rows: _BremRows,
    layer_mu: NDArray[np.float64],
) -> float: ...
def spectrum_brem_reduced(r: int, k: float, rows: _BremRows) -> float: ...
def spectrum_brem_spectrum_tile(
    rows: _BremRows,
    weight: NDArray[np.float64],
    first: int,
    stop: int,
    E_grid: NDArray[np.float64],
    layer_mu: NDArray[np.float64],
    table: _BremTable,
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...
def spectrum_brem_band_rows(
    rows: _BremRows,
    weight: NDArray[np.float64],
    band_q: NDArray[np.float64],
    E_grid: NDArray[np.float64],
    layer_mu: NDArray[np.float64],
    table: _BremTable,
    out: NDArray[np.float64],
    threads: int = 1,
) -> None: ...

# (end of spectrum bremsstrahlung)

# ---- pair production and annihilation (montecarlo/transport/pair_production.py, annihilation.py) ----

def pair_production_screening_radius(z: int) -> float: ...
def pair_production_coulomb_correction(z: int) -> float: ...
def pair_production_low_energy_correction(kappa: float, z: int) -> float: ...
def pair_production_phi(
    eps: float | NDArray[np.float64], kappa: float, z: int
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]: ...
def pair_production_pair_reduced_energy_density(
    eps: float | NDArray[np.float64], photon_energy_ev: float, z: int
) -> float | NDArray[np.float64]: ...
def pair_production_sample_pair_reduced_energy(
    photon_energy_ev: float, z: int, rng: NumpyGenerator
) -> float: ...
def pair_production_sample_pair_polar_cosine(
    kinetic_ev: float | NDArray[np.float64], uniform: float | NDArray[np.float64]
) -> float | NDArray[np.float64]: ...
def pair_production_rotate(
    direction: NDArray[np.float64], cos_theta: float, phi: float
) -> NDArray[np.float64]: ...
def pair_production_sample_pair(
    photon_energy_ev: float, z: int, photon_direction: NDArray[np.float64], rng: NumpyGenerator
) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]: ...
def pair_production_pair_photon_stream_key(
    parent_keys: int | NDArray[np.uint64], photon_ordinal: int | NDArray[np.uint64]
) -> int | NDArray[np.uint64]: ...
def annihilation_annihilation_stream_keys(
    parent_keys: int | NDArray[np.uint64],
    photon_ordinal: int | NDArray[np.uint64],
    *,
    in_flight: bool,
) -> int | NDArray[np.uint64]: ...
def annihilation_gamma(kinetic_kev: float | NDArray[np.float64]) -> float | NDArray[np.float64]: ...
def annihilation_heitler_cross_section_ang2(
    kinetic_kev: float | NDArray[np.float64],
) -> float | NDArray[np.float64]: ...
def annihilation_zeta_min(g: float | NDArray[np.float64]) -> float | NDArray[np.float64]: ...
def annihilation_s(
    zeta: float | NDArray[np.float64], g: float | NDArray[np.float64]
) -> float | NDArray[np.float64]: ...
def annihilation_heitler_zeta_density(
    zeta: float | NDArray[np.float64], kinetic_kev: float
) -> float | NDArray[np.float64]: ...
def annihilation_sample_heitler_zeta(kinetic_kev: float, rng: NumpyGenerator) -> float: ...
def annihilation_sample_heitler(
    kinetic_kev: float, direction: NDArray[np.float64], rng: NumpyGenerator
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def annihilation_sample_at_rest_directions(rng: NumpyGenerator) -> NDArray[np.float64]: ...
def annihilation_row_optical_depth(
    e_start_kev: NDArray[np.float64],
    e_end_kev: NDArray[np.float64],
    l_ang: float | NDArray[np.float64],
    electron_density: float | NDArray[np.float64],
    fraction: float | NDArray[np.float64] = ...,
) -> NDArray[np.float64]: ...

# (end of pair production and annihilation)

# Photon attenuation and Debye thermal kernels.
_MaterialsF64 = NDArray[np.float64]
_PhotonKnots = tuple[_MaterialsF64, _MaterialsF64]

def materials_interpolate(
    knots_e: _MaterialsF64, knots_s: _MaterialsF64, energy: _MaterialsF64
) -> _MaterialsF64: ...
def materials_photon_cross_sections(
    energy: _MaterialsF64, knots: tuple[_PhotonKnots, ...], band: tuple[float, float]
) -> list[_MaterialsF64]: ...
def materials_total_photon_cross_section(
    energy: _MaterialsF64, knots: tuple[_PhotonKnots, ...], band: tuple[float, float]
) -> _MaterialsF64: ...
def materials_mu_total_inv_ang(elements: list[tuple[float, _MaterialsF64]]) -> _MaterialsF64: ...
def materials_layer_dz(
    z: _MaterialsF64, n_z: float, top: float, bottom: float
) -> _MaterialsF64: ...
def materials_layer_path_length(
    z: _MaterialsF64, n_z: float, exit: _MaterialsF64, top: float, bottom: float
) -> _MaterialsF64: ...
def materials_stack_tau(
    z: _MaterialsF64,
    n_z: float,
    layers: list[tuple[tuple[float, float], _MaterialsF64]],
    exit: _MaterialsF64 | None = ...,
) -> _MaterialsF64: ...
def materials_debye_integral(
    y: _MaterialsF64, nodes: _MaterialsF64, weights: _MaterialsF64
) -> _MaterialsF64: ...
def materials_debye_b_factor(
    temperature: _MaterialsF64,
    weight: float,
    theta: float,
    prefactor: float,
    nodes: _MaterialsF64,
    weights: _MaterialsF64,
) -> _MaterialsF64: ...
def materials_fit_debye_temperature(
    target: float,
    temperature: float,
    weight: float,
    prefactor: float,
    nodes: _MaterialsF64,
    weights: _MaterialsF64,
) -> tuple[float, int]: ...

# Reference rounding calibration
def reference_mask() -> int: ...
def reference_set_mask(bits: int) -> None: ...
def reference_sites() -> list[tuple[str, int]]: ...
def reference_blas_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float: ...
def reference_blas_matmul(a: list[float], b: list[float], singleton: bool) -> float: ...
def reference_complex_mul(
    a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]: ...
def reference_minimum_maximum(a: float, b: float) -> tuple[float, float]: ...
def reference_numba_fastmath(a: float, b: float, c: float) -> float: ...

# ---- spectrum CXR line bracket and table gather (cxr/_batched.py, cxr/_kernels.py) ----
# Fused CPU line-bracket / table-gather kernels. The pair arrays are 1-D or 2-D
# C-contiguous float64 (bool for the masks, int64 for `idx`, NumPy `intp` here);
# outputs keep the input layout. Like the `prange` kernels above they take
# `threads: int = 1`: bit-identical for any thread count.
def spectrum_line_bracket(
    omega_res: NDArray[np.float64],
    delta: NDArray[np.float64],
    grad2: NDArray[np.float64],
    cxr_electron: NDArray[np.bool_],
    e_tab_g: NDArray[np.float64],
    hbarc: float,
    lo_keep: float,
    hi_keep: float,
    threads: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.bool_],
]: ...
def spectrum_interp_index(
    x: NDArray[np.float64],
    grid: NDArray[np.float64],
    threads: int = 1,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]: ...
def spectrum_line_gather(
    idx: NDArray[np.int64],
    frac: NDArray[np.float64],
    log_frac: NDArray[np.float64],
    below: NDArray[np.bool_],
    above: NDArray[np.bool_],
    chi_re_tab: NDArray[np.float64],
    chi_im_tab: NDArray[np.float64],
    u_re_tab: NDArray[np.float64],
    u_im_tab: NDArray[np.float64],
    log_mu_tab: NDArray[np.float64],
    table_row: NDArray[np.int32],
    threads: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def spectrum_interp_gather1d(
    idx: NDArray[np.int64],
    frac: NDArray[np.float64],
    below: NDArray[np.bool_],
    above: NDArray[np.bool_],
    f: NDArray[np.float64],
    threads: int = 1,
) -> NDArray[np.float64]: ...

# (end of spectrum CXR line interp)

# ---- spectrum host routines (cxr/_recoil.py, brem_lattice_share.py, segment_escape.py) ----
# Each argument of `spectrum_host_quantum_line_factors`,
# `spectrum_host_line_recoil_terms` and `spectrum_host_polarization_terms` is a
# float or a float64 array of any shape and strides; the arguments broadcast
# with NumPy's rules and the outputs are new C-contiguous float64 arrays of
# the broadcast shape (0-d when every argument is a scalar).
_HostArg = float | NDArray[np.float64]

def spectrum_host_quantum_line_factors(
    h: _HostArg,
    gamma: _HostArg,
    vdg: _HostArg,
    k_dot_v: _HostArg,
    k_dot_g: _HostArg,
    g2: _HostArg,
    k2: _HostArg,
    v_dot_e: _HostArg,
    g_dot_e: _HostArg,
    k_dot_e: _HostArg,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_line_recoil_terms(
    gamma: _HostArg,
    g2: _HostArg,
    n_dot_g: _HostArg,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_kernel_at_T(
    mass: NDArray[np.float64],
    t_nodes: NDArray[np.float64],
    rows: NDArray[np.int64] | None,
    t_kev: float,
    threads: int = 1,
) -> NDArray[np.float64]: ...
def spectrum_host_share_profiles(
    g_nodes: NDArray[np.float64],
    g: NDArray[np.float64],
    t_nodes: NDArray[np.float64],
    mass: NDArray[np.float64],
    theta_deg: NDArray[np.float64],
    x_edges: NDArray[np.float64],
    t_kev: float,
    k: NDArray[np.float64],
    used: NDArray[np.bool_] | None,
    threads: int = 1,
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None: ...
def spectrum_host_mean_transmission(
    tau_start: NDArray[np.float64],
    tau_end: NDArray[np.float64],
    threads: int = 1,
) -> NDArray[np.float64]: ...
def spectrum_host_piece_mean_transmission(
    fraction: NDArray[np.float64],
    path_start: NDArray[np.float64],
    path_end: NDArray[np.float64],
    mu: NDArray[np.float64],
    threads: int = 1,
) -> NDArray[np.float64]: ...

# (end of spectrum host routines)

# ---- Faddeeva function (channeling/emission.py) ----
@overload
def special_wofz(z: complex | np.complex128) -> complex: ...
@overload
def special_wofz(z: NDArray[np.complex128]) -> NDArray[np.complex128]: ...

# ---- quantum channeling (montecarlo/channeling/emission.py) ----
def quantum_fft2(
    values: NDArray[np.complex128], *, inverse: bool = False, threads: int = 1
) -> NDArray[np.complex128]: ...
def quantum_fft_axis0(
    values: NDArray[np.complex128], *, inverse: bool = False, threads: int = 1
) -> NDArray[np.complex128]: ...

# `quantum_coherence_transfer` computes every coherence-transfer generator entry
# of the Lindblad jump on single-entry densities in one call, in parallel over
# columns. `to_grid` is the (n_cells, n_grid, n) complex128 map, `from_grid` its
# adjoint (n_cells, n, n_grid), `keep` the (n_cells, n) bool subspace mask, `kc`
# the (n_cells, n_grid, n_grid) inverse FFT of the cell kernel along the cell
# axis and `factor` the jump's `scale / n_grid**2`. Per column, `col_lower`,
# `col_upper` and `col_block` give the state pair and source block;
# `member_offsets` (n_cols + 1 entries) and `member_blocks` are the CSR
# description of each column's member blocks. Returns one flat complex128 array
# of entries in (column, member) order.
def quantum_coherence_transfer(
    to_grid: NDArray[np.complex128],
    from_grid: NDArray[np.complex128],
    keep: NDArray[np.bool_],
    kc: NDArray[np.complex128],
    factor: float,
    col_lower: NDArray[np.int64],
    col_upper: NDArray[np.int64],
    col_block: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    member_blocks: NDArray[np.int64],
    threads: int = 1,
) -> NDArray[np.complex128]: ...

# (end of quantum channeling)

# ---- quantum emission assembly (montecarlo/channeling/emission.py) ----
def quantum_emission_rates(
    rho: NDArray[np.complex128],
    blocks: NDArray[np.int64],
    member_offsets: NDArray[np.int64],
    lower: NDArray[np.int64],
    upper: NDArray[np.int64],
    amplitude: NDArray[np.complex128],
    threads: int = 1,
) -> NDArray[np.float64]: ...

# The flat weights array has three complex weights per mode. Bit k in each
# group's kind mask selects the contributing kinds in line/capture/free-free order.
def quantum_emission_kind_spectra(
    energies: NDArray[np.float64],
    group_offsets: NDArray[np.int64],
    kind_masks: NDArray[np.int64],
    centre: NDArray[np.float64],
    hwhm: NDArray[np.float64],
    sigma: NDArray[np.float64],
    weights: NDArray[np.complex128],
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_polarization_terms(
    vx: _HostArg,
    vy: _HostArg,
    vz: _HostArg,
    ex: _HostArg,
    ey: _HostArg,
    ez: _HostArg,
    g0: _HostArg,
    g1: _HostArg,
    g2: _HostArg,
    omega_res: _HostArg,
    delta: _HostArg,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

class QuantumDensityStepper:
    def __init__(
        self,
        active: NDArray[np.int64],
        rest: NDArray[np.int64],
        keep: NDArray[np.bool_],
        to_grid: NDArray[np.complex128],
        from_grid: NDArray[np.complex128],
        rest_grid: NDArray[np.complex128],
        loss: NDArray[np.complex128],
        cell_kernel: NDArray[np.complex128],
        wave_gram: NDArray[np.complex128],
    ) -> None: ...
    @overload
    def steps(
        self,
        half: NDArray[np.complex128],
        rho: NDArray[np.complex128],
        dz: float,
        scale: float,
        n_steps: int,
        threads: int = 1,
        *,
        with_source: Literal[False] = False,
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64], float]: ...
    @overload
    def steps(
        self,
        half: NDArray[np.complex128],
        rho: NDArray[np.complex128],
        dz: float,
        scale: float,
        n_steps: int,
        threads: int = 1,
        *,
        with_source: Literal[True],
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64], float, NDArray[np.complex128]]: ...

def quantum_bloch_hamiltonian(
    orders: NDArray[np.int64],
    potential: NDArray[np.complex128],
    g: float,
    kinetic_scale: float,
    kappa: float,
) -> NDArray[np.complex128]: ...
def quantum_bloch_basis(
    orders: NDArray[np.int64],
    potential: NDArray[np.complex128],
    g: float,
    kinetic_scale: float,
    kappa: NDArray[np.float64],
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]: ...
def quantum_expm(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]: ...
def quantum_density_propagators(
    energies: NDArray[np.float64],
    vectors: NDArray[np.complex128],
    keep: NDArray[np.bool_],
    loss: NDArray[np.complex128],
    dz: float,
    hbar_v: float,
    scale: float,
    threads: int = 1,
) -> NDArray[np.complex128]: ...
def quantum_emission_modes(
    group_offsets: NDArray[np.int64],
    matrix_offsets: NDArray[np.int64],
    members: NDArray[np.int64],
    kinds: NDArray[np.int64],
    amplitude: NDArray[np.complex128],
    eigenvalues: NDArray[np.complex128],
    right: NDArray[np.complex128],
    left: NDArray[np.complex128],
    hbar_v: NDArray[np.float64],
    exponents: NDArray[np.float64],
    yields: NDArray[np.float64],
    denom: float,
    kinematic: float,
    sigma_gamma_rel: float,
    threads: int = 1,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.complex128],
]: ...

# ---- materials.atomic Chantler anomalous dispersion (xraydb f1/f2) ----
# xraydb's `_from_chantler` for both columns of one element: the window trim,
# the 1e-99 floor, the 1 MeV clip, the FITPACK interpolating spline for f1 and
# the log-log interpolation for f2 all happen inside. `nodes_e`, `nodes_f1` and
# `nodes_f2` are the element's full Chantler node arrays (one-dimensional,
# C-contiguous float64, equal length); `energies` is any C-contiguous float64
# array. Returns (f1, f2), each shaped like `energies`.
def materials_chantler_f1f2(
    energies: NDArray[np.float64],
    nodes_e: NDArray[np.float64],
    nodes_f1: NDArray[np.float64],
    nodes_f2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

# Reference-rounding probes for the new calibration sites: NumPy's float64
# log/exp (libm when the site bit is set, a NaN sentinel otherwise).
def reference_numpy_log(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def reference_numpy_exp(x: NDArray[np.float64]) -> NDArray[np.float64]: ...

class QuantumDiskInterpolator:
    def __init__(
        self,
        ex: NDArray[np.complex128],
        ey: NDArray[np.complex128],
    ) -> None: ...
    def values(
        self,
        spectrum: NDArray[np.complex128],
        threads: int = 1,
    ) -> NDArray[np.complex128]: ...

# ---- montecarlo.channeling.vortex fused batch OAM projection ----
# One instance owns the polar Fourier bases, node coordinates, radial weights,
# reported angular momenta and cached FFT plans of one disk and angular node
# count. `project` fuses the per-state observation (grid FFT, disk
# interpolation, tilt phase, azimuthal FFT and the |a|^2 contraction) for a
# whole batch of states in one call and returns (B, n_ell) float64 P_l.
class QuantumVortexProjector:
    def __init__(
        self,
        ex: NDArray[np.complex128],
        ey: NDArray[np.complex128],
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        rho_weight: NDArray[np.float64],
        ells: NDArray[np.int64],
    ) -> None: ...
    def project(
        self,
        phis: NDArray[np.complex128],
        tilts: NDArray[np.float64],
        threads: int = 1,
    ) -> NDArray[np.float64]: ...

# ---- montecarlo.channeling.axial_mcwf split-step batch stepper ----
# One instance owns the potential phase, grid shape, norm scale (area/cells)
# and cached 2-D FFT plans of one axial grid. `advance` steps the live
# electrons of a (B, nx, ny) batch until the next jump event (norm <=
# threshold) or `max_steps`, and returns (lagged, steps, norms).
class AxialStepper:
    def __init__(
        self,
        potential_phase: NDArray[np.complex128],
        nx: int,
        ny: int,
        area: float,
        cells: float,
    ) -> None: ...
    def advance(
        self,
        lagged: NDArray[np.complex128],
        full: NDArray[np.complex128],
        live: NDArray[np.bool_],
        thresholds: NDArray[np.float64],
        max_steps: int,
        threads: int = 1,
    ) -> tuple[NDArray[np.complex128], int, NDArray[np.float64]]: ...

# ---- quantum Hermitian eigensolver (axial 2D Bloch routing) ----
# `quantum_hermitian_eigh` diagonalizes one C-contiguous `(n, n)` complex128
# Hermitian matrix like `np.linalg.eigh`: it returns the ascending eigenvalues
# and the eigenvectors as columns of a new `(n, n)` complex128 array.
# `threads` is validated but never changes the output: the faer solve runs
# sequentially (faer is built without its rayon feature).
def quantum_hermitian_eigh(
    matrix: NDArray[np.complex128],
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]: ...

# `quantum_hermitian_eigvalsh` returns only the ascending eigenvalues of one
# C-contiguous `(n, n)` complex128 Hermitian matrix, like
# `np.linalg.eigvalsh`. `threads` is validated but never changes the output:
# the faer solve runs sequentially (faer is built without its rayon feature).
def quantum_hermitian_eigvalsh(
    matrix: NDArray[np.complex128],
    threads: int = 1,
) -> NDArray[np.float64]: ...

# ---- montecarlo.channeling.mcwf planar MCWF per-electron loop ----
# `quantum_mcwf_run` runs the whole `MCWFSolver.run` ensemble in one call with
# the GIL released. `orders` is the plane-wave band -H..H, `potential` the
# profile's Fourier coefficients, `g`/`kappa` the reciprocal period and Bloch
# wavevectors, `loss` the (n, n) Toeplitz of C(x, x); `channel_counts`,
# `channel_roots` and `channel_vectors` are the kept jump channels per Bloch
# residue (row-major (n, k) eigenvector blocks). `entry_mode` selects the entry
# form: 0 samples `lattice`/`lattice_weights`, 1 samples
# `mixture_blocks`/`mixture_vectors`/`mixture_weights` (the last weight is the
# out-of-band flux). Returns (stats, events, final): stats is (z, kinetic
# energy, band_populations, band_populations_sem, bound_population,
# bound_population_sem, trace, free_flux, overflow_flux, reprojection_flux)
# with the band arrays shaped (n_rec, n), events is (dechanneled_energy_eV,
# dechanneled_depth_ang, dechanneled_electron, entry_flux, jumps), and final is
# the unnormalized final density (n_cells, n, n).
def quantum_mcwf_run(
    orders: NDArray[np.int64],
    potential: NDArray[np.complex128],
    g: float,
    kappa: NDArray[np.float64],
    loss: NDArray[np.complex128],
    channel_counts: NDArray[np.int64],
    channel_roots: NDArray[np.float64],
    channel_vectors: NDArray[np.complex128],
    entry_mode: int,
    lattice: NDArray[np.int64],
    lattice_weights: NDArray[np.float64],
    mixture_blocks: NDArray[np.int64],
    mixture_vectors: NDArray[np.complex128],
    mixture_weights: NDArray[np.float64],
    n_electrons: int,
    steps: int,
    dz: float,
    seed: int,
    first_electron: int,
    record_every: int,
    energy_eV: float,
    hbar_v0: float,
    stopping_eV_per_ang: float,
    reprojection_tolerance: float,
    cutoff_eV: float,
    barrier_eV: float,
    m_e_eV: float,
    hbarc_eV_ang: float,
    hbar2_2m_eV_ang2: float,
    threads: int = 1,
) -> tuple[
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], float, int],
    NDArray[np.complex128],
]: ...

# Axial Lindblad numeric assembly. Returns the electronic rate, density and
# damping, followed by the TDS grid rate, sink rate, base rates, conjugate
# base FFTs and per-element phase spectra in a second tuple.
def quantum_axial_dissipator(
    shape: tuple[int, int],
    cells: tuple[int, int],
    period: tuple[float, float],
    hbar_v: float,
    density: NDArray[np.complex128],
    q_nodes: NDArray[np.float64],
    q_weights: NDArray[np.float64],
    potentials: NDArray[np.float64],
    displacements: NDArray[np.float64],
    tds_orders: NDArray[np.int64],
    tds_transforms: NDArray[np.float64],
    source_elements: NDArray[np.int64],
    source_data: NDArray[np.float64],
    threads: int = 1,
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.float64]],
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.complex128],
        NDArray[np.float64],
    ],
]: ...

# ---- montecarlo.channeling axial line catalog (batched eigensolve, orbitals) ----
# `quantum_hermitian_eigh_batch` solves a `(count, n, n)` complex128 batch of
# Hermitian matrices concurrently: problem `i` runs the sequential
# `quantum_hermitian_eigh` when `want_vectors[i]` is set and
# `quantum_hermitian_eigvalsh` otherwise, each on its own rayon task, so every
# result is bit-identical to the single-matrix call on the same matrix.
# Returns (energies, vectors): the ascending eigenvalues as a `(count, n)`
# float64 array and the row-major `(count, n, n)` complex128 eigenvector
# blocks, zeroed for the values-only problems. `threads` (default 1) is the
# rayon worker count; `threads=1` runs inline without a pool and never changes
# the output bits.
def quantum_hermitian_eigh_batch(
    matrices: NDArray[np.complex128],
    want_vectors: NDArray[np.bool_],
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]: ...

# `quantum_axial_orbitals` synthesizes the orbitals of every catalog level on
# a real-space grid: `x`/`y` are the `(nx,)`/`(ny,)` float64 sample coordinates
# about the string, `inside` the `(nx, ny)` bool Wigner-Seitz mask, `kx`/`ky`
# the `(n_basis,)` plane-wave wavevectors, `coefficients` the `(n_basis,
# n_states)` complex128 eigenvector matrix, `offsets` the `levels + 1` int64
# level boundaries into the state axis, and `area` the cell area. State `s` of
# a level is `psi_s(x_i, y_j) = sum_b exp(i x_i kx_b) c_{b s} exp(i y_j ky_b)
# / sqrt(area)` inside the cell and zero outside. Returns a list of
# `(n_states, nx, ny)` complex128 arrays, one per level, parallel over states
# with bits independent of `threads` (default 1).
def quantum_axial_orbitals(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    inside: NDArray[np.bool_],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    coefficients: NDArray[np.complex128],
    offsets: NDArray[np.int64],
    area: float,
    threads: int = 1,
) -> list[NDArray[np.complex128]]: ...

class QuantumAxialTdsJump:
    def __init__(self, shape: tuple[int, int], extent: tuple[float, float]) -> None: ...
    def tds_weight_spectrum(
        self,
        spectrum: NDArray[np.complex128],
        density: NDArray[np.float64],
        position: tuple[float, float],
        displacement: float,
        threads: int = 1,
    ) -> NDArray[np.complex128]: ...
    def tds_weight(
        self,
        coefficients: NDArray[np.complex128],
        offsets: NDArray[np.float64],
        threads: int = 1,
    ) -> NDArray[np.float64]: ...
    def tds_weight_envelope(
        self,
        coefficients: NDArray[np.complex128],
        edges: NDArray[np.float64],
        threads: int = 1,
    ) -> NDArray[np.float64]: ...
    def tds_phase(
        self,
        spectrum: NDArray[np.complex128],
        position: tuple[float, float],
        displacement: float,
        offsets: NDArray[np.float64],
        threads: int = 1,
    ) -> NDArray[np.float64]: ...

# Not-a-knot cubic spline and scalar PPoly (coherent_dispersion.py).
def materials_spline_interpolate(
    nodes: NDArray[np.float64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def materials_spline_ppoly(
    knots: NDArray[np.float64], coefficients: NDArray[np.float64], offset: float | None = ...
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def materials_ppoly_evaluate(
    breaks: NDArray[np.float64], coefficients: NDArray[np.float64], queries: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def reference_spline_collocation(nodes: NDArray[np.float64]) -> list[list[float]]: ...
def reference_spline_band(
    band: list[list[float]], rhs: NDArray[np.float64]
) -> tuple[list[list[float]], list[float]]: ...

# BremsLib not-a-knot CubicSpline, cubic BSpline and weighted spline QR.
def materials_cubic_spline(
    nodes: NDArray[np.float64], values: NDArray[np.float64], queries: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def materials_bspline_evaluate(
    knots: NDArray[np.float64], coefficients: NDArray[np.float64], queries: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def materials_spline_least_squares(
    nodes: NDArray[np.float64],
    values: NDArray[np.float64],
    knots: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def materials_bremslib_sub_nodes(
    nodes: NDArray[np.float64],
    values: NDArray[np.float64],
    inserted: NDArray[np.float64],
    linear: list[bool],
    born: list[tuple[NDArray[np.float64], NDArray[np.float64]] | None],
) -> NDArray[np.float64]: ...
def reference_spline_tridiagonal(
    lower: NDArray[np.float64],
    diagonal: NDArray[np.float64],
    upper: NDArray[np.float64],
    rhs: NDArray[np.float64],
) -> list[float]: ...
def reference_spline_three(widths: list[float], rhs: list[float]) -> list[float]: ...
def reference_spline_givens(f: float, g: float) -> tuple[float, float, float]: ...
def reference_spline_qr(
    packed: list[list[float]], offsets: list[int], n: int, rhs: list[float]
) -> tuple[list[list[float]], list[float]]: ...
def reference_spline_back(packed: list[list[float]], n: int, rhs: list[float]) -> list[float]: ...
def reference_numpy_scalar_square(values: NDArray[np.float64]) -> list[float]: ...
def materials_reflection_magnitudes(
    hkl: NDArray[np.float64], reciprocal_basis: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def materials_reflection_vectors(
    hkl: NDArray[np.float64], reciprocal_basis: NDArray[np.float64]
) -> NDArray[np.float64]: ...
def materials_reflection_coupling_tables(
    hkl: NDArray[np.float64],
    g_mag: NDArray[np.float64],
    positions: NDArray[np.float64],
    site_elements: NDArray[np.int64],
    elements: list[
        tuple[float, NDArray[np.float64], tuple[NDArray[np.float64], NDArray[np.float64]] | None]
    ],
    energy: NDArray[np.float64],
    b_ang2: float,
    volume_ang3: float,
    bonding: tuple[NDArray[np.int64], NDArray[np.complex128]] | None = None,
) -> list[NDArray[np.float64]]: ...
def materials_reflection_candidates(
    reciprocal_basis: NDArray[np.float64],
    g_max: float,
    direct: NDArray[np.float64] | None = None,
    axis: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def materials_reflection_metrics(
    hkl: NDArray[np.float64],
    g_mag: NDArray[np.float64],
    positions: NDArray[np.float64],
    site_elements: NDArray[np.int64],
    factors: NDArray[np.complex128],
    b_ang2: float,
) -> NDArray[np.float64]: ...
def reference_numpy_complex_abs(values: list[list[float]]) -> list[float]: ...
def reference_numpy_complex_rhs_elision(lengths: tuple[int, ...]) -> list[bool]: ...
def reference_numpy_complex_div(
    numerators: list[list[float]], divisors: list[list[float]]
) -> list[list[float]]: ...
def reference_numpy_complex_exp(values: list[list[float]]) -> list[list[float]]: ...
def reference_numpy_complex_expm1(values: list[list[float]]) -> list[list[float]]: ...

# ---- spectrum fused CXR block kernels (cxr/_kernels.py, cxr/_batched.py) ----
# The fused in-medium resonance root and the two-polarization line amplitude.
# Like the `spectrum_host_*` routines above, each operand argument is a float or
# a float64 array of any shape and strides, broadcast with NumPy's rules; the
# tables are 1-D float64 arrays of equal length. Outputs are new C-contiguous
# float64 arrays of the broadcast shape (0-d when every operand is a scalar).
# `threads: int = 1` runs inline; larger values run on the shared pool of that
# size; the results are bit-identical for any thread count.
def spectrum_host_in_medium_kinematics(
    denom_vac: _HostArg,
    v_dot_g: _HostArg,
    v_dot_grad: _HostArg | None,
    grad2: _HostArg | None,
    delta_tab: NDArray[np.float64],
    e_tab: NDArray[np.float64],
    hbarc: float,
    rtol: float,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_line_amplitudes(
    vx: _HostArg,
    vy: _HostArg,
    vz: _HostArg,
    ex_s: _HostArg,
    ey_s: _HostArg,
    ez_s: _HostArg,
    ex_p: _HostArg,
    ey_p: _HostArg,
    ez_p: _HostArg,
    g0: _HostArg,
    g1: _HostArg,
    g2_grad: _HostArg,
    omega_res: _HostArg,
    delta: _HostArg,
    g_dot_es: _HostArg,
    g_dot_ep: _HostArg,
    chi_re: _HostArg,
    chi_im: _HostArg,
    u_re: _HostArg,
    u_im: _HostArg,
    g2: _HostArg,
    om: _HostArg,
    vdg: _HostArg,
    k_dot_g: _HostArg,
    k_dot_v: _HostArg,
    gamma: _HostArg,
    detuning: _HostArg,
    h: _HostArg,
    with_components: bool,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]: ...

# (end of spectrum fused CXR block kernels)

# ---- sine and cosine integrals (pyrite-special, scipy.special.sici) ----
def special_sici(
    x: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

# (end of sine and cosine integrals)

# ---- SciPy primitives for optical and pixel detectors ----
def special_spence(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_minimize_bounded(
    objective: Any, a: float, b: float, xatol: float = 1e-5, maxiter: int = 500
) -> tuple[float, float, int, int, int]: ...
def special_brentq(
    objective: Any,
    a: float,
    b: float,
    *,
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
) -> float: ...

# ---- channeling special functions (pyrite-special bessel/polynomials/airy/voigt) ----
# Each takes float64 scalars or arrays (broadcast like NumPy) and returns a
# float when every argument is scalar, else a float64 array of the broadcast
# shape. `v` must hold integer orders and `n` integer degrees.
def special_j0(x: float | NDArray[np.float64]) -> float | NDArray[np.float64]: ...
def special_jv(
    v: float | NDArray[np.float64], x: float | NDArray[np.float64]
) -> float | NDArray[np.float64]: ...
def special_ive(
    v: float | NDArray[np.float64], x: float | NDArray[np.float64]
) -> float | NDArray[np.float64]: ...
def special_eval_hermite(
    n: float | NDArray[np.float64], x: float | NDArray[np.float64]
) -> float | NDArray[np.float64]: ...
def special_eval_genlaguerre(
    n: float | NDArray[np.float64],
    alpha: float | NDArray[np.float64],
    x: float | NDArray[np.float64],
) -> float | NDArray[np.float64]: ...
def special_airy_ai(x: float | NDArray[np.float64]) -> float | NDArray[np.float64]: ...
def special_voigt_profile(
    x: float | NDArray[np.float64],
    sigma: float | NDArray[np.float64],
    gamma: float | NDArray[np.float64],
) -> float | NDArray[np.float64]: ...

# Result metrics (SciPy peak finding and half-prominence widths).
def results_find_peaks(
    spec: NDArray[np.float64], prominence: float, height: float | None = None
) -> tuple[NDArray[np.intp], dict[str, NDArray[np.float64] | NDArray[np.intp]]]: ...
def results_peak_width(
    spec: NDArray[np.float64], peak: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

# ---- Cephes modified Bessel functions ----
def special_k0(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def special_k1(x: NDArray[np.float64]) -> NDArray[np.float64]: ...

# ---- Planar Bloch density reconstruction ----
def quantum_spatial_density(
    x_ang: NDArray[np.float64],
    density: NDArray[np.complex128],
    coefficients: NDArray[np.complex128],
    orders: NDArray[np.float64],
    kappa_inv_ang: NDArray[np.float64],
    period_ang: float,
    threads: int = 1,
) -> NDArray[np.float64]: ...
def geometry_first_surface_event_scalar(
    px: float,
    pz: float,
    dx: float,
    dz: float,
    spacing: float,
    depth: float,
    st: float,
    ct: float,
    transition_code: int,
) -> float: ...

# ---- Student-t quantile (integer degrees of freedom in [1, 1000]) ----
def special_t_ppf(p: float, df: int) -> float: ...

# ---- CXR escape attenuation (cxr/_escape_mu.py::ExactMuTable, CPU) ----
def spectrum_host_exact_mu(
    knots: NDArray[np.float64],
    value: NDArray[np.float64],
    slope: NDArray[np.float64],
    energy: NDArray[np.float64],
    e_min: float,
    e_max: float,
    threads: int = 1,
) -> NDArray[np.float64]: ...

# ---- Planar channeling catalog, depth segments and detector spectra ----
def quantum_planar_transitions(
    energies: NDArray[np.float64],
    final_ok: NDArray[np.bool_],
    bound: NDArray[np.bool_],
    dipoles: NDArray[np.complex128],
    shifted_up: NDArray[np.float64],
    shifted_down: NDArray[np.float64],
    constants: tuple[float, float, float, float, float, float, float, float],
    relative_cut: float,
    threads: int = 1,
) -> list[tuple[int, int, int, complex, list[float]]]: ...
def quantum_planar_clusters(
    keys: NDArray[np.int64],
    columns: NDArray[np.float64],
    tolerance: float | None,
    threads: int = 1,
) -> list[tuple[int, int, int, list[float]]]: ...
def quantum_planar_segment(
    stepper: QuantumDensityStepper,
    half: NDArray[np.complex128],
    rho: NDArray[np.complex128],
    dz: float,
    scale: float,
    n_steps: int,
    threads: int = 1,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]: ...
def quantum_planar_spectrum(
    energies: NDArray[np.float64],
    rays: NDArray[np.float64],
    rays_per_direction: int,
    mode_fields: tuple[NDArray, ...],
    yields: NDArray[np.float64],
    sigma_gamma_rel: float,
    absorption: tuple[NDArray[np.float64], ...] | None,
    threads: int = 1,
) -> NDArray[np.float64]: ...
def materials_reflection_potentials(
    hkl: NDArray[np.float64],
    g_mag: NDArray[np.float64],
    positions: NDArray[np.float64],
    site_elements: NDArray[np.int64],
    elements: list[tuple[float, NDArray[np.float64]]],
    b_ang2: float,
    volume_ang3: float,
    potential_scale: float,
    bonding: tuple[NDArray[np.int64], NDArray[np.complex128]] | None = None,
    *,
    threads: int = 1,
) -> NDArray[np.complex128]: ...
def spectrum_host_share_integrals(
    base: NDArray[np.float64],
    ddcs: NDArray[np.float64],
    touched: NDArray[np.bool_],
    widths: NDArray[np.float64],
    cosine: NDArray[np.float64],
    sine: NDArray[np.float64],
    *,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_share_theta_delta(
    theta: NDArray[np.float64],
    nodes: NDArray[np.float64],
    delta: NDArray[np.float64],
    *,
    threads: int = 1,
) -> NDArray[np.float64]: ...

# ---- CXR block kinematics and slope guard (cxr/_block_prologue.py, CPU) ----
def spectrum_host_block_kinematics(
    vx: ArrayLike,
    vy: ArrayLike,
    vz: ArrayLike,
    gx: ArrayLike,
    gy: ArrayLike,
    gz: ArrayLike,
    g0: ArrayLike,
    g1: ArrayLike,
    g2_grad: ArrayLike,
    n_dot_g: ArrayLike,
    delta: ArrayLike,
    denom: ArrayLike,
    g2: ArrayLike,
    r_num: ArrayLike,
    r_den: ArrayLike,
    threads: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def spectrum_host_slope_allowed(
    denom: ArrayLike,
    omega_res: ArrayLike,
    inv_e: ArrayLike,
    gamma: ArrayLike,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...

# ---- CXR escape weights and recoil-pair tail (cxr/_batched.py, CPU) ----
def spectrum_host_escape_weights(
    omega_res: ArrayLike,
    t_l: ArrayLike,
    t_raw: ArrayLike,
    piece_fraction: ArrayLike,
    denom: ArrayLike,
    a2: ArrayLike,
    wm: ArrayLike,
    alpha_fs: ArrayLike,
    pref_c1: ArrayLike,
    two_hbarc: ArrayLike,
    threads: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]: ...
def spectrum_host_escape_survivors(
    omega_res: ArrayLike,
    t_l: ArrayLike,
    t_raw: ArrayLike,
    piece_fraction: ArrayLike,
    denom: ArrayLike,
    a2: ArrayLike,
    wm: ArrayLike,
    alpha_fs: ArrayLike,
    pref_c1: ArrayLike,
    two_hbarc: ArrayLike,
    e_res: ArrayLike,
    keep: NDArray[np.bool_],
    threads: int = 1,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def spectrum_host_incoherent_block(
    velocity: NDArray[np.float64],
    gradient: NDArray[np.float64],
    gradient_sq: NDArray[np.float64],
    velocity_dot_gradient: NDArray[np.float64],
    denom: NDArray[np.float64],
    gamma: NDArray[np.float64],
    t_l: NDArray[np.float64],
    electron: NDArray[np.bool_],
    piece_fraction: NDArray[np.float64],
    fraction: NDArray[np.float64],
    path_start: NDArray[np.float64],
    path_end: NDArray[np.float64],
    g: NDArray[np.float64],
    es: NDArray[np.float64],
    ep: NDArray[np.float64],
    g2: NDArray[np.float64],
    n_dot_g: NDArray[np.float64],
    g_dot_es: NDArray[np.float64],
    g_dot_ep: NDArray[np.float64],
    wm: NDArray[np.float64],
    table_row: NDArray[np.int32],
    energy: NDArray[np.float64],
    delta: NDArray[np.float64],
    couplings: tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
    ],
    log_mu: NDArray[np.float64],
    exact_mu: tuple[
        list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]],
        float,
        float,
    ]
    | None,
    params: tuple[float, float, float, float, float, float, float],
    threads: int = 1,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def spectrum_host_laue_modes(
    depth: NDArray[np.float64],
    terms: NDArray[np.float64],
    d2: NDArray[np.float64],
    t2: NDArray[np.float64] | None = None,
    x: NDArray[np.float64] | None = None,
    threads: int = 1,
) -> bool: ...
def spectrum_host_formation_factor(
    v: ArrayLike,
    apb: ArrayLike,
    bma: ArrayLike,
    q: ArrayLike,
    series_w2: float,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def spectrum_host_recoil_pair_tail(
    vx: ArrayLike,
    vy: ArrayLike,
    vz: ArrayLike,
    gx: ArrayLike,
    gy: ArrayLike,
    gz: ArrayLike,
    r_num: ArrayLike,
    denom_row: ArrayLike,
    r_den: ArrayLike,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

# ---- CXR window plan (cxr/_node_window.py::row_window_plan, CPU) ----
def spectrum_host_window_plan(
    e_r: NDArray[np.float64],
    a: NDArray[np.float64],
    e0: float,
    step: float,
    x_c: float,
    n: int,
    pad: int,
    length: int,
    resolved_only: bool,
    threads: int = 1,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
