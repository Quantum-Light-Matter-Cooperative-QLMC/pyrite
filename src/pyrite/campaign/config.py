"""
config.py
=============

Shared run configuration for the CXR pipeline, imported by BOTH marimo apps so the
scan runner (``src/pyrite/apps/scan_app.py``) and visualization driver
(``src/pyrite/apps/analysis_app.py``) can never drift apart: they build the SAME
:class:`results.Settings` and the SAME per-material :class:`sweep.Sweep`,
so the visualization app is guaranteed to be looking at the checkpoint the runner
wrote. Material identities and grids come from :data:`pyrite.materials.CATALOG`;
detector/analysis knobs still live here.

  * :func:`default_settings` -- beam current, electron counts, detector flags.
  * :func:`material_sweep`   -- the full parametric scan for a material (thickness,
    beam energies, polar/azimuthal tilt sweeps, the line/brem energy grids).
  * :func:`trajectory_sweep` -- a small, dedicated geometry sweep for the electron
    -penetration figures (a handful of polar tilts at a configurable azimuth,
    normal incidence by default, 2 energies).
  * :data:`COLLAPSE_AZIMUTH` -- keep only the best azimuth per (tilt, energy).
"""

import dataclasses
import warnings
from dataclasses import replace
from typing import Any

import numpy as np

from .._numerics import CONVERGENCE_KEYS
from ..detectors import Detector, EnergyBins, PointDetector
from ..materials import CATALOG, MaterialSpec, load_material_catalog
from ..materials._beam_detector_parse import DETECTOR_KIND_KEY, POINT_DETECTOR_KIND
from ..montecarlo.runner.case_tables import _case_elastic_kwargs
from ..montecarlo.runner.step_budget import retry_step_budget
from ..montecarlo.transport import _simulate_trajectories as simulate_trajectories
from ..montecarlo.transverse import TransverseDistribution
from ..results import Settings
from .longitudinal import LongitudinalDistribution
from .observation import resolve_profile_observation
from .profiles import DEFAULT_N_ELECTRONS, DEFAULT_N_ELECTRONS_BREM, resolve_numerics
from .sweep import BeamSpec, Sweep, beam_replace, target_from_flat, target_replace

# Override keys that address the beam (BeamSpec) rather than the Sweep itself,
# so ``material_sweep(..., energy_keV=[30, 60])`` and the legacy scalar-spot
# ``beam_fwhm_mm=`` keep working after the beam moved onto ``Sweep.beam``.
_BEAM_OVERRIDE_KEYS = frozenset(
    {f.name for f in dataclasses.fields(BeamSpec)} | {"beam_fwhm_mm", "transverse_fwhm_mm"}
)

# Override keys that address the target geometry rather than the Sweep itself.
# They are InitVars on ``Sweep`` -- ``dataclasses.replace`` would drop them
# silently -- so they rebuild the target the same way beam keys rebuild the beam.
_TARGET_OVERRIDE_KEYS = frozenset(
    {
        "thickness_ang",
        "tilt_deg",
        "tilt_azim_deg",
        "crystal_width_mm",
        "crystal_height_mm",
        "groove_spacing_ang",
        "substrate",
        "substrate_thickness_ang",
        "stack",
        "allow_normal_incidence",
        "mosaic",
    }
)

MATERIALS = CATALOG.material_keys


# When the azimuth is swept, collapse it: for each (polar tilt, energy) keep only
# the azimuth with the highest spectral peak. False -> show every azimuth.
COLLAPSE_AZIMUTH = True

# Penetration-plot transport angles. Keep this intentionally sparse because each
# value triggers direct CPU trajectory MC in the analysis app.
PENETRATION_TILT_DEG = (0.0, 15.0, 45.0, 75.0)


def default_settings():
    """The analysis / detector / unit knobs shared by the runner and the plots.
    The runner uses n_electrons*; every notebook that plots must use the SAME
    detector flags (apply_detector_qe / brem_source) so the displayed spectra
    match what was simulated.

    Emission defaults to ``"incoherent"``; a catalog profile's ``emission``
    (``"coherent"``/``"both"``) enables the phased kernel through
    :func:`pyrite.campaign.profiles.profile_run_settings`.

    Validation: coherent-emission
    """
    return Settings(
        beam_current_na=5.0,
        n_electrons=DEFAULT_N_ELECTRONS,  # transport electrons per line spectrum
        n_electrons_brem=DEFAULT_N_ELECTRONS_BREM,  # transport electrons per background
        # OFF: source spectra stay response-free (no legacy SDD polymer-window
        # QE). The Timepix3 / Eagle XO views apply their own QE downstream.
        apply_detector_qe=False,
        convolve_with_det=False,
        brem_source="mc",  # "mc" | "external" | "none"
        emission="incoherent",
    )


#: Default scalar observation geometry. Source spectra stay response-free until
#: a caller explicitly supplies a detector response or a profile configures a
#: physical counting observation.
DEFAULT_CATALOG_DETECTOR = Detector()


def catalog_detector(catalog_profile: str = "standard", detector_id: str | None = None) -> Detector:
    """Build the detector a catalog profile resolves to.

    ``Catalog.profile_detector`` returns validated acceptance fields; an empty
    mapping means every default stands. ``kind = "point"`` builds a
    :class:`~pyrite.detectors.PointDetector` (on axis unless the spec names an
    observation angle).
    """
    return _detector_from_catalog(_catalog(catalog_profile), catalog_profile, detector_id)


def _detector_from_catalog(catalog, catalog_profile, detector_id):
    detectors = catalog.profile_detector_set(catalog_profile)
    if detector_id is None:
        detector_id = next(iter(detectors))
    try:
        spec = detectors[detector_id]
    except KeyError:
        raise ValueError(
            f"unknown detector {detector_id!r} in profile {catalog_profile!r}; "
            f"have {list(detectors)}"
        ) from None
    if "distance_mm" in spec:
        from .observation import physical_detector_from_config

        projection = physical_detector_from_config(spec, curves=catalog.curves).scalar_detector()
        return replace(
            DEFAULT_CATALOG_DETECTOR,
            observation_angle_deg=projection.observation_angle_deg,
            _legacy_acceptance=(projection.polar_acceptance_deg, projection.solid_angle_sr),
        )
    if spec.get(DETECTOR_KIND_KEY) == POINT_DETECTOR_KIND:
        return PointDetector(spec.get("observation_angle_deg", 0.0))
    return Detector(
        observation_angle_deg=spec.get(
            "observation_angle_deg", DEFAULT_CATALOG_DETECTOR.observation_angle_deg
        ),
        _legacy_acceptance=(spec.get("polar_acceptance_deg"), spec.get("solid_angle_sr")),
    )


def _catalog(catalog_profile: str = "standard"):
    """The bundled singleton for ``standard`` (avoids a re-parse), else the
    profile-resolved catalog. A sweep reads all settings from the same snapshot."""
    return (
        CATALOG if catalog_profile == "standard" else load_material_catalog(profile=catalog_profile)
    )


def _material_spec(material: str, catalog_profile: str = "standard") -> MaterialSpec:
    return _material_from_catalog(_catalog(catalog_profile), material)


def _material_from_catalog(catalog, material: str) -> MaterialSpec:
    try:
        return catalog.material(material)
    except KeyError:
        raise ValueError(
            f"unknown material {material!r} (have {list(catalog.material_keys)})"
        ) from None


def declared_brem(scan: Any) -> np.ndarray | None:
    """The profile's continuum grid, or ``None`` when it declares none (#278).

    An undeclared continuum grid leaves ``EnergyBins.brem`` empty so each case
    resolves the automatic refined geometric grid for its own medium and beam
    energy instead of the built-in uniform band.
    """
    return scan.E_grid_brem if scan.E_grid_brem_declared else None


def material_grid(material: str) -> dict[str, object]:
    """Return a mapping-style projection of a catalog material's scan grid."""
    spec = _material_spec(material)
    scan = spec.scan
    grid: dict[str, object] = {
        "thickness_ang": scan.thickness_ang,
        "energy_keV": scan.energy_keV,
        "tilt_deg": scan.tilt_deg,
        "tilt_azim_deg": scan.tilt_azim_deg,
        "E_grid_line": scan.E_grid_line,
        "E_grid_line_by_energy": scan.E_grid_line_by_energy,
        "E_grid_brem": scan.E_grid_brem,
    }
    if spec.substrate is not None:
        grid["substrate"] = spec.substrate
    if spec.stack:
        grid["stack"] = spec.stack
    return grid


def _point_override(point: PointDetector, supplied: dict[str, Any]) -> PointDetector:
    """A profile point detector with an optional observation-angle override.

    Acceptance overrides are refused: a point detector has none, and a
    nonzero aperture must never be projected onto it.
    """
    conflicts = sorted(set(supplied) - {"observation_angle_deg"})
    if conflicts:
        raise ValueError(
            "the profile detector is a point detector with no angular acceptance; remove "
            + ", ".join(conflicts)
        )
    if "observation_angle_deg" not in supplied:
        return point
    return PointDetector(supplied["observation_angle_deg"], response=point.response)


def _scalar_override(
    detector: Any, resolved_catalog_detector: Detector, supplied_legacy: dict[str, Any]
) -> Any:
    """The explicit detector, or the catalog detector with legacy overrides applied."""
    if detector is not None:
        return detector
    if isinstance(resolved_catalog_detector, PointDetector):
        return _point_override(resolved_catalog_detector, supplied_legacy)
    return Detector(
        observation_angle_deg=supplied_legacy.get(
            "observation_angle_deg", resolved_catalog_detector.observation_angle_deg
        ),
        _legacy_acceptance=(
            supplied_legacy.get(
                "polar_acceptance_deg", resolved_catalog_detector.polar_acceptance_deg
            ),
            supplied_legacy.get("solid_angle_sr", resolved_catalog_detector.solid_angle_sr),
        ),
        response=resolved_catalog_detector.response,
    )


def material_sweep(
    material: str,
    *,
    theta_obs_deg: Any = None,
    detector: Any = None,
    detector_id: Any = None,
    catalog_profile="standard",
    profile=None,
    **overrides: Any,
):
    """The full parametric :class:`sweep.Sweep` for ``material`` (the geometry
    the runner scans and the viz notebook reduces). ``overrides`` replace any grid
    field, e.g. ``material_sweep("ptse2", thickness_ang=2e4)``. For a named-stack
    key the Sweep's material is the film crystal; the catalog material key stays the
    CLI/checkpoint name.

    ``profile`` is a campaign alias for ``catalog_profile``.

    A profile whose physical detector declares an acquisition (a counting
    observation) derives the scalar observation angle, polar acceptance, and
    solid angle from that detector's projection; scalar detector overrides are
    then rejected with ``ValueError``."""
    if profile is not None:
        catalog_profile = profile
    return _catalog_sweep(
        _catalog(catalog_profile),
        catalog_profile,
        material,
        detector_id=detector_id,
        theta_obs_deg=theta_obs_deg,
        detector=detector,
        **overrides,
    )


def _catalog_beam(scan, beam_fields):
    # Energy is the per-material scan grid; the profile's optional
    # ``[profiles.*.beam]`` block supplies only the distribution fields
    # (transverse size, bunch, rep-rate/charge). ``standard`` has none -> the
    # BeamSpec defaults, bit-for-bit legacy.
    beam = BeamSpec(energy_keV=scan.energy_keV)
    if beam_fields:
        beam_changes = dict(beam_fields)
        longitudinal = beam_changes.get("longitudinal")
        if longitudinal is not None:
            beam_changes["longitudinal"] = LongitudinalDistribution(**dict(longitudinal))
        transverse = beam_changes.get("transverse")
        if transverse is not None:
            beam_changes["transverse"] = TransverseDistribution(**dict(transverse))
            # The spot FWHMs default to 1 mm and are mutually exclusive with a
            # Courant-Snyder policy, so a profile that supplies one must clear
            # the other -- otherwise every such profile would fail build_cases.
            beam_changes.setdefault("transverse_fwhm_x_mm", None)
            beam_changes.setdefault("transverse_fwhm_y_mm", None)
        if beam_changes.get("source") == "gpt_gdf":
            beam_changes.setdefault("transverse_fwhm_x_mm", None)
            beam_changes.setdefault("transverse_fwhm_y_mm", None)
        beam = beam_replace(beam, **beam_changes)
    return beam


def _sweep_detector(catalog, catalog_profile, detector_id, detector, theta_obs_deg, overrides):
    resolved_catalog_detector = _detector_from_catalog(catalog, catalog_profile, detector_id)
    legacy_detector = {
        "observation_angle_deg": theta_obs_deg,
        "polar_acceptance_deg": overrides.pop("dtheta_obs_deg", None),
        "solid_angle_sr": overrides.pop("domega_sr", None),
    }
    supplied_legacy = {key: value for key, value in legacy_detector.items() if value is not None}
    if detector is not None and supplied_legacy:
        conflicts = [
            key for key, value in supplied_legacy.items() if getattr(detector, key) != value
        ]
        if conflicts:
            raise ValueError(
                "conflicting detector= and legacy detector override(s): " + ", ".join(conflicts)
            )
    resolved_detector = _scalar_override(detector, resolved_catalog_detector, supplied_legacy)
    observation = resolve_profile_observation(catalog, catalog_profile, detector_id=detector_id)
    if observation is not None:
        # A counting physical detector is the one source of observation
        # geometry: the scalar acceptance the source cases are built with is
        # its projection, so intrinsic checkpoints and observation artifacts
        # name the same transport. Any other scalar geometry would silently
        # disagree with the detector the observation is scored on.
        if detector is not None or supplied_legacy:
            raise ValueError(
                f"profile {catalog_profile!r} has a counting physical detector, which defines "
                "the observation angle, polar acceptance, and solid angle; remove the "
                "detector=/theta_obs_deg/dtheta_obs_deg/domega_sr override or change the "
                "physical detector pose instead"
            )
        resolved_detector = resolved_catalog_detector
    return resolved_detector


def _sweep_energy_bins(scan, overrides):
    """Explicit grids take priority over bin defaults, then catalog grids."""
    current_bins = EnergyBins()
    missing = object()
    cxr_override = overrides.pop("E_grid_line", missing)
    legacy_cxr_override = overrides.pop("e_grid_eV", missing)
    if legacy_cxr_override is not missing:
        warnings.warn(
            "e_grid_eV is deprecated; use E_grid_line= "
            "or E_grid_line= during the D7 compatibility window",
            DeprecationWarning,
            stacklevel=4,
        )
    cxr_by_energy_override = overrides.pop("E_grid_line_by_energy", missing)
    brem_override = overrides.pop("E_grid_brem", missing)
    bins = EnergyBins(
        cxr=(
            cxr_override
            if cxr_override is not missing
            else legacy_cxr_override
            if legacy_cxr_override is not missing
            else current_bins.cxr
            if current_bins.cxr is not None
            else scan.E_grid_line
        ),
        cxr_by_energy=(
            cxr_by_energy_override
            if cxr_by_energy_override is not missing
            else current_bins.cxr_by_energy
            if current_bins.cxr_by_energy is not None
            else scan.E_grid_line_by_energy
        ),
        brem=(
            brem_override
            if brem_override is not missing
            else current_bins.brem
            if current_bins.brem is not None
            else declared_brem(scan)
        ),
    )
    return bins, brem_override is missing


def _catalog_sweep(
    catalog,
    catalog_profile,
    material,
    *,
    detector_id=None,
    theta_obs_deg=None,
    detector=None,
    **overrides,
):
    """Build from one validated snapshot, including an editor's uncommitted catalog."""
    from .target_presets import material_target

    spec = _material_from_catalog(catalog, material)
    scan = spec.scan
    beam = _catalog_beam(scan, catalog.profile_beam(catalog_profile))
    resolved_detector = _sweep_detector(
        catalog, catalog_profile, detector_id, detector, theta_obs_deg, overrides
    )
    bins, brem_band = _sweep_energy_bins(scan, overrides)
    grade, fwhm_deg = catalog.profile_mosaic_selections.get(spec.profile, (None, None))
    policy = catalog.profile_cxr_grid_policy(catalog_profile)
    sweep = Sweep(
        material=spec.crystal_key,
        detector=resolved_detector,
        energy_bins=bins,
        brem_band=brem_band,
        beam=beam,
        # The catalog speaks the flat geometry vocabulary, so the scan grid is
        # projected onto the target here rather than handed to Sweep's retired
        # flat aliases.
        target=material_target(spec),
        mosaic_grade=grade,
        mosaic_fwhm_deg=fwhm_deg,
        n_electrons=scan.n_electrons,
        n_electrons_brem=scan.n_electrons_brem,
        cxr_grid_policy=None if policy is None else dict(policy),
    )
    numerics = resolve_numerics(catalog.profile_numerics(catalog_profile))
    sweep = replace(
        sweep,
        **{key: numerics.effective[key] for key in CONVERGENCE_KEYS},
    )
    if not overrides:
        return sweep
    # Split beam-addressed overrides (energy_keV, spot/bunch fields) from
    # Sweep-level ones so both keep working through the single **overrides API.
    beam_over = {k: overrides.pop(k) for k in list(overrides) if k in _BEAM_OVERRIDE_KEYS}
    target_over = {k: overrides.pop(k) for k in list(overrides) if k in _TARGET_OVERRIDE_KEYS}
    if overrides:
        sweep = replace(sweep, **overrides)
    if beam_over.get("source") == "gpt_gdf" and not (
        {"beam_fwhm_mm", "transverse_fwhm_mm"} & beam_over.keys()
    ):
        # Clear inherited spot defaults, but let explicit isotropic aliases
        # reach BeamSpec so GDF validation rejects the conflicting distribution.
        beam_over.setdefault("transverse_fwhm_x_mm", None)
        beam_over.setdefault("transverse_fwhm_y_mm", None)
    if beam_over:
        sweep = replace(sweep, beam=beam_replace(sweep.beam, **beam_over))
    if target_over:
        assert sweep.target is not None
        sweep = replace(sweep, target=target_replace(sweep.target, **target_over))
    return sweep


def trajectory_sweep(
    material: str,
    *,
    tilts=PENETRATION_TILT_DEG,
    energies=(30, 50),
    thickness_ang: float | None = None,
    n_tilts: int | None = None,
    tilt_span: float | None = None,
    azim_deg: float = 0.0,
    groove_spacing_ang: float | None = None,
):
    """A small dedicated geometry sweep for the electron-penetration figures: a
    handful of polar tilts at a configurable azimuth (``azim_deg``, normal
    incidence by default), two beam energies (transport only, so the energy
    grids are irrelevant -- kept for build_cases). ``n_tilts`` panels span from
    normal incidence to ``tilt_span`` when supplied; otherwise the sparse
    default :data:`PENETRATION_TILT_DEG` set is used.

    Always uses ONE thickness: ``thickness_ang`` when explicitly supplied,
    otherwise the geometric midpoint of the material's thickness array if it is a
    sweep (e.g. HOPG), or the scalar itself. This avoids inheriting a 40-element
    thickness loop that would (a) make penetration_survival_chart silently pick
    the thinnest slab and (b) make trajectory_chart plot nearly-invisible
    grazing tracks.

    Carries the material's ``substrate``/``stack`` through (when present) so a
    film-on-substrate material (e.g. mos2 on sapphire) gets its ``abs_layers``
    stack here too -- without this the penetration figures silently transported
    electrons through the free-standing film only, never reaching the
    substrate, even though the spectrum runner always sees the full stack."""
    spec = _material_spec(material)
    scan = spec.scan
    if thickness_ang is None:
        thick_arr = np.atleast_1d(np.asarray(scan.thickness_ang, dtype=float))
        thick = float(thick_arr[len(thick_arr) // 2])
    else:
        thick = float(thickness_ang)
    stack = spec.stack or None
    substrate = spec.substrate if not stack else None
    # Blazed sawtooth entrance-face grooves (docs/superpowers/plans/
    # 2026-07-23-blazed-groove-geometry.md): forwarded straight to Sweep, which
    # validates the restricted geometry (tilt_azim_deg == 180, 0 < tilt < 90,
    # theta_obs = 90, no substrate/stack). None (the default) leaves the sweep
    # ungrooved, bit-for-bit as before.
    if n_tilts is not None or tilt_span is not None:
        count = 9 if n_tilts is None else int(n_tilts)
        span = 80.0 if tilt_span is None else float(tilt_span)
        tilt_values = np.linspace(0.0, span, count, endpoint=True)
    else:
        tilt_values = tuple(float(t) for t in tilts)
    return Sweep(
        material=spec.crystal_key,  # named stacks: the film
        beam=BeamSpec(energy_keV=list(energies)),
        energy_bins=EnergyBins(
            cxr=scan.E_grid_line,
            cxr_by_energy=scan.E_grid_line_by_energy,
            brem=declared_brem(scan),
        ),
        brem_band=True,
        target=target_from_flat(
            spec.crystal_key,
            thickness_ang=thick,
            tilt_deg=tilt_values,
            tilt_azim_deg=float(azim_deg),
            # transport-only study; normal incidence (tilt=0) is its baseline, so
            # it opts out of the emission-sweep tilt=0 ban (issue_notes.md #1).
            allow_normal_incidence=True,
            stack=stack,
            substrate=substrate,
            groove_spacing_ang=groove_spacing_ang,
            # Finite 5x5 mm footprint for grooved and ungrooved alike (the groove
            # escape treats the slab as laterally periodic and only the launch
            # stage sees the footprint -- see montecarlo.spectrum.mc_cxr_spectrum), so
            # the penetration figures record the same electron hit/miss as the
            # sweep.
            crystal_width_mm=5.0,
            crystal_height_mm=5.0,
        ),
    )


# Below this fraction of the incident electron population is still exiting
# the far face, a thicker slab in the same (material, beam energy) sweep is
# statistically indistinguishable from "the beam is dead" -- see
# gate_cases_by_penetration.
PENETRATION_SURVIVAL_FLOOR = 0.05
PENETRATION_WATCHDOG_NE = 500  # electrons per pre-run transmission check


def gate_cases_by_penetration(
    cases,
    *,
    floor: float = PENETRATION_SURVIVAL_FLOOR,
    Ne: int = PENETRATION_WATCHDOG_NE,
    seed: int = 0,
):
    """Drop thickness values a beam energy has already died in, before the
    (expensive) spectral Monte Carlo ever runs them.

    For each beam energy present in ``cases``, walks that energy's distinct
    ``thickness_ang`` values ascending and runs one direct-CPU transmission
    check per thickness with :func:`pyrite.montecarlo.transport._simulate_trajectories`
    -- the SAME prebuilt penetration-depth transport behind
    :func:`pyrite.plots.plot_penetration_survival` -- at normal incidence
    (``beam_dir`` left at its ``simulate_trajectories`` default, +z), using
    the (energy, thickness) group's normal-incidence case for
    composition/stack, and ``Ne`` electrons. The transmitted fraction
    (``n_transmitted / Ne``) is a direct Monte-Carlo estimate of the
    fraction of the original beam still exiting the far face of that
    thickness of crystal -- the average remaining electron population at
    the end of that slab.

    Normal incidence is the reference geometry because it MAXIMIZES
    transmission at fixed nominal thickness: any nonzero tilt lengthens the
    in-material path length needed to reach a given depth below the entry
    surface by ~1/cos(tilt), so the beam sees more scattering and stopping
    power per unit depth at any tilt > 0 than at normal incidence. If the
    beam is already dead at normal incidence for a given thickness, it is
    at least as dead at every larger tilt in the sweep -- so checking only
    tilt=0 is a safe, cheap proxy for the whole tilt grid (one trajectory
    MC per (energy, thickness) instead of one per (energy, thickness, tilt,
    azimuth)).

    The first thickness whose transmitted fraction drops below ``floor`` is
    KEPT (so the "beam is basically dead" case is still represented in the
    checkpoint) but every LARGER thickness for that same energy is dropped
    WITHOUT running the check -- transmission is monotonically
    non-increasing with thickness at fixed energy, so a thicker slab can
    only be equally or more dead.

    Returns ``(kept_cases, dropped_cases)``, both preserving the input's
    relative order. ``dropped_cases`` is empty when no beam energy's
    transmitted fraction crosses ``floor`` anywhere in the sweep's
    thickness grid.
    """
    reference_case: dict[tuple[float, float], dict] = {}
    thicknesses_by_energy: dict[float, set] = {}
    for case in cases:
        energy = case["E0_keV"]
        thickness = case["thickness_ang"]
        thicknesses_by_energy.setdefault(energy, set()).add(thickness)
        key = (energy, thickness)
        current = reference_case.get(key)
        if current is None or abs(case["tilt_deg"]) < abs(current["tilt_deg"]):
            reference_case[key] = case

    cutoff_by_energy: dict[float, float | None] = {}
    for energy, thicknesses in thicknesses_by_energy.items():
        cutoff = None
        for thickness in sorted(thicknesses):
            ref = reference_case[(energy, thickness)]
            abs_layers = ref.get("abs_layers")
            total_thickness = float(abs_layers[-1][1]) if abs_layers is not None else thickness
            segs = retry_step_budget(
                simulate_trajectories,
                energy,
                Ne,
                total_thickness,
                composition=ref["composition"],
                layers=abs_layers,
                seed=seed,
                # An explicit screening proxy, not a fallback from coupled physics.
                radiative_model="uncoupled",
                **_case_elastic_kwargs(ref),
            )
            fraction = float(segs["n_transmitted"]) / Ne
            if fraction < floor:
                cutoff = thickness
                break
        cutoff_by_energy[energy] = cutoff

    kept, dropped = [], []
    for case in cases:
        cutoff = cutoff_by_energy.get(case["E0_keV"])
        if cutoff is not None and case["thickness_ang"] > cutoff:
            dropped.append(case)
        else:
            kept.append(case)
    return kept, dropped


def format_penetration_watchdog_summary(
    dropped,
    *,
    floor: float = PENETRATION_SURVIVAL_FLOOR,
    material: str | None = None,
) -> str | None:
    """Format the ``gate_cases_by_penetration`` drop summary printed by both
    ``pyrite.runs.scan`` (CLI) and ``src/pyrite/apps/scan_app.py`` (interactive) --
    shared here so the two call sites can't drift on how they compute
    ``dead_energies`` from ``dropped``.

    Returns ``None`` when ``dropped`` is empty (nothing to report). When
    ``material`` is given, prefixes the message with ``"{material}: "`` and
    appends the floor-percentage explanation -- the CLI shape, where the
    material isn't otherwise obvious from context. When ``material`` is
    ``None``, omits both -- the notebook shape, where the material is
    already visible in the UI.
    """
    if not dropped:
        return None
    dead_energies = sorted({c["E0_keV"] for c in dropped})
    energies_str = ", ".join(f"{e:g} keV" for e in dead_energies)
    if material is not None:
        return (
            f"{material}: penetration watchdog dropped {len(dropped)} case(s) "
            f"at {len(dead_energies)} beam energy(ies) "
            f"({energies_str}) -- "
            f"electron population already below {100 * floor:g}% "
            f"before those thicknesses"
        )
    return (
        f"penetration watchdog dropped {len(dropped)} case(s) at "
        f"{len(dead_energies)} beam energy(ies) "
        f"({energies_str})"
    )
