"""
results.store
==============

The ``results`` post-processing store: ``{config_name: {E0_keV: record}}``,
each record produced by :func:`store_result` from one finished MC case
(spectrum, brem, detector FWHM, unit scale, and the originating ``case``).
Also holds :class:`Settings`, the analysis/detector/unit knobs threaded
through post-processing and plots, and :func:`detected_background`, the
DETECTED-units bremsstrahlung curve built from those knobs.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from .._absorption_pruning import AbsorptionPruning
from .._cone_splitting import ConeSplitting
from .._mixed_elastic_policy import validate_transport_mode
from .._numerics import (
    CHANNELING_KEYS,
    HISTORICAL_SELECTOR_OMISSIONS,
    PHYSICS_FIELDS,
    Physics,
    _emission_selection,
    default_inelastic_cutoff,
    default_radiative_cutoff,
    default_straggling,
    validate_atomic_electron_deflection,
    validate_bremsstrahlung_model,
    validate_elastic_model,
    validate_inelastic_numerics,
    validate_pair_production_numerics,
    validate_radiative_numerics,
    validate_shell_ionization_model,
    validate_transition_physics,
)
from .._off_settings import NONE, STORED_OFF, off_value
from .._precision import Precision
from .._spectral_components import LINE_COMPONENT_KEYS, cxr_spectrum
from ..detectors import Detector, LegacyEDS
from ..montecarlo import (
    aperture_fwhm_eV,
    beta_from_keV,
    eds_fwhm_eV,
    load_external_brem,
    mosaic_fwhm_eV,
    mosaic_psi_rad,
)
from ..quantum._channeling import channeling_from_fields, validate_channeling_run

EmissionMode = Literal["incoherent", "coherent", "both"]
PER_NA = 6.2415e9  # electrons/s at 1 nA
DEFAULT_BUNCH_CHARGE_PC = 1.0
DEFAULT_REP_RATE_HZ = 5000.0
DEFAULT_BEAM_CURRENT_NA = DEFAULT_BUNCH_CHARGE_PC * DEFAULT_REP_RATE_HZ / 1000.0


def _pulse_current_na(case: Mapping[str, Any]) -> float:
    charge_pc = float(case.get("bunch_charge_pc", DEFAULT_BUNCH_CHARGE_PC))
    rep_rate_hz = float(case.get("rep_rate_hz", DEFAULT_REP_RATE_HZ))
    return charge_pc * rep_rate_hz / 1000.0


def beam_current_na(record_or_case: Mapping[str, Any] | None, settings=None) -> float:
    """Average source current [nA] for a result record or case.

    New cases carry pulsed-source parameters, for which ``1 pC * 1 kHz =
    1 nA`` and therefore ``I[nA] = Q[pC] * f[kHz]``. Records made before
    pulsed-beam support lack ``source_current_na``; retain their explicit
    Settings value as the compatibility fallback. New records stamp current
    outside ``case`` so default case identity remains legacy-compatible.

    Validation: beam-phase-space-metrics
    """
    if record_or_case is not None:
        if "source_current_na" in record_or_case:
            return float(record_or_case["source_current_na"])
        if "case" in record_or_case:
            case = record_or_case["case"]
            if isinstance(case, Mapping) and ("bunch_charge_pc" in case or "rep_rate_hz" in case):
                return _pulse_current_na(cast(Mapping[str, Any], case))
        else:
            return _pulse_current_na(record_or_case)
    if settings is not None:
        return float(settings.beam_current_na)
    return DEFAULT_BEAM_CURRENT_NA


@dataclass
class Settings:
    """Analysis / detector / unit knobs shared by post-processing and plots.

    ``beam_current_na`` is a compatibility fallback for pre-pulse checkpoints.
    Cases carrying ``bunch_charge_pc`` / ``rep_rate_hz`` derive their current
    from those BeamSpec fields instead.

    Parameters
    ----------
    beam_current_na
        Fallback average current in nA for legacy checkpoints.
    apply_detector_qe
        Apply the historical polymer-window EDS efficiency during analysis.
    convolve_with_det
        Convolve read-time spectra with the stored detector FWHM.
    brem_source
        ``"mc"``, ``"external"``, or ``"none"`` background selection.
    cxr_source
        ``"mc"`` or ``"none"``: ``"none"`` skips CXR line scoring
        (reflection selection, line grid and line passes) at run time;
        characteristic fluorescence is scored on the continuum grid.
    allow_fallback
        ``False`` (default) refuses missing-data substitutions in campaign
        preflight and workers. ``True`` permits measured surrogate events;
        maps to ``pyrite run --allow-physics-fallback`` and separates cache
        admission from strict runs. It does not affect read-time analysis.
    n_electrons, n_electrons_brem
        Default line and continuum macro-electron counts.
    straggling
        Soft energy-loss straggling. ``None`` (default) resolves to ``True``
        for shell soft/hard and ``False`` for legacy ``"auto"``; continuous
        stopping requires an explicit bool.
    energy_model, max_dE_frac
        Flight integration rule and optional fractional-loss substep cap.
    inelastic_model, inelastic_cutoff_eV
        ``"shell-soft-hard"`` (default) with a 50 eV cutoff when omitted;
        requires midpoint integration, ungrooved geometry and covered layers.
        Choose ``"continuous"`` explicitly for unsupported scenes. ``"auto"``
        retains the legacy conditional selection with warned continuous fallback.
    secondary_threshold_eV
        Opt-in secondary transport threshold in eV (shell mode only).
    elastic_model
        ``"elsepa"`` (default) tabulated model, or the historical ``"mott"``.
    bremsstrahlung_model
        ``"bremslib"`` (default; tables required), ``"eedl"``, or legacy
        ``"auto"`` continuum source.
    radiative_model, radiative_cutoff_eV
        ``"bremslib-soft-hard"`` (default) with a 1000 eV hard-photon cutoff
        when omitted; requires BremsLib, midpoint integration and an ungrooved
        target. Choose ``"uncoupled"`` (collision-only transport, post-hoc
        continuum scoring) explicitly for unsupported scenes. ``"auto"``
        retains the legacy conditional coupling.
    pair_production_model
        Opt-in ``"penelope-2024"`` pair conversion of coupled hard photons
        (requires the secondary threshold and coupling).
    positron_transport
        Opt-in transport of the pair positrons (#276; requires pair conversion).
    atomic_electron_deflection
        ``"kawrakow"`` (default) atomic-electron angular deflection as a
        ``Z(Z + xi)`` elastic-rate correction, or ``"none"``.
    transport_mode, mixed_c1, mixed_c2, mixed_max_step_um
        Opt-in mixed elastic transport and its parameters (#894); see
        :class:`~pyrite.Physics`.
    channeling_model, channeling_plane
        Opt-in channeling zone and its Miller indices; defaults to off. These
        flat fields are the stored lowering of :class:`~pyrite.quantum.Channeling`.
    channeling_admission
        ``"admitted"`` (default) or the ``"accept-inaccurate"`` opt-in for
        channeling cases outside the admission tables (#1105).
    transition_radiation
        Opt-in ``"history"`` or ``"bunch"`` transition-radiation component
        (#103); defaults to ``"off"``.
    shell_ionization_model
        ``"eedl"`` (default) or the opt-in ``"bote-salvat"`` characteristic
        primary-vacancy cross sections (#92).
    channeling_basis_size, channeling_bloch_cells, channeling_dz_ang, channeling_zone_max_ang
        Zone basis, Bloch grid, depth step and optional length cap, as in
        :class:`~pyrite.quantum.ChannelingNumerics` (``step_ang`` is stored
        as ``channeling_dz_ang``).
    emission
        ``"incoherent"``, ``"coherent"``, or ``"both"`` line policy.
    temporal_profile
        Also compute the line temporal intensity profile ``I(t)`` (#292).
    math
        Floating-point math mode, ``"fast"`` or ``"reproducible"`` (#1468);
        ``None`` resolves ``PYRITE_MATH``, then the ``numerics.math`` config
        key, then ``"reproducible"``. ``"fast"`` joins dataset identity.
    cone_split
        Opt-in experimental detector-cone splitting
        (:class:`~pyrite._cone_splitting.ConeSplitting`, #379); ``None`` is
        analog transport and adds nothing to dataset identity.
    absorption_pruning
        Opt-in experimental final-continuum absorption pruning
        (:class:`~pyrite._absorption_pruning.AbsorptionPruning`, #1568);
        ``None`` is analog scoring and adds nothing to dataset identity.
    """

    beam_current_na: float = DEFAULT_BEAM_CURRENT_NA
    # Legacy EDS/SDD polymer-window QE. The detector is now the Timepix3 quad or
    # the Eagle XO (each carries its OWN QE in its forward model), so this is OFF
    # by default -- the response-free spectra then represent what leaves the
    # sample, not silently filtered by an unused SDD window. Leave False unless
    # you specifically want the old polymer-window SDD lens.
    apply_detector_qe: bool = False
    convolve_with_det: bool = False  # Gaussian EDS-resolution convolution
    brem_source: str = "mc"  # "mc" | "external" | "none"
    cxr_source: str = "mc"  # "mc" | "none"
    n_electrons: int = 450  # transport electrons for the lines
    n_electrons_brem: int = 100  # transport electrons for the background
    straggling: bool | None = None  # None: on for shell soft/hard, off for legacy auto
    energy_model: Literal["frozen", "midpoint"] = "midpoint"
    max_dE_frac: float = 0.0
    inelastic_model: Literal["auto", "continuous", "shell-soft-hard"] = "shell-soft-hard"
    inelastic_cutoff_eV: float | None = None
    secondary_threshold_eV: float | None = None
    elastic_model: Literal["mott", "elsepa"] = "elsepa"
    bremsstrahlung_model: Literal["auto", "eedl", "bremslib"] = "bremslib"
    radiative_model: Literal["auto", "uncoupled", "bremslib-soft-hard"] = "bremslib-soft-hard"
    radiative_cutoff_eV: float | None = None
    pair_production_model: Literal["penelope-2024"] | None = None
    positron_transport: bool = False
    atomic_electron_deflection: Literal["kawrakow", "none"] = "kawrakow"
    transport_mode: Literal["single-scattering", "mixed"] = "single-scattering"
    mixed_c1: float | None = None
    mixed_c2: float | None = None
    mixed_max_step_um: float | None = None
    channeling_model: Literal["off", "planar", "axial"] = "off"
    channeling_plane: tuple[int, int, int] | None = None
    channeling_axial: dict[str, object] | None = None
    channeling_basis_size: int = 16
    channeling_bloch_cells: int = 16
    channeling_dz_ang: float = 250.0
    channeling_zone_max_ang: float | None = None
    channeling_admission: Literal["admitted", "accept-inaccurate"] = "admitted"
    transition_radiation: Literal["off", "history", "bunch", "two-beam"] = "off"
    transition_lattice_origin_ang: tuple[float, float, float] | None = None
    shell_ionization_model: Literal["eedl", "bote-salvat"] = "eedl"
    # Emission policy (tri-state). "incoherent" (default) is the incoherent line
    # spectrum, bit-for-bit; "coherent" is the phased segment sum in mc_cxr_spectrum;
    # "both" runs one transport and stores both spectra. Run-affecting, so
    # dataset_identity joins it into the hash ONLY when it diverges from
    # "incoherent" (divergence-only rule); an incoherent run's parameter_sha256
    # -- and its checkpoint stem -- stays unchanged.
    emission: EmissionMode = "incoherent"
    # Opt-in line I(t) (#292). Divergence-only in dataset_identity, like emission.
    temporal_profile: bool = False
    cone_split: ConeSplitting | None = None
    absorption_pruning: AbsorptionPruning | None = None
    precision: Precision | None = None
    allow_fallback: bool = False
    # Floating-point math mode (#1468); None resolves PYRITE_MATH, then the
    # numerics.math config key, then "reproducible". Joins dataset identity
    # only as "fast" (divergence-only), so reproducible stems never move.
    math: Literal["fast", "reproducible"] | None = None

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Keep omitted historical model selectors on their original auto policies."""
        self.__dict__.update(
            {
                **HISTORICAL_SELECTOR_OMISSIONS,
                "cone_split": None,
                "absorption_pruning": None,
                **state,
            }
        )

    def __post_init__(self) -> None:
        # The stored record keeps "off" for these selectors (#1242), so a public
        # "none" lowers to the historical bytes and identities do not move.
        for name in ("transition_radiation", "channeling_model"):
            if getattr(self, name) == NONE:
                setattr(self, name, STORED_OFF)
        self.inelastic_cutoff_eV = default_inelastic_cutoff(
            self.inelastic_model, self.inelastic_cutoff_eV
        )
        self.radiative_cutoff_eV = default_radiative_cutoff(
            self.radiative_model, self.radiative_cutoff_eV
        )
        if not isinstance(self.allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if self.math is not None:
            from .._math_mode import validate_math_mode

            validate_math_mode(self.math)
        for name, kind in (
            ("precision", Precision),
            ("cone_split", ConeSplitting),
            ("absorption_pruning", AbsorptionPruning),
        ):
            if not isinstance(getattr(self, name), (kind, type(None))):
                raise TypeError(f"{name} must be a {kind.__name__} or None")
        if not isinstance(self.temporal_profile, bool):
            raise TypeError("temporal_profile must be a bool")
        self.straggling = default_straggling(self.inelastic_model, self.straggling)
        if self.energy_model not in {"frozen", "midpoint"}:
            raise ValueError("energy_model must be 'frozen' or 'midpoint'")
        if not np.isfinite(self.max_dE_frac) or self.max_dE_frac < 0.0:
            raise ValueError("max_dE_frac must be finite and non-negative")
        if self.max_dE_frac > 0.0 and self.energy_model != "midpoint":
            raise ValueError("max_dE_frac > 0 requires energy_model='midpoint'")
        validate_inelastic_numerics(
            self.inelastic_model,
            self.inelastic_cutoff_eV,
            self.energy_model,
            self.secondary_threshold_eV,
        )
        validate_elastic_model(self.elastic_model)
        validate_bremsstrahlung_model(self.bremsstrahlung_model)
        validate_radiative_numerics(
            self.radiative_model,
            self.radiative_cutoff_eV,
            self.energy_model,
            self.straggling,
            self.bremsstrahlung_model,
        )
        validate_pair_production_numerics(
            self.pair_production_model,
            self.secondary_threshold_eV,
            self.radiative_model,
            self.bremsstrahlung_model,
            self.positron_transport,
        )
        validate_atomic_electron_deflection(self.atomic_electron_deflection)
        validate_transport_mode(
            self.transport_mode, self.mixed_c1, self.mixed_c2, self.mixed_max_step_um
        )
        validate_shell_ionization_model(self.shell_ionization_model)
        if self.transition_radiation != "off" or self.transition_lattice_origin_ang is not None:
            validate_transition_physics(
                Physics(
                    transition_radiation=off_value(
                        "transition_radiation", self.transition_radiation, stored=True
                    ),
                    transition_lattice_origin_ang=self.transition_lattice_origin_ang,
                ),
                self.energy_model,
            )
        channeling = channeling_from_fields({key: getattr(self, key) for key in CHANNELING_KEYS})
        if channeling is not None:
            self.channeling_plane = channeling.plane
            self.channeling_axial = None if channeling.axial is None else dict(channeling.axial)
            physics = Physics(
                # Photon observations are selected on Scene/Case, not analysis Settings.
                **{
                    key: getattr(self, key)
                    for key in PHYSICS_FIELDS
                    if key not in {"emission", "photon_transport", "transition_radiation"}
                },
                emission=_emission_selection(self.emission),
                transition_radiation=off_value(
                    "transition_radiation", self.transition_radiation, stored=True
                ),
            )
            validate_channeling_run(channeling, physics, self.energy_model)

    @property
    def coherent_emission(self) -> bool:
        """Derived: whether the emission policy runs the coherent kernel.

        Kept so existing transport-side readers (``build_cases``, ``blaze``,
        ``prune``, scan progress) stay unchanged while the tri-state
        ``emission`` field is the single source of truth."""
        return self.emission in {"coherent", "both"}


def cxr_fwhm_eV(case: dict, E_pk: float, mosaic_rad: float | None) -> float:
    """Combined EDS, aperture, and optional capped-mosaic line FWHM [eV]."""
    fwhm_sq = (
        eds_fwhm_eV(E_pk) ** 2
        + aperture_fwhm_eV(
            E_pk, beta_from_keV(case["E0_keV"]), case["theta_obs_rad"], case["dtheta_obs_rad"]
        )
        ** 2
    )
    if mosaic_rad:
        psi = mosaic_psi_rad(case, E_pk)
        if psi is not None:
            fwhm_sq += min(mosaic_fwhm_eV(E_pk, psi, mosaic_rad), E_pk) ** 2
    return float(np.sqrt(fwhm_sq))


# ---- results store -----------------------------------------------------------
#: Optional record keys of the line temporal intensity profile (#292).
TEMPORAL_RECORD_KEYS = (
    "temporal_t_fs",
    "temporal_intensity",
    "temporal_intensity_coherent",
)


def store_result(results, case, out):
    """Post-process one finished case into ``results[name][E0]`` (in place)."""
    if case.get("photon_transport") is not None or out.get("photon_aperture") is not None:
        from .aperture import aperture_from_record

        aperture_from_record({"case": case, "photon_aperture": out.get("photon_aperture")})

    from ..montecarlo.case import admit_axial_channeling

    admit_axial_channeling(case)
    name, E0 = case["name"], case["E0_keV"]
    E_grid = out["E_grid"]
    E_pk = E_grid[np.argmax(cxr_spectrum(out))]
    # crystal mosaicity (analytic): add the mosaic broadening in quadrature when the
    # run enabled it (case["mosaic_fwhm_rad"] from build_cases; None/absent -> skip,
    # an exact no-op so old checkpoints and mosaic=False runs are unchanged). The
    # linearization diverges as psi -> 90 deg, so cap the term at E_pk -- beyond
    # FWHM ~ E the line is washed out and the model is meaningless anyway.
    fwhm = cxr_fwhm_eV(case, E_pk, case.get("mosaic_fwhm_rad"))
    results.setdefault(name, {})[E0] = {
        "E_grid": E_grid,
        "spec": out["spec"],
        "brem": out["brem"],
        "E_grid_brem": out.get("E_grid_brem"),  # wide coarse grid (full range)
        "brem_wide": out.get("brem_wide"),  # bremsstrahlung out to the beam energy
        "E_pk": E_pk,
        "fwhm": fwhm,
        "eta": out["eta"],
        # finite-crystal footprint-hit fraction (NaN on pre-feature checkpoints
        # that never recorded it); surfaced as the "hit_frac" heatmap quantity.
        "hit_frac": out.get("hit_frac", float("nan")),
        "scale": case["domega_sr"] * PER_NA,  # (per e per sr) -> (per s per nA)
        # Stored outside ``case``: current is reporting metadata, while the
        # legacy-shaped case remains stable for checkpoint matching/identity.
        "source_current_na": _pulse_current_na(case),
        "case": case,
    }
    # Coherent-kernel companion spectrum, present only for an emission
    # "coherent"/"both" transport (runner attaches out["spec_coherent"] from the
    # SAME segments as ``spec``). Conditional so an incoherent record grows no
    # key at all -- every reader downstream (analyze.emission_menu, the Plotly
    # overlay, run.repair_cxr_spec) gates on its presence.
    if out.get("spec_coherent") is not None:
        results[name][E0]["spec_coherent"] = out["spec_coherent"]
    for key in LINE_COMPONENT_KEYS:
        if out.get(key) is not None:
            results[name][E0][key] = out[key]
    # Axial fibre run diagnostics: fate counts and source SEM (#994).
    if out.get("channeling_diagnostics") is not None:
        results[name][E0]["channeling_diagnostics"] = out["channeling_diagnostics"]
    # Opt-in line temporal intensity profile (#292); absent unless requested.
    if out.get("photon_aperture") is not None:
        results[name][E0]["photon_aperture"] = out["photon_aperture"]
    for key in TEMPORAL_RECORD_KEYS:
        if out.get(key) is not None:
            results[name][E0][key] = out[key]
    # Resolved automatic line grid and its truncation/statistics audit, so scan
    # checkpoints carry ``capped_at_ceiling`` / ``statistics_limited`` rather
    # than only log warnings (#192). Absent for fixed-grid cases.
    if out.get("line_grid_resolved") is not None:
        results[name][E0]["line_grid_resolved"] = out["line_grid_resolved"]
    if out.get("line_data_coverage") is not None:
        results[name][E0]["line_data_coverage"] = out["line_data_coverage"]
    if out.get("physics_fallbacks") is not None:
        results[name][E0]["physics_fallbacks"] = out["physics_fallbacks"]
    if out.get("adaptive_sampling") is not None:
        results[name][E0]["adaptive_sampling"] = out["adaptive_sampling"]
    if out.get("line_roulette") is not None:
        results[name][E0]["line_roulette"] = out["line_roulette"]
    if out.get("cone_split") is not None:
        results[name][E0]["cone_split"] = out["cone_split"]
    if out.get("absorption_pruning") is not None:
        results[name][E0]["absorption_pruning"] = out["absorption_pruning"]
    if out.get("reflection_selection") is not None:
        results[name][E0]["reflection_selection"] = out["reflection_selection"]
    if out.get("brem_lattice_share") is not None:
        results[name][E0]["brem_lattice_share"] = out["brem_lattice_share"]
    # Artifact-scored records name the trajectory file they replayed (#186).
    if out.get("source_trajectory") is not None:
        results[name][E0]["source_trajectory"] = out["source_trajectory"]


def detected_background(r, settings, convolve=None):
    """Bremsstrahlung background in DETECTED units (Phs/eV/s/nA) on r['E_grid'],
    honoring the brem source + QE flags in ``settings``. ``convolve`` overrides
    settings.convolve_with_det when given (True/False) -- lets a caller draw the
    response-free source and detector-convolved background side by side."""
    do_conv = getattr(settings, "convolve_with_det", False) if convolve is None else convolve
    E = r["E_grid"]
    if settings.brem_source == "none":
        return np.zeros_like(E)
    if settings.brem_source == "external":
        path = r["case"].get("brem_file")
        return load_external_brem(path, E) if path else np.zeros_like(E)
    detector = Detector(response=LegacyEDS(apply_qe=settings.apply_detector_qe, convolve=do_conv))
    return detector.score(E, r["brem"], fwhm_eV=r["fwhm"], scale=r["scale"])


def _detected_background_wide(r, settings, convolve=None):
    """Bremsstrahlung background in detected units on the widest available grid.

    Returns ``(E, brem)`` where ``brem`` is already scaled to Phs/eV/s/nA.
    Slimmed checkpoints without ``E_grid_brem``/``brem_wide`` fall back to the
    line grid used by :func:`detected_background`.
    """
    E_wide = r.get("E_grid_brem")
    brem_wide = r.get("brem_wide")
    if E_wide is None or brem_wide is None:
        E = np.asarray(r["E_grid"], dtype=float)
        return E, detected_background(r, settings, convolve=convolve)

    do_conv = getattr(settings, "convolve_with_det", False) if convolve is None else convolve
    E = np.asarray(E_wide, dtype=float)
    if settings.brem_source == "none":
        return E, np.zeros_like(E)
    if settings.brem_source == "external":
        path = r["case"].get("brem_file")
        b = load_external_brem(path, E) if path else np.zeros_like(E)
    else:
        b = np.asarray(brem_wide, dtype=float)
    detector = Detector(
        response=LegacyEDS(
            apply_qe=settings.apply_detector_qe and settings.brem_source != "external",
            convolve=do_conv,
        )
    )
    return E, detector.score(E, b, fwhm_eV=r["fwhm"], scale=r["scale"])
