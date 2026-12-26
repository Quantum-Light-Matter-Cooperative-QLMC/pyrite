"""Low-level typed calculation-numerics policy and profile validation."""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

from ._cherenkov_config import Cherenkov
from ._cxr_reflections import CxrReflections as CxrReflections
from ._cxr_reflections import MosaicRoute as MosaicRoute
from ._cxr_source import validate_cxr_source
from ._cxr_vocabulary import catalog_key
from ._math_mode import EXECUTION_KEYS as EXECUTION_KEYS
from ._math_mode import validate_optional_math_mode
from ._mixed_elastic_policy import MIXED_URBAN_REFUSAL, validate_transport_mode
from ._numerics_groups import KernelTuning, RadiationNumerics, TransportNumerics, VarianceReduction
from ._numerics_vocabulary import (  # noqa: F401 - historical vocabulary exports
    CHANNELING_KEYS,
    CHANNELING_PHYSICS_KEYS,
    CONVERGENCE_KEYS,
    PHYSICS_FIELDS,
    PHYSICS_KEYS,
    PROFILE_NUMERICS_KEYS,
    SAMPLING_KEYS,
    TRANSPORT_KEYS,
)
from ._off_settings import NONE, STORED_OFF, off_value
from ._pair_production_policy import PAIR_PRODUCTION_MODELS as PAIR_PRODUCTION_MODELS
from ._pair_production_policy import validate_pair_production_numerics
from ._photon_config import PhotonTransport
from ._sampling import AdaptiveSampling, FixedSampling, SamplingPolicy, _implicit_fixed_sampling
from ._units import _length_vector, _quantity_spelling, _scalar_quantity, normalize_unit
from ._util.deprecations import NUMERICS_FLAT_SECTIONS, warn_api
from ._util.spec_defaults import UNSET, _Unset

if TYPE_CHECKING:
    from pint import Quantity


EmissionMode = Literal["incoherent", "coherent"]
EmissionSelection = (
    EmissionMode
    | tuple[EmissionMode, ...]
    | list[EmissionMode]
    | set[EmissionMode]
    | frozenset[EmissionMode]
)
LegacyEmissionPolicy = Literal["incoherent", "coherent", "both"]


def _emission_selection(value: object) -> tuple[EmissionMode, ...]:
    """Normalize API selections or stable legacy policies to ordered modes."""
    if isinstance(value, str):
        if value == "both":
            return ("incoherent", "coherent")
        modes = (value,)
    elif isinstance(value, (tuple, list, set, frozenset)):
        modes = tuple(value)
    else:
        raise TypeError(
            "emission must be a mode string or a tuple, list, set, or frozenset of modes"
        )
    if not modes or any(
        not isinstance(mode, str) or mode not in {"incoherent", "coherent"} for mode in modes
    ):
        raise ValueError("emission must contain one or both of 'incoherent' and 'coherent'")
    return tuple(mode for mode in ("incoherent", "coherent") if mode in modes)


# v3 (#1200): selection line calls are sized from the tabulation length,
# not a fixed 512 reflections; only the float summation order moves.
# v4 (#1250): radiators with a lattice-share-corrected continuum stop on the shell net
# yield (lines less their continuum share) against the consistent total.
# v5 (#1243): automatic axes select on bin masses in the common ceiling band.
# v6 (#1281): select on the electron prefix ``elec_id < SELECTION_HISTORIES``.
# v8 (#1326): exact band-mass decision yield; a prefix-covered population is scored once.
# v9 (#1368): the prefix ends at a segment-row budget, capped at SELECTION_HISTORIES.
# v10 (#1774): the row budget includes cone-split descendants by original primary.
# v11 (#1260): automatic net-yield selection also checks the unsubtracted line tail.
CXR_REFLECTION_SELECTION_MODEL = "measured-shell-cutoff-v11"

#: Collision-loss schemes a run may select: legacy ``"auto"`` plus the
#: ``simulate_trajectories`` schemes of
#: ``montecarlo.transport.hard_inelastic.INELASTIC_MODELS`` (a test keeps the
#: two in step) without importing the transport package here. ``"auto"``
#: resolves per case to ``"shell-soft-hard"`` where the shell model covers
#: every layer and to ``"continuous"`` otherwise; a case records only the result.
INELASTIC_MODELS = ("auto", "continuous", "shell-soft-hard")
DEFAULT_INELASTIC_CUTOFF_EV = 50.0
#: Elastic models a case may select. ``"elsepa"`` (the default, issue #89)
#: samples resolved ELSEPA tables; ``"mott"`` is the historical model.
ELASTIC_MODELS = ("mott", "elsepa")
#: Continuum bremsstrahlung sources a run may select (issue #86): the packaged
#: EEDL evaluation, the released BremsLib tables (the default), or legacy
#: ``"auto"``, which requires BremsLib for every layer element unless a run
#: opts into fallback. A case records only the resolved choice.
BREMSSTRAHLUNG_MODELS = ("auto", "eedl", "bremslib")
#: Atomic-electron angular deflection (issue #317): ``"kawrakow"`` (the
#: default) folds it into the elastic rate as ``Z(Z + xi)``; ``"none"`` keeps
#: elastic-only deflection. Mirrors
#: ``montecarlo.transport.atomic_electrons.ATOMIC_ELECTRON_DEFLECTION_MODELS``
#: plus the ``"none"`` opt-out (a test keeps them in step).
ATOMIC_ELECTRON_DEFLECTION_MODELS = ("kawrakow", "none")
#: Characteristic primary-vacancy cross sections: EEDL (default) or the opt-in
#: Bote--Salvat K/L/M fit (#92). Kept in step with
#: ``montecarlo.spectrum.characteristic._IONIZATION_MODELS`` by a test.
SHELL_IONIZATION_MODELS = ("eedl", "bote-salvat")
#: ``"bremslib-soft-hard"`` (the default) couples radiative loss into transport;
#: unsupported scenes must select ``"uncoupled"``. Legacy ``"auto"`` couples
#: only where BremsLib resolves.
RADIATIVE_MODELS = ("auto", "uncoupled", "bremslib-soft-hard")
DEFAULT_RADIATIVE_CUTOFF_EV = 1000.0
#: Selector values an omitted field had before the explicit defaults (#642):
#: pickles minted before then keep their historical ``auto`` policies.
HISTORICAL_SELECTOR_OMISSIONS: dict[str, object] = {
    "inelastic_model": "auto",
    "inelastic_cutoff_eV": None,
    "bremsstrahlung_model": "auto",
    "radiative_model": "auto",
    "radiative_cutoff_eV": None,
    "straggling": False,
    "cxr_source": "mc",
}
#: Exact CUDA transport kernel precisions (#838). ``auto`` resolves through
#: ``montecarlo.transport.precision.resolve_transport_precision``.
TRANSPORT_PRECISIONS = ("auto", "fp64", "mixed")
#: Quantum channeling-zone selectors (ADR-0018, issue #506). ``"off"`` (the
#: default) leaves every case, identity and RNG stream unchanged; ``"planar"``
#: runs the planar density-matrix entrance zone with a one-way handoff.
CHANNELING_MODELS = ("off", "planar", "axial")
#: Transition-radiation component selectors (#103). ``"none"`` (the default;
#: pickles holding the removed ``"off"`` migrate on load, #1242) leaves every
#: case and identity unchanged; ``"history"`` sums each primary
#: history's boundary crossings coherently; ``"bunch"`` also keeps the
#: cross-history (CTR) terms with the physical bunch population.
TRANSITION_RADIATION_MODES = ("none", "history", "bunch", "two-beam")


#: Keyword-only ``Physics`` energy quantities and their numeric eV fields.
_PHYSICS_ENERGIES = {
    "inelastic_cutoff": "inelastic_cutoff_eV",
    "secondary_threshold": "secondary_threshold_eV",
    "radiative_cutoff": "radiative_cutoff_eV",
}


def _physics_energy_eV(name: str, value: object) -> float | None:
    if value is None:
        return None
    return _scalar_quantity(value, unit="eV", field=f"Physics.{name}", expected="energy")


def _lattice_origin_ang(value: object) -> tuple[float, ...] | None:
    if value is None:
        return None
    return _length_vector(value, field="Physics.transition_lattice_origin", size=3, unit="angstrom")


def _optional_quantity(value: object, unit: str) -> "Quantity | None":
    if value is None:
        return None
    from .units import Q_

    return Q_(np.array(value, dtype=float), unit)


#: Removed ``Physics`` channeling arguments (#1017) and their replacement.
_REMOVED_PHYSICS_ARGUMENTS = {
    name: f"pyrite.quantum.Channeling({key}=...) via simulate(..., channeling=...)"
    for name, key in (
        ("channeling_model", "model"),
        ("channeling_plane", "plane"),
        ("channeling_axial", "axial"),
        ("channeling_admission", "admission"),
    )
}


def _reject_removed_physics_arguments[T: type](cls: T) -> T:
    """Name the ``Channeling`` replacement for removed ``Physics`` arguments."""
    init = cls.__init__

    @wraps(init)
    def __init__(self, *args, **kwargs):
        for name, replacement in _REMOVED_PHYSICS_ARGUMENTS.items():
            if name in kwargs:
                raise TypeError(f"Physics({name}=...) was removed; use {replacement}")
        init(self, *args, **kwargs)

    cls.__init__ = __init__  # ty: ignore[invalid-assignment]
    return cls


@_reject_removed_physics_arguments
@dataclass(frozen=True, init=False)
class Physics:
    """Choose emission and particle-interaction models, independently of sampling.

    ``emission`` selects one or both of the incoherent and coherent CXR modes; ``brem_source``
    selects MC, external, or no continuum (the in-memory API has no external
    spectrum and returns zeros for the last two). Transport model defaults and
    cutoff units are identical to the profile schema: cutoffs are in eV.
    Integration compatibility is checked when combined with :class:`Numerics`.
    Channeling is not a Physics field: pass :class:`pyrite.quantum.Channeling`
    as ``simulate(..., channeling=...)`` (#1017).

    Parameters
    ----------
    emission
        A mode string (``"incoherent"`` or ``"coherent"``), or a nonempty
        tuple, list, set, or frozenset of modes. Stored as a deduplicated tuple
        in incoherent-then-coherent order. Coherent scoring also exposes its
        incoherent companion from the same transport. The input alias
        Use ``("incoherent", "coherent")`` to select both modes.
    brem_source
        ``"mc"``, ``"external"``, or ``None`` continuum policy. ``None``
        disables continuum scoring and is stored as ``"none"`` for case and
        checkpoint compatibility; the string ``"none"`` is also accepted.
    cxr_source
        ``"mc"`` (default) or ``None``/``"none"``: ``"none"`` opts out of
        characteristic-line scoring entirely (no reflection selection, line
        grid or line pass; ``Result.cxr`` is zero) for continuum-only studies,
        symmetric with ``brem_source``. Characteristic (atomic fluorescence)
        lines are still scored, on the continuum grid unless
        ``EnergyBins.cxr`` is explicit. See :mod:`pyrite._cxr_source`.
    straggling
        Stochastic soft energy-loss straggling. ``None`` (default) selects the
        model default: on (restricted soft-loss fluctuations) for
        ``inelastic_model="shell-soft-hard"`` and off for legacy ``"auto"``.
        ``inelastic_model="continuous"`` requires an explicit ``True`` (Urban
        fluctuations around the continuous loss) or ``False`` (deterministic
        loss). ``False`` keeps the soft loss deterministic; shell hard events
        still fluctuate.
    inelastic_model, inelastic_cutoff_eV
        ``"shell-soft-hard"`` (default) uses explicit hard inelastic collisions
        with a 50 eV cutoff when omitted. Requires shell data for every layer,
        ungrooved geometry and ``energy_model="midpoint"``. Unsupported scenes
        must select ``"continuous"`` explicitly (no cutoff). ``"auto"`` retains
        the legacy conditional selection with warned continuous fallback.
    secondary_threshold_eV
        Opt-in transport of hard-collision secondaries (shell-soft-hard only):
        one threshold in eV is both production cut and secondary tracking
        cutoff. ``None`` (default) transports no secondaries.
    elastic_model
        ``"elsepa"`` (default) samples full ELSEPA differential cross
        sections from the released tables (``pyrite tables fetch elsepa``);
        ``"mott"`` keeps the historical screened-Rutherford angles calibrated
        to NIST Mott transport cross sections.
    transport_mode, mixed_c1, mixed_c2, mixed_max_step_um
        ``"single-scattering"`` (default) simulates every elastic event.
        ``"mixed"`` aggregates small-angle events into a random hinge, which
        requires ``elastic_model="elsepa"`` and ``energy_model="midpoint"`` and
        is refused for coherent emission, temporal profiles, transition
        radiation, channeling, photon transport, grooved targets and Urban
        straggling (``straggling=True`` with continuous stopping). Its step cap
        sets the CXR finite-time line width (#990), so every route that scores
        CXR lines (``pyrite.simulate`` and sweeps) refuses it; mixed transport
        is available through ``simulate_trajectories``. ``mixed_c1``
        (default 0.05) bounds the mean soft deflection per hard step,
        ``mixed_c2`` (default 0.05) the mean fractional soft loss per step, and
        ``mixed_max_step_um`` adds an absolute step limit; the parameters apply
        only under ``"mixed"``.
    bremsstrahlung_model
        ``"bremslib"`` (default) uses the released BremsLib tables with their
        angular model (``pyrite tables fetch bremslib``) and requires them for
        every layer element. ``"eedl"`` selects the fetched EEDL continuum with
        an isotropic photon angle (pair it with ``radiative_model="uncoupled"``).
        Legacy ``"auto"`` resolves to BremsLib and keeps its historical meaning.
    radiative_model, radiative_cutoff_eV
        ``"bremslib-soft-hard"`` (default) removes radiative loss during
        transport: soft BremsLib loss below the photon cutoff ``k_c`` in eV
        and sampled hard photons above it; an omitted ``k_c`` is 1000 eV.
        Coupling requires BremsLib and ``energy_model="midpoint"``. Grooved
        targets use exact CPU transport with continuous inelastic stopping.
        ``k_c`` must not exceed the electron cutoffs.
        Unsupported scenes (EEDL continuum, frozen integration) must
        select ``"uncoupled"`` explicitly, which scores the continuum from
        collision-only electron tracks without radiative energy-loss feedback.
        Legacy ``"auto"`` keeps its conditional coupling.
    pair_production_model
        Opt-in pair conversion of coupled hard photons above ``2 m_e c^2``
        (``"penelope-2024"``); requires ``secondary_threshold_eV`` and coupled
        radiative transport, and applies only to cases that resolve to it.
        Positrons are recorded, not transported, unless
        ``positron_transport``. ``None`` or ``"none"`` (default) converts
        nothing; ``secondary_threshold_eV`` likewise takes ``"none"`` for no
        secondary transport (#1242).
    positron_transport
        Opt-in transport of pair positrons above the secondary threshold
        (issue #276; Bhabha, positron SBETHE/ELSEPA, ``F_p``-scaled BremsLib);
        requires ``pair_production_model``. Positrons annihilate in flight and
        at rest (#295). ``False`` (default) records them only.
    atomic_electron_deflection
        ``"kawrakow"`` (default) adds angular deflection by atomic electrons
        to the elastic rate, ``Z^2 -> Z(Z + xi)``: ``xi = 1`` under continuous
        stopping, and the Moller share above ``W_c`` removed under shell
        soft/hard transport. A deprecated-``"mott"`` case that resolves to
        shell soft/hard keeps elastic-only deflection, with a warning.
        ``"none"`` reproduces elastic-only transport bit for bit.
    transition_radiation
        ``"none"`` (default), ``"history"`` or
        ``"bunch"``: score planar-stack
        transition radiation from the transported boundary crossings as the
        separate ``spec_transition`` component (#103), per history or with
        coherent bunch (CTR) terms. Requires ``energy_model="midpoint"``;
        excludes :class:`~pyrite.quantum.Channeling`.
        ``"two-beam"`` opts into experimental transported-history Maxwell
        PXR/DTR/CBS scoring (CPU, isolated reflections in one perfect crystal layer).
        It replaces the line scorer and retains signed TR/line interference.
        In eligible cases the central-ray mixing and extinction
        tests also select this solver automatically for ``"none"`` and ``"history"``.
        Overlap or unknown isolation for multiple rows falls back to kinematic
        lines and the requested planar TR policy, using history TR for explicit
        ``"two-beam"`` requests.
    transition_lattice_origin_ang
        Lattice origin relative to the entrance face, in Å, for ``"two-beam"``;
        omitted means (0, 0, 0). It changes the surface-termination phase.
    shell_ionization_model
        ``"eedl"`` (default) characteristic primary-vacancy cross sections, or
        the opt-in ``"bote-salvat"`` K/L/M fit (#92; ``pyrite tables fetch
        bote-salvat``), which keeps EEDL for higher shells and the EADL cascade.
    inelastic_cutoff, secondary_threshold, radiative_cutoff
        Keyword-only real scalar Pint energy quantities (finite, positive) or
        ``None``, each mutually exclusive with its ``*_eV`` field. Read-back
        returns a fresh quantity in eV or ``None``; replace with
        :meth:`with_inelastic_cutoff` and siblings.
    transition_lattice_origin
        Keyword-only three-component Pint length quantity or ``None``, mutually
        exclusive with ``transition_lattice_origin_ang``; reads back in Å.

    cherenkov
        Experimental :class:`~pyrite.config.Cherenkov` finite disk measurement.
        Disabled by default. Requires uncoupled transport and no separate TR or CXR.
    photon_transport
        ``None`` (default) leaves straight-ray spectra and identities unchanged.
        A :class:`~pyrite.PhotonTransport` adds a separate ordinary-hit aperture
        tally to ``Result.aperture``. This experimental CPU reference requires
        an ideal unpixelated physical detector and supports one selected source.
        Directional spectra remain per steradian; aperture counts are not added
        to them. Full-track validation and pixel response remain open.

    Validation: cherenkov-tr-component-accounting
    Validation: bote-salvat-ionization-backend
    """

    emission: EmissionSelection = "incoherent"
    brem_source: Literal["mc", "external", "none"] | None = "mc"
    straggling: bool | None = None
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
    transition_radiation: Literal["none", "history", "bunch", "two-beam"] = "none"
    transition_lattice_origin_ang: tuple[float, float, float] | None = None
    shell_ionization_model: Literal["eedl", "bote-salvat"] = "eedl"
    photon_transport: PhotonTransport | None = None
    transport_mode: Literal["single-scattering", "mixed"] = "single-scattering"
    mixed_c1: float | None = None
    mixed_c2: float | None = None
    mixed_max_step_um: float | None = None
    cxr_source: Literal["mc", "none"] | None = "mc"
    cherenkov: Cherenkov | None = None

    def __init__(
        self,
        emission: EmissionSelection = "incoherent",
        brem_source: Literal["mc", "external", "none"] | None = "mc",
        straggling: bool | None = None,
        inelastic_model: Literal["auto", "continuous", "shell-soft-hard"] = "shell-soft-hard",
        inelastic_cutoff_eV: float | _Unset | None = UNSET,
        secondary_threshold_eV: float | _Unset | None = UNSET,
        elastic_model: Literal["mott", "elsepa"] = "elsepa",
        bremsstrahlung_model: Literal["auto", "eedl", "bremslib"] = "bremslib",
        radiative_model: Literal["auto", "uncoupled", "bremslib-soft-hard"] = "bremslib-soft-hard",
        radiative_cutoff_eV: float | _Unset | None = UNSET,
        pair_production_model: Literal["penelope-2024"] | None = None,
        positron_transport: bool = False,
        atomic_electron_deflection: Literal["kawrakow", "none"] = "kawrakow",
        transition_radiation: Literal["none", "history", "bunch", "two-beam"] = "none",
        transition_lattice_origin_ang: tuple[float, float, float] | _Unset | None = UNSET,
        shell_ionization_model: Literal["eedl", "bote-salvat"] = "eedl",
        photon_transport: PhotonTransport | None = None,
        transport_mode: Literal["single-scattering", "mixed"] = "single-scattering",
        mixed_c1: float | None = None,
        mixed_c2: float | None = None,
        mixed_max_step_um: float | None = None,
        cxr_source: Literal["mc", "none"] | None = "mc",
        *,
        cherenkov: Cherenkov | None = None,
        inelastic_cutoff: object = UNSET,
        secondary_threshold: object = UNSET,
        radiative_cutoff: object = UNSET,
        transition_lattice_origin: object = UNSET,
    ) -> None:
        values = dict(locals())
        semantic = {
            name: values.pop(name) for name in (*_PHYSICS_ENERGIES, "transition_lattice_origin")
        }
        del values["self"]
        for name in ("secondary_threshold_eV", "pair_production_model", "transition_radiation"):
            values[name] = off_value(name, values[name])
        quantity_defaults = {
            "inelastic_cutoff_eV": default_inelastic_cutoff(inelastic_model, None),
            "radiative_cutoff_eV": default_radiative_cutoff(radiative_model, None),
        }
        for name, numeric in (
            *_PHYSICS_ENERGIES.items(),
            ("transition_lattice_origin", "transition_lattice_origin_ang"),
        ):
            convert = (
                _lattice_origin_ang
                if name == "transition_lattice_origin"
                else lambda q, name=name: _physics_energy_eV(name, q)
            )
            resolved = _quantity_spelling(
                "Physics", numeric, values[numeric], name, semantic[name], convert
            )
            values[numeric] = quantity_defaults.get(numeric) if resolved is UNSET else resolved
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore historical selector omissions independently of constructor defaults."""
        restored = {**HISTORICAL_SELECTOR_OMISSIONS, **state}
        if restored.get("transition_radiation") == STORED_OFF:  # pickles before #1242
            restored["transition_radiation"] = NONE
        for name in CHANNELING_KEYS:  # removed fields (#1017); cases keep the record
            restored.pop(name, None)
        for name, value in restored.items():
            object.__setattr__(self, name, value)

    @property
    def inelastic_cutoff(self) -> "Quantity | None":
        """Hard inelastic energy-loss cutoff ``W_c`` as a fresh eV quantity."""
        return _optional_quantity(self.inelastic_cutoff_eV, "eV")

    @property
    def secondary_threshold(self) -> "Quantity | None":
        """Secondary production and tracking threshold as a fresh eV quantity."""
        return _optional_quantity(self.secondary_threshold_eV, "eV")

    @property
    def radiative_cutoff(self) -> "Quantity | None":
        """Soft/hard radiative photon cutoff ``k_c`` as a fresh eV quantity."""
        return _optional_quantity(self.radiative_cutoff_eV, "eV")

    @property
    def transition_lattice_origin(self) -> "Quantity | None":
        """Two-beam lattice origin as a fresh three-component Å quantity."""
        return _optional_quantity(self.transition_lattice_origin_ang, "angstrom")

    def with_inelastic_cutoff(self, value: object) -> Self:
        """Return physics with a validated ``W_c`` quantity, or ``None`` to clear it."""
        return replace(self, inelastic_cutoff_eV=_physics_energy_eV("inelastic_cutoff", value))

    def with_secondary_threshold(self, value: object) -> Self:
        """Return physics with a validated secondary threshold quantity or ``None``."""
        return replace(
            self, secondary_threshold_eV=_physics_energy_eV("secondary_threshold", value)
        )

    def with_radiative_cutoff(self, value: object) -> Self:
        """Return physics with a validated ``k_c`` quantity, or ``None`` to clear it."""
        return replace(self, radiative_cutoff_eV=_physics_energy_eV("radiative_cutoff", value))

    def with_transition_lattice_origin(self, value: object) -> Self:
        """Return physics with a validated lattice-origin quantity or ``None``."""
        return replace(self, transition_lattice_origin_ang=_lattice_origin_ang(value))

    def __post_init__(self) -> None:
        for name in ("inelastic_cutoff_eV", "secondary_threshold_eV", "radiative_cutoff_eV"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    normalize_unit(
                        value,
                        "eV",
                        field=f"Physics.{name}",
                        expected="energy",
                    ),
                )
        if self.emission == "both":
            raise ValueError(
                'emission="both" was removed in 0.15.0; use emission=("incoherent", "coherent")'
            )
        object.__setattr__(self, "emission", _emission_selection(self.emission))
        if self.transition_lattice_origin_ang is not None:
            object.__setattr__(
                self,
                "transition_lattice_origin_ang",
                tuple(
                    normalize_unit(
                        self.transition_lattice_origin_ang,
                        "angstrom",
                        field="Physics.transition_lattice_origin_ang",
                        expected="length",
                    )
                ),
            )
        if self.brem_source is None:
            object.__setattr__(self, "brem_source", "none")
        if self.brem_source not in {"mc", "external", "none"}:
            raise ValueError("brem_source must be 'mc', 'external', None, or 'none'")
        if self.cherenkov is not None:
            if not isinstance(self.cherenkov, Cherenkov):
                raise TypeError("cherenkov must be pyrite.config.Cherenkov or None")
            if self.transition_radiation != "none":
                raise ValueError("optical_joint already includes planar-stack transition radiation")
            if self.cxr_source not in ("none", None) or self.radiative_model != "uncoupled":
                raise ValueError(
                    "optical_joint requires cxr_source='none' and radiative_model='uncoupled'"
                )
            if self.photon_transport is not None or self.brem_source == "external":
                raise ValueError(
                    "optical_joint excludes photon transport and external bremsstrahlung"
                )
        validate_cxr_source(self)
        self.validate_transport("midpoint")

    @property
    def emission_policy(self) -> LegacyEmissionPolicy:
        """Stable tri-state policy for CLI, catalog, checkpoint, and observation boundaries."""
        modes = cast(tuple[EmissionMode, ...], self.emission)
        return "both" if len(modes) == 2 else modes[0]

    @property
    def coherent_emission(self) -> bool:
        """Whether the selection enables coherent scoring alongside its companion."""
        return "coherent" in self.emission

    def validate_transport(self, energy_model: str) -> None:
        """Check model values and their compatibility with the integration scheme."""
        straggling = default_straggling(self.inelastic_model, self.straggling)
        validate_inelastic_numerics(
            self.inelastic_model,
            self.inelastic_cutoff_eV,
            energy_model,
            self.secondary_threshold_eV,
        )
        validate_elastic_model(self.elastic_model)
        validate_transport_mode(
            self.transport_mode, self.mixed_c1, self.mixed_c2, self.mixed_max_step_um
        )
        if self.transport_mode == "mixed" and (
            self.elastic_model != "elsepa" or energy_model != "midpoint"
        ):
            raise ValueError(
                "transport_mode='mixed' requires elastic_model='elsepa' and energy_model='midpoint'"
            )
        if self.transport_mode == "mixed" and straggling and self.inelastic_model == "continuous":
            raise ValueError(MIXED_URBAN_REFUSAL)
        validate_bremsstrahlung_model(self.bremsstrahlung_model)
        validate_radiative_numerics(
            self.radiative_model,
            self.radiative_cutoff_eV,
            energy_model,
            straggling,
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
        validate_shell_ionization_model(self.shell_ionization_model)
        validate_transition_physics(self, energy_model)
        if self.photon_transport is not None:
            if not isinstance(self.photon_transport, PhotonTransport):
                raise TypeError("photon_transport must be a PhotonTransport or None")
            if energy_model != "midpoint":
                raise ValueError("photon transport requires midpoint integration")


#: Removed ``Numerics`` arguments and the ``sampling=`` spelling replacing each.
_REMOVED_NUMERICS_ARGUMENTS = {
    "cxr_trials": "sampling=FixedSampling(cxr_histories=...)",
    "brem_trials": "sampling=FixedSampling(brem_histories=...)",
    "precision": "sampling=AdaptiveSampling(...)",
    **{
        name: f"pyrite.quantum.ChannelingNumerics({key}=...) via simulate(..., channeling=...)"
        for name, key in (
            ("channeling_basis_size", "basis_size"),
            ("channeling_bloch_cells", "bloch_cells"),
            ("channeling_dz_ang", "step_ang"),
            ("channeling_zone_max_ang", "zone_max_ang"),
        )
    },
}


def _reject_removed_numerics_arguments[T: type](cls: T) -> T:
    """Name the ``sampling=`` replacement for arguments removed in the hard break."""
    init = cls.__init__

    @wraps(init)
    def __init__(self, *args, **kwargs):
        if args:
            raise TypeError(
                "Numerics takes keyword arguments only; set history budgets with "
                "sampling=FixedSampling(cxr_histories=..., brem_histories=...)"
            )
        for name, replacement in _REMOVED_NUMERICS_ARGUMENTS.items():
            if name in kwargs:
                raise TypeError(f"Numerics({name}=...) was removed; use {replacement}")
        init(self, **kwargs)

    cls.__init__ = __init__  # ty: ignore[invalid-assignment]
    return cls


#: Deprecated flat ``Numerics`` fields (#1947) and the section owning each.
FLAT_NUMERICS_FIELDS = NUMERICS_FLAT_SECTIONS

#: Section argument name -> section class name, for messages and validation.
NUMERICS_SECTIONS: dict[str, type] = {
    "transport": TransportNumerics,
    "radiation": RadiationNumerics,
    "execution": KernelTuning,
    "variance_reduction": VarianceReduction,
}

_DATACLASSES_FILE = (dataclasses.__file__,)


def numerics_sections_from_flat(
    flat: Mapping[str, object], sections: Mapping[str, object] | None = None
) -> dict[str, object]:
    """Apply flat ``Numerics`` field values to their owning sections, without warning.

    For internal lowering of flat vocabularies (profiles, presets, apps);
    returns ``{section_name: section}`` for every section.
    """
    out: dict[str, Any] = {
        name: (sections or {}).get(name) or kind() for name, kind in NUMERICS_SECTIONS.items()
    }
    grouped: dict[str, dict[str, object]] = {}
    for key, value in flat.items():
        section = FLAT_NUMERICS_FIELDS.get(key)
        if section is None:
            raise TypeError(f"Numerics has no setting {key!r}")
        grouped.setdefault(section, {})[key] = value
    for section, values in grouped.items():
        out[section] = replace(out[section], **values)
    return out


def numerics_from_flat(flat: Mapping[str, object] | None = None, **kwargs: object) -> "Numerics":
    """Build :class:`Numerics` from flat field names without a deprecation warning.

    Internal helper for flat vocabularies (profile keys stay flat, #1947).
    ``sampling`` and ``seed`` pass through; other names map onto sections.
    """
    values: dict[str, Any] = {**(flat or {}), **kwargs}
    direct = {key: values.pop(key) for key in ("sampling", "seed") if key in values}
    given = {key: values.pop(key) for key in NUMERICS_SECTIONS if key in values}
    sections: dict[str, Any] = numerics_sections_from_flat(values, given)
    return Numerics(**direct, **sections)


def _flat_property(name: str) -> property:
    section = FLAT_NUMERICS_FIELDS[name]

    def getter(self: "Numerics") -> object:
        warn_api(f"Numerics.{name}", stacklevel=3)
        return getattr(getattr(self, section), name)

    getter.__doc__ = f"Deprecated (#1947): read ``Numerics.{section}.{name}``."
    return property(getter)


@_reject_removed_numerics_arguments
@dataclass(frozen=True, init=False)
class Numerics:
    """Compose sampling, transport, radiation, execution and estimator sections.

    Every argument is keyword-only and every setting has one owning section:

    - ``sampling``: the Monte Carlo history budget, a :class:`FixedSampling` or
      :class:`AdaptiveSampling` policy. With sampling omitted, eligible
      automatic-grid joint-history HOPG scenes select spectral precision at
      case lowering; the fallback is
      ``FixedSampling(cxr_histories=450, brem_histories=100)``.
    - ``transport``: :class:`~pyrite.config.TransportNumerics`, the electron
      integration scheme (``energy_model``, ``max_dE_frac``).
    - ``radiation``: :class:`~pyrite.config.RadiationNumerics`, photon grids,
      CXR reflection truncation, line resolution and the temporal output.
    - ``execution``: :class:`~pyrite.config.KernelTuning`, local kernel
      selection and batch sizes (``transport_core``, ``cxr_chunk``,
      ``brem_chunk``, streaming, math mode); not a scheduler.
    - ``variance_reduction``: :class:`~pyrite.config.VarianceReduction`,
      opt-in experimental estimators (``line_roulette``, ``cone_split``,
      ``absorption_pruning``, ``entry_sampling``).
    - ``seed``: the reproducible Monte Carlo draw stream; ``None`` retains the
      historical automatically assigned case seed.

    An omitted section takes its defaults. Change one with
    ``dataclasses.replace(numerics, radiation=...)``. The flat spellings
    (``Numerics(cxr_chunk=...)``, ``numerics.energy_model``) are deprecated
    (#1947): they still build an equal value and warn with the section
    spelling. Channeling-zone numerics belong to
    :class:`pyrite.quantum.ChannelingNumerics`, and models to :class:`Physics`.
    Select ``PYRITE_MC_BACKEND`` before import.
    """

    sampling: SamplingPolicy = field(default_factory=_implicit_fixed_sampling)
    transport: TransportNumerics = field(default_factory=TransportNumerics)
    radiation: RadiationNumerics = field(default_factory=RadiationNumerics)
    execution: KernelTuning = field(default_factory=KernelTuning)
    variance_reduction: VarianceReduction = field(default_factory=VarianceReduction)
    seed: int | None = None

    def __init__(
        self,
        *,
        sampling: SamplingPolicy | _Unset = UNSET,
        transport: TransportNumerics | None = None,
        radiation: RadiationNumerics | None = None,
        execution: KernelTuning | None = None,
        variance_reduction: VarianceReduction | None = None,
        seed: int | None = None,
        **legacy: object,
    ) -> None:
        sections: dict[str, object] = {
            "transport": transport,
            "radiation": radiation,
            "execution": execution,
            "variance_reduction": variance_reduction,
        }
        for name, kind in NUMERICS_SECTIONS.items():
            value = sections[name]
            if value is not None and not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__} or None")
        if legacy:
            for key in legacy:
                if key not in FLAT_NUMERICS_FIELDS:
                    raise TypeError(f"Numerics() got an unexpected keyword argument {key!r}")
                warn_api(
                    f"Numerics({key}=...)",
                    stacklevel=4,
                    skip_file_prefixes=_DATACLASSES_FILE,
                )
        resolved = numerics_sections_from_flat(legacy, sections)
        object.__setattr__(
            self, "sampling", _implicit_fixed_sampling() if sampling is UNSET else sampling
        )
        for name, value in resolved.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "seed", seed)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.sampling, (FixedSampling, AdaptiveSampling)):
            raise TypeError("sampling must be a FixedSampling or AdaptiveSampling")
        if (
            isinstance(self.sampling, AdaptiveSampling)
            and self.execution.transport_core == "lockstep"
        ):
            raise ValueError("adaptive sampling requires the per-electron or CUDA core")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")

    def __setstate__(self, state: dict[str, object]) -> None:
        # Pickles from before #1947 carry flat fields and optional (None) sections.
        flat = {key: state.pop(key) for key in list(state) if key in FLAT_NUMERICS_FIELDS}
        given = {name: state.get(name) for name in NUMERICS_SECTIONS}
        # A typed section already absorbed its mirrored flat values.
        for key in list(flat):
            if given[FLAT_NUMERICS_FIELDS[key]] is not None:
                del flat[key]
        state.update(numerics_sections_from_flat(flat, given))
        self.__dict__.update(state)

    energy_model = _flat_property("energy_model")
    max_dE_frac = _flat_property("max_dE_frac")
    cxr_reflections = _flat_property("cxr_reflections")
    energy_bins = _flat_property("energy_bins")
    line_resolution = _flat_property("line_resolution")
    temporal_profile = _flat_property("temporal_profile")
    transport_core = _flat_property("transport_core")
    cxr_chunk = _flat_property("cxr_chunk")
    brem_chunk = _flat_property("brem_chunk")
    line_roulette = _flat_property("line_roulette")
    cone_split = _flat_property("cone_split")
    absorption_pruning = _flat_property("absorption_pruning")

    @property
    def resolved_transport(self) -> TransportNumerics:
        """Deprecated (#1947): the same object as :attr:`transport`."""
        warn_api("Numerics.resolved_transport")
        return self.transport

    @property
    def resolved_radiation(self) -> RadiationNumerics:
        """Deprecated (#1947): the same object as :attr:`radiation`."""
        warn_api("Numerics.resolved_radiation")
        return self.radiation

    @property
    def resolved_execution(self) -> KernelTuning:
        """Deprecated (#1947): the same object as :attr:`execution`."""
        warn_api("Numerics.resolved_execution")
        return self.execution

    @property
    def kernel_tuning(self) -> KernelTuning:
        """Deprecated (#1947): the same object as :attr:`execution`."""
        warn_api("Numerics.kernel_tuning")
        return self.execution

    def _with(self, spelling: str, **changes: object) -> "Numerics":
        warn_api(spelling, stacklevel=4)
        return replace(self, **changes)

    def with_transport(self, value: TransportNumerics) -> "Numerics":
        """Deprecated (#1947): use ``dataclasses.replace(numerics, transport=...)``."""
        return self._with("Numerics.with_transport()", transport=value)

    def with_radiation(self, value: RadiationNumerics) -> "Numerics":
        """Deprecated (#1947): use ``dataclasses.replace(numerics, radiation=...)``."""
        return self._with("Numerics.with_radiation()", radiation=value)

    def with_execution(self, value: KernelTuning) -> "Numerics":
        """Deprecated (#1947): use ``dataclasses.replace(numerics, execution=...)``."""
        return self._with("Numerics.with_execution()", execution=value)

    def with_kernel_tuning(self, value: KernelTuning) -> "Numerics":
        """Deprecated (#1947): use ``dataclasses.replace(numerics, execution=...)``."""
        return self._with("Numerics.with_kernel_tuning()", execution=value)

    def describe_numerics(self) -> dict[str, dict[str, object]]:
        """Explain each section without material loading or execution.

        Returns ``{section: {"classification", "effective"}}`` for ``transport``,
        ``radiation``, ``execution`` and ``variance_reduction``. The opt-in
        estimators (``line_roulette``, ``cone_split``, ``absorption_pruning``,
        ``entry_sampling``)
        appear only under ``variance_reduction``, when set. Since #1947 there is
        no typed/legacy distinction, so the former ``"source"`` key is gone.
        """
        radiation = self.radiation
        estimators = {
            name: value.to_dict()
            for name in ("line_roulette", "cone_split", "absorption_pruning", "entry_sampling")
            if (value := getattr(self.variance_reduction, name)) is not None
        }
        return {
            "transport": {
                "classification": "scientific",
                "effective": asdict(self.transport),
            },
            "radiation": {
                "classification": "scientific",
                # Grid arrays may be large: do not expand them for inspection.
                "effective": {
                    "cxr_reflections": asdict(radiation.cxr_reflections),
                    "energy_bins": (
                        "custom" if radiation.energy_bins is not None else "catalog-default"
                    ),
                    **(
                        {"line_resolution": radiation.line_resolution}
                        if radiation.line_resolution is not None
                        else {}
                    ),
                    **({"temporal_profile": True} if radiation.temporal_profile else {}),
                    **({"cxr_stokes": True} if radiation.cxr_stokes else {}),
                },
            },
            "execution": {
                "classification": "kernel-tuning",
                "effective": asdict(self.execution),
            },
            "variance_reduction": {
                "classification": "experimental-estimators",
                "effective": estimators,
            },
        }

    @property
    def resolved_sampling(self) -> SamplingPolicy:
        """The history-budget policy; the same object as :attr:`sampling`."""
        return self.sampling

    def describe_sampling(self) -> dict[str, object]:
        """Explain the chosen mode and its effective history budgets.

        No material lookup, estimation, or execution is performed. The
        omitted sampling policy describes the fallback before case lowering.
        """
        policy = self.sampling
        if isinstance(policy, FixedSampling):
            budget = {
                "cxr_histories": policy.cxr_histories,
                "brem_histories": policy.brem_histories,
            }
            return {"mode": "fixed", "requested": budget, "effective": dict(budget)}
        return {
            "mode": "adaptive",
            "requested": asdict(policy),
            "effective": {
                "maximum_cxr_histories": policy.max_histories,
                "maximum_brem_histories": (
                    policy.max_histories
                    if policy.brem_target_rse is None
                    else policy.brem_max_histories
                ),
            },
        }


def resolve_physics(physics: Physics | None, numerics: Numerics) -> Physics:
    """Resolve model defaults and validate transport integration."""
    if physics is not None and not isinstance(physics, Physics):
        raise TypeError("physics must be a Physics or None")
    resolved = Physics() if physics is None else physics
    resolved.validate_transport(numerics.transport.energy_model)
    return resolved


def validate_transition_physics(physics: "Physics", energy_model: str) -> None:
    """Validate the transition-radiation selector against the run (#103).

    Boundary crossings come from midpoint row events; channeling owns the
    entrance zone without those events. Per-case gates (grooves, adaptive
    precision, temporal profiles) are ``Case`` validation.
    """
    mode = physics.transition_radiation
    origin = physics.transition_lattice_origin_ang
    if origin is not None:
        if mode != "two-beam":
            raise ValueError(
                "transition_lattice_origin_ang requires transition_radiation='two-beam'"
            )
        if len(origin) != 3 or not all(np.isfinite(x) for x in origin):
            raise ValueError("transition_lattice_origin_ang must contain three finite coordinates")
    if mode not in TRANSITION_RADIATION_MODES:
        raise ValueError(
            f"transition_radiation must be one of {', '.join(TRANSITION_RADIATION_MODES)}"
        )
    if mode == NONE:
        return
    if energy_model != "midpoint":
        raise ValueError("transition_radiation requires energy_model='midpoint'")


def validate_atomic_electron_deflection(model: object) -> None:
    """Validate a run-level atomic-electron deflection model name."""
    if model not in ATOMIC_ELECTRON_DEFLECTION_MODELS:
        raise ValueError(
            "atomic_electron_deflection must be one of "
            + ", ".join(ATOMIC_ELECTRON_DEFLECTION_MODELS)
        )


def validate_shell_ionization_model(model: object) -> None:
    """Validate a run-level characteristic shell-ionization model name."""
    if model not in SHELL_IONIZATION_MODELS:
        raise ValueError(
            "shell_ionization_model must be one of " + ", ".join(SHELL_IONIZATION_MODELS)
        )


def validate_elastic_model(model: object) -> None:
    """Validate a case-level elastic scattering model name."""
    if model not in ELASTIC_MODELS:
        raise ValueError(f"elastic_model must be one of {', '.join(ELASTIC_MODELS)}")


def validate_bremsstrahlung_model(model: object) -> None:
    """Validate a case-level continuum bremsstrahlung source name."""
    if model not in BREMSSTRAHLUNG_MODELS:
        raise ValueError(f"bremsstrahlung_model must be one of {', '.join(BREMSSTRAHLUNG_MODELS)}")


def validate_radiative_numerics(
    model: object,
    cutoff_eV: object,
    energy_model: object,
    straggling: object,
    bremsstrahlung_model: object,
) -> None:
    """Validate the coupled radiative mode's run-level settings.

    The photon cutoff is checked against the electron cutoffs per case.
    """
    if model not in RADIATIVE_MODELS:
        raise ValueError(f"radiative_model must be one of {', '.join(RADIATIVE_MODELS)}")
    if model == "uncoupled":
        if cutoff_eV is not None:
            raise ValueError(
                "radiative_cutoff_eV requires radiative_model='bremslib-soft-hard'; "
                "pass radiative_cutoff_eV=None with radiative_model='uncoupled'"
            )
        return
    if cutoff_eV is None:
        cutoff_eV = DEFAULT_RADIATIVE_CUTOFF_EV
    if (
        isinstance(cutoff_eV, bool)
        or not isinstance(cutoff_eV, (int, float))
        or not np.isfinite(cutoff_eV)
        or cutoff_eV <= 0.0
    ):
        raise ValueError(
            "radiative_model='bremslib-soft-hard' requires a finite positive radiative_cutoff_eV"
        )
    if energy_model != "midpoint":
        raise ValueError(
            "radiative_model='bremslib-soft-hard' requires energy_model='midpoint'; "
            "select radiative_model='uncoupled' explicitly for frozen integration"
        )
    if model == "bremslib-soft-hard" and bremsstrahlung_model == "eedl":
        raise ValueError(
            "radiative_model='bremslib-soft-hard' (the default) requires BremsLib, not 'eedl'; "
            "select radiative_model='uncoupled' explicitly with bremsstrahlung_model='eedl'"
        )


def default_radiative_cutoff(model: object, cutoff_eV: float | None) -> float | None:
    """Fill an omitted new-run cutoff only for the explicit coupled model."""
    if cutoff_eV is None and model == "bremslib-soft-hard":
        return DEFAULT_RADIATIVE_CUTOFF_EV
    return cutoff_eV


def default_inelastic_cutoff(model: object, cutoff_eV: float | None) -> float | None:
    """Fill an omitted new-run cutoff only for the explicit shell model."""
    if cutoff_eV is None and model == "shell-soft-hard":
        return DEFAULT_INELASTIC_CUTOFF_EV
    return cutoff_eV


CONTINUOUS_STRAGGLING_CHOICE = (
    "inelastic_model='continuous' requires an explicit straggling choice: "
    "straggling=True adds Urban fluctuations around the continuous loss, "
    "straggling=False keeps it deterministic"
)


def resolve_inelastic_numerics(
    model: object,
    cutoff_eV: float | None,
    straggling: object,
    energy_model: object,
    secondary_threshold_eV: object = None,
) -> tuple[float | None, bool]:
    """Fill a new run's omitted cutoff and straggling flag, then validate the mode.

    Omitted straggling resolves on for shell soft/hard, off for legacy ``"auto"``
    and is refused for continuous stopping (:func:`default_straggling`).
    """
    cutoff_eV = default_inelastic_cutoff(model, cutoff_eV)
    resolved = default_straggling(model, straggling)
    validate_inelastic_numerics(model, cutoff_eV, energy_model, secondary_threshold_eV)
    return cutoff_eV, resolved


def default_straggling(model: object, straggling: object) -> bool:
    """Resolve an omitted (``None``) straggling flag for a new run.

    Shell soft/hard transport defaults to restricted soft-loss fluctuations;
    legacy ``"auto"`` keeps its historical deterministic soft loss; continuous
    stopping has no default, so Urban fluctuations are never enabled silently.
    """
    if straggling is None:
        if model == "shell-soft-hard":
            return True
        if model == "continuous":
            raise ValueError(CONTINUOUS_STRAGGLING_CHOICE)
        return False
    if not isinstance(straggling, bool):
        raise TypeError("straggling must be a bool or None")
    return straggling


def validate_inelastic_numerics(
    model: object, cutoff_eV: object, energy_model: object, secondary_threshold_eV: object = None
) -> None:
    """Validate the inelastic mode's settings (not its per-material W_cb).

    The per-material ``W_c > W_cb`` requirement and the secondary threshold's
    table coverage are checked where the layer materials are known, by the
    transport entry point.
    """
    if model not in INELASTIC_MODELS:
        raise ValueError(f"inelastic_model must be one of {', '.join(INELASTIC_MODELS)}")
    if secondary_threshold_eV is not None:
        if model != "shell-soft-hard":
            raise ValueError("secondary_threshold_eV requires inelastic_model='shell-soft-hard'")
        if (
            isinstance(secondary_threshold_eV, bool)
            or not isinstance(secondary_threshold_eV, (int, float))
            or not np.isfinite(secondary_threshold_eV)
            or secondary_threshold_eV <= 0.0
        ):
            raise ValueError("secondary_threshold_eV must be finite and positive")
    if model == "continuous":
        if cutoff_eV is not None:
            raise ValueError("inelastic_cutoff_eV requires inelastic_model='shell-soft-hard'")
        return
    if model == "auto" and cutoff_eV is None:
        return
    if (
        isinstance(cutoff_eV, bool)
        or not isinstance(cutoff_eV, (int, float))
        or not np.isfinite(cutoff_eV)
        or cutoff_eV <= 0.0
    ):
        raise ValueError(
            f"inelastic_model={model!r} requires a finite positive inelastic_cutoff_eV"
        )
    if model == "shell-soft-hard" and energy_model != "midpoint":
        raise ValueError("inelastic_model='shell-soft-hard' requires energy_model='midpoint'")


def history_counts(value: object) -> tuple[int, ...]:
    """Decode one profile history-count grid to validated integer values."""
    if isinstance(value, Mapping):
        value = cast(Mapping[str, object], value).get("values")
    if isinstance(value, np.ndarray):
        value = list(value.flat)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        value = (value,)
    raw_counts = tuple(value)
    if not raw_counts:
        raise ValueError("history counts must be nonempty positive integers")
    counts = []
    for item in raw_counts:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)) or item <= 0:
            raise ValueError("history counts must be nonempty positive integers")
        counts.append(int(item))
    return tuple(counts)


def validate_profile_numerics(values: Mapping[str, object]) -> None:
    """Validate explicit profile numerics through the public typed objects."""
    unknown = set(values) - set(PROFILE_NUMERICS_KEYS)
    if unknown:
        raise ValueError(f"unknown numerics field: {min(unknown)}")
    for key in SAMPLING_KEYS:
        if key in values:
            try:
                history_counts(values[key])
            except ValueError as exc:
                raise ValueError(f"{catalog_key(key)} {exc}") from None
    validate_optional_math_mode(values.get("math"))
    convergence_values: dict[str, Any] = {
        key: values[key] for key in CONVERGENCE_KEYS if key in values
    }
    transport_values: dict[str, Any] = {
        key: values[key] for key in TRANSPORT_KEYS if key in values and key not in CHANNELING_KEYS
    }
    from ._cxr_reflections import reflection_controls_from_values

    reflections = reflection_controls_from_values(convergence_values)
    # Partial frozen overrides may inherit an explicit continuous/auto preset.
    # Full effective combinations are validated after preset/profile resolution.
    if (
        "inelastic_model" not in transport_values
        and transport_values.get("energy_model") == "frozen"
    ):
        transport_values["inelastic_model"] = "auto"
    physics = Physics(
        **{key: value for key, value in transport_values.items() if key in PHYSICS_FIELDS}
    )
    numerics = numerics_from_flat(
        {key: value for key, value in transport_values.items() if key not in PHYSICS_FIELDS},
        cxr_reflections=reflections,
    )
    resolve_physics(physics, numerics)
    from .quantum._channeling import channeling_from_fields, validate_channeling_run

    channeling = channeling_from_fields(
        {key: values[key] for key in CHANNELING_KEYS if key in values}
    )
    validate_channeling_run(channeling, physics, numerics.transport.energy_model)
