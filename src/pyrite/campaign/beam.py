"""The public electron beam: one choice per kind of beam property.

:class:`Beam` holds exactly one transverse description, one longitudinal
description, and an optional external source, each a small frozen object, so an
invalid mix cannot be constructed and the type hints list what is allowed:

* transverse -- :class:`TransverseSpot` (Gaussian entrance spot), :class:`PointSpot`, or a
  :class:`~pyrite.montecarlo.transverse.TransverseDistribution`
  (Courant--Snyder);
* longitudinal -- :class:`PointBunch`, :class:`Offsets`, or a
  :class:`~pyrite.campaign.longitudinal.LongitudinalDistribution` policy;
* source -- analytic by default, or :class:`GdfSource` through
  :meth:`Beam.from_gdf`, or a snapshot from :meth:`Beam.from_particle_group`
  or :meth:`Beam.from_openpmd`.

The transport layers consume the flat :class:`~pyrite.campaign.sweep.BeamSpec`
record, an internal lowering target that also backs profile files and case
payloads. :meth:`Beam.to_spec` lowers to it field-for-field.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np

from .._units import _is_pint_quantity, _scalar_quantity, normalize_unit
from .._util.spec_defaults import UNSET as _UNSET
from .._util.spec_defaults import _Unset
from ..montecarlo._openpmd import OpenPMDSource
from ..montecarlo.bunch_front import BunchFrontTilt, validate_front_source
from ..montecarlo.transverse import TransverseDistribution
from ..quantum.state import TransverseStateSpec
from .beam_cases import check_imported_phase_space
from .longitudinal import LongitudinalDistribution, _timing_quantity_fs
from .sweep import BeamSpec

if TYPE_CHECKING:
    from beamphysics import ParticleGroup
    from pint import Quantity

else:
    # Keep runtime type introspection independent of the optional extra.
    ParticleGroup = object


def _kinetic_energy_keV(value: object) -> float | np.ndarray:
    """Validate an explicit energy quantity and own its numeric keV magnitude."""
    if not _is_pint_quantity(value):
        raise TypeError("Beam.kinetic_energy requires a Pint quantity with energy units")
    magnitude = normalize_unit(value, "keV", field="Beam.kinetic_energy", expected="energy")
    energy = np.asarray(magnitude)
    if energy.dtype.kind not in "iuf" or energy.ndim > 1:
        raise TypeError(
            "Beam.kinetic_energy must be a real scalar or one-dimensional numeric array"
        )
    if energy.size == 0 or not np.all(np.isfinite(energy)) or np.any(energy <= 0):
        raise ValueError("Beam.kinetic_energy must contain finite positive energies")
    return _positive("Beam.kinetic_energy", float(energy)) if energy.ndim == 0 else energy.copy()


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _spot_width_mm(value: object, *, field: str) -> float:
    """Validate an explicit scalar length and own a numeric mm magnitude."""
    if not _is_pint_quantity(value):
        raise TypeError(f"{field} requires a Pint quantity with length units")
    magnitude = normalize_unit(value, "mm", field=field, expected="length")
    array = np.asarray(magnitude)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        raise TypeError(f"{field} must be a real scalar length quantity")
    with np.errstate(over="ignore", under="ignore"):
        stored = float(array)
    if not np.isfinite(stored) or (array != 0 and stored == 0.0):
        raise ValueError(f"{field} is not representable in numeric mm storage")
    return _positive(field, stored)


def _repetition_rate_hz(value: object) -> float:
    return _scalar_quantity(
        value, unit="Hz", field="Beam.repetition_rate", expected="frequency", allow_zero=True
    )


def _bunch_charge_pc(value: object) -> float:
    return _scalar_quantity(
        value, unit="pC", field="Beam.bunch_charge", expected="charge", allow_zero=True
    )


@dataclass(frozen=True, init=False)
class TransverseSpot:
    """Gaussian entrance spot, a zero-emittance waist.

    Parameters
    ----------
    fwhm_x_mm
        Full width at half maximum along x in mm.
    fwhm_y_mm
        FWHM along y in mm; ``None`` (default) makes the spot round.
    fwhm_x, fwhm_y
        Keyword-only, strictly quantity-valued alternative lengths. Each is
        mutually exclusive with the matching ``*_mm`` argument. ``fwhm_y``
        sets an explicit y width; omit it for a round spot.
    """

    fwhm_x_mm: float = 1.0
    fwhm_y_mm: float | None = None

    def __init__(
        self,
        fwhm_x_mm: float | _Unset = _UNSET,
        fwhm_y_mm: float | _Unset | None = _UNSET,
        *,
        fwhm_x: object = _UNSET,
        fwhm_y: object = _UNSET,
    ) -> None:
        if fwhm_x is not _UNSET:
            if fwhm_x_mm is not _UNSET:
                raise TypeError("TransverseSpot.fwhm_x_mm and fwhm_x are mutually exclusive")
            fwhm_x_mm = _spot_width_mm(fwhm_x, field="TransverseSpot.fwhm_x")
        elif fwhm_x_mm is _UNSET:
            fwhm_x_mm = 1.0
        if fwhm_y is not _UNSET:
            if fwhm_y_mm is not _UNSET:
                raise TypeError("TransverseSpot.fwhm_y_mm and fwhm_y are mutually exclusive")
            fwhm_y_mm = _spot_width_mm(fwhm_y, field="TransverseSpot.fwhm_y")
        elif fwhm_y_mm is _UNSET:
            fwhm_y_mm = None
        object.__setattr__(self, "fwhm_x_mm", fwhm_x_mm)
        object.__setattr__(self, "fwhm_y_mm", fwhm_y_mm)
        self.__post_init__()

    @property
    def fwhm_x(self) -> "Quantity":
        """Fresh x FWHM length quantity in mm, independent of stored fields."""
        from ..units import Q_

        return Q_(float(self.fwhm_x_mm), "mm")

    @property
    def fwhm_y(self) -> "Quantity":
        """Fresh effective y FWHM in mm; a round spot mirrors x."""
        from ..units import Q_

        return Q_(float(self.plane_y_mm), "mm")

    def with_fwhm_x(self, fwhm_x: object) -> Self:
        """Replace x FWHM via a quantity; preserve the implicit-round y."""
        return replace(self, fwhm_x_mm=_spot_width_mm(fwhm_x, field="TransverseSpot.fwhm_x"))

    def with_fwhm_y(self, fwhm_y: object) -> Self:
        """Replace y FWHM via a quantity; ``None`` restores roundness."""
        y_mm = None if fwhm_y is None else _spot_width_mm(fwhm_y, field="TransverseSpot.fwhm_y")
        return replace(self, fwhm_y_mm=y_mm)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fwhm_x_mm",
            normalize_unit(
                self.fwhm_x_mm, "mm", field="TransverseSpot.fwhm_x_mm", expected="length"
            ),
        )
        if self.fwhm_y_mm is not None:
            object.__setattr__(
                self,
                "fwhm_y_mm",
                normalize_unit(
                    self.fwhm_y_mm,
                    "mm",
                    field="TransverseSpot.fwhm_y_mm",
                    expected="length",
                ),
            )
        _positive("fwhm_x_mm", self.fwhm_x_mm)
        if self.fwhm_y_mm is not None:
            _positive("fwhm_y_mm", self.fwhm_y_mm)

    @property
    def plane_y_mm(self) -> float:
        """The y FWHM, mirroring x when unset."""
        return self.fwhm_x_mm if self.fwhm_y_mm is None else self.fwhm_y_mm


@dataclass(frozen=True)
class PointSpot:
    """Point-source transverse distribution (no spot size, no divergence)."""


# Compatibility spelling; TransverseSpot is the canonical public descriptor.
Spot = TransverseSpot


@dataclass(frozen=True)
class PointBunch:
    """Every electron arrives at t = 0."""


@dataclass(frozen=True, init=False)
class Offsets:
    """Explicit per-electron arrival offsets, replacing random sampling.

    Parameters
    ----------
    offsets_fs
        Nonempty finite numeric offsets in fs; signed values and zero are valid.
        Mutually exclusive with ``arrival_offsets``.
    shape
        Retained longitudinal sampling-law label, default ``"gaussian"``.
    arrival_offsets
        Keyword-only Pint time quantity with a nonempty one-dimensional real
        array magnitude. Values must remain finite and representable in numeric
        fs storage. Read-back returns a fresh quantity with a copied array in fs.
        Numeric dataclass fields and per-electron ordering are unchanged.
    """

    offsets_fs: tuple[float, ...]
    shape: str = "gaussian"

    def __init__(
        self,
        offsets_fs: tuple[float, ...] | _Unset = _UNSET,
        shape: str = "gaussian",
        *,
        arrival_offsets: object = _UNSET,
    ) -> None:
        if arrival_offsets is not _UNSET:
            if offsets_fs is not _UNSET:
                raise TypeError("Offsets.offsets_fs and arrival_offsets are mutually exclusive")
            offsets_fs = tuple(
                _timing_quantity_fs(
                    arrival_offsets, field="Offsets.arrival_offsets", ndim=1
                ).tolist()
            )
        elif offsets_fs is _UNSET:
            raise TypeError("Offsets requires offsets_fs or arrival_offsets")
        object.__setattr__(self, "offsets_fs", offsets_fs)
        object.__setattr__(self, "shape", shape)
        self.__post_init__()

    @property
    def arrival_offsets(self) -> "Quantity":
        """Fresh quantity array of signed per-electron arrival offsets in fs."""
        from ..units import Q_

        return Q_(np.array(self.offsets_fs, dtype=float), "fs")

    def with_arrival_offsets(self, arrival_offsets: object) -> Self:
        """Replace explicit time offsets, preserving order and the shape label.

        Use numeric ``offsets_fs`` with ``dataclasses.replace``. Passing
        ``arrival_offsets`` there conflicts with the numeric field it forwards.
        """
        offsets = _timing_quantity_fs(arrival_offsets, field="Offsets.arrival_offsets", ndim=1)
        return replace(self, offsets_fs=tuple(offsets.tolist()))

    def __post_init__(self) -> None:
        offsets = normalize_unit(self.offsets_fs, "fs", field="Offsets.offsets_fs", expected="time")
        values = tuple(float(x) for x in offsets)
        if not values:
            raise ValueError("offsets_fs must not be empty")
        if not all(np.isfinite(values)):
            raise ValueError("offsets_fs must be finite")
        object.__setattr__(self, "offsets_fs", values)


@dataclass(frozen=True)
class GdfSource:
    """A GPT time-output snapshot or selected screen as the electron source.

    Its correlated energies replace ``Beam.energy_keV`` during case
    construction, and it carries its own phase space, so it excludes the
    analytic transverse/longitudinal choices and ``energy_spread_frac``.

    Parameters
    ----------
    path
        GDF file.
    z_origin_m
        Target-origin lab z coordinate in meters (GPT axes are PyRITE lab axes).
    time_s, time_tolerance_s
        Snapshot time and absolute tolerance.
    screen_position_m, screen_tolerance_m
        Select a screen instead of a time snapshot.
    normalization
        ``"pyrite_current"`` keeps the configured source normalization;
        ``"gdf_charge"`` derives current from the file's absolute charge and
        ``Beam.rep_rate_hz``.
    shape_only
        Keep positions/directions/weights, assign each sweep energy, discard
        imported crossing times.
    """

    path: str
    z_origin_m: float
    time_s: float | None = None
    time_tolerance_s: float = 1e-15
    screen_position_m: float | None = None
    screen_tolerance_m: float = 1e-9
    normalization: str = "pyrite_current"
    shape_only: bool = False

    def __post_init__(self) -> None:
        for name, unit, expected in (
            ("z_origin_m", "m", "length"),
            ("time_s", "s", "time"),
            ("time_tolerance_s", "s", "time"),
            ("screen_position_m", "m", "length"),
            ("screen_tolerance_m", "m", "length"),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    normalize_unit(value, unit, field=f"GdfSource.{name}", expected=expected),
                )
        if not self.path:
            raise ValueError("GdfSource requires a path")
        if not np.isfinite(self.z_origin_m):
            raise ValueError(
                "GdfSource requires a finite z_origin_m (target origin, GPT lab frame)"
            )
        if self.normalization not in {"pyrite_current", "gdf_charge"}:
            raise ValueError("normalization must be 'pyrite_current' or 'gdf_charge'")
        if not isinstance(self.shape_only, bool):
            raise ValueError("shape_only must be a boolean")


Transverse = TransverseSpot | PointSpot | TransverseDistribution
Longitudinal = PointBunch | Offsets | LongitudinalDistribution


@dataclass(frozen=True, init=False)
class Beam:
    """Describe the electron beam at the crystal entrance plane.

    Each kind of beam property takes exactly one description, so the allowed
    combinations are the type signature rather than prose:

    >>> Beam(energy_keV=30.0, transverse=TransverseSpot(fwhm_x_mm=0.5), longitudinal=PointBunch())  # doctest: +SKIP
    >>> Beam(  # doctest: +SKIP
    ...     energy_keV=30.0, transverse=PointSpot(), longitudinal=LongitudinalDistribution("gaussian", 100.0)
    ... )
    >>> Beam.from_gdf("beam.gdf", z_origin_m=0.0, time_s=1e-9)  # doctest: +SKIP

    Parameters
    ----------
    energy_keV
        Central kinetic energy in keV. A scalar creates one scene; campaign
        builders may expand a sequence. Compatible Pint quantities are converted
        to numeric keV. Mutually exclusive with ``kinetic_energy``; omitting
        both preserves the default grid ``(30, 45, 60)`` keV.
    kinetic_energy
        Keyword-only Pint energy quantity: a real scalar or one-dimensional
        array of finite positive values. Bare numbers and strings are rejected.
        Read-back returns a fresh quantity in keV; storage remains numeric.
    transverse
        Required: :class:`TransverseSpot`, :class:`PointSpot`, or a Courant--Snyder
        :class:`~pyrite.montecarlo.transverse.TransverseDistribution`.
    longitudinal
        Required: :class:`PointBunch`, :class:`Offsets`, or a
        :class:`~pyrite.campaign.longitudinal.LongitudinalDistribution` policy.
    energy_spread_frac
        RMS fractional kinetic-energy spread; ``None`` is monoenergetic.
    rep_rate_hz
        Pulse repetition rate in Hz used for flux normalization. Mutually
        exclusive with ``repetition_rate``.
    bunch_charge_pc
        Charge per bunch in pC used for flux normalization. Mutually exclusive
        with ``bunch_charge``.
    repetition_rate, bunch_charge
        Keyword-only real scalar Pint frequency and charge quantities, finite
        and nonnegative. Bare numbers and strings are rejected. Read-back
        returns fresh quantities in Hz and pC; storage remains numeric.
    gdf
        A :class:`GdfSource`; build through :meth:`from_gdf`.
    openpmd
        Frozen particle data built by :meth:`from_openpmd` or :meth:`from_particle_group`.
    bunch_front_tilt
        Optional :class:`BunchFrontTilt` in degrees. Correlates incoming
        arrival time with lab transverse position without rotating the mean
        beam. Only monoenergetic Gaussian/point analytic sources are supported.

    Notes
    -----
    Sampling counts and execution controls belong to :class:`Numerics`.
    Divergence is derived from ``transverse`` and the energy; read it with
    :meth:`derived_divergence_mrad`.
    """

    energy_keV: Any = (30.0, 45.0, 60.0)
    transverse: Transverse = field(kw_only=True)
    longitudinal: Longitudinal = field(kw_only=True)
    energy_spread_frac: float | None = None
    rep_rate_hz: float = 5000.0
    bunch_charge_pc: float = 1.0
    gdf: GdfSource | None = None
    bunch_front_tilt: BunchFrontTilt | None = None
    openpmd: OpenPMDSource | None = field(default=None, kw_only=True)
    state: TransverseStateSpec | None = field(default=None, kw_only=True)

    def __init__(
        self,
        energy_keV: Any = _UNSET,
        energy_spread_frac: float | None = None,
        rep_rate_hz: float | _Unset = _UNSET,
        bunch_charge_pc: float | _Unset = _UNSET,
        gdf: GdfSource | None = None,
        bunch_front_tilt: BunchFrontTilt | None = None,
        *,
        transverse: Transverse,
        longitudinal: Longitudinal,
        state: TransverseStateSpec | None = None,
        openpmd: OpenPMDSource | None = None,
        kinetic_energy: object = _UNSET,
        repetition_rate: object = _UNSET,
        bunch_charge: object = _UNSET,
    ) -> None:
        if repetition_rate is not _UNSET:
            if rep_rate_hz is not _UNSET:
                raise TypeError("Beam.rep_rate_hz and repetition_rate are mutually exclusive")
            rep_rate_hz = _repetition_rate_hz(repetition_rate)
        elif rep_rate_hz is _UNSET:
            rep_rate_hz = 5000.0
        if bunch_charge is not _UNSET:
            if bunch_charge_pc is not _UNSET:
                raise TypeError("Beam.bunch_charge_pc and bunch_charge are mutually exclusive")
            bunch_charge_pc = _bunch_charge_pc(bunch_charge)
        elif bunch_charge_pc is _UNSET:
            bunch_charge_pc = 1.0
        if kinetic_energy is not _UNSET:
            if energy_keV is not _UNSET:
                raise TypeError("Beam.energy_keV and kinetic_energy are mutually exclusive")
            energy_keV = _kinetic_energy_keV(kinetic_energy)
        elif energy_keV is _UNSET:
            energy_keV = (30.0, 45.0, 60.0)
        values = {
            "energy_keV": energy_keV,
            "transverse": transverse,
            "longitudinal": longitudinal,
            "energy_spread_frac": energy_spread_frac,
            "rep_rate_hz": rep_rate_hz,
            "bunch_charge_pc": bunch_charge_pc,
            "gdf": gdf,
            "openpmd": openpmd,
            "bunch_front_tilt": bunch_front_tilt,
            "state": state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    @property
    def kinetic_energy(self) -> "Quantity":
        """Configured kinetic energy as a fresh scalar/array quantity in keV.

        Array magnitudes are copied. This property does not override correlated
        GDF particle energies. Use ``energy_keV`` for numeric storage/lowering.
        """
        from ..units import Q_

        energy = np.asarray(self.energy_keV)
        magnitude = energy.copy() if energy.ndim else energy.item()
        return Q_(magnitude, "keV")

    def with_kinetic_energy(self, kinetic_energy: object) -> Self:
        """Return a beam with a validated scalar/array energy quantity.

        All other fields are preserved. ``dataclasses.replace`` supports the
        numeric ``energy_keV`` field; passing ``kinetic_energy`` to it conflicts
        with the numeric field it forwards to the constructor.
        """
        return replace(self, energy_keV=_kinetic_energy_keV(kinetic_energy))

    @property
    def repetition_rate(self) -> "Quantity":
        """Pulse repetition rate as a fresh scalar quantity in Hz."""
        from ..units import Q_

        return Q_(float(self.rep_rate_hz), "Hz")

    def with_repetition_rate(self, repetition_rate: object) -> Self:
        """Return a beam with a validated repetition-rate quantity."""
        return replace(self, rep_rate_hz=_repetition_rate_hz(repetition_rate))

    @property
    def bunch_charge(self) -> "Quantity":
        """Charge per bunch as a fresh scalar quantity in pC."""
        from ..units import Q_

        return Q_(float(self.bunch_charge_pc), "pC")

    def with_bunch_charge(self, bunch_charge: object) -> Self:
        """Return a beam with a validated bunch-charge quantity."""
        return replace(self, bunch_charge_pc=_bunch_charge_pc(bunch_charge))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "energy_keV",
            normalize_unit(
                self.energy_keV,
                "keV",
                field="Beam.energy_keV",
                expected="energy",
            ),
        )
        object.__setattr__(
            self,
            "rep_rate_hz",
            normalize_unit(
                self.rep_rate_hz,
                "Hz",
                field="Beam.rep_rate_hz",
                expected="frequency",
            ),
        )
        object.__setattr__(
            self,
            "bunch_charge_pc",
            normalize_unit(
                self.bunch_charge_pc,
                "pC",
                field="Beam.bunch_charge_pc",
                expected="charge",
            ),
        )
        if self.state is not None and not isinstance(self.state, TransverseStateSpec):
            raise TypeError("Beam.state must be a TransverseStateSpec or None")
        if not isinstance(self.transverse, (TransverseSpot, PointSpot, TransverseDistribution)):
            raise TypeError(
                "Beam.transverse must be a TransverseSpot, PointSpot, or TransverseDistribution"
            )
        if not isinstance(self.longitudinal, (PointBunch, Offsets, LongitudinalDistribution)):
            raise TypeError(
                "Beam.longitudinal must be a PointBunch, Offsets, or LongitudinalDistribution"
            )
        if self.bunch_front_tilt is not None and not isinstance(
            self.bunch_front_tilt, BunchFrontTilt
        ):
            raise TypeError("Beam.bunch_front_tilt must be a BunchFrontTilt")
        source = self._validate_source()
        front = validate_front_source(
            self.bunch_front_tilt,
            transverse=self.transverse
            if isinstance(self.transverse, TransverseDistribution)
            else None,
            energy_spread=self.energy_spread_frac,
            source=source,
            longitudinal=self.longitudinal
            if isinstance(self.longitudinal, LongitudinalDistribution)
            else None,
            offsets=self.longitudinal if isinstance(self.longitudinal, Offsets) else None,
        )
        object.__setattr__(self, "bunch_front_tilt", front)

    def _validate_source(self) -> str:
        if self.gdf is None and self.openpmd is None:
            return "analytic"
        if self.gdf is not None and self.openpmd is not None:
            raise ValueError("openPMD and GDF sources are mutually exclusive")
        if self.state is not None:
            raise ValueError("Beam.state conflicts with a source carrying its own phase space")
        if (
            not isinstance(self.transverse, PointSpot)
            or not isinstance(self.longitudinal, PointBunch)
            or self.energy_spread_frac is not None
        ):
            raise ValueError(
                "an imported source carries its own phase space: omit "
                "transverse, longitudinal and energy_spread_frac"
            )
        if self.openpmd is not None:
            if not isinstance(self.openpmd, OpenPMDSource):
                raise TypeError("use Beam.from_particle_group or Beam.from_openpmd")
            energy, rate, charge = self.openpmd.validated_scalars(
                self.energy_keV, self.rep_rate_hz, self.bunch_charge_pc
            )
            object.__setattr__(self, "energy_keV", energy)
            object.__setattr__(self, "rep_rate_hz", rate)
            object.__setattr__(self, "bunch_charge_pc", charge)
            return "openpmd"
        if not isinstance(self.gdf, GdfSource):
            raise TypeError("Beam.gdf must be a GdfSource")
        if self.gdf.normalization == "gdf_charge" and not (
            np.isfinite(self.rep_rate_hz) and self.rep_rate_hz > 0
        ):
            raise ValueError("gdf_charge requires finite positive rep_rate_hz")
        return "gpt_gdf"

    @classmethod
    def from_particle_group(
        cls,
        particles: "ParticleGroup",
        *,
        z_origin_m: float,
        rep_rate_hz: float = 5000.0,
        normalization: Literal["source_charge", "pyrite_current"] = "source_charge",
        bunch_charge_pc: float | None = None,
    ) -> Self:
        """Snapshot live electrons from a ``beamphysics.ParticleGroup``.

        Requires the optional ``openpmd`` extra. Coordinates must be in the
        PyRITE lab axes. Supply the target origin along lab z in metres.
        Live records (status 1) must share a time in seconds (snapshot)
        or a z coordinate in metres (screen). Screen times are relative
        to the earliest live crossing. Positions, momenta in eV/c and
        positive weights in coulombs are copied before sampling.

        By default, ``source_charge`` derives charge from the live weights
        and uses ``rep_rate_hz`` (Hz) for average current. In
        ``pyrite_current`` mode weights are relative only and
        ``bunch_charge_pc`` defaults to 1 pC. The maximum live kinetic
        energy sets the grid bound. Each history keeps its own energy.
        Only local, incoherent runs with flat entrances are supported.
        """
        from .._util.extras import require_extra

        require_extra("openpmd", "beamphysics", feature="ParticleGroup import")
        from beamphysics import ParticleGroup

        if not isinstance(particles, ParticleGroup):
            raise TypeError("particles must be a beamphysics.ParticleGroup")
        return cls._from_openpmd_data(
            particles.data, None, z_origin_m, rep_rate_hz, normalization, bunch_charge_pc
        )

    @classmethod
    def from_openpmd(
        cls,
        path: str | Path,
        *,
        z_origin_m: float,
        group: str | None = None,
        rep_rate_hz: float = 5000.0,
        normalization: Literal["source_charge", "pyrite_current"] = "source_charge",
        bunch_charge_pc: float | None = None,
    ) -> Self:
        """Snapshot one BeamPhysics HDF5 particle group from ``path``.

        Select a unique electron group by HDF5 path with ``group`` when
        several groups exist. The file may be closed or moved after this
        call. Reload it to pick up changed data. Units, placement,
        normalization and restrictions follow :meth:`from_particle_group`.
        """
        from .._util.extras import require_extra

        require_extra("openpmd", "beamphysics", feature="BeamPhysics HDF5 import")
        from ..montecarlo._openpmd_hdf5 import read_openpmd

        data, selected = read_openpmd(path, group)
        return cls._from_openpmd_data(
            data, selected, z_origin_m, rep_rate_hz, normalization, bunch_charge_pc
        )

    @classmethod
    def _from_openpmd_data(cls, data, group, origin, rate, normalization, charge) -> Self:
        from ..montecarlo._openpmd import openpmd_source

        source = openpmd_source(
            data,
            group=group,
            normalization=normalization,
            z_origin_m=normalize_unit(origin, "m", field="z_origin_m", expected="length"),
        )
        if normalization == "source_charge":
            if charge is not None:
                raise ValueError("bunch_charge_pc requires normalization='pyrite_current'")
            charge = source["charge_c"] * 1e12
        return cls(
            energy_keV=source["max_energy_keV"],
            transverse=PointSpot(),
            longitudinal=PointBunch(),
            rep_rate_hz=rate,
            bunch_charge_pc=1.0 if charge is None else charge,
            openpmd=source,
        )

    @classmethod
    def from_gdf(
        cls,
        path: str,
        *,
        z_origin_m: float,
        time_s: float | None = None,
        time_tolerance_s: float = 1e-15,
        screen_position_m: float | None = None,
        screen_tolerance_m: float = 1e-9,
        normalization: str = "pyrite_current",
        shape_only: bool = False,
        energy_keV: Any = (30.0, 45.0, 60.0),
        rep_rate_hz: float = 5000.0,
        bunch_charge_pc: float = 1.0,
    ) -> "Beam":
        """Build a beam whose phase space comes from a GPT GDF file."""
        return cls(
            energy_keV=energy_keV,
            transverse=PointSpot(),
            longitudinal=PointBunch(),
            rep_rate_hz=rep_rate_hz,
            bunch_charge_pc=bunch_charge_pc,
            gdf=GdfSource(
                path=path,
                z_origin_m=z_origin_m,
                time_s=time_s,
                time_tolerance_s=time_tolerance_s,
                screen_position_m=screen_position_m,
                screen_tolerance_m=screen_tolerance_m,
                normalization=normalization,
                shape_only=shape_only,
            ),
        )

    def derived_divergence_mrad(self, energy_keV: float) -> tuple[float, float] | None:
        """Per-plane RMS slope [mrad] at ``energy_keV``; ``None`` unless Courant--Snyder."""
        return self.to_spec().derived_divergence_mrad(energy_keV)

    def to_spec(self) -> BeamSpec:
        """Lower to the flat :class:`BeamSpec` the transport layers consume."""
        if self.state is not None:
            raise ValueError(
                "Beam.state cannot yet be lowered to transport: custom quantum "
                "entry-state projection is not yet integrated in production (#680)"
            )
        fields: dict[str, Any] = {
            "energy_keV": self.energy_keV,
            "energy_spread_frac": self.energy_spread_frac,
            "rep_rate_hz": self.rep_rate_hz,
            "bunch_charge_pc": self.bunch_charge_pc,
            "transverse_fwhm_x_mm": None,
            "transverse_fwhm_y_mm": None,
            "bunch_front_tilt": self.bunch_front_tilt,
        }
        transverse = self.transverse
        if isinstance(transverse, TransverseSpot):
            fields["transverse_fwhm_x_mm"] = float(transverse.fwhm_x_mm)
            fields["transverse_fwhm_y_mm"] = float(transverse.plane_y_mm)
        elif isinstance(transverse, TransverseDistribution):
            fields["transverse"] = transverse
        longitudinal = self.longitudinal
        if isinstance(longitudinal, Offsets):
            fields["long_offsets_fs"] = longitudinal.offsets_fs
            fields["long_shape"] = longitudinal.shape
        elif isinstance(longitudinal, LongitudinalDistribution):
            fields["longitudinal"] = longitudinal
        if self.openpmd is not None:
            fields.update(source="openpmd", openpmd=self.openpmd)
        if self.gdf is not None:
            gdf = self.gdf
            fields.update(
                source="gpt_gdf",
                gdf_path=gdf.path,
                gdf_time_s=gdf.time_s,
                gdf_time_tolerance_s=gdf.time_tolerance_s,
                gdf_screen_position_m=gdf.screen_position_m,
                gdf_screen_tolerance_m=gdf.screen_tolerance_m,
                gdf_normalization=gdf.normalization,
                gdf_z_origin_m=gdf.z_origin_m,
                gdf_shape_only=gdf.shape_only,
            )
        return BeamSpec(**fields)

    @classmethod
    def from_spec(cls, spec: BeamSpec) -> "Beam":
        """Build the equivalent beam from a flat :class:`BeamSpec`."""
        if isinstance(spec, cls):
            return spec
        if spec.source == "openpmd" or spec.openpmd is not None:
            spec.imported_beam()
            return cls(
                energy_keV=spec.energy_keV,
                transverse=PointSpot(),
                longitudinal=PointBunch(),
                rep_rate_hz=spec.rep_rate_hz,
                bunch_charge_pc=spec.bunch_charge_pc,
                openpmd=spec.openpmd,
            )
        if spec.source == "gpt_gdf":
            check_imported_phase_space(spec)
            if not spec.gdf_path:
                raise ValueError("gpt_gdf requires gdf_path")
            if spec.gdf_z_origin_m is None:
                raise ValueError("gpt_gdf requires explicit finite gdf_z_origin_m")
            gdf = GdfSource(
                path=str(spec.gdf_path),
                z_origin_m=float(spec.gdf_z_origin_m),  # type: ignore[arg-type]
                time_s=spec.gdf_time_s,
                time_tolerance_s=spec.gdf_time_tolerance_s,
                screen_position_m=spec.gdf_screen_position_m,
                screen_tolerance_m=spec.gdf_screen_tolerance_m,
                normalization=spec.gdf_normalization,
                shape_only=spec.gdf_shape_only,
            )
            return cls(
                energy_keV=spec.energy_keV,
                transverse=PointSpot(),
                longitudinal=PointBunch(),
                rep_rate_hz=spec.rep_rate_hz,
                bunch_charge_pc=spec.bunch_charge_pc,
                gdf=gdf,
            )
        transverse: Transverse
        if spec.transverse is not None:
            if spec.transverse_fwhm_x_mm is not None or spec.transverse_fwhm_y_mm is not None:
                raise ValueError(
                    "transverse policy is incompatible with the legacy transverse_fwhm_x_mm, "
                    "transverse_fwhm_y_mm fields; clear them (they default to a 1 mm spot)"
                )
            transverse = spec.transverse
        elif spec.transverse_fwhm_x_mm is None and spec.transverse_fwhm_y_mm is None:
            transverse = PointSpot()
        elif spec.transverse_fwhm_x_mm is None or spec.transverse_fwhm_y_mm is None:
            raise ValueError("set both transverse spot FWHMs, or neither for a point source")
        else:
            x, y = float(spec.transverse_fwhm_x_mm), float(spec.transverse_fwhm_y_mm)
            transverse = TransverseSpot(x, None if y == x else y)
        flat_bunch = (
            spec.bunch_length_fs is not None
            or spec.long_offsets_fs is not None
            or spec.long_shape != "gaussian"
        )
        longitudinal: Longitudinal
        if spec.longitudinal is not None:
            if flat_bunch:
                raise ValueError(
                    "longitudinal policy is incompatible with legacy bunch_length_fs, "
                    "long_shape, and long_offsets_fs fields"
                )
            longitudinal = spec.longitudinal
        elif spec.long_offsets_fs is not None:
            longitudinal = Offsets(tuple(spec.long_offsets_fs), spec.long_shape)
        elif spec.bunch_length_fs is not None:
            longitudinal = LongitudinalDistribution(
                "gaussian", float(spec.bunch_length_fs), shape=spec.long_shape
            )
        elif flat_bunch:
            raise ValueError("long_shape needs bunch_length_fs or long_offsets_fs")
        else:
            longitudinal = PointBunch()
        return cls(
            energy_keV=spec.energy_keV,
            transverse=transverse,
            longitudinal=longitudinal,
            energy_spread_frac=spec.energy_spread_frac,
            rep_rate_hz=spec.rep_rate_hz,
            bunch_charge_pc=spec.bunch_charge_pc,
            bunch_front_tilt=spec.bunch_front_tilt,
        )


__all__ = [
    "Beam",
    "BunchFrontTilt",
    "GdfSource",
    "Offsets",
    "PointBunch",
    "PointSpot",
    "Spot",
    "TransverseSpot",
]
