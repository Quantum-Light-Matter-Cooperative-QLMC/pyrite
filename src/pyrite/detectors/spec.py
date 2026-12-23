"""Detector acceptance, photon-energy binning, and read-time scoring."""

import math
import warnings
import weakref
from dataclasses import InitVar, dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .._energy_bins import EnergyBins as EnergyBins
from .._units import normalize_unit, reject_quantity
from .._util.spec_defaults import UNSET as _UNSET
from .._util.spec_defaults import _Unset
from ..config.response_numerics import Timepix3ResponseNumerics
from ._tabulated import TabulatedEfficiency
from .acceptance import (
    AngularAcceptance,
    SensorAcceptance,
    SlitAcceptance,
    _explicit_angular_quantity,
)

if TYPE_CHECKING:
    from pint import Quantity

_DETECTOR_RESPONSES: dict[int, tuple[weakref.ReferenceType, object | None]] = {}


def _remember_response(detector, response) -> None:
    identity = id(detector)

    def discard(reference) -> None:
        stored = _DETECTOR_RESPONSES.get(identity)
        if stored is not None and stored[0] is reference:
            _DETECTOR_RESPONSES.pop(identity, None)

    reference = weakref.ref(detector, discard)
    _DETECTOR_RESPONSES[identity] = (reference, response)


def _restore_detector(observation_angle_deg, acceptance, response, legacy_acceptance):
    return Detector(
        observation_angle_deg,
        acceptance=acceptance,
        response=response,
        _legacy_acceptance=legacy_acceptance,
    )


def _number(name: str, value: object, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < minimum or (maximum is not None and number > maximum):
        upper = "" if maximum is None else f" and <= {maximum:g}"
        raise ValueError(f"{name} must be >= {minimum:g}{upper}")
    return number


def _positive_optional(name: str, value: object | None) -> float | None:
    if value is None:
        return None
    number = _number(name, value, minimum=0.0)
    if number == 0.0:
        raise ValueError(f"{name} must be positive")
    return number


class DetectorResponse(Protocol):
    """Read-time detector response consumed by :meth:`Detector.score`."""

    def score(
        self,
        energy_eV: np.ndarray,
        intrinsic_density: np.ndarray,
        *,
        fwhm_eV: float | None,
        scale: float,
    ) -> np.ndarray: ...


class NativeBinnedResponse(DetectorResponse, Protocol):
    """Optional measured-energy-bin capability for photon-counting responses.

    ``native_score`` consumes an intrinsic differential photon density on an
    ascending incident-energy axis in eV. The last input dimension equals the
    energy-axis length. The output is event *mass*, not density: its last
    dimension matches the returned half-open measured-energy bin edges in eV.
    Its leading batch dimensions and ``scale`` normalization are preserved.
    Implementations may redistribute or lose incident events physically.
    This contract does not imply an event-level digitizer.
    """

    def native_score(
        self,
        energy_eV: np.ndarray,
        intrinsic_density: np.ndarray,
        *,
        scale: float = 1.0,
    ) -> "NativeSpectrum": ...


@dataclass(frozen=True)
class NativeSpectrum:
    """Measured event mass on explicit native half-open energy bins.

    ``events`` may have arbitrary leading batch dimensions; its last dimension
    corresponds to ``edges_eV`` intervals. Values retain the caller's leading
    normalization, for example events per incident electron.
    """

    edges_eV: np.ndarray
    events: np.ndarray

    def __post_init__(self) -> None:
        edges = np.asarray(self.edges_eV, dtype=float)
        events = np.asarray(self.events, dtype=float)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("NativeSpectrum.edges_eV requires at least two edges")
        if not np.all(np.isfinite(edges)) or np.any(edges < 0.0):
            raise ValueError("NativeSpectrum.edges_eV must be finite and nonnegative")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("NativeSpectrum.edges_eV must be strictly increasing")
        if events.ndim == 0 or events.shape[-1] != edges.size - 1:
            raise ValueError("NativeSpectrum.events last dimension must match its bins")
        if not np.all(np.isfinite(events)) or np.any(events < 0.0):
            raise ValueError("NativeSpectrum.events must be finite and nonnegative")
        edges.setflags(write=False)
        events.setflags(write=False)
        object.__setattr__(self, "edges_eV", edges)
        object.__setattr__(self, "events", events)


def _sample_edges(energy_eV: np.ndarray) -> np.ndarray:
    energy = np.asarray(energy_eV, dtype=float)
    if energy.ndim != 1 or energy.size < 2:
        raise ValueError("native response energy_eV requires at least two samples")
    if not np.all(np.isfinite(energy)) or np.any(energy < 0.0) or np.any(np.diff(energy) <= 0.0):
        raise ValueError("native response energy_eV must be finite, nonnegative, and increasing")
    midpoints = 0.5 * (energy[:-1] + energy[1:])
    first = max(0.0, energy[0] - 0.5 * (energy[1] - energy[0]))
    last = energy[-1] + 0.5 * (energy[-1] - energy[-2])
    return np.concatenate(([first], midpoints, [last]))


def _native_density(energy_eV, intrinsic_density, *, scale: float) -> NativeSpectrum:
    edges = _sample_edges(np.asarray(energy_eV, dtype=float))
    density = np.asarray(intrinsic_density, dtype=float)
    if density.ndim == 0 or density.shape[-1] != edges.size - 1:
        raise ValueError("intrinsic_density last dimension must match energy_eV")
    if not np.all(np.isfinite(density)) or np.any(density < 0.0):
        raise ValueError("native response intrinsic_density must be finite and nonnegative")
    return NativeSpectrum(edges, density * np.diff(edges) * float(scale))


@dataclass(frozen=True)
class IdealPhotonCounter:
    """Explicit unit-efficiency, energy-preserving photon-event response.

    This is a mathematical reference response, not calibrated hardware. One
    accepted photon remains one measured event at the same energy.

    Validation: ideal-counter-native-mass
    """

    def score(self, energy_eV, intrinsic_density, *, fwhm_eV, scale):
        del energy_eV, fwhm_eV
        return np.asarray(intrinsic_density) * scale

    def native_score(self, energy_eV, intrinsic_density, *, scale=1.0) -> NativeSpectrum:
        """Integrate accepted density into energy-preserving native bins."""
        return _native_density(energy_eV, intrinsic_density, scale=scale)


@dataclass(frozen=True)
class Timepix3:
    """Timepix3 response configuration.

    ``thickness_um`` is the one formerly inert detector field with an existing
    physical consumer. The forward-model equations remain in
    :mod:`pyrite.detectors.timepix_response`.

    Parameters
    ----------
    thickness_um
        Active silicon thickness in micrometres; ``None`` uses hardware default.
    bias_v
        Sensor bias in volts; ``None`` uses hardware default.
    numerics
        Optional ``Timepix3ResponseNumerics`` grouped numerical policy. The
        original flat fields remain accepted for compatibility.
    dE_mc, dE_out
        Numerical response-input and measured-output histogram widths in eV,
        finite and positive. The flat fields are numeric-only and refuse Pint
        quantities; pass quantities through ``numerics`` instead.
        They approximate continuous recorded energies, not ADC/ToT quantization
        or the acquisition reporting bins.
    n_mc
        Simulated photons per coarse input energy.
    seed
        Response-matrix random seed.

    Notes
    -----
    Validation: detector-timepix
    """

    thickness_um: float | None = None
    bias_v: float | None = None
    dE_mc: float = 50.0
    dE_out: float = 25.0
    n_mc: int = 60000
    seed: int = 0
    # Configuration-only InitVar: the original four numerical dataclass fields
    # stay unchanged for pickle, asdict, response digests and checkpoint replay.
    numerics: InitVar[Timepix3ResponseNumerics | None] = None

    def __post_init__(self, numerics: Timepix3ResponseNumerics | None) -> None:
        # Unit-bearing sensor conditions normalize before constructing response
        # or identity. Ordinary historical numeric values stay bit-identical.
        for name, unit, expected in (("thickness_um", "um", "length"), ("bias_v", "V", "voltage")):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    normalize_unit(
                        value,
                        unit,
                        field=f"Timepix3.{name}",
                        expected=expected,
                    ),
                )
        for name in ("dE_mc", "dE_out"):
            reject_quantity(getattr(self, name), field=f"Timepix3.{name}", unit="eV")
        if numerics is None:
            # Flat fields get the grouped policy's finite/positive validation
            # without replacing the caller's stored values or response identity.
            Timepix3ResponseNumerics(self.dE_mc, self.dE_out, self.n_mc, self.seed)
            return
        if not isinstance(numerics, Timepix3ResponseNumerics):
            raise TypeError("Timepix3.numerics must be a Timepix3ResponseNumerics")
        for name, default in (("dE_mc", 50.0), ("dE_out", 25.0), ("n_mc", 60000), ("seed", 0)):
            previous = getattr(self, name)
            requested = getattr(numerics, name)
            if previous != default and previous != requested:
                raise ValueError(f"Timepix3.{name} conflicts with numerics.{name}")
            object.__setattr__(self, name, requested)

    @property
    def response_numerics(self) -> Timepix3ResponseNumerics:
        """Read the normalized policy, without adding it to response identity."""
        return Timepix3ResponseNumerics(self.dE_mc, self.dE_out, self.n_mc, self.seed)

    def score(self, energy_eV, intrinsic_density, *, fwhm_eV, scale):
        from .timepix_response import get_response

        incident = np.asarray(intrinsic_density) * scale
        return get_response(
            energy_eV,
            dE_mc=self.dE_mc,
            dE_out=self.dE_out,
            n_mc=self.n_mc,
            seed=self.seed,
            thickness_um=self.thickness_um,
            bias_v=self.bias_v,
        ).apply(incident)

    def native_score(self, energy_eV, intrinsic_density, *, scale=1.0) -> NativeSpectrum:
        """Apply the clustered-event response on its native measured bins."""
        from .timepix_response import get_response

        incident = np.asarray(intrinsic_density) * scale
        response = get_response(
            energy_eV,
            dE_mc=self.dE_mc,
            dE_out=self.dE_out,
            n_mc=self.n_mc,
            seed=self.seed,
            thickness_um=self.thickness_um,
            bias_v=self.bias_v,
        )
        return NativeSpectrum(response.out_edges_eV, response.apply_native(incident))


@dataclass(frozen=True)
class EagleXO:
    """Configure the Eagle XO response forward model.

    Parameters
    ----------
    coating
        Entrance coating, ``"BN"`` or ``"BEN"``.
    resolve_energy
        Apply photon-counting energy blur after quantum efficiency.
    n_pix
        Pixels in one photon cluster for the read-noise contribution.

    Notes
    -----
    Validation: detector-eaglexo
    """

    coating: str = "BN"
    resolve_energy: bool = False
    n_pix: int = 4

    def score(self, energy_eV, intrinsic_density, *, fwhm_eV, scale):
        from .eaglexo_response import get_response

        incident = np.asarray(intrinsic_density) * scale
        return get_response(
            energy_eV,
            coating=self.coating,
            resolve_energy=self.resolve_energy,
            n_pix=self.n_pix,
        ).apply(incident)


@dataclass(frozen=True)
class AlexS:
    """Configure the greateyes ALEX-s charge-integrating CCD response.

    :meth:`score` returns the expected ADU density per eV,
    ``density * scale * QE(E) * E / 3.66 eV * gain``: integrated over energy it
    is the noise-free signal in ADU before dark charge, full-well clipping and
    read noise, which act on a whole frame through
    :func:`pyrite.detectors.alexs_response.alexs_frame`. The response is
    charge-integrating, so it has no native measured-energy bins and cannot
    drive a photon-counting acquisition.

    Parameters
    ----------
    sensor_format
        ``(columns, rows)`` usable pixels; the 2k512 has ``(2048, 515)``.
    readout_rate_hz
        Datasheet readout rate (50 kHz, 1 MHz or 3 MHz); selects read noise.
    gain_mode
        ``"standard"`` (1 ADU/e-) or ``"high-capacity"`` (0.34 ADU/e-).
    sensor_code
        Vendor sensor designation, display and identity only.
    qe
        Tabulated quantum efficiency (the catalog ``qe_curve``). ``None`` uses
        the Beer-Lambert fallback with the datasheet 15 um epitaxial layer.
        The curve values are dataclass fields, so they enter response identity.

    Validation: alexs-adu-conversion
    """

    sensor_format: tuple[int, int] = (2048, 515)
    readout_rate_hz: float = 1.0e6
    gain_mode: str = "standard"
    sensor_code: str = "BI UV1"
    qe: TabulatedEfficiency | None = None

    def __post_init__(self) -> None:
        from .alexs_response import gain_adu_per_e, read_noise_e

        columns, rows = (int(item) for item in self.sensor_format)
        if columns <= 0 or rows <= 0:
            raise ValueError("AlexS.sensor_format must be two positive integers")
        object.__setattr__(self, "sensor_format", (columns, rows))
        object.__setattr__(self, "readout_rate_hz", float(self.readout_rate_hz))
        read_noise_e(self.readout_rate_hz)
        gain_adu_per_e(self.gain_mode)
        if self.qe is not None and not isinstance(self.qe, TabulatedEfficiency):
            raise TypeError("AlexS.qe must be a TabulatedEfficiency or None")

    @property
    def gain_adu_per_e(self) -> float:
        """ADC gain [ADU per electron] of the selected gain mode."""
        from .alexs_response import gain_adu_per_e

        return gain_adu_per_e(self.gain_mode)

    def score(self, energy_eV, intrinsic_density, *, fwhm_eV, scale):
        from .alexs_response import quantum_efficiency, signal_electrons

        del fwhm_eV
        E = np.asarray(energy_eV, dtype=float)
        photons = np.asarray(intrinsic_density) * scale
        electrons = signal_electrons(E, photons, quantum_efficiency(E, self.qe))
        return electrons * self.gain_adu_per_e


@dataclass(frozen=True)
class LegacyEDS:
    """Configure the historical EDS compatibility response.

    Parameters
    ----------
    apply_qe
        Apply the historical polymer/aluminium/silicon efficiency curve.
    convolve
        Apply a Gaussian energy blur; scoring then requires ``fwhm_eV``.

    Notes
    -----
    Validation: eds-window-efficiency, detector-gaussian-blur
    """

    apply_qe: bool = False
    convolve: bool = False

    def score(self, energy_eV, intrinsic_density, *, fwhm_eV, scale):
        scored = np.asarray(intrinsic_density)
        if self.apply_qe:
            from .response import detector_efficiency

            scored = scored * detector_efficiency(energy_eV)
        if self.convolve:
            if fwhm_eV is None:
                raise ValueError("LegacyEDS convolution requires fwhm_eV")
            from .response import convolve_detector

            scored = convolve_detector(energy_eV, scored, fwhm_eV)
        return scored * scale


@dataclass(frozen=True, init=False)
class Detector:
    """One detector's acceptance and read-time response.

    Stored source arrays remain response-free. :meth:`score` applies the response
    only when results are read, so the same transport can be rescored. A
    ``None`` response is the identity apart from the acceptance ``scale``.

    Parameters
    ----------
    observation_angle_deg
        Legacy numeric polar observation angle from the beam axis in degrees.
    observation_angle
        Keyword-only Pint angular quantity; conflicts with an explicit
        ``observation_angle_deg`` (including a positional angle). Read-back
        uses a fresh degree quantity and ``with_observation_angle`` replaces it.
    acceptance
        AngularAcceptance, SensorAcceptance or SlitAcceptance. Resolved full spans in degrees
        and solid angle in sr are available as read-only attributes. None
        retains the profile/material defaults.
    response
        Optional object implementing read-time ``score``.
    """

    observation_angle_deg: float = 90.0
    polar_acceptance_deg: float | None = field(default=None, init=False)
    solid_angle_sr: float | None = field(default=None, init=False)
    azimuthal_acceptance_deg: float | None = field(default=None, init=False, compare=False)
    acceptance: AngularAcceptance | SensorAcceptance | SlitAcceptance | None = field(
        default=None, kw_only=True, compare=False
    )
    _legacy_acceptance: tuple[float | None, float | None] = field(
        default=(None, None), repr=False, compare=False, kw_only=True
    )
    response: InitVar[DetectorResponse | None] = None

    def __init__(
        self,
        observation_angle_deg: float | _Unset = _UNSET,
        *,
        observation_angle: object = _UNSET,
        acceptance: AngularAcceptance | SensorAcceptance | SlitAcceptance | None = None,
        response: DetectorResponse | None = None,
        _legacy_acceptance: tuple[float | None, float | None] = (None, None),
    ) -> None:
        if observation_angle is not _UNSET:
            if observation_angle_deg is not _UNSET:
                raise TypeError(
                    "Detector received both observation_angle_deg and observation_angle"
                )
            observation_angle_deg = _explicit_angular_quantity(
                observation_angle,
                field="Detector.observation_angle",
                unit="degree",
                kind="angle",
                maximum=180.0,
                positive=False,
            )
        elif observation_angle_deg is _UNSET:
            observation_angle_deg = 90.0
        if acceptance is not None and not isinstance(
            acceptance, (AngularAcceptance, SensorAcceptance, SlitAcceptance)
        ):
            raise TypeError(
                "acceptance must be AngularAcceptance, SensorAcceptance or SlitAcceptance"
            )
        polar, omega = _legacy_acceptance
        object.__setattr__(self, "observation_angle_deg", observation_angle_deg)
        object.__setattr__(self, "polar_acceptance_deg", polar)
        object.__setattr__(self, "solid_angle_sr", omega)
        object.__setattr__(self, "azimuthal_acceptance_deg", None)
        object.__setattr__(self, "acceptance", acceptance)
        object.__setattr__(
            self, "_legacy_acceptance", _legacy_acceptance if acceptance is None else (None, None)
        )
        _remember_response(self, response)
        self.__post_init__(response)

    @property
    def observation_angle(self) -> "Quantity":
        """Fresh polar observation angle in degrees, independent of input units."""
        from ..units import Q_

        return Q_(self.observation_angle_deg, "degree")

    def with_observation_angle(self, observation_angle: object) -> "Detector":
        """Return a detector at another polar angle, retaining response and acceptance."""
        value = _explicit_angular_quantity(
            observation_angle,
            field="Detector.observation_angle",
            unit="degree",
            kind="angle",
            maximum=180.0,
            positive=False,
        )
        return Detector(
            value,
            acceptance=self.acceptance,
            response=self.response,
            _legacy_acceptance=self._legacy_acceptance,
        )

    def _resolve_acceptance(
        self, acceptance: AngularAcceptance | SensorAcceptance | SlitAcceptance
    ) -> None:
        polar, azimuthal, omega = (
            acceptance.resolve(self.observation_angle_deg)
            if isinstance(acceptance, AngularAcceptance)
            else acceptance.resolve()
        )
        object.__setattr__(self, "polar_acceptance_deg", polar)
        object.__setattr__(self, "azimuthal_acceptance_deg", azimuthal)
        object.__setattr__(self, "solid_angle_sr", omega)

    def __post_init__(self, response: DetectorResponse | None) -> None:
        observation_angle = normalize_unit(
            self.observation_angle_deg,
            "degree",
            field="Detector.observation_angle_deg",
            expected="angle",
            kind="angle",
        )
        object.__setattr__(
            self,
            "observation_angle_deg",
            _number(
                "observation_angle_deg",
                observation_angle,
                minimum=0.0,
                maximum=180.0,
            ),
        )
        polar = normalize_unit(
            self.polar_acceptance_deg,
            "degree",
            field="Detector.polar_acceptance_deg",
            expected="angle",
            kind="angle",
        )
        acceptance = _positive_optional("polar_acceptance_deg", polar)
        if acceptance is not None and acceptance > 180.0:
            raise ValueError("polar_acceptance_deg is a full polar span and must be <= 180 degrees")
        object.__setattr__(self, "polar_acceptance_deg", acceptance)
        solid_angle_value = normalize_unit(
            self.solid_angle_sr,
            "steradian",
            field="Detector.solid_angle_sr",
            expected="solid angle",
            kind="solid_angle",
        )
        solid_angle = _positive_optional("solid_angle_sr", solid_angle_value)
        if solid_angle is not None and solid_angle > 4.0 * math.pi:
            raise ValueError("solid_angle_sr must be <= 4*pi sr")
        object.__setattr__(self, "solid_angle_sr", solid_angle)
        if self.acceptance is not None:
            self._resolve_acceptance(self.acceptance)
        if response is not None and not hasattr(response, "score"):
            raise TypeError("response must implement score()")

    def score(
        self,
        energy_eV: np.ndarray,
        intrinsic_density: np.ndarray,
        *,
        fwhm_eV: float | None = None,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Score a response-free source density without mutating stored data.

        Parameters
        ----------
        energy_eV
            Photon-energy coordinate in eV.
        intrinsic_density
            Response-free source density on ``energy_eV``.
        fwhm_eV
            Optional detector-resolution override in eV.
        scale
            Multiplicative acceptance or rate scale.

        Returns
        -------
        numpy.ndarray
            Scored density in the input density's scaled units.
        """
        if self.response is None:
            return np.asarray(intrinsic_density) * scale
        return self.response.score(
            np.asarray(energy_eV),
            np.asarray(intrinsic_density),
            fwhm_eV=fwhm_eV,
            scale=scale,
        )

    def native_score(
        self,
        energy_eV: np.ndarray,
        intrinsic_density: np.ndarray,
        *,
        scale: float = 1.0,
    ) -> NativeSpectrum:
        """Return event mass on the response's explicit native measured bins."""
        if self.response is None:
            raise ValueError("native scoring requires an explicit detector response")
        scorer = getattr(self.response, "native_score", None)
        if scorer is None:
            raise NotImplementedError(
                f"{type(self.response).__name__} does not expose native measured bins"
            )
        result = scorer(
            np.asarray(energy_eV),
            np.asarray(intrinsic_density),
            scale=scale,
        )
        if not isinstance(result, NativeSpectrum):
            raise TypeError("response native_score() must return NativeSpectrum")
        return result

    def __getattr__(self, name: str):
        if name != "response":
            raise AttributeError(name)
        stored = _DETECTOR_RESPONSES.get(id(self))
        return None if stored is None or stored[0]() is not self else stored[1]

    def __reduce__(self):
        return (
            _restore_detector,
            (
                self.observation_angle_deg,
                self.acceptance,
                self.response,
                self._legacy_acceptance,
            ),
        )


delattr(Detector, "response")


def _restore_point_detector(observation_angle_deg, response):
    return PointDetector(observation_angle_deg, response=response)


class PointDetector(Detector):
    """Ideal point observer: one direction, no angular acceptance.

    Source arrays are scored along the single observation direction, in
    photons per incident electron per eV per sr, with no averaging over an
    aperture. ``polar_acceptance_deg``, ``azimuthal_acceptance_deg`` and
    ``solid_angle_sr`` are zero, so there is no counting scale: use it for
    source densities, not detected counts. Models that are validated for one
    direction only (the axial fibre source, on axis) require it.

    Parameters
    ----------
    observation_angle_deg
        Polar observation angle from the beam axis in degrees (default 0, on
        the beam axis).
    observation_angle
        Keyword-only Pint angular quantity; conflicts with an explicit
        ``observation_angle_deg``.
    response
        Optional object implementing read-time ``score``.
    """

    def __init__(
        self,
        observation_angle_deg: float | _Unset = _UNSET,
        *,
        observation_angle: object = _UNSET,
        acceptance: None = None,
        response: DetectorResponse | None = None,
        _legacy_acceptance: tuple[float | None, float | None] = (None, None),
    ) -> None:
        if acceptance is not None or tuple(_legacy_acceptance) not in ((None, None), (0.0, 0.0)):
            raise TypeError("PointDetector has no angular acceptance; use Detector for one")
        if observation_angle_deg is _UNSET and observation_angle is _UNSET:
            observation_angle_deg = 0.0
        super().__init__(
            observation_angle_deg, observation_angle=observation_angle, response=response
        )
        for name in ("polar_acceptance_deg", "azimuthal_acceptance_deg", "solid_angle_sr"):
            object.__setattr__(self, name, 0.0)

    def with_observation_angle(self, observation_angle: object) -> "PointDetector":
        """Return a point detector at another polar angle, retaining the response."""
        return PointDetector(observation_angle=observation_angle, response=self.response)

    def __reduce__(self):
        return (_restore_point_detector, (self.observation_angle_deg, self.response))


class DetectorSpec(Detector):
    """Deprecated compatibility spelling for :class:`Detector`."""

    def __new__(cls, *args, **kwargs):
        warnings.warn(
            "DetectorSpec is deprecated; use Detector",
            DeprecationWarning,
            stacklevel=2,
        )
        return super().__new__(cls)
