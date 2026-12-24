"""Explicit opt-in case/transport adapter for finite-screen optical CTR/CDR.

Unlike the planar-stack optical transition component, this adapter scores an
*independently specified* circular ideal PEC source at the electron entrance.
It neither modifies particle transport nor enters the production dispatcher,
and it does not inherit the case X-ray photon-energy grid or detector model.
The output has forward-vacuum-cone integrated photons/(eV pulse), not a
finite-distance detector signal. Incoherent addition to planar TR on the same
physical interface would double-count the source.

Each adapter accepts an explicit NumPy/CuPy ``xp`` for source generation and
bunch scoring. Omit it for NumPy or pass ``None`` for the active backend.
Crossing extraction, geometry, source laws and formation guards
remain host control; no electron transport or material model is changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..._backend import BACKEND
from ..spectrum.optical_finite_bunch import (
    finite_screen_bunch_band,
    finite_screen_realization_field,
)
from ..spectrum.optical_finite_transport import entrance_pec_screens_from_crossings

if TYPE_CHECKING:
    from ..spectrum.optical_finite_collection import FinitePlaneBunchBand

__all__ = [
    "TransportedPlaneConvergence",
    "case_finite_screen_band",
    "case_finite_screen_realization_field",
    "case_finite_screen_plane_band",
    "case_finite_screen_plane_convergence",
]


def _case_screens(
    case,
    transport,
    source,
    *,
    outer_radius_m,
    inner_radius_m,
    centre_xy_ang,
    time_origin_ang,
    max_angle_rad,
    min_straight_after_ang,
    min_formation_lengths,
    formation_energy_eV,
    formation_theta_max_rad,
):
    from ..spectrum.transition_radiation_crossings import boundary_crossings
    from .transition_emission import case_layers

    count = int(transport["Ne_brem"])
    if count < 1:
        raise ValueError("Ne_brem must be positive for the finite-screen diagnostic")
    case_charge = case.get("bunch_charge_pc")
    if case_charge is not None and not np.isclose(
        float(case_charge), float(source.charge_pC), rtol=1e-12, atol=0.0
    ):
        raise ValueError("optical source charge disagrees with case bunch_charge_pc")
    crossings = boundary_crossings(transport["segs"], case_layers(case))
    # Unlike planar TR, every sampled history must have its own entrance.
    # The adapter never mistakes absent histories for sampled zero fields.
    return entrance_pec_screens_from_crossings(
        crossings,
        n_histories=count,
        outer_radius_m=outer_radius_m,
        inner_radius_m=inner_radius_m,
        centre_xy_ang=centre_xy_ang,
        time_origin_ang=time_origin_ang,
        max_angle_rad=max_angle_rad,
        min_straight_after_ang=min_straight_after_ang,
        min_formation_lengths=min_formation_lengths,
        formation_energy_eV=formation_energy_eV,
        formation_theta_max_rad=formation_theta_max_rad,
    )


def case_finite_screen_band(
    case,
    transport,
    energy_eV,
    *,
    source,
    outer_radius_m: float,
    inner_radius_m: float = 0.0,
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    xp: Any = np,
    theta_max_rad: float,
    theta_min_rad: float = 0.0,
    centre_xy_ang=(0.0, 0.0),
    time_origin_ang: float = 0.0,
    max_angle_rad: float = 1e-3,
    min_straight_after_ang: float | None = None,
    min_formation_lengths: float | None = None,
):
    """Sample transported entrances into an independent ideal PEC diagnostic.

    Optical energies are explicit (no lowered X-ray continuum floor), and
    neither target optical permittivity nor a detector QE is inferred. This
    diagnostic does not account for screen scattering, other radiation,
    finite-distance optical collection, or a radiative energy budget.
    Source weights are indexed by the same ``Ne_brem`` primary histories.
    The bunch normalization is delegated to ``finite_screen_bunch_band``.
    """
    screens = _case_screens(
        case,
        transport,
        source,
        outer_radius_m=outer_radius_m,
        inner_radius_m=inner_radius_m,
        centre_xy_ang=centre_xy_ang,
        time_origin_ang=time_origin_ang,
        max_angle_rad=max_angle_rad,
        min_straight_after_ang=min_straight_after_ang,
        min_formation_lengths=min_formation_lengths,
        formation_energy_eV=(
            float(np.min(np.asarray(energy_eV, dtype=float)))
            if min_formation_lengths is not None
            else None
        ),
        formation_theta_max_rad=theta_max_rad,
    )
    return finite_screen_bunch_band(
        energy_eV,
        screens,
        source=source,
        nx=nx,
        ny=ny,
        dx_m=dx_m,
        dy_m=dy_m,
        xp=BACKEND.xp if xp is None else xp,
        theta_max_rad=theta_max_rad,
        theta_min_rad=theta_min_rad,
    )


def case_finite_screen_realization_field(
    case,
    transport,
    energy_eV: float,
    *,
    source,
    outer_radius_m: float,
    inner_radius_m: float = 0.0,
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    xp: Any = np,
    centre_xy_ang=(0.0, 0.0),
    time_origin_ang: float = 0.0,
    max_angle_rad: float = 1e-3,
    min_straight_after_ang: float | None = None,
    min_formation_lengths: float | None = None,
):
    """Actual N-electron complex spectral source field (realizations only).

    The returned ``ScreenSpectralField`` uses V*s/m and can be propagated by
    the #616 Green/FFT operators. It is **not** the stochastic expectation of
    a macroparticle-sampled bunch; that law is refused by the underlying
    field sum. ``time_origin_ang`` sets the coherent global phase reference.
    """
    screens = _case_screens(
        case,
        transport,
        source,
        outer_radius_m=outer_radius_m,
        inner_radius_m=inner_radius_m,
        centre_xy_ang=centre_xy_ang,
        time_origin_ang=time_origin_ang,
        max_angle_rad=max_angle_rad,
        min_straight_after_ang=min_straight_after_ang,
        min_formation_lengths=min_formation_lengths,
        formation_energy_eV=(float(energy_eV) if min_formation_lengths is not None else None),
        formation_theta_max_rad=np.pi / 2 - 1e-8,
    )
    return finite_screen_realization_field(
        energy_eV,
        screens,
        source=source,
        nx=nx,
        ny=ny,
        dx_m=dx_m,
        dy_m=dy_m,
        xp=BACKEND.xp if xp is None else xp,
    )


def _check_plane_options(energy_eV, source, aperture, *, jones_sp, method, window_rtol, square):
    """Refuse unsupported collection requests before any transport lookup."""
    from ..spectrum.optical_finite_collection import PlaneAcceptance

    if not isinstance(aperture, PlaneAcceptance):
        raise TypeError("aperture must be an explicit PlaneAcceptance")
    if window_rtol is not None:
        if not np.isfinite(window_rtol) or not 0 < window_rtol < 1:
            raise ValueError("window_rtol must lie in (0, 1)")
        if method != "fft":
            raise ValueError("window_rtol applies only to the FFT method")
    if method not in ("fft", "green"):
        raise ValueError("method must be 'fft' or 'green'")
    if (method == "green" or window_rtol is not None) and (
        source.law != "realization" or jones_sp is not None or not square
    ):
        raise ValueError(
            "direct Green flux requires a realization, no Jones filter and square pixels"
        )
    energies = np.asarray(energy_eV, dtype=float)
    if (
        energies.ndim != 1
        or energies.size < 2
        or not np.all(np.isfinite(energies))
        or np.any(energies <= 0)
        or np.any(np.diff(energies) <= 0)
    ):
        raise ValueError("energy_eV must be a strictly increasing positive finite 1-D grid")
    return energies


def case_finite_screen_plane_band(
    case,
    transport,
    energy_eV,
    *,
    source,
    outer_radius_m: float,
    inner_radius_m: float = 0.0,
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    xp: Any = np,
    plane_z_m: float,
    aperture,
    jones_sp=None,
    subpixel_core: bool = False,
    method: Literal["fft", "green"] = "fft",
    window_rtol: float | None = None,
    centre_xy_ang=(0.0, 0.0),
    time_origin_ang: float = 0.0,
    max_angle_rad: float = 1e-3,
    min_straight_after_ang: float | None = None,
    min_formation_lengths: float | None = None,
    formation_theta_max_rad: float | None = None,
):
    """Opt-in transported-primary finite-distance CTR/CDR detector-plane band.

    ``aperture`` must be an explicit ``PlaneAcceptance`` in local PEC vacuum
    coordinates (x, -y, -z relative to the transported entrance face). This
    scorer never infers a detector from the case, or applies material Fresnel
    factors, finite source corrections, or optical QE by default.

    The angular acceptance of a finite detector cannot be inferred solely
    from its centre: an extended radiator drives a distribution of paths.
    Therefore a formation check requires a *user-supplied conservative*
    ``formation_theta_max_rad``; it is not silently identified with an
    aperture centre ray. Source uses #615 physical-population normalization.

    ``method="green"`` collects the summed realization with the non-periodic
    Green sum at the source pitch, so ``nx, ny`` only need to enclose the
    screen. It returns ``None`` for the self, pair and form-factor moments,
    which it does not evaluate. The default ``"fft"`` has a periodic window
    whose error varies irregularly with energy and window size.

    For direct Green collection, subpixel_core=True integrates the singular
    field around each metal intercept before coherent summation. See
    circular_pec_transition_field for geometry and resolution limits.

    With window_rtol in (0, 1), compare each FFT flux to the direct Green
    sum at the same pitch. This checks window bias at the requested nodes
    only, not between them, and not spatial or energy resolution. Both Green
    options support only unfiltered realizations with square pixels.
    """
    from ..spectrum.optical_finite_collection import (
        FinitePlaneBunchBand,
        _configuration,
        finite_screen_bunch_plane_band,
    )

    if subpixel_core and method != "green":
        raise ValueError("subpixel core requires method='green'")
    energies = _check_plane_options(
        energy_eV,
        source,
        aperture,
        jones_sp=jones_sp,
        method=method,
        window_rtol=window_rtol,
        square=dx_m == dy_m,
    )
    if min_formation_lengths is not None and formation_theta_max_rad is None:
        raise ValueError("formation check needs explicit formation_theta_max_rad")
    screens = _case_screens(
        case,
        transport,
        source,
        outer_radius_m=outer_radius_m,
        inner_radius_m=inner_radius_m,
        centre_xy_ang=centre_xy_ang,
        time_origin_ang=time_origin_ang,
        max_angle_rad=max_angle_rad,
        min_straight_after_ang=min_straight_after_ang,
        min_formation_lengths=min_formation_lengths,
        formation_energy_eV=(float(energies[0]) if min_formation_lengths is not None else None),
        formation_theta_max_rad=formation_theta_max_rad,
    )
    xp = BACKEND.xp if xp is None else xp
    grid: dict[str, Any] = dict(nx=nx, ny=ny, dx_m=dx_m, dy_m=dy_m, xp=xp)
    if method == "green":
        grid["subpixel_core"] = subpixel_core
        photons, field = _green_flux(energies, screens, source, plane_z_m, aperture, grid)
        configuration = _configuration(field, plane_z_m, aperture, None)
        configuration["model"] = "finite-pec-detector-plane-green-v1"
        if subpixel_core:
            configuration["sampling"]["source_core"] = "polar-lagrange-v1"
        configuration["sampling"]["detector_pitch_m"] = float(dx_m)
        configuration["sampling"]["fft_boundary"] = "none; direct free-space Green sum"
        configuration["source_delay_spread_s"] = _delay_spread_s(screens)
        return FinitePlaneBunchBand(
            energy_eV=xp.asarray(energies).copy(),
            collected_photons_per_eV_per_pulse=xp.asarray(photons),
            self_photons_per_eV_per_electron=None,
            pair_photons_per_eV_per_electron_pair=None,
            form_factor_squared=None,
            plane_z_m=float(plane_z_m),
            source_record=source.record(),
            polarization="total",
            configuration=configuration,
        )
    band = finite_screen_bunch_plane_band(
        energies,
        screens,
        source=source,
        plane_z_m=plane_z_m,
        aperture=aperture,
        jones_sp=jones_sp,
        **grid,
    )
    if window_rtol is not None:
        band.configuration["window_check"] = _check_window(
            band, energies, screens, source, aperture, window_rtol, grid
        )
    return band


def _delay_spread_s(screens):
    """Bound the emission delay between any two histories at one detector point.

    Sum of the arrival-time range and the light travel time across the
    bounding box of the intercepts.
    """
    from ..spectrum.optical_finite_screen import _C_M_S

    x, y, t = (
        np.ptp([getattr(screen, name) for screen in screens])
        for name in ("electron_x_m", "electron_y_m", "arrival_time_s")
    )
    return float(t + np.hypot(x, y) / _C_M_S)


def _green_flux(energies, screens, source, plane_z_m, aperture, grid):
    """Non-periodic photons/eV of the summed realization, and its last field."""
    from ..spectrum.optical_finite_collection import collect_screen_green

    photons, field = [], None
    for energy in energies:
        field = finite_screen_realization_field(energy, screens, source=source, **grid)
        photons.append(
            collect_screen_green(
                field,
                plane_z_m=plane_z_m,
                aperture=aperture,
                pitch_m=field.dx_m,
                max_interactions=65536,
            ).photons_per_eV
        )
    return np.array(photons), field


def _check_window(band, energies, screens, source, aperture, rtol, grid):
    """Check the realized bunch against non-periodic propagation at each node."""
    errors = []
    for energy, estimate in zip(energies, band.collected_photons_per_eV_per_pulse, strict=True):
        flux, _ = _green_flux([energy], screens, source, band.plane_z_m, aperture, grid)
        reference = float(flux[0])
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError(f"FFT window check needs positive finite Green flux at {energy:g} eV")
        error = abs(float(estimate) / reference - 1)
        if not np.isfinite(error) or error > rtol:
            raise ValueError(
                f"FFT window error at {energy:g} eV relative to direct Green flux "
                f"is {error:.6g} (limit {rtol:g})"
            )
        errors.append(error)
    return {
        "reference": "direct Green, matched pitch",
        "rtol": float(rtol),
        "relative_errors": errors,
    }


@dataclass(frozen=True, eq=False)
class TransportedPlaneConvergence:
    """Separate pitch and energy-node refinement of one transported band.

    ``band`` is the direct Green band on the finest energy grid at the *base*
    pitch. ``pitch_rows`` are ``(dx_m, J per pulse)`` on the base
    energy nodes and ``energy_rows`` are ``(nodes, J per pulse)`` at the base
    pitch. Energies are trapezoidal, as in the pulse-energy detector.

    ``pitch_pointwise_change`` is the largest photons/eV change between any
    two consecutive pitches, relative to the peak of the finer spectrum.
    ``energy_relative_change`` is the largest change of the integrated pulse
    energy between consecutive node counts. ``energy_phase_step_rad`` is the
    largest interference phase between any two histories across one step of
    the finest energy grid. The axes are not combined into a total error, and
    ``band`` can differ from the finest pitch by the sum of the pitch steps.
    """

    band: FinitePlaneBunchBand
    pitch_rows: tuple[tuple[float, float], ...]
    energy_rows: tuple[tuple[int, float], ...]
    pitch_pointwise_change: float
    energy_relative_change: float
    energy_phase_step_rad: float
    pitch_rtol: float
    energy_rtol: float

    @property
    def converged(self) -> bool:
        """Both axes within tolerance and the bunch interference resolved.

        Needs two refinements per axis. The point-sampled electron core makes
        the pitch axis non-monotone, so one small step can understate its
        error. The phase step must not exceed pi/4. Otherwise nested nodes can
        all land on the same interference phase and agree on a wrong integral.
        This is a numerical diagnostic, not a bound on the total error.
        """
        return (
            min(len(self.pitch_rows), len(self.energy_rows)) >= 3
            and self.pitch_pointwise_change <= self.pitch_rtol
            and self.energy_relative_change <= self.energy_rtol
            and self.energy_phase_step_rad <= np.pi / 4
        )


def _with_midpoints(energies):
    refined = np.empty(2 * energies.size - 1)
    refined[::2] = energies
    refined[1::2] = 0.5 * (energies[:-1] + energies[1:])
    return refined


def case_finite_screen_plane_convergence(
    case,
    transport,
    energy_eV,
    *,
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    pitch_rtol: float,
    energy_rtol: float,
    refinements: int = 2,
    **options,
) -> TransportedPlaneConvergence:
    """Refine pitch and energy nodes of a transported direct Green band.

    Each pitch step halves ``dx_m, dy_m`` and doubles ``nx, ny``, refining
    source and detector pixels together. Each energy step inserts midpoints.
    ``options`` go unchanged to :func:`case_finite_screen_plane_band`, so the
    same histories and phases are scored at every level. The Green method is
    fixed because it has no periodic window. FFT window errors vary
    irregularly with energy, which would mix that error into both axes.

    Unconverged steps are reported by ``converged`` rather than raised.
    History count, transport and source model errors are outside this check.
    With default point sampling, off-centre electrons need pixels well below
    ``gamma v / omega`` (68 nm at
    30 keV and 1 eV). At 100 nm their flux error is typically of order one.
    Cost is source pixels times aperture pixels per energy, so each pitch
    step multiplies it by 16.

    Validation: optical-wavefront-propagation
    """
    from ..spectrum.optical_finite_convergence import _MAX_GRID, _pointwise, _relative_change
    from ..spectrum.optical_finite_screen import _E_CHARGE_C, _HBAR_EV_S

    if not isinstance(refinements, int) or isinstance(refinements, bool) or refinements < 1:
        raise ValueError("refinements must be a positive integer")
    for name, rtol in (
        ("pitch_rtol", pitch_rtol),
        ("energy_rtol", energy_rtol),
    ):
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError(f"{name} must lie in (0, 1)")
    if max(nx, ny) * 2**refinements > _MAX_GRID:
        raise ValueError(f"refined grid exceeds {_MAX_GRID} pixels per side")
    base = np.asarray(energy_eV, dtype=float)
    if base.ndim != 1 or base.size < 2:
        raise ValueError("energy_eV must be a 1-D grid with at least two nodes")
    finest = base
    for _ in range(refinements):
        finest = _with_midpoints(finest)

    def score(energies, factor):
        return case_finite_screen_plane_band(
            case,
            transport,
            energies,
            nx=nx * factor,
            ny=ny * factor,
            dx_m=dx_m / factor,
            dy_m=dy_m / factor,
            method="green",
            **options,
        )

    def joules(energies, photons):
        return float(np.trapezoid(photons * energies, energies)) * _E_CHARGE_C

    band = score(finest, 1)
    photons = np.asarray(BACKEND.to_cpu(band.collected_photons_per_eV_per_pulse))
    energy_rows = []
    for level in range(refinements + 1):
        nodes = slice(None, None, 2 ** (refinements - level))
        energy_rows.append((finest[nodes].size, joules(finest[nodes], photons[nodes])))
    spectra = [photons[:: 2**refinements]]
    for level in range(1, refinements + 1):
        refined = score(base, 2**level)
        spectra.append(np.asarray(BACKEND.to_cpu(refined.collected_photons_per_eV_per_pulse)))
    return TransportedPlaneConvergence(
        band=band,
        pitch_rows=tuple(
            (float(dx_m) / 2**level, joules(base, values)) for level, values in enumerate(spectra)
        ),
        energy_rows=tuple(energy_rows),
        pitch_pointwise_change=_pointwise(spectra),
        energy_relative_change=max(
            _relative_change(energy_rows[: level + 1]) for level in range(1, refinements + 1)
        ),
        energy_phase_step_rad=float(np.max(np.diff(finest)))
        * band.configuration["source_delay_spread_s"]
        / _HBAR_EV_S,
        pitch_rtol=float(pitch_rtol),
        energy_rtol=float(energy_rtol),
    )
