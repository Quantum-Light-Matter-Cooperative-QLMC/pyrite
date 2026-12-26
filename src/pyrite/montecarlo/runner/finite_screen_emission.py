"""Explicit opt-in case/transport adapter for finite-screen optical CTR/CDR.

Unlike the planar-stack optical transition component, this adapter scores an
*independently specified* circular ideal PEC source at the electron entrance.
Single-case dispatch can return a separate direct Green disc or aperture observation.
It uses its own optical grid and aperture and leaves transport unchanged.
Incoherent addition to planar TR on the same
physical interface would double-count the source.

Each adapter accepts an explicit NumPy/CuPy ``xp`` for source generation and
bunch scoring. Omit it for NumPy or pass ``None`` for the active backend.
Crossing extraction, geometry, source laws and formation guards
remain host control; no electron transport or material model is changed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..._backend import BACKEND, array_namespace
from ..spectrum.optical_finite_bunch import (
    finite_screen_bunch_band,
    finite_screen_realization_field,
)
from ..spectrum.optical_finite_transport import (
    _check_gap,
    _pec_screens,
)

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
    upstream_gap_ang=None,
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
    records = transport["segs"]
    if upstream_gap_ang is None:
        records = boundary_crossings(records, case_layers(case))
    return _pec_screens(
        records,
        upstream_gap_ang=upstream_gap_ang,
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
    upstream_gap_ang: float | None = None,
    subpixel_core: bool = False,
    detector_pitch_m: float | None = None,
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

    For a separate annulus upstream of the slab, set upstream_gap_ang
    to the positive vacuum separation in Angstroms. The direct Green
    method uses incident launch snapshots, including slab misses. Each
    primary must pass through the hole. Measure plane_z_m from the annulus.

    The angular acceptance of a finite detector cannot be inferred solely
    from its centre: an extended radiator drives a distribution of paths.
    Therefore a formation check requires a *user-supplied conservative*
    ``formation_theta_max_rad``; it is not silently identified with an
    aperture centre ray. Source uses #615 physical-population normalization.

    ``method="green"`` collects the summed realization with the non-periodic
    Green sum at detector_pitch_m (defaults to the source pitch), so ``nx, ny`` only need to enclose the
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

    if upstream_gap_ang is not None and (method != "green" or subpixel_core):
        raise ValueError("upstream aperture requires point-sampled direct Green collection")
    if detector_pitch_m is not None and method != "green":
        raise ValueError("detector_pitch_m requires method='green'")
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
        upstream_gap_ang=upstream_gap_ang,
    )
    xp = BACKEND.xp if xp is None else xp
    grid: dict[str, Any] = dict(nx=nx, ny=ny, dx_m=dx_m, dy_m=dy_m, xp=xp)
    if method == "green":
        grid["subpixel_core"] = subpixel_core
        pitch = dx_m if detector_pitch_m is None else detector_pitch_m
        photons, field = _green_flux(energies, screens, source, plane_z_m, aperture, grid, pitch)
        configuration = _configuration(field, plane_z_m, aperture, None)
        configuration["model"] = "finite-pec-detector-plane-green-v1"
        if subpixel_core:
            configuration["sampling"]["source_core"] = "polar-lagrange-v1"
        configuration["screen"] = dict(
            upstream_gap_ang=None if upstream_gap_ang is None else float(upstream_gap_ang),
            inner_radius_m=float(inner_radius_m),
            outer_radius_m=float(outer_radius_m),
            centre_xy_ang=list(map(float, centre_xy_ang)),
            histories="primary launch snapshots"
            if upstream_gap_ang is not None
            else "entrance crossings",
        )
        configuration["sampling"]["detector_pitch_m"] = float(pitch)
        configuration["sampling"]["fft_boundary"] = "none; direct free-space Green sum"
        configuration["source_delay_spread_s"] = _delay_spread_s(screens)
        configuration["green_delay_spread_s"] = max(
            configuration["source_delay_spread_s"],
            _green_delay_spread_s(screens, plane_z_m, aperture, pitch),
        )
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


def _green_delay_spread_s(screens, z, aperture, pitch):
    """Bound relative source and propagation delays at a common detector point.

    The uniform-motion Fourier phase at transverse position s has delay
    t + beta_xy dot (s - intercept) / (c |beta|²). Bound that linear
    term on the outer disc separately from the outgoing Maxwell Green path.
    At normal incidence with a fixed aperture, only the arrival spread
    remains as z tends to infinity.
    This also covers polar samples deposited onto different metal nodes.

    Validation: optical-wavefront-propagation
    """
    from ..spectrum.optical_finite_screen import _C_M_S

    radius = screens[0].outer_radius_m
    inner = screens[0].inner_radius_m
    origin = screens[0].arrival_time_s
    low, high = np.inf, -np.inf
    for screen in screens:
        beta = screen.beta_xyz
        slope = beta[:2] / (_C_M_S * (beta @ beta))
        center = (screen.arrival_time_s - origin) - slope @ [
            screen.electron_x_m,
            screen.electron_y_m,
        ]
        half = radius * np.linalg.norm(slope)
        low = min(low, center - half)
        high = max(high, center + half)

    # A partially covered pixel contributes at its centre. Include half
    # a pixel per axis, also enclosing every finer detector quadrature.
    x, y = abs(aperture.center_x_m) + pitch / 2, abs(aperture.center_y_m) + pitch / 2
    if aperture.shape == "circle":
        rho = np.hypot(x, y) + aperture.radius_m
    else:
        rho = np.hypot(x + aperture.width_m / 2, y + aperture.height_m / 2)
    # The path range increases with rho. Rationalize the difference of
    # distances to retain the far-zone limit even when z dominates both.
    near = max(inner - rho, 0.0, rho - radius)
    far = rho + radius
    width = 2 * radius if rho >= radius else far - near
    span = width * (far + near) / (np.hypot(z, far) + np.hypot(z, near))
    return float((high - low) + span / _C_M_S)


def _green_flux(energies, screens, source, plane_z_m, aperture, grid, pitch):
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
                pitch_m=pitch,
                max_interactions=65536,
                to_host=False,
            ).photons_per_eV
        )
    return grid["xp"].stack(photons), field


def _check_window(band, energies, screens, source, aperture, rtol, grid):
    """Check the realized bunch against non-periodic propagation at each node."""
    errors = []
    for energy, estimate in zip(energies, band.collected_photons_per_eV_per_pulse, strict=True):
        flux, _ = _green_flux(
            [energy], screens, source, band.plane_z_m, aperture, grid, grid["dx_m"]
        )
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
    two consecutive joint pitches, relative to the peak of the finer spectrum.
    The source and detector changes use the same metric with the other
    pitch fixed at its base value. All three use every returned energy.
    ``energy_relative_change`` is the largest change of the integrated pulse
    energy between consecutive node counts. ``energy_phase_step_rad`` is the
    upper bound on relative phase advance per finest energy step from
    arrival, oblique illumination and extended-screen Green paths.
    The axes are not combined into a total error, and
    ``band`` can differ from the finest pitch by the sum of the pitch steps.
    """

    band: FinitePlaneBunchBand
    pitch_rows: tuple[tuple[float, float], ...]
    energy_rows: tuple[tuple[int, float], ...]
    source_pointwise_change: float
    detector_pointwise_change: float
    pitch_pointwise_change: float
    energy_relative_change: float
    energy_phase_step_rad: float
    pitch_rtol: float
    energy_rtol: float

    @property
    def converged(self) -> bool:
        """All axes within tolerance and the bunch interference resolved.

        Needs two refinements per axis. The point-sampled electron core makes
        the pitch axis non-monotone, so one small step can understate its
        error. The phase step must not exceed pi/4. Otherwise nested nodes can
        all land on the same interference phase and agree on a wrong integral.
        This is a numerical diagnostic, not a bound on the total error.
        """
        return (
            min(len(self.pitch_rows), len(self.energy_rows)) >= 3
            and self._pitch_resolved
            and self._energy_resolved
        )

    @property
    def _pitch_resolved(self) -> bool:
        return (
            self.pitch_pointwise_change <= self.pitch_rtol
            and self.source_pointwise_change <= self.pitch_rtol
            and self.detector_pointwise_change <= self.pitch_rtol
        )

    @property
    def _energy_resolved(self) -> bool:
        return (
            self.energy_relative_change <= self.energy_rtol
            and self.energy_phase_step_rad <= np.pi / 4
        )


def _with_midpoints(energies):
    refined = np.empty(2 * energies.size - 1)
    refined[::2] = energies
    refined[1::2] = 0.5 * (energies[:-1] + energies[1:])
    return refined


def _check_refinement_controls(refinements, pitch_rtol, energy_rtol):
    if not isinstance(refinements, int) or isinstance(refinements, bool) or refinements < 1:
        raise ValueError("refinements must be a positive integer")
    for name, rtol in (
        ("pitch_rtol", pitch_rtol),
        ("energy_rtol", energy_rtol),
    ):
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError(f"{name} must lie in (0, 1)")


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

    Halve source and detector pitches separately and together, keeping
    the physical source window fixed. Each energy step inserts midpoints.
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

    _check_refinement_controls(refinements, pitch_rtol, energy_rtol)
    if max(nx, ny) * 2**refinements > _MAX_GRID:
        raise ValueError(f"refined grid exceeds {_MAX_GRID} pixels per side")
    base = np.asarray(energy_eV, dtype=float)
    if base.ndim != 1 or base.size < 2:
        raise ValueError("energy_eV must be a 1-D grid with at least two nodes")
    finest = base
    for _ in range(refinements):
        finest = _with_midpoints(finest)

    def score(factor, detector_factor):
        return case_finite_screen_plane_band(
            case,
            transport,
            finest,
            detector_pitch_m=dx_m / detector_factor,
            nx=nx * factor,
            ny=ny * factor,
            dx_m=dx_m / factor,
            dy_m=dy_m / factor,
            method="green",
            **options,
        )

    def joules(energies, photons):
        density = photons * energies
        return float(xp.sum((density[1:] + density[:-1]) * xp.diff(energies) / 2)) * _E_CHARGE_C

    band = score(1, 1)
    photons = band.collected_photons_per_eV_per_pulse
    xp = array_namespace(photons)
    grid = xp.asarray(finest)
    energy_rows = []
    for level in range(refinements + 1):
        nodes = slice(None, None, 2 ** (refinements - level))
        energy_rows.append((finest[nodes].size, joules(grid[nodes], photons[nodes])))

    def spectrum(source_factor, detector_factor):
        refined = score(source_factor, detector_factor)
        return refined.collected_photons_per_eV_per_pulse

    spectra, source_only, detector_only = [photons], [photons], [photons]
    for level in range(1, refinements + 1):
        factor = 2**level
        source_only.append(spectrum(factor, 1))
        detector_only.append(spectrum(1, factor))
        spectra.append(spectrum(factor, factor))
    return TransportedPlaneConvergence(
        band=band,
        pitch_rows=tuple(
            (float(dx_m) / 2**level, joules(grid[:: 2**refinements], values[:: 2**refinements]))
            for level, values in enumerate(spectra)
        ),
        energy_rows=tuple(energy_rows),
        source_pointwise_change=_pointwise(source_only),
        detector_pointwise_change=_pointwise(detector_only),
        pitch_pointwise_change=_pointwise(spectra),
        energy_relative_change=max(
            _relative_change(energy_rows[: level + 1]) for level in range(1, refinements + 1)
        ),
        energy_phase_step_rad=float(np.max(np.diff(finest)))
        * band.configuration["green_delay_spread_s"]
        / _HBAR_EV_S,
        pitch_rtol=float(pitch_rtol),
        energy_rtol=float(energy_rtol),
    )


def _check_auto_options(options):
    if any(key in options for key in ("nx", "ny", "dx_m", "dy_m")):
        raise ValueError("auto_grid selects nx, ny, dx_m and dy_m together")
    required = {
        "source",
        "aperture",
        "energy_eV",
        "plane_z_m",
        "outer_radius_m",
        "pitch_rtol",
        "energy_rtol",
    }
    missing = sorted(required.difference(options))
    if missing:
        raise ValueError(f"auto_grid requires {', '.join(missing)}")
    for name in ("plane_z_m", "outer_radius_m"):
        if not np.isfinite(options[name]) or options[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    levels = options.get("refinements", 2)
    _check_refinement_controls(levels, options["pitch_rtol"], options["energy_rtol"])
    if not 2 <= levels <= 8:  # minimum 16 pixels, maximum 4096
        raise ValueError("auto_grid requires 2 to 8 refinements")
    _check_plane_options(
        options["energy_eV"],
        options["source"],
        options["aperture"],
        jones_sp=options.get("jones_sp"),
        method="green",
        window_rtol=options.get("window_rtol"),
        square=True,
    )


def _initial_pitch(screens, energy_max, z, aperture):
    """Seed a square mesh within the existing Green and source sampling limits.

    The wavelength, distance and rim fractions are starting heuristics.
    Only the subsequent independent refinement tests can accept a grid.
    """
    from ..spectrum.optical_finite_collection import _green_aperture_size
    from ..spectrum.optical_finite_screen import _HBAR_C_EV_M, _core_pitch_limit

    width, _ = _green_aperture_size(aperture)
    outer, inner = screens[0].outer_radius_m, screens[0].inner_radius_m
    wavelength = 2 * np.pi * _HBAR_C_EV_M / energy_max
    pitch = min(width, wavelength / 4, z / 5, outer / 16)
    furthest = max(np.hypot(s.electron_x_m, s.electron_y_m) for s in screens)
    if inner:
        return min(pitch, (inner - furthest) / 6, (outer - inner) / 6)
    if furthest >= outer:
        raise ValueError("auto_grid requires all disc intercepts strictly inside the metal")
    core = min(_core_pitch_limit(s, energy_max) for s in screens)
    return min(pitch, core, (outer - furthest) / 10)


def _auto_grid_limits(grid):
    """Check the finest allocation sizes before every attempt, including retries."""
    from ..spectrum.optical_finite_collection import _green_aperture_size
    from ..spectrum.optical_finite_convergence import _MAX_GRID

    factor = 2 ** grid.get("refinements", 2)
    _, extent = _green_aperture_size(grid["aperture"])
    if grid["nx"] * factor > _MAX_GRID:
        raise ValueError(f"auto_grid source exceeds {_MAX_GRID} pixels per side")
    if 2 * np.ceil(extent / (grid["dx_m"] / factor)) + 2 > _MAX_GRID:
        raise ValueError(f"auto_grid detector exceeds {_MAX_GRID} pixels per side")
    if (len(grid["energy_eV"]) - 1) * factor > 4096:
        raise ValueError("auto_grid energy sampling exceeds 4097 nodes")


def _plan_screen_grid(case, transport, grid):
    """Resolve the initial mesh from the same physical histories used for scoring."""
    from ..spectrum.optical_finite_convergence import _MAX_GRID
    from ..spectrum.optical_finite_screen import _HBAR_EV_S

    requested = np.asarray(grid["energy_eV"], dtype=float)
    screens = _case_screens(
        case,
        transport,
        grid["source"],
        outer_radius_m=grid["outer_radius_m"],
        inner_radius_m=grid.get("inner_radius_m", 0.0),
        centre_xy_ang=grid.get("centre_xy_ang", (0.0, 0.0)),
        time_origin_ang=grid.get("time_origin_ang", 0.0),
        max_angle_rad=grid.get("max_angle_rad", 1e-3),
        min_straight_after_ang=grid.get("min_straight_after_ang"),
        min_formation_lengths=grid.get("min_formation_lengths"),
        formation_energy_eV=float(requested[0]),
        formation_theta_max_rad=grid.get("formation_theta_max_rad"),
        upstream_gap_ang=grid.get("upstream_gap_ang"),
    )
    z, aperture = grid["plane_z_m"], grid["aperture"]
    pitch = float(_initial_pitch(screens, requested[-1], z, aperture))
    # Pad by a full empty pixel on both sides, including integral radius/pitch.
    if pitch <= 0 or grid["outer_radius_m"] > (_MAX_GRID // 2) * pitch:
        raise ValueError(f"auto_grid source exceeds {_MAX_GRID} pixels per side")
    n = 2 * (int(np.ceil(grid["outer_radius_m"] / pitch)) + 1)
    grid.update(nx=n, ny=n, dx_m=pitch, dy_m=pitch)
    delay = max(_delay_spread_s(screens), _green_delay_spread_s(screens, z, aperture, pitch))
    # Resolve even the coarsest integral. Retain every user node and
    # leave at least four intervals to sample smooth spectral curvature.
    energies = requested
    while energies.size < 5 or np.max(np.diff(energies)) * delay / _HBAR_EV_S > np.pi / 4:
        _auto_grid_limits(grid)
        energies = _with_midpoints(energies)
        grid["energy_eV"] = energies
    return dict(
        requested_energy_eV=requested.tolist(),
        initial_pitch_m=pitch,
        initial_pixels=n,
        initial_energy_nodes=int(energies.size),
    )


def _validate_screen_request(case, options):
    """Limit single-case scoring to joined primary histories on a slab."""
    if not isinstance(options, Mapping):
        raise TypeError("finite_screen must be a mapping of Green convergence options")
    for key in (
        "cherenkov",
        "transition_radiation",
        "channeling",
        "adaptive_precision",
        "groove_spacing_ang",
        "cone_split",
        "temporal_profile",
    ):
        if case.get(key) is not None:
            raise ValueError(f"finite_screen does not support {key}")
    if case.get("energy_model") != "midpoint":
        raise ValueError("finite_screen requires midpoint transport clocks")
    if not isinstance(options.get("auto_grid", False), bool):
        raise ValueError("finite_screen auto_grid must be a boolean")
    if options.get("auto_grid"):
        _check_auto_options(options)
    retries = options.get("max_retries", 0)
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        raise ValueError("finite_screen max_retries must be a nonnegative integer")
    gap = options.get("upstream_gap_ang")
    if gap is not None:
        _check_gap(gap, options.get("inner_radius_m", 0.0), options.get("outer_radius_m", 0.0))
    elif options.get("inner_radius_m", 0.0) != 0.0:
        raise ValueError("aperture dispatch requires upstream_gap_ang")
    if any(key in options for key in ("xp", "method", "subpixel_core", "detector_pitch_m")):
        raise ValueError("finite_screen selects the active backend and Green sampling rule")


def _score_screen_request(case, transport, options):
    """Refine on the same joined histories before spectrum recovery can release them."""
    grid = dict(options)
    budget = grid.pop("max_retries", 0)
    plan = _plan_screen_grid(case, transport, grid) if grid.pop("auto_grid", False) else None
    for retry in range(budget + 1):
        if plan is not None:
            _auto_grid_limits(grid)
        result = case_finite_screen_plane_convergence(
            case, transport, xp=None, subpixel_core=grid.get("upstream_gap_ang") is None, **grid
        )
        if result.converged:
            if plan is not None:
                result.band.configuration["auto_grid"] = plan
            result.band.configuration["refinement_retries"] = retry
            return result
        if retry == budget or len(result.pitch_rows) < 3:
            break
        # Keep the physical window and all tolerances fixed. Recheck every
        # axis on the new grid, including newly inserted energy nodes.
        if not result._pitch_resolved:
            grid.update(
                nx=2 * grid["nx"], ny=2 * grid["ny"], dx_m=grid["dx_m"] / 2, dy_m=grid["dy_m"] / 2
            )
        if not result._energy_resolved:
            grid["energy_eV"] = _with_midpoints(np.asarray(grid["energy_eV"], dtype=float))
    raise ValueError(
        f"finite_screen failed refinement: source {result.source_pointwise_change:.4g}, "
        f"detector {result.detector_pointwise_change:.4g}, joint pitch change {result.pitch_pointwise_change:.4g}, "
        f"energy change {result.energy_relative_change:.4g}, "
        f"phase step {result.energy_phase_step_rad:.4g} rad. "
        "Use at least two refinements and resolve the source and energy grid."
    )
