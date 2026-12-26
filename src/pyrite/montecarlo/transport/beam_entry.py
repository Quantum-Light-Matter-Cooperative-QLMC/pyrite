"""Initial electron positions on the sample entrance face.

Split out of :func:`pyrite.montecarlo.transport.api._simulate_trajectories`.
Every draw here lives in its own ``SeedSequence(seed)`` child namespace, so the
main free-path and scattering stream is untouched. Spot and Twiss draws are
counter-addressed per electron inside that namespace (#361).
"""

from contextlib import contextmanager
from traceback import clear_frames

import numpy as np

from .._lockstep import LOCKSTEP_BLOCK_SIZE
from ..bunch_front import resolve_front_tilt
from ..geometry import (
    beam_entry_jacobian,
    beam_frame_basis,
    face_arrival_path_ang,
    project_beam_entry,
)
from ..groove import entry_points
from ..transverse import resolved_from_mapping, sample_transverse, transverse_from_normals
from ._host_array_claims import (
    active_transport_reservation,
    claimed_host_array,
    claimed_zeros,
    host_array_claims,
    require_supported_host_allocation,
    transport_reservation_active,
)
from .kinematics import beta_from_keV, child_stream_root, counter_normals, counter_uniforms


@contextmanager
def _beam_scratch(count, columns, phase):
    """Reserve temporary float64 columns while sampling a shard's analytic beam."""
    token = active_transport_reservation()
    if token is None:
        yield
        return
    with token.temporary(count * columns * np.dtype(float).itemsize, phase):
        try:
            yield
        except BaseException as error:
            # A failed sampler's traceback can outlive the reservation. Its
            # caller drops local scratch in finally. Clear the completed
            # sampler frames before returning their allowance to the ledger.
            if error.__traceback__ is not None:
                clear_frames(error.__traceback__)
            raise


def initial_beam_positions(
    seed,
    Ne,
    *,
    transverse_distribution,
    beam_fwhm_mm,
    beam_fwhm_y_mm,
    tilt_polar_rad,
    tilt_azim_rad,
    groove,
    start=0,
    counter_groove_phase=False,
    E0_keV=None,
    energy_spread_frac=None,
    bunch_front_tilt=None,
    entry_design=None,
):
    """Return ``(pos, transverse_slopes, beam_entry)`` for electrons ``[start, start + Ne)``.

    Spot and Twiss draws are counter-addressed per electron inside their child
    namespaces, so a block ``[start, stop)`` equals that slice of one larger
    draw. Lockstep seeks its sequential groove-phase generator to the first
    global electron of an aligned block.
    ``counter_groove_phase=True`` is the per-electron grooved core's
    counter-addressed phase (#972), block-invariant like the spot draws.
    An optional pilot design supplies the same coordinates by global row.

    ``transverse_slopes`` is ``(x', y')`` from a Twiss ``transverse_distribution``,
    else ``None``. ``beam_entry`` is :func:`beam_entry_record` for nominal
    energy ``E0_keV`` (``None`` when it is not given). See
    ``simulate_trajectories`` for the beam-spot, Twiss and groove-phase
    conventions.
    """
    require_supported_host_allocation(groove is not None, "grooved beam entry")
    pos = claimed_zeros((Ne, 3), "beam entrance positions")
    transverse_slopes = None
    points = None if entry_design is None else entry_design.rows(start, Ne)
    position_limits = None if entry_design is None else entry_design.position_limits_sigma
    if transverse_distribution is not None:
        if beam_fwhm_mm or beam_fwhm_y_mm:
            raise ValueError("transverse_distribution is incompatible with the spot FWHM fields")
        # The Twiss policy owns BOTH transverse moments: positions here and the
        # correlated slopes the caller turns into directions. Splitting them across two
        # sources would break the <x x'> correlation the emittance encodes.
        # Its own child stream (spawn(5)[4], the next index after the bunch's
        # spawn(4)[3]) keeps the main free-path / scattering draws untouched.
        MM_TO_ANG = 1.0e7
        resolved = resolved_from_mapping(transverse_distribution)
        # Four uniforms and four normal draws overlap. The same allowance
        # covers the position, offset and projection work after sampling.
        with (
            _beam_scratch(Ne, 8, "Twiss beam draws"),
            host_array_claims(2 * Ne * np.dtype(float).itemsize, "Twiss slopes") as track,
        ):
            try:
                x_mm, x_prime, y_mm, y_prime = _twiss_draws(
                    resolved, Ne, seed, start, points, position_limits
                )
                transverse_slopes = (track(x_prime), track(y_prime))
                offsets = np.stack((x_mm * MM_TO_ANG, y_mm * MM_TO_ANG), axis=1)
                pos[:, :2] = project_beam_entry(offsets, tilt_polar_rad, tilt_azim_rad)
            finally:
                x_mm = y_mm = offsets = None
    elif beam_fwhm_mm or beam_fwhm_y_mm:
        # Two draws alongside their uniforms or the two projected coordinates.
        with _beam_scratch(Ne, 4, "Gaussian spot draws"):
            try:
                offsets = _spot_offsets_ang(
                    seed, Ne, start, beam_fwhm_mm, beam_fwhm_y_mm, points, position_limits
                )
                # Project the lab-frame spot onto the face, including grazing
                # elongation. At zero tilt the draw is unchanged, bit for bit.
                pos[:, :2] = project_beam_entry(offsets, tilt_polar_rad, tilt_azim_rad)
            finally:
                offsets = None
    if groove is not None:
        _project_groove_entry(
            pos,
            groove,
            seed,
            start,
            counter_groove_phase,
            points,
            point_source=transverse_distribution is None and not (beam_fwhm_mm or beam_fwhm_y_mm),
        )
    record = None
    if E0_keV is not None:
        record = beam_entry_record(
            transverse_distribution=transverse_distribution,
            beam_fwhm_mm=beam_fwhm_mm,
            beam_fwhm_y_mm=beam_fwhm_y_mm,
            tilt_polar_rad=tilt_polar_rad,
            tilt_azim_rad=tilt_azim_rad,
            E0_keV=E0_keV,
            energy_spread_frac=energy_spread_frac,
            groove=groove,
            bunch_front_tilt=bunch_front_tilt,
        )
    if entry_design is not None and record is not None:
        record["entry_design"] = entry_design.provenance()
        record["entry_design"]["transport_seed"] = int(seed)
    return pos, transverse_slopes, record


def _twiss_draws(resolved, count, seed, start, points, position_limits):
    """``(x_mm, x', y_mm, y')`` from the legacy child stream or a pilot design."""
    if points is None:
        return sample_transverse(resolved, count, seed, start=start)
    from .entry_design import entry_normals, entry_position_normals

    x, y = entry_position_normals(points[:, :2], position_limits).T
    x_residual, y_residual = entry_normals(points[:, 2:4]).T
    return transverse_from_normals(resolved, x, x_residual, y, y_residual)


def _spot_offsets_ang(seed, count, start, fwhm_x_mm, fwhm_y_mm, points, position_limits):
    """Elliptical Gaussian offsets, with the legacy child stream and y default."""
    fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    fwhm_y_mm = fwhm_x_mm if fwhm_y_mm is None else fwhm_y_mm
    if points is None:
        offsets = counter_normals(child_stream_root(seed, 2, 1), count, 2, start=start)
    else:
        from .entry_design import entry_position_normals

        offsets = entry_position_normals(points[:, :2], position_limits)
    offsets[:, 0] *= float(fwhm_x_mm or 0.0) * 1.0e7 * fwhm_to_sigma
    offsets[:, 1] *= float(fwhm_y_mm or 0.0) * 1.0e7 * fwhm_to_sigma
    return offsets


def _project_groove_entry(pos, groove, seed, start, counter_phase, points, *, point_source):
    """Slide to the relief facet, sampling the period for a point source."""
    if point_source:
        if points is not None:
            pos[:, 0] = points[:, 5] * groove.spacing_ang
        elif counter_phase:
            # Draw 0 of global electron e, independent of the block.
            phase = counter_uniforms(child_stream_root(seed, 3, 2), len(pos), 1, start=start)
            pos[:, 0] = phase[:, 0] * groove.spacing_ang
        else:
            # One float64 uniform consumes one PCG64 output. Seek without
            # allocating or drawing the prefix, preserving the old phases.
            if start % LOCKSTEP_BLOCK_SIZE:
                raise ValueError(
                    "grooved beam entry does not support electron blocks off alignment"
                )
            child = np.random.SeedSequence(seed).spawn(3)[2]
            phase_rng = np.random.Generator(np.random.PCG64(child).advance(int(start)))
            pos[:, 0] = phase_rng.uniform(0.0, groove.spacing_ang, size=len(pos))
    # Later flights use exact groove exit/re-entry events.
    # Validation: blazed-groove-geometry
    pos[:, 0], pos[:, 2] = entry_points(pos[:, 0], groove)


def beam_entry_record(
    *,
    transverse_distribution,
    beam_fwhm_mm,
    beam_fwhm_y_mm,
    tilt_polar_rad,
    tilt_azim_rad,
    E0_keV,
    energy_spread_frac,
    groove,
    bunch_front_tilt=None,
):
    """Plain-data description of the analytic incident spot, for coherent averages.

    ``spot_covariance_ang2`` is the lab ``(u, v)`` position covariance [Ang^2]
    of the sampled Gaussian spot (``diag(sigma_x^2, sigma_y^2)``; Twiss
    ``sigma^2 = eps beta``), or ``None`` without an analytic spot.
    ``face_arrival_delay`` marks that each electron's ``t0`` includes its
    vacuum flight ``s*/beta`` to the tilted face (:func:`face_arrival_delay_ang`).
    Tuples and scalars only: electron-block joins take metadata from the first
    block, and trajectory artifacts store it as JSON.

    Validation: transverse-bunch-form-factor
    """
    MM2_TO_ANG2 = 1.0e14
    covariance = None
    correlated = False
    if transverse_distribution is not None:
        resolved = resolved_from_mapping(transverse_distribution)
        covariance = (
            (resolved.x.sigma_position_mm**2 * MM2_TO_ANG2, 0.0),
            (0.0, resolved.y.sigma_position_mm**2 * MM2_TO_ANG2),
        )
        correlated = bool(resolved.x.alpha_twiss or resolved.y.alpha_twiss)
    elif beam_fwhm_mm or beam_fwhm_y_mm:
        fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        fwhm_y = beam_fwhm_mm if beam_fwhm_y_mm is None else beam_fwhm_y_mm
        sigma_x = float(beam_fwhm_mm or 0.0) * fwhm_to_sigma
        sigma_y = float(fwhm_y or 0.0) * fwhm_to_sigma
        covariance = ((sigma_x**2 * MM2_TO_ANG2, 0.0), (0.0, sigma_y**2 * MM2_TO_ANG2))
    record = {
        "tilt_polar_rad": float(tilt_polar_rad or 0.0),
        "tilt_azim_rad": float(tilt_azim_rad or 0.0),
        "E0_keV": float(E0_keV),
        "energy_spread": bool(energy_spread_frac),
        "spot_covariance_ang2": covariance,
        "position_slope_correlated": correlated,
        "face_arrival_delay": covariance is not None and groove is None,
    }
    front = resolve_front_tilt(bunch_front_tilt)
    if front is not None:
        record["bunch_front_gradient"] = tuple(front.gradient(E0_keV))
    return record


def bunch_front_delay_ang(record, initial_r_ang):
    """Imposed front delay c*t [Ang] at each parallel ray's incoming position.

    Source: equal-time plane kinematics, c*t=a.w, a=tan(theta)u/beta0.
    Invert the face projection p_xy=Jw; the geometric face-flight delay is
    added separately exactly once. Assumes monoenergetic parallel rays and
    the recorded lab gradient. No gradient/point spot gives exact zeros.
    Validation: linear-bunch-front-tilt
    """
    positions = np.asarray(initial_r_ang, dtype=float)
    if not record or "bunch_front_gradient" not in record:
        return claimed_zeros(positions.shape[0], "bunch front delay")
    J = beam_entry_jacobian(record["tilt_polar_rad"], record["tilt_azim_rad"])
    gradient_face = np.linalg.solve(J.T, np.asarray(record["bunch_front_gradient"]))
    return claimed_host_array(
        positions.shape[0], float, "tilted bunch front", lambda: positions[:, :2] @ gradient_face
    )


def face_arrival_delay_ang(record, initial_r_ang, initial_E_keV):
    """Per-electron vacuum flight time ``s*/beta`` [Ang, c=1] to the entry face.

    ``t0`` is the bunch time at the lab plane through the sample origin
    perpendicular to the beam; electron ``e`` reaches its tilted-face point
    ``s*_e / beta_e`` later (:func:`~pyrite.montecarlo.geometry.face_arrival_path_ang`).
    The pulse front is then perpendicular to the beam, not parallel to the
    face. Zero tilt, no analytic spot, or a groove give zeros, so those
    inputs keep their historical ``t0`` bit for bit. GDF beams already carry
    their own drift time.

    Source: ray-plane intersection plus constant-velocity vacuum flight.
    Validation: grazing-beam-projection, transverse-bunch-form-factor
    """
    initial_r_ang = np.asarray(initial_r_ang, dtype=float)
    n_electrons = initial_r_ang.shape[0]
    if not record or not record["face_arrival_delay"] or not record["tilt_polar_rad"]:
        return claimed_zeros(n_electrons, "face arrival delay")
    # The path, energy conversion and intermediates of beta_from_keV.
    with _beam_scratch(n_electrons, 5, "face arrival scratch"):
        return claimed_host_array(
            n_electrons,
            float,
            "face arrival delay",
            lambda: (
                face_arrival_path_ang(
                    initial_r_ang[:, :2], record["tilt_polar_rad"], record["tilt_azim_rad"]
                )
                / beta_from_keV(np.asarray(initial_E_keV, dtype=float))
            ),
        )


def resolve_bunch_times(t0_ang, clock, record, pos, E_keV, *, gdf_t0=None, launch=None):
    """``(t0, clock, beam_entry)`` after GDF, secondary-launch or analytic-spot entry.

    GDF beams and secondary launches carry their own arrival times and no
    analytic spot. An analytic spot adds :func:`face_arrival_delay_ang` (exact
    zeros untilted), so a tilted face meets an oblique pulse front.

    Validation: transverse-bunch-form-factor
    """
    require_supported_host_allocation(gdf_t0 is not None or launch is not None, "external beam")
    if gdf_t0 is not None:
        return gdf_t0, clock, None
    if launch is not None:
        return launch.t0_ang.copy(), launch.t_ang.copy(), None
    if transport_reservation_active():
        front = bunch_front_delay_ang(record, pos)
        summed = claimed_host_array(
            t0_ang.shape, t0_ang.dtype, "bunch time sum", lambda: t0_ang + front
        )
        face = face_arrival_delay_ang(record, pos, E_keV)
        return (
            claimed_host_array(
                summed.shape, summed.dtype, "bunch arrival times", lambda: summed + face
            ),
            clock,
            record,
        )
    return (
        (t0_ang + bunch_front_delay_ang(record, pos) + face_arrival_delay_ang(record, pos, E_keV)),
        clock,
        record,
    )


#: Clamp on the standardized energy-spread draw, ``|z| <= k``. It makes
#: ``E0 (1 + k f)`` a declared, strict upper incident energy that line-grid
#: bandwidth bounds can use; the clipped mass is ``2 Phi(-6) ~ 2e-9``.
ENERGY_SPREAD_CLAMP_SIGMA = 6.0

#: Table-range generation of an analytic beam with energy spread (#1461): the
#: shell, radiative and LUT tables span up to :func:`upper_beam_energy_keV`, not
#: the largest energy the population drew. Spread-free and GDF beams keep their
#: tables and their case identity.
BEAM_ENERGY_TABLE_MODEL = "clamped-spread-bound-v1"


def beam_table_markers(case) -> dict[str, str]:
    """``{"beam_energy_table_model": ...}`` for an analytic spread beam, else ``{}``.

    Validation: beam-energy-spread-injection
    """
    if case.get("energy_spread_frac") and case.get("gdf_source") is None:
        return {"beam_energy_table_model": BEAM_ENERGY_TABLE_MODEL}
    return {}


def upper_beam_energy_keV(E0_keV, energy_spread_frac=None):
    """Largest incident kinetic energy :func:`initial_energies_keV` can draw, keV.

    ``E0 (1 + k |f|)`` with ``k = ENERGY_SPREAD_CLAMP_SIGMA``; ``E0`` for a
    monoenergetic beam (``f`` unset or 0). Per-electron energies imported from
    external phase-space files (GPT/GDF) are not covered.

    Validation: beam-energy-spread-injection
    """
    frac = abs(float(energy_spread_frac or 0.0))
    return float(E0_keV) * (1.0 + ENERGY_SPREAD_CLAMP_SIGMA * frac)


def _energy_spread_draws(seed, count, start, entry_design):
    """Standard normals of the energy spread, one per electron."""
    if entry_design is None:
        return counter_normals(child_stream_root(seed, 6, 5), count, 1, start=start)[:, 0]
    from .entry_design import entry_normals

    return entry_normals(entry_design.rows(start, count)[:, 4])


def initial_energies_keV(E0_keV, Ne, seed, energy_spread_frac, *, start=0, entry_design=None):
    """Incident kinetic energies [keV] of electrons ``[start, start + Ne)``.

    ``E_e = E0 (1 + f z_e)`` with ``z_e`` draw 0 of electron ``e``'s counter
    stream in the ``spawn(6)[5]`` child namespace -- RMS *relative* deviation,
    uncorrelated with arrival time (decision 3: no chirp model), and a pure
    function of ``(seed, e)``. ``z_e`` is clamped to
    ``|z| <= ENERGY_SPREAD_CLAMP_SIGMA`` (a symmetric clamp onto the 6-sigma
    endpoints, not a renormalized truncation; mean unchanged), so :func:`upper_beam_energy_keV` is a strict bound. ``f`` unset
    or 0 gives the monoenergetic beam bit for bit. A pilot design replaces
    the underlying uniform, preserving the same clamp. Raises rather than returning
    a non-positive energy.

    Validation: beam-energy-spread-injection
    """
    E_keV = claimed_host_array(
        Ne, np.float64, "initial beam energies", lambda: np.full(Ne, float(E0_keV))
    )
    if energy_spread_frac:
        # Draw, clipped value, scaled deviation and multiplier. Keep the
        # final energy on the original owning allocation.
        with _beam_scratch(Ne, 4, "beam energy spread"):
            try:
                spread = _energy_spread_draws(seed, Ne, start, entry_design)
                z = np.clip(spread, -ENERGY_SPREAD_CLAMP_SIGMA, ENERGY_SPREAD_CLAMP_SIGMA)
                E_keV *= 1.0 + float(energy_spread_frac) * z
            finally:
                spread = z = None
            if not np.all(np.isfinite(E_keV)) or not np.all(E_keV > 0.0):
                raise ValueError(
                    f"energy_spread_frac={energy_spread_frac} drew a non-finite or non-positive "
                    "electron energy; the Gaussian spread model needs spread << 1"
                )
    return E_keV


def check_electron_block(start, cascade_or_geometry, beam_inputs):
    """Reject inputs an electron block (``start > 0``) cannot reproduce (#361).

    GDF beams are not block-addressed, and bunch offsets are
    centred on the realized population, so the block driver samples them once
    after the join. Secondary cascades are block-addressed through lineage
    keys (#923): their roots take global primary keys and every descendant
    stream derives from its parent's lineage. An explicit-launch pass is never
    a primary block; only a cascade's beam-sampled root generation is.
    Grooves are block-addressed on the per-electron core (#972); lockstep
    requires a canonical block boundary (#1964).
    """
    if int(start) < 0:
        raise ValueError("_electron_start must be non-negative")
    _threshold, _pair_model, _positrons, secondary, groove = cascade_or_geometry
    explicit = secondary is not None and (secondary.launch is not None or not secondary.lineage)
    del groove  # block-addressed by the per-electron core's counter phase
    if int(start) and (explicit or any(value is not None for value in beam_inputs)):
        raise ValueError(
            "electron blocks support neither explicit launches, GDF beams, "
            "nor in-block bunch sampling"
        )


def table_energy_range(E_cut_by_electrons, E_keV, override=None, *, upper_keV=None):
    """``(lo, hi)`` keV range the shell, radiative and LUT tables are built over.

    Defaults to this call's ``(min cutoff, max initial energy)``. A
    beam-sampled population passes ``upper_keV`` =
    :func:`upper_beam_energy_keV`, the strict bound of its clamped energy
    spread, as ``hi`` (#1461). The tables then depend on the beam, not on
    which draws a population of ``N`` electrons realized, so an adaptive
    case's realized prefix needs no energy-range replay. A monoenergetic beam's
    bound is its energy, so its tables are unchanged. A block passes its
    population's range so its tables -- and their floating-point
    interpolation -- are exactly those of the single ``[0, N)`` call.

    Validation: beam-energy-spread-injection
    """
    lo, hi = float(np.min(E_cut_by_electrons)), float(np.max(E_keV))
    if upper_keV is not None:
        if float(upper_keV) < hi:
            raise ValueError("upper_keV must bound every initial energy")
        hi = float(upper_keV)
    if override is None:
        return lo, hi
    range_lo, range_hi = (float(v) for v in override)
    if range_lo > lo or range_hi < hi:
        raise ValueError("_energy_range_keV must cover every transported electron")
    return range_lo, range_hi


def normalized_beam_dir(beam_dir):
    """Validated unit mean beam direction in the slab frame (``None``: ``+z``)."""
    if beam_dir is None:
        beam_dir = np.array([0.0, 0.0, 1.0])
    beam_dir = np.asarray(beam_dir, dtype=float)
    if beam_dir.shape != (3,) or not np.all(np.isfinite(beam_dir)):
        raise ValueError("beam_dir must be a finite three-vector")
    beam_norm = np.linalg.norm(beam_dir)
    if not np.isfinite(beam_norm) or beam_norm == 0.0:
        raise ValueError("beam_dir must be nonzero")
    beam_dir = beam_dir / beam_norm
    if beam_dir[2] <= 1e-6:
        raise ValueError("beam_dir must point into the slab (z component > 0)")
    return beam_dir


def primary_directions(beam_dir, transverse_slopes, Ne):
    """Per-electron incident directions ``(Ne, 3)`` about the unit ``beam_dir``."""
    if transverse_slopes is None:
        if transport_reservation_active():
            return claimed_host_array(
                (Ne, 3),
                beam_dir.dtype,
                "initial beam directions",
                lambda: np.broadcast_to(beam_dir, (Ne, 3)).copy(),
            )
        return np.tile(beam_dir, (Ne, 1))
    # Slopes are dx/dz, dy/dz about the beam axis, so the per-electron
    # direction is (x', y', 1) in the beam frame. Zero emittance gives
    # exactly `beam_dir` back, which is what makes the collimated limit
    # bit-for-bit rather than merely close.
    x_prime, y_prime = transverse_slopes
    basis = beam_frame_basis(beam_dir)
    # Two scaled basis vectors and their sum, then row norms.
    with _beam_scratch(Ne, 9, "beam angular slopes"):
        dirs = claimed_host_array(
            (Ne, 3),
            float,
            "initial beam directions",
            lambda: x_prime[:, None] * basis[:, 0] + y_prime[:, None] * basis[:, 1] + beam_dir,
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def imported_entry(p):
    """Both import formats share the same joint sampling and projection."""
    from .._openpmd import OpenPMDSource
    from ..gdf import load_gdf_beam

    if (
        p.groove is not None
        or p.beam_fwhm_mm
        or p.beam_fwhm_y_mm
        or p.transverse_distribution is not None
        or p.energy_spread_frac
        or p.bunch_length_fs is not None
        or p.long_offsets_fs is not None
        or p.longitudinal_distribution is not None
    ):
        raise ValueError(
            "imported beams require a flat entrance and no analytic phase-space settings"
        )
    source = p.gdf_source
    if isinstance(source, OpenPMDSource):
        return source.records().sample(
            p.Ne, p.seed, source["z_origin_m"], p.tilt_polar_rad, p.tilt_azim_rad
        )
    if source.get("format") == "openpmd-beamphysics":
        raise ValueError(
            "openPMD metadata alone cannot launch transport. Rebind the original Beam."
        )
    gdf = load_gdf_beam(
        source["path"],
        source["time_s"],
        source["tolerance_s"],
        source["normalization"],
        screen_position_m=source.get("screen_position_m"),
        screen_tolerance_m=source.get("screen_tolerance_m", 1e-9),
    )
    if gdf.sha256 != source["sha256"]:
        raise ValueError("GDF file changed after case construction; rebuild the run")
    return gdf.sample(
        p.Ne,
        p.seed,
        source["z_origin_m"],
        p.tilt_polar_rad,
        p.tilt_azim_rad,
        energy_keV=float(p.E0_keV) if source.get("shape_only", False) else None,
    )


def analytic_primary_entry(sample, p, transport_core, *, replaced, start):
    """``(pos, dirs, E_keV, beam_entry)`` of one transport pass's analytic beam.

    ``sample`` is :func:`initial_beam_positions` (tests substitute it), served
    by the active block prefetcher unless the pass is ``replaced`` by a GDF or
    secondary launch, whose caller then overwrites these states.
    """
    from ..bunch_front import validate_front_source
    from .beam_prefetch import sample_beam_positions

    bunch_front_tilt = validate_front_source(
        p.bunch_front_tilt,
        transverse=p.transverse_distribution,
        energy_spread=p.energy_spread_frac,
        source="gpt_gdf" if p.gdf_source is not None else "analytic",
        longitudinal=p.longitudinal_distribution,
        offsets=p.long_offsets_fs,
        shape=p.long_shape,
        groove=p.groove,
    )
    pos, transverse_slopes, beam_entry = sample_beam_positions(
        sample,
        p,
        transport_core,
        replaced=replaced,
        transverse_distribution=p.transverse_distribution,
        beam_fwhm_mm=p.beam_fwhm_mm,
        beam_fwhm_y_mm=p.beam_fwhm_y_mm,
        tilt_polar_rad=p.tilt_polar_rad,
        tilt_azim_rad=p.tilt_azim_rad,
        groove=p.groove,
        start=start,
        # Lockstep keeps its sequential phase; the per-electron core takes the
        # counter-addressed one, so its blocks equal slices of one population.
        counter_groove_phase=transport_core != "lockstep",
        E0_keV=p.E0_keV,
        energy_spread_frac=p.energy_spread_frac,
        bunch_front_tilt=bunch_front_tilt,
        entry_design=p._entry_design,
    )
    dirs = primary_directions(normalized_beam_dir(p.beam_dir), transverse_slopes, p.Ne)
    E_keV = initial_energies_keV(
        p.E0_keV,
        p.Ne,
        p.seed,
        p.energy_spread_frac,
        start=start,
        entry_design=p._entry_design,
    )
    return pos, dirs, E_keV, beam_entry


def sample_primary_entry(
    E0_keV,
    Ne,
    seed,
    *,
    beam_dir=None,
    beam_fwhm_mm=None,
    beam_fwhm_y_mm=None,
    bunch_length_fs=None,
    long_shape="gaussian",
    long_offsets_fs=None,
    longitudinal_distribution=None,
    transverse_distribution=None,
    energy_spread_frac=None,
    bunch_front_tilt=None,
    tilt_polar_rad=0.0,
    tilt_azim_rad=0.0,
):
    """Primary entrance states exactly as an ungrooved analytic beam samples them.

    The same pure functions of ``seed`` that :func:`simulate_trajectories`
    calls, composed without transport, so a caller can launch the primaries
    later from an explicit state (the channeling zone, #506) with identical
    draws. Returns ``(r_ang, v_hat, E_keV, t_ang, t0_ang, beam_entry)``:
    entrance-face positions and directions in the slab frame, kinetic
    energies, start clock and bunch arrival offsets [Angstrom, c=1], and the
    incident phase-space record.
    """
    from ..bunch_front import validate_front_source
    from .kinematics import _sample_bunch_offsets

    bunch_front_tilt = validate_front_source(
        bunch_front_tilt,
        transverse=transverse_distribution,
        energy_spread=energy_spread_frac,
        source="analytic",
        longitudinal=longitudinal_distribution,
        offsets=long_offsets_fs,
        shape=long_shape,
        groove=None,
    )
    pos, slopes, record = initial_beam_positions(
        seed,
        Ne,
        transverse_distribution=transverse_distribution,
        beam_fwhm_mm=beam_fwhm_mm,
        beam_fwhm_y_mm=beam_fwhm_y_mm,
        tilt_polar_rad=tilt_polar_rad,
        tilt_azim_rad=tilt_azim_rad,
        groove=None,
        E0_keV=E0_keV,
        energy_spread_frac=energy_spread_frac,
        bunch_front_tilt=bunch_front_tilt,
    )
    dirs = primary_directions(normalized_beam_dir(beam_dir), slopes, Ne)
    E_keV = initial_energies_keV(E0_keV, Ne, seed, energy_spread_frac)
    t0 = _sample_bunch_offsets(
        Ne, bunch_length_fs, long_shape, long_offsets_fs, seed, longitudinal_distribution
    )
    t0, clock, record = resolve_bunch_times(t0, np.zeros(Ne), record, pos, E_keV)
    return pos, dirs, E_keV, clock, t0, record
