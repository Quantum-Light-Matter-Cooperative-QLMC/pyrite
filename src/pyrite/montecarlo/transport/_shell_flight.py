"""CPU reference for one electron flight through ordered material visits.

No dispatch changes. The caller supplies a finite ray horizon, disjoint
material spans in Å and the elastic rate at each row's start energy.
Validation: shell-visit-flight
"""

from dataclasses import dataclass, replace

import numpy as np

from ._photon_geometry import PhotonGeometry, _distances
from .core_geometry import _rotate_direction_scalar
from .events import SegmentEvent
from .hard_inelastic import _log_grid_frac, _sample_hard_collision, hard_keys_from_stream_keys
from .kinematics import _stream_uniform_scalar, beta_from_keV_scalar
from .lineage import PROCESS_SHELL, daughter_keys
from .photon_navigation import _validate_rays
from .secondaries import LaunchState, _radiative_keys
from .shell_transport import ShellInelasticTables, hard_event_energy_accounting
from .stopping import _dEds_sbethe_scalar


@dataclass(frozen=True)
class FlightState:
    """Current kinetic energy, c times elapsed time, and remaining optical depths."""

    energy_keV: float
    clock_ang: float
    elastic_depth: float
    hard_depth: float

    def drift(self, length):
        return replace(
            self, clock_ang=self.clock_ang + length / beta_from_keV_scalar(self.energy_keV)
        )


@dataclass(frozen=True)
class FlightEnd:
    """State immediately before the event. Only SUBSTEP can resume unchanged."""

    state: FlightState
    distance_ang: float
    event: SegmentEvent
    region: int
    row_energy_keV: float


def material_visits(start, end, distance_ang, *, regions=None):
    """Order one host ray from scene intervals or packed profile visits.

    Column numbers identify regions unless explicitly mapped. Use None
    for a declared void. Drop zero padding and merge exact joins in one
    region before evaluating energy-dependent rates.
    A pure vacuum path has no material visits. See the ordered interval
    convention of ADR-0025 and the shell-visit-flight derivation.
    Validation: shell-visit-flight
    """
    if regions is None:
        regions = range(len(start))
    spans = []
    for a, b, r in zip(start, end, regions, strict=True):
        if not 0 <= a <= b:
            raise ValueError("invalid forward interval")
        if r is not None and a < b and a < distance_ang:
            spans.append((a, min(b, distance_ang), r))
    ordered = []
    for a, b, r in sorted(spans, key=lambda span: span[0]):
        if ordered and a == ordered[-1][1] and r == ordered[-1][2]:
            ordered[-1] = (ordered[-1][0], b, r)
        else:
            ordered.append((a, b, r))
    return ordered


def advance_assembly(
    state: FlightState,
    geometry: PhotonGeometry,
    origin_ang,
    direction,
    distance_ang,
    tables: ShellInelasticTables,
    *,
    elastic_rate,
    cutoff_keV,
    max_dE_frac=0.05,
) -> FlightEnd:
    """Advance one CPU electron on a prepared assembly ray in Å.

    Supply one table per occurrence in geometry.paths order from the
    same catalog. Each disjoint visit spends μ times its length as in
    advance (PENELOPE-2024 §4.2). A miss reduces to vacuum drift.
    Validation: shell-visit-flight
    """
    return advance(
        state,
        _assembly_visits(geometry, origin_ang, direction, tables, distance_ang),
        distance_ang,
        tables,
        elastic_rate=elastic_rate,
        cutoff_keV=cutoff_keV,
        max_dE_frac=max_dE_frac,
    )


def _validate(visits, distance, tables, cutoff, energy):
    if tables.projectile != "electron":
        raise ValueError("only electron shell tables are supported")
    if not (0 < cutoff < energy < np.inf and 0 < distance < np.inf):
        raise ValueError("invalid cutoff, energy or flight distance")
    previous = 0.0
    for start, end, region in visits:
        if not previous <= start < end <= distance:
            raise ValueError("expected ordered disjoint positive material visits within the flight")
        if (
            isinstance(region, bool)
            or not isinstance(region, (int, np.integer))
            or not 0 <= region < len(tables.materials)
        ):
            raise ValueError("missing shell table for material region")
        grid = tables.soft_stopping_tables[region][0]
        if not (grid[0] <= np.log(cutoff) and np.log(energy) <= grid[-1]):
            raise ValueError("shell table does not cover flight energy range")
        previous = end


def _hazard(tables, region, energy):
    lo, f = _log_grid_frac(tables.log_energy_keV[region], tables.n_grid[region], np.log(energy))
    rates = tables.hard_rate_per_ang[region]
    return rates[lo] + f * (rates[lo + 1] - rates[lo]), lo, f


def _step(state, span, stopping, elastic, hard, cutoff, max_fraction):
    """Match exact-core event precedence. Validation: shell-visit-flight"""
    energy = state.energy_keV
    if not (0 <= elastic < np.inf and 0 <= hard < np.inf):
        raise ValueError("collision rates must be finite and nonnegative")
    length = state.elastic_depth / elastic if elastic else np.inf
    event = SegmentEvent.ELASTIC
    if hard and state.hard_depth / hard < length:
        length, event = state.hard_depth / hard, SegmentEvent.HARD_INELASTIC
    if length > span:
        length, event = span, SegmentEvent.LAYER_BOUNDARY
    slope = _dEds_sbethe_scalar(*stopping, energy)
    stop = (cutoff - energy) / _dEds_sbethe_scalar(*stopping, 0.5 * (energy + cutoff))
    if stop < length or (stop == length and event != SegmentEvent.LAYER_BOUNDARY):
        length, event = stop, SegmentEvent.CUTOFF
    cap = max_fraction * energy / (-slope)
    if event != SegmentEvent.CUTOFF and cap < length:
        length, event = cap, SegmentEvent.SUBSTEP
    if event == SegmentEvent.CUTOFF:
        final = cutoff
    else:
        predicted = energy + slope * length
        final = energy + length * _dEds_sbethe_scalar(*stopping, 0.5 * (energy + predicted))
        if event == SegmentEvent.LAYER_BOUNDARY and length == stop:
            final = cutoff
        elif final <= cutoff:
            raise ValueError("midpoint prediction crosses cutoff, shorten the flight")
    clock = state.clock_ang + length / beta_from_keV_scalar(0.5 * (energy + final))
    return (
        FlightState(
            final,
            clock,
            max(0.0, state.elastic_depth - length * elastic),
            max(0.0, state.hard_depth - length * hard),
        ),
        length,
        event,
    )


def advance(
    state: FlightState,
    visits,
    distance_ang,
    tables: ShellInelasticTables,
    *,
    elastic_rate,
    cutoff_keV,
    max_dE_frac=0.05,
) -> FlightEnd:
    """Advance to a collision, cutoff, energy cap or the requested horizon.

    Each (start, end, region) refers to the same ray origin. Integrate
    dτ=μ ds only in material. Hold hazards at row-start energy. In gaps
    only the clock changes. No straggling, mixed elastic or radiative events.
    Source: PENELOPE-2024 §4.2, restricted collision model, with the
    deterministic midpoint rule in the shell-visit-flight derivation.
    An empty visit list gives free drift. Validation: shell-visit-flight
    """
    visits = tuple(visits)
    _validate(visits, distance_ang, tables, cutoff_keV, state.energy_keV)
    if not (
        0 < max_dE_frac < 1
        and state.elastic_depth >= 0
        and state.hard_depth >= 0
        and np.isfinite(state.clock_ang)
    ):
        raise ValueError("invalid fractional cap, clock or optical depth")
    cursor = 0.0
    for start, end, region in visits:
        state = state.drift(start - cursor)
        energy = state.energy_keV
        hard, _, _ = _hazard(tables, region, energy)
        state, length, event = _step(
            state,
            end - start,
            tables.soft_stopping_tables[region],
            elastic_rate(region, energy),
            hard,
            cutoff_keV,
            max_dE_frac,
        )
        if event != SegmentEvent.LAYER_BOUNDARY or state.energy_keV == cutoff_keV:
            # Retain the exact boundary coordinate for a coincident event.
            distance = end if length == end - start else start + length
            return FlightEnd(state, distance, event, region, energy)
        cursor = end
    return FlightEnd(
        state.drift(distance_ang - cursor), distance_ang, SegmentEvent.SUBSTEP, -1, state.energy_keV
    )


@dataclass(frozen=True)
class Collision:
    """Post-collision kinetic energy excludes any local cutoff deposit."""

    energy_keV: float
    direction: np.ndarray
    channel: int
    transfer_keV: float
    deposit_keV: float
    binding_keV: float
    secondary: LaunchState | None


def collide(
    hit: FlightEnd,
    tables: ShellInelasticTables,
    origin,
    direction,
    *,
    parent_key,
    ordinal,
    hard_counter,
    cutoff_keV,
    threshold_keV,
    t0_ang=0.0,
) -> Collision:
    """Resolve a scheduled shell event using four consecutive parent hard draws.

    Launch W minus binding only strictly above threshold. Use the actual
    collision position, including vacuum displacement, without a surface
    push. The daughter direction determines forward ownership on re-trace.
    At threshold deposit the kinetic share locally. Source: PENELOPE-2024
    §3.2.5.4, Eqs. 3.137–3.138 and the shell-secondary-transport record.
    Validation: shell-visit-flight
    """
    if hit.event != SegmentEvent.HARD_INELASTIC or hit.region < 0:
        raise ValueError("expected a hard shell collision")
    if not (0 <= threshold_keV < np.inf and ordinal >= 0 and hard_counter >= 0):
        raise ValueError("invalid secondary threshold or stream address")
    origin, direction = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    if (
        origin.shape != (3,)
        or not np.isfinite(origin).all()
        or direction.shape != (3,)
        or not np.isclose(np.linalg.norm(direction), 1.0, rtol=1e-12, atol=0.0)
    ):
        raise ValueError("expected finite origin and unit direction")
    r = hit.region
    mu, lo, f = _hazard(tables, r, hit.row_energy_keV)
    key = hard_keys_from_stream_keys([parent_key])[0]
    u, w, q, phi = (_stream_uniform_scalar(key, np.uint64(hard_counter + i)) for i in range(4))
    transfer, code, cosine, angle, sx, sy, sz, absorbed = _sample_hard_collision(
        u * mu,
        hit.row_energy_keV * 1e3,
        hit.state.energy_keV,
        cutoff_keV,
        w,
        q,
        phi,
        *direction,
        r,
        tables.channel_rate_per_ang,
        tables.n_channels[r],
        lo,
        f,
        tables.channel_ionization_eV,
        tables.channel_resonance_eV,
        tables.channel_branch,
        tables.channel_code,
        tables.cutoff_eV,
        True,
    )
    row = tables.result_fields(np.array([transfer]), np.array([code]))
    accounting = hard_event_energy_accounting(dict(row, layer=np.array([r])))
    kinetic = accounting["secondary_keV"][0]
    residual = hit.state.energy_keV - transfer
    if residual < 0:
        raise ValueError("shell transfer exceeds available kinetic energy")
    deposit = residual if absorbed else 0.0
    launch = None
    if kinetic > threshold_keV:
        keys = daughter_keys([parent_key], PROCESS_SHELL, [ordinal])
        position = origin + hit.distance_ang * direction
        launch = LaunchState(
            position[None, :],
            np.array([[sx, sy, sz]]),
            np.array([kinetic]),
            np.array([hit.state.clock_ang]),
            np.array([t0_ang]),
            keys,
            _radiative_keys(keys),
        )
    else:
        deposit += kinetic
    return Collision(
        0.0 if absorbed else residual,
        np.asarray(_rotate_direction_scalar(*direction, cosine, angle)),
        code,
        transfer,
        deposit,
        accounting["binding_keV"][0],
        launch,
    )


def _assembly_visits(geometry, origin_ang, direction, tables, distance_ang=np.inf):
    origins, directions = _validate_rays([origin_ang], [direction])
    if tables.materials != tuple(v.material for v in geometry._volumes):
        raise ValueError("shell material keys must match assembly occurrence order")
    starts, ends, regions = [], [], []
    for region, volume in enumerate(geometry._volumes):
        visits = list(volume.visits_mm(origins[0] / 1e7, directions[0]))
        if visits:
            for start, end in _distances(visits):
                starts.append(start)
                ends.append(end)
                regions.append(region)
    return material_visits(starts, ends, distance_ang, regions=regions)
