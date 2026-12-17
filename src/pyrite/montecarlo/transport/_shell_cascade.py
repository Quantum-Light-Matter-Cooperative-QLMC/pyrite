"""CPU reference electron cascades in a prepared assembly. Validation: shell-visit-flight"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import fsum
from operator import index

import numpy as np

from ._photon_geometry import PhotonGeometry
from ._shell_flight import FlightState, _assembly_visits, advance, collide
from .core_geometry import _rotate_direction_scalar
from .events import SegmentEvent
from .hard_inelastic import hard_keys_from_stream_keys
from .kinematics import _stream_uniform_scalar
from .shell_transport import ShellInelasticTables


@dataclass(frozen=True)
class Endpoint:
    """One flight end. None denotes escape. Deposits include soft and terminal loss."""

    key: np.uint64
    parent: np.uint64 | None
    event: SegmentEvent | None
    region: int
    position_ang: tuple[float, ...]
    clock_ang: float
    deposit_keV: float
    binding_keV: float
    escape_keV: float


def _depth(key, counter):
    u = _stream_uniform_scalar(key, np.uint64(counter))
    return -np.log(u) if u else np.inf


def _flight(geometry, tables, origin, direction, state, cutoff, rate):
    visits = _assembly_visits(geometry, origin, direction, tables)
    if not visits:
        return None
    return advance(state, visits, visits[-1][1], tables, elastic_rate=rate, cutoff_keV=cutoff)


def cascade(
    geometry,
    tables,
    origin_ang,
    direction,
    energy_keV,
    key,
    *,
    cutoff_keV,
    threshold_keV,
    elastic_rate,
    elastic_angles,
    clock_ang=0.0,
    max_steps=10000,
):
    """Follow one primary and its FIFO shell daughters to cutoff or last exit.

    Supply a per-Å rate and an elastic sampler (region, end keV, u, v)
    returning (polar cosine, azimuth in radians). PENELOPE-2024 §4.2,
    exponential survival with independent renewals after real collisions.
    A miss returns the initial kinetic energy at the launch point.
    Validation: shell-visit-flight
    """
    if not (
        0 < cutoff_keV < energy_keV < np.inf
        and tables.cutoff_eV <= 1000 * threshold_keV
        and 0 < threshold_keV < np.inf
        and np.isfinite(clock_ang)
        and 0 <= index(key) < 2**64
    ):
        raise ValueError("invalid energy, shell threshold, clock or stream key")
    limit = index(max_steps)
    queued: deque[tuple[np.uint64, np.uint64 | None, np.ndarray, np.ndarray, float, float]] = deque(
        [
            (
                np.uint64(index(key)),
                None,
                np.asarray(origin_ang, float),
                np.asarray(direction, float),
                energy_keV,
                clock_ang,
            )
        ]
    )
    rows = []
    while queued:
        key, parent, origin, ray, energy, clock = queued.popleft()
        cutoff = cutoff_keV if parent is None else threshold_keV
        hard_key = hard_keys_from_stream_keys([key])[0]
        elastic = hard = ordinal = 0
        state = None
        while True:
            if len(rows) >= limit:
                raise RuntimeError("assembly cascade step limit exhausted")
            if state is None:
                state = FlightState(energy, clock, _depth(key, elastic), _depth(hard_key, hard))
                elastic += 1
                hard += 1
            hit = _flight(geometry, tables, origin, ray, state, cutoff, elastic_rate)
            if hit is None or hit.region == -1:
                if hit is not None:
                    origin = origin + hit.distance_ang * ray
                    state = hit.state
                rows.append(
                    Endpoint(
                        key,
                        parent,
                        None,
                        -1,
                        tuple(origin),
                        state.clock_ang,
                        energy - state.energy_keV,
                        0.0,
                        state.energy_keV,
                    )
                )
                break
            point = origin + hit.distance_ang * ray
            clock = hit.state.clock_ang
            deposit = energy - hit.state.energy_keV
            energy = hit.state.energy_keV
            binding = 0.0
            state = None
            if hit.event == SegmentEvent.SUBSTEP:
                state = hit.state
            elif hit.event == SegmentEvent.ELASTIC:
                cosine, phi = elastic_angles(
                    hit.region,
                    energy,
                    _stream_uniform_scalar(key, np.uint64(elastic)),
                    _stream_uniform_scalar(key, np.uint64(elastic + 1)),
                )
                elastic += 2
                ray = np.asarray(_rotate_direction_scalar(*ray, cosine, phi))
            elif hit.event == SegmentEvent.HARD_INELASTIC:
                event = collide(
                    hit,
                    tables,
                    origin,
                    ray,
                    parent_key=key,
                    ordinal=ordinal,
                    hard_counter=hard,
                    cutoff_keV=cutoff,
                    threshold_keV=threshold_keV,
                )
                hard += 4
                ordinal += 1
                energy, ray = event.energy_keV, event.direction
                deposit += event.deposit_keV
                binding = event.binding_keV
                child = event.secondary
                if child is not None:
                    queued.append(
                        (
                            child.stream_keys[0],
                            key,
                            child.r_ang[0],
                            child.v_hat[0],
                            child.E_keV[0],
                            child.t_ang[0],
                        )
                    )
            if energy <= cutoff:
                deposit += energy
            rows.append(
                Endpoint(
                    key, parent, hit.event, hit.region, tuple(point), clock, deposit, binding, 0.0
                )
            )
            if energy <= cutoff:
                break
            origin = point
    return rows


@dataclass(frozen=True)
class AssemblyShellStage:
    """Nonradiative CPU replacement for photon-born electron kinetic energy.

    Each birth is a sampled material interaction. Its outward ray may
    escape immediately. PENELOPE-2024 §7.1, secondary stack substitution
    with no radiative return. A miss puts all kinetic energy in escape.
    Validation: photon-charged-coupling
    """

    geometry: PhotonGeometry
    tables: ShellInelasticTables
    threshold_eV: float
    elastic_rate: Callable
    elastic_angles: Callable | None
    max_steps: int = 10000

    def __post_init__(self):
        self.geometry._check_materials(self.tables.materials)
        if self.tables.projectile != "electron" or not (
            0 < self.tables.cutoff_eV <= self.threshold_eV < np.inf
        ):
            raise ValueError("expected electron tables with hard split at or below threshold")
        if len(self.tables.soft_stopping_tables) != len(self.geometry.paths) or any(
            grid[0] > np.log(self.threshold_eV * 1e-3)
            for grid, _ in self.tables.soft_stopping_tables
        ):
            raise ValueError("shell tables must cover the threshold in every occurrence")

    def validate_geometry(self, layers, boxes, width_ang, height_ang):
        if not isinstance(layers, PhotonGeometry) or self.geometry.digest != layers.digest:
            raise ValueError("shell stage must match the prepared assembly digest")

    def contains(self, rows):
        # Only called on this geometry's photon interaction products.
        return np.ones(len(rows["kinetic_eV"]), dtype=bool)

    def __call__(self, rows, seed):
        from .photon_coupling import ChargedStageResult

        cutoff = self.threshold_eV * 1e-3
        energies = rows["kinetic_eV"]
        clocks = rows.get("time_ang", np.zeros(len(energies)))
        budget = np.empty((3, len(energies)))
        for i, energy in enumerate(energies):
            endpoints = cascade(
                self.geometry,
                self.tables,
                rows["position_ang"][i],
                rows["direction"][i],
                energy * 1e-3,
                rows["key"][i],
                cutoff_keV=cutoff,
                threshold_keV=cutoff,
                elastic_rate=self.elastic_rate,
                elastic_angles=self.elastic_angles,
                clock_ang=clocks[i],
                max_steps=self.max_steps,
            )
            budget[:, i] = (
                fsum(p.escape_keV for p in endpoints),
                fsum(p.deposit_keV for p in endpoints),
                fsum(p.binding_keV for p in endpoints),
            )
        budget *= 1000
        if not np.allclose(budget.sum(axis=0), energies, rtol=2e-12, atol=1e-8):
            raise RuntimeError("shell cascade failed energy closure")
        photons = dict(
            position_ang=np.empty((0, 3)),
            direction=np.empty((0, 3)),
            energy_eV=np.empty(0),
            parent=np.empty(0, dtype=int),
            ordinal=np.empty(0, dtype=int),
        )
        return ChargedStageResult(budget[0], budget[1], budget[2], np.zeros(len(energies)), photons)
