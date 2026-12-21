"""Lineage-controlled photon histories with ordinary detector hits (#341).

Chains the standalone first-flight navigator and interaction samplers into a
lineage-keyed photon queue. Charged daughters are returned as handoff rows for
the charged launch boundary; they are not transported here. Filter plates and
detectors enter as sample-frame boxes and apertures converted from lab poses.
The opt-in CPU aperture runner supplies source adapters and observation identity;
an explicit CUDA backend uses device flights/final states with host orchestration.
Coordinates are sample-frame Å, energies eV.
"""

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from math import fsum
from typing import NamedTuple

import numpy as np

from ..._native_cpu import load_philox_cpu
from ..._planar_geometry import PlanarPose
from ...materials import CATALOG, MediumSpec
from ...materials._composition import resolve_composition
from ...materials.photon_cross_sections import EPDL_E_MAX_EV, EPDL_E_MIN_EV, _atomic_number
from ...photon_arrival import advance_photon_clock
from ..eadl_relaxation import EADLRelaxation, load_eadl_relaxation
from ._photon_geometry import PhotonGeometry
from .pair_production import PAIR_THRESHOLD_EV, _mix, sample_pair
from .photoelectric import _sample_photoelectric
from .photon_navigation import (
    PHOTON_CHANNEL_ORDER,
    PhotonBox,
    _BooleanRegion,
    scene_first_interactions,
    validate_photon_regions,
)
from .photon_scattering import sample_compton, sample_rayleigh
from .relaxation import SampledRelaxationCascade, sample_relaxation_cascade

ELECTRON, POSITRON = 0, 1
#: Charged-row ``channel`` for relaxation (Auger/Coster–Kronig) electrons.
RELAXATION_CHANNEL = len(PHOTON_CHANNEL_ORDER)

_PHOTON_HISTORY_SALT = np.uint64(0x5BE0CD19137E2179)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_ANG_PER_MM = 1.0e7
_ONE = np.uint64(1)

_LEDGER_TERMS = (
    "escaped_eV",
    "detected_eV",
    "deposited_eV",
    "terminal_binding_eV",
    "transition_defect_eV",
    "charged_kinetic_eV",
    "positron_rest_eV",
    "unresolved_eV",
)


@dataclass(frozen=True, slots=True)
class PhotonAperture:
    """Absorbing rectangular aperture outside modeled material, sample frame [Å].

    ``x_axis`` and ``y_axis`` are orthonormal; the accepting face looks along
    ``normal = x_axis × y_axis``, so a hit requires ``direction · normal > 0``.
    The closed rectangle is ``|u| <= half_width_ang``, ``|v| <= half_height_ang``.
    The tracker refuses an aperture that enters any modeled body.
    """

    center_ang: tuple[float, float, float]
    x_axis: tuple[float, float, float]
    y_axis: tuple[float, float, float]
    half_width_ang: float
    half_height_ang: float

    def __post_init__(self) -> None:
        vectors = np.array([self.center_ang, self.x_axis, self.y_axis], dtype=float)
        if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
            raise ValueError("aperture center and axes must be finite 3-vectors")
        basis = vectors[1:]
        if not np.allclose(basis @ basis.T, np.eye(2), rtol=0.0, atol=1e-12):
            raise ValueError("aperture axes must be orthonormal")
        sizes = np.array([self.half_width_ang, self.half_height_ang], dtype=float)
        if not np.isfinite(sizes).all() or np.any(sizes <= 0.0):
            raise ValueError("aperture half sizes must be finite and positive")

    @classmethod
    def from_pose(cls, pose: PlanarPose, size_mm, sample_to_lab) -> "PhotonAperture":
        """Lab-frame detector pose [mm] as a sample-frame aperture [Å].

        ``sample_to_lab`` is ``R`` with ``v_lab = R v_sample`` (``geometry.sample_to_lab_R``);
        the lab origin is the sample entrance origin, so positions rotate
        without translation. The pose's downstream ``+z`` becomes ``normal``.

        Validation: photon-scene-navigation
        """
        rotation = _rotation(sample_to_lab)
        width, height = (float(v) for v in size_mm)
        return cls(
            tuple(rotation.T @ np.asarray(pose.center_mm) * _ANG_PER_MM),
            tuple(rotation.T @ np.asarray(pose.x_axis)),
            tuple(rotation.T @ np.asarray(pose.y_axis)),
            width * _ANG_PER_MM / 2,
            height * _ANG_PER_MM / 2,
        )

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.x_axis, self.y_axis)

    def region(self):
        """Zero-thickness rectangle for :func:`validate_photon_regions`.

        Validation: photon-scene-navigation
        """
        axes = np.array([self.x_axis, self.y_axis, self.normal])
        half = np.array([self.half_width_ang, self.half_height_ang, 0.0])
        return np.asarray(self.center_ang, dtype=float), axes, half

    def intersect(self, origins: np.ndarray, directions: np.ndarray):
        """Forward hit distance [Å] (inf on a miss) and local ``(u, v)`` [Å].

        Validation: photon-history-queue
        """
        normal = self.normal
        center = np.asarray(self.center_ang, dtype=float)
        facing = directions @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(facing > 0.0, ((center - origins) @ normal) / facing, np.inf)
        distance = np.where(distance > 0.0, distance, np.inf)
        finite = np.isfinite(distance)
        local = np.full((origins.shape[0], 2), np.nan)
        offset = origins[finite] + distance[finite, None] * directions[finite] - center
        local[finite] = offset @ np.array([self.x_axis, self.y_axis]).T
        inside = (np.abs(local[:, 0]) <= self.half_width_ang) & (
            np.abs(local[:, 1]) <= self.half_height_ang
        )
        return np.where(inside, distance, np.inf), np.where(inside[:, None], local, np.nan)


def _rotation(sample_to_lab) -> np.ndarray:
    """Require a proper orthogonal sample-to-lab map, preserving handedness.

    A reflection reverses cross-product aperture normals and is not a rotation.
    Validation: photon-scene-navigation
    """
    rotation = np.asarray(sample_to_lab, dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-12)
        or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("sample_to_lab must be a 3x3 rotation matrix")
    return rotation


def photon_box_from_pose(
    pose: PlanarPose, size_mm, thickness_mm: float, material: str | MediumSpec, sample_to_lab
) -> PhotonBox:
    """Lab-frame finite plate (e.g. ``FilterPlate`` fields) as a sample-frame box.

    Composition resolves through the material catalog [atoms/Å³]; sizes are
    full widths [mm]. Rotation convention as :meth:`PhotonAperture.from_pose`.
    Validation: photon-scene-navigation
    """
    rotation = _rotation(sample_to_lab)
    width, height = (float(v) for v in size_mm)
    axes = np.array([pose.x_axis, pose.y_axis, pose.normal], dtype=float) @ rotation
    return PhotonBox(
        tuple(rotation.T @ np.asarray(pose.center_mm) * _ANG_PER_MM),
        tuple(tuple(axis) for axis in axes),
        (width * _ANG_PER_MM / 2, height * _ANG_PER_MM / 2, float(thickness_mm) * _ANG_PER_MM / 2),
        tuple(resolve_composition(material, catalog=CATALOG)),
    )


@dataclass(frozen=True, slots=True)
class PhotonHistories:
    """Terminal records of one batch; each mapping holds equal-length arrays.

    ``exits``: escaped photons at their last interaction point (or source)
    with ``detected`` and aperture ``local_ang``. ``charged``: electron and
    positron handoff rows with lineage ``key`` and producing ``channel``.
    ``interactions``: every sampled collision. ``ledger``: weighted energy
    terms per sorted unique ``history_id``; ``escaped_eV`` excludes
    ``detected_eV``. See :func:`ledger_residual_eV`.
    """

    exits: Mapping[str, np.ndarray]
    charged: Mapping[str, np.ndarray]
    interactions: Mapping[str, np.ndarray]
    ledger: Mapping[str, np.ndarray]


def photon_stream_key(seed, history_id, event_id):
    """Root photon stream key from (seed, primary history, source event).

    Independent of batch position, queue order and the electron/pair salts.
    Validation: photon-history-queue
    """
    with np.errstate(over="ignore"):
        x = np.uint64(seed) ^ _PHOTON_HISTORY_SALT
        x = _mix(x + _GOLDEN * (np.asarray(history_id, dtype=np.uint64) + _ONE))
        return _mix(x + _GOLDEN * (np.asarray(event_id, dtype=np.uint64) + _ONE))


def daughter_stream_key(parent_key, ordinal):
    """Key of an interaction's ``ordinal``-th emitted particle (photon or charged).

    Validation: photon-history-queue
    """
    with np.errstate(over="ignore"):
        return _mix(np.uint64(parent_key) + _GOLDEN * (np.uint64(ordinal) + _ONE))


class _Photon(NamedTuple):
    """One pending flight; ``row`` indexes the sorted unique history ids."""

    position: np.ndarray
    direction: np.ndarray
    energy: float
    row: int
    weight: float
    key: np.uint64
    kind: int
    generation: int
    time_ang: float = 0.0


@dataclass(slots=True)
class _Queue:
    """Pending photons plus terminal record lists for one batch."""

    histories: np.ndarray
    photon_cutoff_eV: float
    electron_cutoff_eV: float
    timed: bool = False
    pending: list[_Photon] = field(default_factory=list)
    exits: list[tuple] = field(default_factory=list)
    charged: list[tuple] = field(default_factory=list)
    interactions: list[tuple] = field(default_factory=list)
    # Most histories contribute to only one or two ledger columns.
    terms: dict[str, defaultdict[int, list[float]]] = field(
        default_factory=lambda: {name: defaultdict(list) for name in _LEDGER_TERMS}
    )
    photo_shells: dict = field(default_factory=dict)

    def book(self, name: str, row: int, energy_eV: float) -> None:
        self.terms[name][row].append(energy_eV)

    def take_generation(self, limit: int) -> list[_Photon]:
        """Drain in lineage order and book capped photons before sampling."""
        active = []
        for p in self.pending:
            if p.generation >= limit:
                self.book("unresolved_eV", p.row, p.weight * p.energy)
            else:
                active.append(p)
        self.pending = []
        return active

    def photon(self, parent: _Photon, ordinal: int, position, direction, energy_eV) -> None:
        """Queue a daughter photon, or deposit it at or below the photon cutoff."""
        if energy_eV <= self.photon_cutoff_eV:
            self.book("deposited_eV", parent.row, parent.weight * energy_eV)
            return
        self.pending.append(
            parent._replace(
                position=position,
                direction=np.asarray(direction, dtype=float),
                energy=float(energy_eV),
                key=daughter_stream_key(parent.key, ordinal),
                generation=parent.generation + 1,
            )
        )

    def particle(self, parent: _Photon, ordinal, species, channel, position, direction, kinetic_eV):
        """Hand a charged daughter off; deposit sub-cutoff electrons locally."""
        energy = parent.weight * kinetic_eV
        if species == ELECTRON and kinetic_eV <= self.electron_cutoff_eV:
            self.book("deposited_eV", parent.row, energy)
            return
        self.book("charged_kinetic_eV", parent.row, energy)
        self.charged.append(
            (species, channel, position, direction, kinetic_eV, parent.weight, parent.row,
             daughter_stream_key(parent.key, ordinal), parent.kind, parent.generation + 1,
             parent.time_ang)
        )  # fmt: skip


def _isotropic(draws: Iterator[float]) -> np.ndarray:
    """Uniform direction on the sphere from two uniforms: cosθ=1-2u, φ=2πu."""
    cosine = 1.0 - 2.0 * next(draws)
    azimuth = 2.0 * np.pi * next(draws)
    sine = np.sqrt(max(0.0, 1.0 - cosine * cosine))
    return np.array([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine])


def _emit_relaxation(queue, parent, cascade: SampledRelaxationCascade, draws, position, first):
    """Isotropic relaxation particles (ordinals from ``first``) and binding remainder.

    Two direction draws per emitted particle follow the whole cascade.
    Validation: photon-history-queue, eadl-sampled-relaxation
    """
    for ordinal, transition in enumerate(cascade.transitions, start=first):
        emitted = _isotropic(draws)
        if transition.kind == "photon":
            queue.photon(parent, ordinal, position, emitted, transition.energy_eV)
        else:
            queue.particle(
                parent, ordinal, ELECTRON, RELAXATION_CHANNEL, position, emitted,
                transition.energy_eV,
            )  # fmt: skip
    budget = cascade.energy_budget
    queue.book("terminal_binding_eV", parent.row, parent.weight * budget.terminal_binding_eV)
    queue.book(
        "transition_defect_eV", parent.row, parent.weight * budget.transition_energy_defect_eV
    )


def _photoabsorb(queue, parent: _Photon, channel, element, relaxation, rng, position) -> None:
    """Photoelectron, isotropic relaxation particles and binding remainder.

    Validation: photon-history-queue
    """
    cutoff = min(queue.photon_cutoff_eV, queue.electron_cutoff_eV)
    draws = iter(rng.random, None)
    event = _sample_photoelectric(
        element,
        parent.energy,
        parent.direction,
        relaxation,
        cutoff,
        draws,
        shell_cache=queue.photo_shells,
        sauter=getattr(rng, "sauter_delta", None),
    )
    queue.particle(
        parent, 0, ELECTRON, channel, position, event.electron_direction,
        event.electron_energy_eV,
    )  # fmt: skip
    _emit_relaxation(queue, parent, event.relaxation, draws, position, 1)


def _compton(queue, parent: _Photon, channel, relaxation, rng, position, element) -> None:
    """Compton photon 0, recoil 1, then the vacancy's sampled EADL cascade from 2.

    Following Geant4's Penelope Compton design, the sampled subshell vacancy
    relaxes through the same EADL cascade as photoabsorption (relaxation cutoff
    the smaller of the photon/electron cutoffs), but for every EADL subshell
    with transitions and any Z (no K/L/M or 5 < Z < 105 restriction), and
    energy closes through the signed ETR defect rather than by dropping
    secondaries. Draw order: Compton draws, one per
    cascade decay, then two per emitted particle. The injected EADL model must
    hold the vacancy with the Compton binding, so E = E' + T + U_i closes
    through the cascade partition.
    Validation: photon-history-queue, eadl-sampled-relaxation
    """
    draws = iter(rng.random, None)
    event = sample_compton(element, parent.energy, parent.direction, draws)
    queue.photon(parent, 0, position, event.photon_direction, event.photon_energy_eV)
    queue.particle(
        parent, 1, ELECTRON, channel, position, event.electron_direction,
        event.electron_energy_eV,
    )  # fmt: skip
    binding = {s.shell_designator: s.binding_energy_eV for s in relaxation.subshells}
    if binding.get(event.subshell_designator) != event.binding_energy_eV:
        raise ValueError("Compton vacancy binding does not match the EADL relaxation data")
    cutoff = min(queue.photon_cutoff_eV, queue.electron_cutoff_eV)
    cascade = sample_relaxation_cascade(relaxation, event.subshell_designator, cutoff, draws)
    _emit_relaxation(queue, parent, cascade, draws, position, 2)


def _interact(queue, parent: _Photon, channel, element, relaxation, rng, position) -> None:
    """Dispatch one sampled collision to its conditional final-state sampler.

    Daughter ordinals: scattered photon 0, recoil 1, then Compton-vacancy
    relaxation particles in cascade order; photoelectron 0 then relaxation
    particles in cascade order; pair electron 0, positron 1.

    Validation: photon-history-queue
    """
    energy, direction = parent.energy, parent.direction
    name = PHOTON_CHANNEL_ORDER[channel]
    if name == "photoelectric":
        _photoabsorb(queue, parent, channel, element, relaxation, rng, position)
    elif name == "incoherent":
        _compton(queue, parent, channel, relaxation, rng, position, element)
    elif name == "coherent":
        event = sample_rayleigh(element, energy, direction, iter(rng.random, None))
        queue.photon(parent, 0, position, event.photon_direction, event.photon_energy_eV)
    else:
        pair = sample_pair(energy, _atomic_number(element), direction, rng)
        queue.book("positron_rest_eV", parent.row, parent.weight * PAIR_THRESHOLD_EV)
        queue.particle(parent, 0, ELECTRON, channel, position, pair.electron_direction,
                       pair.electron_eV)  # fmt: skip
        queue.particle(parent, 1, POSITRON, channel, position, pair.positron_direction,
                       pair.positron_eV)  # fmt: skip


def _validate_batch(position_ang, direction, energy_eV, weight, history_id, event_id):
    position = np.asarray(position_ang, dtype=float)
    direction = np.asarray(direction, dtype=float)
    energy, weight = np.asarray(energy_eV, dtype=float), np.asarray(weight, dtype=float)
    history, event = np.asarray(history_id), np.asarray(event_id)
    n = energy.shape[0] if energy.ndim == 1 else -1
    if position.shape != (n, 3) or direction.shape != (n, 3):
        raise ValueError("positions and directions must have shape (N, 3) matching energies (N,)")
    if any(a.shape != (n,) for a in (weight, history, event)):
        raise ValueError("weights, history and event ids must have shape (N,)")
    if not (np.isfinite(position).all() and np.isfinite(direction).all()):
        raise ValueError("photon positions and directions must be finite")
    if not np.allclose(np.linalg.norm(direction, axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("photon directions must be unit vectors")
    if not np.isfinite(weight).all() or np.any(weight <= 0.0):
        raise ValueError("photon weights must be finite and positive")
    if not np.isfinite(energy).all() or np.any(energy > EPDL_E_MAX_EV):
        raise ValueError("photon energy is outside the EPDL2025 attenuation domain")
    return position, direction, energy, weight, *_validate_ids(history, event)


def _validate_ids(history: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative ids representable as int64; stream keys own uniqueness."""
    if history.size and not (
        np.issubdtype(history.dtype, np.integer) and np.issubdtype(event.dtype, np.integer)
    ):
        raise ValueError("history and event ids must be integers")
    if history.size and (history.min() < 0 or event.min() < 0):
        raise ValueError("history and event ids must be non-negative")
    if history.size and (
        int(history.max()) > np.iinfo(np.int64).max or int(event.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError("history and event ids must fit in int64")
    return history.astype(np.int64), event.astype(np.int64)


def _root_keys(seed, history, event, stream_key) -> np.ndarray:
    """Lineage keys of the source photons; each must name a unique stream.

    Validation: photon-charged-coupling
    """
    if stream_key is None:
        if len({(int(h), int(e)) for h, e in zip(history, event, strict=True)}) != history.size:
            raise ValueError("(history_id, event_id) pairs must be unique")
        return photon_stream_key(seed, history, event)
    keys = np.asarray(stream_key)
    if keys.shape != history.shape or (keys.size and keys.dtype != np.uint64):
        raise ValueError("stream_key must be a uint64 array of shape (N,)")
    if np.unique(keys).size != keys.size:
        raise ValueError("stream keys must be unique")
    return keys.astype(np.uint64)


def _validate_options(energy, photon_cutoff_eV, electron_cutoff_eV, max_generations, source_kind):
    """Cutoffs, generation cap and integer source kinds; returns the kinds."""
    if not np.isfinite(photon_cutoff_eV) or photon_cutoff_eV < EPDL_E_MIN_EV:
        raise ValueError("photon cutoff must be finite and at least the EPDL minimum (1 eV)")
    if not np.isfinite(electron_cutoff_eV) or electron_cutoff_eV <= 0.0:
        raise ValueError("electron cutoff must be finite and positive")
    if np.any(energy <= photon_cutoff_eV):
        raise ValueError("source photon energies must exceed the photon cutoff")
    if not isinstance(max_generations, int) or max_generations < 1:
        raise ValueError("max_generations must be a positive integer")
    kinds = np.zeros(energy.shape, np.int64) if source_kind is None else np.asarray(source_kind)
    if kinds.shape != energy.shape or not np.issubdtype(kinds.dtype, np.integer):
        raise ValueError("source_kind must be an integer array of shape (N,)")
    return kinds


def _flight(
    queue,
    active: list[_Photon],
    layers,
    boxes,
    footprint,
    aperture,
    rngs,
    cuda=None,
    cuda_batch_size=65536,
    *,
    uniforms=None,
):
    """Advance one generation: record hits/escapes, return collisions and points.

    Validation: photon-history-queue
    """
    origins = np.array([p.position for p in active], dtype=float).reshape(-1, 3)
    directions = np.array([p.direction for p in active], dtype=float).reshape(-1, 3)
    energies = np.array([p.energy for p in active], dtype=float)
    if uniforms is None:
        uniforms = np.array([rng.random(2) for rng in rngs]).reshape(-1, 2)
    if isinstance(layers, PhotonGeometry):
        flight = layers.first_interactions(origins, directions, energies, uniforms)
    elif cuda is None:
        flight = scene_first_interactions(
            origins, directions, energies, uniforms, layers, boxes, **footprint
        )
    else:
        flight = cuda.cuda_first_flights(
            origins,
            directions,
            energies,
            uniforms,
            layers,
            boxes,
            batch_size=cuda_batch_size,
            **footprint,
        )
    hit_distance = np.full(len(active), np.inf)
    local = np.full((len(active), 2), np.nan)
    if aperture is not None and active:
        hit_distance, local = aperture.intersect(origins, directions)
    detected = hit_distance < flight["distance_ang"]
    collided = ~detected & np.isfinite(flight["distance_ang"])
    for i, p in enumerate(active):
        if collided[i]:
            continue
        queue.book("detected_eV" if detected[i] else "escaped_eV", p.row, p.weight * p.energy)
        queue.exits.append(
            (p.position, p.direction, p.energy, p.weight, p.row, p.key, p.kind, p.generation,
             detected[i], local[i],
             advance_photon_clock(p.time_ang, hit_distance[i]) if queue.timed else p.time_ang)
        )  # fmt: skip
    step = np.where(collided, flight["distance_ang"], 0.0)
    return flight, collided, origins + step[:, None] * directions


def _execution(backend, relaxation, batch_size):
    if backend is None:
        backend = "cpu"
    if backend not in ("cpu", "cuda"):
        raise ValueError("photon history backend must be 'cpu' or 'cuda'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("cuda_batch_size must be a positive integer")
    if backend == "cpu":
        return None
    if relaxation is not load_eadl_relaxation:
        raise ValueError("CUDA photon histories require canonical pinned EADL relaxation")
    from ..._backend import select_cupy_backend
    from . import photon_cuda_events

    select_cupy_backend()  # fail closed even for empty/all-unresolved batches
    return photon_cuda_events


def _collisions(
    queue,
    active,
    flight,
    collided,
    points,
    compositions,
    relaxation,
    rngs,
    cache,
    cuda,
    cuda_batch_size,
):
    """Preserve collision/daughter row order across CPU and device event waves."""
    products = (
        None
        if cuda is None
        else cuda.cuda_collision_products(
            active,
            flight,
            collided,
            compositions,
            rngs,
            cutoff_eV=min(queue.photon_cutoff_eV, queue.electron_cutoff_eV),
            batch_size=cuda_batch_size,
        )
    )
    for i in np.flatnonzero(collided):
        parent = active[i]
        if queue.timed:
            parent = parent._replace(
                time_ang=advance_photon_clock(parent.time_ang, flight["distance_ang"][i])
            )
        layer, element_index = int(flight["layer"][i]), int(flight["element"][i])
        element = compositions[layer][element_index][0]
        channel = int(flight["channel"][i])
        queue.interactions.append(
            (points[i], parent.energy, parent.row, parent.key, parent.generation, layer,
             element_index, channel)
        )  # fmt: skip
        if products is not None:
            cuda.apply_cuda_collision(queue, parent, points[i], products[int(i)])
        else:
            relaxes = PHOTON_CHANNEL_ORDER[channel] in ("photoelectric", "incoherent")
            if relaxes and element not in cache:
                cache[element] = relaxation(element)
            _interact(queue, parent, channel, element, cache.get(element), rngs[i], points[i])


def _source_clock(energy, source_time_ang):
    if source_time_ang is None:
        return np.zeros_like(energy)
    time = np.asarray(source_time_ang, dtype=float)
    if time.shape != energy.shape or not np.isfinite(time).all():
        raise ValueError("source clocks must match the photon energy vector and be finite")
    return time


def track_photon_histories(
    position_ang,
    direction,
    energy_eV,
    weight,
    history_id,
    event_id,
    layers: Sequence | PhotonGeometry,
    *,
    seed: int,
    photon_cutoff_eV: float,
    electron_cutoff_eV: float,
    source_kind=None,
    aperture: PhotonAperture | None = None,
    boxes: Sequence[PhotonBox] = (),
    width_ang=None,
    height_ang=None,
    max_generations: int = 1000,
    relaxation: Callable[[str], EADLRelaxation] = load_eadl_relaxation,
    stream_key=None,
    source_time_ang=None,
    backend=None,
    cuda_batch_size=65536,
) -> PhotonHistories:
    """Transport analog photons to escape, detection, absorption or cutoff.

    Each flight samples one EPDL first collision (``photon_first_interactions``)
    from its own Philox stream keyed by lineage, then the selected conditional
    sampler: Rayleigh, Compton (impulse approximation; its subshell vacancy
    relaxes through the sampled EADL cascade), EPDL subshell
    photoabsorption with a sampled EADL cascade, or PENELOPE pair kinematics
    for nuclear and electron-field pairs (triplet simulated as a pair).
    Relaxation photons and electrons are emitted isotropically. Daughter
    photons at or below ``photon_cutoff_eV`` and electrons at or below
    ``electron_cutoff_eV`` deposit locally; positrons are always handed off
    with ``2 m_e c²`` booked as pending rest energy. Relaxation stops at
    shells bound at or below the smaller cutoff; their binding stays terminal.

    A prepared PhotonGeometry replaces layers and boxes. Its paths
    index the interaction table, including repeated visits to one solid.
    The following convex restrictions apply to the legacy route.

    ``boxes`` (e.g. filter plates from :func:`photon_box_from_pose`) join
    the same navigation, so photons scatter, fluoresce and re-enter across
    target, vacuum gaps and filters; regions index ``layers`` then ``boxes``.
    The aperture is an absorbing boundary: a photon is detected when its
    forward aperture distance is shorter than its sampled collision distance.
    Overlapping bodies, or an aperture entering material, raise. A photon
    with no further collision escapes; straight lines cross each convex
    region once, so no later re-entry exists. Photons whose lineage
    reaches ``max_generations`` interactions are unresolved, never absorbed.

    Per history (weighted, eV): incident = escaped + detected + deposited +
    terminal binding + transition defect + charged kinetic + positron rest +
    unresolved, to floating-point roundoff. Order, chunking and batch position
    do not change any history: draws depend only on (seed, history, event,
    daughter ordinals). ``stream_key`` (uint64, unique) instead supplies the
    source keys of photons returned by a charged stage; ids then only label
    histories. With ``source_time_ang``, the exit and charged tables retain
    absolute clocks in Å/c (escape to infinity is represented by infinity).
    Source photons need ``photon_cutoff_eV < E <= 100 GeV``.
    History and event labels must be nonnegative integers fitting int64.
    Prepared assemblies default to automatic selection (also backend="auto").
    With CUDA or ROCm configured, eligible batches of at least 4096 photons
    use the device. Smaller and unsupported batches use the CPU. Specify
    backend="cpu" to force CPU execution. Legacy geometry defaults to CPU.
    For prepared planar assemblies, ``backend="cuda"`` runs CuPy (CUDA or
    ROCm) with one unit-weight source per history, 1 keV cutoffs, at most
    100 keV input energy. The supported
    elements are Al, Si, Cu, Ge, Ga, As, Se, Au and Pb. Unsupported inputs
    raise. CPU remains the reference for arbitrary assemblies.
    For legacy geometry, ``backend="cuda"`` explicitly selects device flights and all conditional
    samplers, with host-controlled lineage/Philox waves and fsum ledgers. No
    host sampler fallback occurs. ``cuda_batch_size`` bounds wave admission;
    prefixes/buffers grow only for unfinished events with original stream
    states, so batching does not define RNG identity. Canonical pinned EADL
    tables are required on CUDA; injected relaxation callbacks remain CPU-only.
    Source: PENELOPE-2024 §1.4 and §2.4 (photon histories, pair kinematics),
    ENDF-102 File 28; component samplers' own ledger claims.
    Validation: photon-history-queue, photon-scene-navigation
    """
    position, direction, energy, weight, history, event = _validate_batch(
        position_ang, direction, energy_eV, weight, history_id, event_id
    )
    kinds = _validate_options(
        energy, photon_cutoff_eV, electron_cutoff_eV, max_generations, source_kind
    )
    footprint = {"width_ang": width_ang, "height_ang": height_ang}
    surfaces = () if aperture is None else (aperture.region(),)
    if isinstance(layers, PhotonGeometry):
        if boxes or width_ang is not None or height_ang is not None:
            raise ValueError("prepared photon geometry owns all material bounds")
        compositions = layers._validate(surfaces)
        if backend in (None, "auto", "cuda"):
            from ._resident_dispatch import dispatch

            result = dispatch(
                backend,
                layers,
                compositions,
                (position, direction, energy, weight, history, event),
                seed=seed,
                stream_key=stream_key,
                source_time=source_time_ang,
                kinds=kinds,
                aperture=aperture,
                photon_cutoff=photon_cutoff_eV,
                electron_cutoff=electron_cutoff_eV,
                generations=max_generations,
                relaxation=relaxation,
                batch_size=cuda_batch_size,
            )
            if result is not None:
                return result
            backend = "cpu"
    else:
        if backend not in (None, "cpu") and any(isinstance(box, _BooleanRegion) for box in boxes):
            raise ValueError("Boolean filters require CPU photon transport")
        validate_photon_regions(layers, boxes, surfaces=surfaces, **footprint)
        compositions = [layer[2] for layer in layers] + [box.composition for box in boxes]
    cuda = _execution(backend, relaxation, cuda_batch_size)
    histories, rows = np.unique(history, return_inverse=True)
    time = _source_clock(energy, source_time_ang)
    queue = _Queue(
        histories,
        float(photon_cutoff_eV),
        float(electron_cutoff_eV),
        timed=source_time_ang is not None,
    )
    keys = _root_keys(seed, history, event, stream_key)
    queue.pending = [
        _Photon(position[i], direction[i], float(energy[i]), int(rows[i]), float(weight[i]),
                keys[i], int(kinds[i]), 0, float(time[i]))
        for i in range(energy.size)
    ]  # fmt: skip
    cache: dict[str, EADLRelaxation] = {}
    native = load_philox_cpu() if cuda is None else None
    while queue.pending:
        active = queue.take_generation(max_generations)
        if native is None:
            rngs = [np.random.Generator(np.random.Philox(key=int(p.key))) for p in active]
            uniforms = None
        else:
            rngs, uniforms = native.philox_flight([int(p.key) for p in active])
        flight, collided, points = _flight(
            queue,
            active,
            layers,
            boxes,
            footprint,
            aperture,
            rngs,
            cuda,
            cuda_batch_size,
            uniforms=uniforms,
        )
        _collisions(
            queue,
            active,
            flight,
            collided,
            points,
            compositions,
            relaxation,
            rngs,
            cache,
            cuda,
            cuda_batch_size,
        )
    return _assemble(queue, rows, energy * weight)


def _columns(records: list[tuple], names: Sequence[str], shapes: Mapping[str, tuple]):
    """Transpose record tuples into named arrays, keeping empty shapes."""
    columns = list(zip(*records, strict=True)) if records else [()] * len(names)
    out = {}
    for name, values in zip(names, columns, strict=True):
        array = np.array(values)
        out[name] = array.reshape((len(records), *shapes.get(name, ())))
    return out


def _assemble(queue: _Queue, rows, incident) -> PhotonHistories:
    vector = {"position_ang": (3,), "direction": (3,), "local_ang": (2,)}
    exits = _columns(
        queue.exits,
        ("position_ang", "direction", "energy_eV", "weight", "row", "key", "source_kind",
         "generation", "detected", "local_ang", "time_ang"),
        vector,
    )  # fmt: skip
    charged = _columns(
        queue.charged,
        ("species", "channel", "position_ang", "direction", "kinetic_eV", "weight", "row",
         "key", "source_kind", "generation", "time_ang"),
        vector,
    )  # fmt: skip
    interactions = _columns(
        queue.interactions,
        ("position_ang", "energy_eV", "row", "key", "generation", "layer", "element", "channel"),
        vector,
    )
    if not queue.timed:
        exits.pop("time_ang")
        charged.pop("time_ang")
    for table in (exits, charged, interactions):
        table["history_id"] = queue.histories[table.pop("row").astype(np.int64)]
        table["key"] = table["key"].astype(np.uint64)
    ledger = {"history_id": queue.histories}
    if rows.size == queue.histories.size:
        # One source per history makes rows a permutation of the sorted history indices.
        totals = np.empty(rows.size)
        totals[rows] = incident
    else:
        # Preserve source order within each history without rescanning the
        # entire incident array once per history.
        grouped = [[] for _ in queue.histories]
        for row, value in zip(rows, incident, strict=True):
            grouped[row].append(value)
        totals = np.array([fsum(values) for values in grouped])
    ledger["incident_eV"] = totals
    for name in _LEDGER_TERMS:
        column = np.zeros(queue.histories.size)
        for row, values in queue.terms[name].items():
            column[row] = fsum(values)
        ledger[name] = column
    ledger["complete"] = ledger["unresolved_eV"] == 0.0
    return PhotonHistories(exits, charged, interactions, ledger)


def ledger_residual_eV(ledger: Mapping[str, np.ndarray]) -> np.ndarray:
    """Incident minus all terminal terms per history; zero up to roundoff.

    Validation: photon-history-queue
    """
    return ledger["incident_eV"] - sum(ledger[name] for name in _LEDGER_TERMS)


def _weighted_photon_counts(
    energy: np.ndarray, weight: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Bin-local weighted hit counts for validated increasing energy edges.

    Source: ordinary weighted bin integration, ADR-0020. Bins are left-closed,
    right-open except for the included final edge. Direct bin accumulation
    avoids cancellation against larger weights in other bins or outside the
    band. No in-band hits gives zero counts; normalization is left to callers.
    Validation: photon-history-queue, photon-continuous-source-scoring
    """
    inside = (energy >= edges[0]) & (energy <= edges[-1])
    bins = np.searchsorted(edges[1:-1], energy[inside], side="right")
    return np.bincount(bins, weights=weight[inside], minlength=edges.size - 1)


def detected_spectrum(histories: PhotonHistories, edges_eV, n_primaries: int) -> np.ndarray:
    """Weighted aperture hits per primary per eV in each energy bin.

    This is an aperture-integrated count density, not a per-steradian
    spectrum; compare it with directional results only through a derived
    solid-angle estimator. ``n_primaries`` is the fixed population denominator.
    Validation: photon-history-queue
    """
    edges = np.asarray(edges_eV, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("energy edges must be strictly increasing")
    if n_primaries <= 0:
        raise ValueError("n_primaries must be positive")
    exits = histories.exits
    hit = exits["detected"].astype(bool)
    counts = _weighted_photon_counts(exits["energy_eV"][hit], exits["weight"][hit], edges)
    return counts / (n_primaries * np.diff(edges))
