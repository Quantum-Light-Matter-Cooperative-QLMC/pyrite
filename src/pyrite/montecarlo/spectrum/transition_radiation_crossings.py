"""Planar boundary crossings of transported tracks, for transition radiation.

Transition radiation (TR) is emitted where a charge crosses a change of
dielectric response (#103). This module reduces ``energy_model="midpoint"``
transport rows to the physical crossings of the planar stack's ``z`` faces: the
entrance through ``z = 0``, every ``LAYER_BOUNDARY`` between layers of
different composition, and the ``EXIT_TOP``/``EXIT_BOTTOM`` faces. It derives
crossings from the row-event contract in
``docs/physics/beam-transport/transport-outputs.md`` and draws no random
numbers, so the records are a function of the transport result alone.

Only physical interfaces are recorded. ``SUBSTEP`` (and ``DELTA``) rows are
integration nodes and never close a row at a surface; a boundary between two
layers of equal composition has no dielectric contrast and is dropped and
counted. Lateral ``EXIT_SIDE`` faces are not planar-stack interfaces and are
counted, not recorded. Grooved runs and frozen rows are rejected.

:func:`crossing_amplitudes` evaluates each crossing's vacuum amplitude through
the stack (:func:`~pyrite.montecarlo.spectrum.transition_radiation.interface_transition_radiation_amplitude`)
and :func:`crossing_transition_radiation` sums them per history, so the entry,
exit and inner interfaces of one history interfere with their transport phases.
Histories add incoherently by default; ``coherence="bunch"`` keeps the
cross-history terms (coherent TR, CTR) through the distinct-pair bunch
estimator of the coherent-emission path.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ...materials.crystal import M_E_EV
from ..transport.events import (
    EVENT_EXIT_BOTTOM,
    EVENT_EXIT_SIDE,
    EVENT_EXIT_TOP,
    EVENT_GROOVE_SURFACE,
    EVENT_LAYER_BOUNDARY,
)
from .transition_radiation import interface_transition_radiation_amplitude

__all__ = [
    "VACUUM",
    "BoundaryCrossings",
    "boundary_crossings",
    "crossing_amplitudes",
    "crossing_transition_radiation",
    "history_field_sums",
]

#: ``layer_before``/``layer_after`` code of the vacuum outside either face.
VACUUM = -1
#: Identity marker of the run-case TR component (#103). v1: per-history or
#: bunch crossing superposition, Chantler layer permittivity, Ne_brem population.
#: v3: host sums from the fused Numba kernel (#1881), equal to rounding.
TRANSITION_MODEL = "planar-stack-crossings-v3"
_LAUNCH_POSITRON = 3  # transport.secondaries.LAUNCH_POSITRON, without its import cost
_ENTRY_ATOL_ANG = 1e-5  # the interface nudge allowed by check_segment_event_contract


@dataclass(frozen=True)
class BoundaryCrossings:
    """One row per physical crossing of a planar stack face, in track and time order.

    Attributes
    ----------
    electron_id, track_id
        Primary history and transported track (equal without a cascade).
    charge
        Track charge in units of ``e``: ``-1`` electrons, ``+1`` positrons.
    position_ang
        Crossing point ``(n, 3)`` in the slab frame [Å], ``z`` exactly on the
        interface plane (transport's sub-Å interface nudge removed).
    direction
        Unit velocity direction ``(n, 3)`` through the face. Transport keeps
        direction across a layer boundary, so it is the same on both sides.
    kinetic_energy_keV
        Kinetic energy at the crossing [keV], continuous across the face.
    time_ang
        Bunch arrival offset plus transport age at the crossing, ``t0 + t``
        [Å, ``c = 1``].
    interface
        Index of the plane ``z_interfaces_ang[interface]``.
    normal
        Unit face normal ``(n, 3)``, ``+z``: from the entrance face into the stack.
    layer_before, layer_after
        Media on the incoming and outgoing side: layer index or :data:`VACUUM`.
    z_interfaces_ang
        Plane depths ``(n_layers + 1,)`` [Å], entrance face first.
    n_matched_dropped
        Layer boundaries between equal compositions, not recorded.
    n_side_exits
        ``EXIT_SIDE`` rows, not recorded.
    straight_before_ang, straight_after_ang
        Straight path [Å] of the track on the incoming and outgoing side of the
        crossing: summed row lengths until the transported direction changes or
        the track ends; ``inf`` on a vacuum side (no transport scatters there).
        ``None`` for records not derived from transport rows. They bound the
        locally straight formation assumption (``optical_transition``).
    kinks_before_ang, kinks_after_ang
        Direction changes along the transported path away from the crossing on
        the incoming and outgoing side, ``(n, KINK_SLOTS, 2)``: path distance
        [Å] from the crossing and ``|v_hat_new - v_hat_old|``, nearest first,
        padded with ``(inf, 0)``. An ``inf`` second entry marks where the
        usable path ends (track end, or more kinks than slots). They feed the
        opt-in phase formation policy (``optical_transition_validity``).
        ``None`` for records not derived from transport rows; padding only on
        a vacuum side.
    """

    electron_id: np.ndarray
    track_id: np.ndarray
    charge: np.ndarray
    position_ang: np.ndarray
    direction: np.ndarray
    kinetic_energy_keV: np.ndarray
    time_ang: np.ndarray
    interface: np.ndarray
    normal: np.ndarray
    layer_before: np.ndarray
    layer_after: np.ndarray
    z_interfaces_ang: np.ndarray
    n_matched_dropped: int
    n_side_exits: int
    straight_before_ang: np.ndarray | None = None
    straight_after_ang: np.ndarray | None = None
    kinks_before_ang: np.ndarray | None = None
    kinks_after_ang: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.interface.size)


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _same_medium(a, b) -> bool:
    try:
        return bool(a == b)
    except ValueError:  # array-valued compositions
        return bool(np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object)))


def _stack_planes(segments, layers):
    if layers is None:
        return np.array([0.0, float(segments["thickness_ang"])]), [None]
    tops = np.array([float(top) for top, _, _ in layers])
    bots = np.array([float(bot) for _, bot, _ in layers])
    if tops.size == 0 or tops[0] != 0.0 or np.any(tops[1:] != bots[:-1]) or np.any(bots <= tops):
        raise ValueError("layers must be contiguous [(z_top, z_bot, composition), ...] from z = 0")
    return np.concatenate([tops[:1], bots]), [comp for _, _, comp in layers]


def _charges(segments, track):
    tracks = segments.get("secondary_tracks")
    if tracks is None or "launch_kind" not in tracks:
        return np.full(track.size, -1, dtype=np.int8)
    kind = np.empty(int(np.max(_host(tracks["track_id"]))) + 1, dtype=np.int8)
    kind[_host(tracks["track_id"])] = _host(tracks["launch_kind"])
    return np.where(kind[track] == _LAUNCH_POSITRON, 1, -1).astype(np.int8)


def boundary_crossings(
    segments, layers: Sequence[tuple[float, float, object]] | None = None
) -> BoundaryCrossings:
    """Physical planar-face crossings of a midpoint transport result.

    Parameters
    ----------
    segments
        :func:`pyrite.montecarlo.transport._simulate_trajectories` result with
        ``energy_model="midpoint"``, on host or device.
    layers
        The ``layers`` stack passed to transport, ``[(z_top, z_bot,
        composition), ...]``; compositions compare with ``==`` to find
        contrast-free boundaries. ``None`` is transport's single layer over
        ``[0, thickness_ang]``.

    Returns
    -------
    BoundaryCrossings
        Entry of each primary through ``z = 0``, every layer boundary with a
        change of composition, and every top or bottom exit.

    Validation: tr-crossing-superposition
    """
    if segments.get("event_kind") is None:
        raise ValueError("boundary crossings need midpoint rows (energy_model='midpoint')")
    kind = _host(segments["event_kind"]).astype(np.int8, copy=False)
    vacuum = segments.get("vacuum_elec_id")
    if np.any(kind == EVENT_GROOVE_SURFACE) or (vacuum is not None and _host(vacuum).size):
        raise ValueError("grooved entrance faces are not planar-stack interfaces")
    planes, media = _stack_planes(segments, layers)
    n_layers = planes.size - 1

    electron = _host(segments["electron_id"]).astype(np.int64, copy=False)
    track = segments.get("track_id")
    track = electron if track is None else _host(track).astype(np.int64, copy=False)
    order = np.lexsort(
        (_host(segments["substep_id"]), _host(segments["flight_id"]), track), axis=-1
    )
    kind, electron, track = kind[order], electron[order], track[order]
    r_mid = _host(segments["r_mid"])[order]
    v_hat = _host(segments["v_hat"])[order]
    length = _host(segments["L_ang"])[order]
    layer = _host(segments["layer"]).astype(np.int64, copy=False)[order]
    t0 = _host(segments["t0_ang"])[order]
    generation = segments.get("generation")
    primary = (
        np.ones(kind.size, dtype=bool) if generation is None else _host(generation)[order] == 0
    )

    # Entry: each primary track's first row starts on the entrance face.
    first = np.ones(kind.size, dtype=bool)
    first[1:] = track[1:] != track[:-1]
    entry = first & primary
    start = r_mid - 0.5 * length[:, None] * v_hat
    if np.any(np.abs(start[entry, 2]) > _ENTRY_ATOL_ANG) or np.any(layer[entry] != 0):
        raise ValueError("a primary track does not start on the entrance face z = 0")

    down = v_hat[:, 2] > 0.0
    boundary = kind == EVENT_LAYER_BOUNDARY
    after = np.where(down, layer + 1, layer - 1)
    matched = np.zeros(kind.size, dtype=bool)
    for i in np.flatnonzero(boundary):
        matched[i] = _same_medium(media[layer[i]], media[after[i]])
    top, bottom = kind == EVENT_EXIT_TOP, kind == EVENT_EXIT_BOTTOM
    face = (boundary & ~matched) | top | bottom

    index = np.concatenate([np.flatnonzero(entry), np.flatnonzero(face)])
    is_entry = np.arange(index.size) < np.count_nonzero(entry)
    position = np.where(
        is_entry[:, None],
        start[index],
        r_mid[index] + 0.5 * length[index, None] * v_hat[index],
    )
    interface = np.where(is_entry, 0, np.where(down[index], layer[index] + 1, layer[index]))
    position[:, 2] = planes[interface]
    energy = np.where(
        is_entry,
        _host(segments["E_start_keV"])[order][index],
        _host(segments["E_end_keV"])[order][index],
    )
    age = np.where(
        is_entry,
        _host(segments["t_start_ang"])[order][index],
        _host(segments["t_end_ang"])[order][index],
    )
    before = np.where(is_entry, VACUUM, layer[index])
    beyond = np.where(top[index] | bottom[index], VACUUM, after[index])
    beyond = np.where(is_entry, 0, beyond)
    if np.any((beyond < VACUUM) | (beyond >= n_layers)):
        raise ValueError("a layer boundary leads outside the stack")

    run_back, run_forward = _straight_runs(track, v_hat, length)
    # Entry: vacuum before, the first row's forward run after. A face at a
    # row end: that row's backward run before; the next row's forward run
    # after an inner boundary (transport keeps direction across it), vacuum
    # after an exit.
    following = np.minimum(index + 1, kind.size - 1)
    continues = (index + 1 < kind.size) & (track[following] == track[index])
    inner_after = np.where(continues, run_forward[following], 0.0)
    straight_before = np.where(is_entry, np.inf, run_back[index])
    straight_after = np.where(
        is_entry, run_forward[index], np.where(beyond == VACUUM, np.inf, inner_after)
    )

    # Same sides as the straight runs: backward from the row end before a
    # face; forward from the entry row start or the next row start after it.
    kinks_before = _kink_lists(track, v_hat, length, index, forward=False)
    kinks_before[is_entry] = (np.inf, 0.0)
    kinks_after = _kink_lists(
        track, v_hat, length, np.where(is_entry, index, following), forward=True
    )
    kinks_after[~is_entry & ((beyond == VACUUM) | ~continues)] = (np.inf, 0.0)
    kinks_after[~is_entry & (beyond != VACUUM) & ~continues, 0] = (0.0, np.inf)

    ranked = np.lexsort((age, track[index]))
    index, position, interface = index[ranked], position[ranked], interface[ranked]
    count = index.size
    return BoundaryCrossings(
        electron_id=electron[index],
        track_id=track[index],
        charge=_charges(segments, track[index]),
        position_ang=position,
        direction=v_hat[index],
        kinetic_energy_keV=energy[ranked],
        time_ang=t0[index] + age[ranked],
        interface=interface.astype(np.int64),
        normal=np.broadcast_to(np.array([0.0, 0.0, 1.0]), (count, 3)).copy(),
        layer_before=before[ranked].astype(np.int64),
        layer_after=beyond[ranked].astype(np.int64),
        z_interfaces_ang=planes,
        n_matched_dropped=int(np.count_nonzero(matched)),
        n_side_exits=int(np.count_nonzero(kind == EVENT_EXIT_SIDE)),
        straight_before_ang=straight_before[ranked],
        straight_after_ang=straight_after[ranked],
        kinks_before_ang=kinks_before[ranked],
        kinks_after_ang=kinks_after[ranked],
    )


#: Kink slots per crossing side; later kinks end the usable path conservatively.
KINK_SLOTS = 16


def _kink_lists(track, v_hat, length, rows, *, forward):
    """``(len(rows), KINK_SLOTS, 2)`` direction changes away from a row point.

    ``forward`` walks along the track from the start of each row in ``rows``;
    otherwise it walks back toward the track's first row from the row end.
    Each entry is ``(path distance, |dv|)``; the path end is
    ``(distance, inf)``. Rows of one track are contiguous and time-ordered; a
    kink sits at the start of the row whose direction differs from the last.
    """
    count = track.size
    end = np.cumsum(length)
    begin = end - length
    first = np.ones(count, dtype=bool)
    first[1:] = track[1:] != track[:-1]
    jump = np.zeros(count)
    jump[1:] = np.linalg.norm(v_hat[1:] - v_hat[:-1], axis=-1)
    turned = np.zeros(count, dtype=bool)
    turned[1:] = np.any(np.abs(v_hat[1:] - v_hat[:-1]) > 1e-12, axis=-1)
    kinks = np.flatnonzero(turned & ~first)  # same test as _straight_runs
    last = np.r_[first[1:], True]
    track_first = np.maximum.accumulate(np.where(first, np.arange(count), 0))
    track_last = np.minimum.accumulate(np.where(last, np.arange(count), count)[::-1])[::-1]
    out = np.empty((np.size(rows), KINK_SLOTS, 2))
    out[:] = (np.inf, 0.0)
    for i, row in enumerate(np.asarray(rows, dtype=np.intp)):
        if forward:
            lo = np.searchsorted(kinks, row, side="right")
            hi = np.searchsorted(kinks, track_last[row], side="right")
            ahead = kinks[lo : min(hi, lo + KINK_SLOTS)]
            dist = begin[ahead] - begin[row]
            stop = end[track_last[row]] - begin[row]
        else:
            lo = np.searchsorted(kinks, track_first[row], side="right")
            hi = np.searchsorted(kinks, row, side="right")
            ahead = kinks[max(lo, hi - KINK_SLOTS) : hi][::-1]
            dist = end[row] - begin[ahead]
            stop = end[row] - begin[track_first[row]]
        size = jump[ahead]
        if dist.size >= KINK_SLOTS:
            stop = dist[KINK_SLOTS - 1]
            dist, size = dist[: KINK_SLOTS - 1], size[: KINK_SLOTS - 1]
        out[i, : dist.size, 0], out[i, : dist.size, 1] = dist, size
        out[i, dist.size] = (stop, np.inf)
    return out


def _straight_runs(track, v_hat, length):
    """Backward (start of run to row end) and forward (row start to run end) lengths.

    A run is a maximal sequence of consecutive rows of one track with the same
    direction; ``SUBSTEP`` rows are integration nodes and keep it.
    """
    count = track.size
    new = np.ones(count, dtype=bool)
    if count > 1:
        turned = np.any(np.abs(v_hat[1:] - v_hat[:-1]) > 1e-12, axis=-1)
        new[1:] = (track[1:] != track[:-1]) | turned
    group = np.cumsum(new) - 1
    cumulative = np.cumsum(length)
    start = np.flatnonzero(new)
    before_start = np.where(start > 0, cumulative[start - 1], 0.0)
    end = np.r_[start[1:], count] - 1
    backward = cumulative - before_start[group]
    forward = cumulative[end][group] - cumulative + length
    return backward, forward


_FLIP = np.array([1.0, -1.0, -1.0])  # rotation by pi about x: the entrance face on top
#: Fused per-history kernels: Numba for NumPy arrays
#: (``transition_radiation_cpu_kernel``), the CUDA RawKernel for CUDA CuPy
#: arrays (``transition_radiation_jit_kernel``). Patch it off to run the chunked
#: array route, the independent reference for qualification and tests. ROCm/HIP
#: CuPy always takes the array route.
_USE_JIT_TRANSITION = True


def crossing_amplitudes(
    crossings: BoundaryCrossings, photon_energy_eV, direction, layer_eps, *, xp=np
):
    """Vacuum TR amplitude of every crossing, in the slab frame [1/eV].

    Parameters
    ----------
    crossings
        :func:`boundary_crossings` records.
    photon_energy_eV, direction
        Photon energies and unit slab-frame emission directions, broadcast to a
        shape ``s``. All directions leave through one face: ``n_z < 0`` the
        entrance face (backward), ``n_z > 0`` the exit face (forward).
    layer_eps
        One permittivity per transport layer (scalar or broadcasting against
        the energies), e.g. :func:`~pyrite.montecarlo.spectrum.transition_radiation.medium_dielectric`.
        Vacuum surrounds the stack.

    Returns
    -------
    xp.ndarray
        ``(*s, K, 3)`` complex slab-frame vectors with the crossings' charge
        signs, in the convention of
        :func:`~pyrite.montecarlo.spectrum.transition_radiation.interface_transition_radiation_amplitude`:
        far-field origin at the transverse origin of the emitting face, time
        the crossings' ``t0 + age``, ``d^2N/dE dOmega = E n_z^2 |sum a|^2 / (16 pi^4)``.

    Validation: tr-crossing-superposition
    """
    frame = _emission_frame(crossings, direction, layer_eps)
    amplitude = interface_transition_radiation_amplitude(
        photon_energy_eV,
        frame.direction,
        frame.layers,
        1.0,
        frame.velocity,
        crossings.time_ang,
        frame.position,
        frame.face,
        xp=xp,
    )
    scale = xp.asarray(crossings.charge.astype(float)[:, None] * frame.flip)
    return amplitude * scale


@dataclass(frozen=True)
class _EmissionFrame:
    """Crossings in the stack frame of the emitting face (that face on top)."""

    direction: np.ndarray
    layers: list
    velocity: np.ndarray
    position: np.ndarray
    face: np.ndarray
    flip: np.ndarray


def _emission_frame(crossings: BoundaryCrossings, direction, layer_eps) -> _EmissionFrame:
    n = np.asarray(direction, dtype=float)
    if not (np.all(n[..., 2] > 0.0) or np.all(n[..., 2] < 0.0)):
        raise ValueError("directions must all leave through one face (one sign of n_z)")
    thickness = np.diff(crossings.z_interfaces_ang)
    if len(layer_eps) != thickness.size:
        raise ValueError("layer_eps needs one permittivity per transport layer")
    layers = list(zip(layer_eps, thickness, strict=True))
    forward = bool(n.reshape(-1, 3)[0, 2] > 0.0)
    flip = np.ones(3) if forward else _FLIP
    face = crossings.interface if forward else thickness.size - crossings.interface
    gamma = 1.0 + crossings.kinetic_energy_keV * 1e3 / M_E_EV
    velocity = np.sqrt(1.0 - 1.0 / gamma**2)[:, None] * crossings.direction
    return _EmissionFrame(
        n * flip,
        layers if forward else layers[::-1],
        velocity * flip,
        crossings.position_ang * flip,
        np.asarray(face, dtype=np.int64),
        flip,
    )


def crossing_transition_radiation(
    crossings: BoundaryCrossings,
    photon_energy_eV,
    direction,
    layer_eps,
    *,
    n_electrons: int,
    coherence: str = "history",
    physical_electrons: float | None = None,
    form_factor=None,
    max_elements: int = 1 << 22,
    xp=np,
):
    """TR spectral-angular yield of transported histories [photons/eV/sr per electron].

    ``coherence="history"`` adds the amplitudes of every crossing of one
    primary history (all its tracks) before squaring, so entry/exit and
    multilayer interference follow from the transported crossing times and
    points; histories add incoherently. ``coherence="crossing"`` squares each
    crossing alone: the independent-interface (dephased) limit, not the
    default thin-film model. ``n_electrons`` is the incident count (``Ne``),
    and ``max_elements`` bounds one chunk's ``len(s) * crossings`` (a single
    history above it is evaluated alone). CUDA CuPy arrays take the fused
    kernel of ``transition_radiation_jit_kernel`` and NumPy arrays its Numba
    twin ``transition_radiation_cpu_kernel``; both keep no per-crossing arrays
    and need no chunks, so ``max_elements`` bounds only the array route.

    ``coherence="bunch"`` adds coherent transition radiation (CTR) between
    histories. With ``S_e`` the summed field of history ``e``, ``G = sum |S_e|^2``
    and ``P = |sum S_e|^2`` over the ``M = n_electrons`` sampled histories, the
    yield per electron of a bunch of ``N = physical_electrons`` is
    ``[G + (N - 1)/(M - 1) F (P - G)] / M`` (the distinct-pair estimator of
    ``coherent_population.pair_scale``). The sampled arrival offsets and
    transverse positions already sit in the crossing phases, so the default
    ``F = 1``; pass ``form_factor`` (an array broadcast against the result, or
    ``form_factor(E)``) only for histories transported without those offsets,
    e.g. the Gaussian ``exp(-(E sigma_t / hbar c)^2)``. ``N = None`` takes the
    sampled histories as the bunch (``N = M``, the plain coherent sum ``P / M``).
    The estimate is signed: an undersampled excess can give negative bins,
    which warn and are returned unclipped.

    Validation: tr-crossing-superposition, tr-coherent-bunch
    """
    if coherence not in ("history", "crossing", "bunch"):
        raise ValueError("coherence must be 'history', 'crossing' or 'bunch'")
    if coherence != "bunch" and (physical_electrons is not None or form_factor is not None):
        raise ValueError("physical_electrons and form_factor need coherence='bunch'")
    energy = np.asarray(photon_energy_eV, dtype=float)
    n = np.asarray(direction, dtype=float)
    shape = np.broadcast_shapes(energy.shape, n.shape[:-1])
    omega_nz2 = xp.asarray(np.broadcast_to(energy * n[..., 2] ** 2, shape))
    total, field = history_field_sums(
        crossings, energy, n, layer_eps, coherence=coherence, max_elements=max_elements, xp=xp
    )
    if coherence == "bunch":
        total = _bunch_power(
            total, field, energy, shape, n_electrons, physical_electrons, form_factor, xp
        )
    return omega_nz2 * total / (16.0 * np.pi**4 * int(n_electrons))


def history_field_sums(
    crossings: BoundaryCrossings,
    photon_energy_eV,
    direction,
    layer_eps,
    *,
    coherence: str = "history",
    max_elements: int = 1 << 22,
    xp=np,
):
    """``(sum_e |S_e|^2, sum_e S_e)`` of the crossing records, on ``xp``.

    ``S_e`` sums the charge-weighted crossing amplitudes of history ``e``
    (``coherence="crossing"``: of one crossing). The charges are multiplied
    into the amplitudes, so scaling every crossing of a history by ``c_e``
    yields ``sum c_e^2 |S_e|^2`` and ``sum c_e S_e``: the weighted moments of
    :mod:`~pyrite.montecarlo.spectrum.optical_transition` use this. Arrays
    have shapes ``s`` and ``(*s, 3)`` for the broadcast energy/direction shape.
    The CPU returns a zero field for ``"history"`` and ``"crossing"``.

    Validation: tr-crossing-superposition, tr-coherent-bunch, optical-ctr-population
    """
    energy = np.asarray(photon_energy_eV, dtype=float)
    n = np.asarray(direction, dtype=float)
    shape = np.broadcast_shapes(energy.shape, n.shape[:-1])
    order = np.argsort(crossings.electron_id, kind="stable")
    history = crossings.electron_id[order]
    starts = np.flatnonzero(np.r_[True, history[1:] != history[:-1]])[: history.size]
    if history.size and _fused_kernel(xp):
        return _fused_sums(
            _take(crossings, order), starts, energy, n, layer_eps, coherence, shape, xp
        )
    return _chunked_sums(
        crossings, order, starts, energy, n, layer_eps, coherence, shape, max_elements, xp
    )


def _fused_kernel(xp) -> bool:
    """NumPy, or CUDA CuPy (not ROCm/HIP), with the fused kernels enabled."""
    if not _USE_JIT_TRANSITION:
        return False
    if xp is np:
        from numba import config

        return not getattr(config, "DISABLE_JIT", False)
    if getattr(xp, "__name__", "") != "cupy":
        return False
    return not getattr(xp.cuda.runtime, "is_hip", False)


def _fused_sums(crossings, starts, energy, n, layer_eps, coherence, shape, xp):
    """Per-history power and bunch field of sorted crossings, fused on the host or CUDA device."""
    from .transition_radiation import _checked_kinematics, interface_response

    if xp is np:
        from .transition_radiation_cpu_kernel import history_sums
    else:
        from .transition_radiation_jit_kernel import history_sums

    frame = _emission_frame(crossings, n, layer_eps)
    _checked_kinematics(energy, frame.direction, frame.velocity)
    if np.any((frame.face < 0) | (frame.face > len(frame.layers))):
        raise ValueError("interface must index 0..len(layers)")
    stack = interface_response(energy, frame.direction, frame.layers, 1.0, xp=xp)
    count = crossings.interface.size
    bounds = np.arange(count + 1) if coherence == "crossing" else np.r_[starts, count]
    options = {"sum_field": coherence == "bunch"} if xp is np else {}
    power, field = history_sums(
        stack, frame.velocity, crossings.time_ang, frame.position, frame.face,
        crossings.charge.astype(float), bounds, **options,
    )  # fmt: skip
    field = field * xp.asarray(frame.flip)
    return power.reshape(shape), field.reshape((*shape, 3))


def _chunked_sums(crossings, order, starts, energy, n, layer_eps, coherence, shape, budget, xp):
    """Per-history power and bunch field over chunks of whole histories, on ``xp`` arrays."""
    total = xp.zeros(shape, dtype=float)
    field = xp.zeros((*shape, 3), dtype=complex)
    history = crossings.electron_id[order]
    per_chunk = max(1, int(budget) // max(1, int(np.prod(shape, dtype=int))))
    history_end = np.r_[starts[1:], history.size]
    lo = 0
    while lo < starts.size:
        first = starts[lo]
        # Whole histories whose crossings end within the budget; one history
        # larger than the budget is taken alone, never split.
        hi = int(np.searchsorted(history_end, first + per_chunk, side="right"))
        hi = max(hi, lo + 1)
        last = history_end[hi - 1]
        amplitude = crossing_amplitudes(
            _take(crossings, order[first:last]), energy, n, layer_eps, xp=xp
        )
        if coherence != "crossing":
            cumulative = xp.cumsum(amplitude, axis=-2)
            ends = xp.asarray(np.r_[starts[lo + 1 : hi], last] - first - 1)
            summed = cumulative[..., ends, :]
            summed[..., 1:, :] -= cumulative[..., ends[:-1], :]
            amplitude = summed
        total += xp.sum(xp.abs(amplitude) ** 2, axis=(-2, -1))
        if coherence == "bunch":
            field += xp.sum(amplitude, axis=-2)
        lo = hi
    return total, field


def _bunch_power(grouped, field, energy, shape, n_electrons, physical_electrons, form_factor, xp):
    """Distinct-pair bunch power ``G + (N - 1)/(M - 1) F (P - G)`` before division by ``M``.

    Source: the ensemble power per physical electron ``E|S|^2 + (N-1) F |E S|^2``
    of ``coherent_population.pair_scale``, with ``G/M`` and ``(P-G)/(M(M-1))``
    estimating its two moments. One physical electron leaves ``G``; identical
    in-phase histories give ``N G``.

    Validation: tr-coherent-bunch
    """
    from .coherent_population import CoherentSamplingWarning, pair_scale

    population = int(n_electrons) if physical_electrons is None else physical_electrons
    scale = pair_scale(population, int(n_electrons))
    if form_factor is None:
        factor = 1.0
    else:
        factor = form_factor(energy) if callable(form_factor) else form_factor
        factor = xp.asarray(np.broadcast_to(np.asarray(factor, dtype=float), shape))
    flat = xp.sum(xp.abs(field) ** 2, axis=-1)
    power = grouped + scale * factor * (flat - grouped)
    negative = int(xp.count_nonzero(power < 0.0))
    if negative:
        warnings.warn(
            CoherentSamplingWarning(
                f"CTR pair estimate is negative in {negative} of {power.size} bins: "
                "the sampled histories do not resolve the bunch excess; returned unclipped"
            ),
            stacklevel=3,
        )
    return power


def _take(crossings: BoundaryCrossings, index) -> BoundaryCrossings:
    fields = {
        name: getattr(crossings, name)[index]
        for name in (
            "electron_id", "track_id", "charge", "position_ang", "direction",
            "kinetic_energy_keV", "time_ang", "interface", "normal", "layer_before",
            "layer_after",
        )
    }  # fmt: skip
    runs = {
        name: None if getattr(crossings, name) is None else getattr(crossings, name)[index]
        for name in (
            "straight_before_ang", "straight_after_ang", "kinks_before_ang", "kinks_after_ang"
        )
    }  # fmt: skip
    return BoundaryCrossings(
        **fields,
        **runs,
        z_interfaces_ang=crossings.z_interfaces_ang,
        n_matched_dropped=crossings.n_matched_dropped,
        n_side_exits=crossings.n_side_exits,
    )
