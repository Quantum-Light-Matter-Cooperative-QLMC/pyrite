"""Qualification only. Resident FP64 planar photon waves for assembly_traversal.

The host schedules kernels and checks scalar status. Only after the last wave
do we read event records for the existing ordered, compensated CPU ledger.
Validation: photon-history-queue, assembly-photon-flights
"""

from functools import cache
from math import fsum

import numpy as np

from pyrite._backend import exact_rawkernel_options
from pyrite.materials.photon_cross_sections import _ferrite_photon_knots
from pyrite.materials.photon_differential import photoionization_subshells
from pyrite.montecarlo.transport import photon_histories as h
from pyrite.montecarlo.transport._assembly_intervals import assembly_intervals
from pyrite.montecarlo.transport._photon_cuda_relaxation import (
    device_relaxation_table,
    host_relaxation_table,
)
from pyrite.montecarlo.transport.photon_navigation import PHOTON_CHANNEL_ORDER, _collision_distances
from pyrite.montecarlo.transport.photon_photoelectric_cuda import _absorb, _vacancy
from pyrite.montecarlo.transport.photon_scattering_cuda import _scatter

_CUTOFF = 1000.0


@cache
def _philox(cp):
    # Random123 Philox4x64-10 (Salmon et al., SC11), NumPy key=(key,0).
    # NumPy increments before block zero and keeps the top 53 bits per double.
    return cp.RawKernel(
        r"""
    typedef unsigned long long U;
    extern "C" __global__ void prefix(const U *keys, int n, int width, int skip, double *out) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int blocks = (width + skip + 3) / 4;
        int row = i / blocks;
        if (row >= n) return;
        int offset = (i % blocks) * 4 - skip;
        U a = i % blocks + 1, b = 0, c = 0, d = 0, k = keys[row], l = 0;
        const U m = 0xD2E7470EE14C6C93ULL, t = 0xCA5A826395121157ULL;
        for (int r=0; r<10; ++r) {
            U x = __umul64hi(t,c) ^ b ^ k, y = __umul64hi(m,a) ^ d ^ l;
            b = t*c; d = m*a; a = x; c = y;
            k += 0x9E3779B97F4A7C15ULL; l += 0xBB67AE8584CAA73BULL;
        }
        U v[4] = {a,b,c,d};
        for (int j=0; j<4; ++j)
            if (offset+j >= 0 && offset+j < width)
                out[row*width+offset+j] = (v[j] >> 11) * (1.0/9007199254740992.0);
    }
    """,
        "prefix",
        options=exact_rawkernel_options(cp),
    )


def _draws(cp, keys, width, skip=0):
    n = keys.size
    if n * (width + skip + 3) >= 2**31:
        raise BufferError("Philox prefix exceeds int32 indexing")
    out = cp.empty((n, width))
    count = n * ((width + skip + 3) // 4)
    _philox(cp)(
        ((count + 127) // 128,), (128,), (keys, np.int32(n), np.int32(width), np.int32(skip), out)
    )
    return out


def _daughter(keys, ordinal):
    """Same uint64 SplitMix finalizer as daughter_stream_key."""
    return h._mix(keys + h._GOLDEN * (ordinal + np.uint64(1)))


@cache
def _tables(cp, device, element):
    del device

    def upload(x, y):
        # At a duplicated threshold only the right-hand value is reachable.
        # Drop its zero-width predecessor before evaluating masked rows.
        if x[0] == x[1]:
            x, y = x[1:], y[1:]
        return cp.asarray(x), cp.asarray(y)

    return (
        [upload(x, y) for x, y in _ferrite_photon_knots(element)[:3]],
        [upload(s.energy_eV, s.cross_section_ang2) for s in photoionization_subshells(element)],
    )


def _rates(cp, knots, energy):
    """EPDL lin-lin, right side of each absorption edge. Validation: narrow-beam-total-attenuation"""
    columns = []
    for x, y in knots:
        i = cp.clip(cp.searchsorted(x, energy, side="right") - 1, 0, x.size - 2)
        value = y[i] + (energy - x[i]) / (x[i + 1] - x[i]) * (y[i + 1] - y[i])
        columns.append(cp.where(energy >= x[0], value, 0.0))
    return cp.stack(columns, axis=1)


@cache
def _capacity(element):
    """Longest possible decay tree, counting both branches of every Auger event."""
    table = host_relaxation_table(element)
    # Daughters follow their parent in the validated EADL order. The final
    # zero also represents the absent second daughter of a radiative decay.
    counts = [0] * (len(table["binding"]) + 1)
    for i in reversed(range(len(counts) - 1)):
        if table["binding"][i] > _CUTOFF:
            counts[i] = max(
                (
                    1 + counts[table["first"][j]] + counts[table["second"][j]]
                    for j in range(*table["offsets"][i : i + 2])
                ),
                default=0,
            )
    return max(1, *counts)


def _sample(cp, channel, energy, rays, keys, table, shells, element):
    name = PHOTON_CHANNEL_ORDER[channel]
    width = 32
    # Retry the group with identical streams. No row is committed until all succeed.
    while True:
        draws = _draws(cp, keys, width, 2)
        if name == "photoelectric":
            rates = _rates(cp, shells, energy)
            rates *= energy[:, None] >= table["binding"][table["primary_shells"]]
            event = _absorb(
                cp, element, energy, rays, draws, rates, _CUTOFF, _capacity(element), False
            )
        else:
            event = _scatter(cp, element, energy, rays, draws, name, False)
        status = int(event["status"].max())
        if not status and name == "incoherent":
            match = event["subshell_designator"][:, None] == table["designators"]
            if not bool(match.any(axis=1).all()):
                raise ValueError(f"unknown {element} vacancy")
            indices = cp.argmax(match, axis=1).astype(cp.int32)
            event.update(
                _vacancy(
                    cp, element, indices, event["draws_used"], draws, _CUTOFF, _capacity(element)
                )
            )
            status = int(event["status"].max())
        if status == 0:
            return event
        if status != 1:
            raise RuntimeError(f"resident {name} failed with status {status}")
        width *= 2


def _children(cp, points, keys, energy, rays, channel, material, tables):
    # Reserve scatter then all decay slots. Even electrons and subcutoff
    # emissions consume ordinals before row-major photon compaction.
    shape = (keys.size, 1 + max(map(_capacity, tables)))
    child = cp.zeros(shape)
    direction = cp.zeros((*shape, 3))
    ordinal = cp.zeros(shape, dtype=cp.uint64)
    groups = []
    for index, (element, (table, shells)) in enumerate(tables.items()):
        for code, name in enumerate(PHOTON_CHANNEL_ORDER[:3]):
            rows = cp.flatnonzero((channel == code) & (material == index))
            if not rows.size:
                continue
            event = _sample(cp, code, energy[rows], rays[rows], keys[rows], table, shells, element)
            groups.append((rows, code, element, event))
            if name != "photoelectric":
                child[rows, 0] = event["photon_energy_eV"]
                direction[rows, 0] = event["photon_direction"]
            if name != "coherent":
                tid = event["transition_ids"]
                order = cp.arange(tid.shape[1])
                slots = slice(1, 1 + tid.shape[1])
                radiative = (order < event["n_transitions"][:, None]) & (table["kind"][tid] == 0)
                child[rows, slots] = cp.where(radiative, table["energy"][tid], 0.0)
                direction[rows, slots] = event["emission_direction"]
                ordinal[rows, slots] = order + (1 if name == "photoelectric" else 2)
    parent, slot = cp.nonzero(child > _CUTOFF)
    next_keys = _daughter(keys[parent], ordinal[parent, slot])
    return (points[parent], direction[parent, slot], child[parent, slot], next_keys), groups


def _interactions(cp, lo, hi, owners, energy, draws, volumes, knots):
    """PENELOPE §1.4. One optical clock over disjoint visits, no pair rates.

    A single channel selects its sole constituent with probability one.
    Validation: assembly-photon-flights
    """
    sigma = {symbol: _rates(cp, grid, energy) for symbol, grid in knots.items()}
    # Pad shorter compositions with zero rates. Keep duplicate symbols distinct
    # in the draw and replay even though they share a collision table.
    width = max(map(len, volumes))
    channels = 3
    rates = cp.zeros((energy.size, len(volumes), width * channels))
    for layer, composition in enumerate(volumes):
        for index, (symbol, density) in enumerate(composition):
            start = index * channels
            rates[:, layer, start : start + channels] = density * sigma[symbol]
    cumulative = cp.cumsum(rates, axis=2)
    regions = cp.asarray(owners)
    mu = cumulative[:, regions, -1]
    distance, visit = _collision_distances(lo, hi, mu, -cp.log1p(-draws[:, 0]), xp=cp)
    layer = cp.where(visit >= 0, regions[visit], -1)
    selected = cumulative[cp.arange(energy.size), layer]
    total = selected[:, -1]
    threshold = cp.minimum(draws[:, 1] * total, cp.nextafter(total, 0.0))
    slot = (selected <= threshold[:, None]).sum(axis=1)
    element, channel = cp.divmod(slot, channels)
    return distance, layer, cp.where(layer >= 0, channel, -1), cp.where(layer >= 0, element, -1)


def _flight(cp, model, wave, volumes, knots, detector):
    """Compete the forward aperture against the first collision (PENELOPE §1.4).

    In vacuum a facing, in-bounds ray reaches the aperture unimpeded.
    Validation: assembly-photon-flights, photon-history-queue
    """
    p, d, energy, keys = wave
    lo, hi, owners = assembly_intervals(model, p, d, xp=cp)
    distance, layer, channel, element = _interactions(
        cp, lo, hi, owners, energy, _draws(cp, keys, 2), volumes, knots
    )

    center, axes, half = detector
    facing = d @ axes[2]
    hit = ((center - p) @ axes[2]) / cp.where(facing > 0, facing, 1.0)
    local = (p + hit[:, None] * d - center) @ axes[:2].T
    inside = (facing > 0) & (hit > 0) & (cp.abs(local) <= half[:2]).all(axis=1)
    hit = cp.where(inside, hit, cp.inf)
    detected = hit < distance
    collided = ~detected & cp.isfinite(distance)
    step = cp.where(collided, distance, 0.0)
    points = p + step[:, None] * d
    record = cp.column_stack(
        (
            points,
            layer,
            cp.where(collided, distance, hit),
            detected,
            cp.where(inside[:, None], local, cp.nan),
            element,
        )
    )
    return points, layer, element, cp.where(collided, channel, -1), record


def _products(cp, groups, size):
    """Expand scatter, recoil and every relaxation product in birth order."""
    shape = (size, 2 + max((_capacity(g[2]) for g in groups), default=0))
    channel = np.full(size, -1)
    energy = np.zeros(shape)
    direction = np.zeros((*shape, 3))
    ordinal = np.zeros(shape, dtype=np.uint64)
    electron = np.zeros(shape, dtype=bool)
    binding = np.zeros(size)
    defect = np.zeros(size)
    for indices, code, element, event in groups:
        table = host_relaxation_table(element)
        rows = cp.asnumpy(indices)
        channel[rows] = code
        name = PHOTON_CHANNEL_ORDER[code]
        if name != "photoelectric":
            energy[rows, 0] = cp.asnumpy(event["photon_energy_eV"])
            direction[rows, 0] = cp.asnumpy(event["photon_direction"])
        if name == "coherent":
            continue
        electron[rows, 1] = True
        energy[rows, 1] = cp.asnumpy(event["electron_energy_eV"])
        direction[rows, 1] = cp.asnumpy(event["electron_direction"])
        ordinal[rows, 1] = int(name == "incoherent")

        holes = cp.asnumpy(event["terminal_shell_indices"])
        row, col = np.nonzero(np.arange(holes.shape[1]) < cp.asnumpy(event["n_terminal"])[:, None])
        ebi = table["binding"]
        binding[rows] = _sum_terms([(row, ebi[holes[row, col]])], rows.size)

        ids = cp.asnumpy(event["transition_ids"])
        row, col = np.nonzero(np.arange(ids.shape[1]) < cp.asnumpy(event["n_transitions"])[:, None])
        tid = ids[row, col]
        target = rows[row], col + 2
        ordinal[target] = col + 1 + int(name == "incoherent")
        energy[target] = table["energy"][tid]
        direction[target] = cp.asnumpy(event["emission_direction"])[row, col]
        electron[target] = table["kind"][tid] != 0
        # Match relaxation._sampled_energy_budget before summing signed defects across the tree.
        second = table["second"][tid]
        daughters = ebi[table["first"][tid]] + np.where(second >= 0, ebi[second], 0.0)
        delta = ebi[table["parent"][tid]] - daughters - energy[target]
        defect[rows] = _sum_terms([(row, delta)], rows.size)
    return channel, energy, direction, ordinal, electron, binding, defect


def _sum_terms(parts, size):
    """Single entries need no reduction. Keep fsum across all waves for repeated rows."""
    rows, values = (np.concatenate(column) for column in zip(*parts, strict=True))
    result = np.zeros(size)
    result[rows] = values
    repeated = np.bincount(rows, minlength=size)[rows] > 1
    if repeated.any():
        rows, values = rows[repeated], values[repeated]
        order = np.argsort(rows, kind="stable")
        rows, values = rows[order], values[order]
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        result[rows[starts]] = [fsum(group) for group in np.split(values, starts[1:])]
    return result


def _join(waves):
    return {key: np.concatenate([wave[key] for wave in waves]) for key in waves[0]}


def _finish(cp, source, tape):
    """Reconstruct columnar terminal records, checking every wave's device lineage."""
    position, direction, incident, keys, clock = source
    rows = np.arange(incident.size)
    if not incident.size:
        return h._assemble(h._Queue(rows, _CUTOFF, _CUTOFF, timed=True), rows, incident)
    energy = incident
    exits, charged, interactions = [], [], []
    terms = {name: [] for name in h._LEDGER_TERMS}
    for generation, (device_keys, record, groups) in enumerate(tape):
        np.testing.assert_array_equal(cp.asnumpy(device_keys), keys)
        data = cp.asnumpy(record)
        point = data[:, :3]
        time = h.advance_photon_clock(clock, data[:, 4])
        channel, child, rays, ordinal, electron, binding, defect = _products(cp, groups, rows.size)
        hit = channel >= 0
        detected = data[:, 5].astype(bool)
        out = ~hit
        exits.append(
            dict(
                position_ang=position[out],
                direction=direction[out],
                energy_eV=energy[out],
                weight=np.ones(out.sum()),
                history_id=rows[out],
                key=keys[out],
                source_kind=np.zeros(out.sum(), int),
                generation=np.full(out.sum(), generation),
                detected=detected[out],
                local_ang=data[out, 6:8],
                time_ang=time[out],
            )
        )
        interactions.append(
            dict(
                position_ang=point[hit],
                energy_eV=energy[hit],
                history_id=rows[hit],
                key=keys[hit],
                generation=np.full(hit.sum(), generation),
                layer=data[hit, 3].astype(int),
                element=data[hit, 8].astype(int),
                channel=channel[hit],
            )
        )
        for name, mask, values in (
            ("detected_eV", out & detected, energy),
            ("escaped_eV", out & ~detected, energy),
            ("terminal_binding_eV", binding != 0, binding),
            ("transition_defect_eV", defect != 0, defect),
        ):
            terms[name].append((rows[mask], values[mask]))
        parent, slot = np.nonzero((child > 0) & (child <= _CUTOFF))
        terms["deposited_eV"].append((rows[parent], child[parent, slot]))
        parent, slot = np.nonzero(electron & (child > _CUTOFF))
        kinetic = child[parent, slot]
        terms["charged_kinetic_eV"].append((rows[parent], kinetic))
        charged.append(
            dict(
                species=np.full(parent.size, h.ELECTRON),
                channel=np.where(slot >= 2, h.RELAXATION_CHANNEL, channel[parent]),
                position_ang=point[parent],
                direction=rays[parent, slot],
                kinetic_eV=kinetic,
                weight=np.ones(parent.size),
                history_id=rows[parent],
                key=h.daughter_stream_key(keys[parent], ordinal[parent, slot]),
                source_kind=np.zeros(parent.size, int),
                generation=np.full(parent.size, generation + 1),
                time_ang=time[parent],
            )
        )
        parent, slot = np.nonzero(~electron & (child > _CUTOFF))
        keys = h.daughter_stream_key(keys[parent], ordinal[parent, slot])
        position, direction, energy = point[parent], rays[parent, slot], child[parent, slot]
        rows, clock = rows[parent], time[parent]
    if rows.size:
        raise RuntimeError("missing resident photon descendants")
    ledger = dict(
        history_id=np.arange(incident.size),
        incident_eV=incident.copy(),
        complete=np.ones(incident.size, bool),
    )
    for name, parts in terms.items():
        ledger[name] = _sum_terms(parts, incident.size) if parts else np.zeros(incident.size)
    return h.PhotonHistories(_join(exits), _join(charged), _join(interactions), ledger)


def resident_queue(
    cp,
    model,
    p,
    d,
    energy,
    weight,
    history,
    event,
    *,
    seed,
    photon_cutoff_eV,
    electron_cutoff_eV,
    aperture,
    source_time_ang,
):
    """PENELOPE §1.4 analog queue with one unit-weight sub-pair source per history.

    For a collision-free history all energy escapes or reaches the aperture.
    Validation: photon-history-queue
    """
    p, d, energy, weight, history, event = h._validate_batch(p, d, energy, weight, history, event)
    comps = model._validate((aperture.region(),))
    if not (
        comps
        and all(
            c
            and all(
                symbol in ("Al", "Si", "Cu", "Ge", "Ga", "As", "Se", "Au", "Pb") for symbol, _ in c
            )
            for c in comps
        )
        and photon_cutoff_eV == electron_cutoff_eV == _CUTOFF
        and np.all((energy > _CUTOFF) & (energy <= 100000))
        and np.all(weight == 1)
        and np.array_equal(history, np.arange(energy.size))
    ):
        raise ValueError(
            "resident benchmark requires planar benchmark materials, 1 keV cutoffs and unit sources up to 100 keV"
        )
    time = h._source_clock(energy, source_time_ang)
    keys = h.photon_stream_key(seed, history, event)
    source = p, d, energy, keys, time
    device = cp.cuda.Device().id
    symbols = list(dict.fromkeys(symbol for c in comps for symbol, _ in c))
    # Map a volume-local constituent to the shared per-symbol sampler.
    material = np.full((len(comps), max(map(len, comps))), -1)
    for layer, composition in enumerate(comps):
        material[layer, : len(composition)] = [symbols.index(symbol) for symbol, _ in composition]
    table_index = cp.asarray(material)
    knots, tables = {}, {}
    for symbol in symbols:
        knots[symbol], shells = _tables(cp, device, symbol)
        tables[symbol] = device_relaxation_table(cp, symbol, device), shells
    detector = tuple(cp.asarray(x) for x in aperture.region())
    wave = tuple(cp.asarray(x) for x in (p, d, energy, keys))
    tape = []
    while wave[2].size:
        if len(tape) >= 1000:
            raise RuntimeError("resident benchmark has unresolved photons")
        points, layer, element, channel, record = _flight(cp, model, wave, comps, knots, detector)
        keys = wave[3]
        wave, groups = _children(
            cp, points, keys, wave[2], wave[1], channel, table_index[layer, element], tables
        )
        tape.append((keys, record, groups))
    return _finish(cp, source, tape)
