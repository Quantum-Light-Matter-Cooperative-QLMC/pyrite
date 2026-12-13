"""Primary-keyed, unit-weight spectra for the matched workload D."""

import math

import numpy as np

from pyrite.montecarlo.transport.hard_radiative import complete_hard_radiative_events
from pyrite.montecarlo.transport.kinematics import stream_keys
from pyrite.montecarlo.transport.lineage import daughter_keys, keyed_uniforms
from pyrite.montecarlo.transport.photon_cuda import scene_first_interactions_cuda

# Separate namespaces for flight indices, substep indices, angles and removal.
_FLIGHT = 0x23D37EC51031B9B5
_SUBSTEP = 0xDD4A9F02791AB71D
_DIRECTION = 0xE829304AC9D76825
_REMOVAL = 0x3A81DA4B336427E7


def event_keys(seed, first, size, owner, flight, substep):
    """Identify a hard photon by global primary and trajectory event coordinates."""
    primary = stream_keys(seed, size, start=first)[owner]
    return daughter_keys(daughter_keys(primary, _FLIGHT, flight), _SUBSTEP, substep)


def _host(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


class Moments:
    """Raw sums and squares of per-primary counts and energy, including implicit zeroes."""

    def __init__(self, bins):
        self.sums = np.zeros((2, bins))
        self.squares = np.zeros_like(self.sums)
        self.nonzero = np.zeros(bins, dtype=np.int64)

    def add(self, owner, bin_index, energy_keV, weight=None):
        width = self.nonzero.size
        primary_bins, inverse = np.unique(owner * width + bin_index, return_inverse=True)
        bins = primary_bins % width
        if weight is None:
            values = np.stack([np.bincount(inverse), np.bincount(inverse, weights=energy_keV)])
        else:
            values = np.stack(
                [
                    np.bincount(inverse, weights=weight),
                    np.bincount(inverse, weights=weight * energy_keV),
                ]
            )
        for total, square, value in zip(self.sums, self.squares, values, strict=True):
            np.add.at(total, bins, value)
            np.add.at(square, bins, value**2)
        np.add.at(self.nonzero, bins, 1)

    def record(self, n):
        return {
            "count_sum": self.sums[0].tolist(),
            "count_sumsq": self.squares[0].tolist(),
            "energy_keV_sum": self.sums[1].tolist(),
            "energy_keV_sumsq": self.squares[1].tolist(),
            "nonzero_primaries": self.nonzero.tolist(),
            "primaries": n,
        }


class DiscreteForward:
    def __init__(self, request, additional_angles, composition, tables, split_draws=0):
        self.tables = tables
        self.edges = np.asarray(request["fine_edges_keV"])
        self.floor_eV = 1e3 * request["score_floor_keV"]
        requested = request["acceptance"]
        self.cosines = {
            angle: math.cos(math.radians(angle)) for angle in sorted(set(additional_angles))
        }
        self.cosines[requested["half_angle_deg"]] = requested["min_cosine"]
        self.min_cosine = min(self.cosines.values())
        geometry = request["geometry"]
        self.width = geometry["width_x_mm"] * 1e7
        self.layers = [(0.0, geometry["z_max_mm"] * 1e7, composition)]
        self.split = None
        if split_draws:
            from forward_split import ConeSplit

            self.split = ConeSplit(tables, self.layers, self.width, self.cosines, split_draws)

    def start(self, seed):
        self.seed = seed
        self.n = 0
        self.moments = {
            angle: {
                stage: {"fine": Moments(self.edges.size - 1), "integrated": Moments(1)}
                for stage in ("source", "escape")
            }
            for angle in self.cosines
        }

    def block(self, rows, first, n):
        self.n += n
        candidates = _host((rows["hard_radiative_k_eV"] >= self.floor_eV).nonzero()[0])
        if not candidates.size:
            return
        names = (
            "hard_radiative_k_eV",
            "hard_radiative_Z",
            "E_end_keV",
            "v_hat",
            "r_mid",
            "L_ang",
            "electron_id",
            "flight_id",
            "substep_id",
        )
        selected = {name: _host(rows[name][candidates]) for name in names}
        owner = selected["electron_id"].astype(np.int64, copy=False)
        keys = event_keys(self.seed, first, n, owner, selected["flight_id"], selected["substep_id"])
        if self.split is not None:
            energy = selected["hard_radiative_k_eV"] * 1e-3
            bins = self._bins(energy)
            for angle, weights in self.split.weights(selected, keys).items():
                for stage, weight in zip(("source", "escape"), weights, strict=True):
                    positive = weight > 0.0
                    self._add(
                        angle,
                        stage,
                        owner[positive],
                        bins[positive],
                        energy[positive],
                        weight[positive],
                    )
            return
        complete_hard_radiative_events(
            selected, self.tables, self.seed, photon_keys=daughter_keys(keys, _DIRECTION, 0)
        )
        direction = selected["hard_radiative_direction"]
        inside = direction[:, 2] >= self.min_cosine
        if not np.any(inside):
            return
        origins = selected["r_mid"][inside] + (
            0.5 * selected["L_ang"][inside, None] * selected["v_hat"][inside]
        )
        energies = selected["hard_radiative_k_eV"][inside]
        rays = direction[inside]
        removal_draws = keyed_uniforms(daughter_keys(keys[inside], _REMOVAL, 0), 2)
        flights = scene_first_interactions_cuda(
            origins,
            rays,
            energies,
            removal_draws,
            self.layers,
            width_ang=self.width,
            height_ang=self.width,
        )
        self._score(owner[inside], energies * 1e-3, rays[:, 2], _host(flights["layer"]) == -1)

    def _bins(self, energy):
        if np.any((energy < self.edges[0]) | (energy > self.edges[-1])):
            raise ValueError("sampled photon outside the frozen energy grid")
        return np.minimum(
            np.searchsorted(self.edges, energy, side="right") - 1, self.edges.size - 2
        )

    def _add(self, angle, stage, owner, bins, energy, weight=None):
        stats = self.moments[angle][stage]
        stats["fine"].add(owner, bins, energy, weight)
        stats["integrated"].add(owner, np.zeros_like(bins), energy, weight)

    def _score(self, owners, energy, cosines, escaped):
        bins = self._bins(energy)
        for angle, minimum in self.cosines.items():
            accepted = cosines >= minimum
            for stage, mask in (("source", accepted), ("escape", accepted & escaped)):
                self._add(angle, stage, owners[mask], bins[mask], energy[mask])

    def record(self):
        return {
            "score": (
                "unit-weight BremsLib events with EPDL CUDA first flight"
                if self.split is None
                else "cone importance sampling with mean EPDL transmission"
            ),
            "direction_draws_per_event_per_cone": 0 if self.split is None else self.split.draws,
            "rng": "primary-flight-substep-v1",
            "fine_edges_keV": self.edges.tolist(),
            "cones": {
                format(angle, ".17g"): {
                    stage: {grid: moments.record(self.n) for grid, moments in statistics.items()}
                    for stage, statistics in stages.items()
                }
                for angle, stages in self.moments.items()
            },
        }
