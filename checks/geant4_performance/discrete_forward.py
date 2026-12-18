"""Primary-keyed, unit-weight spectra for the matched workload D."""

import math
import time
from contextlib import contextmanager

import numpy as np

from pyrite.montecarlo.transport.hard_radiative import (
    HARD_RADIATIVE_COMPLETION_MODEL,
    complete_hard_radiative_events,
    default_completion_angles,
)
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
    _PHASES = ("gather", "keys", "directions", "first_interaction", "reduction")

    def __init__(
        self,
        request,
        additional_angles,
        composition,
        tables,
        split_draws=0,
        sync=lambda: None,
        angles=None,
    ):
        self.tables = tables
        self.sync = sync
        self.angles = default_completion_angles() if angles is None else angles
        self.edges = np.asarray(request["fine_edges_keV"])
        self.floor_eV = 1e3 * request["score_floor_keV"]
        requested = request["acceptance"]
        self.request_angle = requested["half_angle_deg"]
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
        # Synchronized wall seconds and event counts per scoring phase (#2082).
        self.phases = dict.fromkeys(self._PHASES, 0.0)
        self.counts = {"candidates": 0, "in_cone": 0}
        self.moments = {
            angle: {
                stage: {"fine": Moments(self.edges.size - 1), "integrated": Moments(1)}
                for stage in ("source", "escape")
            }
            for angle in self.cosines
        }

    @contextmanager
    def _phase(self, name):
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.phases[name] += time.perf_counter() - start

    def block(self, rows, first, n):
        self.n += n
        with self._phase("gather"):
            selected = self._gather(rows)
        if selected is None:
            return
        self.counts["candidates"] += selected["electron_id"].size
        with self._phase("keys"):
            owner = selected["electron_id"].astype(np.int64, copy=False)
            keys = event_keys(
                self.seed, first, n, owner, selected["flight_id"], selected["substep_id"]
            )
        if self.split is not None:
            self._split_block(selected, owner, keys)
            return
        with self._phase("directions"):
            complete_hard_radiative_events(
                selected,
                self.tables,
                self.seed,
                photon_keys=daughter_keys(keys, _DIRECTION, 0),
                angles=self.angles,
            )
            direction = selected["hard_radiative_direction"]
            inside = direction[:, 2] >= self.min_cosine
        if not np.any(inside):
            return
        self.counts["in_cone"] += int(np.count_nonzero(inside))
        with self._phase("first_interaction"):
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
            escaped = _host(flights["layer"]) == -1
        with self._phase("reduction"):
            self._score(owner[inside], energies * 1e-3, rays[:, 2], escaped)

    def _gather(self, rows):
        candidates = _host((rows["hard_radiative_k_eV"] >= self.floor_eV).nonzero()[0])
        if not candidates.size:
            return None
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
        return {name: _host(rows[name][candidates]) for name in names}

    def _split_block(self, selected, owner, keys):
        with self._phase("reduction"):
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

    def profile(self):
        """Synchronized phase seconds and event counts of the last request."""
        return {"phase_seconds": dict(self.phases), "event_counts": dict(self.counts)}

    def record(self):
        return {
            "score": (
                "unit-weight BremsLib events with EPDL CUDA first flight"
                if self.split is None
                else "cone importance sampling with mean EPDL transmission"
            ),
            "direction_draws_per_event_per_cone": 0 if self.split is None else self.split.draws,
            "rng": "primary-flight-substep-v1",
            "direction_completion": {
                "model": HARD_RADIATIVE_COMPLETION_MODEL,
                "angles": self.angles,
            },
            "fine_edges_keV": self.edges.tolist(),
            "cones": {
                format(angle, ".17g"): {
                    stage: {grid: moments.record(self.n) for grid, moments in statistics.items()}
                    for stage, statistics in stages.items()
                }
                for angle, stages in self.moments.items()
            },
        }


class DiagnosticForward(DiscreteForward):
    """Collect primary-level terminal and cone diagnostics outside timing runs."""

    def start(self, seed):
        from pyrite.montecarlo.runner.adaptive import RunningMoments

        super().start(seed)
        self.stats = {
            name: RunningMoments()
            for name in (
                "transmitted",
                "backscattered",
                "side_exited",
                "stopped",
                "transmitted_energy_keV",
                "source_yield",
                "escape_yield",
                "source_escape_product",
            )
        }

    def block(self, rows, first, n):
        from pyrite.montecarlo.transport.events import SegmentEvent as Event

        kind = _host(rows["event_kind"])
        terminal = (kind >= Event.EXIT_TOP) & (kind <= Event.CUTOFF)
        owner = _host(rows["electron_id"])[terminal].astype(np.int64, copy=False)
        if owner.size != n or not np.all(np.bincount(owner, minlength=n) == 1):
            raise RuntimeError("every primary needs exactly one terminal row")
        fate = kind[terminal]
        for name, code in (
            ("transmitted", Event.EXIT_BOTTOM),
            ("backscattered", Event.EXIT_TOP),
            ("side_exited", Event.EXIT_SIDE),
            ("stopped", Event.CUTOFF),
        ):
            self.stats[name].add_block(fate == code)
        energy = _host(rows["E_end_keV"])[terminal]
        self.stats["transmitted_energy_keV"].add_block(
            np.where(fate == Event.EXIT_BOTTOM, energy, 0)
        )
        self.primary_counts = {stage: np.zeros(n) for stage in ("source", "escape")}
        super().block(rows, first, n)
        for stage, values in self.primary_counts.items():
            self.stats[stage + "_yield"].add_block(values)
        self.stats["source_escape_product"].add_block(
            self.primary_counts["source"] * self.primary_counts["escape"]
        )

    def _add(self, angle, stage, owner, bins, energy, weight=None):
        super()._add(angle, stage, owner, bins, energy, weight)
        if angle == self.request_angle:
            np.add.at(self.primary_counts[stage], owner, 1 if weight is None else weight)

    def record(self):
        return dict(
            super().record(),
            diagnostics={
                name: dict(
                    n=s.n,
                    mean=s.mean,
                    m2=s.m2,
                    m3=s.m3,
                    m4=s.m4,
                    rse=s.relative_se(),
                    vov=s.variance_of_variance(),
                    effective_count=s.effective_sample_size(),
                )
                for name, s in self.stats.items()
            },
        )
