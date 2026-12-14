"""Randomized beam-entry designs: the #1898 pilot and the opt-in scrambled sequence."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import sqrt

import numpy as np
from scipy import __version__ as scipy_version
from scipy.special import erf, erfinv, ndtri
from scipy.stats import qmc

from .kinematics import counter_uniforms

_COORDINATES = (
    "x_position",
    "y_position",
    "x_slope_residual",
    "y_slope_residual",
    "energy",
    "phase",
)
_SOURCE_NAMESPACE = 0x189800
_CONTINUATION_NAMESPACE = 0x189801
_SHIFT_BITS = 52
_PROBABILITY_EDGE = 2.0 ** (-_SHIFT_BITS - 1)
_SQRT_TWO = sqrt(2.0)


@dataclass(frozen=True, eq=False)
class EntryDesign:
    """One balanced source realization indexed by global incident primary."""

    method: str
    seed: int
    scramble: int
    points: np.ndarray
    position_limits_sigma: tuple[float, float] | None = None

    def rows(self, start: int, count: int) -> np.ndarray:
        """Read the same source points for every assignment or retry of a range."""
        if start < 0 or count < 0 or start + count > len(self.points):
            raise ValueError("beam-entry range falls outside the fixed source prefix")
        return self.points[start : start + count]

    def continuation_seed(self, continuation: int) -> int:
        """Independent transport seed, shared across arms for paired comparisons."""
        sequence = np.random.SeedSequence(
            self.seed, spawn_key=(_CONTINUATION_NAMESPACE, self.scramble, continuation)
        )
        return int(sequence.generate_state(1, dtype=np.uint64)[0])

    def provenance(self) -> dict:
        """Plain-data provenance for reproducing the complete incident prefix."""
        return {
            "generator": self.method,
            "implementation": (
                "pyrite-entry-design-v1"
                if self.position_limits_sigma is None
                else "pyrite-entry-design-centered-rectangle-v2"
            ),
            "scipy_version": scipy_version,
            "numpy_version": np.__version__,
            "seed": self.seed,
            "scramble": self.scramble,
            "source_namespace": _SOURCE_NAMESPACE,
            "continuation_namespace": _CONTINUATION_NAMESPACE,
            "coordinates": list(_COORDINATES),
            "prefix": [0, len(self.points)],
            "position_limits_sigma": self.position_limits_sigma,
        }


def make_entry_design(method: str, count: int, seed: int, scramble: int) -> EntryDesign:
    """Generate one IID, Latin-hypercube, scrambled Sobol or scrambled Halton design."""
    if count < 1 or count & (count - 1):
        raise ValueError("beam-entry pilot requires a positive power-of-two incident count")
    sequence = np.random.SeedSequence(seed, spawn_key=(_SOURCE_NAMESPACE, scramble))
    dimensions = len(_COORDINATES)
    if method == "iid":
        root = sequence.generate_state(1, dtype=np.uint64)[0]
        points = counter_uniforms(root, count, dimensions)
    elif method == "stratified":
        points = qmc.LatinHypercube(d=dimensions, rng=np.random.default_rng(sequence)).random(count)
    elif method == "sobol":
        engine = qmc.Sobol(
            d=dimensions, scramble=True, bits=_SHIFT_BITS, rng=np.random.default_rng(sequence)
        )
        # Midpoint of each 52-bit cell gives open probabilities and retains the
        # dyadic strata, including cells whose left endpoint is zero.
        points = engine.random_base2(count.bit_length() - 1) + 2.0 ** (-_SHIFT_BITS - 1)
    elif method == "halton":
        engine = qmc.Halton(d=dimensions, scramble=True, rng=np.random.default_rng(sequence))
        points = engine.random(count)
        np.clip(points, _PROBABILITY_EDGE, 1.0 - _PROBABILITY_EDGE, out=points)
    else:
        raise ValueError(f"unknown beam-entry design {method!r}")
    points.flags.writeable = False
    return EntryDesign(method, seed, scramble, points)


@lru_cache(maxsize=16)
def _scramble_points(method: str, size: int, seed: int, scramble: int) -> np.ndarray:
    """Read-only rows of one scramble; blocks and the brem prefix reuse them."""
    return make_entry_design(method, size, seed, scramble).points


@dataclass(frozen=True, eq=False)
class ScrambledEntrySequence:
    """Global incident rows over consecutive independent scrambles (``EntrySampling``).

    Electron ``i`` reads row ``i % scramble_size`` of scramble
    ``i // scramble_size``, so any block, shard or retry of ``[start, stop)``
    reads the same coordinates as one whole-population draw.

    Validation: beam-phase-space-injection, beam-energy-spread-injection
    """

    seed: int
    scramble_size: int
    method: str = "sobol"
    position_limits_sigma: tuple[float, float] | None = None

    def rows(self, start: int, count: int) -> np.ndarray:
        if start < 0 or count < 0:
            raise ValueError("beam-entry range must be non-negative")
        # Positions and energies of one block read the same range back to back.
        last = self.__dict__.get("_last")
        if last is not None and last[0] == (start, count):
            return last[1]
        rows = self._rows(start, count)
        rows.flags.writeable = False
        object.__setattr__(self, "_last", ((start, count), rows))
        return rows

    def _rows(self, start: int, count: int) -> np.ndarray:
        size = self.scramble_size
        if count == 0:
            return np.empty((0, len(_COORDINATES)))
        first, last = start // size, (start + count - 1) // size
        blocks = [_scramble_points(self.method, size, self.seed, k) for k in range(first, last + 1)]
        joined = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        offset = start - first * size
        return joined[offset : offset + count]

    def provenance(self) -> dict:
        """Plain-data provenance; the transport seed is added by the entrance."""
        return {
            "generator": self.method,
            "implementation": "pyrite-entry-design-v1",
            "scipy_version": scipy_version,
            "numpy_version": np.__version__,
            "seed": self.seed,
            "scramble_size": self.scramble_size,
            "source_namespace": _SOURCE_NAMESPACE,
            "coordinates": list(_COORDINATES),
        }


def condition_rectangular_positions(
    design: EntryDesign, limits_sigma: tuple[float, float]
) -> tuple[EntryDesign, float]:
    """Condition axis-aligned Gaussian positions and return the incident hit probability.

    The limits are the two symmetric acceptance half-widths in lab-frame sigma.
    Independent Twiss slope residuals stay intact, so applying the same Twiss
    transform preserves the conditional position–slope law. Multiply the mean
    conditional spectrum by the returned probability for per-incident units.
    The weight is the product of the two standard-normal interval masses.
    Each factor tends to one as its half-width grows without bound.

    Validation: beam-phase-space-injection, grazing-beam-projection
    """
    if design.position_limits_sigma is not None:
        raise ValueError("beam-entry design is already conditioned")
    limits = np.asarray(limits_sigma, dtype=float)
    if limits.shape != (2,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0.0):
        raise ValueError("the Gaussian position limits must be positive and finite")
    weight = float(np.prod(_rectangular_axis_mass(limits)))
    if weight < np.finfo(float).tiny:
        raise ValueError("Gaussian acceptance is below probability resolution")
    return replace(design, position_limits_sigma=(float(limits[0]), float(limits[1]))), weight


def _rectangular_axis_mass(limits: np.ndarray) -> np.ndarray:
    """Integrate standard Gaussian density on each centered interval."""
    return erf(limits / _SQRT_TWO)


def entry_normals(probabilities: np.ndarray) -> np.ndarray:
    """Invert on the same open 52-bit probability range as the IID beam."""
    return ndtri(np.clip(probabilities, _PROBABILITY_EDGE, 1.0 - _PROBABILITY_EDGE))


def entry_position_normals(
    probabilities: np.ndarray, limits_sigma: tuple[float, float] | None
) -> np.ndarray:
    """Invert the marginal Gaussian CDF for the two source positions.

    With conditioning, invert the centered CDF of the standard normal on
    each symmetric interval. The complete-overlap limit recovers the
    ordinary Gaussian law.

    Validation: beam-phase-space-injection, grazing-beam-projection
    """
    if limits_sigma is None:
        return entry_normals(probabilities)
    limits = np.asarray(limits_sigma)
    mass = _rectangular_axis_mass(limits)
    u = np.clip(probabilities, _PROBABILITY_EDGE, 1.0 - _PROBABILITY_EDGE)
    # The conditional CDF has 2 F(z) - 1 = erf(z / sqrt(2)) / mass.
    # Invert in centered coordinates to retain resolution for tiny mass.
    z = _SQRT_TWO * erfinv(mass * (2.0 * u - 1.0))
    return np.clip(z, -limits, limits)
