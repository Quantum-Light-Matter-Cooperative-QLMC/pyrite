"""Fixed-budget randomized designs for the private beam-entry pilot (#1898)."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import __version__ as scipy_version
from scipy.special import ndtr, ndtri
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
            "implementation": "pyrite-entry-design-v1",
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
    """Generate one IID, Latin-hypercube or scrambled Sobol source prefix."""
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
    else:
        raise ValueError(f"unknown beam-entry design {method!r}")
    points.flags.writeable = False
    return EntryDesign(method, seed, scramble, points)


def condition_rectangular_positions(
    design: EntryDesign, limits_sigma: tuple[float, float]
) -> tuple[EntryDesign, float]:
    """Condition axis-aligned Gaussian positions and return the incident hit probability.

    The limits are the two symmetric acceptance half-widths in lab-frame sigma.
    Independent Twiss slope residuals stay intact, so applying the same Twiss
    transform preserves the conditional position–slope law. Multiply the mean
    conditional spectrum by the returned probability for per-incident units.
    """
    if design.position_limits_sigma is not None:
        raise ValueError("beam-entry design is already conditioned")
    limits = np.asarray(limits_sigma, dtype=float)
    if limits.shape != (2,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0.0):
        raise ValueError("the Gaussian position limits must be positive and finite")
    low = ndtr(-limits)
    mass = 1.0 - 2.0 * low
    if np.any(mass == 0.0):
        raise ValueError("Gaussian acceptance is below probability resolution")
    points = design.points.copy()
    points[:, :2] = low + mass * points[:, :2]
    points.flags.writeable = False
    return replace(design, points=points, position_limits_sigma=limits_sigma), float(np.prod(mass))


def entry_normals(probabilities: np.ndarray) -> np.ndarray:
    """Invert on the same open 52-bit probability range as the IID beam."""
    edge = 2.0 ** (-_SHIFT_BITS - 1)
    return ndtri(np.clip(probabilities, edge, 1.0 - edge))
