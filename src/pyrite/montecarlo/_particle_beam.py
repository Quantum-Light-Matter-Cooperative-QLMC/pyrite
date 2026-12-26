"""Joint sampling of imported electrons before the CPU/device transport boundary."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.constants import c, electron_mass, elementary_charge

from ..materials._schema import MaterialConfigError


@dataclass(frozen=True)
class ParticleBeam:
    """Validated complete phase-space records in SI units (energy in keV)."""

    time_s: float | None
    position_m: NDArray[np.float64]
    beta: NDArray[np.float64]
    energy_keV: NDArray[np.float64]
    probabilities: NDArray[np.float64]
    signed_charge_c: float | None
    absolute_charge_c: float | None
    sha256: str
    screen_position_m: float | None = None
    arrival_time_s: NDArray[np.float64] | None = None

    def _error(self, message: str) -> MaterialConfigError:
        return MaterialConfigError((f"Imported beam: {message}",))

    def sample(
        self,
        count: int,
        seed: int,
        z_origin_m: float,
        tilt: float = 0.0,
        azimuth: float = 0.0,
        *,
        energy_keV: float | None = None,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Resample whole records and intersect their rays with the entrance.

        Source: ray-plane intersection s=-r_z/d_z; relativistic v=c beta.
        Assumptions: field-free extrapolation, input axes are PyRITE lab axes;
        z_origin_m is the explicit lab z coordinate of the target origin.
        Signed extrapolation permits a snapshot on either side of the plane.
        Screens add c*(t_i-min(t)) to the signed flight clock, using the
        full input crossing-time reference and constant velocity during drift.
        Untilted records already at z_origin_m retain their x/y and direction.
        Probability sampling estimates sum(w*f)/sum(w), with no
        second history weight. Stream child 6 is disjoint from analytic draws.
        Optional energy_keV assigns a monoenergetic shape-only beam and drops
        imported crossing times. With k=K/(m_e*c**2), beta=sqrt(k/(1+k)*(1+1/(1+k))).
        This preserves direction, not momentum, and does not model acceleration.
        Validation: gpt-gdf-injection
        """
        # Geometry initializes Numba. Keep ordinary scene construction import-light.
        from .geometry import sample_to_lab_R

        if not np.isfinite(z_origin_m):
            raise self._error("z_origin_m must be finite")
        if energy_keV is not None and (not np.isfinite(energy_keV) or energy_keV <= 0):
            raise self._error("shape-only energy_keV must be finite and positive")
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(7)[6])
        rotation = sample_to_lab_R(tilt, azimuth)
        all_beta = self.beta @ rotation
        if np.any(all_beta[:, 2] / np.linalg.norm(all_beta, axis=1) <= 1e-6):
            raise self._error(
                "selected rays must point into the slab (sample-frame direction z > 1e-6)"
            )
        indices = rng.choice(len(self.energy_keV), size=count, p=self.probabilities)
        position = self.position_m[indices].copy()
        position[:, 2] -= z_origin_m
        position = position @ rotation
        beta = all_beta[indices]
        speed = np.linalg.norm(beta, axis=1)
        direction = beta / speed[:, None]
        distance = -position[:, 2] / direction[:, 2]
        position += distance[:, None] * direction
        position[:, 2] = 0.0
        position_ang = position * 1e10
        energies = self.energy_keV[indices].copy()
        if energy_keV is not None:
            energies.fill(energy_keV)
            k = energy_keV * (1000 * elementary_charge / (electron_mass * c**2))
            speed = np.full(count, np.sqrt((k / (1 + k)) * (1 + 1 / (1 + k))))
        time_ang = distance / speed * 1e10
        if self.arrival_time_s is not None and energy_keV is None:
            # Preserve screen crossing-time correlations relative to a common
            # reference; no absolute simulation clock enters the kernels.
            time_ang += (self.arrival_time_s[indices] - self.arrival_time_s.min()) * c * 1e10
        if not np.all(np.isfinite(position_ang)) or not np.all(np.isfinite(time_ang)):
            raise self._error("entrance projection overflow; check positions and z_origin_m")
        return position_ang, direction, energies, time_ang
