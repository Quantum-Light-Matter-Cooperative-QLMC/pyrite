"""CPU reference for a single-element slab, primary electron only.

Independent exponential clocks (electron-transport) with the host
bremslib-radiative-partition and seltzer-berger-partition. The primary
keeps its direction on emission. No straggling, atomic-electron angular
correction, secondary transport or boundary radiation.

Validation: high-energy-slab
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._bremslib_table import BremsLibBremsstrahlungTable
from .._seltzer_berger_table import SeltzerBergerTable
from ..montecarlo.transport.core_geometry import _rotate_direction_scalar
from ..montecarlo.transport.hard_radiative import (
    build_radiative_partition,
    sample_hard_radiative_photon,
)
from ..montecarlo.transport.scattering import _elsepa_rate_scalar, _sample_cos_theta_elsepa

_SWITCH = 1e8
_STOP = 1e4
_PHOTON_CUT = 1e3


def join_elastic(low, high):
    """Insert knots into linear ELSEPA densities without changing cell integrals.

    Validation: high-energy-slab
    """
    if low["energy_eV"][-1] != _SWITCH or high["energy_eV"][0] <= _SWITCH:
        raise ValueError("expected elastic handoff above 100 MeV")
    mu = np.union1d(low["mu"], high["mu"])
    return dict(
        energy_eV=np.r_[low["energy_eV"], high["energy_eV"]],
        total_elastic_cm2=np.r_[low["total_elastic_cm2"], high["total_elastic_cm2"]],
        mu=mu,
        dcs_cm2_sr=np.stack(
            [np.interp(mu, t["mu"], row) for t in (low, high) for row in t["dcs_cm2_sr"]]
        ),
    )


@dataclass(frozen=True)
class Slab:
    """Single-element inputs. Elastic tuple starts at packed log energy."""

    elastic: tuple
    energy_eV: np.ndarray
    stopping_eV_ang: np.ndarray
    brem: BremsLibBremsstrahlungTable
    sb: SeltzerBergerTable
    density_ang3: float
    plasma_eV: float
    radiation_length_ang: float | None
    joined_elastic: dict | None = None

    def partition(self, energy):
        """Switch radiation source strictly above 100 MeV. Validation: high-energy-slab"""
        return build_radiative_partition(
            self.brem,
            energy,
            _PHOTON_CUT,
            seltzer_berger=self.sb,
            plasma_energy_eV=self.plasma_eV,
            radiation_length_ang=self.radiation_length_ang if energy > _SWITCH else None,
        )


@dataclass(frozen=True)
class History:
    """TestEm5 fate, residual kinetic energy (also at stop), and primary scores."""

    fate: int
    terminal_eV: float
    cos_exit: float
    path_ang: float
    elastic_count: int
    continuous_eV: float
    photons: list[tuple[float, float, float]]  # pre-event T, k, cos(theta)


@njit(cache=True)
def _advance(position, direction, thickness, limit, energy, stopping, elastic, rng, hist, initial):
    """Advance through elastic flights to the independent hard or loss limit.

    P(no elastic in d) = exp(-rate*d). Convert cm^-1 to angstrom^-1.
    At vanishing rate the first plane or path limit wins.
    Validation: high-energy-slab
    """
    log_e, log_rate, cdf, pdf, mu, guide = elastic
    distance = 0.0
    for count in range(300001):
        kinetic_keV = (energy - stopping * distance) * 0.001
        rate = _elsepa_rate_scalar(kinetic_keV, log_e, log_rate, 0, len(log_e)) * 1e-8
        step = limit - distance
        fate = -1
        for j in range(3):
            v = direction[j]
            if v == 0:
                continue
            edge = (thickness if v > 0 else 0.0) if j == 2 else (5e7 if v > 0 else -5e7)
            boundary = (edge - position[j]) / v
            if boundary <= step:
                step = max(0.0, boundary)
                fate = (0 if v > 0 else 1) if j == 2 else 3
        collision = rng.exponential() / rate
        length = min(step, collision)
        mid = energy - stopping * (distance + 0.5 * length)
        hist[min(int(mid / initial * len(hist)), len(hist) - 1)] += length * 1e-4
        distance += length
        for j in range(3):
            position[j] += direction[j] * length
        if collision >= step:
            return distance, count, fate
        cosine = _sample_cos_theta_elsepa(
            (energy - stopping * distance) * 0.001,
            rng.random(),
            log_e,
            cdf,
            pdf,
            mu,
            guide,
            0,
            len(log_e),
        )
        direction[0], direction[1], direction[2] = _rotate_direction_scalar(
            direction[0], direction[1], direction[2], cosine, 2 * np.pi * rng.random()
        )
    raise RuntimeError("elastic flight budget exceeded")


def _check_coverage(slab, energy):
    if not np.isfinite(energy) or energy <= _STOP:
        raise ValueError("launch must exceed the electron stop")
    lo, hi = slab.elastic[0][[0, -1]]
    if not (
        np.log(_STOP) >= lo
        and np.log(energy) <= hi
        and slab.energy_eV[0] <= _STOP < energy <= min(1e10, slab.energy_eV[-1])
        and slab.brem.minimum_incident_energy_keV <= _STOP / 1e3 * (1 + 1e-12)
        and slab.brem.maximum_incident_energy_keV >= min(energy, _SWITCH) / 1e3 * (1 - 1e-12)
        and (
            energy <= _SWITCH
            or (
                slab.sb.incident_energy_MeV[0] <= 100
                and slab.sb.incident_energy_MeV[-1] >= energy / 1e6
            )
        )
    ):
        raise ValueError("slab needs full energy coverage down to 10 keV")


def track(slab: Slab, initial_eV, thickness_ang, rng, *, fraction=0.005, track_um=None):
    """Normal incidence on a 1 cm square, thickness in angstrom.

    Freeze continuous loss S = S_coll + n*1e16*S_soft and hard rate
    h = n*1e16*sigma_h over at most fraction*T/S. The memoryless clock
    is restarted at a cap, source switch or emission. For h=0 the
    straight unscattered exit energy is T-S*thickness. Stopped primaries
    retain residual kinetic energy for energy accounting.

    Validation: high-energy-slab, high-energy-full-track
    """
    if not (0 < fraction < 1 and 0 <= thickness_ang < np.inf and 0 < slab.density_ang3 < np.inf):
        raise ValueError("invalid slab parameters")
    _check_coverage(slab, initial_eV)
    hist = np.zeros(1) if track_um is None else track_um
    if hist.ndim != 1 or not hist.size or hist.dtype != np.float64:
        raise ValueError("expected nonempty FP64 track histogram")
    position = np.zeros(3)
    direction = np.array([0.0, 0.0, 1.0])
    scale = slab.density_ang3 * 1e16
    path = loss = 0.0
    count = 0
    photons = []
    energy = float(initial_eV)
    for _ in range(100000):
        part = slab.partition(energy)
        coll = np.exp(
            np.interp(np.log(energy), np.log(slab.energy_eV), np.log(slab.stopping_eV_ang))
        )
        stopping = coll + scale * part.soft_stopping_cs_eV_cm2
        rate = scale * part.hard_rate_cs_cm2
        floor = _SWITCH if energy > _SWITCH else _STOP
        end = max(floor, energy * (1 - fraction))
        if end >= energy or not 0 < stopping < np.inf or not 0 <= rate < np.inf:
            raise ValueError("invalid slab rates or unresolved energy step")
        cap = (energy - end) / stopping
        hard = rng.exponential() / rate if rate > 0 else np.inf
        length, events, fate = _advance(
            position,
            direction,
            thickness_ang,
            min(cap, hard),
            energy,
            stopping,
            slab.elastic,
            rng,
            hist,
            initial_eV,
        )
        count += events
        path += length
        loss += length * stopping
        energy -= length * stopping
        if fate >= 0:
            break
        if cap <= hard:
            energy = end
        else:
            photon = sample_hard_radiative_photon(
                slab.partition(energy), direction, *rng.random(3), schiff_angles=True
            )
            photons.append((energy, photon.energy_eV, float(direction @ photon.direction)))
            energy = photon.electron_energy_eV
        if energy <= _STOP:
            fate = 2
            break
    else:
        raise RuntimeError("slab loss step budget exceeded")
    return History(fate, energy, direction[2], path, count, loss, photons)


def benchmark_slab(element: str, maximum_eV: float) -> Slab:
    """Generate validation inputs for the two TestEm5 targets.

    Densities and excitation energies use the Si and W benchmark conventions.
    Plasma energy in eV uses 28.816 sqrt(rho Z/A). Radiation lengths in
    angstrom follow PDG elemental material properties.
    Validation: high-energy-slab, dielectric-suppression
    """
    from ..materials import CATALOG
    from ..montecarlo.transport.scattering import pack_elsepa_tables
    from ..xsgen.bremslib.tables import load_bremsstrahlung_tables
    from ..xsgen.elsepa.catalog import resolve_layer_tables
    from ..xsgen.elsepa.high_energy import high_energy_panels, high_energy_request
    from ..xsgen.sbethe.deck import SbetheDeck
    from ..xsgen.sbethe.high_energy import high_energy_stopping
    from ..xsgen.store import resolve
    from .brem_sources import load_seltzer_berger

    if not _SWITCH < maximum_eV <= 1e10:
        raise ValueError("benchmark launch must exceed 100 MeV through 10 GeV")
    z, rho, mass, excitation, length = {
        "Si": (14, 2.329, 28.085, 173.0, 9.37e8),
        "W": (74, 19.3, 183.84, 727.0, 3.504e7),
    }[element]
    density = (
        CATALOG.crystal("silicon").composition[0][1]
        if element == "Si"
        else rho * 6.02214076e23 / mass / 1e24
    )
    brem = load_bremsstrahlung_tables([element])[element]
    sb = load_seltzer_berger()
    low = resolve_layer_tables([(element, density)])[0].arrays
    nodes = np.geomspace(_SWITCH, maximum_eV, 1 + int(np.ceil(10 * np.log10(maximum_eV / _SWITCH))))
    candidate = resolve(high_energy_request(z, nodes[1:]).key)
    high = candidate.arrays() if candidate is not None else high_energy_panels(z, nodes[1:])
    joined = join_elastic(low, high)
    packed = pack_elsepa_tables([[joined]], [[density * 1e24]])
    deck = SbetheDeck(
        name=element, composition={z: 1.0}, density_g_cm3=rho, mean_excitation_eV=excitation
    )
    stopping = high_energy_stopping(deck)
    return Slab(
        packed[3:],
        stopping.energy_ev,
        stopping.stopping_ev_per_angstrom,
        brem,
        sb,
        density,
        28.816 * np.sqrt(rho * z / mass),
        length,
        joined,
    )
