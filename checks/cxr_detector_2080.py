"""Synthetic single-collision disk feasibility. Run pixi run --locked python -m checks.cxr_detector_2080.

No CXR yield. Requires pinned EPDL and EADL. Validation: cxr-photon-detector-estimator
"""

import tracemalloc
from time import perf_counter

import numpy as np

from checks import cxr_aperture_411 as aperture
from checks import cxr_filter_first_collision_411 as foil
from checks.cxr_boundary_contract_411 import BoundaryCells
from pyrite.materials.crystal import HC_EV_ANG, M_E_EV
from pyrite.materials.photon_differential import (
    coherent_form_factor,
    incoherent_scattering_function,
    subshell_photoionization_cross_sections_ang2,
)
from pyrite.montecarlo.eadl_relaxation import load_eadl_relaxation

RADIUS = 2.922
DISTANCE = 20.0
THICKNESS = 0.0005
BACK = 10.0 + THICKNESS / 2
ENERGIES = (290.0, 500.0, 1000.0, 1450.0)
EDGES = np.array([250, 288, 400, 750, 1200, 1500])
CONTROLS = ("vacuum", "disabled", "plate", "off", "weak")


def _source(control, refinement):
    """#411 nested angular quadrature, split exactly at the disk. Unit escaped mass."""
    areas = (foil.disk_solid_angle_sr(RADIUS, DISTANCE), foil.disk_solid_angle_sr(0.35, 1))
    rays, weights, stops = aperture.grid(refinement, areas=areas, orders=((2, 4), (4, 8)))
    theta = np.deg2rad(119)
    axis = np.array([np.sin(theta), 0, np.cos(theta)]) @ aperture.sample_to_lab_R(
        *np.deg2rad([17, 130])
    )
    # Axial symmetry lets us rotate each incident ray to the x-z plane.
    proposal = weights / weights.sum()
    mass = proposal.copy()
    if control in ("off", "weak"):
        inner = 0 if control == "off" else 1e-5
        cut = stops[0]
        mass[:cut] *= inner / mass[:cut].sum()
        mass[cut:] *= (1 - inner) / mass[cut:].sum()
    return rays @ axis, mass, proposal


def _lines(energy):
    """EPDL K fraction times EADL MF=28 radiative probabilities, zero below threshold.

    Only K holes radiate in the pinned carbon tape. Auger gets no photon.
    Validation: cxr-photon-detector-estimator
    """
    ids, partial = subshell_photoionization_cross_sections_ang2("C", energy)
    k = load_eadl_relaxation("C").subshells[0]
    fraction = partial[ids.index(k.shell_designator)] / partial.sum()
    return zip(k.radiative_energy_eV, fraction * k.radiative_probability, strict=True)


def _angular_mass(channel, energy, order=2048):
    """Cosine cell masses, normalized independently of first-event rates.

    Geant4 11.4 Livermore angular laws, unpolarized. Constant F reduces to
    Thomson. Free recoil for Compton, isotropic line emission.
    Validation: cxr-photon-detector-estimator
    """
    if channel == "photoelectric":
        return np.ones(1)
    mu = (np.arange(order) + 0.5) * (2 / order) - 1
    x = energy / HC_EV_ANG * np.sqrt((1 - mu) / 2)
    if channel == "coherent":
        density = (1 + mu**2) * coherent_form_factor("C", x) ** 2
    else:
        ratio = 1 / (1 + energy / M_E_EV * (1 - mu))
        density = (
            ratio**2 * (ratio + 1 / ratio - 1 + mu**2) * incoherent_scattering_function("C", x)
        )
    return density / density.sum()


def _ordinary(rng, mass, cosine, sine, x, dz):
    """Sample the entire sphere, rotate to disk coordinates and intersect forward rays."""
    u, v, w = rng.random((3, len(x)))
    cdf = np.cumsum(mass)
    cdf[-1] = 1.0
    cell = np.searchsorted(cdf, u, side="right")
    mu = (cell + v) * (2 / len(mass)) - 1
    transverse = np.sqrt(1 - mu**2)
    tx = transverse * np.cos(2 * np.pi * w)
    ty = transverse * np.sin(2 * np.pi * w)
    uz = cosine * mu - sine * tx
    ux = sine * mu + cosine * tx
    travel = np.divide(dz, uz, out=np.zeros_like(dz), where=uz > 0)
    hit = (uz > 0) & ((x + travel * ux) ** 2 + (travel * ty) ** 2 <= RADIUS**2)
    return mu, uz, hit


def _disk(rng, mass, cosine, sine, x, dz):
    """Uniform disk area proposal. Projected area vanishes with disk radius.

    dOmega = cos(theta) dA / r², density per sr for uniform azimuth.
    Validation: cxr-photon-detector-estimator
    """
    u, v = rng.random((2, len(x)))
    radius = RADIUS * np.sqrt(u)
    dx = radius * np.cos(2 * np.pi * v) - x
    dy = radius * np.sin(2 * np.pi * v)
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    uz = dz / distance
    mu = np.clip((sine * dx + cosine * dz) / distance, -1, 1)
    cell = np.minimum(((1 + mu) * (len(mass) / 2)).astype(int), len(mass) - 1)
    per_sr = mass[cell] * (len(mass) / (4 * np.pi))
    return mu, uz, per_sr * (np.pi * RADIUS**2) * uz / distance**2


def _daughter(rng, conditional, channel, energy, cosine, sine, remaining):
    """Beer survival at outgoing energy only. Zero residual thickness gives unit survival.

    Any path to the disk stays inside the 4 mm radius until it exits the back
    face by convexity (source footprint <= 0.35 * BACK, disk radius 2.922).
    Misses need no escape calculation. Validation: cxr-photon-detector-estimator
    """
    z = BACK - remaining
    mass = _angular_mass(channel, energy)
    proposal = _disk if conditional else _ordinary
    mu, uz, weight = proposal(rng, mass, cosine, sine, z * sine / cosine, DISTANCE - z)
    keep = weight > 0
    outgoing = np.full(keep.sum(), energy)
    if channel == "incoherent":
        outgoing /= 1 + energy / M_E_EV * (1 - mu[keep])
    result = np.zeros_like(z)
    if outgoing.size:
        rate = sum(foil.carbon_epdl_coefficients_inv_mm(outgoing).values())
        survival = np.exp(-rate * remaining[keep] / uz[keep])
        result[keep] = weight[keep] * survival if conditional else rng.random(len(rate)) < survival
        # Each branch has a single bin even at maximum Compton energy loss.
        assert np.all(EDGES.searchsorted(outgoing) == EDGES.searchsorted(energy))
    return result


def score(control, refinement, draws, seed, *, conditional):
    """Return direct and channel-resolved disk counts per synthetic primary per draw.

    Validation: cxr-photon-detector-estimator
    Source: first-event Beer law (#411), projected solid angle and total expectation.
    One already escaped unit photon per primary at the origin in disk coordinates,
    uniform in solid angle over slopes <=0.35 about the 119 degree axis. Split at
    the disk rim. Off-cone restricts to the outer ring, weak gives the inner
    ring mass 1e-5. Equal mass lines 290, 500, 1000, 1450 eV. No electron model.
    EPDL carbon with one interaction at most, unpolarized Rayleigh and Compton
    (piecewise constant cosine PDF, free recoil), isotropic K fluorescence.
    Split by first channel and K line with exact probabilities. Sample source
    and conditional depth, ordinary direction and escape or uniform disk point
    and survival. Conditional direct sums all nodes. No interactions in vacuum
    or disabled controls. Output shape (draws, 4, 5), integrated over bins
    [250, 288, 400, 750, 1200, 1500] eV. No direct term off cone.
    """
    if control not in CONTROLS:
        raise ValueError(control)
    source_rng, detector_rng = [
        np.random.Generator(np.random.Philox(s)) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    cosine, mass, proposal = _source(control, refinement)
    sine = np.sqrt(1 - cosine**2)
    hit = DISTANCE * sine <= RADIUS * cosine
    length = np.zeros_like(cosine) if control == "vacuum" else THICKNESS / cosine
    index = source_rng.choice(len(mass), draws, p=proposal)
    importance = mass[index] / proposal[index]
    output = np.zeros((draws, 4, len(EDGES) - 1))
    for energy in ENERGIES:
        column = EDGES.searchsorted(energy) - 1
        if control in ("vacuum", "disabled"):
            rates = {name: np.zeros_like(length) for name in foil.CHANNELS}
        else:
            rates = foil.carbon_epdl_coefficients_inv_mm(np.full_like(length, energy))
        event = foil.first_collision_probabilities(length, rates)
        np.testing.assert_allclose(event.uncollided + sum(event.by_channel.values()), 1, rtol=1e-14)
        if conditional:
            output[:, 0, column] = mass @ (hit * event.uncollided)
        else:
            output[:, 0, column] = (
                importance * hit[index] * (detector_rng.random(draws) < event.uncollided[index])
            )
        if control in ("vacuum", "disabled"):
            continue
        rate = sum(rates.values())[index]
        # Invert the truncated first-event CDF, shared by all forced branches.
        probability = -np.expm1(-rate * length[index])
        depth = -np.log1p(-source_rng.random(draws) * probability) / rate
        remaining = THICKNESS - depth * cosine[index]
        for row, channel in enumerate(("coherent", "incoherent", "photoelectric"), 1):
            budget = importance * event.by_channel[channel][index]
            lines = _lines(energy) if row == 3 else [(energy, 1.0)]
            for outgoing, fraction in lines:
                response = _daughter(
                    detector_rng,
                    conditional,
                    channel,
                    outgoing,
                    cosine[index],
                    sine[index],
                    remaining,
                )
                output[:, row, EDGES.searchsorted(outgoing) - 1] += budget * fraction * response
    return output / len(ENERGIES)


def _observables(samples):
    direct = samples[:, 0]
    redistributed = samples[:, 1:].sum(axis=1)
    values = np.stack((direct, redistributed, direct + redistributed), axis=1)
    return np.concatenate((values / np.diff(EDGES), values.sum(axis=2, keepdims=True)), axis=2)


def _error(values):
    # Center on the first draw to preserve exact zeros for constant quadrature.
    return (values - values[0]).std(axis=0, ddof=1) / np.sqrt(len(values))


def _budgets(control, refinement, samples):
    """Cross-check the specialized chords against #411 finite-cylinder navigation."""
    cosine, mass, _ = _source(control, refinement)
    z = np.tile(cosine, len(ENERGIES))
    axis = (0.0, 0.0, 1.0)
    cells = BoundaryCells(
        np.zeros((len(z), 3)),
        np.tile(axis, (len(z), 1)),
        np.column_stack((np.sqrt(1 - z**2), np.zeros_like(z), z)),
        np.repeat(ENERGIES, len(mass)),
        np.tile(mass, len(ENERGIES)) / len(ENERGIES),
    )
    reference = foil.boundary_controls(
        cells,
        foil.CircularPlate((0, 0, 10), axis, 4, THICKNESS),
        foil.IdealDisk((0, 0, DISTANCE), axis, RADIUS),
    )
    # Cylinder clipping subtracts distances near 10 mm to recover 0.0005 mm.
    np.testing.assert_allclose(
        samples[0, 0].sum(), reference.uncollided_detector_per_primary, rtol=1e-10
    )
    budgets = reference.first_collision_per_primary
    print("first-event budgets", {k: float(v) for k, v in budgets.items()})
    for row, key in enumerate(("coherent", "incoherent", "photoelectric"), 1):
        values = samples[:, row].sum(axis=1)
        assert 0 < values.mean() <= budgets[key] + 6 * _error(values)


def _report(control, refinement, draws=16384):
    print(control, refinement, "draws per repeat", draws)
    times = {False: [], True: []}
    runs = {False: [], True: []}
    for repeat in range(6):
        for conditional in (bool(repeat % 2), not repeat % 2):
            start = perf_counter()
            sample = score(control, refinement, draws, 2080 + repeat, conditional=conditional)
            elapsed = perf_counter() - start
            if repeat:
                times[conditional].append(elapsed)
                runs[conditional].append(sample)
    observations = []
    for conditional in (False, True):
        tracemalloc.start()
        score(control, refinement, draws, 2080, conditional=conditional)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        seconds = np.array(times[conditional])
        print(
            "conditional" if conditional else "hits", "ms", seconds * 1000, "peak MiB", peak / 2**20
        )
        samples = np.concatenate(runs[conditional])
        if conditional and control not in ("vacuum", "disabled"):
            _budgets(control, refinement, samples)
        print("channel bands", samples.sum(axis=2).mean(axis=0))
        values = _observables(samples)
        observations.append(values)
        mean = values.mean(axis=0)
        se = _error(values)
        fom = np.divide(mean, se, out=np.full_like(se, np.nan), where=se > 0) ** 2 / seconds.sum()
        for name, matrix in (("mean", mean), ("SE", se), ("FOM", fom)):
            print(name, matrix)
    difference = observations[0] - observations[1]
    print("paired difference", difference.mean(axis=0), "paired SE", _error(difference))


def main():
    print("Synthetic escaped photons per primary only. No physical CXR counts.")
    print("Rows direct, redistributed, total. Columns per eV", EDGES, "then integrated band.")
    print("Relative FOM per second. Channel order direct, Rayleigh, Compton, K lines.")
    np.set_printoptions(precision=6, linewidth=115)
    for refinement in (1, 2):
        for control in CONTROLS:
            _report(control, refinement)


if __name__ == "__main__":
    main()
