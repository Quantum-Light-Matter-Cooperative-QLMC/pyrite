"""CPU research probe for #411. Weighted escaped marks, never electron events.

Run with pixi run --locked python checks/cxr_flight_sampling_411.py.
Only the first four complete, unsplit flights of one primary are studied.
"""

from functools import partial
from time import perf_counter

import numpy as np

from pyrite.campaign.sweep import crystal_params
from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.spectrum import mc_cxr_spectrum, mc_cxr_spectrum_solid_angle
from pyrite.montecarlo.transport import _simulate_trajectories

ENERGY = np.arange(250.125, 1500, 0.25)  # 0.25 eV midpoint bins
PARAMS = crystal_params("hbn")


def sphere(order):
    """Product rule in sample-frame cos(theta) and azimuth, in sr."""
    mu, weights = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + 0.5) * np.pi / order
    z = np.repeat(mu, phi.size)
    az = np.tile(phi, order)
    r = np.sqrt(1 - z * z)
    return np.column_stack((r * np.cos(az), r * np.sin(az), z)), np.repeat(
        weights, phi.size
    ) * np.pi / order


def prefix():
    beam, _ = tilted_geometry(*np.deg2rad([119, 17, 130]))
    rows = _simulate_trajectories(
        20,
        1,
        9210,
        composition=PARAMS["composition"],
        beam_dir=beam,
        seed=411,
        transport_core="lockstep",
        crystal_width_mm=1,
        crystal_height_mm=1,
        radiative_model="uncoupled",
        energy_model="midpoint",
        max_dE_frac=0,
    )
    if rows["L_ang"].size < 4:
        raise ValueError("fixture needs at least four flights")
    return select(rows, slice(4))


def select(rows, index):
    """Subset the single-primary fixture only, preserving slab metadata."""
    size = rows["L_ang"].size
    if (
        rows["Ne"] != 1
        or size < 2
        or np.any(rows["substep_id"] != 0)
        or not np.array_equal(rows["flight_id"], np.arange(size))
    ):
        raise ValueError("need contiguous unsplit flights of one primary")
    return {
        k: v[index] if isinstance(v, np.ndarray) and v.shape[:1] == (size,) else v
        for k, v in rows.items()
    }


def spectrum(rows, direction):
    return 0.25 * mc_cxr_spectrum(rows, ENERGY, **PARAMS, n_hat=direction, node_support_cutoff=None)


def draw(flight_id, directions, solid_angles, evaluate, seed, *, survival=1.0):
    """One weighted (direction index, energy index, photons) mark or None.

    evaluate(direction) supplies bin-integrated photons/sr for this flight.
    Key the stream by flight, independent of launch order and transport RNG.
    """
    if not 0 < survival <= 1:
        raise ValueError("flight survival must be in (0, 1]")
    omega = np.asarray(solid_angles, dtype=float)
    total = omega.sum()
    if (
        omega.shape != (len(directions),)
        or not np.isfinite(total)
        or total <= 0
        or np.any(omega <= 0)
    ):
        raise ValueError("require positive finite solid angles")
    rng = np.random.Generator(np.random.Philox([seed, flight_id]))
    if survival < 1 and rng.random() >= survival:
        return None
    j = int(rng.choice(len(omega), p=omega / total))
    bins = np.asarray(evaluate(directions[j]), dtype=float)
    weight = total * bins.sum() / survival
    if bins.ndim != 1 or not np.isfinite(weight) or np.any(bins < 0):
        raise ValueError("invalid flight intensity")
    if weight == 0:
        return None
    return j, int(rng.choice(bins.size, p=bins / bins.sum())), weight


def compare(rows, order):
    directions, omega = sphere(order)
    flights = [select(rows, slice(i, i + 1)) for i in range(len(rows["flight_id"]))]

    def full():
        return 0.25 * mc_cxr_spectrum_solid_angle(
            rows, ENERGY, **PARAMS, n_hats=directions, weights=omega, node_support_cutoff=None
        )

    def sampled(seed):
        return [
            draw(int(f["flight_id"][0]), directions, omega, partial(spectrum, f), seed)
            for f in flights
        ]

    reference = full()
    sampled(41100)
    timing = {"full": [], "sample": []}
    for i in range(5):
        arms = [("full", full), ("sample", partial(sampled, 41101 + i))]
        for name, run in arms[:: 1 if i % 2 == 0 else -1]:
            start = perf_counter()
            run()
            timing[name].append(perf_counter() - start)
    # Exhaustive oracle only. The sampler above never builds this tensor.
    table = np.array([[spectrum(f, n) for n in directions] for f in flights])
    expected = np.einsum("fje,j->e", table, omega)
    np.testing.assert_allclose(expected, reference, rtol=1e-10, atol=0)
    masses = table.sum(axis=2) * omega.sum()
    mean = masses @ (omega / omega.sum())
    variance = ((masses - mean[:, None]) ** 2 @ (omega / omega.sum())).sum()
    if not np.all(np.isfinite(table)) or np.any(table < 0) or reference.sum() <= 0:
        raise ValueError("expected finite nonnegative spectra with positive band mass")
    print(
        f"{len(omega)} directions, reference={reference.sum():.7g}, "
        f"energy={reference @ ENERGY:.7g} eV, conditional SD={np.sqrt(variance):.7g}"
    )
    for name, times in timing.items():
        print(
            f"{name} median [min,max] ms = {1000 * np.median(times):.3f} "
            f"[{1000 * min(times):.3f},{1000 * max(times):.3f}]"
        )


if __name__ == "__main__":
    data = prefix()
    for resolution in (2, 4, 8):
        compare(data, resolution)
