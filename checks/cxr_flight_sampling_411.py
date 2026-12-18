"""CPU research probe for #411. Weighted escaped marks, never electron events.

Run with pixi run --locked python checks/cxr_flight_sampling_411.py.
Add --resonance for exact bin integrals and a full single-primary comparison.
"""

import sys
from functools import partial
from time import perf_counter

import numpy as np

from pyrite._backend import _to_cpu
from pyrite.campaign.sweep import crystal_params
from pyrite.montecarlo.geometry import tilted_geometry
from pyrite.montecarlo.spectrum import mc_cxr_spectrum, mc_cxr_spectrum_solid_angle
from pyrite.montecarlo.spectrum.cxr._spectral_mass import line_band_masses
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


def prefix(count=4, *, seed=411):
    beam, _ = tilted_geometry(*np.deg2rad([119, 17, 130]))
    rows = _simulate_trajectories(
        20,
        1,
        9210,
        composition=PARAMS["composition"],
        beam_dir=beam,
        seed=seed,
        transport_core="lockstep",
        crystal_width_mm=1,
        crystal_height_mm=1,
        radiative_model="uncoupled",
        energy_model="midpoint",
        max_dE_frac=0,
    )
    if rows["L_ang"].size < 4:
        raise ValueError("fixture needs at least four flights")
    return select(rows, slice(count))


def _check_rows(rows):
    size = rows["L_ang"].size
    if (
        rows["Ne"] != 1
        or size < 2
        or np.any(rows["substep_id"] != 0)
        or not np.array_equal(rows["flight_id"], np.arange(size))
    ):
        raise ValueError("need contiguous unsplit flights of one primary")
    return size


def select(rows, index):
    """Subset the single-primary fixture only, preserving slab metadata."""
    size = _check_rows(rows)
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


BAND = (250.0, 1500.0)


def flight_masses(rows, direction):
    """Use raw per-owner band sums as slots, one per unsplit flight.

    No normalized spectrum is taken from this temporary indexing view.
    """
    ids = np.arange(_check_rows(rows))
    slots = dict(rows, Ne=ids.size, elec_id=ids, electron_id=ids)
    audit = dict(
        mass_only=True,
        start_eV=BAND[0],
        stop_eV=BAND[1],
        spectral_bands_eV=[BAND],
        n_electrons=ids.size,
    )
    # The separate edge-bound diagnostic divides by tiny for out-of-band
    # centers before replacing those entries with one. Check the actual masses.
    with np.errstate(over="ignore"):
        mc_cxr_spectrum(slots, np.array(BAND), **PARAMS, n_hat=direction, truncation_audit=audit)
    if "electron_spectral_mass" not in audit:
        return np.zeros(ids.size)
    mass = _to_cpu(audit["electron_spectral_mass"][0])  # GPU backends return device masses.
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("invalid spectral masses")
    return mass


def pilot_weights(rows, directions, omega):
    """Interpolate a coarse polar scan on the target quadrature."""
    mu = np.polynomial.legendre.leggauss(4)[0]
    pilot = []
    for z in mu:
        x = np.sqrt(1 - z * z)
        pilot.append(
            np.mean([flight_masses(rows, np.array([sign * x, 0, z])) for sign in (-1, 1)], axis=0)
        )
    proxy = np.array([np.interp(directions[:, 2], mu, m) for m in np.array(pilot).T])
    return proxy * omega


def normalize_proposal(raw, omega):
    """Mix one primary’s pilot with 10% uniform support."""
    if raw.sum() == 0:
        return np.broadcast_to(omega / (omega.sum() * len(raw)), raw.shape)
    return 0.9 * raw / raw.sum() + 0.1 * omega / (omega.sum() * len(raw))


def proposal(rows, directions, omega):
    return normalize_proposal(pilot_weights(rows, directions, omega), omega)


def energy_bin(center, width, fraction):
    """Invert one normalized, band-truncated sinc-squared line on the bin edges."""
    if not (0 <= fraction < 1 and np.isfinite(center) and 0 < width < np.inf):
        raise ValueError("invalid resonance or quantile")
    a = np.pi / width
    target = fraction * line_band_masses(a, center, 1.0, *BAND)
    left, right = 0, ENERGY.size
    while right - left > 1:
        mid = (left + right) // 2
        if line_band_masses(a, center, 1.0, BAND[0], BAND[0] + 0.25 * mid) > target:
            right = mid
        else:
            left = mid
    return left


def resonance_draw(rows, directions, omega, q, rng):
    """One weighted flight, direction and energy bin, with replacement."""
    i, j = np.unravel_index(rng.choice(q.size, p=q.ravel()), q.shape)
    audit = {"collect": []}
    mc_cxr_spectrum(
        select(rows, slice(i, i + 1)),
        np.array(BAND),
        **PARAMS,
        n_hat=directions[j],
        truncation_audit=audit,
    )
    if not audit["collect"]:
        return None
    center, width, weight = (np.concatenate(field) for field in zip(*audit["collect"], strict=True))
    if not (
        np.isfinite([center, width, weight]).all() and np.all(width > 0) and np.all(weight >= 0)
    ):
        raise ValueError("invalid resonance coefficients")
    mass = line_band_masses(np.pi / width, center, weight, *BAND)
    total = mass.sum()
    if total == 0:
        return None
    line = rng.choice(len(mass), p=mass / total)
    k = energy_bin(center[line], width[line], rng.random())
    return i, j, k, total * omega[j] / q[i, j]


def direct_band(rows, directions, omega):
    """Full angular quadrature, original primary labels, no spectral grid."""
    result = []
    for n in directions:
        audit = {"band_eV": BAND, "mass_only": True}
        mc_cxr_spectrum(rows, np.array(BAND), **PARAMS, n_hat=n, truncation_audit=audit)
        result.append(float(audit.get("band_mass", 0.0)))  # 0-d device array on GPU
    return np.array(result) * omega


def resonance_study(rows, order):
    directions, omega = sphere(order)
    start = perf_counter()
    exact = np.array([flight_masses(rows, n) for n in directions]).T * omega
    elapsed = perf_counter() - start
    mean = exact.sum()
    print(f"flights={len(exact)} directions={len(omega)} yield={mean:.8g} scan={elapsed:.4g}s")
    if order != 8:
        return
    q = proposal(rows, directions, omega)
    uniform = omega / omega.sum()
    variance = ((exact - exact.sum(axis=1, keepdims=True) * uniform) ** 2 / uniform).sum()
    guided = ((exact - mean * q) ** 2 / q).sum()
    # Fixed budgets chosen after calibration on the same primary. Neither
    # proposal construction nor the timed sampler reads the reference table.
    count = 32 if len(exact) == 4 else 48
    print(
        f"uniform one per flight SD={np.sqrt(variance):.7g} guided one draw SD={np.sqrt(guided):.7g} "
        f"draws={count} relative SE={np.sqrt(guided / count) / mean:.5g}"
    )

    def sample(seed):
        start = perf_counter()
        distribution = proposal(rows, directions, omega)
        setup = perf_counter() - start
        rng = np.random.Generator(np.random.Philox(seed))
        records = [resonance_draw(rows, directions, omega, distribution, rng) for _ in range(count)]
        return setup, sum(r[-1] for r in records if r) / count

    # Check raw collected coefficients against independent per-slot accounting
    # outside the timed region, including the inverse proposal correction.
    rng = np.random.Generator(np.random.Philox(41110))
    for _ in range(16):
        record = resonance_draw(rows, directions, omega, q, rng)
        if record is not None:
            i, j, _, weight = record
            np.testing.assert_allclose(weight * q[i, j], exact[i, j], rtol=1e-10, atol=0)

    for seed in range(41100, 41106):
        start = perf_counter()
        if seed % 2:
            setup, estimate = sample(seed)
            sampled = perf_counter() - start
            start = perf_counter()
            reference = direct_band(rows, directions, omega)
            direct = perf_counter() - start
        else:
            reference = direct_band(rows, directions, omega)
            direct = perf_counter() - start
            start = perf_counter()
            setup, estimate = sample(seed)
            sampled = perf_counter() - start
        np.testing.assert_allclose(exact.sum(axis=0), reference, rtol=1e-10, atol=0)
        print(
            f"{seed} setup={setup:.5g}s total={sampled:.5g}s direct={direct:.5g}s estimate={estimate:.7g}"
        )


if __name__ == "__main__":
    if "--resonance" in sys.argv:
        for count in (4, None):
            data = prefix(count)
            for resolution in (4, 8, 16, 32):
                resonance_study(data, resolution)
    else:
        data = prefix()
        for resolution in (2, 4, 8):
            compare(data, resolution)
