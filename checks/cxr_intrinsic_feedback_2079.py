"""Research decision for #2079. Locality and energy budget of intrinsic PXR/CBS.

Run with pixi run --locked python -m checks.cxr_intrinsic_feedback_2079.
No photon is sampled and no electron energy is debited. Needs the released
BremsLib, SBETHE and EPDL tables. The derivation is in
docs/research/physics/cxr-intrinsic-event-feedback.md.

Validation: cxr-internal-source-coarse-graining, cxr-intrinsic-event-feedback
"""

import numpy as np

from checks import cxr_flight_sampling_411 as flight
from pyrite.materials.crystal import (
    HBARC_EV_ANG,
    beta_from_Ee,
    chi_g,
    kinematic_validity,
    reciprocal_g_vector,
)
from pyrite.montecarlo.spectrum import mc_cxr_spectrum

PARAMS = flight.PARAMS
# The scorer takes absorption from the composition only. Vanishing densities
# give the intrinsic (mu -> 0) line yield with unchanged couplings.
INTRINSIC = dict(PARAMS, composition=[(e, n * 1e-12) for e, n in PARAMS["composition"]])
STEP = 10.0  # eV, bin-mean quadrature, so each bin holds its exact line mass
WIDE = np.arange(50.0 + STEP / 2, 20000.0, STEP)
BAND = (WIDE > 250) & (WIDE < 1500)
SEEDS = range(421, 429)


def retarded_number(time, amplitude, doppler):
    """Photon number integral of ``|a|^2`` over all frequencies, per ``2 pi``.

    ``a(w) = int A(t) exp(i w s(t)) dt`` with ``ds/dt = doppler > 0``. Parseval
    in the retarded phase time ``s`` gives ``int |A|^2 / doppler dt`` with no
    reference to flight boundaries or to the phase of ``A``.

    Validation: cxr-internal-source-coarse-graining
    """
    return np.sum(np.abs(amplitude) ** 2 / doppler * time)


def spectrum_of(time, amplitude, doppler, omega):
    """Brute-force ``|a(w)|^2`` of piecewise-constant rows, exact within a row.

    Validation: cxr-internal-source-coarse-graining
    """
    s = np.concatenate([[0.0], np.cumsum(doppler * time)])
    half = np.diff(s) / 2
    centre = s[:-1] + half
    rows = amplitude / doppler * 2 * half * np.sinc(np.outer(omega, half) / np.pi)
    return np.abs(np.sum(rows * np.exp(1j * np.outer(omega, centre)), axis=1)) ** 2


def energy_ledger(incident, collision, radiative, share, escaped, absorbed):
    """Balance of one history with a combined CXR channel replacing its CBS share.

    ``radiative`` is the full tabulated bremsstrahlung loss and ``share`` the
    orientation-mean lattice-coherent (CBS) part already inside it. The CXR
    photon energy is ``escaped + absorbed``. Absorption moves energy from the
    radiated to the deposited term and never returns it to the electron.
    Debiting CXR without removing ``share`` lowers the residual by ``share``.

    Validation: cxr-intrinsic-event-feedback
    """
    if not 0 <= share <= radiative:
        raise ValueError("the lattice-coherent share must lie inside the radiative loss")
    kept = radiative - share
    return dict(
        residual=incident - collision - kept - escaped - absorbed,
        deposited=collision + absorbed,
        radiated=kept + escaped,
    )


def components(rows, direction, params):
    """Photons per sr per bin for (total, PXR only, CBS only)."""
    parts = mc_cxr_spectrum(
        rows,
        WIDE,
        **params,
        n_hat=direction,
        line_quadrature="bin-mean",
        node_support_cutoff=None,
        components=True,
    )
    return STEP * np.asarray(parts)


def budget(rows, params, order):
    """Sphere-integrated (total, PXR, CBS) photons per wide energy bin."""
    directions, omega = flight.sphere(order)
    return sum(w * components(rows, n, params) for n, w in zip(directions, omega, strict=True))


def lengths(populations):
    print("\nlengths, angstrom")
    length = np.concatenate([r["L_ang"] for r in populations])
    spacing = 2 * np.pi / reciprocal_g_vector((0, 0, 2), _lattice())[1]
    periods = np.concatenate([r["L_ang"] * np.abs(r["v_hat"][:, 2]) / spacing for r in populations])
    print(f"flights {length.size} mean {length.mean():.1f} median {np.median(length):.1f}")
    print(f"path weighted mean {length @ length / length.sum():.1f} d002 {spacing:.4f}")
    for limit in (3, 10, 30):
        share = length[periods < limit].sum() / length.sum()
        print(f"path fraction in flights under {limit} periods {share:.4f}")
    # Relative sinc^2 FWHM is 0.886 / periods at any emission angle.
    print(
        f"path weighted mean 1/periods {length @ (1 / np.maximum(periods, 1)) / length.sum():.4f}"
    )


def _lattice():
    from pyrite.materials.crystal import CRYSTALS

    return CRYSTALS[PARAMS["crystal"]]["lattice"]


def photon_lengths(direction, beam):
    from pyrite.materials.photon_cross_sections import photon_cross_sections_ang2

    print("\nphoton response at the (00l) resonances, 20 keV entrance direction, 119 deg")
    beta = float(beta_from_Ee(20e3))
    for order in (2, 4, 6, 8):
        best = None
        for sign in (-1, 1):
            g = np.asarray(reciprocal_g_vector((0, 0, sign * order), _lattice())[0])
            energy = HBARC_EV_ANG * beta * (beam @ g) / (1 - beta * beam @ direction)
            if energy > 0:
                best = energy, g, (0, 0, sign * order)
        energy, g, hkl = best
        rates = dict.fromkeys(("photoelectric", "coherent", "incoherent"), 0.0)
        for element, n in PARAMS["composition"]:
            sigma = photon_cross_sections_ang2(element, np.array([energy]))
            for name in rates:
                rates[name] += n * float(sigma[name][0])
        total = sum(rates.values())
        k = energy / HBARC_EV_ANG
        chi = abs(complex(np.ravel(chi_g(PARAMS["crystal"], hkl, energy, use_henke=True))[0]))
        screen = kinematic_validity(energy, chi, g @ g + 2 * k * (direction @ g), 9210.0, 1 / total)
        formation = beta / (k * (1 - beta * beam @ direction))
        print(
            f"{hkl} E {energy:.1f} eV formation {formation:.3f} absorption {1 / total:.0f} "
            f"Rayleigh {1 / rates['coherent']:.3g} Compton {1 / rates['incoherent']:.3g} "
            f"extinction {screen['extinction_length_ang']:.3g} dyn {screen['dyn']:.2e}"
        )


def locality(rows, direction):
    print("\nsplitting the first flight into M independent rows, production scorer")
    one = flight.select(rows, slice(1))
    for m in (1, 2, 4, 8):
        frac = (np.arange(m) + 0.5) / m - 0.5
        split = dict(one)
        for key, value in one.items():
            if isinstance(value, np.ndarray) and value.shape[:1] == (1,):
                split[key] = np.repeat(value, m, axis=0)
        split["L_ang"] = one["L_ang"].repeat(m) / m
        split["r_mid"] = one["r_mid"] + np.outer(frac * one["L_ang"][0], one["v_hat"][0])
        split["flight_id"] = np.arange(m)
        total = components(split, direction, INTRINSIC)[0]
        fine = mc_cxr_spectrum(
            split, flight.ENERGY, **INTRINSIC, n_hat=direction, node_support_cutoff=None
        )
        print(f"M {m} number {total.sum():.6e} in-band peak {fine.max():.6e}")


def rates(energy_keV):
    """Collision, soft and hard radiative stopping in eV per angstrom."""
    from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
    from pyrite.montecarlo.transport.stopping import (
        prepare_sbethe_stopping_table,
        sbethe_stopping_keV_per_ang,
    )
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
    from pyrite.xsgen.sbethe.catalog import resolve_catalog_table

    tables = load_bremsstrahlung_tables([e for e, _ in PARAMS["composition"]])
    stopping = prepare_sbethe_stopping_table(resolve_catalog_table("hbn").arrays())
    collision = -1e3 * float(sbethe_stopping_keV_per_ang(*stopping, energy_keV))
    soft = hard = number = 0.0
    for element, n in PARAMS["composition"]:
        part = build_radiative_partition(tables[element], energy_keV * 1e3, 1000.0)
        soft += n * 1e16 * part.soft_stopping_cs_eV_cm2
        hard += n * 1e16 * part.hard_stopping_cs_eV_cm2
        number += n * 1e16 * part.hard_rate_cs_cm2
    return collision, soft, hard, number


def standard_error(values):
    return values.std(ddof=1) / np.sqrt(values.size)


def history_budget(populations, order):
    print(f"\nper-primary (00l) budget, {len(populations)} primaries, order {order}")
    for label, params in (("intrinsic", INTRINSIC), ("escaped", PARAMS)):
        parts = np.array([budget(r, params, order) for r in populations])
        photons, energy = parts.sum(axis=2), parts @ WIDE
        for name, i in (("total", 0), ("PXR", 1), ("CBS", 2)):
            print(
                f"{label} {name} photons {photons[:, i].mean():.4e} +- {standard_error(photons[:, i]):.1e} "
                f"(in band {parts[:, i][:, BAND].sum(axis=1).mean():.4e}) "
                f"energy {energy[:, i].mean():.4e} +- {standard_error(energy[:, i]):.1e} eV "
                f"(in band {(parts[:, i][:, BAND] @ WIDE[BAND]).mean():.4e})"
            )


def transport_losses(populations):
    """Stored collision loss and tabulated radiative loss of the same frozen rows."""
    grid = np.linspace(5, 20, 16)
    table = np.array([rates(e) for e in grid]).T
    result = []
    for r in populations:
        energy = np.maximum(r["E_repr_keV"], 5.0)
        losses = [r["L_ang"] @ np.interp(energy, grid, row) for row in table]
        # Uncoupled rows debit collision loss only, so the drop is exact.
        losses[0] = 1e3 * np.sum(r["E_start_keV"] - r["E_end_keV"])
        result.append(losses)
    return np.mean(result, axis=0)


def orientation_rate(rows, g_max, order):
    """All reflections up to ``g_max`` without thermal damping, one 20 keV row."""
    from pyrite.materials.crystal import structure_factor

    basis = np.array([reciprocal_g_vector(h, _lattice())[0] for h in np.eye(3, dtype=int)])
    top = np.ceil(g_max / np.linalg.norm(basis, axis=1) * 1.2).astype(int) + 1
    hkl = np.stack(np.meshgrid(*(np.arange(-t, t + 1) for t in top), indexing="ij"), -1)
    hkl = hkl.reshape(-1, 3)
    size = np.linalg.norm(hkl @ basis, axis=1)
    keep = [tuple(int(i) for i in h) for h in hkl[(size > 0) & (size <= g_max)]]
    keep = [
        h
        for h in keep
        if abs(complex(np.ravel(structure_factor(PARAMS["crystal"], h, 5000.0))[0])) > 1e-6
    ]
    params = dict(INTRINSIC, hkl_list=keep, B_ang2=0.0)
    one = flight.select(rows, slice(1))
    return len(keep), budget(one, params, order) @ WIDE / one["L_ang"][0]


def main():
    populations = [flight.prefix(None, seed=s) for s in SEEDS]
    first = populations[0]
    beam = first["v_hat"][0]
    axis = np.array([np.sin(np.deg2rad(119)), 0, np.cos(np.deg2rad(119))])
    from pyrite.montecarlo.geometry import sample_to_lab_R

    direction = axis @ sample_to_lab_R(*np.deg2rad([17, 130]))
    lengths(populations)
    photon_lengths(direction, beam)
    locality(first, direction)
    print("\nstopping, eV per angstrom: collision, soft (<1 keV), hard, hard events per angstrom")
    for e in (20, 10, 5):
        print(e, *(f"{x:.4e}" for x in rates(e)))
    for order in (4, 6):
        history_budget(populations, order)
    collision, soft, hard, number = transport_losses(populations)
    print(
        f"same rows: collision {collision:.1f} eV soft {soft:.4f} eV hard {hard:.4f} eV "
        f"hard photons {number:.3e}"
    )
    print("\nundamped all-reflection loss at 20 keV, eV per angstrom (total, PXR, CBS)")
    for g_max in (4.0, 8.0, 12.0):
        count, loss = orientation_rate(first, g_max, 4)
        print(g_max, count, *(f"{x:.4e}" for x in loss))


if __name__ == "__main__":
    main()
