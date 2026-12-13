"""Compare kinematic line reductions on identical fixed-energy Si paths (#440)."""

import json

import numpy as np

from pyrite._backend import BACKEND, REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.transport import beta_from_keV
from pyrite.montecarlo.transport.core_geometry import _rotate_direction_scalar
from pyrite.montecarlo.transport.scattering import _sample_cos_theta_elsepa, pack_elsepa_tables
from pyrite.xsgen.elsepa.high_energy import high_energy_panels

ENERGY_EV = 1e9
THICKNESS_ANG = 5e4
DENSITY_CM3 = 2.329 * 6.02214076e23 / 28.085
HISTORIES = 64
SEED = 440


def elastic_paths():
    """Generate fixed-energy elastic-only paths with the existing ELSEPA sampler."""
    panels = high_energy_panels(14, [3e8, ENERGY_EV])
    log_energy, log_rate, cdf, pdf, mu, guide = pack_elsepa_tables([[panels]], [[DENSITY_CM3]])[3:]
    mean_free_path = 1e8 / np.exp(log_rate[-1])
    kinetic_keV = ENERGY_EV / 1e3
    beta = float(beta_from_keV(kinetic_keV))
    rng = np.random.default_rng(SEED)
    rows = []
    for electron in range(HISTORIES):
        position = np.zeros(3)
        direction = np.array([0.0, 0.0, 1.0])
        distance = 0.0
        for _ in range(500):
            plane = THICKNESS_ANG if direction[2] > 0 else 0.0
            boundary = (plane - position[2]) / direction[2] if direction[2] else np.inf
            step = min(rng.exponential(mean_free_path), boundary)
            rows.append(
                (electron, step, distance / beta, *direction, *(position + step * direction / 2))
            )
            position += step * direction
            distance += step
            if step == boundary:
                break
            cosine = _sample_cos_theta_elsepa(
                kinetic_keV, rng.random(), log_energy, cdf, pdf, mu, guide, 0, len(log_energy)
            )
            direction = np.asarray(
                _rotate_direction_scalar(*direction, cosine, 2 * np.pi * rng.random())
            )
        else:
            raise RuntimeError("coherence pilot exceeded its flight budget")
    return np.asarray(rows)


def spectrum(rows, grid, *, coherent):
    """Keep inter-flight cross terms for a single electron in the coherent arm."""
    electron_id, lengths, ages = rows[:, :3].T
    segments = dict(
        elec_id=electron_id.astype(int) - int(electron_id.min()),
        L_ang=lengths,
        t_ang=ages,
        v_hat=rows[:, 3:6],
        r_mid=rows[:, 6:9],
        E_keV=np.full(len(rows), ENERGY_EV / 1e3),
        t0_ang=np.zeros(len(rows)),
        layer=np.zeros(len(rows), dtype=int),
        Ne=np.unique(electron_id).size,
        thickness_ang=THICKNESS_ANG,
        n_backscattered=0,
        n_missed=0,
    )
    return BACKEND.to_cpu(
        mc_cxr_spectrum(
            segments,
            grid,
            crystal="silicon",
            hkl_list=[(1, 1, 1)],
            B_ang2=0.45,
            n_hat=np.array([0.6, 0.0, -0.8]),
            absorber_element="Si",
            beam_uvw=(2, 3, 9),
            coherent=coherent,
            physical_electrons=1 if coherent else None,
            node_support_cutoff=None,
        )
    )


def main():
    rows = elastic_paths()
    centre_eV = 1832.0
    results = []
    for spacing_eV in (0.04, 0.02, 0.005):
        grid = centre_eV + np.linspace(-16, 16, round(32 / spacing_eV) + 1)
        for first, last in ((0, HISTORIES), (0, HISTORIES // 2), (HISTORIES // 2, HISTORIES)):
            paths = rows[(rows[:, 0] >= first) & (rows[:, 0] < last)]
            incoherent = spectrum(paths, grid, coherent=False)
            coherent = spectrum(paths, grid, coherent=True)
            results.append(
                dict(
                    histories=[first, last],
                    spacing_eV=spacing_eV,
                    peak_ratio=float(coherent.max() / incoherent.max()),
                    band_ratio=float(np.trapezoid(coherent, grid) / np.trapezoid(incoherent, grid)),
                    incoherent_peak_eV=float(grid[incoherent.argmax()]),
                    coherent_peak_eV=float(grid[coherent.argmax()]),
                )
            )
    report = dict(
        backend=BACKEND.name,
        dtype=np.dtype(REAL).name,
        flights=len(rows),
        seed=SEED,
        results=results,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
