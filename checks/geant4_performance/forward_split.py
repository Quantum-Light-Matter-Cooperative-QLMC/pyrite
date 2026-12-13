"""Cone importance sampling of discrete BremsLib hard-photon events.

For one sampled event at an energy and origin, draw directions uniformly
in solid angle in the cone. The source integrand is Omega * DDCS / integral
DDCS dOmega. The escape integrand also includes exp(-sum_i mu_i * L_i).
The analog sampler uses the same linear-in-polar-angle DDCS cells. Origin
and ray lengths are in Angstrom and EPDL macroscopic rates are in inverse
Angstrom. In vacuum source and escape weights agree. An isotropic source
then has the exact cone fraction for every draw.

Validation: bremslib-angular-model, photon-channel-first-interaction
"""

import numpy as np

from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_table
from pyrite.montecarlo.transport.hard_radiative import _bremslib_angular_grid
from pyrite.montecarlo.transport.lineage import daughter_keys, keyed_uniforms
from pyrite.montecarlo.transport.photon_navigation import _coefficients, ray_layer_intervals

_SPLIT = 0x9B79123C358A2EE3
_EVENT_CHUNK = 256


def _cone_directions(draws, minimum):
    cos = minimum + (1.0 - minimum) * draws[..., 0]
    phi = 2.0 * np.pi * draws[..., 1]
    sin = np.sqrt((1.0 - cos) * (1.0 + cos))
    return np.stack((sin * np.cos(phi), sin * np.sin(phi), cos), axis=-1)


def _cone_weights(rays, electron_direction, minimum, grid, ddcs, mass):
    cosine = np.einsum("nkj,nj->nk", rays, electron_direction)
    theta = np.arccos(np.clip(cosine, -1.0, 1.0))
    index = np.clip(np.searchsorted(grid, theta, side="right") - 1, 0, grid.size - 2)
    fraction = (theta - grid[index]) / (grid[index + 1] - grid[index])
    left = np.take_along_axis(ddcs, index, axis=1)
    right = np.take_along_axis(ddcs, index + 1, axis=1)
    density = np.where(
        (theta >= grid[0]) & (theta <= grid[-1]), left + fraction * (right - left), 0.0
    )
    return (2.0 * np.pi * (1.0 - minimum)) * density / mass[:, None]


def _survival(origins, rays, layers, width, rates):
    draws = rays.shape[1]
    starts, ends = ray_layer_intervals(
        np.repeat(origins, draws, axis=0),
        rays.reshape(-1, 3),
        layers,
        width_ang=width,
        height_ang=width,
    )
    lengths = (ends - starts).reshape(len(origins), draws, len(layers))
    return np.exp(-np.einsum("nki,ni->nk", lengths, rates))


class ConeSplit:
    """One source and escape weight per sampled event, for each requested cone."""

    def __init__(self, tables, layers, width, cosines, draws):
        self.tables = {
            t.atomic_number: stage_bremslib_table(t, array_module=np) for t in tables.values()
        }
        self.layers = layers
        self.width = width
        self.cosines = cosines
        self.draws = draws

    def weights(self, events, keys):
        energy = events["hard_radiative_k_eV"]
        incident = events["E_end_keV"] * 1e3
        incoming = events["v_hat"]
        origins = events["r_mid"] + 0.5 * events["L_ang"][:, None] * incoming
        element = events["hard_radiative_Z"]
        rates = np.stack(
            [_coefficients(layer[2], energy).sum(axis=1) for layer in self.layers], axis=1
        )
        output = {angle: np.empty((2, energy.size)) for angle in self.cosines}
        for z in np.unique(element):
            staged = self.tables[int(z)]
            grid = np.asarray(staged.table.theta_rad)
            rows = np.flatnonzero(element == z)
            for start in range(0, rows.size, _EVENT_CHUNK):
                select = rows[start : start + _EVENT_CHUNK]
                ddcs, cells = _bremslib_angular_grid(staged, incident[select], energy[select], grid)
                mass = np.cumsum(cells, axis=1)[:, -1]
                if np.any(~np.isfinite(mass) | (mass <= 0.0)):
                    raise ValueError("BremsLib DDCS has no positive angular integral")
                draws = keyed_uniforms(daughter_keys(keys[select], _SPLIT, 0), 2 * self.draws)
                draws = draws.reshape(select.size, self.draws, 2)
                for angle, minimum in self.cosines.items():
                    rays = _cone_directions(draws, minimum)
                    weights = _cone_weights(rays, incoming[select], minimum, grid, ddcs, mass)
                    survival = _survival(
                        origins[select], rays, self.layers, self.width, rates[select]
                    )
                    output[angle][0, select] = weights.mean(axis=1)
                    output[angle][1, select] = (weights * survival).mean(axis=1)
        return output
