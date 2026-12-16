"""CPU Snell root for distinct affine material paths."""

import numpy as np

from ....materials.crystal import HBARC_EV_ANG, composition_refractive_decrement
from ._kernels import _RESONANCE_ROOT_RTOL, _interp1


def mixed_root(st, gradients, velocity, vacuum, numerator):
    """Return recoil denominator, dimensionless wavevector shift and critical bound.

    Differentiate the layered phase at fixed photon energy (eV). For each
    composition the first three columns are its signed length derivative H,
    the fourth bounds both |H|² and the individual squared face slopes.
    The sum of absolute bounds covers a shared face even for opposite
    decrement signs. A lone exit recovers the scalar Snell test.
    Validation: xray-in-medium-resonance, xray-layered-escape-phase, line-recoil-in-medium-root
    """
    emitter = int(st.segments["layer"][0])
    volumes = st.request.layers._volumes
    # Diagnostics evaluate multiple reflections per row, scoring evaluates one.
    if numerator.ndim == 2:
        gradients = gradients[:, None]
        velocity = velocity[:, None]
    denom = vacuum
    for _ in range(3):
        energy = HBARC_EV_ANG * (numerator / denom)
        shift = np.zeros((*energy.shape, 3), dtype=energy.dtype)
        risk = np.zeros_like(energy)
        for j, volume in enumerate(volumes):
            bound = gradients[..., j, 3]
            if j == emitter:
                delta = _interp1(energy, st.E_tab_g, st.delta_tab_g)
            elif not np.any(bound):
                continue
            else:
                delta = composition_refractive_decrement(
                    volume.bounds.composition, energy, st.request.use_henke
                )
                delta = np.where(bound > 0, delta, 0)
            shift += delta[..., None] * gradients[..., j, :3]
            risk += 2 * np.abs(delta) * bound
        previous = denom
        denom = vacuum - np.sum(velocity * shift, axis=-1)
    settled = np.abs(denom - previous) <= _RESONANCE_ROOT_RTOL * np.abs(denom)
    return np.where(settled & (risk < 1), denom, np.nan), shift, risk
