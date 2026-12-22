"""Rocking-integrated symmetric Bragg diagnostics for real photons (#1344)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...materials.strain import QuasiStaticDistribution


@dataclass(frozen=True)
class BraggSlab:
    """Symmetric sigma reflection scales (Authier, two-beam diffraction).

    Extinction depth is sin(theta)/(k |chi_h|), full Darwin width is
    2 |chi_h|/sin(2 theta). Project the intensity absorption length onto
    the normal with sin(theta). Positive infinity means no absorption.

    Validation: dtr-dbr-extinction-relief
    """

    thickness_um: float
    extinction_um: float
    darwin_width_rad: float
    absorption_normal_um: float

    def __post_init__(self):
        scales = (self.thickness_um, self.extinction_um, self.darwin_width_rad)
        if not all(np.isfinite(x) and x > 0 for x in scales) or not self.absorption_normal_um > 0:
            raise ValueError("positive slab lengths and full Darwin width required")


def _area(slab, tilt_rad, weights, resolution):
    """Reciprocal intensity integrated in half Darwin widths.

    Takagi–Taupin (arXiv:0802.3722, eqs. 1a,b), symmetric Bragg,
    conjugate coupling. Zero sweep gives the constant matrix exponential.
    Start at the back with no incoming diffracted wave. Normalize each
    step by its new forward amplitude to avoid growing-mode overflow.

    Validation: dtr-dbr-extinction-relief
    """
    length = slab.thickness_um / (2 * slab.extinction_um)
    loss = slab.extinction_um / slab.absorption_normal_um
    half_span = abs(tilt_rad) / slab.darwin_width_rad
    # Resolve thickness fringes and the Darwin plateau, retaining both tails.
    bound = half_span + 64 * max(1, 1 / length, loss) * resolution
    count = int(np.ceil(bound * max(12, 6 * length) * resolution))
    bins = 1 if weights is None else len(weights)
    per_bin = int(
        np.ceil(
            max(12 * length, 12 * length * loss, 2 * np.sqrt(length * half_span))
            * resolution
            / bins
        )
    )
    steps = bins * per_bin
    if count > 100_000 or steps * count > 50_000_000:
        raise ValueError("slab or rotation requires excessive quadrature")
    y = np.linspace(-bound, bound, 2 * count + 1)
    h = length / steps
    r = np.zeros_like(y, complex)
    accumulated = np.zeros_like(y)
    for j in reversed(range(steps)):
        d = y - half_span * ((2 * j + 1) / steps - 1) + 1j * loss
        q = np.sqrt(1 - d * d)
        c = np.cosh(h * q)
        s = h * np.sinc(1j * h * q / np.pi)
        forward = c - 1j * s * (d + r)
        previous = r
        r = (c * r + 1j * s * (1 + d * r)) / forward
        if weights is not None:
            mass = weights[j // per_bin] / per_bin
            accumulated = (accumulated + 0.5 * mass * abs(previous) ** 2) / abs(
                forward
            ) ** 2 + 0.5 * mass * abs(r) ** 2
    return float(np.trapezoid(abs(r) ** 2 if weights is None else accumulated, y))


def integrated_gain(
    slab: BraggSlab,
    tilt: QuasiStaticDistribution | None,
    *,
    depth_weights=None,
    nodes=8,
    resolution=1,
) -> float:
    """Average full rocking area relative to the same perfect slab.

    Takagi–Taupin eqs. (1) of arXiv:0802.3722. Frozen tilt draws are
    face-to-face changes [rad]. Reversing the sweep mirrors detuning.
    Zero gradient returns unity. Depth masses start at the detector face.

    Validation: dtr-dbr-extinction-relief
    """
    weights = None
    if depth_weights is not None:
        w = np.asarray(depth_weights, float)
        if w.ndim != 1 or not np.isfinite(w.sum()) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("expected nonnegative depth masses with positive total")
        weights = w / w.sum()
    if tilt is None or (tilt.offset == 0 and tilt.amplitude == 0):
        return 1.0
    if not np.isfinite(resolution) or resolution < 1:
        raise ValueError("resolution must be at least one")
    angles, probabilities = tilt.nodes(nodes, even=tilt.offset == 0)
    perfect = _area(slab, 0.0, weights, resolution)
    areas = [_area(slab, a, weights, resolution) for a in angles]
    return float(probabilities @ areas / perfect)
