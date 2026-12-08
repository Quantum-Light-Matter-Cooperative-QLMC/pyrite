"""Numba kernel: fused per-history transition-radiation field sums on the host (#1881).

The NumPy route of
:func:`~pyrite.montecarlo.spectrum.transition_radiation_crossings.history_field_sums`
materializes ``(pairs, crossings, 4)`` complex own fields, phases and
contracted amplitudes in chunks. This kernel is the host twin of the CUDA
kernel in :mod:`.transition_radiation_jit_kernel`: it evaluates each crossing
amplitude in registers, sums the charge-weighted transverse amplitudes of a
history, projects ``E_z`` once per history and adds ``|S_e|^2`` and ``S_e``.
Nothing is allocated per crossing.

Threads own energy/direction pairs (``prange``); one pair walks its histories
and their crossings sequentially in record order. Every output therefore has a
fixed summation order and is bit-identical for any Numba thread count. The
arithmetic is the complex128 expression of
:func:`~pyrite.montecarlo.spectrum.transition_radiation.interface_transition_radiation_amplitude`
without fast-math, so it agrees with that NumPy reference to rounding.

Validation: tr-crossing-superposition, tr-coherent-bunch
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ...materials.crystal import HBARC_EV_ANG
from .transition_radiation_jit_kernel import _COUPLING

__all__ = ["history_sums"]


@njit(parallel=True, cache=True)
def _history_sums(  # pragma: no cover - numba
    omega, k_perp, eps, response, lam_top, velocity, time, position, charge, face, bounds,
    coupling, hbarc, sum_field, power, field,
):  # fmt: skip
    """Per pair ``b``: ``power[b] = sum_e |S_e|^2`` and ``field[b] = sum_e S_e``."""
    n_hist = bounds.size - 1
    for b in prange(omega.size):
        w = omega[b]
        kx = k_perp[b, 0]
        ky = k_perp[b, 1]
        total = 0.0
        f0 = 0j
        f1 = 0j
        f2 = 0j
        for h in range(n_hist):
            s0 = 0j
            s1 = 0j
            for c in range(bounds[h], bounds[h + 1]):
                vx = velocity[c, 0]
                vy = velocity[c, 1]
                vz = velocity[c, 2]
                q = (w - (kx * vx + ky * vy)) / vz
                k2 = kx * kx + ky * ky + q * q
                i = face[c]
                src0 = 0j
                src1 = 0j
                src2 = 0j
                src3 = 0j
                for side in range(2):
                    # -(P_{i+1} - P_i): the medium above the face, then the one below.
                    sign = -1.0 if side == 0 else 1.0
                    e = eps[i + 1 - side, b]
                    phi = coupling / (abs(vz) * e * (k2 - e * (w * w)))
                    ie = 1j * phi
                    ih = 1j * (e * phi)
                    src0 += sign * (ie * (e * w * vx - kx))
                    src1 += sign * (ie * (e * w * vy - ky))
                    src2 += sign * (ih * (ky * vz - q * vy))
                    src3 += sign * (ih * (q * vx - kx * vz))
                arg = (w * time[c] - (kx * position[c, 0] + ky * position[c, 1])) / hbarc
                phase = complex(math.cos(arg), math.sin(arg))
                src0 *= phase
                src1 *= phase
                src2 *= phase
                src3 *= phase
                et0 = (
                    response[b, i, 0, 0] * src0
                    + response[b, i, 1, 0] * src1
                    + response[b, i, 2, 0] * src2
                    + response[b, i, 3, 0] * src3
                )
                et1 = (
                    response[b, i, 0, 1] * src0
                    + response[b, i, 1, 1] * src1
                    + response[b, i, 2, 1] * src2
                    + response[b, i, 3, 1] * src3
                )
                qc = charge[c]
                s0 += qc * et0
                s1 += qc * et1
            s2 = -(kx * s0 + ky * s1) / lam_top[b]
            total += (
                s0.real * s0.real + s0.imag * s0.imag
                + s1.real * s1.real + s1.imag * s1.imag
                + s2.real * s2.real + s2.imag * s2.imag
            )  # fmt: skip
            if sum_field:
                f0 += s0
                f1 += s1
                f2 += s2
        power[b] = total
        field[b, 0] = f0
        field[b, 1] = f1
        field[b, 2] = f2


def history_sums(stack, velocity, time_ang, position_ang, face, charge, bounds, *, sum_field):
    """``(sum_e |S_e|^2, sum_e S_e)`` per energy/direction pair, on the host.

    ``stack`` is a NumPy :class:`~pyrite.montecarlo.spectrum.transition_radiation.InterfaceResponse`;
    the ``K`` crossings (emitting face on top, charge applied here) are sorted
    by history, history ``h`` being ``bounds[h]:bounds[h + 1]``. Returns
    ``(B,)`` power and ``(B, 3)`` complex field in the frame of ``stack``.
    The field is zero when ``sum_field`` is false.

    Validation: tr-crossing-superposition, tr-coherent-bunch
    """
    pairs = int(stack.omega.size)
    power = np.empty(pairs)
    field = np.empty((pairs, 3), dtype=complex)

    _history_sums(
        np.ascontiguousarray(stack.omega, dtype=float),
        np.ascontiguousarray(stack.k_perp, dtype=float),
        np.ascontiguousarray(stack.eps, dtype=complex),
        np.ascontiguousarray(stack.response, dtype=complex),
        np.ascontiguousarray(stack.lam_top, dtype=complex),
        np.ascontiguousarray(velocity, dtype=float),
        np.ascontiguousarray(time_ang, dtype=float),
        np.ascontiguousarray(position_ang[:, :2], dtype=float),
        np.ascontiguousarray(charge, dtype=float),
        np.ascontiguousarray(face, dtype=np.int64),
        np.ascontiguousarray(bounds, dtype=np.int64),
        _COUPLING,
        HBARC_EV_ANG,
        sum_field,
        power,
        field,
    )
    return power, field
