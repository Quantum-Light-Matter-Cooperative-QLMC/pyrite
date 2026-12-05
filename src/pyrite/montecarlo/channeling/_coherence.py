"""Coherence-transfer generators of the channeling line catalog.

For each line group (one ``(upper, lower)`` transition across the Bloch
blocks that carry it, see :class:`.emission.LineGroup`) the generator is
``K_k'k = <f_k'|J(|f_k><i_k|)|i_k'>`` plus the diagonal detuning and loss
``i Delta_k / (hbar v) - (Gamma_i + Gamma_f)_k / 2``. Under
``PYRITE_KERNEL_BACKEND=rust`` the jump entries come from one native call
(:func:`._native_emission.coherence_entries`); otherwise each column applies
the full jump to a single-entry density.
"""

import numpy as np

from . import _native_emission


def coherence_generators(solver, pairs, by_pair, hbar_v, loss):
    """``{group key: K}`` for every line group of ``by_pair``.

    ``pairs`` are the catalog rows (``block``, ``delta``), ``by_pair`` maps
    each ``(upper, lower, free)`` key to its row indices, ``hbar_v`` is
    ``hbar v`` [eV angstrom] and ``loss(block, state)`` the state's loss rate
    [1/angstrom].

    Validation: cr-line-shape
    """
    size = solver.orders.size
    native = _native_emission.coherence_entries(solver, pairs, by_pair)
    generators = {}
    for key, indices in by_pair.items():
        upper, lower, _ = key
        blocks = [pairs[j]["block"] for j in indices]
        if native is not None:
            matrix = native[key]
        else:
            matrix = np.zeros((len(indices), len(indices)), dtype=complex)
            for col in range(len(indices)):
                rho = np.zeros((solver.n_cells, size, size), dtype=complex)
                rho[blocks[col], lower, upper] = 1.0
                inside, _, _ = solver.jump(rho)
                matrix[:, col] = inside[blocks, lower, upper]
        for col, j in enumerate(indices):
            matrix[col, col] += 1j * pairs[j]["delta"] / hbar_v - 0.5 * (
                loss(blocks[col], upper) + loss(blocks[col], lower)
            )
        generators[key] = matrix
    return generators
