"""Coherence entries and line generators for the planar emission catalog."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..._native_cpu import load_native_cpu
from .density import DensityMatrixSolver


def _gauge(amplitude: Any) -> complex:
    return complex(amplitude) if amplitude != 0 else 1.0 + 0j


_LinePair = tuple[int, int, bool]
_CoherenceEntries = Callable[
    [DensityMatrixSolver, dict[_LinePair, list[int]]], dict[_LinePair, np.ndarray]
]


def _coherence_jump_entries(
    solver: DensityMatrixSolver, blocks_by_pair: dict[_LinePair, list[int]]
) -> dict[_LinePair, np.ndarray]:
    entries = {}
    states = solver.orders.size
    for key, blocks in blocks_by_pair.items():
        upper, lower, _ = key
        matrix = np.zeros((len(blocks), len(blocks)), dtype=complex)
        for column, source in enumerate(blocks):
            rho = np.zeros((solver.n_cells, states, states), dtype=complex)
            rho[source, lower, upper] = 1.0
            inside, _, _ = solver.jump(rho)
            matrix[:, column] = inside[blocks, lower, upper]
        entries[key] = matrix
    return entries


def _ferrite_coherence_entries(
    solver: DensityMatrixSolver, blocks_by_pair: dict[_LinePair, list[int]]
) -> dict[_LinePair, np.ndarray]:
    """Private installed-wheel qualification for one in-memory catalog."""
    if not blocks_by_pair:
        return {}
    native = load_native_cpu(force=True)
    kernel = getattr(native, "quantum_coherence_transfer", None)
    if not callable(kernel):
        raise RuntimeError(
            "Coherence qualification requires a pyrite-ferrite wheel with the kernel."
        )

    ops = solver._operators(restricted=False)
    columns = []
    members = []
    offsets = [0]
    for (upper, lower, _), blocks in blocks_by_pair.items():
        for source in blocks:
            columns.append((source, lower, upper))
            members.extend(blocks)
            offsets.append(len(members))
    flat = kernel(
        np.require(ops.to_grid, requirements=["C", "A"]),
        np.require(ops.from_grid, requirements=["C", "A"]),
        np.asarray(ops.keep, dtype=np.uint8, order="C"),
        np.require(np.fft.ifft(ops.cell_kernel, axis=0), requirements=["C", "A"]),
        solver._scale / float(solver.n_grid) ** 2,
        np.asarray(columns, dtype=np.uintp),
        np.asarray(offsets, dtype=np.uintp),
        np.asarray(members, dtype=np.uintp),
    )
    entries = {}
    start = 0
    for key, blocks in blocks_by_pair.items():
        count = len(blocks)
        stop = start + count**2
        entries[key] = flat[start:stop].reshape(count, count).T
        start = stop
    return entries


def _line_coherence_generators(
    solver: DensityMatrixSolver,
    pairs: list[dict],
    by_pair: dict[_LinePair, list[int]],
    hbar_v: float,
    loss: Callable[[int, int], float],
    coherence_entries: _CoherenceEntries,
) -> dict[_LinePair, np.ndarray]:
    blocks_by_pair = {key: [pairs[j]["block"] for j in indices] for key, indices in by_pair.items()}
    generators = coherence_entries(solver, blocks_by_pair)
    for key, indices in by_pair.items():
        upper, lower, _ = key
        matrix = generators[key]
        amps = np.array([_gauge(pairs[j]["amp"]) for j in indices])
        for col, (j, block) in enumerate(zip(indices, blocks_by_pair[key], strict=True)):
            matrix[col, col] += 1j * pairs[j]["delta"] / hbar_v - 0.5 * (
                loss(block, upper) + loss(block, lower)
            )
            gain = np.conj(amps) @ matrix[:, col] * amps[col] / abs(amps[col]) ** 2
            pairs[j]["hwhm"] = max(-hbar_v * float(gain.real), 0.0)
    return generators
