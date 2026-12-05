"""Native coherence-transfer kernel: bounded parity against the reference loop.

`pyrite._native.quantum_coherence_transfer` computes, in one call, the
generator entries that `emission_lines` step 2 reads from
`DensityMatrixSolver.jump(rho)` with a single-entry `rho[b, lower, upper] = 1`:
with one source block the jump's FFT/kernel/iFFT round trip along the cell
axis reduces to the cyclic convolution with `Kc = ifft(cell_kernel, axis=0)`,
so each entry is one bilinear form of size `n_grid**2` instead of a full jump.

This family has BOUNDED parity, not bit-exact parity: the reference computes
the round trip in Fourier space, the kernel evaluates the equivalent cyclic
convolution directly, so the two agree only to rounding. The bound used here
is `RTOL` relative to the largest compared entry; the observed worst error on
this solver is about 5e-16, three orders below the bound.
"""

from unittest.mock import Mock

import numpy as np
import pytest

import pyrite.montecarlo.channeling.emission as emission_module
from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission_lines,
    tds_kernel,
)

ENERGY_EV = 17e6
GRID = {"n_cells": 4, "max_order": 8}
#: Parity bound of the quantum-channeling family, relative to the largest
#: compared entry: the FFT round trip of the reference and the direct cyclic
#: convolution of the kernel differ by rounding only. The observed worst
#: error is ~5e-16; the bound leaves three orders of headroom for larger grids.
RTOL = 1e-12


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


@pytest.fixture(scope="module")
def si110():
    return planar_profile("silicon", (1, 1, 0), 293.15)


@pytest.fixture(scope="module")
def kernel(si110):
    return tds_kernel(si110, ENERGY_EV, **GRID) + electronic_kernel(si110, ENERGY_EV, **GRID)


@pytest.fixture(scope="module")
def solver(si110, kernel):
    return DensityMatrixSolver(si110, ENERGY_EV, kernel, margin_eV=5.0)


def _reference_matrices(solver, blocks, groups):
    """Reference loop: one full `solver.jump` per source block, per group.

    ``groups`` is a list of ``(upper, lower)`` state pairs; every group has
    one column per block (source block = column index) and every block as a
    member, so wrap-around ``(r' - b) mod n_cells`` is covered. Returns one
    ``(n_members, n_columns)`` matrix per group, exactly the orientation
    `emission_lines` fills (`matrix[:, col]`).
    """
    size = solver.orders.size
    matrices = []
    for upper, lower in groups:
        columns = []
        for block in blocks:
            rho = np.zeros((solver.n_cells, size, size), dtype=complex)
            rho[block, lower, upper] = 1.0
            inside, _, _ = solver.jump(rho)
            columns.append(inside[blocks, lower, upper])
        matrices.append(np.array(columns).T)
    return matrices


def _request_arrays(groups, blocks):
    """Flat arrays for `groups` (list of (upper, lower)), one column per block."""
    counts = np.full(len(groups), len(blocks), dtype=np.int64)
    col_lower = np.repeat([lower for _, lower in groups], counts)
    col_upper = np.repeat([upper for upper, _ in groups], counts)
    col_block = np.tile(np.array(blocks, dtype=np.int64), len(groups))
    member_blocks = np.tile(np.array(blocks, dtype=np.int64), int(counts.sum()))
    member_offsets = np.arange(len(groups) * len(blocks) + 1, dtype=np.int64) * len(blocks)
    return (
        col_lower.astype(np.int64),
        col_upper.astype(np.int64),
        col_block,
        member_offsets,
        member_blocks,
    )


def _native_call(solver, groups, blocks, threads=1):
    """One native call; every block is a member of every column."""
    ops = solver._operators(restricted=False)
    return _native.quantum_coherence_transfer(
        np.ascontiguousarray(ops.to_grid),
        np.ascontiguousarray(ops.from_grid),
        np.ascontiguousarray(ops.keep),
        np.ascontiguousarray(np.fft.ifft(ops.cell_kernel, axis=0)),
        solver._scale / float(solver.n_grid) ** 2,
        *_request_arrays(groups, blocks),
        threads=threads,
    )


def _scatter(flat, n_groups, n_members):
    """Scatter the flat (column, member) entries into per-group matrices."""
    matrices = []
    pos = 0
    for _ in range(n_groups):
        matrices.append(flat[pos : pos + n_members * n_members].reshape(n_members, n_members).T)
        pos += n_members * n_members
    return matrices


def test_generator_entries_bounded_parity(solver):
    ops = solver._operators(restricted=False)
    blocks = list(range(solver.n_cells))
    size = solver.orders.size
    # State pairs spanning masked (keep false) entries: with margin_eV = 5 the
    # top states sit above the cutoff in every block, and states near the
    # cutoff are masked in only some blocks.
    groups = [(1, 0), (0, 2), (3, 1), (0, size - 1), (size - 1, size - 2), (2, 4)]
    assert not ops.keep.all() and ops.keep.any()
    reference = _reference_matrices(solver, blocks, groups)
    assert any((matrix == 0).any() for matrix in reference)  # masked entries
    reference_flat = np.concatenate([matrix.reshape(-1) for matrix in reference])
    scale = float(np.abs(reference_flat).max())
    for threads in (1, 4):
        flat = _native_call(solver, groups, blocks, threads=threads)
        assert flat.shape == (len(groups) * len(blocks) * len(blocks),)
        assert flat.dtype == np.complex128
        native = _scatter(flat, len(groups), len(blocks))
        for got, want in zip(native, reference, strict=True):
            assert got.shape == want.shape
            worst = float(np.abs(got - want).max())
            assert worst <= RTOL * scale, (
                f"worst absolute error {worst:.3e} > {RTOL:.0e} * {scale:.3e} (threads={threads})"
            )


def test_routed_generator_matrices_match_reference_loop(monkeypatch, solver):
    """The routed `emission_lines` fills the same generator matrices.

    Spies on `emission.eig`, which step 4 calls with each group's generator
    submatrix, and compares them element by element between the numba
    (reference loop) and rust (native call) backends.
    """
    recorded = []
    real_eig = emission_module.eig

    def spy_eig(matrix, *args, **kwargs):
        recorded.append(np.array(matrix, dtype=complex, copy=True))
        return real_eig(matrix, *args, **kwargs)

    monkeypatch.setattr(emission_module, "eig", spy_eig)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    emission_lines(solver)
    reference = list(recorded)
    recorded.clear()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    emission_lines(solver)
    assert len(recorded) == len(reference) and recorded
    scale = max(float(np.abs(m).max()) for m in reference)
    for got, want in zip(recorded, reference, strict=True):
        assert got.shape == want.shape
        worst = float(np.abs(got - want).max())
        assert worst <= RTOL * scale, f"generator matrix worst error {worst:.3e}, scale {scale:.3e}"


def test_native_rejects_invalid_inputs(solver):
    ops = solver._operators(restricted=False)
    blocks = list(range(solver.n_cells))
    groups = [(1, 0)]
    col_lower, col_upper, col_block, member_offsets, member_blocks = _request_arrays(groups, blocks)
    keep = np.ascontiguousarray(ops.keep)
    kc = np.ascontiguousarray(np.fft.ifft(ops.cell_kernel, axis=0))
    factor = solver._scale / float(solver.n_grid) ** 2
    good = (
        np.ascontiguousarray(ops.to_grid),
        np.ascontiguousarray(ops.from_grid),
        keep,
        kc,
        factor,
        col_lower,
        col_upper,
        col_block,
        member_offsets,
        member_blocks,
    )
    with pytest.raises(ValueError, match="must be a 3-D complex128 array"):
        _native.quantum_coherence_transfer(ops.to_grid.real, *good[1:])
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.quantum_coherence_transfer(np.asfortranarray(ops.to_grid), *good[1:])
    with pytest.raises(ValueError, match="col_lower, col_upper, col_block and col_start"):
        _native.quantum_coherence_transfer(*good[:5], col_lower[:-1], *good[6:])
    with pytest.raises(ValueError, match="must start at 0"):
        _native.quantum_coherence_transfer(*good[:8], member_offsets + 1, *good[9:])
    with pytest.raises(ValueError, match="below n_cells"):
        _native.quantum_coherence_transfer(*good[:8], member_offsets, member_blocks + 99)
    with pytest.raises(ValueError, match="non-negative"):
        _native.quantum_coherence_transfer(*good[:9], member_blocks - 1)
    with pytest.raises(ValueError, match="threads"):
        _native.quantum_coherence_transfer(*good, threads=-1)


def _catalog_arrays(catalog):
    fields = {}
    for name in (
        "block",
        "kind",
        "upper",
        "lower",
        "delta_eV",
        "hwhm_eV",
        "max_member_hwhm_eV",
        "gamma_exponent",
        "strength_per_ang",
        "group",
    ):
        fields[name] = np.asarray(getattr(catalog, name))
    fields["eigenvalues"] = np.concatenate([g.eigenvalues for g in catalog.groups])
    return fields


def test_selector_and_catalog_agreement(monkeypatch, solver):
    spy = Mock(wraps=_native.quantum_coherence_transfer)
    monkeypatch.setattr(_native, "quantum_coherence_transfer", spy)

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    numba_catalog = emission_lines(solver)
    spy.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    rust_catalog = emission_lines(solver)
    spy.assert_called()
    assert spy.call_count == 1

    numba_fields = _catalog_arrays(numba_catalog)
    rust_fields = _catalog_arrays(rust_catalog)
    assert numba_fields.keys() == rust_fields.keys()
    for name, expected in numba_fields.items():
        actual = rust_fields[name]
        assert actual.shape == expected.shape, name
        if np.issubdtype(expected.dtype, np.integer):
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            continue
        scale = float(np.abs(expected).max()) if expected.size else 0.0
        worst = float(np.abs(actual - expected).max()) if expected.size else 0.0
        assert worst <= RTOL * max(scale, 1.0), f"{name}: worst {worst:.3e}, scale {scale:.3e}"
