"""Rust dispatch for the planar MCWF per-electron loop (:meth:`.mcwf.MCWFSolver.run`).

Under ``kernel_backend() == "rust"`` the whole ensemble loop runs in one
``pyrite._native.quantum_mcwf_run`` call; the channel and entry-mixture
eigendecompositions stay in Python and are passed in. Every electron's Philox
stream is keyed exactly like :func:`.mcwf.mcwf_stream_key`, so the draw order
per electron is the reference's.

Validation: cr-mcwf-unravelling, cr-entry-state-projection
"""

from __future__ import annotations

import numpy as np

from ..._util.kernel_backend import kernel_backend
from ...materials.crystal import HBAR2_2M_EV_ANG2, HBARC_EV_ANG, M_E_EV


def _as_i64(value: int) -> int:
    """`value` as the `int64` bit pattern NumPy's `uint64(value)` reads."""
    bits = int(value) & 0xFFFFFFFFFFFFFFFF
    return bits - 0x10000000000000000 if bits >= 0x8000000000000000 else bits


def _mcwf_args(
    mcwf,
    n_electrons: int,
    thickness_ang: float,
    dz_ang: float,
    *,
    seed: int,
    incidence_rad: float,
    divergence_rad: float,
    record_every: int,
    first_electron: int,
    stopping_eV_per_ang: float,
    reprojection_tolerance: float,
    entry_state,
    entry_impact: str,
) -> tuple:
    """The positional arguments of ``pyrite._native.quantum_mcwf_run`` (sans ``threads``).

    Validation: cr-mcwf-unravelling, cr-entry-state-projection
    """
    if record_every < 1 or int(record_every) != record_every:
        raise ValueError("record_every must be a positive integer")

    from .states import planar_entry_density

    solver = mcwf.solver
    size = solver.orders.size
    steps = max(1, int(round(thickness_ang / dz_ang)))
    dz = thickness_ang / steps
    counts = np.asarray([root.size for root, _ in mcwf.channels], dtype=np.int64)
    roots = np.concatenate([np.asarray(root, dtype=np.float64) for root, _ in mcwf.channels])
    vectors = np.concatenate(
        [np.ascontiguousarray(u, dtype=np.complex128).ravel() for _, u in mcwf.channels]
    )
    if entry_state is None:
        lattice, weights = solver.entry_lattice(incidence_rad, divergence_rad)
        entry_mode = 0
        lattice = np.ascontiguousarray(lattice, dtype=np.int64)
        lattice_weights = np.ascontiguousarray(weights, dtype=np.float64)
        mixture_blocks = np.zeros(0, dtype=np.int64)
        mixture_vectors = np.zeros(0, dtype=np.complex128)
        mixture_weights = np.ones(1, dtype=np.float64)
    else:
        blocks, modes, weights = mcwf._entry_mixture(
            *planar_entry_density(
                solver, entry_state, incidence_rad=incidence_rad, impact=entry_impact
            )
        )
        entry_mode = 1
        lattice = np.zeros(0, dtype=np.int64)
        lattice_weights = np.ones(1, dtype=np.float64)
        mixture_blocks = np.ascontiguousarray(blocks, dtype=np.int64)
        mixture_vectors = np.ascontiguousarray(
            np.asarray(modes, dtype=np.complex128).reshape(len(blocks), size)
        ).ravel()
        mixture_weights = np.ascontiguousarray(weights, dtype=np.float64)
    return (
        np.ascontiguousarray(solver.orders, dtype=np.int64),
        np.ascontiguousarray(solver.profile.potential_eV, dtype=np.complex128),
        float(solver.profile.g_inv_ang),
        np.ascontiguousarray(solver.kappa, dtype=np.float64),
        np.ascontiguousarray(solver._loss_toeplitz, dtype=np.complex128),
        counts,
        roots,
        vectors,
        entry_mode,
        lattice,
        lattice_weights,
        mixture_blocks,
        mixture_vectors,
        mixture_weights,
        n_electrons,
        steps,
        dz,
        _as_i64(seed),
        _as_i64(first_electron),
        record_every,
        solver.energy_eV,
        solver.hbar_v0,
        stopping_eV_per_ang,
        reprojection_tolerance,
        solver.cutoff_eV,
        solver.barrier_eV,
        M_E_EV,
        HBARC_EV_ANG,
        HBAR2_2M_EV_ANG2,
    )


def native_mcwf_run(
    mcwf,
    n_electrons: int,
    thickness_ang: float,
    dz_ang: float,
    *,
    seed: int,
    incidence_rad: float,
    divergence_rad: float,
    record_every: int,
    first_electron: int,
    stopping_eV_per_ang: float,
    reprojection_tolerance: float,
    entry_state,
    entry_impact: str,
):
    """Return the Rust :class:`.mcwf.MCWFResult`, or ``None`` when not selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    from pyrite import _native

    from .mcwf import MCWFResult

    args = _mcwf_args(
        mcwf,
        n_electrons,
        thickness_ang,
        dz_ang,
        seed=seed,
        incidence_rad=incidence_rad,
        divergence_rad=divergence_rad,
        record_every=record_every,
        first_electron=first_electron,
        stopping_eV_per_ang=stopping_eV_per_ang,
        reprojection_tolerance=reprojection_tolerance,
        entry_state=entry_state,
        entry_impact=entry_impact,
    )
    solver = mcwf.solver
    size = solver.orders.size
    stats, events, final = _native.quantum_mcwf_run(*args, threads=get_num_threads())
    z, energy, bands, bands_sem, bound, bound_sem, trace, free, overflow, repro = stats
    ev_energy, ev_depth, ev_owner, entry_flux, jumps = events
    n_rec = z.shape[0]
    return MCWFResult(
        z_ang=z,
        kinetic_energy_eV=energy,
        band_populations=bands.reshape(n_rec, size),
        band_populations_sem=bands_sem.reshape(n_rec, size),
        bound_population=bound,
        bound_population_sem=bound_sem,
        trace=trace,
        free_flux=free,
        overflow_flux=overflow,
        reprojection_flux=repro,
        entry_flux=float(entry_flux),
        dechanneled_energy_eV=np.asarray(ev_energy, dtype=float),
        dechanneled_depth_ang=np.asarray(ev_depth, dtype=float),
        dechanneled_electron=np.asarray(ev_owner, dtype=int),
        final_density=final.reshape(solver.n_cells, size, size) / n_electrons,
        jumps=int(jumps),
    )
