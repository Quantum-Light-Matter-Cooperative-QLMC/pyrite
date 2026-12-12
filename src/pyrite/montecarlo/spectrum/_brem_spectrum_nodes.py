"""BremsLib JIT spectrum launch variants for wide and narrow grids.

:func:`.brem_jit_kernel._bremslib_kernel_1e` gives each block one photon node.
On ROCm consumer GPUs, repeated reads of the segment state dominated the
time, so score ``nodes`` consecutive photon nodes per block from one read
of each row (#1621). Narrow CUDA grids spread a node over several blocks
(#2013).
"""

from functools import cache
from types import FunctionType

import cupy as xp
import numpy as np

from .._cupy_jit import jit
from . import _brem_row_tiles
from .brem_jit_kernel import (
    F64_ZERO,
    U32_ONE,
    U32_TWO,
    U32_ZERO,
    _bremslib_or_fallback_weighted_scalar,
    _transmission_scalar,
)

#: Photon nodes one BremsLib spectrum block owns on ROCm/HIP (#1621). Each
#: thread loads a row's staged state once and scores it at every node of its
#: block, so the per-row state streams ``n_energies / nodes`` times instead of
#: ``n_energies``. On a Radeon 8060S (qlmc job 17327, 2.2M rows x 3813 nodes)
#: one node per block spent 3.8 s re-reading row state, against 0.17 s for the
#: band kernel over the same cells; 16 nodes took 0.93 s (Au) and 0.77 s (Cu).
#: Each node still sums its rows in the one-node order (thread-strided rows
#: into an FP64 slot, then the same shared tree), so reruns are bitwise
#: identical; the compiler may round the FP32 cell differently once row
#: terms are hoisted out of the node loop, so values agree with one node per
#: block to FP32 cell rounding, not bitwise. CUDA keeps one node per block:
#: its output is unchanged by #1621.
SPECTRUM_NODES_HIP = 16
SPECTRUM_NODES_CUDA = 1
#: Private A/B override of the vendor default (``None``): photon nodes per block.
SPECTRUM_ENERGIES_PER_BLOCK: int | None = None
# Template constant rebound per compiled variant (:func:`_bremslib_spectrum_kernel`).
_NODES = np.uint32(1)


def _bremslib_spectrum_template(
    kinetic_energies_keV,
    incident_momenta,
    bethe_heitler_prefactor,
    eedl_weight,
    eedl_lower_panel,
    eedl_panel_fraction,
    eedl_available,
    path_flat,
    mu_flat,
    energies_eV,
    panel_probability,
    bremslib_weight,
    bremslib_lower_top,
    bremslib_upper_top,
    bremslib_energy_fraction,
    bremslib_available,
    bremslib_lower_values,
    bremslib_upper_values,
    nominal_ratio,
    spectrum,
    atomic_number,
    plasma_eV,
    n_segments,
    n_energies,
    n_layers,
):
    """:func:`_bremslib_kernel_1e` over ``_NODES`` photon nodes per block.

    Validation: bremslib-angular-model
    """
    energy_first = jit.blockIdx.x * _NODES
    thread_idx = jit.threadIdx.x
    n_threads = jit.blockDim.x
    shared = jit.shared_memory(xp.float64, None)
    node = U32_ZERO
    while node < _NODES:
        shared[node * n_threads + thread_idx] = F64_ZERO
        node += U32_ONE

    line_id = thread_idx
    while line_id < n_segments:
        incident_energy_keV = kinetic_energies_keV[line_id]
        incident_momentum = incident_momenta[line_id]
        prefactor = bethe_heitler_prefactor[line_id]
        weight_eedl = eedl_weight[line_id]
        lower_panel = eedl_lower_panel[line_id]
        panel_fraction = eedl_panel_fraction[line_id]
        available_eedl = eedl_available[line_id]
        weight_bremslib = bremslib_weight[line_id]
        lower_top = bremslib_lower_top[line_id]
        upper_top = bremslib_upper_top[line_id]
        energy_fraction = bremslib_energy_fraction[line_id]
        available_bremslib = bremslib_available[line_id]
        node = U32_ZERO
        while node < _NODES:
            energy_index = energy_first + node
            if energy_index < n_energies:
                weighted_cross_section = _bremslib_or_fallback_weighted_scalar(
                    incident_energy_keV,
                    energies_eV[energy_index],
                    energy_index,
                    line_id,
                    incident_momentum,
                    prefactor,
                    weight_eedl,
                    lower_panel,
                    panel_fraction,
                    available_eedl,
                    panel_probability,
                    weight_bremslib,
                    lower_top,
                    upper_top,
                    energy_fraction,
                    available_bremslib,
                    bremslib_lower_values,
                    bremslib_upper_values,
                    nominal_ratio,
                    n_energies,
                    atomic_number,
                    plasma_eV,
                )
                transmission = _transmission_scalar(
                    path_flat, mu_flat, line_id, energy_index, n_layers, n_energies
                )
                shared[node * n_threads + thread_idx] += weighted_cross_section * transmission
            node += U32_ONE
        line_id += n_threads

    jit.syncthreads()
    stride = n_threads // U32_TWO
    while stride > U32_ZERO:
        if thread_idx < stride:
            node = U32_ZERO
            while node < _NODES:
                slot = node * n_threads + thread_idx
                shared[slot] += shared[slot + stride]
                node += U32_ONE
        jit.syncthreads()
        stride //= U32_TWO
    if thread_idx == U32_ZERO:
        node = U32_ZERO
        while node < _NODES:
            energy_index = energy_first + node
            if energy_index < n_energies:
                spectrum[energy_index] += shared[node * n_threads]
            node += U32_ONE


def spectrum_nodes():
    """Photon nodes per BremsLib spectrum block: the override, else the vendor default."""
    if SPECTRUM_ENERGIES_PER_BLOCK is not None:
        return int(SPECTRUM_ENERGIES_PER_BLOCK)
    return SPECTRUM_NODES_HIP if xp.cuda.runtime.is_hip else SPECTRUM_NODES_CUDA


@cache
def bremslib_spectrum_kernel(nodes):
    """Compiled :func:`_bremslib_spectrum_template` for ``nodes`` photon nodes per block."""
    namespace = dict(_bremslib_spectrum_template.__globals__, _NODES=np.uint32(nodes))
    template = FunctionType(
        _bremslib_spectrum_template.__code__,
        namespace,
        "_bremslib_spectrum_template",
        _bremslib_spectrum_template.__defaults__,
        _bremslib_spectrum_template.__closure__,
    )
    return jit.rawkernel()(template)


_row_offset = jit.rawkernel(device=True)(_brem_row_tiles.row_offset)
_fold_tile = jit.rawkernel(device=True)(_brem_row_tiles.fold_tile)


def try_split_spectrum(arguments, out, n_energies, n_threads, n_segments):
    """Use the CUDA narrow-grid route when at least four row tiles fit."""
    warps = _brem_row_tiles.split_warps(n_energies, n_threads, n_segments)
    if not warps or xp.cuda.runtime.is_hip or arguments[0].dtype != np.float32:
        return False
    # At most 128 KiB, on this lane's stream. No free-memory query, no
    # changes to the output before the allocation has succeeded.
    try:
        partials = xp.empty(n_energies * n_threads, dtype=xp.float64)
    except xp.cuda.memory.OutOfMemoryError:
        return False
    shared = n_threads * np.dtype(np.float64).itemsize
    block = (n_threads // warps, warps)
    _bremslib_split_1e((n_energies, warps), block, (*arguments, partials), shared_mem=shared)
    _finish_split_1e((n_energies,), (n_threads,), (partials, out), shared_mem=shared)
    return True


@jit.rawkernel()
def _bremslib_split_1e(
    kinetic_energies_keV,
    incident_momenta,
    bethe_heitler_prefactor,
    eedl_weight,
    eedl_lower_panel,
    eedl_panel_fraction,
    eedl_available,
    path_flat,
    mu_flat,
    energies_eV,
    panel_probability,
    bremslib_weight,
    bremslib_lower_top,
    bremslib_upper_top,
    bremslib_energy_fraction,
    bremslib_available,
    bremslib_lower_values,
    bremslib_upper_values,
    nominal_ratio,
    _spectrum,
    atomic_number,
    plasma_eV,
    n_segments,
    n_energies,
    n_layers,
    partials,
):
    """Compute the original thread sums without regrouping any additions.

    Warp w scores consecutive rows of iteration w in a tile. Warp zero
    consumes the cells in iteration order, including a zero-padded tail.
    Both barriers are unconditional for every warp, even on the last tile.

    Validation: bremslib-angular-model, dielectric-suppression
    """
    energy_index = jit.blockIdx.x
    lane = jit.threadIdx.x
    warp = jit.threadIdx.y
    width = jit.blockDim.x
    n_threads = width * jit.blockDim.y
    offset = _row_offset(jit.blockIdx.y, lane, warp, width, n_threads)
    slot = warp * width + lane
    photon_eV = energies_eV[energy_index]
    shared = jit.shared_memory(xp.float64, None)
    spectrum_sum = F64_ZERO
    tile = U32_ZERO
    while tile < n_segments:
        line_id = tile + offset
        shared[slot] = F64_ZERO
        if line_id < n_segments:
            weighted_cross_section = _bremslib_or_fallback_weighted_scalar(
                kinetic_energies_keV[line_id],
                photon_eV,
                energy_index,
                line_id,
                incident_momenta[line_id],
                bethe_heitler_prefactor[line_id],
                eedl_weight[line_id],
                eedl_lower_panel[line_id],
                eedl_panel_fraction[line_id],
                eedl_available[line_id],
                panel_probability,
                bremslib_weight[line_id],
                bremslib_lower_top[line_id],
                bremslib_upper_top[line_id],
                bremslib_energy_fraction[line_id],
                bremslib_available[line_id],
                bremslib_lower_values,
                bremslib_upper_values,
                nominal_ratio,
                n_energies,
                atomic_number,
                plasma_eV,
            )
            transmission = _transmission_scalar(
                path_flat, mu_flat, line_id, energy_index, n_layers, n_energies
            )
            shared[slot] = weighted_cross_section * transmission
        jit.syncthreads()
        if warp == U32_ZERO:
            spectrum_sum = _fold_tile(shared, spectrum_sum, lane, width, n_threads)
        jit.syncthreads()
        tile += n_threads * jit.blockDim.y
    if warp == U32_ZERO:
        # For warp zero the tile offset equals the original thread index.
        partials[energy_index * n_threads + offset] = spectrum_sum


@jit.rawkernel()
def _finish_split_1e(partials, spectrum):
    """Replay the unsplit shared FP64 tree and add to earlier elements."""
    energy_index = jit.blockIdx.x
    thread_idx = jit.threadIdx.x
    n_threads = jit.blockDim.x
    shared = jit.shared_memory(xp.float64, None)
    shared[thread_idx] = partials[energy_index * n_threads + thread_idx]
    jit.syncthreads()
    stride = n_threads // U32_TWO
    while stride > U32_ZERO:
        if thread_idx < stride:
            shared[thread_idx] += shared[thread_idx + stride]
        jit.syncthreads()
        stride //= U32_TWO
    if thread_idx == U32_ZERO:
        spectrum[energy_index] += shared[U32_ZERO]
