"""Several photon nodes per block for the BremsLib JIT spectrum reduction (#1621).

:func:`.brem_jit_kernel._bremslib_kernel_1e` gives each block one photon node,
so every block re-reads the whole segment state: on ROCm consumer GPUs that
traffic, not the cell arithmetic, set the time. The kernel here scores
``nodes`` consecutive photon nodes per block from one read of each row.
"""

from functools import cache
from types import FunctionType

import cupy as xp
import numpy as np

from .._cupy_jit import jit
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
