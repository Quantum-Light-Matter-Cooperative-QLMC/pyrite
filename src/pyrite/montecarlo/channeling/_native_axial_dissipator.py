"""Host table lookup and Rust dispatch for the axial Lindblad dissipator."""

from functools import lru_cache

import numpy as np

from ..._util.kernel_backend import kernel_backend
from ..transport.shell_rates import catalog_shell_oscillators
from .axial_dissipator import _TDS_TAIL, AxialDissipator, TDSSource, _site_displacements
from .operators import _electronic_nodes, _potential, _tds_transform, electronic_channels


def _tds_tables(profile, grid, elements, displacements):
    """Sample host potential and covariance tables at the reference momenta."""
    k = np.sqrt(grid.kx[:, None] ** 2 + grid.ky[None, :] ** 2)
    potentials = np.stack([_potential(element, k) for element in elements])
    gx, gy = profile.g_inv_ang
    cutoff = np.sqrt(4.0 * -np.log(_TDS_TAIL) / min(displacements))
    mx, my = int(np.ceil(cutoff / gx)), int(np.ceil(cutoff / gy))
    mm, nn = np.meshgrid(np.arange(-mx, mx + 1), np.arange(-my, my + 1), indexing="ij")
    g = np.hypot(mm * gx, nn * gy)
    inside = g <= cutoff
    unique, inverse = np.unique(np.round(g[inside], 9), return_inverse=True)
    orders = np.column_stack((mm[inside], nn[inside])).astype(np.int64, copy=False)
    transforms = np.stack(
        [
            _tds_transform(element, a2, unique)[inverse]
            for element, a2 in zip(elements, displacements, strict=True)
        ]
    )
    return potentials, orders, transforms


def _tds_inputs(profile, grid, cells):
    a2 = _site_displacements(profile)
    elements = tuple(sorted(a2))
    displacements = np.array([a2[element] for element in elements])
    potentials, orders, transforms = _tds_tables(profile, grid, elements, displacements)
    strings = [
        (i, s.position_ang, s.linear_density[element])
        for i, element in enumerate(elements)
        for s in profile.strings
        if element in s.linear_density
    ]
    cx, cy = cells
    px, py = profile.period_ang
    sources = tuple(
        TDSSource(elements[i], (x + ix * px, y + iy * py), lam, a2[elements[i]])
        for i, (x, y), lam in strings
        for ix in range(cx)
        for iy in range(cy)
    )
    source_elements = np.array([i for i, _, _ in strings], dtype=np.int64)
    source_data = np.array([(*position, lam) for _, position, lam in strings], dtype=float).reshape(
        -1, 3
    )
    tables = potentials, displacements, orders, transforms, source_elements, source_data
    return tables, elements, sources


def native_axial_dissipator(
    profile, grid, cells, hbar_v, kinetic_energy_eV, mechanisms, oscillators, *, threads=None
):
    """Build with Rust when selected, or return None for the reference path."""
    if kernel_backend() != "rust":
        return None

    from pyrite import _native

    if threads is None:
        from numba import get_num_threads

        threads = get_num_threads()
    q_nodes = q_weights = np.empty(0)
    if "electronic" in mechanisms:
        if oscillators is None:
            oscillators = catalog_shell_oscillators(profile.crystal)
        channels = electronic_channels(oscillators, kinetic_energy_eV)
        q_nodes, q_weights = _electronic_nodes(channels)
        keep = q_weights > 0.0
        q_nodes, q_weights = q_nodes[keep], q_weights[keep]

    nx, ny = grid.shape
    cx, cy = cells
    elements = sources = ()
    image_cells = (1, 1)
    if "tds" in mechanisms:
        tables, elements, sources = _tds_inputs(profile, grid, cells)
        if nx % cx == 0 and ny % cy == 0:
            image_cells = cells
    else:
        tables = (
            np.empty((0, nx, ny)),
            np.empty(0),
            np.empty((0, 2), dtype=np.int64),
            np.empty((0, 0)),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3)),
        )
    electronic, tds = _native.quantum_axial_dissipator(
        grid.shape,
        cells,
        profile.period_ang,
        hbar_v,
        np.ascontiguousarray(profile.electron_density, dtype=np.complex128),
        q_nodes,
        q_weights,
        *tables,
        threads=threads,
    )
    el_rate, density, damping = electronic
    grid_rate, sink_rate, base_rates, base_spectra, phase_spectra = tds
    return AxialDissipator(
        grid=grid,
        hbar_v_eV_ang=hbar_v,
        tds_grid_rate=grid_rate,
        tds_sink_rate=sink_rate,
        electronic_rate=el_rate,
        tds_sources=sources,
        tds_base_rates=base_rates,
        tds_base_spectra=base_spectra,
        tds_image_cells=image_cells,
        phase_spectra=dict(zip(elements, phase_spectra, strict=True)),
        electronic_q_inv_ang=q_nodes,
        electronic_weights=q_weights,
        electron_density=density,
        electronic_damping=damping,
    )


@lru_cache(maxsize=16)
def _tds_jump_grid(grid):
    from pyrite import _native

    return _native.QuantumAxialTdsJump(grid.shape, grid.extent_ang)


def native_tds_weight_spectrum(dissipator, source, density):
    """Evaluate the fine-grid jump weight spectrum if Rust is selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    src = dissipator.tds_sources[source]
    return _tds_jump_grid(dissipator.grid).tds_weight_spectrum(
        np.ascontiguousarray(dissipator.phase_spectra[src.element], dtype=np.complex128),
        np.ascontiguousarray(density, dtype=np.float64),
        src.position_ang,
        src.displacement_ang2,
        threads=get_num_threads(),
    )


def native_tds_weight(dissipator, coefficients, offsets):
    """Evaluate the proposals' weights if Rust is selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    return _tds_jump_grid(dissipator.grid).tds_weight(
        np.ascontiguousarray(coefficients, dtype=np.complex128),
        np.ascontiguousarray(offsets, dtype=np.float64),
        threads=get_num_threads(),
    )


def native_tds_weight_envelope(dissipator, coefficients, edges):
    """Evaluate the annulus bounds if Rust is selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    return _tds_jump_grid(dissipator.grid).tds_weight_envelope(
        np.ascontiguousarray(coefficients, dtype=np.complex128),
        np.ascontiguousarray(edges, dtype=np.float64),
        threads=get_num_threads(),
    )


def native_tds_phase(dissipator, source, offsets):
    """Evaluate one displaced phase or a batch if Rust is selected."""
    if kernel_backend() != "rust":
        return None

    from numba import get_num_threads

    src = dissipator.tds_sources[source]
    offsets = np.ascontiguousarray(offsets, dtype=np.float64)
    return _tds_jump_grid(dissipator.grid).tds_phase(
        np.ascontiguousarray(dissipator.phase_spectra[src.element], dtype=np.complex128),
        src.position_ang,
        src.displacement_ang2,
        offsets,
        threads=get_num_threads() if offsets.ndim == 2 and len(offsets) > 1 else 1,
    )
