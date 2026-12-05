"""
detectors/_si_sensor.py
=============

Shared silicon-sensor plumbing for the two detector forward models
(`timepix_response.py`, `eaglexo_response.py`): the fixed Si material
constants both derive from, the (grid -> cached-response) keying pattern,
the Poisson acquisition core, and the `.apply()` input-shape guard. Each
response model keeps its own detector physics (charge-sharing MC, QE table,
...) on top of this -- nothing here is model-specific.
"""

import numpy as np

from .._grid_semantics import (
    _validate_node_grid,
    grid_identity,
    is_uniform_grid,
    node_bin_edges_and_widths,
)
from .._util.kernel_backend import kernel_backend

# ---- silicon sensor physics (fixed material constants) -----------------------
W_EHP_EV = 3.65  # mean energy to make one electron-hole pair [eV]
FANO_SI = 0.115  # Fano factor: Var(N) = F * N (sub-Poisson) for Si
SI_DENSITY_G_CM3 = 2.329
SI_A = 28.085  # Si molar mass [g/mol]
# number density n = rho/A * N_A, converted cm^-3 -> Ang^-3 (the unit
# absorption_length_ang wants). 0.602214076 = N_A * 1e-24.
SI_N_PER_ANG3 = SI_DENSITY_G_CM3 / SI_A * 0.602214076


def grid_key(E_grid_eV):
    """Cache-key prefix identifying an energy grid by its COMPLETE coordinates.

    Both detectors' `get_response` append their own hardware/MC settings
    after this prefix to build the full cache key.

    This used to be (size, first, last) only, which is not an identity: two
    different grids spanning the same interval with the same node count (a
    linear and a logarithmic one, say) collided and the second caller silently
    got the first grid's response matrix. The key now carries a digest of the
    exact node coordinates -- see
    :func:`pyrite.energy_grid.semantics.grid_identity`."""
    return grid_identity(E_grid_eV)


def prep_spectrum(spec, E_grid_eV, module_name):
    """Validate + sanitize an input spectrum against a response's energy grid.

    NaN/inf samples (e.g. a bad-geometry case) become zero flux rather than
    poisoning the result; a grid-size mismatch raises with a pointer to that
    module's `get_response`."""
    E = np.asarray(E_grid_eV, dtype=float)
    spec = np.asarray(spec, dtype=float)
    if spec.shape != E.shape:
        raise ValueError(
            f"spec length {spec.shape} != response grid {E.shape}. "
            f"Build a matching response with {module_name}.get_response(E_grid, ...)."
        )
    # The native binding takes a one-dimensional response grid.
    if kernel_backend() == "rust" and E.ndim == 1 and isinstance(module_name, str):
        from pyrite import _native

        return _native.detectors_prep_spectrum(
            np.require(spec, requirements=("C", "A")),
            np.require(E, requirements=("C", "A")),
            module_name,
        )
    return np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)


def poisson_core(E_grid_eV, detected_per_s, time_s, rng):
    """Poisson-draw one acquisition from a detected spectral density.

    Expected counts in a bin are rate * bin_width * live_time. Shared core of
    both detectors' `poisson_counts`; `rng` must already be resolved (callers
    own the `None` -> `np.random.default_rng()` default so they can reuse the
    same stream for any follow-on noise they add). Returns (counts, expected)."""
    E = np.asarray(E_grid_eV, dtype=float)
    # Array-valued time can broadcast over the density in the reference.
    use_native = (
        kernel_backend() == "rust"
        and "raise" not in np.geterr().values()
        and type(time_s) in (float, int, np.float64)
    )
    if use_native:
        _validate_node_grid(E)
    else:
        _, widths = node_bin_edges_and_widths(E)
        if is_uniform_grid(E):
            # Preserve the historical uniform path bit-for-bit, including grids
            # whose constructed nodes carry harmless floating-point jitter.
            widths = float(E[1] - E[0])
    density = np.asarray(detected_per_s, dtype=float)
    if density.shape != E.shape:
        raise ValueError(f"detected density shape {density.shape} != energy grid {E.shape}")
    if use_native:
        from pyrite import _native

        expected = _native.detectors_poisson_expected(
            np.require(E, requirements=("C", "A")),
            np.require(density, requirements=("C", "A")),
            time_s,
        )
    else:
        expected = np.clip(density * widths * time_s, 0.0, None)
    return rng.poisson(expected), expected
