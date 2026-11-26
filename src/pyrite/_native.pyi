"""Type stubs of ``pyrite._native``, the private extension of the Rust core.

Private: no stability promise. The functions mirror one Numba kernel each, for
differential tests, plus coarse array calls that run with the GIL released.
Arrays must be C-contiguous with the stated dtype.
"""

import numpy as np
from numpy.typing import NDArray

def build_info() -> dict[str, str]: ...
def noop() -> None: ...

# Counter-addressed SplitMix64 streams (montecarlo/transport/kinematics.py).
def splitmix64(x: int) -> int: ...
def stream_key(seed: int, elec_id: int) -> int: ...
def stream_uniform(key: int, counter: int) -> float: ...
def stream_keys(seed: int, n: int, *, start: int = 0) -> NDArray[np.uint64]: ...
def counter_uniforms(
    root: int, n_electrons: int, n_draws: int, *, start: int = 0
) -> NDArray[np.float64]: ...
def keyed_uniforms(keys: NDArray[np.uint64], n_draws: int) -> NDArray[np.float64]: ...
def daughter_keys(
    parent_keys: NDArray[np.uint64], process: int, ordinal: NDArray[np.uint64]
) -> NDArray[np.uint64]: ...
def seed_sequence_state(
    entropy: int, n_words: int, *, spawn_key: list[int] = ...
) -> NDArray[np.uint32]: ...
def child_stream_root(seed: int, n_children: int, index: int) -> int: ...
def urban_stream_key(stream_key: int) -> int: ...
def urban_flight_key(urban_key: int, flight: int, substep: int) -> int: ...

# Collision stopping powers [keV/Angstrom], negative (montecarlo/transport/stopping.py).
def stopping_joy_luo_compound(
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_bethe_compound(
    j_kev: NDArray[np.float64],
    coeff: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_spliced_compound(
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_spliced_element(
    j_kev: float,
    k: float,
    coeff: float,
    e_cross_kev: float,
    delta: float,
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def stopping_sbethe(
    log_energy_kev: NDArray[np.float64],
    log_stopping: NDArray[np.float64],
    energy_kev: NDArray[np.float64],
) -> NDArray[np.float64]: ...

# Urban energy-loss straggling (montecarlo/transport/straggling.py).
def urban_channels(
    z: float, j_kev: float, c_kev_per_ang: float, e_kev: float
) -> tuple[float, float, float, float, float, float]: ...
def urban_moments_element(
    z: float, j_kev: float, c_kev_per_ang: float, e_kev: float, s_ang: float
) -> tuple[float, float]: ...
def urban_poisson(lam: float, key: int, counter: int) -> tuple[int, int]: ...
def urban_ionisation_kev(u: float, t_up: float) -> float: ...
def urban_sample_element(
    z: float,
    j_kev: float,
    c_kev_per_ang: float,
    e_kev: float,
    s_ang: float,
    key: int,
    counter: int,
) -> tuple[float, int]: ...
def urban_sample_compound(
    z: NDArray[np.float64],
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    e_kev: float,
    s_ang: float,
    key: int,
    counter: int,
    stopping_scale: float = 1.0,
) -> tuple[float, int]: ...
def urban_sample_compound_batch(
    z: NDArray[np.float64],
    j_kev: NDArray[np.float64],
    k: NDArray[np.float64],
    coeff: NDArray[np.float64],
    e_cross_kev: NDArray[np.float64],
    delta: float,
    energy_kev: NDArray[np.float64],
    s_ang: NDArray[np.float64],
    keys: NDArray[np.uint64],
    counters: NDArray[np.uint64],
    stopping_scale: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.uint64]]: ...
