"""Choose a CuPy reducer on an unchanged bin axis."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from math import isfinite, log2

import numpy as np

from ...._backend import _to_cpu

# "auto" uses the sparse tree at this pair count. Its cost does not follow the
# all-pairs proxy below, so the pilot leaves those batches on Fourier.
SPARSE_PAIR_THRESHOLD = 1_000_000_000
_MAX_PILOT_LINES = 16_384
_NEAR_PAIR_WEIGHT = 4
# The pairs kernel stages resonance energies as FP32 even for FP64 spectra.
_MAX_RES_STAGING_SHIFT = 1e-3  # fraction of a line's first-zero width
_BROAD_WIDTH_FLOOR_EV = 1_000.0
# A deliberately one-sided margin. The units are work proxies, not seconds.
# RTX 5080 qualification: #1845, jobs 21854 and 21855.
_FOURIER_WORK_SHARE = 0.125
# The bounded FP64 matrix was faster than the pairs kernel on the Radeon
# replay (#1845, job 21829). Keep the original margin on the other paths.
_MATRIX_FOURIER_WORK_SHARE = 0.5
_ADAPTIVE: ContextVar[dict[str, int] | None] = ContextVar(
    "cxr_adaptive_bin_reduction", default=None
)


@contextmanager
def adaptive_bin_reduction():
    """Enable adaptive routing for a CuPy benchmark and count its flushes."""
    decisions = {"near_far": 0, "segmented": 0}
    token = _ADAPTIVE.set(decisions)
    try:
        yield decisions
    finally:
        _ADAPTIVE.reset(token)


@cache
def _qualified_cuda_device(device: int) -> bool:
    import cupy

    name = cupy.cuda.runtime.getDeviceProperties(device).get("name")
    return name in ("NVIDIA GeForce RTX 5080", b"NVIDIA GeForce RTX 5080")


def adaptive_bin_reduction_active():
    """Check the benchmark context or the current CUDA device's default."""
    import cupy

    if _ADAPTIVE.get() is not None:
        return True
    runtime = cupy.cuda.runtime
    return not runtime.is_hip and _qualified_cuda_device(runtime.getDevice())


def _prefer_near_far(energy, rate, edges, axes, exact_widths, *, matrix):
    """Conservatively compare paired work with the Fourier mode workload.

    Near/far visits all pairs. Near bins get extra weight
    for the sine-integral evaluation. The Fourier proxy counts one mode build
    and one FFT-scale evaluation per distinct bin width, and ignores over-cap
    retries. These estimates only rank work on candidate batches.
    """
    from ._bin_fourier import FOURIER_MAX_LINE_MODES, FOURIER_RESIDUAL_TOL
    from ._bin_sparse import near_intervals
    from ._fourier_runs import shared_broad_width, shared_run_period

    pairs = energy.size * (edges.size - 1)
    if not (0 < energy.size <= _MAX_PILOT_LINES and 0 < pairs < SPARSE_PAIR_THRESHOLD and axes):
        return False
    if exact_widths is None or not (isfinite(exact_widths) and exact_widths > 0):
        return False

    energy, rate = (np.asarray(_to_cpu(column), dtype=np.float64) for column in (energy, rate))
    if not (np.isfinite(energy).all() and np.isfinite(rate).all() and np.all(rate > 0)):
        return False

    with np.errstate(over="ignore", invalid="ignore"):
        shift = np.abs(energy.astype(np.float32) - energy) * rate / np.pi
        staged_rate = rate.astype(np.float32)
    if not (
        np.all(shift <= _MAX_RES_STAGING_SHIFT)
        and np.all(np.isfinite(staged_rate) & (staged_rate > 0))
    ):
        return False

    broad = shared_broad_width(axes, FOURIER_RESIDUAL_TOL, _BROAD_WIDTH_FLOOR_EV)
    narrow = rate > np.pi / broad
    if not narrow.any():
        return False
    fft_energy, fft_rate = energy[narrow], rate[narrow]
    extrema = (fft_energy.min(), fft_energy.max(), fft_rate.min())
    try:
        period = shared_run_period(extrema, axes, FOURIER_RESIDUAL_TOL)
    except (OverflowError, ValueError):
        return False
    with np.errstate(over="ignore"):
        mode_counts = np.floor(fft_rate * (period / np.pi))
    admitted = mode_counts[mode_counts <= FOURIER_MAX_LINE_MODES]
    n_modes = float(admitted.max(initial=0.0))
    if n_modes < 2:
        return False

    first, stop = near_intervals(energy, rate, edges, exact_widths)
    paired_work = pairs + _NEAR_PAIR_WEIGHT * int(np.sum(stop - first, dtype=np.int64))
    width_groups = len({h for _, h, _ in axes})
    fourier_work = (1 + width_groups) * n_modes * log2(n_modes)
    margin = _MATRIX_FOURIER_WORK_SHARE if matrix else _FOURIER_WORK_SHARE
    return paired_work < margin * fourier_work


def adaptive_near_far(energy, rate, edges, runs, exact_widths, *, matrix=False):
    """Choose the reducer and record the decision in an active benchmark."""
    axes = [axis for _, _, axis in runs]
    use_near_far = _prefer_near_far(energy, rate, edges, axes, exact_widths, matrix=matrix)
    decisions = _ADAPTIVE.get()
    if decisions is not None:
        decisions["near_far" if use_near_far else "segmented"] += 1
    return use_near_far


def record_adaptive_matrix():
    """Count only matrix batches that complete successfully."""
    decisions = _ADAPTIVE.get()
    if decisions is not None:
        decisions["matrix"] = decisions.get("matrix", 0) + 1
