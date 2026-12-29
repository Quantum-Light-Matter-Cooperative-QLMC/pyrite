"""Work-limited final CuPy line sums. Never used to make a physics decision.

Validation: gpu-line-interpolation
"""

from dataclasses import dataclass

import numpy as np

from .. import _fast_scoring
from . import _fast_device_kernels as kernels

# The FP32 JIT reducer already streams rows without a matrix. Amortize
# several slope partitions only on dense grids. The FP64 fallback builds a
# full line-shape matrix per chunk, so fusion alone helps on small grids.
_MIN_NODES = 4096
_MIN_CELLS = 512_000_000
_MAX_NODES = 1 << 22
_MAX_PHASE = 5.0
_WIDTHS = tuple(1 << i for i in range(14, 4, -1))
# Fill in the short intervals where a factor of two in tile length costs
# the most evaluations. Each extra slope class also costs a gather and
# interpolation launch, so reserve them for large FP64 batches.
_MIDPOINTS = frozenset(3 * w // 4 for w in _WIDTHS if w <= 512)
_FP64_WIDTHS = sorted(
    (*_WIDTHS, *(m * w // 8 for w in _WIDTHS if w <= 1024 for m in (5, 6, 7))),
    reverse=True,
)
_MID_CELLS = 2_000_000_000
_FINE_CELLS = 16_000_000_000


@dataclass(frozen=True)
class Plan:
    """Largest admissible tile first. Each entry bounds the slope in rad/eV."""

    dtype: np.dtype
    nodes: int
    levels: tuple[tuple[int, float], ...]

    def for_batch(self, rows):
        """Keep the cost of extra partitions proportional to the work saved."""
        cells = rows * self.nodes
        if cells < _MIN_CELLS:
            return ()
        if self.dtype == np.float32 or cells >= _FINE_CELLS:
            return self.levels
        return tuple(
            (w, limit)
            for w, limit in self.levels
            if w in _WIDTHS or (cells >= _MID_CELLS and w in _MIDPOINTS)
        )


def _levels(grid):
    """Build nested slope thresholds from actual staged energy differences."""
    energies = grid.astype(np.float64, copy=False)
    previous = 0.0
    for width in _FP64_WIDTHS if grid.dtype == np.float64 else _WIDTHS:
        if width <= grid.size:
            # Shift a ragged final interval left to keep a full span. The
            # interpolation kernel still assigns each output to one tile.
            first = np.minimum(np.arange(0, grid.size, width), grid.size - width)
            last = first + width - 1
            spans = energies[last] - energies[first]
            # The closest two roots are > 0.019 spans apart. Refuse an
            # entire level if rounding to the staged dtype can merge them.
            if np.all(spans >= 64 * np.spacing(grid[last])):
                # Round the threshold down in the precision in which the
                # device will compare it, even for an exact boundary slope.
                real = grid.dtype.type
                limit = float(np.nextafter(real(_MAX_PHASE / float(np.max(spans))), real(0)))
                if limit > previous:
                    yield width, limit
                    previous = limit


def plan_for(st, xp):
    """Admit only the ordinary automatic, positive, single-target node sum."""
    if not _fast_scoring.enabled("lines") or getattr(xp, "__name__", "") != "cupy":
        return None
    req = st.request
    if (
        req.coherent
        or st.grouped
        or req.components
        or req._stokes is not None
        or req.temporal is not None
        or req.coefficient_capture is not None
        or req.sinc_cutoff is not None
        or req.node_support_cutoff != "auto"
        or req.line_quadrature != "node"
        or st.row_tail is not None
    ):
        return None
    return _plan(st.E_grid_host)


def _plan(grid):
    if grid.ndim != 1 or grid.dtype not in (np.float32, np.float64):
        return None
    if not 32 <= grid.size <= _MAX_NODES or (grid.dtype == np.float32 and grid.size < _MIN_NODES):
        return None
    # Stay far from overflow and subnormal spacings when forming knot
    # differences, barycentric ratios and the slope thresholds (in eV).
    if not (grid[0] >= 1e-12 and grid[-1] <= 1e12 and np.all(grid[1:] > grid[:-1])):
        return None
    levels = tuple(_levels(grid)) if grid.size >= _MIN_NODES else ()
    if grid.dtype == np.float32 and not levels:
        return None
    return Plan(grid.dtype, grid.size, levels)


def _compatible(plan, lines, grid, target):
    n = lines[0].size
    return (
        0 < n <= 1 << 30
        and all(x.shape == (n,) and x.dtype == plan.dtype for x in lines)
        and grid.shape == target.shape == (plan.nodes,)
        and grid.dtype == plan.dtype
        and target.dtype == np.float64
        and target.flags.c_contiguous
    )


def _sum(lines, grid, config):
    if grid.dtype == np.float64:
        return kernels.sum_fp64(*lines, grid)
    from ..cxr_jit_kernel import run_reduction_kernel

    return run_reduction_kernel(*lines, grid, config=config)


def _partitioned(lines, grid, target, levels, config):
    import cupy as cp

    roots = cp.asarray(0.5 - 0.5 * np.cos(np.pi * (np.arange(kernels.ORDER) + 0.5) / kernels.ORDER))
    slopes = lines[1]
    previous = -1.0
    for width, limit in levels:
        indices = cp.flatnonzero((slopes > previous) & (slopes <= limit))
        previous = limit
        if not indices.size:
            continue
        points, bary = kernels.sample_points(grid, width, roots)
        samples = _sum(tuple(v[indices] for v in lines), points, config)
        kernels.interpolate(grid, width, points, bary, samples, target)
    # Narrow lines, including unresolved ones, use the original nodes.
    direct = cp.flatnonzero(slopes > previous)
    if direct.size:
        target += _sum(tuple(v[direct] for v in lines), grid, config)


def try_accumulate(plan, centres, slopes, weights, grid, target, *, config=None):
    """Add sum_j w_j sinc²(a_j (E - E_j)) or decline without writing.

    Source: Feranchuk (2000), finite interaction length, as normalized in
    `finite-time-lineshape`. E and E_j in eV, a_j in rad/eV, nonnegative
    weights in the output density units. A zero slope gives the constant
    w_j. A sharp line is sampled directly. For smooth lines interpolate the
    sum over each interval covering at most five radians per line, using
    the actual (rounded) Chebyshev nodes. No supports or wings are cut.
    Validation: gpu-line-interpolation
    """
    if plan is None:
        return False
    lines = centres, slopes, weights
    if not _compatible(plan, lines, grid, target):
        return False
    levels = plan.for_batch(centres.size)
    if plan.dtype == np.float32 and (not levels or config is None):
        return False
    import cupy as cp

    # Leave extreme finite inputs to the original scorer too. The largest
    # phase here fits FP32, and the square-root margin accommodates the
    # row count and scaled barycentric intermediates in FP64.
    if not bool(
        cp.all(
            (cp.abs(centres) <= 1e12)
            & (slopes <= 1e12)
            & (weights <= np.sqrt(np.finfo(plan.dtype).max))
            & (slopes >= 0)
            & (weights >= 0)
        )
    ):
        return False
    grid = cp.ascontiguousarray(grid)
    lines = tuple(cp.ascontiguousarray(v) for v in lines)
    if levels:
        _partitioned(lines, grid, target, levels, config)
    else:
        target += _sum(lines, grid, config)
    return True
