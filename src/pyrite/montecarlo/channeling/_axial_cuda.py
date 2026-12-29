"""Memory-admitted CUDA axial MCWF propagation and recorded reductions.

Wavefunctions and jump data remain on device; Python receives scalar control
and indices. Callbacks opt in with ``cuda_compatible = True`` and consume and
return CuPy arrays. No implicit host callback adapter is provided.
Validation: cr-axial-realspace-propagation
Validation: cr-axial-realspace-dissipator
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..._backend import BackendResourceError, select_cupy_backend
from .._resources import admitted_chunk, resolve_resource_policy
from .axial_mcwf import (
    BATCH,
    AxialMCWFResult,
    _depth_steps,
    _record_jumps,
    _sample_components,
    density_observable,
)

# Limit speculative storage and wasted FFTs when a threshold crosses mid-block.
_CHECK_STEPS = 8
# Replay each speculative block as one CUDA graph (eager fallback if capture fails).
_GRAPHS = True


@cache
def _step_kernels(cp):
    """Per-step norm and threshold test as two launches instead of eight.

    ``|z|`` then square, as ``cp.abs(z) ** 2``; only the summation order differs.
    """
    norm = cp.ReductionKernel(
        "complex128 z, float64 area, float64 cells",
        "float64 norm",
        "abs(z) * abs(z)",
        "a + b",
        "norm = a * area / cells",
        "0",
        "pyrite_axial_norm",
    )
    crossed = cp.ElementwiseKernel(
        "float64 norm, bool live, float64 threshold",
        "bool crossed",
        "crossed = live && norm <= threshold",
        "pyrite_axial_crossed",
    )
    return norm, crossed


def _callback_check(observable, hook):
    for name, callback in (("observable", observable), ("jump_hook", hook)):
        if callback is not None and callback is not density_observable:
            if not getattr(callback, "cuda_compatible", False):
                raise ValueError(
                    f"CUDA {name} must declare cuda_compatible=True and use CuPy arrays"
                )


def _hook(cp, hook, electron, state, tilt, area):
    if hook is None or state is None:
        return state
    out = hook(electron, state, tilt)
    if out is None:
        return None
    if not isinstance(out, cp.ndarray):
        raise TypeError("CUDA jump_hook must return a CuPy array or None")
    norm = cp.sum(cp.abs(out) ** 2) * area
    if out.shape != state.shape or not bool(cp.isfinite(norm) & (norm > 0)):
        raise ValueError("jump_hook must return a finite nonzero state of the grid shape")
    return out / cp.sqrt(norm)


def _observe(cp, observable, batch, rows, total):
    states = cp.fft.ifft2(batch.lagged[rows] * batch.half[rows], axes=(-2, -1))
    states /= cp.sqrt(cp.sum(cp.abs(states) ** 2, axis=(1, 2)) * batch.area)[:, None, None]
    if observable is density_observable:
        value = cp.sum(cp.abs(states) ** 2, axis=0)
        return value if total is None else total + value
    full = isinstance(rows, slice)
    tilts = batch.device_tilts
    if hasattr(observable, "prepare_batch") or hasattr(observable, "sum_batch"):
        # A callback can keep or mutate the copy formerly made by boolean indexing.
        batch_tilts = tilts.copy() if full else tilts[rows]
        if hasattr(observable, "prepare_batch"):
            return observable.prepare_batch(states, batch_tilts, total)
        value = observable.sum_batch(states, batch_tilts)
        return value if total is None else total + value
    indices = range(batch.live_count) if full else cp.asnumpy(rows)
    for b, state in zip(indices, states, strict=True):
        value = observable(state, tilts[b])
        if not isinstance(value, cp.ndarray):
            raise TypeError("CUDA observable must return a CuPy array")
        total = value.copy() if total is None else total + value
    return total


def device_static_bytes(solver) -> int:
    """Resident device bytes of one solver's uploaded dissipator and jump scratch.

    Energy-dependent: TDS base spectra, phase spectra and grid tables differ by
    kinetic energy, so callers caching several energies reserve each one.
    Device TDS caches are per element, not per supercell image.
    """
    cells = int(np.prod(solver.grid.shape))
    d = solver.dissipator
    static = sum(v.nbytes for v in vars(d).values() if isinstance(v, np.ndarray))
    static += sum(v.nbytes for v in d.phase_spectra.values())
    # Fixed device spectra/scratch: fine-grid TDS coefficients, rejection GEMMs,
    # per-element spectra and potential.
    static += cells * 16 * 48 + 131 * 131 * 8 * 4
    static += len(d.phase_spectra) * (
        cells * 16 * 12 + 15 * 131**2 + 131 * sum(solver.grid.shape) * 32
    )
    return static


def _admit(
    solver,
    backend,
    batch_size,
    budget,
    depths,
    observable,
    component_count,
    *,
    reserved_bytes=0,
):
    """Admitted batch size; ``reserved_bytes`` holds other resident device solvers."""
    cp = backend.xp
    policy = resolve_resource_policy(backend)
    available = int(cp.cuda.runtime.memGetInfo()[0])
    limit = min(available // 2, policy.device_budget_bytes or available // 2)
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("memory_budget_bytes must be a positive integer")
        limit = min(limit, budget)
    cells = int(np.prod(solver.grid.shape))
    # Recorded density and sampled entry components; FFT workspace receives a
    # factor of two over the live complex128 arrays. Admission fails before upload.
    # Sums, divided values and final stack coexist during finalization.
    fixed = device_static_bytes(solver) + int(reserved_bytes)
    fixed += cells * (16 * component_count + 24 * depths)
    fixed += 3 * int(getattr(observable, "recording_bytes", 0))
    fixed += int(getattr(observable, "scratch_bytes", 0))
    if limit <= fixed:
        raise BackendResourceError(
            "axial CUDA memory budget cannot admit immutable data and scratch"
        )
    return admitted_chunk(
        requested_chunk=batch_size,
        bins=cells,
        itemsize=16,
        budget_bytes=limit - fixed,
        intermediates=12 + _CHECK_STEPS,
        minimum_chunk=1,
    )


def run_cuda(
    solver,
    entry,
    depths_ang,
    histories,
    *,
    seed,
    step_ang,
    tilt_rad,
    observable,
    jump_hook,
    batch_size,
    memory_budget_bytes,
):
    """Execute CUDA MCWF; returned result owns NumPy arrays only."""
    _callback_check(observable, jump_hook)
    steps = _depth_steps(depths_ang, histories, step_ang)
    backend = select_cupy_backend()
    cp = backend.xp
    components = _sample_components(solver.grid, entry)
    size_limit = _admit(
        solver,
        backend,
        batch_size or BATCH,
        memory_budget_bytes,
        steps.size,
        observable,
        len(components),
    )
    from ._axial_cuda_jumps import electron_rng

    device = device_jumps(solver)
    weights = cp.asarray([float(w) for w, _ in components])
    sampled = cp.asarray(np.stack([s for _, s in components]))
    phase = potential_phase(cp, solver, step_ang)
    base_tilt = (solver.momentum * tilt_rad[0], solver.momentum * tilt_rad[1])
    sums = [None] * len(steps)
    alive = np.zeros(len(steps))
    sinks = []
    jumps = {"tds": 0, "sink": 0, "electronic": 0}
    history = {kind: np.zeros(steps.size, dtype=np.int64) for kind in jumps}
    absorbed = 0
    for start in range(0, histories, size_limit):
        ids = range(start, min(start + size_limit, histories))
        rngs = [electron_rng(seed, e) for e in ids]
        batch = _Batch(
            device,
            initial_states(sampled, weights, rngs),
            rngs,
            ids,
            step_ang,
            [base_tilt] * len(rngs),
            jump_hook,
        )
        absorbed += batch.absorbed
        record_batch(
            cp, batch, steps, step_ang, phase, observable, sums, alive, history, jumps, sinks
        )
        absorbed += batch.absorbed_after_entry
    if jump_hook is not None:
        jumps["absorbed"] = absorbed
    if hasattr(observable, "flush"):
        observable.flush()
    template = next((s for s in sums if s is not None), None)
    if template is None:
        template = (
            cp.abs(sampled[0]) ** 2
            if observable is density_observable
            else observable(sampled[0], base_tilt)
        ) * 0
    values = cp.stack([(s if s is not None else template * 0) / histories for s in sums])
    return AxialMCWFResult(
        steps * step_ang,
        cp.asnumpy(values),
        alive / histories,
        np.asarray(sinks),
        jumps,
        int(histories),
        history,
    )


def device_jumps(solver):
    """Upload one solver's immutable dissipator and rates to the device."""
    from ._axial_cuda_dissipator import DeviceDissipator
    from ._axial_cuda_jumps import DeviceJumps

    return DeviceJumps(solver, DeviceDissipator(solver.dissipator))


def potential_phase(cp, solver, step_ang):
    """Device potential factor of one split step, prescaled by the unscaled IFFT."""
    phase = cp.exp(-1j * step_ang * cp.asarray(solver._complex_potential) / solver.hbar_v)
    # The step's inverse FFT is unscaled; apply its 1/n here once, not per step.
    phase /= phase.size
    return phase


def initial_states(sampled, weights, rngs):
    """Entry component of each electron, drawn at its stream's first address."""
    cp = __import__("cupy")
    if sampled.shape[0] == 1:
        # A one-component categorical draw is always index zero; reserve
        # its scalar address exactly as the general sampler does.
        for rng in rngs:
            rng.counter = 1
        return cp.broadcast_to(sampled[0], (len(rngs), *sampled.shape[1:])).copy()
    from ._axial_cuda_jumps import choose_each

    return sampled[choose_each(rngs, weights)]


def record_batch(cp, batch, steps, step_ang, phase, observable, sums, alive, history, jumps, sinks):
    """Advance one admitted batch through every depth, adding raw sums in place."""
    # Rows can leave but never rejoin. Reuse one ordered gather until a loss.
    count = batch.live.size
    rows = slice(None)
    for index, target in enumerate(steps):
        batch.advance(target, step_ang, phase, jumps, sinks)
        _record_jumps(history, index, batch.jumps)
        if not batch.live_count:
            continue
        if batch.live_count != count:
            count = batch.live_count
            rows = cp.flatnonzero(batch.live)
        sums[index] = _observe(cp, observable, batch, rows, sums[index])
        alive[index] += count


class _StepGraphs:
    """Captured speculative step blocks writing fixed buffers.

    The eager block's FFT configuration and kernels, so replay is bitwise
    identical; one graph launch replaces ~10 kernel launches per step.
    """

    def __init__(self, cp, batch, phase, checks):
        get_fft_plan = __import__("cupyx.scipy.fft", fromlist=["get_fft_plan"]).get_fft_plan
        shape = batch.lagged.shape
        self.cp, self.batch, self.phase = cp, batch, phase
        self.states = cp.empty((checks, *shape), dtype=complex)
        self.norms = cp.empty((checks, shape[0]))
        self.crossings = cp.empty((checks, shape[0]), dtype=bool)
        self.work = cp.empty(shape, dtype=complex)
        self.real = cp.empty(shape, dtype=complex)
        self.plan = get_fft_plan(self.work, axes=(-2, -1))
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.graphs = {}
        self._steps(1)  # compile kernels and plan outside capture

    def _steps(self, count):
        cp, batch = self.cp, self.batch
        from cupy.cuda import cufft

        norm_kernel, crossed_kernel = _step_kernels(cp)
        cells = float(batch.lagged[0].size)
        source = batch.lagged
        for j in range(count):
            cp.multiply(source, batch.full, out=self.work)
            self.plan.fft(self.work, self.real, cufft.CUFFT_INVERSE)
            cp.multiply(self.phase, self.real, out=self.real)
            self.plan.fft(self.real, self.states[j], cufft.CUFFT_FORWARD)
            norm_kernel(self.states[j], batch.area, cells, axis=(1, 2), out=self.norms[j])
            crossed_kernel(self.norms[j], batch.live, batch.thresholds, self.crossings[j])
            source = self.states[j]

    def run(self, count):
        """Advance ``count`` speculative steps; return host crossings."""
        if count not in self.graphs:
            with self.stream:
                self.stream.begin_capture()
                try:
                    self._steps(count)
                finally:
                    graph = self.stream.end_capture()
            self.graphs[count] = graph
        self.graphs[count].launch(stream=self.cp.cuda.Stream.null)
        return self.cp.asnumpy(self.crossings[:count])


class _Batch:
    """Admitted electrons advanced together; ``ids`` are their global IDs.

    ``rngs[b]`` is electron ``ids[b]``'s own stream and ``tilts[b]`` its carrier
    tilt [1/angstrom]; batch membership never changes a stream's addresses.
    """

    def __init__(self, device, phi, rngs, ids, step, tilts, hook):
        self.device = device
        self.cp = cp = __import__("cupy")
        self.ids, self.step, self.hook = list(ids), 0, hook
        self.jumps = {"tds": 0, "sink": 0, "electronic": 0}
        self.rngs = rngs
        size = len(rngs)
        self.area = device.grid.cell_area_ang2
        phi /= cp.sqrt(cp.sum(cp.abs(phi) ** 2, axis=(1, 2)) * self.area)[:, None, None]
        self.tilts = list(tilts)
        self.device_tilts = cp.asarray(np.asarray(self.tilts, dtype=float).reshape(size, 2))
        self.live = cp.ones(size, dtype=bool)
        self.live_count = size
        if hook is not None:
            for b in range(size):
                kept = _hook(cp, hook, self.ids[b], phi[b], self.tilts[b], self.area)
                self.live[b] = kept is not None
                self.live_count -= int(kept is None)
                phi[b] = 0 if kept is None else kept
        self.absorbed = size - self.live_count
        self.absorbed_after_entry = 0
        if len(set(self.tilts)) == 1:
            self.half = cp.broadcast_to(device._half_kinetic(self.tilts[0], step), phi.shape).copy()
        else:
            self.half = cp.stack([device._half_kinetic(t, step) for t in self.tilts])
        self.full = self.half**2
        from ._axial_cuda_rng import random_each

        self.thresholds = random_each(self.rngs)
        self.lagged = cp.fft.fft2(phi, axes=(-2, -1)) * self.half.conj()

    def advance(self, target, step_ang, phase, jumps, sinks):
        cp = self.cp
        # Large ensembles cross thresholds often; avoid replaying many large
        # FFTs for a rare opportunity to combine host checks.
        checks = min(_CHECK_STEPS, max(1, BATCH // len(self.live)))
        graphs = self._graphs(phase, checks)
        norm_kernel, crossed_kernel = _step_kernels(cp)
        cells = float(self.lagged[0].size)
        while self.step < target and self.live_count:
            count = min(checks, target - self.step)
            if graphs is not None:
                crossed = graphs.run(count)
                events = np.flatnonzero(crossed.any(axis=1))
                index = int(events[0]) if events.size else count - 1
                cp.copyto(self.lagged, graphs.states[index])  # buffers stay fixed
                self.step += index + 1
                for b in np.flatnonzero(crossed[index]):
                    self.jump(int(b), graphs.norms[index][b], step_ang, jumps, sinks)
                continue
            states, norms = [], []
            crossings = cp.empty((count, len(self.live)), dtype=bool)
            for j in range(count):
                # Do not mutate snapshots: a jump rolls the whole batch back
                # to its first crossing. Speculation consumes no RNG draws.
                self.lagged = cp.fft.fft2(
                    phase * cp.fft.ifft2(self.lagged * self.full, axes=(-2, -1), norm="forward"),
                    axes=(-2, -1),
                )
                norm = norm_kernel(self.lagged, self.area, cells, axis=(1, 2))
                states.append(self.lagged)
                norms.append(norm)
                crossed_kernel(norm, self.live, self.thresholds, crossings[j])
            crossed = cp.asnumpy(crossings)
            events = np.flatnonzero(crossed.any(axis=1))
            index = int(events[0]) if events.size else len(states) - 1
            self.lagged = states[index]
            self.step += index + 1
            for b in np.flatnonzero(crossed[index]):
                self.jump(int(b), norms[index][b], step_ang, jumps, sinks)

    def _graphs(self, phase, checks):
        """Per-batch step graphs, or ``None`` for the eager block."""
        # Single-step blocks measured no faster as graphs (one launch saved per sync).
        if not _GRAPHS or checks < 2 or not hasattr(self.cp, "cuda"):
            return None
        key = (id(phase), checks)
        if getattr(self, "_graph_key", None) != key:
            self._graph_key = key
            try:
                self._step_graphs = _StepGraphs(self.cp, self, phase, checks)
            except self.cp.cuda.runtime.CUDARuntimeError:
                self._step_graphs = None
        return self._step_graphs

    def jump(self, b, norm, step_ang, jumps, sinks):
        cp = self.cp
        state = cp.fft.ifft2(self.lagged[b] * self.half[b]) / cp.sqrt(norm)
        kind, state, self.tilts[b] = self.device._jump(state, self.tilts[b], self.rngs[b])
        jumps[kind] += 1
        self.jumps[kind] += 1
        if kind == "sink":
            sinks.append(self.step * step_ang)
        elif kind == "electronic":
            self.device_tilts[b] = cp.stack([cp.asarray(v) for v in self.tilts[b]])
            self.half[b] = self.device._half_kinetic(self.tilts[b], step_ang)
            self.full[b] = self.half[b] ** 2
        kept = _hook(cp, self.hook, self.ids[b], state, self.tilts[b], self.area)
        self.absorbed_after_entry += int(kept is None) - int(kind == "sink")
        if kept is None:
            self.live[b] = False
            self.live_count -= 1
            self.lagged[b] = 0
        else:
            self.lagged[b] = cp.fft.fft2(kept) * self.half[b].conj()
            self.thresholds[b] = self.rngs[b].random()
