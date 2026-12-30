"""GPU fixtures and controls. Run standalone to measure an unmodified deployment."""

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from time import perf_counter
from types import FunctionType
from unittest.mock import patch

import numpy as np

from checks.cpu_algorithms.compare import FIXED, WARMUPS, make_case, signature
from checks.thread_pipeline_integration import _digest
from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL, xp
from pyrite._precision import Precision
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import adaptive, block_transport, case_driver, stream_sizing
from pyrite.montecarlo.spectrum import _brem_primary_bands as bands
from pyrite.montecarlo.spectrum.cxr import (
    _batched,
    _kernels,
    _line_tables,
    _per_hkl_reduce,
    _setup,
)
from pyrite.montecarlo.transport import _photon_cuda_kernel, hard_radiative, photon_navigation
from pyrite.validation.check_records import _stamped_revision

CONTINUUM = ("wide-hopg", "wide-silicon", "wide-mos2", "smooth-silicon", "smooth-mos2")
SCENES = (
    *FIXED,
    "quickstart",
    "preview",
    *CONTINUUM,
    "fine",
    "early",
    "late",
    "tight",
    "compound",
    "explicit",
    "boundary",
)
AXIAL = ("axial", "axial-mixture", "axial-deep")
PROBES = ("lines", "continuous", "tables", *AXIAL)
N_RAYS = 65_536


def scene(name):
    """Share #2225's scenarios, plus early and late adaptive controls."""
    if name in CONTINUUM:
        grid, material = name.split("-")
        case = make_case(material)
        histories, nodes = (4096, 3857) if grid == "wide" else (1024, 16385)
        return replace(
            case,
            Ne=histories,
            Ne_brem=histories,
            E_grid_brem=np.linspace(1000.0, case["E0_keV"] * 1000.0, nodes),
        )
    if name == "fine":
        return replace(
            make_case("hopg"),
            Ne=12,
            Ne_brem=12,
            line_grid_policy=None,
            E_grid_line=np.linspace(500.0, 14500.0, 1 << 20),
        )
    if name == "preview":
        return replace(
            make_case("quickstart"), line_grid_policy=None, E_grid_line=np.linspace(100, 14500, 400)
        )
    if name == "compound":
        # Large enough for a different characteristic line grouping if the
        # monitor were allowed to shorten its first launch.
        n = 9072
        rule = Precision(
            target_rse=0.07,
            min_histories=100,
            max_histories=n,
            observables=("cxr", "brem"),
            brem_target_rse=0.07,
            brem_min_histories=100,
            brem_max_histories=n,
        )
        return replace(make_case("mos2"), Ne=n, Ne_brem=n, adaptive_precision=rule.to_dict())
    if name not in ("early", "late", "tight"):
        return make_case(name)
    n = 8192
    precision = Precision(target_rse=0.05, min_histories=200, max_histories=n)
    if name != "late":
        tight = name == "tight"
        precision = replace(
            precision,
            target_rse=0.0001 if tight else 0.05,
            observables=("cxr", "brem"),
            brem_target_rse=0.0001 if tight else 0.15,
            brem_min_histories=200,
            brem_max_histories=n if tight else 1000,
        )
    return replace(make_case("hopg"), Ne=n, Ne_brem=n, adaptive_precision=precision.to_dict())


def _photons(lines):
    from pyrite.montecarlo.transport.photon_cuda import scene_first_interactions_cuda

    rng = np.random.default_rng(331)
    energy = (
        rng.choice([1740.0, 1840.0, 6400.0, 8048.0], N_RAYS)
        if lines
        else rng.uniform(1000.0, 20000.0, N_RAYS)
    )
    origins = np.zeros((N_RAYS, 3))
    directions = rng.normal(size=origins.shape)
    directions[:, 2] = np.abs(directions[:, 2])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    draws = rng.random((N_RAYS, 2))
    layers = [
        (j * 20000.0, (j + 1) * 20000.0, [("C", 0.1)] if j % 2 else [("Si", 0.05)])
        for j in range(12)
    ]
    return lambda: scene_first_interactions_cuda(origins, directions, energy, draws, layers)


def _tables():
    # Stress the reflection-batched builder, including a partial final batch.
    grid = np.geomspace(800.0, 30000.0, 32768)
    hkls = [(h, k, ell) for h in range(1, 9) for k in range(8) for ell in range(8)]

    def build():
        tables = _kernels._reflection_tables("gaas", hkls, grid, 0.48, True)
        return dict(zip(("chi_re", "chi_im", "u_re", "u_im"), tables, strict=True))

    return build


def _axial(name):
    from pyrite.materials.channeling.axial import axial_profile
    from pyrite.montecarlo.channeling import states
    from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
    from pyrite.montecarlo.channeling.axial_mcwf import AxialMCWF

    width, stop, every = (48, 1000, 500) if name == "axial-deep" else (12, 100, 10)
    crystal = axial_profile("silicon", (0, 0, 1))
    loss = axial_dissipator(crystal, 1e6, (1, 1), (width, width))
    potential = crystal.on_grid((1, 1), loss.grid.shape)
    solver = AxialMCWF(loss, 1e6, potential, backend="cuda")
    entry = states.gaussian(waist_ang=0.6)
    if name == "axial-mixture":
        entry = states.mixture([(0.3, entry), (0.7, states.gaussian(waist_ang=0.3))])
    depths = np.arange(0, stop + 1, every)
    return lambda: vars(solver.run(entry, depths, histories=128, seed=17, step_ang=10))


def workload(name, *, fast, phase, seed_offset=0):
    if name in AXIAL:
        return _axial(name), 17
    if name in PROBES:
        return (_tables(), None) if name == "tables" else (_photons(name == "lines"), 331)
    case = scene(name)
    if seed_offset:
        case = replace(case, seed=case["seed"] + seed_offset)
    if fast:
        case = replace(case, math="fast")

    def run():
        if phase == "streamed":
            from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

            return run_case_streamed(case, 250, transport_core="cuda")
        call = runner.run_case if phase == "case" else runner._transport_case
        return call(case, transport_core="cuda", keep_segments_on_device=True)

    return run, case["seed"]


def host_output(out):
    """Copy device results outside the stopwatch. Keep every transported row."""
    if adaptive.STREAMED_ROUTE_KEY in out:
        # On a small card the transport phase can return a request to rerun
        # the full case streamed. The private route contains no trajectories.
        raise RuntimeError(f"Retained transport refused: {out[adaptive.STREAMED_ROUTE_KEY]}")
    for key in ("_recovery_events", "_backend_fallback_reason", "physics_fallbacks"):
        if out.get(key):
            raise RuntimeError(f"Unexpected recovery or fallback in {key}")
    if "adaptive_sampling" in out:
        out = dict(out, adaptive_sampling=adaptive.without_wall_clock(out["adaptive_sampling"]))
    if "segs" in out:
        if not isinstance(out["segs"]["L_ang"], xp.ndarray):
            raise RuntimeError("Expected device trajectories")
        out = {key: out[key] for key in ("segs", "adaptive_sampling") if key in out}

    def host(value):
        if isinstance(value, dict):
            return {key: host(item) for key, item in value.items()}
        if xp is not np and isinstance(value, xp.ndarray):
            return xp.asnumpy(value)
        return value

    if "chi_re" in out:
        # Compare even the broadcast values while holding one host table at a time.
        return {key: _digest(host(value)) for key, value in out.items()}
    return host(out)


def scientific_signature(out):
    """Hash escaped rays with their +inf distance, checking every hit is finite."""
    if "distance_ang" in out and "layer" in out:
        distance = out["distance_ang"]
        if not np.all(np.where(out["layer"] == -1, np.isposinf(distance), np.isfinite(distance))):
            raise ValueError("Invalid photon distance")
        return _digest(out)
    return signature(out)


@contextmanager
def _scalar_axial():
    """Restore per-electron draws, host mixture indices and mask reductions."""
    from pyrite.montecarlo.channeling import _axial_cuda as axial
    from pyrite.montecarlo.channeling import _axial_cuda_jumps as jumps
    from pyrite.montecarlo.channeling import _axial_cuda_rng as rng

    initial = axial.initial_states

    def entries(sampled, weights, rngs):
        if sampled.shape[0] == 1:
            return initial(sampled, weights, rngs)
        return xp.stack([sampled[jumps._choose(r, weights)] for r in rngs])

    def record(cp, batch, steps, step, phase, observable, sums, alive, history, totals, sinks):
        assert observable is axial.density_observable
        for i, target in enumerate(steps):
            batch.advance(target, step, phase, totals, sinks)
            axial._record_jumps(history, i, batch.jumps)
            if bool(batch.live.any()):
                sums[i] = axial._observe(cp, observable, batch, batch.live, sums[i])
            alive[i] += int(batch.live.sum())

    with (
        patch.object(axial, "initial_states", entries),
        patch.object(axial, "record_batch", record),
        patch.object(rng, "random_each", lambda rngs: xp.stack([r.random() for r in rngs])),
    ):
        yield


@cache
def _two_search_kernels():
    """Rebind the old two searches in all three FP32 spectrum launches.

    The audit alone reads CuPy's private JIT function. Each clone has its
    own globals and binary cache. The production kernels are untouched.
    """
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as nodes
    from pyrite.montecarlo.spectrum import brem_jit_kernel as spectrum
    from pyrite.montecarlo.spectrum._brem_interpolate_jit import _bremslib_scaled_scalar

    @jit.rawkernel(device=True)
    def legacy(x, a, b, row, lower, upper, grid, mix, unused):
        left = _bremslib_scaled_scalar(x, a, row, lower, grid)
        right = _bremslib_scaled_scalar(x, b, row, upper, grid)
        return left + mix * (right - left)

    def bind(kernel, *, device=False, **bindings):
        fn = kernel._func
        clone = FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__)
        return jit.rawkernel(device=device)(clone)

    cell = bind(
        spectrum._bremslib_or_fallback_weighted_scalar, device=True, _bremslib_scaled_pair=legacy
    )
    original = nodes.bremslib_spectrum_kernel

    @cache
    def multi(count):
        return bind(original(count), _bremslib_or_fallback_weighted_scalar=cell)

    single = bind(spectrum._bremslib_kernel_1e, _bremslib_or_fallback_weighted_scalar=cell)
    split = bind(nodes._bremslib_split_1e, _bremslib_or_fallback_weighted_scalar=cell)
    return (
        (spectrum, "_bremslib_kernel_1e", single),
        (nodes, "bremslib_spectrum_kernel", multi),
        (nodes, "_bremslib_split_1e", split),
    )


@contextmanager
def earlier_work(name=None):
    """Restore the previous spans, layouts and completion schedule on this build."""
    if name in AXIAL:
        with _scalar_axial():
            yield
        return
    edge = _kernels._accumulate_edge_truncation
    node_tail = _setup._node_tail
    buffers = _setup._spectrum_buffers

    def with_totals(audit, *args, **kwargs):
        if audit is not None:
            audit.pop("_electron_only", None)
        return edge(audit, *args, **kwargs)

    def dense(weights, host):
        active = np.flatnonzero(bands._to_cpu(host))
        end = int(active[-1]) + 1 if active.size else 0
        return weights, xp.asarray([0, end], dtype=np.uint32)

    with (
        ExitStack() as kernels,
        patch.object(stream_sizing, "_device_first_stop", lambda settings, floor: floor),
        patch.object(
            block_transport,
            "_defer_block_photons",
            lambda case, monitor, sink: (
                sink is not None and case.get("pair_production_model") is None
            ),
        ),
        patch.object(_batched, "_accumulate_edge_truncation", with_totals),
        patch.object(_per_hkl_reduce, "_accumulate_edge_truncation", with_totals),
        patch.object(_line_tables, "_compact_potential", lambda _: False),
        patch.object(
            _setup, "_node_tail", lambda req, grid, *, grouped: node_tail(req, grid, grouped=True)
        ),
        patch.object(_setup, "_spectrum_buffers", lambda n, components: buffers(n, True)),
        patch.object(bands, "_fused_band_launch", dense),
        patch.object(photon_navigation, "_rate_energies", lambda values: (values, None)),
    ):
        if REAL == np.float32 and xp is not np and name not in PROBES:
            for module, symbol, value in _two_search_kernels():
                kernels.enter_context(patch.object(module, symbol, value))
        yield


def _spectrum_search_cells(kinetic, energies, available):
    """Rows with BremsLib data, times their positive nodes up through the tip."""
    grid = np.sort(energies[energies > 0])
    tip = kinetic[available > 0] * np.float32(1000.0)
    return int(np.searchsorted(grid, tip, side="right").sum())


@contextmanager
def decision_samples():
    """Hash each observable at the input to each stopping decision, before rounding.

    A changed electron can disappear in the reported moments. Include just
    the folded slice, regardless of the size of its speculative launch. A
    retry replaces discarded measurements at the same decision points.
    """
    records = {}
    fold = adaptive.StoppingMonitor._fold

    def capture(monitor, point):
        for observable, parts in monitor._values.items():
            start = monitor.moments[observable].n
            if start == 0:
                records[observable] = {}
            values = np.concatenate(parts)[: point - start]
            records[observable][point] = _digest(values)
        return fold(monitor, point)

    with patch.object(adaptive.StoppingMonitor, "_fold", capture):
        yield records


@contextmanager
def observed_work(name=None):
    """Count real operations in an untimed run. Never replace their results."""
    from pyrite.montecarlo.spectrum import cxr_jit_kernel
    from pyrite.montecarlo.spectrum.cxr import _fast_device

    counts = Counter()
    with ExitStack() as stack:

        def observe(module, name, report):
            original = getattr(module, name)

            def observed(*args, **kwargs):
                result = original(*args, **kwargs)
                counts.update(report(args, result))
                return result

            stack.enter_context(patch.object(module, name, observed))

        if name in AXIAL:
            from pyrite.montecarlo.channeling import _axial_cuda_jumps as jumps
            from pyrite.montecarlo.channeling import _axial_cuda_rng as rng

            observe(rng, "_DRAW", lambda a, _: dict(draw_launches=1))
            observe(rng, "_DRAW_EACH", lambda a, _: dict(draw_launches=1))
            observe(jumps, "_CATEGORICAL", lambda a, _: dict(categorical_launches=1))
            yield counts
            return
        if name == "explicit":
            from pyrite.montecarlo.spectrum.cxr import _node_window_cuda

            observe(_node_window_cuda, "_kernel", lambda a, _: {a[0]: 1})
        if REAL == np.float64:
            from pyrite.montecarlo.spectrum import _brem_fast_grid, _brem_fp64_fused

            def spectrum(args, _):
                if args[7] is not None:
                    return {}
                nodes = args[4][0].size
                return dict(continuum_nodes=nodes, continuum_cells=args[3][0].size * nodes)

            observe(_brem_fp64_fused, "_score", spectrum)
            observe(
                _brem_fast_grid,
                "try_device_spectrum",
                lambda _, out: dict(sampled_continua=1) if out is not None else {},
            )
        if REAL == np.float32 and name and name.startswith("wide-"):
            from pyrite.montecarlo.spectrum import brem_jit_kernel as spectrum

            launches = _two_search_kernels()
            legacy = all(getattr(module, symbol) is kernel for module, symbol, kernel in launches)
            original = spectrum.run_bremslib_brem_reduction_kernel

            def measure_searches(*args, **kwargs):
                if kwargs.get("band_weights") is None:
                    cells = _spectrum_search_cells(*(xp.asnumpy(args[k]) for k in (0, 9, 15)))
                    counts["continuum_searches"] += (2 if legacy else 1) * cells
                return original(*args, **kwargs)

            stack.enter_context(
                patch.object(spectrum, "run_bremslib_brem_reduction_kernel", measure_searches)
            )

        def transport(args, out):
            return dict(histories=args[1], blocks=1, rows=out["L_ang"].size)

        def flight(args, out):
            rates, mu, _, _, ids = out
            return dict(rate_rows=len(mu), rate_bytes=rates.nbytes + mu.nbytes + ids.nbytes)

        def tables(args, out):
            return dict(
                table_bytes=sum(
                    a.size * a.itemsize if a.strides[-1] else a.shape[0] * a.itemsize for a in out
                )
            )

        def tail(args, out):
            if out is None:
                return {}
            return dict(
                tail_host_bytes=out._dep.nbytes + out._direct.nbytes,
                tail_device_bytes=out.correction.nbytes,
            )

        def band(args, out):
            start, stop = xp.asnumpy(out[1])
            return dict(band_span=int(stop - start), grid_nodes=len(out[0]))

        def monitor(args, out):
            obj, start, stop, _ = args
            return {f"monitor_{'+'.join(obj.settings.observables)}": stop - start}

        def prefix(args, out):
            if out is None:
                return {}
            return dict(reused_histories=out["Ne"], reused_rows=out["electron_id"].size)

        def fast(args, used):
            if not used:
                return {}
            return dict(fast_batches=1, fast_full_cells=args[1].size * args[4].size)

        observe(case_driver, "simulate_trajectories", transport)
        observe(block_transport, "_retained_device_prefix", prefix)
        observe(adaptive.StoppingMonitor, "on_block", monitor)
        observe(
            hard_radiative,
            "complete_hard_radiative_events",
            lambda a, _: dict(completions=1, completion_rows=a[0]["hard_radiative_k_eV"].size),
        )
        observe(_kernels, "_edge_tail_sums", lambda a, _: dict(edge_rows=a[0].size))
        for owner in (_batched, _per_hkl_reduce):
            observe(
                owner, "_sincsq_lineshape", lambda a, _: dict(dense_cells=a[0].size * a[1].size)
            )
        observe(
            cxr_jit_kernel,
            "run_reduction_kernel",
            lambda a, _: dict(jit_cells=a[0].size * a[3].size),
        )
        observe(_kernels, "fill_tables_in_batches", tables)
        observe(_setup, "_node_tail", tail)
        observe(
            _setup,
            "_spectrum_buffers",
            lambda a, out: dict(output_buffer_bytes=sum(b.nbytes for b in out if b is not None)),
        )
        observe(_fast_device, "try_accumulate", fast)
        observe(_fast_device, "_sum", lambda a, _: dict(fast_cells=a[0][0].size * a[1].size))
        observe(_photon_cuda_kernel, "_material_rates", flight)
        observe(bands, "_fused_band_launch", band)
        yield counts


def reference(name, phase):
    """Record three warm unpaired controls on the actual parent revision."""
    call, seed = workload(name, fast=False, phase=phase)
    samples = []
    digest = None
    for i in range(-WARMUPS, 3):
        BACKEND.synchronize()
        start = perf_counter()
        result = call()
        BACKEND.synchronize()
        elapsed = (perf_counter() - start) * 1e3
        if i >= 0:
            measured = scientific_signature(host_output(result))
            if digest is not None and digest != measured:
                raise RuntimeError(f"Unstable reference for {name}")
            digest = measured
            samples.append(round(elapsed, 4))
        del result
    return dict(
        phase=phase, case=name, seed=seed, warmups=WARMUPS, times_ms=samples, signature=digest
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=SCENES + PROBES)
    parser.add_argument("--phase", default="case", choices=("case", "transport", "streamed"))
    args = parser.parse_args()
    if args.phase != "case" and set(args.cases) & set(PROBES):
        parser.error("standalone probes require --phase case")
    revision = _stamped_revision(Path.cwd())
    if not revision or revision != os.environ.get("CODE_SHA") or revision.endswith("-dirty"):
        raise RuntimeError("Run from the root of the pinned reference deployment")
    if BACKEND.name not in CUPY_BACKENDS or BACKEND.name != os.environ.get("PYRITE_MC_BACKEND"):
        raise RuntimeError("Select and verify a CUDA or ROCm backend")
    if os.environ.get("PYRITE_MATH") != "reproducible":
        raise RuntimeError("The reference uses PYRITE_MATH=reproducible")
    for name in args.cases:
        record = dict(
            revision=revision,
            job=os.environ.get("SLURM_JOB_ID"),
            device=str(BACKEND.device),
            backend=BACKEND.name,
            real=np.dtype(REAL).name,
            transport=os.environ["PYRITE_MC_TRANSPORT_PRECISION"],
            **reference(name, args.phase),
        )
        print("GPU_MAIN", json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
