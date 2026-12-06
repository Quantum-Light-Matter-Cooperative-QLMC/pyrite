"""Compare axial CPU FFT workspaces at equal cache residency (#1797).

The FFT and depth-step replacements are scoped to these standalone fixtures.
They have no user callbacks that could retain overwritten arrays.
"""

import argparse
import cProfile
import json
import os
import pstats
import resource
import sys
import tracemalloc
from contextlib import nullcontext
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import scipy
from scipy import fft

from pyrite.materials.channeling.axial import axial_profile
from pyrite.montecarlo.channeling import (
    AxialEnergyMCWFOptions,
    IncidentEnergyEnsemble,
    axial_energy_mcwf,
)
from pyrite.montecarlo.channeling import axial_mcwf as mc
from pyrite.montecarlo.channeling.axial_dissipator import axial_dissipator
from pyrite.montecarlo.channeling.axial_energy_mcwf import _EnergySolvers
from pyrite.montecarlo.channeling.axial_propagation import AxialPropagationConfig
from pyrite.montecarlo.channeling.states import gaussian


def forward(x):
    return fft.fft2(x, axes=(-2, -1), workers=-1, overwrite_x=True)


def inverse(x):
    return fft.ifft2(x, axes=(-2, -1), workers=-1, overwrite_x=True)


def prepare_ferrite(phase):
    from _pyrite_ferrite import QuantumAxialStep

    workspace = QuantumAxialStep(np.ascontiguousarray(phase))

    def advance(lagged, full):
        workspace.step(lagged, full)
        return lagged

    return advance


def arm(mode):
    if mode == "native":
        return patch.object(mc, "_prepare_cpu_step", prepare_ferrite)
    if mode == "overwrite":
        return patch.multiple(mc, _fft2=forward, _ifft2=inverse)
    return nullcontext()


def same_result(a, b):
    errors = {}
    cols = (
        ("density_per_ang2", "surviving", "surviving_by_bin", "bin_counts")
        if hasattr(a, "bin_counts")
        else ("observables", "surviving", "sink_depths_ang", "jump_history")
    )
    for col in cols:
        v, w = getattr(a, col), getattr(b, col)
        if isinstance(v, dict):
            for k in v:
                np.testing.assert_array_equal(v[k], w[k])
        elif col in {"density_per_ang2", "observables"}:
            np.testing.assert_allclose(v, w, rtol=1e-11, atol=1e-11)
            errors[col] = float(np.max(np.abs(v - w)))
        else:
            np.testing.assert_array_equal(v, w)
    assert a.jumps == b.jumps
    return errors


def timed(call):
    wall, cpu = perf_counter(), process_time()
    r = call()
    return (perf_counter() - wall, process_time() - cpu), r


def profile(call):
    prof = cProfile.Profile()
    prof.runcall(call)
    names = {
        "_solver",
        "_run_cpu",
        "_half_kinetic",
        "_sample_components",
        "_observe",
        "_jump",
        "axial_dissipator",
        "_tds_terms",
        "_fft2",
        "_ifft2",
        "c2c",
        "axial_profile",
        "entry_for",
    }
    stats = pstats.Stats(prof)
    by_name = {loc[2]: (v[1], v[3], v[2]) for loc, v in stats.stats.items() if loc[2] in names}
    top = sorted(((v[2], loc[2]) for loc, v in stats.stats.items()), reverse=True)[:8]
    return dict(total=stats.total_tt, functions=by_name, exclusive=top)


def memory(call, mode):
    with arm(mode):
        tracemalloc.start()
        result = call()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del result
        return peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def measure(call, repeats, candidate):
    modes = ("current", candidate)
    pairs = []
    cold, a = timed(call)
    with arm(candidate):
        _, b = timed(call)
    errors = same_result(a, b)
    del a, b
    for i in range(repeats):
        pair = [None, None]
        for mode in (i % 2, 1 - i % 2):
            with arm(modes[mode]):
                pair[mode], r = timed(call)
            del r
        pairs.append(pair)
    return dict(
        cold=cold,
        pairs=pairs,
        errors=errors,
        base_profile=profile(call),
        memory=[memory(call, mode) for mode in modes],
    )


def cache_probe(call, candidate):
    seen = []
    original = _EnergySolvers.get

    def measured(self, energy):
        miss = energy not in self._cached
        if miss:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        r = original(self, energy)
        if miss:
            current, peak = tracemalloc.get_traced_memory()
            seen.append((energy, len(self._cached), current - before, peak - before))
        return r

    per_arm = []
    for mode in ("current", candidate):
        tracemalloc.start()
        with patch.object(_EnergySolvers, "get", measured), arm(mode):
            call()
        tracemalloc.stop()
        per_arm.append(seen[:])
        seen.clear()
    assert [x[:2] for x in per_arm[0]] == [x[:2] for x in per_arm[1]]
    return per_arm


def run_caller(shape, steps, repeats, candidate):
    beam = IncidentEnergyEnsemble(1e6, energy_spread_frac=0.01, order=3)
    cfg = AxialPropagationConfig(
        mode="mcwf",
        kinetic_energy_eV=1e6,
        shape=shape,
        depths_ang=(0.0, 5.0 * steps, 10.0 * steps),
        step_ang=10.0,
    )
    options = AxialEnergyMCWFOptions(histories=24, seed=17, chunk_size=8, max_cached_solvers=3)
    energies = np.tile([990000.0, 1000000.0, 1010000.0], 8)

    def caller():
        return axial_energy_mcwf(beam, cfg, options=options, electron_energies_eV=energies)

    data = measure(caller, repeats, candidate)
    data["cache"] = cache_probe(caller, candidate)
    assert [entry[1] for entry in data["cache"][0]] == [1, 2, 3]
    r = caller()
    np.testing.assert_array_equal(r.bin_counts, [8, 8, 8])
    data["result"] = dict(bins=r.bin_counts.tolist(), jumps=r.jumps, survival=r.surviving.tolist())
    return data


def run_direct(shape, batch, repeats, candidate):
    crystal = axial_profile("silicon", (0, 0, 1), 293.15)
    solver = mc.AxialMCWF(
        axial_dissipator(crystal, 1e6, (1, 1), shape), 1e6, crystal.on_grid((1, 1), shape)
    )
    entry = gaussian(waist_ang=0.25)

    def direct():
        return solver.run(
            entry, (0.0, 500.0, 1000.0), batch, seed=17, step_ang=10.0, batch_size=batch
        )

    data = measure(direct, repeats, candidate)
    r = direct()
    data["result"] = dict(jumps=r.jumps, survival=r.surviving.tolist())
    return data


def run_step(shape, batch, repeats, candidate):
    rng = np.random.default_rng(17)
    phase = np.exp(-1j * rng.random(shape))
    full = np.exp(-1j * rng.random((batch, *shape)))
    initial = np.ascontiguousarray(rng.normal(size=full.shape) + 1j * rng.normal(size=full.shape))
    steps = 100

    with arm(candidate):
        plan_setup = [timed(lambda: mc._prepare_cpu_step(phase))[0] for _ in range(repeats + 1)]

    def one_run(mode):
        with arm(mode):
            advance = mc._prepare_cpu_step(phase)
            lagged = initial.copy()

            def propagate():
                nonlocal lagged
                for _ in range(steps):
                    lagged = advance(lagged, full)
                return lagged

            return timed(propagate)

    _, base = one_run("current")
    _, experimental = one_run(candidate)
    np.testing.assert_allclose(experimental, base, atol=1e-11, rtol=1e-11)
    pairs = []
    for i in range(repeats):
        pair = [None, None]
        for mode in (i % 2, 1 - i % 2):
            pair[mode], _ = one_run(("current", candidate)[mode])
        pairs.append(pair)
    buffer_bytes = None
    if candidate == "native":
        from _pyrite_ferrite import QuantumAxialStep

        buffer_bytes = QuantumAxialStep(phase).buffer_bytes
    return dict(
        steps=steps,
        pairs=pairs,
        plan_setup=plan_setup,
        explicit_bytes=buffer_bytes,
        max_error=float(np.max(np.abs(experimental - base))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("caller", "direct", "step"))
    parser.add_argument("grid", type=int, help="square grid side length")
    parser.add_argument("work", type=int, help="caller depth steps or batch size")
    parser.add_argument("--repeats", type=int, default=9, help="number of warm pairs")
    parser.add_argument("--candidate", choices=("overwrite", "native"), default="overwrite")
    args = parser.parse_args()
    print(
        dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            cpus=os.cpu_count(),
            affinity=sorted(os.sched_getaffinity(0)),
        ),
        flush=True,
    )
    run = {"caller": run_caller, "direct": run_direct, "step": run_step}[args.mode]
    print(
        json.dumps(run((args.grid, args.grid), args.work, args.repeats, args.candidate)), flush=True
    )


if __name__ == "__main__":
    main()
