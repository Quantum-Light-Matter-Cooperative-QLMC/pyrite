"""Matched warm selection and continuum correction on frozen FP64 transport.

Run remotely in the NVIDIA or AMD environment with PYRITE_FP64=1. The runs
share one staged trajectory population per workload, use the production FP64
dispatch thresholds, and alternate the scalar/paired order after warming each.
Both arms pin ``PYRITE_BREM_FP64_FUSED=fp64``: the paired kernel is all-FP64,
while ``auto`` scalar shares can use FP32 escape (#1634). Use ``--profile``
to verify the production paired route separately and time its staging and
device phases after the uninstrumented runs. Use ``--probe`` on thick W or
HOPG to freeze the first admitted pair without running line selection, compare
both baseline spectra to scalar FP64, and time nonphysical cost ablations.
Use ``--screen`` to compare shallow escape and B1 node coefficients separately,
including their admission or preparation costs in the timed scorer call.
Use ``--qualify-prepared`` for complete-case parity, with optional adaptive
precision and a shared frozen realization on the kinematic-ceiling line band.
"""

import argparse
import json
import os
import runpy
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

WORKLOADS = {
    # (material, keV, angstrom, histories), from the #1566/#1573 probes
    "thick-w": ("tungsten", 1000.0, 1e7, 128),
    "zero-share-hbn": ("hbn", 5000.0, 1e7, 512),
    "thin-hopg": ("hopg", 30.0, 5000.0, 4096),
}


def timed(backend, evaluate):
    backend.synchronize()
    start = perf_counter()
    value = evaluate()
    backend.synchronize()
    return value, perf_counter() - start


def compare(reference, candidate):
    """Use the #1566 FP64 evidence tolerance and exact discrete equality."""
    if isinstance(reference, dict):
        assert candidate.keys() == reference.keys()
        for key, value in reference.items():
            compare(value, candidate[key])
    elif isinstance(reference, (tuple, list)):
        for left, right in zip(reference, candidate, strict=True):
            compare(left, right)
    elif isinstance(reference, (float, np.floating)):
        np.testing.assert_allclose(candidate, reference, rtol=2e-10, atol=1e-30)
    else:
        assert candidate == reference


def profile_pair(arm, synchronize, expected_launches):
    from pyrite import _gpu_phases as gp
    from pyrite.montecarlo.runner._selection_profile import selection_profile

    os.environ["PYRITE_BREM_FP64_FUSED"] = "auto"
    try:
        _, warm = arm(True)
        assert bool(warm["batch"]["launches"]) == bool(expected_launches)
        if expected_launches:
            assert warm["dispatch"]["p0_pair_baseline_calls"] > 0
        with selection_profile(synchronize=synchronize) as selection:
            _, selection_metrics = arm(True)
        with gp.phase_timing(capacity=8192) as recorder:
            _, device_metrics = arm(True)
            records = recorder.resolve()
    finally:
        os.environ["PYRITE_BREM_FP64_FUSED"] = "fp64"

    return {
        "auto": warm,
        "selection": selection,
        "selection_metrics": selection_metrics,
        "device_phases": gp.PhaseRecorder.summary(records),
        "device_metrics": device_metrics,
        "dropped_records": recorder.dropped,
    }


def _capture_pair(continuum, case):
    """Return the exact covered scoring arguments of one adjacent production shell pair."""
    from itertools import pairwise
    from unittest.mock import patch

    from pyrite.montecarlo.runner.reflection_cutoff import iter_reflection_shells
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum._selection_share_batch import share_batch_scope

    captured = []
    original = fused._score_share_pair

    def capture(*args):
        captured.append(args)
        return original(*args)

    selection = case["reflection_selection"]
    shells = iter_reflection_shells(
        case["crystal"], float(case["B_ang2"]), float(selection["g_max_invang"]),
        float(selection["shell_width_invang"]),
    )  # fmt: skip
    with patch.object(fused, "_score_share_pair", new=capture):
        for (lo, first), (hi, second) in pairwise(shells):
            left = continuum._share_tables(None, first)
            right = continuum._share_tables(None, second)
            if left is None or right is None:
                continue
            with share_batch_scope(lambda right=right: right):
                continuum._yield(None, left, True)
            if captured:
                if len(captured) != 1:
                    raise RuntimeError("paired-kernel probe requires a single retained score")
                return captured[0], [lo, hi]
    raise RuntimeError("no covered adjacent shell pair reached the production fused scorer")


def _pair_ablation_sources(source):
    """Nonphysical cost upper bounds, leaving cutoff, reductions and geometry intact."""
    start = source.index('extern "C" __global__ void fp64_share_pair')
    prefix, paired = source[:start], source[start:]
    escape = "k, row, plasma, escape_transmission(start, end, mu, nl, ne, r, e)"
    left = "interpolate_pair_member(values, i, n, stride, f0, f1, fraction[r])"
    right = "interpolate_pair_member(\n            values + 2 * stride, i, n, stride, f0, f1, fraction[r])"
    if any(paired.count(text) != 1 for text in (escape, left, right)):
        raise RuntimeError("paired-kernel ablation anchors changed")
    return {
        "no_attenuation": prefix + paired.replace(escape, "k, row, plasma, {1., 1.}"),
        "no_interpolation": prefix
        + paired.replace(left, "values[i]").replace(right, "values[i + 2 * stride]"),
    }


def _paired_reference(fused, args):
    from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_elements

    xp, comp, staged, extra, rows, photons, options, stats, _ = args
    second, coverage = stage_bremslib_elements(comp, extra, rows[0], strict=True, array_module=xp)
    assert all(coverage.values())
    # Independent scalar all-FP64 route. Keep general geometry to avoid
    # adding the single-layer specialization to this arithmetic comparison.
    reference_stats = {
        **stats,
        "p0_attenuation": False,
        "p0_coefficients": "",
        "escape_specialization": False,
    }
    reference = [
        fused._score(xp, comp, column, rows, photons, options, reference_stats.copy(), None)
        for column in (staged, second)
    ]
    return xp.asnumpy(xp.column_stack(reference))


def _paired_admission(fused, args):
    from pyrite.montecarlo.spectrum import _brem_cuda_p0 as p0

    xp, comp, staged, _, rows, photons, _, stats, _ = args
    grid, mu, layer_mu = photons
    mu = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    tally = {}
    for element, _ in comp:
        plan = p0.prepare_element(xp, staged[element], mu, stats)
        row_bytes = 32 * staged[element].scaled_ddcs_mb_sr.shape[2]
        tile_size = max(1, min(stats["row_tile"], fused._SHARE_VALUE_BYTES // row_bytes))
        active = shallow = 0
        for first in range(0, rows[0].size, tile_size):
            stop = first + tile_size
            energy, _, _, start, end = (field[first:stop] for field in rows)
            # Exact support predicate matches reduced_energy (including k == T).
            cutoff = xp.sort(xp.maximum(energy * 1000.0, 1e-30))
            counts = xp.where(grid > 0, cutoff.size - xp.searchsorted(cutoff, grid), 0)
            on, inputs = p0._attenuation_inputs(xp, start, end, mu, plan.mu32, stats)
            active += int(counts.sum())
            if on:
                shallow += int((counts * inputs[-1]).sum())
        tally[element] = {"active": active, "eligible": shallow}
    return tally


def _paired_trial_sources(fused, p0):
    """Reuse production P0 escape and prepare B1 node coefficients for a paired tile."""
    start = fused._SOURCE.index('extern "C" __global__ void fp64_share_pair')
    prefix, paired = fused._SOURCE[:start], fused._SOURCE[start:]
    prototype = "const double* __restrict__ track) {"
    escape = "k, row, plasma, escape_transmission(start, end, mu, nl, ne, r, e)"
    if paired.count(prototype) != 1 or paired.count(escape) != 1:
        raise RuntimeError("paired-kernel trial anchors changed")
    p0_start = p0._SOURCE.index("__device__ __forceinline__ Quotient transmission(")
    p0_stop = p0._SOURCE.index("// Production row invariants", p0_start)
    shallow = (
        "\n#define P0_ATTENUATION\n" + p0._SOURCE[p0_start:p0_stop] + "\n#undef P0_ATTENUATION\n"
    )
    attenuated = paired.replace(
        prototype,
        """const double* __restrict__ track, const float* start32,
    const float* end32, const float* mu32, const unsigned char* shallow) {""",
    ).replace(
        escape,
        """k, row, plasma, shallow[e]
                ? transmission(start, end, mu, start32, end32, mu32, shallow, nl, ne, r, e)
                : escape_transmission(start, end, mu, nl, ne, r, e)""",
    )
    return prefix + shallow + attenuated, prefix + _prepared_pair_source(paired)


def _prepared_pair_source(paired):
    first = paired.index("        const double f0 = node_fraction")
    last = paired.index("#ifdef PYRITE_RECIPROCAL", first)
    stride = "const long long stride = n * nr;"
    if paired.count(stride) != 1:
        raise RuntimeError("paired coefficient layout anchor changed")
    paired = (
        paired[:first]
        + r"""
        const double f0 = node_fraction(nominal, reduced, top_lo[r], lo, nr, inv_dx);
        double a, b;
        if (lo == nr - 2) {
            const double f1 = node_fraction(nominal, reduced, top_hi[r], lo, nr, inv_dx);
            const long long tip = (long long)(nr - 1) * n + r;
            a = interpolate_pair_member(values, tip, n, 2 * n, f0, f1, fraction[r]);
            b = interpolate_pair_member(values + stride, tip, n, 2 * n, f0, f1, fraction[r]);
        } else {
            const long long i = (long long)lo * n + r;
            a = values[i] + f0 * (values[i + n] - values[i]);
            b = values[i + stride] + f0 * (values[i + stride + n] - values[i + stride]);
        }
"""
        + paired[last:]
    )
    return (
        paired.replace(stride, "const long long stride = n * (nr + 3LL);")
        + r"""
extern "C" __global__ void prepare_pair_nodes(const double* gathered, const double* fraction,
                                               double* prepared, long long n, int nr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = n * (nr + 3LL);
    if (i >= 2 * stride) return;
    const long long r = i % n;
    const int j = (i % stride) / n;
    const double* source = gathered + (i / stride) * (2LL * n * nr);
    if (j < nr - 1) {
        const double lower = source[(long long)j * n + r];
        const double upper = source[(long long)(nr + j) * n + r];
        prepared[i] = lower + fraction[r] * (upper - lower);
    } else {
        // Same two raw lower/upper incident edges and order as the original tip.
        const int tip = j - (nr - 1);
        const long long source_j = (long long)(tip / 2) * nr + nr - 2 + tip % 2;
        prepared[i] = source[source_j * n + r];
    }
}
"""
    )


# Keep the narrow crystalline control on the baseline paired route. Photon
# nodes drive the reuse of each staged reduced-energy coefficient.
_PREPARED_MIN_PHOTON_NODES = 400


def _physical_pair_arms(fused, xp, stats):
    from pyrite.montecarlo.spectrum import _brem_cuda_p0 as p0

    attenuation, coefficients = _paired_trial_sources(fused, p0)
    options = ("-DPYRITE_RECIPROCAL",)
    shallow_kernel = xp.RawKernel(attenuation, "fp64_share_pair", options=options)
    coefficient_kernel = xp.RawKernel(coefficients, "fp64_share_pair", options=options)
    prepare = xp.RawKernel(coefficients, "prepare_pair_nodes", options=options)

    def shallow(state):
        plans = {}
        baseline = fused._scoring_kernel(xp, "fp64_share_pair", stats)

        def launch(grid, block, args):
            start, end, mu = args[2:5]
            key = mu.data.ptr
            if key not in plans:
                plans[key] = p0.prepare_element(xp, None, mu, state)
            admitted, inputs = p0._attenuation_inputs(xp, start, end, mu, plans[key].mu32, state)
            if admitted:
                state["p0_attenuation_launches"] += 1
                shallow_kernel(grid, block, (*args, *inputs))
            else:
                baseline(grid, block, args)

        return launch

    def prepared(state):
        baseline = fused._scoring_kernel(xp, "fp64_share_pair", stats)

        def launch(grid, block, args):
            if grid[0] < _PREPARED_MIN_PHOTON_NODES:
                baseline(grid, block, args)
                return
            values, fraction = args[6:8]
            n, nr = args[12], args[15]
            count = int(2 * n * (nr + 3))
            packed = xp.empty(count, dtype=values.dtype)
            prepare(((count + 255) // 256,), (256,), (values, fraction, packed, n, nr))
            state["prepared_launches"] += 1
            coefficient_kernel(grid, block, (*args[:6], packed, *args[7:]))

        return launch

    return {
        "shallow": (shallow, 1e-5),
        "prepared_nodes": (prepared, 1e-12),
    }


def _pair_error(values, reference, tolerance):
    finite = bool(np.all(np.isfinite(values)))
    relative = np.abs(values - reference) / np.where(reference != 0, reference, 1.0)
    return {
        "max_rel": relative.max(axis=0).tolist() if finite else None,
        "support_equal": bool(np.array_equal(values == 0, reference == 0)),
        "nonnegative": bool(np.all(values >= 0)),
        "within_tolerance": finite and bool(np.allclose(values, reference, rtol=tolerance, atol=0)),
    }


def _passed(error):
    return error["support_equal"] and error["nonnegative"] and error["within_tolerance"]


def probe_pair(continuum, case, backend, repeats, *, screen=False):
    """Time independent cost ablations or physical screening arms on frozen rows."""
    from unittest.mock import patch

    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum._selection_share_batch import new_share_stats

    os.environ["PYRITE_BREM_FP64_FUSED"] = "auto"
    args, cutoffs = _capture_pair(continuum, case)
    xp, _, _, _, rows, photons, _, stats, _ = args
    if not stats["p0_pair_baseline_calls"] or not stats["reciprocal"]:
        raise RuntimeError("production reciprocal paired route was not observed")
    score_args = (*args[:-2], stats.copy())
    reference = _paired_reference(fused, args)
    original = fused._scoring_kernel
    results = dict(
        cutoffs=cutoffs, rows=int(rows[0].size), nodes=int(photons[0].size),
        p0_pair_baseline_calls=stats["p0_pair_baseline_calls"],
        shallow=_paired_admission(fused, args), arms={},
        screen=screen,
    )  # fmt: skip

    def sample(builder=None):
        counts = new_share_stats()
        state = {
            **stats,
            "p0_attenuation_nodes": 0,
            "p0_attenuation_launches": 0,
            "p0_attenuation_total_nodes": 0,
            "p0_attenuation_refused_tiles": 0,
            "prepared_launches": 0,
        }
        kernel = None if builder is None else builder(state)

        def dispatch(xp, name, state, escape="general"):
            return kernel if name == "fp64_share_pair" else original(xp, name, state, escape)

        scope = (
            nullcontext()
            if kernel is None
            else patch.object(fused, "_scoring_kernel", new=dispatch)
        )
        with scope:
            value, seconds = timed(backend, lambda: fused._score_share_pair(*score_args, counts))
        pool = backend.allocator_stats()
        route = {
            name: int(state[name])
            for name in (
                "p0_attenuation_nodes",
                "p0_attenuation_launches",
                "p0_attenuation_total_nodes",
                "p0_attenuation_refused_tiles",
                "prepared_launches",
            )
        }
        return xp.asnumpy(value), {
            "seconds": seconds,
            "counts": counts,
            "pool": pool,
            "route": route,
        }

    first, _ = sample()
    baseline_error = _pair_error(first, reference, 1e-12)
    if not _passed(baseline_error):
        raise RuntimeError(f"baseline failed independent FP64 parity: {baseline_error}")
    results["baseline_max_rel"] = baseline_error["max_rel"]
    arms = _physical_pair_arms(fused, xp, stats) if screen else {}
    if not screen:
        for name, source in _pair_ablation_sources(fused._SOURCE).items():
            kernel = xp.RawKernel(source, "fp64_share_pair", options=("-DPYRITE_RECIPROCAL",))
            arms[name] = (lambda state, kernel=kernel: kernel, None)
    for name, (build, tolerance) in arms.items():
        frozen, warm = sample(build)
        error = None if tolerance is None else _pair_error(frozen, reference, tolerance)
        if error is not None and not _passed(error):
            results["arms"][name] = {"error": error, "warm": warm, "pairs": []}
            continue
        samples = []
        for idx in range(repeats):
            pair = {}
            for arm in ("baseline", name) if idx % 2 == 0 else (name, "baseline"):
                baseline = arm == "baseline"
                value, metrics = sample(None if baseline else build)
                assert np.array_equal(value, first if baseline else frozen)
                launches = metrics["counts"]["launches"]
                assert launches > 0
                if arm == "shallow":
                    assert metrics["route"]["p0_attenuation_nodes"] > 0
                if arm == "prepared_nodes":
                    expected = launches if photons[0].size >= _PREPARED_MIN_PHOTON_NODES else 0
                    assert metrics["route"]["prepared_launches"] == expected
                    if not expected:
                        np.testing.assert_array_equal(value, first)
                pair[arm] = metrics
            samples.append(pair)
        ratios = [pair["baseline"]["seconds"] / pair[name]["seconds"] for pair in samples]
        results["arms"][name] = dict(
            pairs=samples,
            ratio_median=median(ratios),
            ratio_range=[min(ratios), max(ratios)],
            error=error,
        )
    return results


def qualify_prepared(backend, case, transport):
    """Fixed or realized adaptive complete-case parity on a frozen population."""
    from unittest.mock import patch

    from pyrite._backend import _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.adaptive import STREAMED_ROUTE_KEY
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum._selection_share_batch import shell_share_observe

    if STREAMED_ROUTE_KEY in transport:
        raise RuntimeError("paired qualification requires retained adaptive transport")
    os.environ["PYRITE_BREM_FP64_FUSED"] = "auto"
    counts = {"prepared_launches": 0}
    original = fused._scoring_kernel
    arms = _physical_pair_arms(fused, backend.xp, fused._production_stats())
    run_prepared = arms["prepared_nodes"][0](counts)

    def dispatch(xp, name, stats, escape="general"):
        return run_prepared if name == "fp64_share_pair" else original(xp, name, stats, escape)

    runs, scoring = {}, {}
    for name in ("baseline", "prepared"):
        scope = (
            nullcontext()
            if name == "baseline"
            else patch.object(fused, "_scoring_kernel", new=dispatch)
        )
        with scope, shell_share_observe() as pair:
            runs[name], seconds = timed(backend, lambda: runner._spectrum_case(case, transport))
        scoring[name] = {"seconds": seconds, "pair": pair, "pool": backend.allocator_stats()}
    baseline, prepared = runs["baseline"], runs["prepared"]
    for key in ("reflection_selection", "brem_lattice_share", "adaptive_sampling"):
        compare(baseline.get(key), prepared.get(key))
    for key in ("E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(_to_cpu(baseline[key]), _to_cpu(prepared[key]))
    component_errors = {}
    for key in ("spec", "spec_characteristic", "brem", "brem_wide"):
        reference, candidate = (_to_cpu(arm[key]) for arm in (baseline, prepared))
        error = _pair_error(candidate, reference, 2e-10)
        if not _passed(error):
            raise RuntimeError(f"complete-case parity failed for {key}: {error}")
        component_errors[key] = error
    assert counts["prepared_launches"] > 0
    assert counts["prepared_launches"] == scoring["prepared"]["pair"]["launches"]
    assert scoring["baseline"]["pair"] == scoring["prepared"]["pair"]
    return dict(
        scoring=scoring, prepared_launches=counts["prepared_launches"],
        rows=baseline["n_segments"], line_histories=int(transport["Ne_lines"]),
        brem_histories=int(transport["Ne_brem"]),
        selection=baseline["reflection_selection"],
        adaptive_sampling=baseline.get("adaptive_sampling"),
        component_errors=component_errors,
    )  # fmt: skip


def run(
    workload,
    repeats,
    seed,
    revision,
    output,
    *,
    primaries=None,
    profile=False,
    probe=False,
    screen=False,
    qualify=False,
    adaptive=None,
):
    from pyrite._backend import BACKEND, REAL, _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.emission import _brem_wide_from_segments
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.lattice_share import continuum_case, lattice_share_outputs
    from pyrite.montecarlo.runner.reflection_cutoff import select_batch_reflections
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
    from pyrite.montecarlo.spectrum._selection_share_batch import (
        scalar_shell_shares,
        shell_share_observe,
    )

    if BACKEND.xp.__name__ != "cupy" or REAL != np.float64:
        raise RuntimeError("benchmark requires CuPy FP64 scoring")
    os.environ["PYRITE_BREM_FP64_FUSED"] = "auto" if qualify else "fp64"
    build = runpy.run_path(Path(__file__).with_name("detector_cone_variance_reduction.py"))["build"]
    material, energy, thickness, histories = WORKLOADS[workload]
    if primaries is not None:
        histories = primaries
    case = build(energy, thickness, 10.0, 100.0, histories, seed, material, adaptive=adaptive)
    if qualify:
        from pyrite._cxr_grid_policy import resolve_cxr_grid_policy

        band = case["line_grid_policy"]["bandwidth"]
        case["line_grid_policy"] = resolve_cxr_grid_policy(
            start_eV=band["start_eV"],
            stop_eV=band["stop_eV"],
            per_call={"bandwidth": "kinematic-ceiling", "quadrature": "bin-mean"},
        ).payload()
    transport, transport_s = timed(
        BACKEND, lambda: runner._transport_case(case, transport_core="per-electron")
    )
    if qualify:
        result = qualify_prepared(BACKEND, case, transport)
        output.write_text(
            json.dumps(
                dict(
                    revision=revision,
                    backend=BACKEND.name,
                    device=BACKEND.device.name,
                    workload=workload,
                    seed=seed,
                    requested_histories=histories,
                    transport_s=transport_s,
                    **result,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        return
    segments, stage_s = timed(BACKEND, lambda: runner._segments_on_device(transport["segs"]))
    wide = _to_cpu(transport["E_grid"])
    context = (transport["n_hat"], case.get("abs_layers"), transport.get("groove"))
    line_count, brem_count = int(transport["Ne_lines"]), int(transport["Ne_brem"])
    batch = EmissionBatch(segments, wide, case, *context, electron_limit=line_count, table_cache={})
    if probe or screen:
        from pyrite.montecarlo.runner.lattice_share import selection_continuum
        from pyrite.montecarlo.runner.reflection_cutoff import (
            _selection_reference_grid,
            axis_band_eV,
        )

        band = axis_band_eV(_selection_reference_grid(case), "bin-mean")
        continuum = selection_continuum(case, batch, brem_count)(band)
        result = probe_pair(continuum, case, BACKEND, repeats, screen=screen)
        output.write_text(
            json.dumps(
                dict(
                    revision=revision,
                    backend=BACKEND.name,
                    device=BACKEND.device.name,
                    workload=workload,
                    seed=seed,
                    primaries=histories,
                    transport_s=transport_s,
                    stage_s=stage_s,
                    **result,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        return
    emission = select_emission(case)

    def select():
        return select_batch_reflections(emission, batch, brem_count)

    def arm(paired):
        scope = nullcontext() if paired else scalar_shell_shares()
        with scope, shell_share_observe() as pair, fp64_fused_observe() as dispatch:
            result, elapsed = timed(BACKEND, select)
        return result, dict(
            seconds=elapsed, batch=pair, dispatch=dispatch, pool=BACKEND.allocator_stats()
        )

    samples = dict(
        revision=revision, workload=workload, material=material, energy_keV=energy,
        thickness_ang=thickness, seed=seed, rows=int(segments["L_ang"].size),
        line_histories=line_count, brem_histories=brem_count,
        backend=BACKEND.name, device=BACKEND.device.name, transport_s=transport_s, stage_s=stage_s,
        warmup=[], pairs=[],
    )  # fmt: skip

    def save():
        output.write_text(json.dumps(samples, indent=2, allow_nan=False) + "\n")

    baseline, warm_scalar = arm(False)
    candidate, warm_pair = arm(True)
    samples["warmup"] = [warm_scalar, warm_pair]
    compare(baseline[0]["hkl_list"], candidate[0]["hkl_list"])
    compare(baseline[1], candidate[1])
    for index in range(repeats):
        pair_samples = {}
        for enabled in (False, True) if index % 2 == 0 else (True, False):
            result, metrics = arm(enabled)
            compare(baseline[0]["hkl_list"], result[0]["hkl_list"])
            compare(baseline[1], result[1])
            pair_samples["paired" if enabled else "scalar"] = metrics
        samples["pairs"].append(pair_samples)
        save()

    if workload == "thick-w":
        assert all(pair["paired"]["batch"]["batches"] > 0 for pair in samples["pairs"])
    elif workload == "zero-share-hbn":
        assert all(pair["paired"]["batch"]["launches"] == 0 for pair in samples["pairs"])

    # Final continuum correction, using the production-selected shell union.
    # Probe the actual selection band at identical FP64 photon nodes in both arms.
    band = baseline[1]["reference_band_eV"]
    grid = np.geomspace(*band, num=64)
    corrected = []
    records = []
    correction_seconds = []
    for _, record in (baseline, candidate):
        selected = continuum_case(case, record)
        values, elapsed = timed(
            BACKEND,
            lambda selected=selected: _brem_wide_from_segments(
                segments, grid, selected, *context, Ne=brem_count
            ),
        )
        corrected.append(np.asarray(_to_cpu(values)))
        records.append(lattice_share_outputs(selected, int(segments.get("n_layers", 1))))
        correction_seconds.append(elapsed)
    assert records[0]["brem_lattice_share"]["layers"][0]["corrected"]
    compare(records[0], records[1])
    np.testing.assert_allclose(corrected[0], corrected[1], rtol=2e-10, atol=1e-30)
    samples["correction"] = dict(
        nodes=len(grid),
        seconds=correction_seconds,
        max_abs=float(np.max(np.abs(corrected[0] - corrected[1]))),
    )
    samples["selection"] = baseline[1]
    samples["warm_median_speedup"] = median(
        pair["scalar"]["seconds"] / pair["paired"]["seconds"] for pair in samples["pairs"]
    )
    if profile:
        samples["profile"] = profile_pair(arm, BACKEND.synchronize, warm_pair["batch"]["launches"])
    samples["complete"] = True
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--primaries", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--probe", action="store_true", help="Time paired-kernel cost ablations.")
    mode.add_argument(
        "--screen", action="store_true", help="Screen shallow and prepared-node arms."
    )
    mode.add_argument("--qualify-prepared", action="store_true")
    parser.add_argument(
        "--adaptive", help="Adaptive Precision JSON or JSON file for qualification."
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if (args.probe or args.screen or args.qualify_prepared) and args.workload == "zero-share-hbn":
        parser.error("the paired-kernel probes require a nonzero paired shell")
    if args.adaptive and not args.qualify_prepared:
        parser.error("--adaptive requires --qualify-prepared")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.primaries is not None and args.primaries < 1:
        parser.error("--primaries must be positive")
    run(
        args.workload, args.repeats, args.seed, args.revision, args.output,
        primaries=args.primaries, profile=args.profile, probe=args.probe, screen=args.screen,
        qualify=args.qualify_prepared, adaptive=args.adaptive,
    )  # fmt: skip
