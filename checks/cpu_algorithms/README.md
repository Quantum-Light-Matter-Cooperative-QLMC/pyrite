# PyRITE algorithm audit

**[Standard production](STANDARD.md#what-runs-by-default)** skips redundant work in both math modes. **[Fast math](FAST.md#production-dispatch)** adds approximate final CPU scoring when you select `KernelTuning(math="fast")`. Reproducible scoring remains the default. Fast checkpoints use a new kernel generation.

**[Full HOPG quickstart](FAST.md#production-measurements).** Against the previous fast mode, the new scorer took 5.50 s instead of 28.99 s on one thread (5.27×), and 3.98 s instead of 10.87 s on four (2.73×). Both sides used the [standard production changes](STANDARD.md#production-measurements). Each timing is a median of four warm runs on one CPU host. The [paired samples](data/fast-production.csv) also compare the two production math modes directly.

[Reproduction](#reproduction) · [Measurements](#evidence) · [Conditions](#measurement-notes)

### For standard production

**In production.** [Limit the first adaptive block](../../src/pyrite/montecarlo/runner/stream_sizing.py#L161) using the live decision grid and skip zero-weight edges in ordered continuum bands. The full quickstart simulated 1,024 fewer histories including replays. Other CPU paths reuse exact photon rates within one flight, gather the active planar propagator once per step and store one static potential per reflection.

**Further opportunities.** A [dedicated scalar objective](STANDARD.md#avoid-scoring-unrequested-outputs) avoided output the caller never reads, up to 10.82× on the resolved HOPG trial. [Selection pilots](STANDARD.md#skip-unused-work-in-reflection-selection) can skip untouched table entries. [Diffraction and formation fields](STANDARD.md#reuse-in-other-workloads) can repeat across requests. These experiments need separate qualification of the requested outputs, cache lifetimes and memory limits.

[Standard experiments and adoption limits](STANDARD.md) · [67 comparisons in CSV](data/standard-production.csv)

### For fast math

**In production.** Eligible single-target, incoherent line sums use 12-point interpolation on dense axes and guarded 100-radian wings on coarse axes. The covered CPU continuum uses every eighth energy with checks at edges, cutoffs and peaks. All three methods keep the requested grid. The [runner](../../src/pyrite/montecarlo/runner/absorption_pruning.py) keeps the original calculations for adaptive monitors and selection. A [constructed boundary case](FAST.md#a-decision-can-amplify-a-small-numerical-change) selected ten reflections instead of eight when the approximation ran during selection. The final-only version kept eight.

**Weak bins.** The audit retains [unguarded 100- and 25-radian options](FAST.md#coarse-spectra-and-the-14-result) for comparison. In the initial HOPG case the 1.413% change occurred at 4.95 millionths of peak intensity. The largest strong-bin error in that case was 0.0120%. Across 24 cases the guarded 100-radian variant reached 1.384% in active bins and 0.0976% in strong bins. The shorter option reached 4.933% and 0.152%, respectively. These are empirical maxima. Choose by the signal of interest.

[Fast experiments and adoption limits](FAST.md) · [184 comparisons in CSV](data/fast-math.csv)

### Original comparisons

The table below records the original FP64 prototypes on [2952bed1f](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/2952bed1f0a02fa22cde6fd1d526fe6b2577fa4f). See the [standard measurements](STANDARD.md#production-measurements) and [fast implementation](FAST.md#production-dispatch) for the adopted paths.

| Change in the trial | Full HOPG quickstart, 1 thread | Full HOPG quickstart, 4 threads | What stayed fixed |
|---|---:|---:|---|
| **Standard production** | [40.41 → 35.79 s · 1.13×](data/quickstart.json) | [14.19 → 12.87 s · 1.10×](data/quickstart.json) | Reproducible arithmetic and complete scientific digest |
| **Fast math only** | [34.65 → 10.09 s · 3.43×](data/quickstart.json) | [11.45 → 5.06 s · 2.26×](data/quickstart.json) | Existing fast mode, original scheduling, selected reflections and stopping records |

Each cell compares four alternating pairs on the same seed and thread count. Every pair favored its prototype. The standard trial adjusted the first block and skipped zero-weight band edges. The fast trial changed only final line and continuum scoring. The earlier [5.99× and 3.31× measurements](FAST.md#earlier-combined-measurements) include scheduling. Compare within a pair. Do not multiply ratios or subtract medians across experiments.

### Evidence

To filter the timings and explore how the weakest bins affect the error,
build the offline viewer from the published tables and open the resulting file.
This runs no simulations.

```bash
mkdir -p scratch
pixi run --locked python -m checks.cpu_algorithms.explore > scratch/cpu-audit.html
```

The runner covers the adaptive changes and fast scoring with separate controls. The detailed
reports also cover exploratory studies, including negative results, narrower
kernel measurements and earlier combined changes. The tables preserve their
measurements. One-off profiling scripts and local generated artifacts are
outside this directory.

| File | Contents |
|---|---|
| [Standard production](data/production-checks.csv) | 16 comparisons with matching scientific digests for the five adopted changes |
| [Fast production](data/fast-production.csv) | Four full quickstart comparisons with paired samples, scientific digests, work counts and errors for lines, wide continuum and their sum with characteristic emission |
| [Standard timings](data/standard-production.csv) | 67 original comparisons for unchanged requested outputs |
| [Fast timings](data/fast-math.csv) | 184 comparisons involving changed arithmetic. Check `baseline` and `scope` before comparing. |
| [Quickstart](data/quickstart.json) | Scientific digests, workload, stopping and selection records, and spectrum errors |
| [Coarse errors](data/coarse-errors.csv) | By experiment, material, signal, blur and reference peak threshold |
| [Seed errors](data/seed-errors.csv) | Eight seeds each for HOPG, Si and MoS₂, four wing treatments |

Times are milliseconds. Sample lists preserve pairing by index. `ratio`
is the baseline median divided by the trial median. `wins` counts pairs
with a strictly faster trial. Peak RSS covers the whole process. Lookup by
`experiment` and, where present, `variant`. Relative errors are fractions.
In the fast production table, `active` and `strong` report maximum relative
changes, `over_peak` divides the maximum absolute change by the reference
peak and `integral_bias` is the fractional change in trapezoidal yield.
In the coarse table, `max_` and `eV_` give the worst relative error and its
energy above the stated fraction of peak. `over_pct_` counts bins with
more than 1% error among the `n_` included bins. "Active" uses 10⁻⁶ of peak
and "strong" uses 10⁻³. Neither threshold defines a physics acceptance test.

## Reproduction

Run from the checkout root on Linux. Use a fresh process for each comparison.
The [runner](compare.py) temporarily overrides private functions and restores them on exit.
For `standard`, the baseline restores the earlier full first block and band span.
The trial records the production limits. Both arms use the same crystal table layout.
For `fast`, the baseline disables the new final scoring shortcuts and retains
the prior fast arithmetic. Add `--vs-reproducible` to compare the production
math modes directly. The default trial uses the ordinary fast runtime.
Work counters run in the first warm-up only. Timed trials must reproduce its
digest. Use `--seed` to repeat a fast comparison with a different seed.
The band case exercises the NumPy/Numba path with native scoring off.
Run the benchmark separately from any application
sharing those modules. It writes JSON to stdout. Use CPUs available to your job,
with one logical CPU per physical core. The examples use the original host's
CPU numbers.

```bash
mkdir -p scratch/cpu-audit
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="$PWD/scratch/cpu-audit/empty"
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
export PYRITE_MATH=reproducible PYRITE_MC_TRANSPORT_CORE=per-electron
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_cpu_audit() {
    systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
        env NUMBA_NUM_THREADS="$workers" taskset -c "$cores" \
        pixi run --locked python -m checks.cpu_algorithms.compare "$@"
}

workers=1
cores=8
run_cpu_audit standard --case band
run_cpu_audit standard --case quickstart > scratch/cpu-audit/standard-1.json
run_cpu_audit fast --case hopg --coarse plain
run_cpu_audit fast --case quickstart > scratch/cpu-audit/fast-1.json
run_cpu_audit fast --case quickstart --vs-reproducible > scratch/cpu-audit/modes-1.json

workers=4
cores=4,6,8,10
run_cpu_audit standard --case quickstart > scratch/cpu-audit/standard-4.json
run_cpu_audit fast --case quickstart > scratch/cpu-audit/fast-4.json
run_cpu_audit fast --case quickstart --vs-reproducible > scratch/cpu-audit/modes-4.json
```

For a smoke test, add `--pairs 1`. A comparison always warms each arm twice.
Use the default four pairs for timing. First-time JIT compilation adds startup
cost. Supply equivalent memory limits in a scheduled environment.

| Question | Arguments for `run_cpu_audit` | Expected result |
|---|---|---|
| Does scheduling work with current fast arithmetic? | `standard --case band --math fast` | Both scientific digests match. |
| Is fast scoring opt-in? | `fast --math reproducible` | No fast calls. Both digests match. |
| Can it change sensitive selection or explicit support? | `fast --case boundary`, `fast --case explicit` | Both bypass the new line scorer. |
| What is the weak-bin tradeoff? | `fast --case hopg --coarse short` | Compare with `plain`, `guarded` and `direct` on the same seed. |
| What does 24-point interpolation cost? | `fast --case dense --order tight` | Only the line spectrum changes. |
| What does the continuum contribute? | `fast --case quickstart --continuum original` | Only the line spectrum changes. Compare with `focus8`. |

The runner checks for stable results within each arm, nonfinite arrays, recovery
events, unexpected changes to scientific fields and missing work counters.
The JSON reports `trial` relative to `base` for the selected comparison. The
historical tables also include separate comparisons to reproducible math.
The `test` digest in [quickstart.json](data/quickstart.json) is the trial.
No test asserts a speedup. Hardware, thread placement and build differences
can change both timings and digests across hosts.

## Qualification for further changes

**Avoid reducing simulation fidelity on timing alone.** The four-family fixtures isolate costs. [PyRITE’s selection rationale](../../src/pyrite/montecarlo/runner/reflection_cutoff.py#L3) records 61–78% omitted yield on earlier scenes. [The tungsten coarsening study](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1939) reduced median rows from 2.46M to 0.92M, but none of 30 simultaneous intervals established equivalence within ±2%. [Line roulette](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1534) likewise needs weak-feature, width and variance checks. Measure wall time to a qualified uncertainty across independent seeds, including pilots, retries, failures and replay. A lower RSE on the wrong aggregate can hide a weak-feature error.

**GPU scope.** All new measurements are CPU results. [Prior GPU prefix trials](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2101) and [CXR trials](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2103) show why saved rows or a faster selector need separate end-to-end confirmation. GPU launch occupancy, transfers, memory admission and register pressure can reverse CPU tradeoffs. Prioritize eliminating entire unrequested products and large tables before porting small scalar optimizations.

1. Start with a narrow opt-in or private implementation. Retain an independent reference. Check refusal paths and inputs just outside the accelerated regime. Time small controls as well as target workloads.
2. For structural savings, compare complete scientific records on identical random streams, including component arrays, grids, warning and coverage records, selected reflection hashes, stop statistics and checkpoint resume. For new output types compare every requested result with the full path. Keep the full path when a caller needs a full artifact.
3. For approximations, define application-specific limits **before** testing. Check relative and absolute weak-feature errors, spectral mass, peak energy, FWHM, integrated windows, detector response and visible changes to selection or stopping. Repeat across absorption edges, grazing directions, short and long paths, thin and thick samples and nonuniform grids. Include out-of-scope controls and independent seed batches.
4. Re-measure default production routes with actual thread counts, cold and warm caches, bounded memory, streamed and retained execution, and native CPU and accelerator implementations. Keep time and memory accounting separate. Do not multiply the ratios here.
5. Any change to default numerical outputs needs the relevant model identity update and identity review. New physics or changed numerical claims need the owning equation, assumptions, limiting cases and validation ledger. These benchmark results are evidence for prioritization.

## Measurement notes

The [case builder](compare.py) uses [the repository’s streamed-scoring fixtures](../../checks/streamed_scoring_memory.py#L91) in the ordinary retained CPU case runner. The h, m, s, ha and ma fixtures use 400 line nodes from 1 to 20 keV, continuum nodes every 1 keV below the beam energy, and four reflection families unless specified. For these fixtures and hp and mp, the slabs are 1 µm thick, with nominal 30° tilt, point spot, midpoint transport, 5 keV scoring cutoffs and coupled BremsLib radiation. The resolved-grid fixtures vary the line axis independently of the reflection setting. The [bundled quickstart case](compare.py) uses the profile’s actual scene and settings. A separate diagnostic variant caps both adaptive maxima at 320. The coherent control uses a [different fixture](../../checks/native_cpu_audit.py#L152) with an infinite slab and a distributed transverse spot.

| Key | Material | Beam | Histories | Seed | Line grid and selection |
|---|---|---:|---:|---:|---|
| h | HOPG | 30 keV | 1,000 | 272 | Fixed nodes and families |
| m | MoS₂ | 100 keV | 512 | 273 | Fixed nodes and families |
| s | Si | 300 keV | 512 | 274 | Fixed nodes and families |
| hp | HOPG | 30 keV | 512 | 287 | Automatic line grid, fixed families |
| mp | MoS₂ | 100 keV | 192 | 288 | Resonance-local bin means, fixed families |
| ha | HOPG | 30 keV | 256 | 282 | Fixed grid, automatic shell selection |
| ma | MoS₂ | 100 keV | 128 | 283 | Fixed grid, automatic shell selection |
| coh | HOPG | 300 keV | 16 | 1,432 | Fixed grid, coherent emission |
| quickstart | HOPG | 30 keV | 1,821 lines / 267 brem | 1 | Automatic axes and selection, 2 µm, 45° tilt |
| capped quickstart | HOPG | 30 keV | 320 lines / 267 brem | 1 | Same setup, CXR statistics-limited |

The runner uses per-electron CPU transport for simulation cases, FP64 and reproducible math. The [fast-mode study](FAST.md) explicitly selects fast for its paired arms and documents its additional comparisons. The machine used an Intel i7-13620H, Python 3.13.18, NumPy 2.5.5 and Numba 0.68.1, one pinned logical CPU and one numerical thread per process except for the four-thread checks. The original case panel ran on CPU 4. The original one-thread quickstart experiments used CPU 8 for standard and CPU 2 for fast. The later one-thread production checks used CPU 8 for both. Smaller probes ran on CPUs 0, 2, 4, 6, 8 or 10. The timing tables list the actual affinity. The four-thread checks pinned the process to CPUs 4, 6, 8 and 10 on separate physical cores, using four Numba workers and single-thread BLAS. Processes overlapped and host load varied, so **compare only within a paired row**. First calls, compilation, profiles and timing-enabled runs are separate from warm samples. The line-grid coordinate cache was disabled for the automatic line-grid probes. Other caches warmed normally except where explicitly reset.

The original alternating AB and BA comparisons used two warm-up calls per arm, then four to eight timed pairs. The output comparisons ran outside the timers. Some prototype code includes checks and counters. The [original timing tables](#evidence) cover 251 comparisons with 1,127 timed pairs, listing medians, paired samples and win counts. [Scientific digests](../../checks/thread_pipeline_integration.py#L43) omit operational fields. Adaptive comparisons also stripped wall-clock metadata. “Matched” applies only to the stated outputs and fixtures. Processor affinity does not fix clock frequency. The 5.14× comparison was repeated after a launcher error following a completed Python run. The four-thread quickstart was rerun after an interrupted process. Only complete, clean runs contribute to the tables. None of these ratios estimates aggregate application speed, cold CLI latency, GPU scaling, statistical efficiency or physical convergence.

Baseline diagnostic warnings matter. The hp and mp configurations reported upper bounds on missing line tails of 1.06 × 10⁻⁴ and 4.94 × 10⁻⁴ at the grid ceiling, respectively, above the 10⁻⁴ budget. Bounds are separate from measured loss. The capped quickstart and limited MoS₂ fixtures hit their declared limits. The small coherent control retained its existing warning and negative estimates. The full quickstart passed both stopping rules and selection, with no warnings captured. Statistical convergence of a monitor covers its own observables only.
