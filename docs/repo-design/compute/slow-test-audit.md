# Slow CPU test audit

## December 2026 CI costs

For [#344](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/344),
rank tests by total JUnit case time including setup and teardown. This
measures work across workers. For timeout risk also check the elapsed time
of an individual shard and its longest single test. Compare runs with the
same slow-test setting, data availability and JIT mode.

The [weekly rehearsal](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/52318848728)
recorded 23,379 distinct JIT-disabled cases in 28 XML files, including
1,650 skips. The 100 cases taking at least two minutes spanned 38 modules
and accounted for 33,763 of 53,249 worker-seconds (63%). On a
[main push without slow tests](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/52549848143)
cone recovery alone used 4,874 of 24,048 worker-seconds and took 2,477 s
elapsed. Splitting that work protects the other suites but does little for
the cost of a single case.

### Reducing the work

| Test family | What can be smaller | Coverage to retain |
|---|---|---|
| Streamed selection and replay | Bound the post-selection rescore. Shorten interpreted tracks for block, shard, fiber, adaptive, spill, roulette and recovery comparisons. Share identical joined references between block sizes. | Same selection band, independent electron prefixes, interruptions and real split copies. Keep the 25 keV stress band above its 150,000-point uniform grid budget for both quadratures. |
| Adaptive allocation | Stop after two small chunks. | Compare 100,000 and 10 million requested histories with the same memory limit. |
| Segmented sinc² queue and guided ELSEPA inversion | Thin the interpreted line mixture and dense probability sweep. | Retain segment boundaries, both targets, flushes, every released table, CDF boundaries and their neighbors. Compiled tests retain the dense controls. |
| Groove, finite screens and CLI fallback | Use fewer histories for exact replay, a smaller point source for CPU screen routing and a quick campaign for fallback provenance. | Keep the statistical groove yield, screen field and scaling checks, separate device and high-energy cases, and both recorded substitutions. |
| Identity and continuum floor | Compare all typed case inputs bytewise in process, hash once per beam energy and avoid building unused poses for checks of the first case. | Keep all shared cases in the identity comparison, distinct-model checks, golden digests and each applicable profile's continuum grid. |
| First flights, periodic stops and Dask | Share first flights and compare each pair directly. For interpreted CPU replay use fewer flights or shorter slabs. | Keep 3,000 flights when compiled, the grooved entrance and vacuum segments, shard boundaries, retries and the independent brem prefix. |
| Weighted orientations | Choose shorter interpreted tracks that produce multiple weights across blocks. Use the pair reducer for line regrouping. | Keep the Fourier scorer for width and full-domain decisions. Eight interpreted histories still exercise three split parents and both accepted and rejected roulette draws. |
| Channeling source and handoff | Use a point observer at the original polar angle for direction, source reconstruction, handoff and component accounting. | Keep the two distinct rays, Gaussian injection, real transport, finite positive emission and exact replay. The separate finite-aperture replay checks retain 72 directions. |
| Faddegon stack | Use two primaries per sign for interpreted per-history closure. | Require photons from distinct parents above the cutoff, real charged feedback, every material and the original energy residual. Keep four primaries when compiled and in the cylinder. |
| GaAs on/off | Fix four reflection families and a point observer for the characteristic-line regression. | Retain the 155° ray, Kossel terms, all 24 scenes, 40 histories per scene, all five windows, the two measured K/L shapes and flat controls. Leave the measurement command unchanged. |

### Matched CPU measurements

Jobs 28056 and 28081 ran the same 110 test IDs at `9342f7f14efb` and
`af267b2ddd63`. All passed on both revisions. Each run used ten concurrent
lanes on a Ryzen 9 9950X3D, one thread and one pytest worker per lane,
separate caches, the same lock, Python 3.14.11, NumPy 2.5.5 and Numba 0.68.1.
The command was `pyrite-dev test --numba --slow` with online checks enabled
and reproducible math. These are summed worker-seconds from one run per
revision. The reduction of 86% applies to this selection of expensive tests.
Provisioning, job queues and simulation throughput are outside this measure.

| Interpreted CPU tests | Cases | Before (s) | After (s) |
|---|---:|---:|---:|
| Split recovery | 17 | 3,515 | 511 |
| Fiber checkpoints | 12 | 2,851 | 189 |
| Streamed adaptive | 36 | 2,765 | 284 |
| Band-mass selection | 1 | 2,331 | 28 |
| Streamed line grids | 25 | 1,424 | 863 |
| Shard scoring | 15 | 1,002 | 169 |
| Segmented queue | 1 | 961 | 25 |
| Sweep identity | 2 | 290 | 8 |
| Adaptive allocation | 1 | 74 | 12 |
| **Total** | **110** | **15,213** | **2,088** |

With shared joined controls already in place, shortening replay tracks
brought the same 25 line-grid cases to 386 s (job 28088). In jobs 28071
and 28082, interpreted ELSEPA inversion fell from 651 to 118 s. Four
compiled identity, selection and allocation tests fell from 305 to 74 s.
The 13 compiled screen tests fell from 214 to 180 s, with the same two
CUDA-only skips excluded. Job scripts, revision pins, JUnit XML and
checksums are under `~/runs/344-validation/ci-<job>/` on the lab host.

In the [before](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/52769935080)
and [after](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/52777036038)
compiled PR logs, the straggling identity call fell from 170 to 15 s on
Python 3.13 and 199 to 11 s on 3.14. The shared-profile key comparison fell
from 87 to 6 s and 78 to 3 s, respectively. These are single hosted
observations from each job's slowest calls. Runner load and cache state vary.
For the floor test, four materials across 17 profiles generated 206,410
cases to inspect 68 first grids. Keeping the first geometry produced the
same 68 first grids. The test now checks all 486 cases at those geometries.

On the lab CPU, two deterministic groove checks and the CLI fallback
test took 485.6 worker-seconds before and 54.8 after (jobs 28079 and
28083, JIT disabled). The same three tests passed with no skips. Peak
process RSS fell from 1,675 to 439 MiB. BremsLib was unavailable in both
groove runs, so those measurements apply to uncoupled radiative scoring.

Two more pairs on the same CPU compared `384a15f3af94` with `77a9fba6f853`.
All 29 JIT-disabled tests passed on each revision with the same IDs and
lock. Jobs 28091 and 28100 ran 14 tests across six lanes in 1,100 and
301 worker-seconds. The five Dask tests fell from 224 to 40 s and the
two first-flight checks from 111 to 5 s. Jobs 28096 and 28101 ran 15
tests across two lanes in 28.7 and 12.8 worker-seconds. Peak process RSS
fell from 3,815 to 2,680 MiB for the two sweep identity tests and from
1,512 to 361 MiB for the 13 material profile checks.

On an i7-13620H, the two compiled channeling direction and Gaussian replay
tests took 103.81 s with a cone and 4.05 s with a point observer. The 16
handoff and producer tests together fell from 21.92 to 3.17 s. Each pair
used Python 3.14.11, one worker and one thread.
A warm trace of the first two tests confirmed one angular node instead of
72 per direction in both channeling radiation and zone PXR. The separate
finite-cone replay used all 72. The point spectra differ from the cone
averages. These tests compare live and reconstructed spectra at the same
direction, with both live zone inputs present.

Job 28110 ran the Faddegon stack and Pb cylinder with the same two- and
four-primary prefixes for each charge sign. With JIT disabled, the two
stack calls took 452 s at four primaries and 336 s at two. The shorter
prefix kept 10 and 13 photons above 145 keV and launched 6 and 11 charged
particles in the electron and positron cases. In the cylinder, halving
the count lost a second round of feedback in the electron case. Keep
the full cylinder replay.

In the silicon selection fixture, 1,000 Å instead of 2,000 Å reduced the
six interpreted histories from 65 to 37 rows. The two- and four-history
prefixes contain 13 and 22 rows. The full six-history selection still
keeps three shells and 238 reflections up to 8 Å⁻¹. Compiled runs use
20,000 Å. Compare replay, scoring and distributed execution on the same
slab. The emitted yields depend on its thickness.

For [GaAs on/off](../../validation/channeling/cr-channeling-detector-components.md),
jobs 28113 and 28120 varied two costs independently. The angular average
of channeling radiation and the off-arm search for a PXR cutoff do not
enter the characteristic-line comparison. The four explicit families
keep the Kossel term. Each job ran four concurrent single-threaded lanes
with separate caches, one run per setting. Times cover case construction,
transport, scoring and comparison.

| Detector and PXR selection | Compiled CPU (s) | JIT disabled (s) |
|---|---:|---:|
| Cone, automatic | 168 | 618 |
| Point, automatic | 117 | 589 |
| Cone, four families | 145 | 205 |
| Point, four families | 96 | 166 |

Within each JIT mode, every variant matched the original byte for byte
on 24 × 300 characteristic bins, 7 × 5 ratios, the energy axis, direction
vectors, seeds, thicknesses and segment counts. Both minima stayed at
0.625. The Ga and As χ² per point were 0.507 and 0.937 against the 1.5
gate, with flat controls at 2.070 and 3.913. These results concern the
characteristic spectrum only.

### What stays reproducible

The original weekly rehearsal also exposes the cost of controls worth
keeping. Times below sum only the cases taking at least two minutes.

| Control | Worker-seconds | Why keep the work |
|---|---:|---|
| Angular heatmap | 1,801 | The real 72- and 144-angle grids and a fourfold history change are the subject of the test. |
| Mixed elastic scattering | 1,245 | Thinning needs enough hard events to test agreement with detailed counts. |
| Beam energy sensitivity and GaAs on/off | 2,072 | Keep the full compiled beam reference and every GaAs characteristic bin. Only the interpreted beam peak comparison qualifies for interpolation. |
| MeV stack and contiguous-flight window | 1,400 | These compare transport cores and full-support spectra at production settings. |
| Line sizing | 406 | The ten-million-line workload is an explicit stress test. |

Exact resume, identity and CPU/CUDA parity checks would lose their
original target if run under a different math mode. Small explicit grids
and direct low-level scoring also miss the
[final scoring shortcuts](math-mode.md#choosing-a-test-for-fast-scoring).
In the orientation width test, the pair reducer gave a relative error
of 3.76e-6 against exact bin integrals, outside the 1e-6 tolerance.
Keep the Fourier scorer and tolerance even when reducing the replay sample.

In job 28106 a fourfold increase in the synthetic radiative cross section
with one quarter as many histories passed the count gate, but reduced the
number of independent emitting histories in the detailed arm from 43 to
27. The mixed arm went from 32 to 35. Job 28109 traced no rejected
radiative proposals at either setting despite many elastic rejections.
Counting all delta events cannot distinguish these branches. Keep 4,000
histories and the original synthetic cross sections.

### Measuring fast final scoring

The PR quickstart is an eligible end-to-end smoke test. Compare the two
modes in separate clean workspaces, holding the case, data and thread
count fixed. Check the distinct dataset identities and compare both axes,
peak locations, integrated yields and the sum of absolute bin errors
divided by the sum of reference bins (relative L1). Separate the first
compile from warm repetitions. For CuPy use the paired, rotated scoring
measurements in the [GPU audit](gpu-algorithms.md) and check repeatability
before attributing a difference to the mode.

Lab job 28062 used a Ryzen 9 9950X3D, one thread, separate Numba caches
per mode and workload, and new output directories for each launch. The
first pair included compilation (quickstart wall time 76.69 versus 50.61 s).
The table gives medians and ranges in seconds for four more pairs,
alternating order, or four pairs total with JIT disabled. The CLI ran in
`runtime-cpu` (Python 3.13) and the guide in `py314` (Python 3.14).

| Work timed | Reproducible | Fast | Decision |
|---|---:|---:|---|
| Quickstart command | 32.59 (32.01–36.71) | 25.67 (22.77–28.99) | Opt in for PRs |
| Quickstart scoring only | 11.87 (11.84–11.92) | 2.51 (2.49–2.96) | Same 127,018 segment rows |
| Quickstart transport only | 5.66 (5.22–6.08) | 5.65 (5.19–7.38) | Same 1,821 histories |
| Python guide test command, compiled | 19.33 (19.24–19.43) | 19.39 (18.60–21.36) | Keep original example |
| Python guide test command, JIT disabled | 37.93 (37.44–38.34) | 18.84 (17.69–19.11) | Opt in on the reduced 256/4-history simulation only |

All ten quickstarts ran from empty checkpoints. The first pair had distinct
stems (`7df8d05a5828` and `7dcf1c8a01ef`), identical axes (218,127 line
nodes and 2,772 wide continuum nodes) and unchanged peak positions. Relative
integrated yield changes were +3.54e-8 and +1.97e-6, respectively, with
relative L1 of 7.16e-8 and 1.38e-4. These observations apply to this input.
They give no bound on errors in weak bins on other grids.

In a separate JIT-disabled trace of the reduced guide, the fast line
interpolator handled 1,247 rows on a 30,668-node grid. Both runs scored
all 2,772 continuum energies. The axes and peak locations matched, the
line relative L1 was 2.46e-7 and the continuum was identical. The test
checks provenance, shape, increasing coordinates and finite nonnegative
densities. It does not set a numerical reference for the guide.

Job 28099 measured the 30 and 31.5 keV HOPG peak test with 200 histories
per energy and seed 1. Four concurrent single-threaded lanes ran one
calculation per energy and mode with JIT disabled. The two calculations
totalled 970 s in reproducible mode and 100 s in fast mode. Interpolation
handled 14,710 and 14,270 rows on unchanged grids of 96,188 and 100,962
nodes. Both modes and the compiled reference peaked at 1,031.571626 and
1,054.405463 eV. The 2.2135% displacement differs from the first-order
prediction of 2.2940% by 3.51% relative, inside the 10% gate.

The smallest gap between a winning bin and its runner-up was 2.97e-4
of peak. The largest change in any bin was 4.76e-7 of peak. A gap
exceeding twice that change protects the peak index for these two inputs.
It says little about weak emission. The 50-history upper-tail test retains
the full reproducible spectrum and its clipped-window control. The
automatic grid reaches 7,600 eV. In a compiled CPU replay the 90% edge
above the peak fell at 2,322 eV. The test checks that edge against the
independent [historical stop of 2,600 eV](../../validation/beam-transport/line-grid-sinc-convergence.md#historical-hopg-catalog-resolution-non-validating)
and requires positive emission beyond it.

## October 2026 CPU audit

The audit for [#646](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/646)
separates dense-eigensolve oversubscription from test-memory pressure. Neither
requires weaker scientific assertions or a physics-model change.

### Baseline and data identity

The October baseline is `72087d7784c64d4855ba11f170724495b0c522b0`
(0.20.0), on `cluster-head` / `gpu-node`: AMD Ryzen 9 9950X3D,
32 logical CPUs, Python 3.14.6, NumPy 2.5.4 and pthreads OpenBLAS
0.3.34.106.0. Job 2493 requests 16 CPUs and 30 GiB, uses six xdist
workers with work stealing, and pins OpenBLAS to one thread per process.
Its recorded CPU affinity exposes all 32 logical CPUs; the scheduler CPU request
alone does not constrain that affinity.

Both the checkout workspace and Linux user-data stores were refreshed to
`tables-sbethe-4`, `tables-sbethe-positron-4`, `tables-elsepa-4`,
`tables-elsepa-positron-4` and `tables-bremslib-3`. `pyrite tables verify`
passes all 185 default pins. Fetch also installs the 84 positron SBETHE and
55 positron ELSEPA tables. Pytest clears the workspace/catalog environment and
isolates configuration, so workspace-only verification is insufficient: refresh
the user-data store before a remote test audit. Sync all tracked test and
repository assets as well as the runtime code.

The earlier runs 2345 and 2491 failed because of missing tables in the tier
pytest actually selected (and stale repository/configuration assets in 2345).
Their suite timings are excluded from the corrected baseline. The box's normal
config still names an old catalog; audit jobs use an empty `XDG_CONFIG_HOME`
and explicit catalog/workspace settings without editing that personal config.

### Corrected full-run results

Job 2493 passed: **10,009 passed, 271 skipped, 10 xfailed in 200.32 s**.
All setup/call/teardown durations and total-duration JUnit records were saved.
Per-test sampled protocol wall-time percentiles were p50 0.0052 s,
p90 0.0816 s, p95 0.3015 s, p99 2.0581 s; maximum 67.3034 s.
One full repetition was needed to replace the contaminated baseline; this is
not a repeated suite-level performance comparison. It follows exploratory full
runs, so filesystem and Numba caches are warm/retained, not reset.

| Largest call contributors | Call (s) |
|---|---:|
| `test_doc_blocks.py::test_python_api_workflow_executes_as_one_accumulating_namespace` | 67.30 |
| `test_coherent_windowed_line_grid.py::test_automatic_full_axis_yield_audit_uses_the_production_capture` | 45.37 |
| Axial main line `[110-0-cue_et_al]` | 19.65 |
| `test_continuum_floor.py` built-profile band, mose2 / wse2 | 16.31 / 15.89 |
| `test_mev_full_track.py` Geant4 gate, si_30mev | 15.15 |
| `test_angular_heatmap_app.py` default refinement/history normalization | 14.07 |

Worker busy times range from 168.78 to 191.10 s; the first worker finishes
21.16 s before the last. The capped-thread run has no multi-minute axial tail.
The two-second process-tree sampler peaks at 12.51 GiB summed RSS.

### Axial tail

Recovered job 2366 ran the two named axial tests (three parametrized cases)
with unchanged inputs, `max_order=16` (1089 basis waves), and fixed CPU affinity
`0-15`. Each run starts fresh Python processes; the serial process can reuse its
line cache across cases, while xdist caches are private to each worker. OS and
Numba caches were not flushed. These are whole-command wall times including
interpreter/pytest/worker startup and the RSS probe:

| Execution | BLAS threads/process | Repetition 1 (s) | Repetition 2 (s) |
|---|---:|---:|---:|
| Serial | 1 | 21.79 | 21.67 |
| Serial | 2 | 13.19 | 13.18 |
| Serial | 4 | 11.16 | 9.11 |
| Serial | 8 | 7.00 | 6.98 |
| Serial | 16 | 8.28 | 8.34 |
| Two workers | 1 | 24.71 | 23.91 |
| Two workers | 8 | 8.44 | 8.39 |
| Two workers | 16 | 649.51 | interrupted |
| Three workers | 1 | 25.86 | not run |
| Three workers | 16 | timeout at 1500 | not run |

The old benchmark checkout was `803995fd`; the named test, axial-state solver
and line-catalog implementation are unchanged between it and the current
baseline. It is retained as a separate experiment, not pooled with current-code
repetitions. The environment was not fully captured for that older run.

With two workers and 16 threads, the two reference calls took 645.65 and
641.96 seconds, versus a 2.01-second ordering case. This reproduces a long
end-of-suite tail under excess runnable BLAS threads, consistent with the
laptop's `numpy.linalg.eigh` stack samples. It does not prove that every minute
of the interrupted laptop run had the same cause. Cumulative worker CPU totals
are not individual test timings.

Current-code job 2494 repeats the identical three cases in fresh processes
on the same node (32 CPUs visible; 16 requested). All eight runs pass:

| Execution | BLAS threads/process | Repetition 1 / 2 wall (s) |
|---|---:|---:|
| Serial | 1 | 21.11 / 20.85 |
| Serial | 8 | 6.86 / 6.82 |
| Two workers | 1 | 24.11 / 24.10 |
| Two workers | 8 | 9.74 / 8.99 |

This confirms the serial/multiworker tradeoff without pooling the different
affinity conditions with job 2366. The current single-catalog diagnostic
(Si axis 110, 2.78 MeV, order 16) measures:

| Phase | One BLAS thread (s) | Eight threads (s) |
|---|---:|---:|
| Profile / extrema | 0.048 / 0.002 | 0.085 / 0.002 |
| One axial-state construction + solve | 0.467 | 0.122 |
| Independent 1089-square random symmetric eigensolve | 0.087 | 0.030 |
| Line-catalog assembly, including its own solves | 1.392 | 0.383 |
| Line yields | 0.003 | 0.003 |

The axis-111 catalog is 1.384 / 0.361 s. Diagnostic peaks are 429–435 MiB.
Separate cProfile runs find five `eigh` calls taking 1.875 / 0.476 s of own
time; four `axial_states` calls take 1.832 / 0.496 s cumulative, and the catalog
1.379 / 0.383 s cumulative. These overlapping diagnostic totals include the
extra standalone state solve and random eigensolve; do not sum them or treat
them as a partition of the reference tests. Eigensolves dominate this profile;
profile/extrema construction and yield accumulation are small. No solver
rewrite or reduced convergence order is warranted by these measurements.

For parallel CPU audits, start with `OPENBLAS_NUM_THREADS=1`, then measure larger
counts within the actual CPU budget. Eight threads improved this isolated
workload at two workers; it is not a safe blanket choice for six workers.
No default runner thread policy or eigensolver has been changed by this audit.

### Memory change

`test_channeling_states.py::test_presets_are_normalized_in_momentum_space[airy-2d]`
materialized the full complex amplitude tensor, then its density. Its fine
phase-resolution quadrature caused a multi-GiB transient even though the test
only returns a scalar norm. The test helper now evaluates 64 columns at a time,
contracts the first axis and retains only the marginal for the second axis.
Every original node, weight, preset and normalization tolerance is retained;
only floating-point reduction grouping changes. Production state amplitudes
and their solvers are untouched.

Fresh isolated processes, one BLAS thread, two repetitions each:

| Version | Test protocol wall (s) | Sampled process peak (GiB) |
|---|---:|---:|
| Original full tensor | 2.1089 / 0.6112 | 4.743 / 4.721 |
| Blocked integration | 0.4096 / 0.4213 | 0.3104 / 0.3103 |

Peak RSS falls about **93.4%**. The first baseline repetition has extra cold-use
cost; the measurements do not justify claiming a fivefold steady-state speedup.
All 47 state tests pass unchanged in 3.34 s, including the 12 normalization
presets and their original tolerances.

### Other memory candidates

These are worker peaks from the passing full run, not independent isolated
allocation measurements. The starting RSS shows inherited worker memory.
Keep these nodes remote, or cap any necessary isolated local reproduction.

| Node (under `tests/`) | Start / peak (GiB) |
|---|---:|
| `montecarlo/test_channeling_states.py` normalization `[airy-2d]`, before fix | 1.18 / 5.62 |
| `energy-grid/test_coherent_windowed_line_grid.py::test_windowed_auto_matches_a_fine_explicit_grid_on_identical_trajectories` | 1.25 / 4.60 |
| `dev/test_doc_blocks.py::test_python_api_workflow_executes_as_one_accumulating_namespace` | 0.53 / 3.14 |
| `energy-grid/test_coherent_windowed_line_grid.py::test_the_production_reducer_leaks_less_than_the_window_bound[hkl1]` | 1.18 / 2.84 |
| `montecarlo/test_channeling_directional.py::test_basal_kernel_depends_on_which_axis_carries_c` | 1.53 / 2.53 |

Airy is a demonstrated memory-pressure candidate and is fixed here. Historical
laptop OOM attribution cannot be proved without its OOM/cgroup logs; no such
logs were supplied. The remaining ranked cases are documented for safe routing,
not changed or weakened.

### Reproduction and interpretation

[The probe README](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/tree/main/checks/slow_test_audit) describes environment
setup, the full durations/JUnit/RSS command, isolated `/usr/bin/time -v` runs,
controlled BLAS/xdist comparisons and the axial decomposition/profile commands.
Run them in remote SLURM allocations, sequentially, with the same inputs and
cache policy. Preserve failed runs rather than presenting them as clean timings.

Raw evidence lives at `cluster-head:~/pyrite-646/out/<job-id>/`: 2493 is the corrected
full baseline, and 2494 holds memory-change validation, current axial repeats
and profiles. Job 2492 was cancelled while pending to correct the data preflight.
The [checked-in summary](data/slow-test-audit-2026-10-24.json) includes the environment, distribution, phase timings, memory ranking and worker totals. RSS sampling includes retained
worker memory and can miss transient allocations; process-tree RSS double-counts
shared pages and is not a cgroup memory measurement. A high ranked worker peak
names a candidate for isolation, not proof of historical laptop OOM causation.
