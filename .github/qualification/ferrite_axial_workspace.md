# Ferrite axial MCWF workspace qualification

[#1797](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1797)
profiles the CPU caller at PyRITE `acc3f7ff57982abf770e317a351ba9152df2c59e`.
The [archived stepper](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/56dc57a7607bb6fc78db136081ed79a12fab8113/crates/pyrite-quantum/src/axial_step.rs#L187-L246)
caches directional RustFFT plans and a potential phase. Its advance call
allocates one transpose slab and a scratch slice per admitted history, which
it reuses until a jump crossing or observation boundary. The archived Python
binding copies the lagged spectrum, full kinetic factors, live mask and
thresholds at each handoff. The current energy-resolved CPU caller advances
one history at a time in global history order, with a per-run energy solver
LRU. Admission chunk size does not set the CPU FFT batch size.

## 64×64 caller

Linux x86-64, Intel Core i7-13620H logical CPU 14 (no SMT sibling),
CPython 3.13.18, NumPy 2.5.5, SciPy 1.18.1. The fixture ran 24 histories in
Si ⟨001⟩ at 293.15 K, one projected cell, 100 steps of 10 Å, and seed 17.
It used the default TDS and electronic mechanisms and complex128 FFTs.
Incidence cycled through 990, 1,000 and 1,010 keV with eight histories per
energy, admission chunk eight, and capacity three. Density and survival
were recorded at 0, 500 and 1,000 Å.

The [probe](ferrite_axial_workspace.py) compares the current caller with
temporary SciPy `overwrite_x=True` wrappers. The overwrite arm tests FFT
output allocation and copying. The phase product still allocates. One
warm-up per arm preceded nine pairs in alternating order. Each
invocation builds a new solver cache. Separate passes gather profiles,
allocation peaks, and actual cache builds.

```sh
export PYTHON_CPU_COUNT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 14 pixi run --locked python \
  .github/qualification/ferrite_axial_workspace.py caller 64 100
```

| Metric | Current | SciPy overwrite diagnostic |
| --- | ---: | ---: |
| Warm wall seconds, median [min, max] | 2.601 [2.459, 2.694] | 2.506 [2.396, 2.824] |
| Traced peak, bytes | 118,106,386 | 118,106,478 |
| Solver builds / peak resident | 3 / 3 | 3 / 3 |

Three timing pairs had an arm below 97% process CPU time divided by wall
time and were excluded. The retained six pairs showed a median wall reduction of
3.8%, ranging from 6.6% slower to 6.3% faster. First baseline call was
3.364 s. Both arms ran in the same process, which reached 349,244 KiB RSS
during timing and tracing combined. The traced peaks measure Python/NumPy
allocations. Per miss, the baseline cache retained 8.81–8.93 MB and reached
22.70–22.82 MB of incremental traced allocations. One complex128 wave slab
at the caller's batch size is 65,536 bytes.

In a separate 3.438 s baseline profile, crystal profile and solver builds
took 1.895 s cumulatively, including 1.127 s for TDS setup. Axial FFT
wrappers accounted for 0.613 s, with 0.354 s in the SciPy DUCC transform.
The kinetic half-factor method accounted for 0.015 s, and jump handling
for 0.442 s. These are cumulative timings and some rows are nested.
Survival, bin counts and jump counts agreed exactly. Maximum absolute
difference in aggregate density was 1.07 × 10⁻¹⁴ against probe tolerances
of 10⁻¹¹ absolute and relative.

## Grid and live-batch extension

Each extension case attempted five alternating warm pairs with the same
one-core controls. The energy caller varied the grid at fixed 100-step
depth, 24 histories and three recurring energies. The direct solver held
one prepared 1 MeV solver per process and ran batches of 1, 8 or 32
histories from a 0.25 Å Gaussian waist. The direct fixtures retained every
history at the sampled depths. They used the same step, depths, mechanisms,
seed and precision as the 64×64 caller. Run the 32-history case with the
same environment exports as above.

```sh
taskset -c 14 pixi run --locked python \
  .github/qualification/ferrite_axial_workspace.py direct 64 32 --repeats 5
```

Wall times are median [min, max] in seconds. Paired reduction is
`100 × (current − overwrite) / current`. Positive values mean less elapsed
time. The 97% CPU-to-wall filter applies to both arms.

| Direct grid / history batch | Retained | Current wall s | Overwrite wall s | Paired reduction % | Traced peak MiB, current / overwrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32×32 / 1 | 5 | 0.0162 [0.0154, 0.0168] | 0.0164 [0.0158, 0.0167] | −2.7 [−6.6, 4.0] | 0.99 / 0.99 |
| 32×32 / 8 | 5 | 0.0541 [0.0521, 0.0555] | 0.0524 [0.0495, 0.0543] | 2.1 [−0.6, 5.2] | 1.44 / 1.44 |
| 64×64 / 32 | 5 | 0.739 [0.706, 1.012] | 0.687 [0.666, 0.701] | 7.3 [3.2, 31.2] | 12.40 / 12.28 |
| 128×128 / 8 | 4 | 0.762 [0.730, 0.774] | 0.722 [0.706, 0.766] | 3.6 [0.5, 6.8] | 16.78 / 16.78 |

FFT wrappers accounted for 32–49% of profiled direct runtime. Half-factor
evaluation accounted for 0.3–9.0 ms per direct run and jump handling for
7–230 ms. The larger direct batches showed a modest time reduction. The
maximum traced peak reduction was 127,039 bytes at 64×64 / 32, about 1%.
All four direct fixtures matched survival, sink depths and
jumps, including the sampled cumulative jump histories. The maximum
absolute observable difference was 1.60 × 10⁻¹⁴.

For the expression `fft2(phase * ifft2(lagged))`, the current Python
code can hold two temporary complex slabs at once, in addition to the lagged
spectrum. One slab is `16 × nx × ny × batch` bytes. For the direct rows above
these slabs are 16 KiB, 128 KiB, 2 MiB and 2 MiB, respectively. The overwrite
arm can remove one slab from the expression's peak on contiguous inputs
where SciPy aliases its output. These byte counts describe explicit array
lifetimes and exclude backend scratch, jump operators and setup buffers.
The separate traced peaks include those other Python/NumPy allocations.

| Energy caller grid | Retained | Current wall s | Overwrite wall s | Paired reduction % | Traced peak MiB, current / overwrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 5 | 1.923 [1.860, 1.992] | 1.875 [1.834, 2.521] | 1.4 [−31.1, 4.5] | 112.63 / 112.63 |
| 128×128 | 5 | 3.428 [3.177, 3.484] | 3.172 [3.149, 3.325] | 4.6 [0.4, 8.1] | 112.63 / 112.63 |

One extension pair was excluded at 128×128 / 8 direct. The 32×32 caller
overwrite outlier and 64×64 / 32 direct baseline outlier passed the
CPU-to-wall filter and remain in the ranges. Timing variability persisted
despite pinning. Peak RSS across timings and tracing was 305–306 MiB for
the direct fixtures and 342–348 MiB for the additional complete callers.

The first caller invocation took 2.637 s at 32×32 and 3.752 s at 128×128.
Both arms built three solvers and reached three resident entries per call.
Baseline per-miss retained allocations were 4.96–5.08 MB at 32×32 and
9.89–10.01 MB at 128×128, with incremental build peaks of 22.48–22.59 MB
and 23.59–23.70 MB, respectively. The explicit single-history complex
slab was 16 KiB at 32×32 and 256 KiB at 128×128.

Axial FFT wrappers took 0.246 s of the 2.766 s profile at 32×32 and
0.870 s of the 3.452 s profile at 128×128. Crystal profile and solver
construction together took 2.209 s and 1.455 s, respectively. Kinetic
half factors took 4 and 23 ms. Survival, bin and jump counts agreed
exactly on both grids. The maximum caller density difference over all
three grids was 1.25 × 10⁻¹⁴.

**Disposition.** Defer the native workspace port for the measured energy
caller. The overwrite diagnostic reduced wall time in all five retained
128×128 pairs, with a 4.6% median reduction and a 0.4% smallest reduction.
At 32×32 and 64×64 the paired ranges cross zero. Traced caller peaks are
effectively equal across arms at every grid. The larger direct batches
show where FFT allocation can matter, while the energy caller always
advances one history. The archive binding adds boundary copies. A reusable
workspace would also need ownership across the Python jump handoff.
Keep the current solver and checkpoint identity for this slice.

The overwrite baseline measures the existing SciPy FFT engine. The native
workspace qualification below uses its own matched SciPy control.

## Opt-in RustFFT workspace

The installed wheel adds a sequential complex128 depth step based on the
archived Ferrite layout and RustFFT 6.4.1. The qualification probe replaces the
private CPU step factory for its candidate arm. One workspace owns the
forward and inverse axis plans, a copy of the potential phase, one transpose
grid, and one shared FFT scratch buffer. It reuses them across the admitted
batch and across depth steps. The native call borrows the Python lagged
spectrum mutably and the full kinetic factors read-only. Python applies the
inverse/forward boundary transforms for entry, observations, and jumps,
updates kinetic factors after electronic kicks, and owns masks, RNG streams,
and the norm comparison. The energy caller releases the workspace after each
history and maintains the same energy-solver LRU and checkpoint format.

Native timings below use a Linux aarch64 Cortex-A76, logical CPU 3, with CPython
3.13.18, NumPy 2.5.5 and SciPy 1.18.1. Both arms use one CPU and complex128.
Use the threading settings above, add the installed wheel to `PYTHONPATH`,
and run, for example:

```sh
taskset -c 3 pixi run --locked python \
  .github/qualification/ferrite_axial_workspace.py step 64 1 --repeats 7 --candidate native
taskset -c 3 pixi run --locked python \
  .github/qualification/ferrite_axial_workspace.py caller 128 100 --repeats 5 --candidate native
```

The isolated step uses a seed-17 synthetic wave and fixed unitary phases.
Both arms advance it 100 times. It excludes planning and both start from the
same spectrum. Cold setup includes loading the extension and first planning.
Warm setup builds a fresh workspace with the extension already imported.
Each row reports retained pairs after the 97% CPU-to-wall filter. Explicit
bytes cover the prepared phase, transpose and FFT scratch, excluding
RustFFT plan metadata and internal tables. For the single worker, the
transpose uses 16,384, 65,536 and 262,144 bytes at the three grid sizes, plus
0, 1,024 and 2,048 scratch bytes, respectively. The retained phase uses the
same bytes as the transpose. The worker reuses these buffers for each history.

| Grid | Pairs | Current ms | Native ms | Paired reduction % [min, max] | Cold / median warm setup ms | Explicit bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 7 | 10.25 | 2.38 | 77.1 [74.0, 78.7] | 1.70 / 0.0046 | 32,768 |
| 64×64 | 6 | 15.25 | 13.34 | 12.1 [11.0, 16.2] | 1.32 / 0.0125 | 132,096 |
| 128×128 | 4 | 79.81 | 86.66 | −8.6 [−17.2, 29.1] | 5.74 / 0.367 | 526,336 |

The isolated runs stayed within 3.95 × 10⁻¹⁴ maximum absolute complex
difference against the 10⁻¹¹ absolute and relative budget. The crossover
between 64×64 and 128×128 was measured on this ARM host. The 128×128 timings
varied enough to span both faster and slower pairs.

Repeated glibc allocation measurements across 32 simultaneously retained
workspaces gave median per-workspace estimates of 33,317, 133,916 and 530,210
bytes at 32×32, 64×64 and 128×128, respectively. This includes the plan and
buffer allocations plus allocator overhead. It measures retained memory
after preparation.

### Complete axial runs

The 64×64 direct batch of eight used the same 1 MeV Si fixture described
above. Only one of five warm timing pairs met the CPU-to-wall filter. It
took 0.331 seconds in SciPy and 0.296 seconds in Ferrite. Across all five
pairs the native wall reduction ranged from 4.8% to 33.7%. The density
difference was 8.66 × 10⁻¹⁵ and the jumps and survival agreed exactly.
Traced peak was 4.21 MiB in both arms.

The 128×128 energy caller used 24 histories, three recurring energies and
100 steps with the same admission, observation and RNG settings as the
earlier caller probe. Two of five timing pairs met the CPU-to-wall filter.
SciPy took 6.637 and 5.351 seconds, and Ferrite took 5.724 and 6.754 seconds,
respectively. Those pairs span a 13.8% improvement and a 26.2% regression.
In a separate 6.815-second baseline profile, FFT calls accounted for 2.021
seconds cumulatively, crystal and solver setup for 2.099 seconds, and
jump handling for 1.157 seconds. Both arms built three solvers and kept three
resident. Traced peak was 112.63 MiB in both arms, with 340.5 MiB process
peak RSS across the combined timing and tracing passes. Separate
single-invocation processes reached 297.6–299.6 MiB RSS in two SciPy runs and
297.8 MiB in one Ferrite run. The caller agreed exactly on bin and jump counts
and survival. Maximum absolute density difference was 1.20 × 10⁻¹⁴.

A timing-only repeat used the same fixture, one warm-up per arm and five
alternating pairs. Four pairs met the filter. SciPy median wall time was
7.309 seconds and Ferrite was 6.158 seconds. The median paired reduction
was 7.1%, ranging from 0.3% to 25.2%.

**Disposition.** Keep the native workspace as an opt-in qualification
candidate. The timing-only repeat showed a possible 128×128 caller gain,
while the first set included a regression larger than any retained gain.
Traced peak memory was effectively unchanged. Keep
the current CPU solver, cache admission and model and checkpoint identity.
The qualification compares same-mode replay. It leaves cross-mode
checkpoint compatibility and production backend selection undecided.

### Installed-wheel checks

Seven installed-wheel tests passed. The small NumPy reference covers
rectangular grids, inverse normalization and unitary norm. The trajectory
fixture checks exact jump counts, cumulative jump histories, sink depths,
survival and the next eight raw Philox draws per electron. Its exit angular
spectrum matches at 10⁻¹¹ absolute and relative tolerance, and its
integrated spectrum agrees with survival within 3 × 10⁻¹⁴. The real energy
caller resumes from a completed-history checkpoint with different chunk and
cache admission, reproducing per-bin density, coherence, survival, counts and
jumps bit for bit. Eight existing checks also passed with the native step
selected, covering batch independence, jump-hook absorption, the free-grid
unitary oracle, energy-resolved evolution and W line helicity.
