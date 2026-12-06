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
untimed warm-up per arm preceded nine pairs in alternating order. Each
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
time and were excluded. The retained six pairs showed a median speedup of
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

**Disposition at this checkpoint.** The matched 64×64 caller gives no
repeatable speedup or allocation-peak benefit from the overwrite
diagnostic. Larger grids and live batches remain to be measured.
The native stepper, installed-wheel parity, spectra, RNG draw contracts
and checkpoint replay are open. The probe is developer-only and leaves
the solver and checkpoint identity at their existing values.
