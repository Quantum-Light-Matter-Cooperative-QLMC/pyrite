# CXR node-window reducer qualification (#1787)

Baseline PyRITE `2ba4ded6c`. Archive Ferrite
`56dc57a7607bb6fc78db136081ed79a12fab8113`, including
`crates/pyrite-spectrum/src/node_window.rs`,
`crates/pyrite-spectrum/src/vector_sin.rs`,
`crates/pyrite-py/src/spectrum.rs`, and
`tests/montecarlo/spectrum/test_native_cxr_window_parity.py`.

## Caller audit

- The batched CPU scorer compacts surviving reflection/row lines in the current
  block and calls the reducer with one spectrum or three component targets.
  The per-HKL route compacts each reflection's surviving lines and invokes the
  same accumulator. The separate device batch queue is GPU-only.
- Each CPU call casts or borrows contiguous FP64 line and grid vectors, stacks
  target weights, plans the windows, and stacks three tail moments. A
  cumulative work partition, which charges direct windows for an extra grid
  traversal, produces up to 32 nonempty deterministic chunk slabs. Numba uses
  `prange` over the slabs with one grid-sized scratch buffer per chunk. Its
  strict specialization is cached by Numba, with no persistent window-plan
  cache at this boundary.
- The accumulator zeroes a fresh chunk/target/grid output and sums in chunk
  order. It deposits convolution and far-row moments into call-wide state.
  Finalization applies the direct and far terms and reuses the FFT kernel
  spectra across targets in that application.
- Ferrite borrows the same input/output arrays while holding the GIL and
  reuses one grid-sized scratch buffer across the serial chunk loop. The
  archived strict path evaluates an older vector sine polynomial with
  additional intermediate buffers. This port uses the archive's strict
  direct-argument sinc² polynomial to match the current baseline, including
  the exact-zero guard and the libm branch at the same threshold.
- `PYRITE_FERRITE_NODE_WINDOW=1` explicitly requires the wheel for this
  reproducible CPU reducer. Parallel Rust scheduling, fast-math variants,
  window planning, grouped windows, CUDA, bin-mean scoring, FFT tail
  evaluation and whole-case optimization are outside this measurement.
  The opt-in sits below the device return and the fast-math selection.
  There are no public API, model marker, checkpoint schema or identity changes.

## Parity coverage

The installed-wheel lane uses the compiled Numba reducer as the reference.
The archive-derived fixture includes nonzero initial output, empty and clipped
windows, all modes, convolution correction at and away from the pole, direct
tails, exact and adjacent representable resonance nodes, and the libm threshold.
It checks unchanged slices exactly and rejects an invalid window before
updating the output. The floating-point guard for this fixture is eight
binary64 epsilons in absolute units. The small fixture has weights and initial
values of order one, fixed update order and an allowance for platform libm
roundoff near zeros. The normal node-window cases also run with the wheel
forced and in a separate no-wheel lane.

## Paired benchmark

Run from the linked worktree with the release wheel installed in a temporary
site directory.

```sh
PYTHONPATH="$wheel_site" PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 \
NUMBA_DISABLE_JIT=0 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 2 \
pixi run --locked python -u .github/qualification/ferrite_cxr_node_window.py
```

One CPU thread for each reducer on an Intel Core i7-13620H, seed 1787,
three warmups and 15 alternating pairs per workload and measurement boundary.
The reducer timings include the native binding and exclude output reset.
The accumulator timings include conversion, planning, allocation, reduction
and tail deposits. The probe applies the final FFT/far tail outside the timed
region and checks the resulting spectra too. The benchmark uses a guard of
64 binary64 epsilons times the reference peak for aggregate comparisons, to
allow roundoff in long sums and avoid dividing by values near zero.

Linux x86-64, glibc 2.43, Python 3.13.18, NumPy 2.5.5, Numba 0.68.1,
Rust 1.93.1, maturin 1.16.0. Release wheel SHA-256
`cf7fa89d6352f2b2b134376b87c8474cdd23a9cf21fc4ef7e2895fef5a45cd3c`.
Lockfile SHA-256
`95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206`.

| Workload | Boundary | Numba median [min, max] ms | Ferrite median [min, max] ms | Median paired speedup [min, max] |
| --- | --- | ---: | ---: | ---: |
| Dense | Reducer | 9.787 [9.734, 10.029] | 17.172 [17.098, 17.295] | 0.572× [0.563, 0.580] |
| Dense | Accumulator | 10.384 [10.354, 10.732] | 17.785 [17.745, 17.974] | 0.584× [0.580, 0.599] |
| Sparse | Reducer | 0.893 [0.876, 0.992] | 1.264 [1.246, 1.303] | 0.706× [0.679, 0.776] |
| Sparse | Accumulator | 2.392 [2.337, 2.483] | 2.794 [2.717, 2.986] | 0.863× [0.821, 0.886] |

The dense input adapts the archive's synthetic MoS2 5 MeV shape to 8,192
rows, 400 grid nodes, 1 target and 32 chunks. It visits 3,237,300 window
points, with 100 convolution and 8,092 direct rows. The sparse input uses
8,192 rows, 4,096 nodes, 2 targets and 32 chunks. It visits 104,452 window
points, with 8,112 convolution and 80 far rows.

Both the chunk slabs and final spectra were byte-identical in both workloads,
with zero observed maximum absolute and peak-normalized error. The dense
reducer accounted for about 94% of Numba accumulator time and 97% of
Ferrite accumulator time. In the sparse case those shares were 37% and 45%.
Peak RSS was 194,528 KiB for the combined process, including JIT and FFT.
This is a process-wide measurement shared by both arms.

## Disposition

Keep the reducer private and opt-in. Skip production-boundary qualification
for this implementation. The candidate was slower even with a matched
one-thread budget at the accumulator boundary, where setup and tail deposits
dilute the kernel delta. These measurements cover the one-thread Linux CPU
slice. The enabled CI matrix is responsible for cross-platform parity.
