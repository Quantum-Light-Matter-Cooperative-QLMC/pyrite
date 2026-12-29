# GPU work and accuracy audit

Use the [remote worker setup](../../docs/repo-design/compute/index.md) and a
pinned clean deployment. Run these commands in an allocated GPU job with
the bundled catalog, a provisioned locked environment and one host thread.
For ROCm use the repository's [environment helper](../rocm/env.sh) to
select the matching HIP build before the first CuPy import. The transport
core is named `cuda` for both CuPy backends.

```bash
# On an allocated worker, set PYRITE_MC_BACKEND=cuda or rocm, and
# PYRITE_PIXI_ENV to the matching provisioned environment.
export PYRITE_MATH=reproducible
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
function gpu_compare() {
    pixi run --as-is -e "$PYRITE_PIXI_ENV" python -m checks.gpu_algorithms.compare "$@"
}
gpu_compare standard lines continuous tables band
gpu_compare standard preview early late tight quickstart
gpu_compare standard hopg silicon mos2 dense selection fine
gpu_compare standard --phase transport early quickstart compound
gpu_compare standard --phase streamed hopg
gpu_compare fast hopg silicon mos2 dense quickstart selection boundary
gpu_compare combined quickstart preview dense
gpu_compare repeatability explicit
gpu_compare standard --phase transport early --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
gpu_compare fast dense --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
export PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
gpu_compare standard axial axial-mixture axial-deep
gpu_compare standard lines continuous tables
gpu_compare standard band preview dense hopg silicon mos2 selection quickstart
gpu_compare standard --phase transport early quickstart compound
gpu_compare fast hopg silicon mos2 dense quickstart explicit selection boundary
gpu_compare combined quickstart preview dense hopg silicon mos2
gpu_compare fast hopg silicon mos2 dense --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
```

The driver emits one JSON object per `GPU_AUDIT` line. Each arm gets two
warmups. The first may populate the energy-grid cache. The second and
every measured call must agree within each arm. Five pairs alternate
execution order. Each call includes host setup, device work and a final
synchronization. Output copies and hashing happen afterwards. A separate
call counts work and tracks CuPy pool allocations after releasing free
blocks. The pool excludes library workspaces and CPU memory. Process RSS
is the cumulative high-water mark for the worker.

- `standard` restores the old first-block span, repeated photon completion,
  edge totals, unused output and tail buffers, dense potential tables,
  leading zero band weights and per-ray rate rows in the baseline on
  the **same build**. For axial
  propagation it restores per-electron draws, mixture indices read on the
  host and fresh boolean gathers at each depth. The trial runs
  production code. Both scientific digests must match. The transport phase
  includes every segment column and the adaptive stopping record. Private
  timings and the adaptive wall clock are excluded. Escaping photons
  retain their infinite flight distance in the digest.
- `fast` compares the same case with `math="reproducible"` and `math="fast"`.
  Only the final line spectrum may change. Check the peak location, sign,
  integrated yield, relative L1 and errors in individual bins before
  detector broadening. The command fails on an unrequested backend,
  recovery, unstable result or exceeded error limit.
- `combined` pairs the earlier work in reproducible mode with the current
  fast path. It checks the same error limits as `fast`. Use these samples
  for total speedups. Multiplying the other ratios mixes separate runs.
- `repeatability explicit` measures the pre-existing FP32 explicit-window
  scatter separately. Its FP64 atomic additions can land in different
  orders. Each sample must use the scatter and bypass the fast scorer.
  Only `spec` may change, within $10^{-12}$ of peak and in relative L1
  against the first measured reference. These `GPU_REPEAT` records include
  the raw hashes and errors. They contribute no timing or parity claims.

Runs with `--seed-offsets` repeat the numerical and routing checks on
seven further seeds. The single timed pair per extra seed is excluded
from speedup estimates.

The [shared CPU fixtures](../cpu_algorithms/compare.py) pin materials,
seeds and grids. [Additional fixtures](workloads.py) cover an early freeze,
a late line stop, tight joint precision, coarse preview, narrow continuum
band, repeated versus continuous photon energies and static table storage.

### Independent control on main

The [fixture file](workloads.py) can run from standard input on a pinned
deployment of `1c0bd98947ef`, the main revision with the CPU audit.
Include its contents in the job script's here-document or redirect the
file into the worker interpreter. Keep the same environment, precision,
working directory and preflight as above. The standalone command calls the
original runner directly. No code is installed into the old deployment.

```bash
pixi run --as-is -e "$PYRITE_PIXI_ENV" python - quickstart < "$AUDIT_FIXTURES"
pixi run --as-is -e "$PYRITE_PIXI_ENV" python - --phase transport early quickstart compound < "$AUDIT_FIXTURES"
```

Each `GPU_MAIN` row gives the scientific digest and three warm samples
after two warmups. Compare the digest with the standard production result
or the reproducible arm of a fast pair. Timings collected in separate
jobs are unpaired and can reflect differences in load or clock rate.
