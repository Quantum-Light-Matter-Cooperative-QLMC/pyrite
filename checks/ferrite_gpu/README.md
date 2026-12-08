# Ferrite GPU formation pilot

The CubeCL CUDA kernel ports the coherent CXR formation factor from
[Ferrite](../../native/ferrite/src/formation.rs) and fuses it with the phase
argument and optional window from
[PyRITE](../../src/pyrite/montecarlo/spectrum/cxr/_formation.py). The input
columns are FP64. Each GPU thread computes one piece–energy pair and writes
one interleaved complex128 value. The pilot uses the existing series switch
and the inclusive cutoff. The [formation derivation](../../docs/validation/radiation-physics/coherent-formation-absorption.md)
owns the model, assumptions, and transparent limit.

The CuPy arm calls the existing array-expression `formation_profile` from the
same checkout. A CUDA C++ control uses the same workgroup size, buffers,
arithmetic and single-launch boundary as the CubeCL port. Other coherent routes already fuse formation into a scoring or
reduction kernel. The comparison covers formation-grid materialization only.

## Reproduce

Build the standalone Rust program from the pinned checkout. The measured
build used Rust 1.95.0 and the CUDA 13.2 driver bindings.

```sh
CUDARC_CUDA_VERSION=13020 cargo +1.95.0 build --locked --release \
  --manifest-path checks/ferrite_gpu/Cargo.toml
```

Use `pyrite remote sync --pin` to stage the measured revision. Apply the
exports it prints. Set `CUDA_PATH` to the CUDA toolkit prefix containing
`include/cuda_runtime.h`. For the lab's locked `runtime-nvidia` environment,
this prefix is `$deployment/.pixi/envs/runtime-nvidia/targets/x86_64-linux`
after `pixi install --locked -e runtime-nvidia`. Submit from a writable
results directory with the deployment as the job's working directory.

```sh
sbatch --partition=gpu-cuda-dev --gres=gpu:t400:1 --cpus-per-task=2 \
  --mem=4G --time=00:04:00 --chdir="$deployment" \
  "$deployment/checks/ferrite_gpu/run-slurm.sh" "$binary"
```

The benchmark writes per-call samples and parity errors in two JSONL files
under the Slurm job ID. It runs five warmups and 25 samples per mode and
reverses the arm order in a fresh process. The seeded dense fixtures mix
transparent, uniformly damped and asymmetrically damped pieces. The 3 × 5
fixture exercises zero phase, both sides of the series switch, the next
representable value above the inclusive window edge, an opaque piece and a
partial workgroup. The component gate is `atol=rtol=1.8e-15`.

Resident samples start with device inputs and synchronize before stopping.
The two fused arms reuse a device result buffer. The array-expression arm
uses its warmed CuPy allocation pool. Host samples time input uploads, execution and retrieval of the full
complex result. Both arms start with the same packed host columns. Fixture
generation, staging files, process startup, and initial JIT compilation are
outside those timings.

## Results

Slurm job **21876** used deployment `13d619470cb7` on a 2 GiB NVIDIA T400
with driver 620.70.06 and two allocated CPUs on an AMD Ryzen 9 9950X3D.
The locked environment reported CuPy 14.2.0, NumPy 2.5.5, CPython 3.13.18
and CUDA runtime 13.4. The pilot used CubeCL 0.10.0 and the Rust release
binary from job **21875** at `3013781ddaf5`. The jobs used identical Rust
source, manifest and lockfile. The binary SHA-256 was
`544e60bfa68e67bdbb7b06d1ad8ea84052498bf517e72b8976deb509e54f104c`.

Times are synchronized wall milliseconds, median [min, max], across 50
samples from the two run orders. The small 3 × 5 fixture is a parity check
and is excluded from the performance table.

| Pieces × energies | Cutoff | Boundary | CuPy expressions | Fused CUDA control | CubeCL |
| --- | ---: | --- | ---: | ---: | ---: |
| 8 × 1024 | none | Resident | 0.248 [0.214, 0.262] | 0.073 [0.056, 0.089] | 0.077 [0.058, 0.091] |
| 8 × 1024 | none | Host | 0.281 [0.260, 0.314] | 0.125 [0.096, 0.143] | 0.102 [0.086, 0.123] |
| 8 × 1024 | 8 | Resident | 0.236 [0.225, 0.256] | 0.035 [0.030, 0.037] | 0.033 [0.031, 0.044] |
| 8 × 1024 | 8 | Host | 0.283 [0.261, 0.309] | 0.088 [0.077, 0.107] | 0.061 [0.051, 0.065] |
| 32 × 2048 | none | Resident | 0.934 [0.917, 0.951] | 0.372 [0.360, 0.392] | 0.521 [0.470, 0.530] |
| 32 × 2048 | none | Host | 1.120 [1.097, 1.143] | 0.558 [0.548, 0.581] | 0.528 [0.495, 0.533] |
| 32 × 2048 | 8 | Resident | 0.981 [0.964, 0.997] | 0.164 [0.157, 0.171] | 0.319 [0.276, 0.326] |
| 32 × 2048 | 8 | Host | 1.167 [1.149, 1.189] | 0.351 [0.340, 0.362] | 0.326 [0.289, 0.339] |
| 128 × 5000 | none | Resident | 7.475 [6.950, 8.014] | 2.378 [2.361, 2.389] | 2.826 [2.521, 3.146] |
| 128 × 5000 | none | Host | 8.218 [8.199, 8.248] | 3.643 [3.614, 3.714] | 3.638 [3.284, 3.968] |
| 128 × 5000 | 8 | Resident | 7.629 [7.608, 7.651] | 0.987 [0.985, 0.993] | 1.125 [1.076, 1.139] |
| 128 × 5000 | 8 | Host | 8.903 [8.885, 8.944] | 2.253 [2.235, 2.287] | 1.937 [1.909, 1.961] |

The largest workload uploads 86,144 bytes and returns 10,240,000 bytes. Its
unwindowed CubeCL speedup over CuPy expressions varied from 2.22× to 3.16×
resident and 2.08× to 2.45× host-to-host across run orders. The windowed
speedup was 6.77–6.78× resident and 4.60× host-to-host. The fused CUDA control
matched or improved on most of the resident savings. CubeCL took 14–19%
longer on the largest resident grid, tied the control on the unwindowed
host median, and took 14% less time on the windowed host case.

Both fused implementations passed the FP64 component gate in both run
orders. Maximum absolute error against NumPy was `3.89e-16` real and
`1.04e-16` imaginary. Job-level CPU peak RSS was about 1.23 GiB. One-second
GPU samples reached 252 MiB of device memory use and 75% utilization over
the combined run. These peaks combine setup and all arms.

The results support fusing dense formation-grid materialization on the T400.
For an integration decision, compare the fastest fused implementation
against the existing coherent scorer on a full case with the reduction and
device-buffer lifetime included. The benchmark scope is one GPU and one
FP64 scoring primitive.

## Complete FP64 coherent scorer replay

`score_case.py` transports 128 histories at 100 keV through a 10 μm HOPG
slab at 30° tilt and evaluates the (0, 0, 2) reflection at 119°
observation angle. The 0.00001 pC bunch contains about 62.4 physical
electrons, below the 128 sampled histories. It reuses the same transport rows for both scoring arms
on explicit 1,000–2,800 eV grids of 512 and 4,096 nodes. The CUDA control
receives the scorer's existing columns without packing a second input
matrix. The real scorer still builds the propagation phase, reduces both
polarizations, normalizes the spectrum, and returns it to the host.

The scorer run uses the same deployment and scheduler procedure above. On
a 2 GiB T400, set `PYRITE_MC_RESOURCE_POLICY=balanced` before submitting
to leave a nonzero scoring budget. Pass `score-case` in place of the Rust binary. Each grid and boundary
gets three warm pairs and nine timed pairs, alternating which arm starts.
The resident boundary uses staged tracks and the host boundary includes a
fresh track upload each time. Both include host spectrum readback. Each call
starts with a fresh case-local table cache. One separate instrumented pass
reports formation calls, cells, CUDA stream elapsed time around formation,
and device allocator pool growth. Pool growth measures reserved bytes after
that call relative to a released pool.
