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
