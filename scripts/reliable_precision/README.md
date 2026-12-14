# Reliable-precision confirmations

Use this harness for held-out campaigns that score full and candidate spectra
on the same transported histories. The private `pyrite.perf` reducer evaluates
each declared look and accepts the first passing look after the driver writes
and checks the pooled candidate spectrum.

## Prepare inputs

Use [grazing-si.json](grazing-si.json) as the `config.json` template. The
example reproduces the #1938 conditioned-IID reservation and ROCm timing cap.
Choose fresh offsets and supply a prior-seed inventory for a new confirmation.
The harness accepts several named arms in the same inventory. Each arm declares
its entry design, seed, draws, looks, warm-up offset, and campaign start offsets.
Use an explicit list for irregular starts. The conditioned adapter assumes a
Gaussian isotropic spot and an unrotated rectangular footprint.
The historical explicit-entry adapter runs on the pinned #1938 science
deployment. On current PyRITE, use an ordinary IID arm or set
`source_factory` on an arm to a `module:function` providing the stream receipt,
transport seed, engine options and incident weight.

Put these files beside the configuration:

| File | Contents |
| --- | --- |
| `policy.json` | Pinned numerical policy with science revision, lock and table digests, reference and pilot seeds, scene metadata, and reflection and grid digests. |
| `reference.json` | Independent reference report with the policy digest, continuation seeds, observable intervals, and process wall time. |
| `scales.json` | Observable names, independent calibration scales, and calibration inputs digest. |
| `exclusions.json` | Prior continuation seeds from tuning and other reserved populations. The driver adds seeds declared by the policy and reference. |
| `device.json` | Device and runtime metadata for this allocation. The worker also reports its selected device. |

The fixture factory takes the draw count and configured options and returns a
PyRITE case with production reflection selection and the fixed bremsstrahlung
grid. The worker checks the configured full and output grids and reflections
against the policy. Observable bands name a saved spectrum field, its energy
grid, its integration method, and its pooled-readback tolerance.

## Run and resume

Run `pyrite remote sync --pin` from the committed harness checkout. Use the
pinned science deployment identified by the numerical policy. Enter the harness
deployment and apply the environment exports printed by sync. Submit
`scripts/reliable_precision/launch.sbatch` on the matching CUDA or ROCm
partition. Set the GPU allocation, memory, time and log path in the `sbatch`
options. Use a run directory on the shared filesystem whose path stays the same
across Slurm jobs.

Pass `run RUN_DIR SCIENCE_DEPLOYMENT INPUT_BUNDLE` on the first submission and
`resume RUN_DIR SCIENCE_DEPLOYMENT` after an interruption. The launcher runs
deployment preflight and prints the audit after a successful session. For a
separate reservation review within an allocation, use the driver's `seal` and
`streams` commands:

```bash
pixi run --locked -e runtime-cpu python -m scripts.reliable_precision.driver \
    seal "$run_dir" --science "$science" --bundle "$input_bundle"
pixi run --locked -e runtime-cpu python -m scripts.reliable_precision.driver \
    streams "$run_dir" --science "$science"
```

The driver archives the inputs and binds the configuration, runtime, adapter,
contract, and stream reservations in `seal.json`. Resume verifies the same seal
and each completed attempt's receipt, including its acquisition and spectrum
digests. It warms a new worker, retains interrupted campaign files under
`interruptions/`, and restarts the affected campaign at unit 0 on its original
streams. Session receipts record warm-up time and classify interrupted sessions,
including unclean exits detected during recovery. Terminal numerical and
operational failures remain in the original inventory.

The timing boundary includes recurring setup, transport, scoring, reducer
decisions, and the validated pooled write. Per-unit `memory/` receipts contain
worker and driver RSS and memory-cgroup usage in bytes. Warm-up, memory sampling
and diagnostic persistence are outside the boundary. A null memory value means
the operating system did not expose that counter to the process.

## Replay and audit

Run the audit independently from the harness checkout:

```bash
pixi run --locked python -m scripts.reliable_precision.driver audit "$run_dir"
```

The offline smoke reads the #1938 evidence directory:

```bash
pixi run --locked python -m scripts.reliable_precision.smoke "$issue_1938_archive"
```

It feeds job 22398's archived score receipts and elapsed times through the live
32-99 loop and compares every first-passing decision. It also reconstructs the
derived 0–279 audit for job 22706 and checks it against the published post-hoc
report. Both replay paths work from score receipts. The live path checks raw
spectra and pooled readbacks. The fast test fixture
`tests/data/performance/22398-32-99.json.gz` contains job 22398's 32-99 contract,
offsets, acquisition rows and expected output receipts for all 12 campaigns.
