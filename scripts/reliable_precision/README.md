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

### Choose the confirmation criterion

To evaluate held-out campaigns, set `confirmation.alpha_per_bound`,
`confirmation.attainment_floor` and exactly one conditional floor in
`config.json`. The seal binds the choice before acquisition. Both modes keep
the same stopping checks, including the campaign half-width, numerical debit
and whole-unit variance diagnostics.

- `conditional_coverage_floor` tests whether the campaign interval, including
  its numerical debit, encloses the independent reference interval. Partial
  overlap is unresolved and contributes no success to the lower bound.
- `conditional_accuracy_floor` tests the delivered estimate against the
  absolute allowance. For each observable, both endpoints of the reference
  interval must lie within `absolute_target` of the output center. For a
  symmetric reference this is the absolute difference of the two estimates
  plus the reference half-width. The harness sets the allowance to
  `relative_target` times the independent calibration scale. The audit reports
  `reference_accuracy` and `conditional_reference_accuracy`. These describe
  agreement within the allowance and give no evidence of interval coverage.

Attainment counts usable outputs among all attempts. Conditional success
requires every observable to pass in the same usable output. Missing attempts
withhold both exact one-sided lower bounds. For the hard-brem design, use a
separate 99% reference, an allowance of 10% of each calibration scale and
`{"alpha_per_bound": 0.025, "attainment_floor": 0.90, "conditional_accuracy_floor": 0.95}`
as the confirmation object.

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

## Paired tungsten continuum pilot

For the experimental #1939 route, select
`scripts.reliable_precision.fixtures:tungsten_slab` with `energy_keV` and
`thickness_ang` (angstrom). The factory uses a point beam at 10° tilt and
100° azimuth with a 5 × 5 mm footprint. It pins `math_mode="reproducible"`
even when the environment or user configuration requests fast math.
Use `math_mode="fast"` only for a separately identified engineering
comparison. Use unconditioned IID draws. The
worker transports one population, scores the full monitor, then scores the
pruned output on those same histories. Set the configuration's `scoring`
field to the following object.

```json
{
  "full": {"continuum": "analog"},
  "output": {
    "continuum": "bremslib-final-continuum-pruning-v1",
    "threshold": 1e-8,
    "coarsen": [8, 8]
  }
}
```

The worker accepts `[4, 4]` and `[8, 8]` at `1e-8` and a separate `[8, 8]`
trial at `1e-9`. Lowering the transmission threshold keeps more pieces.
Fix both settings before sealing a campaign. A failed attempt stays in its original inventory.

Each of `line_grid_sha256`, `brem_grid_sha256` and `hkl_sha256` in the policy
uses a single `fixed` key. Hash the corresponding `E_grid_line.tolist()`,
`E_grid_brem.tolist()` and empty reflection list with `canonical_json_digest`.
Use the actual target's independent calibration, reference and stream exclusions.

Each hashed output NPZ retains `brem_omission_bound` on `E_grid_brem` in
photons/(eV sr incident electron). Acquisition and replay check the certificate
and observed score difference against the node budget of
`1e-6 * max(retained, 1e-9 * full_peak)`. Only the observed difference receives
additional subtraction slack of `1e-12 * full_peak`. See the
[bound derivation](../../docs/validation/radiation-physics/absorption-pruning-escape-bound.md).
A missing capture fails the attempt. Keep the bounds with their individual
realizations. The pooled spectrum uses the accepted prefix, and the reducer
computes its transfer debit directly from paired observable scores. Include
both scoring calls and the writes of spectra and certificates in the timing. This pilot supplies no
population bound or change to production stopping.
