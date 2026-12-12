# Fixed-grid CUDA CXR launch benchmark

The probe measures the finite-prism face query used by incoherent CXR
escape geometry. It compares the array implementation with a single
CUDA launch that computes the same distances and selects the same face.
The candidate runs only inside the probe.

King job 22605 scored 878,143 resident rows from 40,000 seeded HOPG histories
at 30 keV with FP64 transport, FP32 scoring, fixed reflections, and 400 CXR
nodes. It covers joined scoring, eight 5,000-history blocks, and a full
population whose final block is split into 4,000 and 1,000 histories.
The joined and eight-block spectrum digests match King job 22598.

On eight blocks, the warm whole-score median fell from 253.06 to 234.18 ms,
and the CXR-only median fell from 106.38 to 91.82 ms across 12 paired
repeats. CXR launches fell from 5,560 to 4,080. The joined timing difference
was within run variation. Benchmark details and the decision are in [#2008](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2008).

## Compare the recorded runs

From the repository root, set `study=checks/cxr_launch_2008` and run:

```bash
pixi run --locked python "$study/verify_fp64.py" "$study/results" "$study/results/historical-22598.json"
pixi run --locked python "$study/summarize_trials.py" "$study/results"
```

The results directory includes job 22605's raw timing and digest records and
the CUDA API attribution derived from its Nsight SQLite export. The original
harnesses and full traces are archived on King under
`~/dev/pyrite-benches/2008-fixed-grid-cxr/`.

## Replay on King

Use `pyrite remote sync --pin` from a clean checkout at
`0e076b190d796f608b5be274448d3d791b0a231e` to stage the historical runtime and
catalog. Keep the deployment path and the exports from the sync. Put those
exports in an environment file on King and copy this directory to King as the
harness. On King, pass absolute paths for the deployment, environment file,
harness directory and output root:

```bash
sbatch --job-name=cxr2008-0e076b190d79 "$harness/replay.sbatch" \
    "$deployment" "$env_file" "$harness" "$output_root"
```

The wrapper runs the parity and timing, allocator, cProfile and Nsight Systems
passes in separate processes. The job directory contains the JSON records,
profiles, SQLite export and checksums. Pass `trace.sqlite` to
`summarize_trace.py` to regenerate the attribution report.

## Escape endpoints and reflection tables

King job 22657 replayed the same resident HOPG rows, with the original
finite-prism fusion enabled in every blocked arm. The four arms were the
reference, endpoint fusion, case-scoped reflection-table reuse, and both.
The whole-score table arms used the cache landed in [PR #2016](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/pull/2016).
The joined score was a control. All arms reproduced the prior spectrum
digests, and the blocked escape owners, fractions, and endpoint arrays
matched bitwise, including the 22,237-row tail.

| Replay | Table reuse over reference | Endpoint fusion over table reuse |
| --- | ---: | ---: |
| Eight blocks, whole score | 15.15 [1.47, 25.18] ms | 4.61 [−6.02, 17.89] ms |
| Eight blocks, CXR | 7.42 [−4.57, 14.32] ms | 7.16 [−0.06, 18.72] ms |
| Short tail, whole score | 14.83 [0.02, 20.43] ms | 8.80 [−0.06, 13.75] ms |
| Short tail, CXR | 7.38 [2.31, 17.84] ms | 10.97 [−2.01, 17.78] ms |

Values are the median [minimum, maximum] savings across 12 warm pairs.
Table reuse reduced eight or nine builds to one and retained 753,376 device
bytes. With the cache enabled, the endpoint prototype removed 464 CUDA
launches across eight blocks and 522 in the tail replay. First use of the
endpoint kernel, including compilation, took 74.25 ms.

[The warm trial CSV](results/22657-warm-trials.csv) preserves the execution
order. Pair rows by `repeat` and workload. Arm prefixes `escape.`,
`tables.`, and `both.` identify treatments, and unprefixed arms are the
reference. Times are in nanoseconds and digests describe the scored outputs.
The harness, raw memory pass, and Nsight trace are archived with job 22657
under `~/dev/pyrite-benches/2008-fixed-grid-cxr/rebase-1b171d2d/22657/`.
The source used for the pinned deployment is available as a
[benchmark checkpoint](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/1b171d2d0fef679c62f845428d5f7ab8c7fa2edd).

The resident prototype measures the endpoint stage in isolation. The broader
host-fed box kernel, which also fuses face cuts and compaction, is tracked in
[PR #2017](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/pull/2017).
