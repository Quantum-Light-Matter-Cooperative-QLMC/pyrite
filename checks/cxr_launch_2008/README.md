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
