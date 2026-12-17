# Photon CUDA evidence (#341)

`benchmark.py` runs the fixed-physics CUDA scaling, profiling and Optuna chunk
experiments. Run it only in a remote GPU allocation (`pyrite remote`).

`python -m checks.photon_cuda.benchmark histories` compares the full photon
queues for one silicon slab followed by four or 48 tilted and offset boxes.
Both arms use the same weighted 27 and 33 keV sources. The run checks
interaction and lineage rows, per-history energy closure, and aperture
spectra before five timed repeats in alternating arm order. Queue time
includes navigation, device transfers, event sampling and host bookkeeping.
A separate profile attributes the host first-flight call, including
transfers on CUDA. The allocation-instrumented run records per-workload
CuPy pool high water and device usage sampled when the pool grows.

The
`*-rtx5080.json` files are pinned RTX 5080 records (first flight, production,
performance, charged re-entry) with source hashes, cited by
`docs/validation/beam-transport/photon-charged-reentry.md`. Do not delete or
regenerate them in place; they are evidence, not a physics sign-off.
