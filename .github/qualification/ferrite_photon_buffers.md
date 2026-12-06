# Ferrite photon-generation buffer qualification

[#1796](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1796)
evaluated generation buffer reuse in `track_photon_histories` at PyRITE
`ee09f590c585609fff6db4bb76188e984f2304c4`. The buffer layout followed the
[archived Ferrite photon history loop](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/56dc57a7607bb6fc78db136081ed79a12fab8113/crates/pyrite-transport/src/photon_histories.rs#L400-L475).
The prototype reused contiguous active and next-generation columns within
each history call, retained stable compaction, and used the existing
navigation, collision, and tally paths.

## Setup and results

Linux x86-64, CPython 3.13.18, NumPy 2.5.5. The installed ABI3 wheel SHA-256
was `3da7e1214cdb4adf84d5c270431dfee39df509f5b8576bd4df9564e736d699c8`.
Both arms used matched incident photons, material tables, seed 341, and
1 keV photon and electron cutoffs. The escape control used 128 photons at
30 keV incident on a thin Cu slab. The layered fixture used 60 keV photons
incident on separate Cu and Si layers.

The escape control recorded two collisions. The 512-photon layered profile
recorded 512, 140, and 16 live rows in successive generations. Collision
handling accounted for approximately 95% of profiled time. Flight coordinate
and energy packing took 0.99 ms and output conversion and final summation
took 1.53 ms in that run.

Nine alternating warm pairs for 4,096 layered photons ran with both arms
pinned to one logical CPU. The table shows medians and ranges in milliseconds.

| Metric | Current | Reusable buffers |
| --- | ---: | ---: |
| Warm wall time, 4,096 photons | 982 [964–1,017] | 990 [971–1,396] |
| Traced peak bytes, 4,096 photons | 9,116,465 | 8,616,277 |
| Traced peak bytes, subsequent 32 photons | 114,422 | 119,344 |

Memory values are from a separate capacity probe. The 4,096-photon prototype
retained up to 226,304 bytes in its generation columns and released those
columns between calls. The subsequent small call started with fresh buffers.
Traced peaks measure Python-tracked allocations.

Paired traces agreed bit for bit for outputs and energy accounting, including
lineage, draw addressing, post-collision Philox state, event and tally order,
cutoff, ordered spill, and generation-limit accounting. The baseline passed
99 installed-wheel tests and 80 without the wheel, with 19 expected skips.
The prototype passed 79 photon history and scene tests in each mode.

**Decision.** Decline the tested buffer design. Its approximately 5.5% traced
peak memory reduction in the large fixture came with no repeatable
complete-caller speedup and a higher traced peak in the subsequent small
call. Keep the current generation queue.
