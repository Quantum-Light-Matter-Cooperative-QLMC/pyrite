# Production qualification of CPU CXR pair masking (#1716)

The ordinary NumPy FP64 incoherent node-grid scorer uses the existing keep
predicate before gathering table values. Kept pairs retain row-major order
and the original block boundary. The existing dense path handles higher
occupancy, Ferrite, CuPy, other scoring layouts, attribution and
absorption-pruning runs.

The [feasibility study](../job-17683/report.md) established the complete-case
benefit on King. Queen job 17692 used qualification checkpoint
`df5e385dd883223218d703e0875593dc361849f6` after integrating the Ferrite
dispatch. The Pixi lock and all 1,683 scientific-file digests matched the
initial study. Slurm assigned logical CPUs 0, 1, 16 and 17 on a Ryzen 9
9950X3D, corresponding to two physical cores with SMT, and allocated 12 GiB.
Both arms used reproducible math, FP64 CPU transport and scoring, one
OpenBLAS thread, and the same CPU affinity. Numba used OpenMP.

## Occupancy sweep

The sweep used 120,000 HOPG segments, five (00l) reflections and 400 energy
nodes. Reversing a prescribed fraction of trajectories kept their resonances
outside the physical keep window. Each scorer call generated one 600,000-pair
block. The diagnostic comparison forced packing up to 75% occupancy to
measure both sides of the candidate cutoff. The runner alternated
dense/1, masked/1, masked/4, dense/4, dense/4, masked/4, masked/1, dense/1.
After excluding the first call in each process, each arm contributed
16 warm samples per thread count. All spectra matched bit for bit.

| Kept pairs | Dense, 1 thread (ms) | Packed, 1 thread (ms) | Change | Dense, 4 threads (ms) | Packed, 4 threads (ms) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 45% | 200.02 | 176.28 | −11.9% | 161.75 | 137.40 | −15.1% |
| 50% | 210.30 | 191.40 | −9.0% | 167.09 | 147.57 | −11.7% |
| 55% | 222.98 | 207.42 | −7.0% | 171.38 | 159.04 | −7.2% |
| 60% | 236.49 | 222.28 | −6.0% | 177.50 | 170.47 | −4.0% |
| 65% | 237.95 | 240.21 | +1.0% | 180.70 | 182.20 | +0.8% |
| 70% | 245.63 | 254.77 | +3.7% | 186.42 | 196.67 | +5.5% |

At 60% occupancy, the dense and packed sample ranges were disjoint at both
thread counts. The explicit packing stage took 28–29 ms and increased peak
RSS by about 20 MiB on this fixture. At 65%, the ranges overlapped and the
packed medians were higher. At 70%, packing increased wall time. These
measurements support admitting blocks at or below 60% occupancy and using
dense scoring above it.

## Complete cases

The Cu and MoS₂/Si fixtures, with automatic shell selection, ran in the
same eight-process order with one warm sample per process. Every warm
packed sample was faster than the dense range at the same thread count.
The checks matched the complete spectra, selected reflection records and
separate layered audit digests bit for bit. Natural, empty and full masks
passed in the separate audit.

| Case | Numba threads | Dense median (range), s | Packed median (range), s | Change | Dense peak RSS, GiB | Packed peak RSS, GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cu | 1 | 4.528 (4.525–4.531) | 4.224 (4.211–4.238) | −6.7% | 1.29–1.46 | 1.32–1.33 |
| Cu | 4 | 3.709 (3.688–3.730) | 3.364 (3.359–3.369) | −9.3% | 1.28–1.29 | 1.32–1.33 |
| MoS₂/Si | 1 | 19.704 (19.588–19.820) | 17.391 (17.331–17.452) | −11.7% | 3.17–3.26 | 3.18–3.18 |
| MoS₂/Si | 4 | 17.079 (17.072–17.086) | 14.784 (14.769–14.798) | −13.4% | 3.19–3.20 | 3.18–3.19 |

The qualification job completed in 20m39s. All 147 data and log files in
its manifest passed SHA-256 verification. [Measurements and file hashes](summary.json)

## Dense fallback

The full-occupancy 120,000-pair HOPG control took the dense route
in every process. The original qualification retimed the 100% control at
64.82 vs 65.11 ms at one thread and 47.67 vs 47.64 ms at four threads
(dense vs enabled). Repeat job 17693 used the same deployment and
affinity, with 24 warm samples per arm and thread count. All eight raw
files verified and all spectra matched the original control.

| Numba threads | Dense median (range), ms | Enabled median (range), ms |
| ---: | ---: | ---: |
| 1 | 64.616 (64.116–65.541) | 64.030 (63.814–68.491) |
| 4 | 46.800 (46.453–47.603) | 47.751 (46.335–57.251) |

The median of one four-thread process was 46.863 ms and the other was
47.917 ms. Stage instrumentation measured the occupancy check at 9–10 µs
per block. A same-process interleave checked whether the shift followed
the arm or the process.

Job 17694 used the same fixture, deployment and affinity. After both arms
were warmed, it alternated them within one process in 20 four-call
blocks per thread count. Each arm contributed 40 warm calls per thread
count. The spectrum and dense fallback matched the other jobs.

| Numba threads | Dense median (range), ms | Enabled median (range), ms | Median paired change, ms |
| ---: | ---: | ---: | ---: |
| 1 | 66.168 (64.054–70.840) | 66.112 (64.097–67.545) | −0.0420 |
| 4 | 47.967 (47.352–49.508) | 48.035 (47.375–48.562) | +0.0248 |

The enabled median stayed inside the dense range at both thread counts.
The 60% occupancy limit is enabled for the admitted production route.
The Ferrite gather remains a separate qualification task (#1731).
