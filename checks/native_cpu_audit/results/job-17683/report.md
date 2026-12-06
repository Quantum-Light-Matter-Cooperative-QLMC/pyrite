# Early CPU CXR pair masking (#1716)

This experiment compares dense and packed preparation for CPU FP64, batched
incoherent node-grid CXR. Pairs use the existing resonance and slope mask.
A block at or below 60% occupancy gathers survivors in segment-major,
reflection-minor order before coupling interpolation, amplitudes and escape.
The original segment block remains the unit of reduction. Empty masks skip the
downstream work. Higher-occupancy blocks continue through dense scoring.
Coherent, temporal, bin-grid, history-dependent-polarization, line-attribution
and absorption-pruning routes use their existing paths. The prototype runs
only when the benchmark harness installs it.

## Inputs and allocation

Slurm job 17683 used FP64 CPU transport and scoring, reproducible math, one
OpenBLAS thread and the locked default environment. The AMD Ryzen 9 9950X3D
allocation used logical CPUs 4–7 (two physical cores with SMT), 12 GiB and a
27-minute limit. Numba 0.68.1 used OpenMP with one or four threads. NumPy was
2.5.5. The two arms shared the same CPU mask. The source was
`cad7be8f6bcc0f132a3137de0013ea5bc89f65df`. The lock and all 1,683
scientific files matched the [#1690 deployment](../job-17619/report.md).

The benchmark reuses the #1690 case builders. Cu was a 30 keV, 10 µm slab
with 16 primaries, electron seed 1, and 1,000 photon-aperture samples at seed
341. MoS₂/Si was a 100 keV, 1/10 µm layered target with 16 primaries at seed
1432. Both used a 400-node CXR grid and measured-shell selection. The control
used a 400-node HOPG scorer input with 120,000 straight segments, one (002)
reflection, and a nonzero spectrum. It exercised the dense fallback at 100%
occupancy. The separate layered audit used known segment geometry and a
seven-row block to exercise multiple reduction units. It recorded both
ordinary edge and per-electron mass for the natural mask, and replayed empty
and full masks.

Each case ran eight fresh processes in the sequence dense/1, masked/1,
masked/4, dense/4, dense/4, masked/4, masked/1, dense/1. Each process ran one
warm-up followed by three uninstrumented calls that included array hashing.
A separately instrumented warmed call recorded stage timing and pair counts.
Peak RSS is the process high-water mark after headline samples, including
setup and warm-up. The benchmark ran alongside a GPU job that had a separate
Slurm CPU allocation. Frequencies were not fixed.

## Measurements

Warm wall times are medians and ranges over six calls per arm and thread count.
Peak RSS is the range over the two processes per arm.

| Case | Numba threads | Dense wall, s | Masked wall, s | Median wall change | Dense RSS, GiB | Masked RSS, GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cu | 1 | 6.620 (6.571–6.919) | 6.277 (6.170–6.475) | −5.2% | 1.29–1.46 | 1.33–1.33 |
| Cu | 4 | 5.335 (5.157–5.493) | 4.834 (4.746–4.979) | −9.4% | 1.28–1.29 | 1.33–1.34 |
| MoS₂/Si | 1 | 28.278 (28.106–29.540) | 25.483 (25.268–26.176) | −9.9% | 3.16–3.26 | 3.20–3.21 |
| MoS₂/Si | 4 | 24.604 (24.473–25.273) | 21.571 (21.132–22.463) | −12.3% | 3.14–3.14 | 3.20–3.21 |
| HOPG control | 1 | 0.0883 (0.0880–0.0889) | 0.0880 (0.0879–0.0884) | −0.3% | 0.288–0.289 | 0.288–0.289 |
| HOPG control | 4 | 0.0618 (0.0610–0.0620) | 0.0616 (0.0614–0.0761) | −0.2% | 0.288–0.289 | 0.288–0.289 |

Cu kept 5,282,401 of 11,962,314 pairs (44.16%) across 18 blocks. MoS₂/Si kept
17,410,059 of 37,281,906 pairs (46.70%) across 48 blocks. Every block in the
complete cases was eligible and met the packing threshold. The control kept
all 120,000 candidates and used dense evaluation in all eight processes.

The table shows median inclusive stage time from two warmed instrumented
calls per arm at four Numba threads. Exact layered μ is part of attenuation
and line weights. Pack indexing includes the occupancy check, row/column
index generation and explicit gathers of bracket, kinematic and reflection
arrays. Geometry indexing within polarization and transmission is measured
in the respective downstream stages.

| Stage, s | Cu dense | Cu masked | MoS₂/Si dense | MoS₂/Si masked |
| --- | ---: | ---: | ---: | ---: |
| Pack indexing | <0.001 | 0.641 | 0.002 | 1.972 |
| Coupling and attenuation gathers | 1.109 | 0.703 | 5.342 | 3.492 |
| Amplitudes and polarization | 0.977 | 0.479 | 2.960 | 1.613 |
| Attenuation and line weights | 0.197 | 0.094 | 4.288 | 2.610 |
| Exact layered μ | — | — | 2.706 | 1.601 |
| Node-window reducer | 0.397 | 0.399 | 1.323 | 1.319 |

Packing stays within one existing reduction block. The maximum observed
masked process RSS was 3.21 GiB, compared with 3.26 GiB for dense scoring
across the matrix. In the four-thread processes, masking raised the peak
by about 0.05 GiB for Cu and 0.07 GiB for MoS₂/Si. The experiment found a
wall-time gain and mixed RSS effects.

## Parity and evidence

All six grid and spectral arrays in each complete case, the measured-shell
selection records and the control spectrum matched bit for bit across arms
and thread counts. Cu selected 1,638 reflections. The layered case selected
15,930 MoS₂ and 5,408 Si reflections. The separate audit matched all spectrum
and audit digests, including per-electron mass and the empty/full mask
cases. The layered dense spectra also matched job 17619. The Cu grid and
characteristic spectrum matched job 17619, while its dense CXR and two brem
array digests differed across the jobs. The physical case input, scientific
tables and occupancy were matched. The cross-job digests reflect different
source pins and allocations, so the parity gate uses the dense arm in job
17683.

Job 17683 completed in 23m13s. Job 17671 hit its 90 s Pixi setup limit
before scoring. Job 17682 installed the locked environment in a separate
allocation before the retry. All 51 files covered by job 17683's manifest
passed SHA-256 verification on download. [Measurements and raw file hashes](summary.json)

## Dense fallback repeat and decision

Job 17691 repeated the HOPG control on the same four logical CPUs with 4 GiB
and the same deployment. It ran the control harness with `--repeats 12`
in the order masked/4, dense/4, dense/1, masked/1, masked/1, dense/1,
dense/4, masked/4. Each arm and thread count contributed 24 warm calls.
All eight input, path and spectrum records matched job 17683, and all eight
raw JSON files passed SHA-256 verification.

| Numba threads | Dense median (range), ms | Masked median (range), ms |
| --- | ---: | ---: |
| 1 | 88.898 (88.514–98.900) | 88.631 (88.148–89.756) |
| 4 | 62.398 (61.997–72.518) | 62.454 (61.997–71.850) |

Both four-thread arms showed occasional long calls in the repeat. The median
difference was 0.056 ms and the ranges overlapped. The control supports
keeping the occupancy check and dense fallback. The complete-case
improvements exceeded the observed dense variability at both thread counts.

Recommend production qualification of early pair masking for the admitted
CPU FP64 node-grid path, keeping the dense fallback and the original
reduction units. The 60% cutoff is the tested policy. The two complete
cases and the 100% control give evidence at those occupancies. The
prototype leaves production operation on the dense path. The integration
slice should reconcile the gather seam with the newer opt-in Ferrite
interpolation route (#1725) and measure configurations near the cutoff.
The conditional no-go branch did not apply, so the right-continuous
exact-μ interval search remains a separate experiment.
