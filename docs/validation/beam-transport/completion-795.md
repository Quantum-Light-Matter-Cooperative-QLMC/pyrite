# Issue #795 — batched hard-photon completion

`complete_hard_radiative_events` still samples *exactly two* uniforms in the
canonical positive-photon row order using the request's original
`seed ^ 0xD6023FEA38B57C29` generator. Cascades key those uniforms by
track lineage and the photon's ordinal within that track. The positive-photon row indices and
ordered uniforms are kept together when photons are subsequently grouped by
atomic number.

## Completion precision (#1647, #2082)

`angles="host"` stages BremsLib tables and evaluates the angular DDCS in NumPy
binary64. Device-resident rows gather only the photon indices and their input
fields before transferring those values to the host. With the same NumPy
runtime, input values, tables and RNG keys, the direction and target recoil
fields are bitwise equal across array backends and remain host arrays.

Since #2082 the default angle backend follows the process: CPU and SYCL
processes use the host; CuPy (CUDA or HIP) processes sample BremsLib polar
angles on the device (`angles="device"`). The host still forms the incident,
reduced-energy and node brackets and every photon-independent cosine, sine
and cell factor. One device thread per photon repeats the binary64 node
interpolation, cell masses, sequential cumulative sum, side-`right` cell
search and 52 bisections with floating-point contraction off. Only `cos` and
`sin` of the bisection midpoints use device libm, so device directions agree
with the host to rounding rather than bitwise. Each photon's device result
depends only on its own inputs and key. Schiff transfer angles, azimuths and
recoil stay on the host.
Different transport cores can supply different input rows. Coupled radiative
dataset and case identities record `hard_radiative_completion_model`
(`fp64-device-polar-v2`; `host-fp64-v1` before #2082).

Each element/chunk uses one row DDCS interpolation over `(photon, theta)`.
A bounded 128-photon, 131,072-angle-cell workset limits temporary allocations.
The element stages are local to each completion call. The soft/hard energy
partition and sampling law are unchanged.

The interpolator performs the operations of `evaluate_bremslib_rows` on
photon-major `(incident, cos theta)` rows, elementwise in the same order and
precision. Since #2082 it forms each photon's incident bracket and each
node's angle bracket once and reads only the two reduced-energy nodes the
interpolation uses, from contiguous theta rows of the table, instead of
gathering all 18 per row. Outputs stay bitwise; on a laptop CPU this cut W
completion from about 200–300 to 35–50 µs per photon.
The host CDF retains the
original linear-in-theta cell mass, side-`right` boundary convention and
52 successive bisections. Direction and momentum algebra is batched except
for the tiny three-component transverse norms: the pre-batch
`np.linalg.norm(vector)` uses a different reduction path from
`np.linalg.norm(vectors, axis=1)` on some builds and can differ by 1 ULP.
The original scalar sampler remains as the executable reference; it is not
modified by the optimization.

### CUDA and ROCm timing (#1647)

The qlmc runs at benchmark revision `a44d17970d12` transported 1,024
3 MeV electrons into a 100 µm tungsten slab with shell secondaries and pair
conversion enabled. The run excluded a warmup pair and alternated execution
order over four matched seeds. Both arms used the same transport core and
matched hard-photon and row counts within each pair.

| Device | Slurm job | Device float32 completion, median | Host float64 completion, median | Added completion time as a share of baseline transport, paired range |
| --- | --- | ---: | ---: | ---: |
| RTX 5080 (CUDA) | 17852 | 78.6 ms | 123.4 ms | 0.47–1.49% |
| Radeon 8060S (ROCm) | 17853 | 40.7 ms | 79.8 ms | 0.52–0.62% |

Run-to-run variation in total transport time exceeded the measured completion
increment. These timings apply to the recorded tungsten workload.

The fixed-input regression passed for seeded and lineage-keyed draws on
CUDA (T400, job 17867) and ROCm (Radeon 8060S, job 17864). Eight CPU
fixtures produced identical baseline and candidate digests for both fields.

## Lab verification on `qlmc`

This protocol reproduces the original #795 equal-precision comparison.
Use a fresh issue worktree and synchronize it to an isolated `qlmc` checkout
with `pixi run --locked pyrite remote sync`, and install the locked CUDA
environment there (`pixi install --locked -e nvidia`). **Do not run two
variants in the same process**. From the checkout on the remote machine:

```bash
sbatch checks/equal_precision/run_completion_795.sbatch
```

The job is pinned to the lab GPU node used by the existing equal-precision
SLURM scripts. Override `PYRITE_795_BASE_REF` if the pinned pre-#795 commit
is not in the checkout; that ref **must** contain the original scalar
completion. `PYRITE_795_OUT` changes the evidence directory (which the
script refuses to overwrite). `PYRITE_FP64=1` pins the equal-precision CUDA
path. Default are seeds `79501–79503`, anchors Si 300 keV/100 µm and W
300 keV/10 µm, 5000 and 20000 histories, chunks of up to 5000 histories,
and an equal complete warmup for every run. Variant order alternates by seed.
The run preserves `git HEAD`, source hashes, job allocation, GPU properties,
raw per-primary score arrays, emitted photon-row vectors, warmup and measured
times, and process RSS and CuPy allocator high water. **Allocator high water
is not a direct hardware VRAM peak**. Completion time is explicitly bounded by
synchronization. Total request time includes scoring/reduction but not warmup.

`benchmark_completion_795.py compare` demands **byte-identical** photon row
indices, directions, target recoil momenta, and per-primary source scores;
it terminates on discrepancies, reporting their count and maximum absolute
value for investigation. No tolerance is silently loosened. Its `summarize`
mode records the medians over warm independent processes, photon counts,
completion microseconds/photon, request time, and memory maxima. Keep the
per-run files and failed runs, rather than presenting only the medians. Do
not treat isolated completion-only gains as whole-request gains. If a CPU
baseline is needed, run the benchmark's `run` and `compare` commands under
`PYRITE_MC_BACKEND=cpu` on the CPU core with a distinct evidence directory.

## Lab results

Job 2668 compared baseline `42931cbb2b5fe71a2a8afd3fd00a69033a92c9ad`
with candidate `7df6092b13b9899a44727285b73df627b02a773f` on the lab GPU,
using the protocol above. Three independent warm repetitions used seeds
79501–79503. All 12 paired requests matched bitwise for photon row indices,
directions, target momenta, and per-primary source scores. Focused CPU tests
(37), CUDA tests (20), and the complexity check passed. The other CPU job
shared the node at submission; its possible timing effect is not quantified.

| Material, histories | Median photons | Completion baseline → candidate (s) | Completion µs/photon baseline → candidate | Request baseline → candidate (s) | Maximum candidate RSS / CuPy pool (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si, 5000 | 89 | 0.270 → 0.102 | 3069 → 1139 | 2.778 → 2.591 | 1654 / 6212 |
| Si, 20000 | 325 | 1.017 → 0.414 | 3140 → 1274 | 10.950 → 10.377 | 1659 / 7375 |
| W, 5000 | 383 | 0.943 → 0.231 | 2461 → 598 | 9.361 → 8.553 | 2590 / 12402 |
| W, 20000 | 1513 | 3.853 → 0.943 | 2523 → 623 | 37.242 → 33.982 | 2590 / 19594 |

RSS and pool values are maxima across repetitions; the CuPy allocator high
water is not a direct hardware VRAM peak. Per-photon costs are medians of
individual request ratios. The [machine-readable summary](../check-records/equal-precision/completion-795-summary.json)
includes baseline memory and unrounded timings. Full individual results and
parity records remain in the isolated job evidence directory. The physical
`bremslib-radiative-partition` ledger status is unchanged; these results do
not establish a physics accuracy improvement or completed #611 streaming.
