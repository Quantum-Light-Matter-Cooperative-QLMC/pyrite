# CLEO Figure 2 timing

`precision_score.sbatch` and `fixed-5000/fixed_5000.sbatch` are historical
submission scripts for the archived timing runs below. Their scheduler
directives record the original allocations.

## Matched absorbing tally (#1601)

The replacement comparison targets 5% RSE on ≥10 keV bremsstrahlung
created in the 45° downstream cone of half-angle 3° and escaping any slab
face without an interaction. Both engines report the cone-integrated yield
per incident primary. Dividing by 0.008611 sr gives the cone-average
yield per primary per sr. The comparison uses narrow-beam removal with
EPDL2025 in PyRITE and Livermore/EPICS2014 in Geant4. The tally definition
and pilot plan are in the [Geant4 benchmark README](../../geant4_performance/README.md#narrow-beam-escaping-cone-tally-1601).

## Archived time to 2% RSE

Both engines use the 1 MeV, 100 µm tungsten scene. Each arm must achieve
≤2% relative standard error (RSE) on all three timed repeats at a fixed
primary count. Bars show median warm request time. Whiskers span the three
measurements.

**Geant4 SS** uses the archived v3 source-cone timing from jobs
14474, 14475, and 16066. The DPWA single-scattering arm uses 32 threads
in 16 Slurm CPU slots on the Ryzen 9 9950X3D host `qlmc-queen`. It
counts ≥10 keV photons at creation into the 90°-centered, 10° half-angle
cone with unit transmission. The plan fixed 1,056,189 primaries per run.
The three records carry the same Geant4 executable digest.

**PyRITE** tungsten arm uses QLMC job 16905 on the RTX 5080, source revision
`ae8ad855d`, FP64 CUDA transport and scoring, and reproducible math.
Its record's `revision` field (`d41d77b3…`) is not that revision: the driver
reports the box checkout's git `HEAD` ahead of the sync stamp. The synced
source is the one in [`sync.txt`](ae8ad855/pruned-16905/sync.txt) (clean
`ae8ad855d`), and the driver and lockfile hashes in
[`source.sha256`](ae8ad855/pruned-16905/source.sha256) match that commit.
(The archived job 16649 at `6975189d6` gave a 52.13 s median.)
It integrates the escaping ≥10 keV BremsLib yield at 90° on the native
3,814-node grid. The [warm-request screening](../warm-timing/) selected
escape pruning with a transmission cutoff of 10⁻⁸ and 512 photon nodes per
block. Wall time starts before transport and ends after scoring and
CUDA synchronization. Each run uses independent, equally sized
250-primary batches. The sample standard deviation of the batch means
divided by the square root of their count gives the standard error.

In the original trial (job 16648), the planning run (seed 104, 24 batches)
reached 1.196% RSE. The driver
scaled its estimated standard error by 1.25, rounded the predicted
required population up to a whole batch, and fixed 3,500 primaries.
Three fresh seeds (201–203) used this count in a warm process. A second,
disjoint batch of three repeats at twice the count was predeclared if
any first-round repeat missed the target. Seed 203 reached 2.288% RSE,
and the subsequent 7,000-primary repeats (seeds 204–206) all passed.
The fixed 5,000-primary rerun used the same three seeds and is plotted
in Fig. 2. Its 20 batches per seed reproduce the first 20 of the earlier
28 batches. The earlier 7,000-primary median was 72.78 s.

| Arm | Primaries per repeat | Achieved RSE | Median warm time | Observed time range |
|---|---:|---:|---:|---:|
| Geant4 SS, 32 threads | 1,056,189 | 1.89–1.91% | 278.91 s | 277.72–280.33 s |
| PyRITE RTX 5080, pruned (job 16905) | 5,000 | 1.15–1.60% | 46.10 s | 46.07–46.11 s |

The other five PyRITE cases are unpruned source-cone runs from job array
16906 (revision `ae8ad855d`, seeds 107–109, same primary counts as before;
records under [`ae8ad855/`](ae8ad855/), without the raw `.npz` score arrays).

The timings apply to each engine's stated photon score. The study's
cross-engine equivalence and numerical convergence gates remain open.

[5,000-primary run record](fixed-5000/precision-score.json),
[driver](fixed-5000/fixed_5000.py), [batch script](fixed-5000/fixed_5000.sbatch),
and [checksums](fixed-5000/SHA256SUMS). The
[original trial record](precision-score.json) remains archived.
