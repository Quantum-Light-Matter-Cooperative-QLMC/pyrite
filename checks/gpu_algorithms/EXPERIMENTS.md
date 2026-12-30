# How the GPU optimizations were chosen

The [production comparisons](README.md) measure the adopted paths. The
experiments below explain which work was safe to skip. They include
discarded versions that change scientific results.

## Where the time went on main

The [profile extract](data/profiles.csv) covers seven FP64 cases on
`1c0bd98947ef` after one initial run and three warm calls. Jobs 27272
and 27315 used one host thread, the bundled catalog, the `cuda` transport
core, device trajectories and the [CPU audit cases](../cpu_algorithms/compare.py).
The profiled call used `cProfile` with a final device synchronization.

| HOPG quickstart, seed 1 | RTX 5080 | Radeon 8060S |
|---|---:|---:|
| Case, cumulative | 11.592 s | 48.850 s |
| Incoherent line blocks, cumulative | 10.810 s | 47.452 s |
| Transport, cumulative | 0.402 s | 0.661 s |
| Bremsstrahlung spectrum calls, cumulative | 0.196 s | 0.329 s |
| CuPy `nonzero`, self | 2.755 s | 47.481 s |

These times overlap. Queued work can show up at the next synchronization.
On the Radeon the profiler charged nearly the entire line calculation to
`nonzero`. Replacing that index search would leave the preceding evaluation
and reduction of about 106 billion line samples. The [fast scorer](../../docs/repo-design/compute/gpu-algorithms.md#fast-line-scoring)
reduces the number of samples and, for FP64, avoids writing the dense
matrix. The fixed 400-node preview exposes the smaller transport costs
that the 218,127-node quickstart hides.

## Releasing cached device memory

The first RTX comparisons occasionally charged hundreds of extra
milliseconds to one arm. Increasing the number of pairs [to 100](data/timing-noise.jsonl)
still put most of the slow calls in the same arm. For the wide silicon
continuum 24 trial calls and zero reference calls exceeded 200 ms.
For the wide graphite control the counts were reversed, even though
both arms evaluated every node.

An [allocation trace](data/allocations.csv) ran just one arm at a time
on `80afaf719a25`. The fast FP64 graphite continuum and the fast mixed
quickstart each ran three warmups followed by 48 synchronized case
timings, the last 32 with `cProfile`. After every eighth case the
automatic balanced policy released cached CuPy blocks. The next case
had to allocate them again. Across the eight profiled refills,
`cupy.empty` took 242–384 ms of self time.

With fixed alternation, the two orders repeat every four calls. A
release every eight calls can put the refill in the same arm for an
entire comparison. The [final runs](data/rotated.jsonl) also reverse
the starting order every four pairs. This gives each arm both positions
in every phase of that original allocation cycle.

The [pool experiment](data/pool-cadence.jsonl) measures throughput in
separate blocks. Each workload uses fast math and two warmups per case
type. Before each block the runner releases free memory and resets the
case counter. The block time adds all 64 synchronized calls, including
refills. Host copies and scientific digests are checked outside the
timer. Peak reservation is the maximum measured at a case boundary,
including free blocks CuPy holds for reuse.
The trial and reference each run twice, in the order reference, trial,
trial, reference. Reported block times are the means of those two totals.

- `wide` repeats the FP64 wide graphite case.
- `varied` cycles eight times through fine silicon, wide MoS₂,
  graphite, silicon, the explicit window, wide silicon, MoS₂ and
  fine MoS₂. All eight use FP64.
- `quickstart` repeats the mixed HOPG calculation.

The pilot on `80afaf719a25` changes the release interval from eight
to 64 calls. The production check on `948a95684fe1` compares the
original eight-case cadence with the [automatic memory guards](../../docs/repo-design/compute/gpu-algorithms.md#reusing-device-memory-between-cases).
The two arms must agree on every output at every repetition. These
measurements include the allocator effect. The paired experiments use
one allocator for both arms, so the speedups measure different changes.

| RTX 5080 production check | Every eight | Automatic | Speedup | Peak reserved, MiB |
|---|---:|---:|---:|---:|
| Wide graphite | 8.76 s | 7.29 s | 1.20× | 286 → 280 |
| Varied materials | 13.71 s | 11.37 s | 1.21× | 878 → 878 |
| HOPG quickstart | 28.29 s | 23.19 s | 1.22× | 407 → 397 |

On the Radeon, changing only the release interval in the pilot saved
0.03 s out of 8.49 s on wide graphite, 0.29 s out of 10.99 s on the
varied cases and 0.02 s out of 26.83 s on the quickstart. Only CUDA
showed a consistent benefit large enough to justify holding the pool
for longer. The ROCm policy stays at eight calls.

In a separate pressure check in job 27883 the first eight wide graphite
calls reserved 293,155,328 bytes and kept the pool. Holding an extra
1,025 MiB allocation for the ninth call brought the reservation to
1,367,945,728 bytes. The release counter reset on that call. All nine
digests matched. The extra allocation is excluded from the timings.

### Consecutive calls on short cases

On the RTX several short FP64 cases gave different answers to two
timing questions. The primary comparison measures median latency in
alternating pairs. The [consecutive calls](data/case-batches.jsonl)
measure elapsed time for a block of 64 synchronized calls to one arm.
Both use `948a95684fe1` with the same automatic pool policy. For each
workload the block order was reference, trial, trial, reference. Before
each block the runner warmed the arm twice, released cached blocks and
reset the counter. Every result matched its paired scientific digest.

| RTX 5080, FP64 | Comparison | Paired speedup | Mean block, reference → trial | Block speedup |
|---|---|---:|---:|---:|
| Explicit window | `fast` | 0.98× | 4.26 s → 4.31 s | 0.99× |
| Wide graphite | `standard` | 0.96× | 7.46 s → 7.51 s | 0.99× |
| Wide graphite | `continuum` | 0.89× | 6.95 s → 6.80 s | 1.02× |
| Wide silicon | `standard` | 0.91× | 9.06 s → 8.95 s | 1.01× |
| Wide silicon | `continuum` | 1.12× | 7.72 s → 7.24 s | 1.07× |
| Fine silicon | `standard` | 0.97× | 7.20 s → 7.16 s | 1.01× |
| Fine silicon | `continuum` | 0.91× | 7.12 s → 6.45 s | 1.10× |
| Fine MoS₂ | `standard` | 0.96× | 20.02 s → 19.86 s | 1.01× |
| Graphite | `standard` | 0.92× | 4.52 s → 4.51 s | 1.00× |
| Graphite | `combined` | 0.94× | 4.45 s → 4.40 s | 1.01× |
| Silicon | `standard` | 0.90× | 6.40 s → 6.43 s | 0.99× |
| Silicon | `combined` | 1.03× | 6.27 s → 6.40 s | 0.98× |
| MoS₂ | `standard` | 1.09× | 11.63 s → 11.55 s | 1.01× |
| MoS₂ | `combined` | 1.02× | 11.49 s → 11.23 s | 1.02× |

The [comparison definitions](README.md#earlier-controls-and-sensitivity)
apply to both columns. The explicit window and wide graphite continuum
are controls in which the approximate path declines. Even these have
variable timing ratios. Treat the results for the three coarse grids as
close to parity. The [isolated continuum timings](#timing-the-final-fp64-continuum-alone)
show why sampling can still help on finer grids.

## How far to restart after the continuum freezes

The [restart pilot](data/restart.csv) used mixed precision on the Radeon
(job 27598, `eed94638dc5b`). Each fixture had a shortened first launch.
`base` resumed with the usual 7,168 histories. `half` and `third` requested
those fractions of a launch, rounded up to a decision point. `1.1` and
`1.5` multiplied the largest of the projected count for precision, the
effective sample size projection and twice the observed count. `vov`
also projected the variance-of-variance check and used a factor of 1.25.
All proposals were capped at the ordinary launch end. Each had one
warmup and three timed calls, reversing order each round.

At seven seed and line-precision settings, a half launch won on every
preview (1.16–1.22×) and every early-freeze fixture (1.02–1.10×). A
third could win by more, but fell to 0.88× on a preview that needed
another launch. The two precision-only projections lost on every preview.
These pilot timings only compare restart policies. A wider test below
changed the conditions for accepting a short launch.

## Reusing a realized prefix

A stop can land inside a launch even after shortening the first one.
The [retained-block pilot](data/retained.jsonl) compares replaying just
that prefix with recovering it from the original device rows. It used
the Radeon and the already shortened schedule on `2512ae722b29`. Each
arm had two warmups and five timed transport runs in alternating order.
The digest covers all segment columns, terminal counts and stopping
statistics. All ten comparisons matched.

| Quickstart transport | Histories with replay | Histories after reuse | Median with replay | Median after reuse |
|---|---:|---:|---:|---:|
| Mixed | 5,463 | 3,909 | 119.09 ms | 96.71 ms |
| FP64 | 16,157 | 14,336 | 567.30 ms | 517.38 ms |

For example, the mixed launch after the continuum freeze generated
253,912 segment rows for 3,642 primaries. The first 108,188 rows for
1,554 primaries were already complete. Copying those columns released
the unused suffix. The final join, photon completion and scoring still
used all 1,821 retained histories. The production code validates each
electron's terminal event against the original tallies and keeps the
replay path available if the rows are incomplete or the copy cannot fit.

## When a shorter launch changes the answer

The [FP64 early-freeze probe](data/fp64-prefix.csv) used five seeds per
device. `base` restored the earlier work and `nofill` disabled launch
shortening alone. Those digests agree. `first` shortened the initial
launch and `half` also shortened the restart. Both took the continuum
band below the fused kernel's minimum cell count. The per-electron band
scores changed for all 267 retained histories in every seed, by up to
1.98 × 10⁻⁸ relative. A matching sample count would have missed this.
The FP64 continuum therefore keeps the original transport launch size.

### Measuring part of a full FP64 launch

The [tile experiments](data/prefix-tiles.csv) distinguish the number
of histories transported from the number measured. The `kept_*` counts
describe the last measurement at each starting history. They exclude
discarded attempts, whose cost remains in the timings. The first two
prototypes shortened transport to a fixed count. Even when the final
values matched, a failed attempt could double the setup work. For
example, the four-node band in job 27768 took 1,488 ms instead of 408 ms.

The revised probe takes a view of an already transported block through
the end of the history containing the 65,536th row. The scorer checks
that the actual emitting pieces for every history used in a decision
fall in complete tiles. A single deeper path can change the attenuation
precision of other paths in that tile. With too few active energies
the scheduler passes the original block directly.

Jobs 27773 and 27774 covered six cases at four seeds per GPU. In all
48 comparisons the realized line, continuum and characteristic samples
agreed, as did the transport digests. For seed 1 on the preview, the
continuum monitor read 903 histories instead of 7,168 and launched two
band kernels instead of eight. The median of five warm transport runs
fell from 432 to 230 ms on Radeon and 246 to 162 ms on RTX. Both arms
already reused realized rows. This isolates the measurement change.

### Keeping the original reduction boundaries

The [restart checks](data/restart-guards.csv) retain a second failure
mode. Shortening the first line-only launch after the continuum froze
changed the final FP64 statistics in six of 120 trials. In mixed
precision, even comparing all final arrays and statistics missed the
problem. Of 160 trials, 28 had a different individual line contribution.
The affected histories straddled reduction units at different rows
when a run continued beyond the shorter launch. This changes the order
of additions. The first launch alone passed all 160 comparisons.

The mixed trials use a maximum of 18,000, a minimum of 200, a 5%
continuum target and a continuum maximum of 267 or 18,000. The first
120 vary the line target from 1.2% to 10% across four seeds on three
slabs. The other 40 use larger sets of reflections at 1% and 3%.
All 16 mismatches in that group occurred at 3%.
Each row is a single instrumented execution per arm. The timings
include observation overhead and some cold starts.

On a miss the runner now restores the line moments and pending values,
then measures the original block. Forced retries on the 40 larger
cases on Radeon and 120 ordinary cases on RTX preserved every input.
At about 77,000 rows saved on a hit, a miss could erase the gains on
the early-freeze case. The scheduler therefore requires projected
savings of 131,072 rows. The preview saves about 245,000.

### Restarting FP64 line transport

An [earlier Radeon pilot](data/after-freeze.jsonl) kept the full first
block and tried a shorter line-only restart at the observed freeze.
The transport digests agreed over three seeds per fixture. Five-pair
medians improved 1.12–1.14× on the preview and 1.03–1.11× on the
early-stop fixture. The silicon and MoS₂ controls ranged from 0.99× to
1.03×. This pilot checked final digests. The follow-up also checked
the values reaching each stopping decision.

The [FP64 restart pairs](data/fp64-restart.jsonl) hold the first
transport launch and its verified continuum measurement fixed. They
compare a full line-only restart with one ending at the first decision
point after half a launch. Two warmups precede seven alternating pairs.
The transport digest and each monitor input agreed on both devices at
seeds 1 and 102 with line targets of 2% and 5%. The continuum target
is 5% and the history limit is 18,000.

The shorter restart reduced the total transported population from
14,336 to 10,810. Across those four settings the preview improved by
1.27–1.30× on Radeon and 1.07–1.27× on RTX. On a 40,000 Å graphite
slab the ranges were 1.37–1.39× and 1.19–1.27×. These ratios measure
transport alone. The production scheduler requires the actual freeze
to match its prediction. A later freeze or a tight line target keeps
the usual restart.

### Other materials and stopping rules

The [scheduling sweep](data/schedules.csv) compares all returned
segment columns and adaptive statistics after removing wall time. A row
records both simulated history counts, including replay. An empty
`changed` field means every scientific digest matched. The inputs use
the HOPG, silicon and MoS₂ fixtures, seeds 1 and 272, and maxima of 512,
6,400 and 9,072 for both populations. Each combination has four stopping
policies.

- `independent` requests 7% relative standard error for lines and continuum,
  with a minimum of 100 for each.
- `tight-375` changes the continuum target to 0.1% with a maximum of 375.
- `loose-512` uses 20% for the continuum with a minimum of 150 and maximum
  of 512.
- `band-only` monitors the continuum alone from 3 to 5 keV at 7%.

Before the material guard, 16 of 72 trials on **each** device changed the
MoS₂ adaptive record. The characteristic calculation grouped lines
differently when the block size changed. The thinner silicon cases passed
that check. The [thick slab trials](data/restart-guards.csv) exposed a
second example on 80,000 Å silicon with a 3,001-node continuum grid
from 500 eV to 30 keV. Each device had altered characteristic contributions
in 12 of 12 FP64 and three of 12 mixed cases, including in the arm
that kept the full restart. The line targets were 1%, 2% and 5% at
offsets 0, 101, 283 and 370 from seed 274.

Silicon has 11 available transitions. The characteristic scorer fits
at most 4,194,304 row–line pairs per group. A prefix can fit all the
lines at once while a full block has to accumulate multiple groups.
The shorter schedule therefore admits only carbon with both lines
guaranteed to fit one group. The chunk check includes user overrides.

All 288 production comparisons (72 per device and precision) matched
the earlier segment columns, stopping records and individual monitor
inputs. Every run transported fewer histories, including replays.
The median reduction was 20.2% in mixed precision and 2.2% in FP64.
The [restart checks](data/restart-guards.csv) include another 464
comparisons of the final implementation, with larger reflection sets,
thicker slabs and varied stopping targets. All preserved the outputs
and the values supplied to the monitors.
Reaching a history limit is a valid performance probe and provides no
evidence of convergence.

## Searching the continuum table

The [previous trial of a shared bracket](../../docs/repo-design/compute/bremslib-precision-profile.md#shared-legacy-fp32-bracket-search-1944)
missed its speed target. For this audit we captured inputs to the largest
FP32 continuum reduction in each of five real runs. Six warm timings
per implementation alternate forward and reverse order. The
[lookup experiment](data/lookup.csv) compares two scalar scans with a
shared linear scan, a binary search, four fixed comparisons plus the last
knot, and a sum of sixteen independent comparisons. Both incident rows
retain separate fractions at the tip. The check counts differing FP64
output words after the compensated reduction.

Counting all sixteen knots won on the Radeon but made the wide graphite
kernel **slower** on the T400 (0.77×). Fixed comparisons gave 1.30× and
1.31× respectively. The [halving loop](data/halves.csv) generates the
same four steps from the knot count. It reduced the wide reduction from
30.30 to 23.14 ms on the Radeon, 6.06 to 4.38 ms on the RTX and
158.96 to 121.79 ms on the T400.
The production spectrum kernel uses this loop. Band kernels retain
their existing search choices.

The [case and frozen-spectrum measurements](data/brackets.jsonl) on
`2512ae722b29` isolate this choice. The seven mixed-precision cases
per device compare five warm runs per variant. The wide cases use
4,096 primaries and 3,857 continuum energies. The original small grids
often spend under a millisecond in the measured kernel.

For comparison with the previous trial, the frozen tungsten inputs use
16 primaries, seed 11, 100 keV through 10 µm and 300 keV through 100 µm.
The [preparation](../fp64_launch_geometry_1575.py) uses FP32 here.
Each spectrum has seven alternating measurements per variant.
`tungsten-*` keeps live reflection-selection reuse. `continuum-w-*`
disables line scoring. On the Radeon at 300 keV with selection, the
binary search gave 0.99× and fixed comparisons gave 1.10×. The full
tungsten selection on the T400 exceeded the table budget, so that card
has only the continuum control.

## Alternatives to the dense line reducer

### Reusing identical line profiles

The [line inventory](data/reuse.jsonl) on the Radeon captured the input
triples of center, slope and weight before the original pointwise sum.
It counts duplicate center–slope pairs by their exact bits within a
chunk, within a call and across calls. Even reuse across the entire case
would save no evaluations for the quickstart, dense HOPG, coarse graphite
or silicon. None of their contributing rows had zero slope or weight.
MoS₂ repeated 2,048 of 289,795 pairs in mixed precision and 331 of 289,808
in FP64. Grouping would also change the multiplication and sum order.
The measured opportunity did not warrant a sort or hash table.

### Kernel layout

Two experiments kept the original summation order. Neither changed
production launch geometry.

- [FP64 matrices](data/shape.csv) compare CuPy with explicit evaluation
  of 1, 2, 4 or 8 nodes per thread followed by the same matrix-vector
  product. Inputs are synthetic, seed 17. The two columns give separate
  medians of six warm calls with a synchronization between phases.
  On the Radeon, adding the two medians gave about a 2% saving on
  the two wide matrices and a 10% loss on the 400-node matrix. The
  best saving on the RTX was under 2%.
- [Mixed-precision points](data/points.csv) replay the largest captured
  line batch on at most 32,771 evenly strided nodes. The quickstart
  used 480,367 lines and every seventh energy. The reference is the
  three-node compensated JIT reducer. Six warm calls per variant include
  hand-written kernels with 1–8 nodes per thread. Eight nodes gave 1.15×
  on the T400 quickstart, 1.12× on the RTX and 1.03× on the Radeon. The
  simpler one-node variant was much slower. These timings exclude the
  rest of the case.

### Interval widths for fast math

The [line replays](data/line-widths.jsonl) fed the same captured
amplitudes to four spacing policies. The base uses powers of two.
`middle` adds three quarters of every width and `lower` limits those
additions to widths up to 512. `fine` includes five, six and seven
eighths at widths up to 1,024. All use the same phase limit and order.
Here the error columns compare with the earlier fast result. The
full-case comparisons use reproducible math as the reference.

On the FP64 quickstart, finer widths reduced 14.69 billion evaluations
to 11.19 billion in the isolated replay. The six-run medians fell from
701 to 565 ms on the Radeon, 469 to 385 ms on the RTX and 10.04 to
7.81 s on the T400. Extra gathers cost more than they saved in mixed
precision. The production policy chooses widths per batch, so the
small second batch in quickstart keeps the simpler set.

### A caller interested only in a band

The [fixed-window experiment](data/window.jsonl) mirrors the
[CPU objective experiment](../cpu_algorithms/STANDARD.md#avoid-scoring-unrequested-outputs).
It keeps the case, trajectories, full grid and other outputs. Only the
line sum is restricted, using insertion indices for the two band edges
with two extra grid positions on either side. Bounds are 1,001.1–1,103.7 eV
for HOPG, 3,500.5–5,000.5 eV for silicon and 3,000.3–4,500.2 eV for MoS₂.
Five alternating pairs include finding the slice and evaluating the
line yield with `radiation_band_metrics`. The comparison digest includes
only the in-window part of `spec` and all other scientific fields.

On dense FP64 HOPG this covered 1,277 of 90,413 nodes. The measured
speedups were 17.70× on the Radeon, 5.05× on the RTX and 46.70× on
the T400. Four of five
Radeon FP64 cases changed final bits within the slice, by at most
5.74 × 10⁻¹⁶ of its peak. A different matrix width can change BLAS
reduction order. Ordinary case callers also need valid intensities
outside the band. This shortcut would need a separate scalar objective
contract and is excluded from production results.

## Sampling the FP64 continuum

The [first experiment](data/continuum-samples.jsonl) isolates a single
covered spectrum call on 1,024 primary histories and 3,857 energies.
It reuses the staged trajectory and evaluates every fourth or eighth
node with the original kernel. Both variants include opacity changes,
the two nodes around each electron cutoff and additional nodes within
0.5% of the sampled peak. The timings include reconstructing the density
from the linear interpolant of energy times density. Five measured
rounds alternate order after two warmups.

On the T400, the eight-node stride gave 1.28–4.84× on these isolated
evaluations. Some relative bin errors approached 0.1%. The limits for
the full case call for more direct samples.

The [second experiment](data/continuum-guard.jsonl) restores entire
intervals when neighboring slopes change, including intervals touching
the grid ends or near the peak. It measures the complete case at both
1,024 and 4,096 histories with reproducible line scoring in both arms.
The pilot admitted 24 million row–node pairs and up. The first pass
always refused the graphite cases because at least half the grid was
needed to protect cutoffs.

The [sensitivity sweep](data/continuum-sweep.jsonl) uses the T400 to
compare the same pilot against direct scoring on 40 captured inputs.
It covers graphite, silicon, MoS₂, hBN, quartz, copper, gold and tungsten.
The 30, 100 and 300 keV beams cross slabs of 3,000–30,000 Å at several
orientations. The grids have 3,073–8,193 nodes, some extending above
the beam energy. Two fixtures per material perturb interior energies
independently by up to 2% of a grid step using the case seed. Quartz,
copper and gold use continuous stopping with straggling. The others use
shell transport.

Of 40 pilots, 25 interpolated, scoring 69,403 of 171,717 requested
nodes directly. All preserved the support mask and peak node. The
largest error relative to the reference peak was 2.89 × 10⁻⁷ and the
largest relative error in an active bin was 5.50 × 10⁻⁶. These are
empirical checks. The [derivation](../../docs/validation/radiation-physics/gpu-continuum-interpolation.md)
gives an example of a narrow feature the secants cannot see. The
[production comparisons](data/continuum.jsonl) use a higher work floor
of 64 million pairs, bounded batches of electron energies and fast
line scoring in both arms.

The [cutoff planning replay](data/cutoffs.jsonl) compares locating
both sides of each electron endpoint on the host and on the GPU.
It includes a synthetic grid with values adjacent to knots. All three
methods chose the same nodes. On the wide graphite control the plan
ultimately asks for the full grid. Device searches cut the planning
cost from 3.27 to 0.30 ms on Radeon and 3.17 to 0.37 ms on T400.

### Timing the final FP64 continuum alone

The [isolated evaluator](data/continuum-kernel.jsonl) reuses the
electron rows and photon tables from the complete case. The direct arm
scores every node. The trial includes planning, initial evaluation,
refinement and reconstruction, or a full evaluation if the plan declines.
Jobs 27869 and 27870 on `80afaf719a25` used two warmups and 25 alternating
pairs. Each measurement ends with a device synchronization. The table
shows medians and the number of nodes scored directly in the trial.

| Workload | Nodes scored | RTX 5080 | Radeon 8060S |
|---|---:|---:|---:|
| Wide graphite | 3,857 of 3,857 | 29.42 → 29.89 ms (0.98×) | 51.19 → 51.44 ms (1.00×) |
| Wide silicon | 1,107 of 3,857 | 10.91 → 7.25 ms (1.51×) | 17.41 → 8.49 ms (2.05×) |
| Wide MoS₂ | 2,853 of 3,857 | 120.10 → 103.24 ms (1.16×) | 213.88 → 172.50 ms (1.24×) |
| Fine silicon | 3,246 of 16,385 | 11.16 → 6.25 ms (1.78×) | 17.51 → 5.62 ms (3.11×) |
| Fine MoS₂ | 6,762 of 16,385 | 121.87 → 58.19 ms (2.09×) | 214.53 → 97.97 ms (2.19×) |

Graphite has enough distinct cutoffs to require every node. Checking
those cutoffs cost about 0.41 ms on the RTX and 0.23 ms on the Radeon.
The sampled cases retained the same support and peak node as the
direct arm. Their largest relative error above a millionth of peak
was 3.57 × 10⁻⁶. The node counts and errors match the full cases.

## Weak line bins

The [wing checks](data/wings.csv) compare fast and reproducible final
scores before broadening. They include the dense and quickstart HOPG
axes plus silicon and MoS₂ at offsets 0, 101 and 283 from each case seed.
The latter grids have 32,769 nodes over 1–20 keV with every odd node
shifted upward by one fifth of a spacing. Each row gives the worst bin
above a fraction of the peak, its energy and the fraction of the peak
at that bin. A floor of zero includes every positive reference bin.
Reference zeros are counted separately.

| Largest relative difference across positive bins | Mixed | FP64 |
|---|---:|---:|
| RTX 5080 | 8.13 × 10⁻⁶ | 4.28 × 10⁻⁷ |
| Radeon 8060S | 8.71 × 10⁻⁶ | 5.76 × 10⁻⁷ |

The mixed maxima occurred on dense HOPG near 7.23 keV. Both FP64
maxima occurred on silicon near 10.60 keV. In all four cases the
reference intensity was about 1.2 × 10⁻⁶ of the peak at that energy.
No finite set of cases guarantees relative accuracy near a line zero.
The [interpolation analysis](../../docs/validation/radiation-physics/gpu-line-interpolation.md)
explains the absolute error bound and where floating-point effects enter.

## Atomic scatter control

[Seven repeats per mode on main](data/main-scatter.csv) used the 100-radian
explicit window on an FP32 grid. Differences affected only the line
spectrum. The largest absolute difference divided by the reference peak
was 3.42 × 10⁻¹⁵ or less on the RTX and 2.18 × 10⁻¹⁵ or less on the Radeon.
The explicit path uses atomic additions whose order can vary. The
[separate repeatability check](data/repeatability.jsonl) verifies this
route still runs with the requested window and never enters the new
approximation. Deterministic comparisons retain their full digest checks.

## Static tables and memory limits

The [table builder replay](data/static.jsonl) compares packed
potentials, a broadcast after construction and a single column from
the start. All 16 output digests agreed. For GaAs with 512 reflections
and 32,768 energies in mixed precision, peak live memory fell from
472 to 302 MiB. The [coherent replay](data/coherent.jsonl) also
checks the intermediate outputs from the prologue, including a
mosaic case. At 3,072 reflections the peak fell from 489 to 351 MiB
on both cards. Time changed by less than 3% in this large case.

A [cache across monitor calls](data/monitor-tables.jsonl) cut the
table bytes built for each preview in half. The warmed transport
medians moved by less than 1%. With 245 reflections this gave 1.08×
in mixed precision and 1.04× in FP64. Keeping these allocations live
across launches would also reduce headroom. This remains an experiment.

### Admission on a 2 GiB card

The [T400 measurements](data/t400.jsonl) used CUDA and the `balanced`
resource policy. On that card the
[admission control](data/admission.jsonl) over 8,192 reflections had a
669.625 MiB budget in both deployments. The estimates below include the
construction batch. They describe one call, separate from peak device
memory over the whole case.

| Mixed precision | Tabulation points | Main | Compact tables | With axis bound |
|---|---:|---:|---:|---:|
| Preview | 5,513 | 945.02 MiB | 600.52 MiB | 47.11 MiB |
| Quickstart | 6,358 | 1,050.58 MiB | 653.27 MiB | 54.33 MiB |

Main refused both calls. The [axis bound](data/axis-admission.jsonl)
counts at most 160 nonzero orders in the restricted HOPG domain.
The reflection chunk size remains 8,192. Even after compacting the
tables, FP64 quickstart would have charged 1,050.70 MiB. The bound
brings this to 62.09 MiB. All four combinations of grid and precision
finished through streamed scoring with 127,018 segments.

The [streamed quickstart measurements](data/t400.jsonl) use the
smaller tables and the axis bound in both arms. The ranges include
all five warm pairs. A refused case has no speed ratio against main.

| Precision | Reproducible median (range) | Fast median (range) | Speedup |
|---|---:|---:|---:|
| Mixed | 7.424 s (7.414–7.443) | 1.761 s (1.754–1.767) | 4.22× |
| FP64 | 226.40 s (226.38–226.76) | 9.95 s (9.93–10.03) | 22.76× |

The transport-only checks reject a request to stream because a streamed
result does not retain the trajectory columns needed for comparison.

### Cold and warm metadata

On the T400 a first call can report a different free-memory estimate,
grid cache status or number of streamed passes. The axis measurements
retain those first-run differences separately. The warm comparisons
keep the metadata in the digest. A separate [cache check](data/grid-cache.jsonl)
compared shared, fresh and warmed grid entries. Moving a cache between
devices could change rounded diagnostics on Radeon even when the grid
and spectra matched. The paired measurements use separate grid caches
per deployment and partition.

## Device checks

The qualification runs used the locked developer environments with one
test worker per GPU. Each set targeted the changed code at its own
revision. The sets overlap.

- RTX jobs 27704–27706 on `f76ac3b37321` exercised line windows,
  photon transport, adaptive prefixes and axial sampling. Job 27705
  initially skipped three slow axial tests. The explicit slow runs
  in 27705 and 27706 covered all three.
- Jobs 27777–27779 on `e22db221cb3c` passed 77 checks per GPU on
  Radeon, RTX and T400. They covered compact line tables, coherent
  formation and absorption, prologue outputs and bounds on reflection
  orders, as well as the fast line scorer.
- Jobs 27796 and 27821 on `455fa71a6120` passed 134 checks each on
  T400 and RTX. Job 27864 on `80afaf719a25` passed 132 on Radeon
  and skipped two CUDA-only checks. These exercised the fast line
  and continuum scorers, FP64 fusion and dispatch, shared compound
  tables, coefficient interpolation and photon escape geometry.
