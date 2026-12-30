# GPU work and final spectrum scoring

The CUDA and ROCm backends share a CuPy implementation. Both benefit from
smaller adaptive launches, fewer repeated calculations and smaller reflection
tables in ordinary runs. The default [math mode](math-mode.md) remains
`reproducible`.

For dense incoherent lines and some FP64 continua, `KernelTuning(math="fast")`
also enables the final scorers below. The choice is independent of transport
precision. A case using FP64 transport can still opt into approximate
scoring. Use `reproducible` when comparing weak lines, subtracting backgrounds
or resolving a narrow minimum.

## Work skipped in both modes

### Reusing device memory between cases

Releasing cached CuPy blocks can stall allocations in the next case. On
CUDA, the automatic balanced policy can keep a small pool for up to 64
cases. At the usual eight-case release point and after each deferral the
runner checks the reservation, including cached blocks. It must fit
within 1 GiB and one eighth of the device budget. Other device allocations
must leave room for the entire budget. A larger reservation, insufficient
headroom or a temporary pool cap ends the deferral.

This applies to a single GPU share. Explicit resource policies, pool
fractions, release intervals and watermarks keep their configured behavior.
Set `PYRITE_MC_FREE_EVERY=8` to force the earlier balanced schedule.
Recovery on allocation failure still releases memory immediately.

### Adaptive transport

A retained adaptive run can reach the continuum stopping criterion partway
through its first device launch. An independent continuum freeze changes
the subsequent transport cutoff. Work past that point must be discarded.

{source}`src/pyrite/montecarlo/runner/stream_sizing.py` uses the first
possible stop or freeze allowed by the effective sample size and stability
checks when a continuum target is loose enough. Let $N$ be the smaller
of a full launch and the continuum hard maximum. The scheduler compares
the requested relative standard error with $1/\sqrt{N}$, the estimate
for a sample with a coefficient of variation of one. Tighter targets
keep the larger batch. After an early continuum freeze the line monitor
can restart with about half a launch, rounded up to a decision point.
This requires projected savings of at least 131,072 segment rows. Line
roulette, a tight line target or a population that already fits in the
next launch keeps the full size.

Both shortened launches are speculative. The runner accepts one only at
a stop or a new continuum freeze. Otherwise it retries the original block
from the same starting history and restores the previous line statistics.
This preserves the order of floating-point addition for electrons whose
lines span two reduction units later in the run.

These scheduling changes apply to retained carbon slabs with BremsLib
and EEDL. The characteristic chunk must accommodate both carbon lines
in one group. Changing the batch size can regroup characteristic lines
in silicon or MoS₂ and alter individual contributions to the stopping
statistics. Other compositions, pilots, block limits, splits, cascades
and spectral-band stopping keep the original schedule.

FP32 can shorten the first transport launch. FP64 keeps its original
first launch. For a loose independent
continuum target with at least 1,024 weighted energies, a coupled slab
can first measure a view through the history containing the 65,536th row.
The full launch must have at least twice that many rows. Its continuum
calculation uses a per-tile optical depth bound to choose the attenuation
precision. The monitor therefore requires a single production fused band
call and checks that every emitting piece used for a decision lies in
a complete tile. It excludes the last history, which may straddle a tile
boundary. If no verified decision freezes the continuum, both monitors
restart on the original block without transporting it again. In both
precisions only a freeze at the first predicted count can shorten the
next line-only launch. The row estimate uses the full transported block.

The monitor visits the same decision points and uses the original error
and stability checks. An estimate from the first measured variance alone
underpredicted the counts needed for the other stopping criteria.

- At an interior stop or freeze the runner can reuse a retained CuPy
  block's first histories without transporting them a second time. Each
  primary must have one contiguous run of rows with a recognized terminal
  event. The backscatter, transmission, side exit and cutoff totals must
  agree with the original tallies. The runner copies just the retained
  columns, preserves aliases and releases the suffix. Missing histories,
  unsupported columns, streaming, allocator pressure and custom monitors
  keep the replay. A change to the energy range still requires a fresh
  simulation with the new tables.
- An electron-only line monitor retains the integrated mass and any
  requested bands for each electron. It skips the separate sums of both
  tails outside the grid. Grid resolution, error budgets and published
  diagnostics still get those totals when requested.
- Ordinary retained blocks defer hard-photon direction and recoil completion
  until the final join in global row order. The monitor reads the energies.
  Cascades, descendants, split histories and consumers that need complete
  events keep their original records.
- The FP32 BremsLib single-band reducer starts at the first weighted node.
  The first node assigned to each thread keeps its original lane modulo
  the block size. Interior gaps, interpolation endpoints and the reduction
  tree are unchanged.

### Continuum spectra

Each FP32 BremsLib spectrum cell uses two incident-energy rows with the
same interior photon-energy knots. It searches once for the last knot
at or below the reduced photon energy. With 16 interior knots, four
halving steps cover indices 0 through 15 and one final comparison covers
index 16. At the tip the two incident rows keep their own upper bounds
and fractions. The interpolation, attenuation and sum order are unchanged.
If a future table has a different count of interior knots that is not a
power of two, the general binary search applies.

### Tables and photon transport

The complex static crystal potential has one real and one imaginary value
per reflection, including during tabulation in double precision. Incoherent
gathers index broadcast views with zero stride along the energy axis. The
coherent prologue reads the same two columns directly, using the reflection
index shared by all mosaic orientations. Fully tabulated inputs still work.
For a crystal restricted to one reciprocal axis, selection budgets at most
the positive and negative orders up to the form-factor cutoff. For HOPG
this bounds a call at 160 reflections even when the configured chunk holds
8,192. Full lattices and explicit fiber models retain the full budget.
Every call still checks its actual allocation. The chunk size and summation
order stay the same.

The scorer creates separate PXR and CBS sums only when components are
requested. The automatic CuPy path for individual lines never uses the
windowed tail, so setup skips the grid scan and the empty host and device
arrays. Grouped flights and explicit windows keep their tail calculation.

Photon flight stages cross sections on the distinct energies of repetitive
batches. An index maps each original ray back to its data. Layer order,
ray geometry, channel probabilities, sampling uniforms and the output order
are unchanged. Batches with few repetitions keep dense rate rows.

### Axial quantum channeling

The axial Monte Carlo wavefunction solver draws the entry components of
a mixture in one batch. A second batched draw supplies the initial jump
thresholds. Each electron keeps its original 64-bit key and draw counter.
A single-component entry reserves draw zero without sampling it.

At each requested depth the solver already knows how many electrons
survive. It can read all rows directly until the first loss and reuse the
ordered indices of the survivors until another electron leaves. Batched
observables still receive their own copy of the tilts. Only scalar
callbacks need the surviving indices on the host.

## Fast line scoring

The final unpruned call may approximate the positive sum of single-row
line intensities at the requested photon energies. Adaptive observations,
grid certification, reflection selection and absorption pruning keep their
existing calculations. A pass that both selects and scores reflections
also keeps its original result. Explicit support choices, grouped formation,
coherent fields, bin means, separate components, Stokes and temporal
observables bypass this approximation.

{source}`src/pyrite/montecarlo/spectrum/cxr/_fast_device.py` uses the
energy axis at the actual scoring precision. The scorer accepts
32 to 4,194,304 strictly increasing nodes. Interpolation requires at
least 4,096 nodes and 512 million line–energy pairs in the current
batch. The basic interval widths are powers of two from 32 to 16,384
nodes. With at least two billion pairs, FP64 also tries three quarters
of each width through 512. At 16 billion pairs it uses five, six and
seven eighths of each width through 1,024. These extra groups reduce
direct evaluations but each requires additional device launches.

The scorer groups lines by the change in their phase across an interval. Each line
uses the widest available interval over which that change is at most five
radians. The maximum span includes the last interval, which may overlap the
previous one to keep its full width. Each output energy is written once
per slope group.

For each group, the device evaluates the sum at 16 Chebyshev nodes per
interval. Barycentric interpolation uses the actual rounded node energies.
Intervals that leave too little room to separate rounded nodes are excluded.
Narrow lines that fit no interval use every original energy. This retains
the oscillating wings. The [derivation and rounding analysis](../../validation/radiation-physics/gpu-line-interpolation.md)
give an absolute interpolation bound for exact samples. Measured errors
also include sine evaluation and reductions.

- **FP32** reuses the compensated CuPy line reducer at the selected
  energies, including the configured launch geometry. Smaller problems
  stay on the original reducer.
- **FP64** fuses evaluation and accumulation, avoiding the temporary matrix
  of every line against every output energy. Each block owns a group of
  neighboring energies and a disjoint subset of lines. Phase calculation
  and accumulation use FP64. For moderate phases the kernel subtracts a
  multiple of $\pi$ in FP64 and uses FP32 for the sine, division and square.
  It uses the limiting value near zero and FP64 sine for absolute phases
  of at least $10^5$ radians. Fusion alone can help on coarse grids.

## Fast continuum scoring

The [covered BremsLib scorer](bremslib-precision-profile.md) can spend
most of its time visiting every photon energy for every trajectory row.
On a dense axis the scaled cross section often changes slowly over
several adjacent nodes. Fast mode can calculate a subset of those sums
and reconstruct the photon density on the requested axis.

{source}`src/pyrite/montecarlo/spectrum/_brem_fast_grid.py` applies this
to final FP64 CuPy spectra in the default `auto` fusion policy. It requires
a single absorbing medium, a covered directional table for every element,
at least 64 million row–node pairs and 2,048 to 262,144 nodes between
1 eV and 10 GeV. The largest spacing must be at most 1.1 times the
smallest. Selection, stopping, pruned calls, band weights and explicit
`fp64` or `portable` fusion policies keep their usual calculations.

1. Keep every eighth photon energy, the last node and neighbors of
   opacity edges. At each electron cutoff $T$, keep the last node at or
   below $T$ and the first one above. This includes the nonzero endpoint
   when the photon energy equals $T$. The GPU locates the cutoffs in batches
   of at most 262,144 rows. The host marks the returned node indices and
   requests the full grid if at least half the nodes are required.
2. Score those nodes with the original device evaluator. Interpolate
   $kY(k)$ linearly on the host and divide by the requested photon energy
   $k$ in eV. This removes the leading inverse-energy factor in the
   differential cross section. The complete spectrum returns to the device.
3. Recompute gaps next to the endpoints, near the observed peak and where
   neighboring slopes suggest curvature. Keep direct samples exactly.
   Invalid samples or negative results trigger a full evaluation.

The [derivation](../../validation/radiation-physics/gpu-continuum-interpolation.md)
shows why no interpolation interval crosses an electron cutoff. The
curvature test can miss a feature wholly between samples. Use
`reproducible` for narrow or weak continuum features.

## Checkpoint compatibility

The mode and its generation `cpu-gpu-final-spectrum-v5` enter the identity
of fast cases only. Switching modes or using an older fast checkpoint
requires recomputation.

## Measurement

See {source}`checks/gpu_algorithms/README.md` for the paired workloads,
seeds, raw timings, memory counters, numerical gates and device-specific
results. The standard comparison restores earlier work on the same build.
The fast comparison keeps the standard work savings in both arms and
changes only the math mode. These are warm measurements. Driver startup,
first compilation and provisioning can dominate a single cold run.
