# Ferrite exact electron transport qualification

[#1790](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1790) ports the
[archived per-electron specialization](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/56dc57a7607bb6fc78db136081ed79a12fab8113/crates/pyrite-transport/src/transport_core/mod.rs)
and its shell and BremsLib kernels. The reference here is the current compiled
Numba per-electron transport at PyRITE `044073bda7a8aa501f78c761405bc2f1ff9b3317`.
The native entry point is `_pyrite_ferrite.transport_electron_batch`, selected at
the shared host pass by `PYRITE_FERRITE_TRANSPORT=1` for exact ungrooved
per-electron midpoint transport with ELSEPA, SBETHE shell stopping and coupled
BremsLib. The experiment uses the current Numba batch driver's range, growth,
and compaction contracts. It retains row-start compound elastic rates for
element selection and runs a single native lane inline after copying active
inputs and releasing the GIL. Python retains cascade orchestration and
hard-photon direction completion.

The compatibility arm snapshots each native launch's table data. It returns
contiguous native output columns for the bounded row prefix, then copies them
into the driver's existing scratch columns in original history order. The
receive and copy scope charges a temporary worker reservation when called
from the joined pipeline. The default remains the existing Numba path.

## Matched CPU evidence

The installed-wheel suite ran on Linux aarch64 with compiled Numba.
First-flight and full-history fixtures exercise compound elastic selection,
terminal cutoff, layer crossing, numerical substeps, competing shell and
radiative events, shell recoil, exact and prepared radiative moments,
straggling, and capacity-one replay. The coupled fixture compares each
history's IDs, order, event and element codes, and three counter streams.
Draw increments are derived independently from the Numba event and substep
records. Native prefixes, final states, and counters repeat exactly at
different capacities. Floating checks use a relative tolerance of
`128 * float64.eps` (about `2.84e-14`), allowing for the relativistic clock's
subtraction and direction normalization. Absolute tolerance is
`32 * float64.eps` for direction components and `2e-11 Å` for accumulated
position in the layered fixture.

The host-pass test uses 24 silicon primaries at 30 keV, seed 11, real SBETHE
shell data and deliberately amplified synthetic BremsLib tables. The 28
tracks emitted 1,640 rows, including 119 shell losses and 28 hard photons.
An initial capacity of one grew to accommodate a 248-row history. A second
native run used capacity 512 and a different batch width. It reproduced the
first native run's rows exactly. Track IDs, daughter lineage keys, parent
hard-event ordinals and emitted element codes agreed exactly with compiled
Numba. Positions, directions, lengths, leading and trailing energies, hard
losses and hard-photon energies had zero maximum absolute difference on this
host. The all-generation energy residual was `1.14e-13 keV` from
`720 keV` incident.

The installed-wheel module passed 10 tests. A no-wheel run passed 23
existing coupled-cascade and thread-worker tests through the normal path.
The locked native transport crate passed 38 tests.

## Analytic elastic models

The native core also accepts `elastic_model="sr"` and `"mott"`. The binding
takes per-element analytic inputs through `analytic_elastic`: the staged
screened-Rutherford `numer / J` and Joy numerator, or the Browning
coefficients with the optional calibrated `(log10 E, log10 alpha)` table.
Wheels advertise support in `transport_electron_elastic_models`; the Python
gate refuses SR and Mott on an older wheel. Rates and cosines keep the Numba
core's operation order. The Mott screening power uses an opaque base so
LLVM keeps libm `pow`; a constant-base `powf` becomes `exp10`, which rounded
374 of 200,000 sampled exponents differently.

[`ferrite_electron_elastic.py`](ferrite_electron_elastic.py) ran the coupled
host pass (30 keV, seed 11, 1,000 histories, SBETHE shell, synthetic
BremsLib, secondaries) on macOS arm64 at load 2.5. Every row field was
bitwise equal to compiled Numba. Times are the warm run of interleaved
pairs and include Python cascade orchestration. They used exact radiative
moments (`--moments exact`); see [prepared moments](#prepared-moment-timings)
for the mode that new cases use.

| Model | Target | Rows | Numba (s) | Ferrite (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| SR | Si | 415,487 | 4.27 | 2.14 | 1.99× |
| SR | C+Si | 943,260 | 19.18 | 9.48 | 2.02× |
| Mott | Si | 600,418 | 6.43 | 3.12 | 2.06× |
| Mott | C+Si | 1,196,931 | 24.17 | 12.19 | 1.98× |

Mott used the synthetic SRD 64-format fixture. The installed-wheel lineage
test covers both models on Si and C+Si. Numba remains the default.

## Mixed elastic transport

The native core also runs `transport_mode="mixed"` (#894): ELSEPA split
at the per-element hard fraction, with a random hinge for the soft part.
The binding takes `mixed_elastic=(C2, layers)`: each layer has its step
limit [Å] and, per element, the hard fraction and the `ln T1` and `ln T2`
panel cubics of `mixed_core_args`. Wheels advertise support in
`transport_electron_mixed_elastic`, and the Python gate refuses mixed runs
on an older wheel.

The flight follows the Numba core's order:

- A step is planned at its hazard bounds over
  `[max(E (1 - 1.5 C2), E_cut), E]`.
- The hinge draw follows the elastic optical depth.
- Each row debits all three clocks at the bounds.
- Elastic, shell and photon proposals are thinned at the row's end energy.
- A rejection is a delta that respawns only the proposing clock.
- A hinge opens a new flight without resetting the clocks.

[`ferrite_electron_mixed.py`](ferrite_electron_mixed.py) ran the coupled
host pass at `C1 = C2 = 0.05`, with and without shell soft-loss
straggling. Each run used catalog ELSEPA, 30 keV, seed 11, 1,000 histories,
SBETHE shell, synthetic BremsLib and secondaries, on macOS arm64 at load 1.7.
Every row field was bitwise equal to compiled Numba. These runs also used
exact radiative moments.

| Target | Straggling | Rows | Hinge rows | Delta rows | Numba (s) | Ferrite (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Si | off | 556,455 | 46.8% | 24.3% | 7.03 | 3.50 | 2.01× |
| C+Si | off | 893,129 | 45.9% | 15.0% | 21.41 | 10.71 | 2.00× |
| Si | on | 550,533 | 46.9% | 24.5% | 3.24 | 1.80 | 1.80× |
| C+Si | on | 926,893 | 45.7% | 14.6% | 9.75 | 5.24 | 1.86× |

The installed-wheel lineage test covers mixed transport on Si and C+Si.
It includes capacity-one replay and requires both hinge and delta rows.
The transport LUT is still excluded: the LUT runs only without coupled
radiative transport, and the native core requires it.

### Whole-case CPU comparison

[The whole-case probe](ferrite_electron_copy.py) times `run_case` through
spectrum scoring and reduction. It excludes scene construction and JIT
warm-up. The mixed fixture uses 64 primaries at 300 keV in 200 µm of Si,
seed 1469, C1 = C2 = 0.05, straggling, prepared BremsLib moments and a
fixed 24-point bremsstrahlung grid. CXR is off. Each arm starts with 512
rows per history. The warm-up checks that only the Ferrite arms dispatch
native batches and that those batches receive the mixed tables.

The baseline and updated release extensions ran in separate processes
on Linux x86-64 (i7-13620H, Python 3.13.18, rustc 1.93.1). Both used the
same Python checkout and the probe below. With each extension installed,
run from the checkout root with the CPU backend selected.

```bash
export PYRITE_MATH=reproducible PYRITE_FP64=1
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
taskset -c 2 pixi run --locked python .github/qualification/ferrite_electron_copy.py \
  mixed scratch/mixed.json --mode accounted --tuning small --tuning large --repeats 9
```

Times are whole-case median [min, max] in ms for nine shuffled warm
rounds per batch width. Copied Ferrite scatters rows into driver scratch.
Accounted Ferrite fills NumPy-owned columns directly.

| Native build | Batch cap | Numba | Copied Ferrite | Accounted Ferrite |
| --- | ---: | ---: | ---: | ---: |
| c1838362d | 4 | 259.05 [254.46, 311.80] | 242.46 [237.35, 277.34] | 228.95 [224.65, 267.98] |
| Updated | 4 | 251.16 [242.83, 418.11] | 227.87 [215.65, 322.50] | 217.04 [215.28, 364.42] |
| c1838362d | 64 | 299.39 [293.89, 308.16] | 272.20 [266.60, 296.13] | 263.00 [258.37, 278.18] |
| Updated | 64 | 288.73 [286.80, 293.86] | 254.12 [252.50, 264.96] | 244.49 [242.53, 248.74] |

All arms scored 93,619 rows and returned identical array fingerprints
across builds and batch widths. Process peak RSS was 529,988 KiB before
and 529,936 KiB after, shared across arms. Both updated Ferrite arms beat
Numba in every round. Accounted transport medians fell from 121.29 ms
(Numba) to 87.27 ms at width 4 and from 161.73 to 118.54 ms at width 64.
Scoring still took 124–132 ms. Numba also sped up between processes, so
compare within each run. The accounted whole-case speedup went from
1.13× to 1.16× at width 4 and from 1.14× to 1.18× at width 64.

The CPU reference and Ferrite already share prepared two-moment lookup,
guided ELSEPA inversion, SBETHE search hints and lazy cutoff checks.
The update also uses the Python device kernel's hard-fraction test,
guarded ELSEPA panel reuse and shared log energy for prepared moments.
It reuses both bound endpoints and skips row-start elastic rates when
the step already uses bounds. A compound C1 = 0 replay test covers
the fallback to detailed scattering.

## Prepared-moment timings

New cases look radiative moments up in a prepared table. Exact quadrature
made the Numba runs in the SR, Mott and mixed tables 6 to 33 times as long,
so their speedups mostly describe the quadrature. The same scenes and 1,000
histories with prepared moments (`--moments table`, the scripts' default)
gave:

| Case | Target | Numba (s) | Copied (s) | Owned (s) | Copied | Owned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SR | Si | 0.264 | 0.331 | 0.249 | 0.80× | 1.06× |
| SR | C+Si | 0.579 | 0.723 | 0.537 | 0.80× | 1.08× |
| Mott | Si | 0.393 | 0.486 | 0.385 | 0.81× | 1.02× |
| Mott | C+Si | 0.848 | 1.055 | 0.770 | 0.80× | 1.10× |
| Mixed | Si | 0.650 | 0.555 | 0.450 | 1.17× | 1.45× |
| Mixed | C+Si | 1.310 | 1.030 | 0.831 | 1.27× | 1.58× |
| Mixed, straggled | Si | 0.578 | 0.525 | 0.419 | 1.10× | 1.38× |
| Mixed, straggled | C+Si | 1.185 | 0.956 | 0.767 | 1.24× | 1.55× |

Every row field was bitwise equal to Numba. Times are medians of three
interleaved warm rounds on macOS arm64 at load 5.0, with one thread per
numerical library. The scripts time copied columns unless
`PYRITE_FERRITE_TRANSPORT_OWNED=1` is set. Copying rows into driver scratch
costs about 0.2 µs per row, which is why copied columns trail.

The native moment lookup now starts at the history's previous bracket, as the
SBETHE lookup does, and returns the bracket the full search would. That search
had taken 24% of all samples in a profile of SR on Si with owned columns. With
both builds interleaved in one process, native SR, Mott, ELSEPA, mixed and cone
runs became 5–26% faster. SR and Mott had run at 0.66–0.71× copied and
0.82–0.88× owned.

## Detector-cone splitting

The native core also runs the primaries' pass of ELSEPA detector-cone
splitting (#203). The binding takes `cone_split=(axis, cos_c, sin_c,
policy, slots, split_keys)`, as built by `_ConeSplitPass.core_args`.
It returns a third tuple holding copies made per electron and the kept
copies' lane, slot, position, direction, energy, clock, weight and flight.
The Python launcher scatters these into the same per-electron slots that
the Numba core fills, so `_ConeSplitPass.collect` reads either core's
output unchanged. Mixed elastic transport and cone splitting exclude each
other and share the core's trailing argument.

Wheels advertise support in `transport_electron_cone_split`. The published
`pyrite-ferrite` 0.1.0 lacks it, so `PYRITE_FERRITE_TRANSPORT=1` refuses
cone cases on that wheel. A PyRITE release with this change needs a new
Ferrite version and extra pin.

Each analog elastic event at or above `E_min` calls the existing
`cone_split_event` kernel. The call uses the incident direction, the
chosen element's angular rows and the event key of the flight the event
ends. The kernel draws only from that key and never touches the transport
streams. The primary ends with exit code 6 when its analog outcome enters
the cone. Copies launch as an unsplit generation through the same core.

[`ferrite_electron_cone.py`](ferrite_electron_cone.py) ran the coupled
host pass at 30 keV, seed 11, against compiled Numba at 156fa0842. It used
catalog ELSEPA, SBETHE shell and synthetic BremsLib, with a 0.4 rad cone
on +x, a target weight of 0.05 and 4,096 slots. The `u_ref` rows add the
angle roulette at `angle_scale = 1`. The machine was macOS arm64, with one
thread per numerical library. Every primary row field, copy record and
kill flag, and every row of the copies' own transport, was bitwise equal
to Numba with both copied and owned columns. Times are medians of
interleaved warm rounds and include the copies' transport. Ratios use the
unrounded medians.

Prepared moments, the default for new cases, with 200 histories and five
rounds (load 3.1):

| Target | Roulette | Primary rows | Copies | Killed | Numba (s) | Copied (s) | Owned (s) | Copied | Owned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si | off | 45,810 | 1,262 | 75 | 0.280 | 0.296 | 0.224 | 0.94× | 1.25× |
| C+Si | off | 117,861 | 2,262 | 119 | 1.175 | 1.243 | 0.859 | 0.95× | 1.37× |
| Si | `u_ref` | 45,810 | 896 | 75 | 0.241 | 0.252 | 0.198 | 0.96× | 1.22× |
| C+Si | `u_ref` | 117,861 | 1,590 | 119 | 0.941 | 0.946 | 0.717 | 0.99× | 1.31× |

Exact moments, with 25 histories and three rounds (load 3.3):

| Target | Roulette | Primary rows | Copies | Killed | Numba (s) | Copied (s) | Owned (s) | Copied | Owned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si | off | 6,647 | 133 | 7 | 0.367 | 0.188 | 0.180 | 1.95× | 2.04× |
| C+Si | off | 11,474 | 240 | 13 | 4.207 | 2.198 | 2.067 | 1.91× | 2.03× |
| Si | `u_ref` | 6,647 | 80 | 7 | 0.260 | 0.136 | 0.129 | 1.91× | 2.01× |
| C+Si | `u_ref` | 11,474 | 177 | 13 | 3.156 | 1.577 | 1.548 | 2.00× | 2.04× |

With prepared moments, copied columns run at or just below Numba's speed.
Use owned columns when speed matters.

Start-up gains more. In a fresh process with `NUMBA_CACHE_DIR` pointing at
an empty directory, the first 24-history Si case took 17.2 s through Numba
and 1.9 s through the native core with owned columns. With the cache on
disk, the first call took about 0.4 s in both. Each figure is one run.

The installed-wheel test runs Si with copied columns and exact moments,
C+Si with owned columns and prepared moments, and Si with accounted
columns and prepared moments. All three use the roulette, row capacity one
and batches of three histories. Integer columns, keys and kill flags must
match Numba exactly. Copy directions and weights use the `2e-12` budget
that `test_ferrite_cone_split.py` gives `cone_split_event` across math
libraries. The copies' flights amplify that budget: shifting Numba's launch
directions by `2e-12` moved their rows by up to `6.4e-7 Å` without changing
an integer column, so those lengths and positions are held to `1e-6 Å`.

Cone splitting stays CPU-only on this core. The CUDA queue and grooved
targets keep their existing refusals.

## Remaining CPU optimizations and CUDA decision (#2153)

**Keep Numba as default.** For this 300 keV Si workload, use accounted
Ferrite transport with a four-history cap and Numba scoring as the CPU
comparison point. Configuration reuse now reads the store once per
case. It benefits both engines. Keep dense Numba as the
CUDA feeder.

[Paired probe](ferrite_electron_cpu.py) · [raw measurements](ferrite_electron_cpu.json.gz)
· [node-ordering probe](ferrite_electron_nodes.rs)

### Whole cases and scoring

Warm medians in ms. N and F denote compiled Numba and Ferrite, transport
first. F transport here uses the accounted column allocator. The final
column gives the paired cost of switching scorers at fixed F transport,
median [min, max] of FF minus FN in ms. Pair by round, not by sorted time.
Every scorer saw identical segment-array fingerprints for its fixture.

| Case | CPUs | Pairs | NN | NF | FN | FF | FF − FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si, 24 bins | 1 | 5 | 246.89 | 251.94 | 209.70 | 218.19 | +6.64 [−5.93, 8.78] |
| Si, 192 bins, repeat | 1 | 7 | 504.53 | 511.46 | 466.09 | 464.23 | −4.47 [−188.25, 115.74] |
| Si, 24 bins | 4 | 5 | 271.78 | 313.92 | 226.68 | 261.83 | +37.79 [31.72, 49.56] |
| Si, 192 bins | 4 | 5 | 338.39 | 341.20 | 300.27 | 303.97 | +3.70 [−0.75, 14.23] |
| MoS₂/Si, 24 bins | 1 | 5 | 96.50 | 96.97 | 95.19 | 96.55 | +1.36 [−0.01, 2.48] |
| Si, exact moments | 1 | 5 | 642.82 | 668.71 | 383.09 | 401.21 | +15.69 [−207.95, 23.81] |
| Si, secondary cascade | 1 | 7 | 127.19 | 128.28 | 113.00 | 116.31 | +1.86 [−63.88, 4.89] |

The first one-core wide run was unstable. FN spanned 477–818 ms, FF
466–923 ms, with a paired median of +105 ms. The repeat reversed that
median. Retain both runs and call this inconclusive. On four cores the
wide FN run took 0.447 core-s versus 0.466 on one in the repeat. Narrow
FN used 0.280 versus 0.210 core-s. Process CPU divided by wall averaged
about 1.49 and 1.23 cores respectively at the four-core budget (ratios of
medians). These are separate allocations on a shared laptop.

For each run the **fastest median** below gives absolute whole /
transport / spectrum ms. Other entries give differences of medians
relative to it. They need not sum or match the median paired differences.

| Run | NN | NF | FN | FF |
| --- | ---: | ---: | ---: | ---: |
| 24 bins, 1 CPU | +37.2 / +34.7 / +2.8 | +42.2 / +33.1 / +9.1 | **209.7 / 84.1 / 124.8** | +8.5 / −0.2 / +7.8 |
| 192 bins, 1 CPU repeat | +40.3 / +39.1 / +0.6 | +47.2 / +36.8 / +11.6 | +1.9 / +5.5 / −9.5 | **464.2 / 97.8 / 365.5** |
| 24 bins, 4 CPUs | +45.1 / +40.2 / +3.8 | +87.2 / +42.0 / +42.5 | **226.7 / 102.7 / 124.1** | +35.2 / −0.2 / +35.7 |
| 192 bins, 4 CPUs | +38.1 / +36.1 / +1.7 | +40.9 / +38.0 / +2.3 | **300.3 / 94.7 / 204.9** | +3.7 / +1.0 / +2.3 |
| MoS₂/Si | +1.3 / +0.5 / +0.9 | +1.8 / +1.1 / +1.0 | **95.2 / 62.8 / 32.0** | +1.4 / +0.5 / +1.5 |
| Exact | +259.7 / +259.2 / +1.4 | +285.6 / +254.5 / +15.8 | **383.1 / 244.5 / 137.4** | +18.1 / +7.2 / +13.4 |
| Cascade | +14.2 / +12.1 / +1.2 | +15.3 / +11.6 / +2.7 | **113.0 / 85.0 / 28.7** | +3.3 / +0.5 / +3.0 |

Narrow one-core Si FN spectrum included 0.074 ms setup and 0.017 ms
reduction. NN and NF whole paired penalties relative to FN were +36.88
[24.45, 39.80] and +41.61 [31.04, 47.19] ms. The process peaked at
532,344 KiB.

**Ranked decisions for further work**

1. **Adopt case-local configuration reuse.** A diagnostic found
   eight reads of the 26,380-byte local TOML store on Si and 18 on MoS₂/Si.
   A fresh memoized `console.config._read_store` per call cut FN read time
   from 24.13 to 3.00 ms and 58.97 to 3.27 ms respectively. Seven shuffled
   rounds gave the following whole-case results. Cache creation and patch
   installation were outside timing. The first read was inside. See the
   [implementation measurements](#case-local-configuration-reuse) and
   tests for empty stores and changes between cases.
   Avoid retaining operator settings across runs.

   | Fixture | NN → NN with reuse (ms) | FN → FN with reuse (ms) | Paired FN saving (ms) |
   | --- | ---: | ---: | ---: |
   | Si | 293.90 → 263.25 | 241.33 → 224.84 | 15.73 [−83.90, 32.95] |
   | MoS₂/Si | 104.52 → 46.46 | 104.94 → 45.78 | 59.37 [54.07, 122.01] |

   Reuse won 6/7 and 7/7 FN pairs. On the layered case it also won
   every NN pair. The small difference between engines there is less
   compelling than the effect of local configuration.
2. **Retain small batches for this fixture.** Reject widening after a
   four-history probe here. Revisit sizing with a pilot that predicts
   long histories well enough to avoid replay (measurements below).
3. **Defer streaming exact moments** to workloads requiring exact
   quadrature. The isolated ordering test below justifies a whole-case
   experiment there. Keep the prepared model and its identity unchanged.
4. **Reject a blanket fused-scorer switch.** On narrow Si, two native
   calls took 51.49 ms versus 45.34 ms in 366 Numba tile calls. The wide
   four-core kernels took 116.18 versus 113.75 ms. More workers or finer
   tiles alone lack a new rationale (#1857, #1862). Defer row staging
   changes until a caller can reuse the same rows or remove a gather.
   BremsLib table staging already uses case constants. Each Si pass
   gathered two blocks of incident/angle interpolation data, 32,204,936
   logical bytes in total, costing 23.79 ms on narrow FN. This counts
   array views too and does not measure DRAM bandwidth. Both scorers
   consume these arrays. The wide Numba path already groups photon runs.
5. **Defer binding and flight rewrites** until a profile isolates a
   material repeat cost in the target workload. The checks below bound
   the scope of each candidate.

### Batching, claims and rejected work

The unmodified #2152 baseline gave the following seven warm rounds.
All settings scored 93,619 rows. First NN took 20.87 s with cold JIT,
then copied and accounted Ferrite started in 244 and 220 ms with shared
caches. The process peak including compilation was 846,660 KiB. Compare
warm calls only.

| Width / initial slots | Numba (ms) | Copied (ms) | Accounted (ms) | Paired Numba − accounted (ms) |
| --- | ---: | ---: | ---: | ---: |
| 4 / 512 | 257.74 | 237.94 | 221.42 | 39.08 [35.90, 61.56] |
| 64 / 512 | 306.97 | 271.34 | 259.58 | 48.19 [46.24, 66.76] |
| 4 / 1 | 265.51 | 241.30 | 223.27 | 42.71 [23.35, 100.25] |

The separate copied launch trace at width four spent 40.28 ms in flight,
1.87 ms converting, 4.18 ms scattering, 0.55 ms building descriptors and
1.00 ms snapshotting. Temporary requests peaked at 8,533,420 B
(113,014,188 B at width 64).

The sizing run compared four accounted policies at the same 512 MiB
scratch budget and 1.25× growth headroom. Warm timings use five rounds.
Separate instrumented passes use the same 768 MiB token for batch work
only. The flight column includes rejected flight. Rejected work lists
all rows simulated on discarded launches followed by the prefixes actually
stored. The core continues counting past capacity to size the retry.

| Width / initial slots | Warm whole / transport (ms) | Launches | Rejected work / stored | Flight / rejected (ms) | Conversion / allocation within it (ms) | Join (ms) | Peak claim (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 512 | 220.76 / 88.01 | 18 | 10,963 / 5,916 | 39.49 / 4.49 | 4.31 / 2.07 | 1.17 | 25,277,422 |
| 64 / 512 | 255.91 / 125.12 | 2 | 93,619 / 32,632 | 70.65 / 33.12 | 6.77 / 1.25 | 0.002 | 64,107,481 |
| 4 / 1 | 223.80 / 89.21 | 18 | 10,963 / 3,872 | 37.57 / 3.79 | 3.87 / 1.83 | 1.36 | 25,277,422 |
| 4 then 60 / 512 | 259.91 / 127.43 | 4 | 93,619 / 53,193 | 70.63 / 33.14 | 7.56 / 1.54 | 1.32 | 63,783,880 |

At width four, capacity grew from 512 (or one) to 987 then 3,239.
The probe also reached 987, then replayed all 60 remaining histories
at 3,390. Its paired penalty was 41.23 [36.49, 107.97] ms. Starting
width four at 4,096 saved one launch but the next batch still shrank to
987 and overflowed. Seven paired savings were 3.52 [−4.65, 7.61] ms.
Defer a larger initial capacity.

As in #1858, a lone successful batch avoids the join. All policies kept
12,638,565 B live at the Si reader. Joining 16 batches temporarily held
both copies. Rust reuses one `Scratch` across lanes within each launch.
Native vector reservation took 0.004–0.027 ms summed, excluding page
touches. Defer cross-launch pooling until allocation or joins dominate.
The layered FN trace spent 0.95 ms in table snapshots and about 0.30 ms
in descriptors across six launches. Defer immutable handles until larger
stacks raise this share materially.

### Flight, cascade and scale limits

- Rust `electron::plan_mixed` still brackets the shell window and each
  element's elastic endpoints. `cores.py`, `_jit_kernel.py` and the mixed
  helpers also evaluate those bounds. Retain the existing guarded panel
  reuse, direct hard-fraction check, skipped redundant start rates, guided
  inversion, stopping hints, paired moments and lazy cutoff. A shared
  compound bracket needs equal knots and clamping semantics. Defer until
  a soft mixed compound dominates flight. The C1 = 0 layered control
  bypasses the soft planner. Rust's analytic SR rate still expresses the
  energy factor per element where both Python kernels stage it outside
  the loop. Defer until profiling a multi-element SR caller shows repeated
  work after compilation. No SR LUT applies to coupled radiation or ELSEPA.
- Exact Si FN spent 244.55 ms in transport versus 84.13 ms for prepared
  in separate runs. Profiled flight took 185.60 versus 37.39 ms. This
  compares costs across different moment policies, never interchangeable
  physical outputs. Both `_jit_radiative._photon_nodes` and Rust sort,
  deduplicate and restore the exact cutoff. Merging the ordered prefix
  with four sorted extras matched Rust's output bits on 4,096 energies
  from 2–300 keV, 1 keV cutoff, equal and unequal synthetic tips. Nine
  alternating warm rounds of 65,536 sequences took 114 [98, 121] ns per
  sequence streaming versus 300 [273, 309] ns constructing and consuming
  vectors. The probe only covers finite ordered inputs. Require full
  moment, sampler and event replay before changing either implementation.
- Si hard-photon completion took 5.84 ms. The separate 19,272-row cascade
  used three harvests (1.19 ms), a 0.46 ms generation join and 0.43 ms
  completion. These timers exclude recursive transport. Defer native
  secondary creation and photon completion until higher multiplicities
  make that Python work material.
- Accepted Si histories ranged from 427 to 2,712 rows (median 1,453).
  Four contiguous groups of 16 would carry 22,627, 19,818, 27,073 and
  24,101 rows. The binding runs one serial lane, so there is no parallel
  flight queue to rebalance today. Peak batch claims stayed 25,277,422 B
  on four cores. Defer dynamic assignment until a parallel producer
  shows idle workers. #1795 establishes RNG shard addressing only. Full
  producer replay, retry idempotence and ordered assembly remain unproven.

### Reproduction and evidence boundaries

Linux x86-64 7.0.0-48-generic, i7-13620H, Python 3.13.18, NumPy 2.5.5,
Numba 0.68.1, rustc 1.93.1, maturin 1.16.0. Production code and bundled
catalog pinned to PR #2152 at `767f07f08c76f52d8188b18d890817d2eed57164`,
catalog tree `545a68cb44543f16dc95aaeb0d055620ae4ca4f3`.
Release ABI3 wheel SHA-256
`3c1d8eaf34f42cdb1c9244459c764c8b0a88970b0f728c403ac9849a7cdfc1f5`.
The compressed JSON includes table digest maps, affinity, first calls,
all warm pairs, process CPU ns, cumulative process peak RSS in KiB,
phase seconds, array hashes, launch profiles and reservation snapshots.
The baseline omits the original hostname and full case dump. The node
log records round, streaming flag, elapsed ns and checksum. Round zero
warms both arms.

Use the 300 keV Si case above (seed 1469) with 24 or 192 geometric
bins, or eight primaries and a 1 keV secondary threshold for the cascade.
The layered case uses 16 primaries at 100 keV, seed 1432, a 1 µm MoS₂
film on 10 µm Si at 30°, C1 = 0, C2 = 0.05, straggling off, prepared
moments, 24 bins from 2 to 95 keV. All use CXR off. Start at the root
of the checkout containing this report, with reference tables, cached
Cargo dependencies and maturin 1.16.0 on PATH. The measured revision
predates the probes and the rebase of #2152. The commands copy only the
three probe files into a fresh worktree at that revision and unpack the
wheel in its dedicated environment. The measurements used a local timing lock.

```bash
set -eo pipefail
pin=767f07f08c76f52d8188b18d890817d2eed57164
git cat-file -e "$pin^{commit}" 2>/dev/null || git fetch origin "$pin"
probes=$(git rev-parse HEAD)
git worktree add --detach .worktrees/replay-2153 "$pin"
cd .worktrees/replay-2153
CODE_SHA=$(git rev-parse HEAD)
export CODE_SHA
test "$CODE_SHA" = "$pin"
test "$(git rev-parse HEAD:src/pyrite/data/catalog)" = 545a68cb44543f16dc95aaeb0d055620ae4ca4f3
q=.github/qualification
git archive "$probes" "$q/ferrite_electron_copy.py" "$q/ferrite_electron_cpu.py" \
  "$q/ferrite_electron_nodes.rs" | tar -x
mkdir -p scratch
pixi run --locked maturin build --release --locked --offline -j 3 \
  -m native/ferrite/Cargo.toml -i python --out scratch
site=$(pixi run --locked python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
pixi run --locked python -m zipfile -e scratch/pyrite_ferrite-*.whl "$site"
export PYRITE_MC_BACKEND=cpu PYRITE_MATH=reproducible PYRITE_FP64=1
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
for mode in accounted attribution; do
  taskset -c 2 pixi run --locked python "$q/ferrite_electron_copy.py" mixed \
    "scratch/$mode.json" --mode "$mode" --repeats 7
done
for fixture in mixed sizing wide layered exact cascade preset memo layered-memo; do
  n=5
  case "$fixture" in cascade|preset|memo|layered-memo) n=7 ;; esac
  taskset -c 2 pixi run --locked python "$q/ferrite_electron_cpu.py" \
    "$fixture" "scratch/$fixture.json" --repeats "$n"
done
taskset -c 2 pixi run --locked python "$q/ferrite_electron_cpu.py" wide scratch/wide-repeat.json --repeats 7
for fixture in mixed wide; do
  NUMBA_NUM_THREADS=4 taskset -c 0,2,8,10 pixi run --locked python \
    "$q/ferrite_electron_cpu.py" "$fixture" "scratch/$fixture-4.json"
done
deps=native/ferrite/target/release/deps
lib=$(find "$deps" -name 'libferrite_transport-*.rlib')
rustc --edition=2024 -O -D warnings -L dependency="$deps" --extern "ferrite_transport=$lib" \
  "$q/ferrite_electron_nodes.rs" -o scratch/nodes
taskset -c 2 scratch/nodes
PYRITE_TEST_FERRITE_FLIGHT_SITE="$site" taskset -c 2 pixi run --locked test --slow \
  tests/montecarlo/transport/test_ferrite_flight_oracle.py --durations=0
```

The probe checks dispatch separately from shuffled timing (seed 2153,
baseline 1858). It observes the native mixed batch and allocation callback,
and either Numba tiles or the native accumulator. All arm score hashes
matched within each fixture, including replay. Diagnostic segment arrays
matched exactly, including event order and cascade lineage. Cascade
energy residual passed the existing relative 1e−9 gate. All 18 installed
flight-oracle tests passed, including independent counter checks,
straggling on/off, replay, compounds, SR and Mott. Counter evidence is
from the oracle, since production batches do not export counters.

Each measured CPU batch reservation closed with zero claims and zero
reserved bytes. Ordinary CPU timings use the
unreserved caller. The diagnostic scoped the token to the batch driver
and tracked retained columns through their last reader. Cascade assembly
can release them before scoring. A token around the entire CPU transport
was refused by the hard-photon completion scratch guard. No pipeline
memory bound follows from the batch measurements.

### Case-local configuration reuse

`run_case` and `run_case_directions` read the user TOML
store on first use and reuse that snapshot until return or failure. A new
case sees file changes. Explicit and environment overrides remain live.
Direct calls to separate transport and scoring phases have no shared
scope. No default engine or numerical policy changed.

The same 26,380-byte store and cap-four fixtures above gave these warm
whole-case medians. Each pair used the same engine and seed. The control
kept the scope but replaced `console.config.cache` with the identity
function. Seven pairs per engine ran on CPU 2 with one thread, shuffling
the two arms within each pair (seed 2153). Savings are the median and
range of the seven within-pair differences.

| Case | Engine | Control (ms) | Reuse (ms) | Paired saving (ms) |
| --- | --- | ---: | ---: | ---: |
| Si | NN | 246.98 | 224.89 | 21.03 [15.22, 23.93] |
| Si | FN | 213.95 | 194.98 | 20.11 [−7.01, 24.03] |
| MoS₂/Si | NN | 92.39 | 39.33 | 52.87 [50.40, 54.34] |
| MoS₂/Si | FN | 90.35 | 37.82 | 52.30 [52.09, 53.95] |

Each candidate read the store once. All score fingerprints matched.
Separate diagnostics matched segment fingerprints for 93,619 and 4,289
rows, confirmed 18 and six native launches respectively and closed every
reservation. The measured savings depend on store size and lookup count.
Missing and empty stores were tested for correctness only.

### CUDA feeder comparison

**Retain dense Numba.** In [#2030](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2030),
six Numba producers took 1.970 s against 2.786 s for Ferrite and 1.835 s
for resident CUDA. Ferrite launch scratch reached 5.02 GB in the first
warm rotation against 3.51 GB of Numba host batch scratch. To test whether
smaller launches helped, job 25497 repeated the single-scattering HOPG
CXR control at two widths. Each rotation ran 24 cases of 20,000 histories
(seeds 272–295) with six producers per feeder, prefetch depth eight,
1,536 MiB per task and 2,048 MiB for scoring.

[Seven warm rotations per width](ferrite_electron_cuda.json) after warm-up.
Times are whole-run medians in seconds. Savings are the range of Numba
minus Ferrite within rotations. Scratch is the median peak logical claim
for Ferrite launches in decimal GB.

| History cap | Numba (s) | Accounted Ferrite (s) | Resident CUDA (s) | Paired savings (s) | Scratch (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 8.693 | 7.518 | 6.262 | 0.140–2.391 | 5.02 |
| 4,096 | 9.332 | 6.633 | 6.350 | 1.104–6.328 | 1.62 |

Ferrite won all 14 feeder pairs. Resident CUDA remained fastest and took
over three times its #2030 time. The widths ran in separate blocks and
the feeder ranking already reversed at default width. Repeat under
machine conditions comparable to #2030 before switching feeders or
attributing a time saving to the cap.

At both widths the feeders matched all 10,519,607 rows, ordered payload
digests and spectrum digests. Both passed the frozen precision gates
against resident CUDA despite different resident digests. Each feeder
passed 24 held-reader checks and closed its warm reservations. Both
stopped after seed 272 on request, drained after post-score failure and
injected OOM, and matched clean results on explicit eight-case replay.
The thread path aborts on OOM. It provides no automatic retry.

Host traces showed every subsequent producer finishing before the
preceding score returned. Nsight injection conflicted with the allocator
guard. Job 25514 used CUDA events instead. Summed uploads for Numba and
Ferrite took 162 and 140 ms at default width, 214 and 139 ms at 4,096.
Uploads and scoring ran in order on one stream. These single diagnostic
passes cannot establish copy-engine utilization.

### Mixed Si release diagnostic

The six-worker path requires CXR and excludes mixed transport. Job 25520
used separate per-electron CPU transport, deferred photon completion and
FP64 CUDA scoring on the 300 keV Si case (CXR off, seed 1469, cap four).
After warm-up, both producers ran with timing disabled and
matched all 93,619 rows and score fingerprints. Ferrite made 18 native
launches. Peak claims under the same 1,536 MiB transport token were
29,902,043 B for Numba and 25,334,318 B for Ferrite. Both reached zero
before cycle collection.

Job 25497 failed its final mixed diagnostic because buffers were created
outside the reservation. Job 25514 corrected the scope but retained host
claims after synchronization. Jobs 25517–25519 still retained 18,359,962 B
of Numba claims. The successful run changed warm-up and timing together.

Jobs 25523 (RTX 5080) and 25525 (T400) separated the two variables on
the same deployment, wheel, catalog, case and transport token. Each cell
started a fresh process on each GPU. Both GPUs gave the same results.
The development node had 12 physical CPUs and 16 GiB of host memory.
Job 25524 could not admit a chunk because the conservative policy reserved
the full 2 GiB device. Subsequent diagnostics selected the same balanced
policy as the RTX 5080. These are release checks only.

| Process warm-up | Timing off | Timing on |
| --- | ---: | ---: |
| None | 18,359,962 B | 18,359,962 B |
| One unreserved case | 0 B | 0 B |

Values are Numba transport claims after synchronization and dropping the
last explicit reader. Collection did not release either cold claim.
On both GPUs, the cold runs stopped at the Numba assertion before testing
Ferrite.
Both warmed processes on each GPU released Ferrite claims before
collection. Both producers matched all 93,619 rows and score fingerprints
with timing on and off.

Job 25526 repeated the timed cold control. During characteristic scoring,
the device gather in `_select_cutoff_rows` initialized `cupyx.optimizing`,
which imported Optuna. Its optional Redis import failed. The deferred
`ModuleNotFoundError` kept a traceback whose frame chain reached
`_spectrum_case_impl` and the host segment dictionary. This live reference
explains why collection and a device fence could not retire the claims.

In two separate fresh processes, importing just `cupyx` or just `optuna`
before transport sufficed. Neither process ran a warm-up case. Both
producers returned to zero before collection and matched all 93,619 rows
and score fingerprints. A timed CPU control also reproduced the same
retention when the first Optuna import ran inside segment staging and
released everything when it ran before transport.

For this environment, initialize `cupyx` before acquiring the first host
payload. Keep last-reader accounting intact. This diagnosis covers the
separate mixed diagnostic on the T400. The RTX 5080 reproduced the
retained byte count in job 25523 without tracing the import. Production
backend startup and optional dependencies remain unchanged.

### Remote provenance

[Job record and archive locations](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2153).
Deployment `72d0573bc7cf78cdca8dc42113afd64965dfdde7`, bundled catalog,
one RTX 5080, 12 physical CPUs, 32 GiB, one thread per numerical library.
Portable wheel SHA-256
`2a9787fb62492682cf03e7186e977c47cfe7738f827b5248933484831d7c979a`.
The archived job scripts use the #2030 pilot and reducer. Job 25497 ran
`ferrite_feeder.py benchmark --out "$dest"` and
`follow.py "$dest/faults.json" faults` first with
`PYRITE_MC_ELECTRON_BATCH_MAX` unset, then with 4096. Use the corresponding
archived `follow.py` for `timeline` (25514) and `mixed` (25520).
The linked JSON extracts warm samples in execution order within each
rotation, stream intervals summed per feeder, precision checks and mixed
ledgers. The remote timings have no per-arm core-second or RSS breakdown.


## HOPG CPU worker admission

The [#1858 follow-up](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1858)
used the admitted 30 keV HOPG point-beam fixture at seed 0, with 20,000 and
40,000 histories, fixed grids and FP64 CPU transport. The worker used its
existing 1,536 MiB task token and prepared model tables. The coordinator
read the host payload directly. Pinned Python source was `6eeac997c1f4`,
with an uninstrumented Ferrite wheel from `6a9a25ce9`. Byte values in the
table are logical ledger measurements in decimal MB.

| Histories | Default Ferrite second launch claim, requested / available (MB) | Peak claimed with 4,096 cap, Numba / copied Ferrite (MB) | Payload (MB) | Claims live at reader with cap (MB) |
| --- | ---: | ---: | ---: | ---: |
| 20,000 | 1,828.4 / 1,051.4 | 389.6 / 1,063.6 | 78.6 | 70.5 |
| 40,000 | 2,048.0 / 990.4 | 507.6 / 1,200.4 | 156.6 | 156.5 |

In Slurm job 21843, Numba admitted both populations with default batching.
The Ferrite copy-compatible path refused the second launch on both
populations when capacity reached 187 rows per history. Requested claims
included the native copies while dense scratch and prior output were live.
Job 21844 set `PYRITE_MC_ELECTRON_BATCH_MAX=4096` at process startup for
both arms. Both completed, including a capacity replay, and matched
bitwise payload digests at each population. Claims retired to zero after
the coordinator dropped its last reader reference in both successful arms
and after both default-batching Ferrite refusals.

## Direct column delivery on CPU

Job 21846 pinned `f24fa0b13fc4` on a dedicated four-core CPU allocation.
The direct arm kept the native compact columns through replay, adopted a
lone successful batch and joined multiple successful batches in history
order. It skipped the dense output scratch and the scatter/gather pass.
All arms used the same installed wheel, FP64 transport, tables, grids and
seed. Scores were bitwise identical across tested arms and batch settings.
There were eight interleaved warm Si samples and three layered samples per
arm. Times are whole-case median [minimum, maximum].

| Fixture and launch | Numba | Copied Ferrite | Direct Ferrite |
| --- | ---: | ---: | ---: |
| 300 keV Si, small | 185.28 [185.01, 187.13] ms | 175.54 [174.09, 178.36] ms | 160.89 [159.94, 309.22] ms |
| 300 keV Si, large | 221.81 [219.18, 222.35] ms | 202.81 [202.03, 205.34] ms | 195.89 [194.33, 197.22] ms |
| 300 keV Si, replay | 185.95 [185.07, 187.07] ms | 175.22 [174.57, 175.95] ms | 160.77 [160.60, 164.08] ms |
| 100 keV layered MoS₂/Si, large | 20.665 [20.589, 20.694] s | 20.691 [20.641, 20.702] s | 20.697 [20.623, 20.707] s |

Si emitted 166,050 rows in each arm. Compared with copied Ferrite, the direct
arm won seven of eight paired small samples and all eight pairs for both
large and replay. Separate-process peak RSS for copied and direct arms
was 497,656 and 497,068 KiB for the large launch, and 507,388 and 504,868 KiB
for replay. Layered whole-case ranges overlapped. The measured direct arm
used the unreserved CPU entry. The task-reserved route uses separately
charged owning NumPy columns for the final reader.

## Accounted column delivery

Job 21847 pinned `45711d66a61b` and exercised the real CPU worker under the
1,536 MiB token. The binding reserved native scratch separately and filled
NumPy-owned columns sized to the emitted rows. The worker dropped rejected
prefixes before replay and charged joined arrays while their inputs were
still live.

| Histories | Default peak claim, Numba / accounted Ferrite (MB) | 4,096 cap peak claim, copied / accounted Ferrite (MB) | Accounted claims live at reader (MB) |
| --- | ---: | ---: | ---: |
| 20,000 | 1,023.2 / 879.6 | 897.0 / 331.7 | 68.0 |
| 40,000 | 1,157.0 / 955.6 | 1,022.1 / 402.9 | 135.5 |

The accounted path completed both default launch sequences after the copied
path refused them. At the matched 4,096 cap, it reduced peak logical claims
by 565.3 MB and 619.2 MB. Payload digests matched Numba at both sizes with
both launch settings. All surviving column claims retired after the last
coordinator reference. These measurements end at the CPU receiver.

On the same pin, eight warm interleaved Si samples per tuning gave the
following whole-case medians and ranges in ms. The accounted arm won all
eight paired samples at each launch size. Scores and row counts matched
bitwise across the three arms and all launch settings.

| Si launch | Numba | Copied Ferrite | Accounted Ferrite |
| --- | ---: | ---: | ---: |
| Small | 189.07 [188.39, 191.19] | 178.71 [177.94, 179.76] | 163.83 [163.41, 164.99] |
| Large | 224.40 [223.39, 225.98] | 210.17 [209.40, 212.43] | 194.71 [193.17, 195.99] |
| Replay | 189.28 [188.80, 191.81] | 178.92 [177.92, 180.07] | 164.97 [163.81, 165.84] |

## Compatibility launch attribution

Job 21838 pinned `6eeac997c1f4` with four physical CPUs. The whole-case
comparison used the ordinary binding for three interleaved warm pairs.
Separate warmed diagnostic passes used the optional native timings and the
real temporary-launch reservation. The Si control used 64 primaries at
300 keV, seed 1469, fixed FP64 grids and 166,050 scored rows in both arms.
Small and replay capped launches at four histories. Large capped launches
at 64. The initial row capacity was 512 per history, except for the replay
setting, which began at one. [Qualification probe](ferrite_electron_copy.py)

| Si launch | Numba whole case (ms), median [min, max] | Copied Ferrite whole case (ms), median [min, max] | Profiled transport (ms) | Launches |
| --- | ---: | ---: | ---: | ---: |
| Small | 198.84 [198.74, 203.08] | 187.62 [187.45, 187.80] | 87.99 | 18 |
| Large | 238.63 [238.51, 238.78] | 222.21 [220.75, 222.69] | 114.08 | 2 |
| Replay | 199.64 [199.14, 200.62] | 188.68 [188.48, 188.74] | 81.13 | 18 |

Stage totals below are ms summed over launches, including rejected prefixes.
The remaining transport time covers the surrounding Python driver, replay
state, compaction and retained output assembly.

| Si launch | Descriptors | Table snapshot | Native flight | Row conversion | Python copy-back | Reservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 0.362 | 0.503 | 39.899 | 2.071 | 5.945 | 2.792 |
| Large | 0.048 | 0.073 | 73.880 | 4.504 | 6.736 | 0.452 |
| Replay | 0.324 | 0.435 | 38.084 | 1.777 | 5.647 | 2.565 |

Each Si launch copied approximately 0.94 MB of table arrays. At the largest
observed launch the native row capacity was 92.1 MB and packed columns
occupied 23.8 MB. The copy-back payload was 22.4 MB and the temporary
request was 228.6 MB. Descriptors and snapshots consumed 0.1–1.0% of
profiled Si transport time. Row conversion and scatter consumed 9.1–9.9%.

The 100 keV layered MoS₂/Si fixture used 16 primaries, seed 1432 and fixed
grids in the same job. All tunings produced 5,063 rows and bitwise matched
scores. These values are warm whole cases, with transport medians reported
separately in ms.

| Layered launch | Numba whole case (s), median [min, max] | Copied Ferrite whole case (s), median [min, max] | Transport (ms), Numba / copied Ferrite |
| --- | ---: | ---: | ---: |
| Small | 21.931 [21.916, 21.954] | 22.073 [22.037, 22.096] | 31.22 / 31.20 |
| Large | 21.941 [21.929, 21.963] | 22.099 [22.083, 22.129] | 30.94 / 30.22 |
| Replay | 22.036 [21.986, 22.074] | 22.148 [22.111, 22.159] | 31.15 / 30.49 |

The separate layered diagnostic passes also matched the headline scores
bitwise. Stage times are summed across launches in ms.

| Layered launch | Launches | Profiled transport | Descriptors | Table snapshot | Native flight | Row conversion | Python copy-back | Reservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 6 | 60.196 | 0.138 | 0.331 | 1.657 | 0.125 | 0.394 | 0.993 |
| Large | 2 | 35.540 | 0.058 | 0.137 | 2.114 | 0.118 | 0.393 | 0.432 |
| Replay | 6 | 31.153 | 0.133 | 0.342 | 1.656 | 0.121 | 0.364 | 0.986 |

The layered launch copied approximately 2.79 MB of table arrays. Its
largest temporary request was 15.7 MB. Native row capacity peaked at
4.02 MB and packed columns at 0.73 MB. Layered preparation
occupied 0.55–1.53% of profiled transport time. Row conversion and scatter
occupied 0.86–1.56%. Across both CPU fixtures, descriptors and snapshots
together occupied at most 0.87 ms per case. The bounded benefit and small
table payload give a no-go for the prepared model handle on these fixtures.
The Si copy cost and HOPG worker admission measurements justified the
separate output ownership experiment.
