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
pairs and include Python cascade orchestration.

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
Every row field was bitwise equal to compiled Numba.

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

## Open qualification

The copied arm is ready for local correctness comparisons at the host-pass
boundary. The prepared immutable model handle and delivery of owned columns
through the scorer are follow-up work. Compare fixed and dynamic assignment
only if matched runs show history imbalance. The joined CUDA tests still need
to verify retirement through upload and scoring, cancellation and scorer
failure, queue pressure, and OOM retry. Remote runs must establish warm
time-to-precision, core-seconds, memory and device timeline attribution
against the existing feeder and resident CUDA controls. The CPU timings do not establish production readiness on CUDA.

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
