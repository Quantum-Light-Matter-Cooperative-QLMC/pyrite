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

## Open qualification

The copied arm is ready for local correctness comparisons at the host-pass
boundary. The prepared immutable model handle and delivery of owned columns
through the scorer are follow-up work. Compare fixed and dynamic assignment
only if matched runs show history imbalance. The joined CUDA tests still need
to verify retirement through upload and scoring, cancellation and scorer
failure, queue pressure, and OOM retry. Remote runs must establish warm
time-to-precision, core-seconds, memory and device timeline attribution
against the existing feeder and resident CUDA controls. The CPU fixtures
provide no timing or production go/no-go result.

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
