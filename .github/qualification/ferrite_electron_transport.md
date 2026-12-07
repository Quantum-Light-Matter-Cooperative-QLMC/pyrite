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
