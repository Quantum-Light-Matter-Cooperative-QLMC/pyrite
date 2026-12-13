# Tungsten primary-electron transport toward a 15° cone

This diagnostic follows [issue #1040](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1040).
The historical transported ratio was 1.36–1.70 at 30 MeV in a cone centered
15° from the beam. The fixed-state source comparison in
[#1039](../radiation-physics/fixed-w-forward-bremsstrahlung.md)
shows that the ratio depends strongly on electron direction relative to that
cone. The original transported tracks are unavailable. Attribution requires
new transport populations and source replay.

## Frozen setup

The [#821 geometry](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/821)
is a 100 µm slab of amorphous tungsten (19.3 g/cm³, atomic weight 183.84 g/mol)
with a 10 × 10 mm footprint and vacuum outside. Pencil beams of 3, 30 and
100 MeV enter at the center of the entrance face along +z. The capture
coordinate has zero depth at that face. Transport ends at the first slab exit
or the 10 keV tracking cutoff. The two historical detector axes are +z and 15°
toward +x, with 1° half-angles.

The principal arms retain radiative energy loss. PyRITE uses ELSEPA with
Kawrakow atomic-electron deflection, SBETHE collision stopping, and coupled
BremsLib soft/hard stopping with a 1 keV separator. Straggling and secondary
transport are disabled. The capture calls the transport core and disables
hard-photon direction completion. It reads the energy debit already applied by
the core. Geant4 uses eIoni and eBrem, with fluctuations and relaxation disabled.
The nominal 1 m electron production range excludes transported delta rays.
The 1 nm gamma production range is converted by Geant4, subject to the 1 keV
table floor. The capture runs before any legacy or spectral tally and kills all
secondaries at stacking. It retains only the debit on the electron's energy
record. The radiation-off runs are separate controls.

The first Geant4 arm uses DPWA single scattering with the 2BS bremsstrahlung
angular generator. A separate DPWA arm retains Modified Tsai for comparison
with the historical transported results. Seltzer–Berger supplies the photon
energy in both arms. Goudsmit–Saunderson and
WentzelVI have separate arms. The DPWA recoil control restores the incoming
electron direction after eBrem while retaining the sampled energy loss. In the
single-scattering setup there is no simultaneous condensed-history angular
update to undo. PyRITE leaves its primary direction unchanged at a hard
radiative debit. The Geant4 mixed-arm angle across an eBrem step can include
multiple scattering.

Geant4's DPWA tables use screened free-atom Dirac–Fock densities and a
finite Fermi nuclear charge distribution, with exchange and
correlation-polarization terms. The implementation interpolates log DCS
bicubically in the angular coordinate $\mu=(1-\cos\theta)/2$ and log
kinetic energy, and uses the scattering-power correction for angular
deflection from subthreshold ionization. The single-scattering angle sampler
loads a separate alias and inverse-CDF table for each energy knot. It
randomly selects one of the two bracketing tables with weights linear in
log kinetic energy. The EM bins-per-decade control changes Geant4's derived
process tables and leaves the supplied DPWA DCS grid and angle sampler
unchanged. The Seltzer–Berger implementation forms the outgoing electron
direction by subtracting the sampled photon momentum from the incoming
electron momentum before normalization.
[DPWA table assumptions](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/include/G4eDPWAElasticDCS.hh),
[DPWA interpolation](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4eDPWAElasticDCS.cc),
[DPWA process correction](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4eDPWACoulombScatteringModel.cc),
[Seltzer–Berger recoil](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4SeltzerBergerModel.cc#L481-L512).

## Capture and reduction

Use the pinned deployment's `checks/w_transport_tails/pilot.sbatch` on the
remote CPU partition, with `G4_PREFIX` pointing to the Geant4 11.4.2 installation,
`PYRITE_CATALOG` set explicitly, and `OUTPUT` a new evidence directory. Its three
positional arguments are beam energy in MeV, incident count and seed. Build
and runtime logs record the source revision, effective Geant4 processes and
numerics, and the PyRITE table keys. The launcher writes a SHA-256 manifest
covering raw rows, reduced observables, logs and binary identity. Check the
runtime `G4BENCH_BREM_ANGULAR` line for the effective angular generator.

After gathering the reduced NPZs, run
`pixi run --locked python -m checks.w_transport_tails.summarize SUMMARY INPUTS...`
to check path-length closure and report per-primary standard errors and hit
counts. Zero hits give a one-sided 95% binomial upper bound on the probability
that a primary contributes to the cone. The bound is on hit probability.

Each little-endian binary64 row stores primary ID, path length (µm), midpoint
position (µm), incoming direction, kinetic energies at step start, immediately
before the end-of-step hard debit, immediately after that debit (keV),
outgoing direction and terminal code. Codes 4, 5, 6 and 7 denote entrance,
downstream, side and cutoff. Geant4 records the step path length and the
midpoint of its chord. PyRITE uses its segment midpoint and length. The
occupation treats the row as a point sample in depth and mean pre-debit energy,
with its incoming direction. Substep refinement must bound this approximation,
especially for condensed-history steps that can cross angular bins.

The compressed reduction stores sparse path length per primary and joint bin
in depth, fractional kinetic energy, beam polar angle and angle from the 15°
axis. Bin indices are C-order in that axis order. A missing primary–bin pair
contributes zero, so the incident count supplies the denominator for every bin
and covariance can be recovered from the same primary IDs. It also retains
terminal energy and polar angle, path length, net loss by midpoint depth and
angles across hard debits. The net-loss profile books terminal energy
deposited by each engine when it terminates a track. Keep that convention
visible when comparing cutoff-dominated depth bins.

The first pass changes Geant4 eIoni step controls and EM table density
independently and changes PyRITE's fractional-loss substep cap. It is a pilot
to size the tail measurement and expose capture failures. Convergence and
rare-bin uncertainties require a larger run and a predefined acceptance
margin. The narrower-scoped [MeV transport evidence](mev-full-track-transport.md)
covers a different Geant4 arm and retains its existing ledger scope.

## Modified Tsai pilot results

Jobs 17934, 17933 and 17935 ran 64, 128 and 64 histories per arm at 3,
30 and 100 MeV, respectively, using source
`cf0eb04bb0bc896911e1c94d7841c1a59c744433` before the shared 2BS switch.
The raw files were verified against their SHA-256 manifests on the lab host.
The three summaries and their matching remote-file manifests are under
`checks/w_transport_tails/reference/`. Archives and primary-level NPZ
files larger than 1 MB are kept outside the repository in
`~/dev/pyrite-benches/1040-w-transport-tails/`; their SHA-256 digests are pinned in
`checks/w_transport_tails/reference/local-evidence.sha256`.

| Beam energy | DPWA primaries in cone | PyRITE SS primaries in cone | DPWA length per primary (µm) | PyRITE SS length per primary (µm) |
| --- | ---: | ---: | ---: | ---: |
| 3 MeV | 11/64 | 16/64 | 0.0882 ± 0.0335 | 0.1468 ± 0.0555 |
| 30 MeV | 0/128 | 0/128 | 0 observed | 0 observed |
| 100 MeV | 0/64 | 0/64 | 0 observed | 0 observed |

The lengths are for electron directions within 1° of the 15° axis, with
one primary standard error including the zero contributions. At 30 and
100 MeV the zero-hit bounds on primary hit probability are 2.31% and 4.57%
per arm. These bounds leave the conditional length in a hit and the spectrum
from electrons outside the cone unresolved.

At 30 MeV, all 128 primaries in each single-scattering arm exited through the
downstream face. The median exit angle was 4.98° in DPWA and 4.75° in PyRITE.
Mean path lengths were 100.424 ± 0.089 µm and 100.323 ± 0.054 µm. DPWA
recorded 41 hard energy debits and a maximum recoil of 1.85°. Its recoil
control recorded 39 debits with zero direction change across them. PyRITE
recorded 42 debits with zero change. The controls establish that the recoil
switch acts on individual steps. The samples leave its effect on the narrow
tail unresolved.

At all three energies, the same-seed step refinement produced identical
reduced arrays within each single-scattering engine. For these trajectories
the selected refinement left the sampled transport and reduction unchanged.
Increasing Geant4's EM table density from 7 to 28 bins per decade changed the
sampled mean path length by +33.98 µm at 3 MeV, −0.04384 µm at 30 MeV and
+0.000142 µm at 100 MeV. These are pilot deltas. The change in the 3 MeV
sample needs a separate precision and refinement check.

GS and WentzelVI recorded 0 and 1 of 64 primaries inside the 1° cone at
3 MeV. Their occupation uses the incoming direction over the whole step, so
the condensed-history angular estimators need their own step refinement.
Within 5° of the 15° axis at 30 MeV, only one primary per single-scattering
engine contributed length in the pilot.

The historical pilot records depth profiles, terminal distributions and
draw-by-draw occupation reductions. Its electron direction data are too
sparse for a transport contribution to the historical photon excess. The
next measurement needs independent larger shards and a demonstrated bound on
steps and interpolation before applying the shared source kernels to the two
populations.

## 2BS and Modified Tsai controls

Jobs 17937, 17936 and 17938 ran 128, 512 and 128 histories per arm,
respectively, from `f0059d2c894863eeb7fbbcf518d6bc2d242bef03`.
The Geant4 runtime reported `eBremSB` in both single-scattering arms and
reported `AngularGen2BS` and `ModifiedTsai` for their respective generators.
The radiation-off process list omitted eBrem. GS used SafetyPlus, skin 3
and range factor 0.08. WentzelVI used the 0.15 rad separation between its
multiple- and single-scattering processes. See the
[mixed-elastic comparison](mixed-elastic-equivalence.md) for those arms'
scattering assumptions.

| Beam energy | DPWA 2BS cone hits | DPWA Modified Tsai cone hits | PyRITE SS cone hits |
| --- | ---: | ---: | ---: |
| 3 MeV | 17/128 | 16/128 | 24/128 |
| 30 MeV | 0/512 | 0/512 | 1/512 |
| 100 MeV | 0/128 | 0/128 | 0/128 |

At 3 MeV, mean occupation length in the 1° cone was
0.0585 ± 0.0216 µm per primary for 2BS, 0.0398 ± 0.0135 µm for Modified Tsai,
and 0.0591 ± 0.0155 µm for PyRITE SS. At 30 MeV the Geant4 zero-hit bound
tightened to 0.583% per arm. PyRITE's single hit contributed a mean of
0.000791 µm per incident primary, with a standard error of the same size.
At 100 MeV the zero-hit bound was 2.31%. The larger 30 MeV pilot still
leaves the narrow tail, numerical convergence, and transport attribution
unresolved.

The 30 MeV runs recorded maximum angular changes across hard debits of
33.1° for 2BS and 23.6° for Modified Tsai. Those maxima are single-step
diagnostics in different sampled populations. The DPWA recoil-off arm had
167 hard debits with zero angular change. PyRITE recorded 181 hard debits
with zero angular change. The archived summaries include both radiation-off
controls. The full raw rows for these pilots are retained on the lab host
and verified against the recorded checksums. The repository contains the
summaries, runtime audit and raw-file manifests.


## Independent shards and common-kernel replay

`checks/w_transport_tails/shard.sbatch ENERGY HISTORIES SEED_BASE ARM...`
runs an arm for each array task. Within a single submission, neighboring
tasks visit the arm list at the same seed before advancing to the next seed.
Each task writes the reduced occupation, compressed raw rows, a runtime log
and checksums. Decompression restores the original raw row stream byte for
byte. Seed sets for the transport comparison and numerical refinements are
disjoint.

Use `python -m checks.w_transport_tails.merge OUTPUT SHARD_NPZ...` under
the locked runtime to pool completed seeds for one arm. It keeps the primary
IDs globally distinct and retains per-cell sums, sums of squares and occupied
primary counts. Confirm the expected count with `--expected-shards`. A single
seed paired across numerical variants does not establish a matched primary
trajectory if the numerical change alters subsequent draws.

The common-kernel replay evaluates BremsLib, Seltzer–Berger with 2BS, and
Seltzer–Berger with Modified Tsai on the same rows within each primary.
Both detector cones use the actual direction of each electron, and both
populations use the same six photon bands and removal coefficients when the
escape control is enabled. The source result sets the removal path to zero.
The escape control multiplies the photon-energy integrand by common EPDL
survival at the distance along the cone axis. Distances from extreme ray
components bound the first exit distance for any ray in the cone, including
the case that a side face comes first. Scores at those distances accompany
the central-ray estimate. The envelope addresses the path approximation
at fixed quadrature and interpolation. The replay separately compares a
coarse and midpoint-refined table in electron energy, cone separation and
path distance. It raises quadrature order from 8 to 16 on the refined rung.
The output includes per-primary scores for paired kernel and numerical
contrasts. The shared escape control uses a common table on both arms.

## Held-out 30 MeV transport

Job 17967 completed with 32 independently seeded 256-primary shards per SS
arm. Each arm retained 8,192 incident primaries. The
`occupation-17967-*.npz` files (in `~/dev/pyrite-benches/1040-w-transport-tails/`) contain the per-primary joint occupation,
terminal values and depth-binned energy loss, with raw row digests and shard
offsets. The manifest checks for all 64 compressed raw shards passed.

| Observable | Geant4 DPWA with 2BS | PyRITE SS |
| --- | ---: | ---: |
| Downstream / entrance / side / cutoff | 8188 / 3 / 0 / 1 | 8188 / 1 / 0 / 3 |
| Exit polar angle, median / 90th / 99th percentile (deg) | 4.81 / 10.06 / 25.32 | 4.71 / 9.80 / 24.19 |
| Path length (µm per primary) | 100.789 ± 0.197 | 100.532 ± 0.062 |
| Net loss (keV per primary) | 951.8 ± 31.8 | 1035.9 ± 34.4 |
| Path within 1° of the 15° axis (µm per primary) | 0.00529 ± 0.00205 | 0.01187 ± 0.00481 |
| Primaries with positive 1° occupation | 11 | 16 |
| Path within 2° (µm per primary) | 0.03198 ± 0.00840 | 0.03289 ± 0.01062 |
| Path within 5° (µm per primary) | 0.3001 ± 0.0388 | 0.2496 ± 0.0349 |

The PyRITE-minus-DPWA difference in 1° occupation is
0.00658 ± 0.00525 µm per primary using seed-level contrasts. In the last
50 µm of depth, the lengths are 0.00331 ± 0.00144 µm in DPWA and
0.00813 ± 0.00369 µm in PyRITE. The part at electron energies at least
95% of the beam energy is 0.00339 ± 0.00174 µm and
0.01134 ± 0.00479 µm, respectively. The statistical summaries retain the
correlations across bins through the primary IDs. The observed differences
leave considerable uncertainty in the high-energy cone population.

At fixed physics, job 17968 used eight separate seeds and 1,024 primaries
per arm. Reducing the eIoni controls to 0.0125 and 2.5 µm, or the PyRITE
fractional-loss cap to 0.003125, gave identical path, loss and cone totals
per seed in each engine. The Geant4 EM table ladder at 7, 14, 28 and 56 bins
per decade recorded 2, 2, 1 and 0 positive 1° histories. The paired seed
difference in mean loss from 28 to 56 bins per decade was
−36 ± 102 keV per primary. This leaves an unresolved table effect in the
angular tail. The DPWA recoil-off minus baseline shift in 5° path length
was +0.222 ± 0.106 µm per primary, with only 1 versus 2 hits in 1°.
The quoted differences use one seed-level standard error across the
eight matched-seed blocks.

## Held-out 3 and 100 MeV occupation

Jobs 18028 and 18029 completed eight 128-primary shards per arm at each
energy. The archived `endpoint-occupation-18028-18029.tar.gz` (in
`~/dev/pyrite-benches/1040-w-transport-tails/`) contains
the primary-level occupation and individual arm summaries. All 96 compressed
raw-shard manifests verified on the lab host.

| 3 MeV arm | Downstream / 1024 | Positive 1° occupation | 1° path (µm per primary) |
| --- | ---: | ---: | ---: |
| DPWA with 2BS | 871 | 160 | 0.0720 ± 0.0080 |
| PyRITE SS | 889 | 174 | 0.0796 ± 0.0087 |
| GS | 906 | 7 | 0.1124 ± 0.0500 |
| GS step refinement | 898 | 11 | 0.1706 ± 0.0573 |
| WentzelVI | 878 | 8 | 0.0509 ± 0.0278 |
| PyRITE mixed | 892 | 71 | 0.0853 ± 0.0120 |

The GS occupation is concentrated in few long positive histories. Its
step refinement changed the mean 1° length by +0.0581 ± 0.0822 µm per
primary using seed-level contrasts. This remains unresolved for the
condensed-history prescatter estimator. At 100 MeV every arm had zero
positive 1° occupation. The one-sided 95% upper bound on hit probability
is 0.292% per arm. The SS arms each saw one positive history within 5°.
The upper bound on the 1° hit frequency leaves the path length conditional
on a hit unresolved.

## Common source and escape replay

Jobs 18025–18027 performed both numerical rungs on the 2BS DPWA and
PyRITE SS pilot histories. The `replay-pilot-18025-18027.tar.gz` archive
(in `~/dev/pyrite-benches/1040-w-transport-tails/`) contains per-primary scores for each source kernel, detector, photon band
and escape control. The companion JSON files report paired kernel
contrasts and contrasts between populations. Run
`python -m checks.w_transport_tails.replay_summary REPLAY_DIR OUTPUT.json`
on an extracted energy directory to regenerate a summary.

For the 15° detector at 30 MeV, the PyRITE/DPWA occupation-population
ratios under common SB-2BS escape were 1.79–2.98 across the six bands.
All six contrasts were within 1.73 combined primary SE in the 512-primary
pilot. On the same DPWA populations, the BremsLib/SB-2BS ratio was
0.697–1.096, with the highest band below unity. The 3 MeV common SB-2BS
population ratios were 0.818–0.905 and the 100 MeV ratios were 0.976–1.492.
These are pilot means on each captured population.

The refined table moved source-band means by at most 0.60% for BremsLib
and SB-2BS. Including shared EPDL survival raised the largest observed
coarse-to-fine shift to 9.33% at 3 MeV, 5.31% at 30 MeV and 5.44% at
100 MeV. The geometric shortest-to-longest escape envelope was at most
1.02% of a central-ray mean. The 100 MeV Modified Tsai source changed by
up to 123% between rungs in the off-axis tail, so its historical-control
replay remains unresolved. The shared escape calculation and the source-only
calculation are reported independently. The comparison uses these common
controls throughout.

## Held-out 30 MeV replay

All 64 shards of job 18134 completed. The scoring implementation used
the `b4a3902a82eae055838885ee91fbfddb718b0135` deployment and the refined
table from job 18025. The replay used the 8,192+8,192 tracks from job 17967.
The stored primary offsets, counts and uncompressed row hashes agree in
all shards between the occupation and replay records. The
`replay-heldout-18134-*.npz` files (in `~/dev/pyrite-benches/1040-w-transport-tails/`) keep the per-primary replay scores.

The table gives central-ray shared-EPDL escape ratios at 15°. The common
SB-2BS ratio changes the transport population alone. The next two columns
change the source kernel on fixed tracks. The joint ratio compares
BremsLib on PyRITE tracks to SB-2BS on DPWA tracks.

| Photon band (keV) | PyRITE/DPWA with SB-2BS | BremsLib/SB-2BS on DPWA | BremsLib/SB-2BS on PyRITE | Joint ratio |
| --- | ---: | ---: | ---: | ---: |
| 10–37.98 | 0.938 | 1.056 | 1.057 | 0.992 |
| 37.98–144.2 | 1.058 | 1.063 | 1.058 | 1.119 |
| 144.2–547.7 | 1.080 | 1.056 | 1.051 | 1.136 |
| 547.7–2080 | 1.084 | 1.023 | 1.021 | 1.107 |
| 2080–7900 | 1.091 | 0.943 | 0.952 | 1.038 |
| 7900–30,000 | 1.118 | 0.847 | 0.886 | 0.990 |

Every common SB-2BS population contrast was within 0.56 seed-level standard
errors. Every joint contrast was within 0.70. A single primary contributed
as much as 10.7% of an SB-2BS band sum. The effective primary counts
$(\sum w)^2/\sum w^2$ were 38–46 on PyRITE tracks and 67–108 on DPWA tracks
despite 8,192 incident primaries in each population. In the historical
144–548 keV band, the joint contrast was
$(1.02 \pm 1.46)\times10^{-6}$ photons per incident primary. The broad
pilot population ratios contracted in the held-out sample. These data
leave the historical Modified Tsai discrepancy and the size of any native
transport contribution unresolved. The central-ray escape estimator uses
one common removal model, and the numerical ladder for transport remains
limited by the rare cone population.

## Numerical convergence in the 30 MeV tail

The numerical target is a change smaller than 20% of the independent
job 17967 DPWA mean for each of four projections. These are the 1°, 2°
and 5° cones about the 15° axis, and the 1° cone restricted to depths
50–100 µm and kinetic energy at least 95% of the beam energy. The four
absolute margins are 0.001058, 0.006396, 0.06001 and 0.0003748 µm per
primary. They set the resolution of this study.

Each Geant4 capture primary starts from a reproducible RNG key derived
from the seed block and event index. The main ladder compares 7, 28, 56,
112 and 224 EM bins per decade at fixed DPWA and 2BS. Changing draws
within a primary leaves the next event's initial stream fixed. Job 18354
reproduced all 9,500,280 raw bytes of the first 16 histories when the same
capture was extended to 24 histories. Confidence
intervals use paired differences over independent seed-block means, with
a Bonferroni adjustment across the reported increments and projections.
A nondegenerate interval needs at least 12 changing blocks for the
margin decision. Identical samples receive a separate result and a
zero-discordance bound on changes to hit membership. The EM bins control
the Geant4 process tables. The DPWA differential and angular sampling
tables remain pinned to their supplied data.

Job 18294 tested the midpoint reduction on the saved, lossless job 17967
SS tracks. A positive single-scattering segment's depth fraction above
50 µm follows from its straight chord. The pre-debit kinetic energies
bound its continuous energy within the step. A segment entirely above
the threshold contributes its full qualifying depth fraction. For a
segment that crosses the energy threshold, the lower contribution is
zero and the upper contribution is the full qualifying depth fraction.
The resulting intervals bound the joint projection on these sampled
tracks at their recorded steps.

| Arm | Midpoint (µm per primary) | Endpoint bracket (µm per primary) | Midpoint shift |
| --- | ---: | ---: | ---: |
| DPWA with 2BS | 0.001874176 | 0.001875351–0.001875351 | +0.063% |
| PyRITE SS | 0.007625080 | 0.007625576–0.007625576 | +0.0065% |

No selected segment straddled the energy threshold while contributing
an ambiguous depth fraction, so the bracket endpoints coincide. Only one
DPWA primary and two PyRITE primaries changed when splitting their depth
steps. These bounds are for the sampled joint occupation tally. The
underlying transport integration and process tables are tested separately.

### Geant4 EM table density

Jobs 18375, 18289 and 18678 ran 80 matched blocks of 384 primaries
at each density. The per-primary projected lengths and all intervals are
in `numeric-em-ladder.npz` and `numeric-em-ladder.json`. The late,
high-energy column applies both restrictions within the same 1° cone.

| EM bins per decade | 1° hits / 30,720 | 1° path (µm per primary) | Late, high-energy 1° hits | Late, high-energy 1° path (µm per primary) |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 46 | 0.008758 | 29 | 0.007121 |
| 28 | 47 | 0.006031 | 18 | 0.003573 |
| 56 | 46 | 0.006217 | 17 | 0.003709 |
| 112 | 47 | 0.006310 | 16 | 0.003441 |
| 224 | 45 | 0.006308 | 16 | 0.003441 |
| 448 | 45 | 0.006308 | 16 | 0.003441 |

The 112→224 and 224→448 simultaneous intervals fit inside all four
predeclared margins. For total 1° length, the 112→224 interval was
[−6.05, +2.86] × 10⁻⁶ µm per primary and the 224→448 interval was
[−1.49, +4.66] × 10⁻¹¹ µm per primary. For the joint projection those
intervals were [−3.72, +1.13] × 10⁻⁹ and [−4.50, +8.98] × 10⁻¹²
µm per primary. The 7→28 intervals extended beyond all four margins.
These measurements support 112 bins per decade for the measured
30 MeV DPWA projections at this tolerance. They leave the 7-bin
baseline unqualified at that tolerance.

The coarse increments gave wider intervals for the joint projection.
One primary (seed 1048168, event 26) accounts for essentially all the
sum of squared paired changes in late, high-energy 1° length from 56
to 112 bins. Job 18915 (`numeric-event-18915.tar.gz` in
`~/dev/pyrite-benches/1040-w-transport-tails/`) reproduced the same event's 8.25075 µm at 56
bins and zero at 112, 224 and 448. Its one radiative debit near 23.09 µm
depth changed from 56.2 keV to about 1,799 keV. The finer trajectories
still reach the angular cone, at energies below the threshold for the
joint projection. This selected trace identifies an energy-selection
mechanism in that event. The ensemble intervals above use every
primary and seed.

### Transport step controls

At 112 EM bins per decade, DPWA held the 30 MeV transport physics fixed and
changed its eIoni step-function settings from the nominal
`(0.2, 1000 µm)` to `(0.00001, 0.02 µm)` and
`(0.000005, 0.01 µm)`. The settings are the range fraction and final range
in Geant4's step function. In the first 64-primary pilot block (job 18290)
the three captures contained 317,328, 317,446 and 323,048 rows,
demonstrating that the stronger settings did change the integration mesh.
The paired study used the 30,720 primary keys from the 112-bin table rung.

Both step increments fit inside all four margins. The widest bound over
the two increments for total 1° length was 4.92 × 10⁻¹² µm per primary,
and for the late, high-energy joint projection it was
4.15 × 10⁻¹⁶ µm per primary. No primary changed hit membership in any
projection in either increment. The corresponding one-sided 95% upper
bound on hit-discordance probability for one increment and projection is
0.00975% per primary.

The PyRITE SS pilot (job 18291) tightened the fractional-loss cap from
0.05 to 0.00001 and 0.000005. In its first 64-primary block, capture sizes
were 309,468, 311,033 and 330,895 rows. Job 18832 verified the first 16
nominal-cap histories from the same seed byte for byte against the
larger run when using the smaller batches and larger step budgets required
by the finer steps.

The PyRITE step comparison used 128 independent 256-primary blocks,
for 32,768 primaries per cap. The initial 32 blocks reused the job
17967 baseline, with their refined runs in job 18802. Job 19047 added
32 blocks and job 19155 added 64 more at all three caps. In the interim
sample of 16,384 primaries, the joint projection still had only 11
positive histories, below the planned support for an interval decision.
The final sample had 45 positive 1° histories and 23 in the joint
projection. The two comparisons had 16 and 19 changing seed blocks in
the joint projection.

| Projection | Largest absolute endpoint over both DPWA step intervals (µm per primary) | Largest absolute endpoint over both PyRITE step intervals (µm per primary) |
| --- | ---: | ---: |
| 1° | 4.92 × 10⁻¹² | 7.56 × 10⁻¹⁰ |
| 2° | 8.88 × 10⁻¹¹ | 1.48 × 10⁻⁹ |
| 5° | 6.92 × 10⁻¹⁰ | 1.85 × 10⁻⁶ |
| Late, high-energy 1° | 4.15 × 10⁻¹⁶ | 3.63 × 10⁻¹³ |

The active step comparisons fit inside all four margins in each engine.
PyRITE also had zero changes in hit membership, with a one-sided 95%
upper discordance probability of 0.00914% per primary per projection
and increment. The raw projected lengths and block intervals are stored
with the checked runtime and generator identifiers in
`checks/w_transport_tails/reference/`.

At 30 MeV the controlled single-scattering results bound the tested
step and Geant4 EM-table increments at the stated numerical tolerance.
The 7-bin Geant4 baseline remains outside this qualification. The spread
in cross-engine tail estimates and the historical spectral attribution
remain open.

## Endpoint beams and additional transport numerics

For 3 MeV, the four path-length margins are 20% of the independent DPWA
means from job 18028, in the same projections as at 30 MeV. They are
0.01440, 0.06184, 0.38936 and 0.001369 µm per primary. The 100 MeV
reference (job 18029) recorded zero hits in the 1° and 2° cones and one
hit in the 5° cone. For such samples, report the zero-hit and paired
hit-discordance bounds separately from any path-length interval. A zero
reference mean supplies no positive relative margin.

The PyRITE native energy test inserts one and then three log-spaced nodes
per production interval from 10 keV to 100 MeV. Each added node is a new
run of the same tungsten free-atom ELSEPA deck. The two refinements retain
the exact original panels, and the finest retains the intermediate
panels. All three use the same 606-point angular grid and default
transport step controls. The `pyrite-numeric-elsepa2` and
`pyrite-numeric-elsepa4` captures log the contributing table keys and
manifest digests. Job 19538 regenerated the 41 production energies in this
range with the refinement compiler and exactly reproduced the tabulated
total, first-transport and differential cross sections. A corresponding
Geant4 DPWA study needs independently generated finer DCS and matching
angle-sampler data.

The condensed-history step tests hold the Geant4 EM density at 112 bins
per decade, retain 2BS and all scattering settings within each model, and
vary its MSC range factor. GS and WentzelVI use distinct arms. The PyRITE
mixed ladder varies the maximum step length from 1 to 0.25, 0.0625 and
0.015625 µm with both mixed-hinge parameters and the energy-loss cap
held at 0.05. In the WentzelVI 30 MeV pilot the last two range factors
gave identical cone occupations. A complementary Geant4 ladder applies slab
geometric step caps of 4, 1 and 0.25 µm at the nominal range factor. Raw
row counts distinguish active refinement from a limit that leaves the
affected histories unchanged. The ladders measure the sensitivity of the
incoming-direction occupation estimator to the condensed-history step size.

### Pilot support

Each follow-up pilot used eight seed blocks of 64 primaries per arm.
Jobs 19364 and 19365 captured the endpoint single-scattering controls.
The original launcher lacked the 448-bin arm, so jobs 19525 and 19530
completed that arm on the same primary keys. At 3 MeV, DPWA recorded 80
hits in the 1° cone at each of 112, 224 and 448 EM bins per decade.
Both step ladders preserved hit membership in all four 3 MeV projections.
At 100 MeV, all DPWA pilot rungs recorded zero hits in all four projections.
The one-sided 95% upper hit-probability bound is 0.583% per arm and
projection. PyRITE's 100 MeV step pilot recorded two hits in the 5° cone
at each step cap. It recorded zero hits in the two narrower cones.

The 3 MeV condensed pilots show why the steps need their own qualification.
Changing the GS range factor from 0.08 to 0.00125 increased the number
of 1° hits from 3 to 23. WentzelVI had 3 hits at its nominal range factor
and 14 at 0.000625. PyRITE mixed went from 34 hits at a 1 µm maximum step
to 93 at 0.015625 µm. In the last PyRITE mixed increment, the
late, high-energy 1° mean fell from 0.01454 to 0.006461 µm per primary.
These paired pilot observations size the changes and leave the interval
decision open.

`numeric-followup-pilots.tar.gz` (in
`~/dev/pyrite-benches/1040-w-transport-tails/`) retains
the per-primary projected lengths, all paired summaries, the regenerated
ELSEPA panels with their manifests, and the Geant4 executable, library and
tungsten DPWA data digests. The archive contains a SHA-256 manifest for
each member.

From a pinned checkout with the locked CPU runtime and the catalog and
data root exported, the two added panel sets can be reproduced with
the repository's tungsten free-atom deck generator. Set `PYRITE_XSGEN_FC`
to the refinement compiler when it is outside `PATH`.

```bash
pixi run --locked -e runtime-cpu python -c '
from checks.w_transport_tails.capture_pyrite import added_elsepa_energies
from pyrite.xsgen.elsepa.generate import generate_element

for subdivisions in (2, 4):
    print(generate_element(74, added_elsepa_energies(subdivisions)).table.key)
'
```

Submit the matching capture arms with `shard.sbatch ENERGY HISTORIES
FIRST_SEED ARM...`. It maps the array index to an arm and seed block,
applies the same locked runtime and catalog across arms, and checks the
deployment before capture. The summaries record the primary counts,
ordered seed ranges, contrasts, reference digest and occupation digests.

### Held-out 3 MeV single scattering

Job 19534 compared 4,096 primaries per arm in 64 fresh seed blocks.
Both EM table increments (112→224 and 224→448) and both eIoni step
increments at 112 bins per decade fit all four margins. The eIoni
ladder used the same range-fraction/final-range settings as the 30 MeV
test. The aggregate row counts were 35,062,365, 37,561,968 and
47,224,383, showing that both increments changed the step mesh. The
paired PyRITE SS test in job 19535 also used 4,096 primaries. Its two
fractional-energy-loss refinements raised the aggregate row counts from
33,307,176 to 79,526,128 and 139,778,920. Both refinements fit all four
margins.

| Projection | Largest absolute DPWA EM interval endpoint (µm per primary) | Largest absolute DPWA step interval endpoint (µm per primary) | Largest absolute PyRITE step interval endpoint (µm per primary) |
| --- | ---: | ---: | ---: |
| 1° | 0.0003846 | 1.57 × 10⁻⁹ | 6.44 × 10⁻⁸ |
| 2° | 0.001423 | 4.26 × 10⁻⁶ | 8.02 × 10⁻⁷ |
| 5° | 0.008574 | 0.00005822 | 0.00001327 |
| Late, high-energy 1° | 6.42 × 10⁻¹⁰ | 0.00005021 | 0.00004304 |

The 112→224 EM increment gained one 1° hit and lost one. The remaining
fine EM increment and both step increments preserved 1° hit membership.
The result qualifies the measured 3 MeV DPWA projections at 112 EM bins
per decade for this tolerance. The coarse EM settings and native DPWA
table resolution require separate evidence.

### Held-out 100 MeV single scattering

Job 19536 used 4,096 fresh primaries per arm in 32 blocks. Every rung
had one 1° hit, one 2° hit and four 5° hits. The 1° hit was also in the
late, high-energy projection. The estimated 1° length at 112 EM bins was
0.00057459 µm per primary. No primary changed hit membership in the
tested increments. The one-sided 95% discordance bound is 0.0731% per
primary for each increment and projection.

The tested step caps added 520 and 5,364 stored rows in the two increments.
The sampled 1°, 2° and joint path lengths were identical under step
refinement. The EM increments changed values in at most four seed
blocks per projection. The small observed differences leave the
100 MeV path-length convergence decision unresolved.

Job 19537 used another 4,096 primaries per PyRITE SS cap with matched
keys within the ladder. Each cap had two 5° hits and zero 1°, 2° or joint
hits. The paired hit-discordance bound is also 0.0731%. Both caps changed
the integration mesh. The largest projected change occurred in the
5° cone, with a mean difference of −3.56 × 10⁻¹⁴ µm per primary in
the second increment and one changing seed block.

### Held-out PyRITE ELSEPA energy grid

Job 19799 used 4,096 paired 3 MeV primaries per arm in 64 fresh
blocks. All four margins were met by both increments. The 1° mean
lengths were 0.08588, 0.08688 and 0.08604 µm per primary from the
production to the finest energy grid. The largest absolute 1° interval
endpoint over both increments was 0.002608 µm per primary against a
0.01440 µm margin. Individual hit membership changed. The first
increment gained 17 1° hits and lost 20, and the second gained 11 and
lost 15. The conclusion applies to mean occupation on the fixed
angular grid.

Job 19800 used 8,192 paired 30 MeV primaries. Both energy refinements
met the 2° and 5° margins. Eight primaries contributed inside 1° and
four contributed to the joint projection at each grid density. Their
path-length changes were smaller than the respective margins on these
histories. The affected seed counts were below the planned minimum
for a narrow-cone interval decision.

The independent job 21256 used 30,720 paired 30 MeV primaries per grid
in 80 fresh blocks. Both increments met all four margins, with 16
changing blocks for the late, high-energy 1° projection. The joint
intervals were [−0.00007251, +0.00013375] and
[−0.00002869, +0.00004407] µm per primary against a 0.0003748 µm
margin. The two refinements changed 1° hit membership for six and one
primaries, respectively. The joint hit membership was identical.

### Geant4 geometric step caps

The 30 MeV WentzelVI smoke (job 19865) increased the stored row count
from 24 to 6,428 in the same 16 primaries, and logged a 0.25 µm slab cap
with the same WentzelVI, Coulomb and 2BS processes. For all 48 uncapped
blocks in the subsequent comparison, the raw rows were byte-identical
to the range-factor baseline from the earlier build.

| Energy (MeV) | Model | 1° hits at uncapped / 4 / 1 / 0.25 µm, out of 512 | Rows, uncapped → 0.25 µm |
| ---: | --- | --- | ---: |
| 3 | GS | 3 / 10 / 26 / 45 | 11,907 → 366,933 |
| 3 | WentzelVI | 3 / 14 / 29 / 67 | 31,585 → 328,793 |
| 30 | GS | 0 / 2 / 0 / 1 | 7,536 → 208,299 |
| 30 | WentzelVI | 0 / 0 / 1 / 0 | 740 → 205,997 |
| 100 | GS | 0 / 0 / 0 / 1 | 7,239 → 208,500 |
| 100 | WentzelVI | 0 / 0 / 0 / 0 | 707 → 205,344 |

Jobs 19866–19868 produced the cap pilots. Three tasks in the 30 MeV
array landed on a node without the pinned Geant4 installation. Job
21240 completed those same arm and seed keys on the node hosting the
installation. The stronger cap changed cone occupancy in both Geant4
models even where the range-factor ladder barely affected the mesh.
The 1° hit counts at 30 and 100 MeV are too sparse to decide mean
path-length convergence from these pilots.

### Held-out 3 MeV condensed-history steps

Job 21275 used 2,048 matched primaries per arm in 32 fresh blocks.
GS and WentzelVI moved from a 1 to a 0.25 µm geometric cap. PyRITE
mixed moved from 0.0625 to 0.015625 µm, with separate sampled electron
histories from the pilot. A positive contrast means more path length
at the finer cap.

| Model | 1° hits, coarser → finer | 1° contrast interval (µm per primary) | Late, high-energy 1° contrast interval (µm per primary) |
| --- | ---: | ---: | ---: |
| GS | 150 → 202 | [−0.04892, −0.002674] | [−0.01221, +0.006840] |
| WentzelVI | 145 → 269 | [−0.02068, +0.03372] | [−0.009859, +0.01044] |
| PyRITE mixed | 347 → 381 | [−0.01790, +0.01987] | [−0.001553, +0.008863] |

The intervals use the same nominal simultaneous 95% rule within each
model. The PyRITE mixed 5° increment met its margin. The other
intervals extended beyond at least one of their margin endpoints.
Even the sign of the change in the number of cone hits can differ
from the sign of the change in the mean cone length, as in the GS 1°
projection. Convergence of the narrow-cone condensed-history
occupation remains unresolved.

`numeric-followup-captures.tar.gz` (in
`~/dev/pyrite-benches/1040-w-transport-tails/`)
contains the held-out and geometric-cap reductions, their input
digests, and the lossless raw rows of the capped and uncapped smoke.
The complete retained primary transport rows for the principal
campaign remain on the lab host under their recorded manifests.
