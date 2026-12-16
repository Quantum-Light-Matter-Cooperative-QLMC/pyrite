# Physics extension compatibility baseline

Captured from unmodified runtime at commit
`7d89582178adddf0e76f639854a5b997a0adf647`, before issue #485 adapter work,
on CPU/NumPy fp64, Python 3.14.4. These are compatibility fixtures, not independent
physics references. Do not regenerate merely to make a refactor pass.

The identity fields (`case_content_key`, `parameter_sha256`) of `resolved.json`
and `channeling.json` are identity pins (#1316): after a deliberate generation
change, `pyrite-dev test-suite identity-pins --update-pins` rewrites them while
still asserting every case payload unchanged. Record the generation below.

## CBS v4 generation (#513)

The deliberate static `Z - f0(g)` CBS potential correction in `e7c66c6f`
changed `CXR_ESCAPE_MODEL` from v3 to v4. The resolved-case and channeling
hashes, plus the legacy/fallback/multilayer/coherent line spectra, were
re-pinned against that generation at `c4ab4179` (CPU/NumPy fp64, Python
3.14.4). The acquisition-parser refactor in #565 produces identical results
to its parent; these failures were inherited from the model change.

Before re-pinning, restoring only `materials/crystal.py` and
`montecarlo/spectrum/cxr/_setup.py` from the parent of `e7c66c6f` made all
15 failing transport-runner/core compatibility checks pass against the
original expectations. Under v4, the resolved case payloads, seeded transport
signatures, characteristic spectra, and continuum spectra retain their
original expectations. Only the CXR-containing `spec`/`spec_coherent` arrays
and generation-dependent identity hashes changed. Other output families and
all comparison tolerances remain unchanged.
The coherent-roundoff acceptance test applies representative relative errors
from the recorded CI sample to the current spectrum, instead of embedding
absolute v3 intensities.

## Line kinematics v5 generation (#439)

Forming `gamma`, the Doppler factor `1 - v.n_hat` and the refractive
decrement `delta = 1 - Re n` cancellation-free changed `CXR_ESCAPE_MODEL`
from v4 to v5. Only the generation-dependent `case_content_key` and
`parameter_sha256` hashes in `resolved.json` and `channeling.json` were
re-pinned. On CPU/NumPy fp64 the line spectra move at rounding level only, so
every recorded output keeps its expectation and tolerance.

## Exact-recoil line kinematics v6 generation (#1099)

Placing, widening and phasing every line on the exact recoil root changed
`CXR_ESCAPE_MODEL` from v5 to v6 (`segment-mean-v6-exact-recoil`). Only the
generation-dependent `case_content_key` and `parameter_sha256` hashes in
`resolved.json` and `channeling.json` were re-pinned. The recorded output
families in `outputs.json` were subsequently checked against CI: the legacy,
EEDL-fallback, multilayer and coherent CXR spectra do move outside their
recorded tolerance. Their `spec` and (where present) `spec_coherent` arrays
were re-pinned on CPU/NumPy fp64, Python 3.14. Transport signatures,
characteristic spectra, bremsstrahlung spectra and comparison tolerances
remain unchanged. The mode-off diagnostic still checks bitwise equality
before and after photon-transport diagnostics.

## Support-windowed node reduction v8 generation (#1191)

Defaulting incoherent node scoring to the support-windowed reduction with its
analytic far tail (`node_support_cutoff="auto"`, ledger
`node-support-window-tail`) changed `CXR_ESCAPE_MODEL` from v7 to v8
(`segment-mean-v8-node-support-tail`). The generation-dependent
`case_content_key` and `parameter_sha256` hashes in `resolved.json` and
`channeling.json` were re-pinned from a read-only prospective identity map.
The historical explicit-EEDL fallback pins were recomputed from their stored
case payload; no removed fallback behavior was re-enabled. Seeded transport
is unchanged and existing tolerances are preserved.

## Edge-geometric line tables v9 generation (#1201)

Tabulating the line coupling and escape tables on the edge-resolved geometric
mesh (spacing `max(1 eV, 1e-3 E)`, the 1 eV mesh kept within 3 % of every
edge) instead of a uniform 1 eV mesh changed `CXR_ESCAPE_MODEL` from v8 to v9
(`segment-mean-v9-edge-geometric-tables`). Only the generation-dependent
`case_content_key` and `parameter_sha256` hashes in `resolved.json` and
`channeling.json` were re-pinned; every case payload is unchanged. CI then showed that the legacy, EEDL-fallback, multilayer and coherent CXR
`spec` arrays and the coherent `spec_coherent` array in `outputs.json` move by
1.7e-6 to 3.3e-6 relative, outside their fp64 `rtol=1e-12`. They were
re-pinned on CPU/NumPy fp64, Python 3.14. Transport signatures,
characteristic and bremsstrahlung spectra, and every tolerance are unchanged.

## Exact second-order PXR/CB elements v7 generation (#1134)

Replacing the classical PXR/CBS amplitudes with the exact second-order elements
(quantum intermediate denominators and transition currents) changed
`CXR_ESCAPE_MODEL` from v6 to v7 (`segment-mean-v7-quantum-elements`). The generation-dependent `case_content_key` and `parameter_sha256` hashes in
`resolved.json` and `channeling.json` were re-pinned. CI run 43293482496 exposed
stale output pins: the legacy, EEDL-fallback, multilayer and coherent `spec`
arrays, plus coherent `spec_coherent`, were regenerated on CPU/NumPy fp64
at 5d8ad5277. Seeded transport is unchanged; existing tolerances are preserved.

## Always-on Ter–Mikaelian coupling (#439)

Applying the dielectric factor `k²/(k² + (γħω_p)²)` to every coupled BremsLib
run (not only runs reaching 30 MeV) changed `BREMSSTRAHLUNG_BREMSLIB_MODEL` to
`…/tm-coupled-v2`. Re-pinned: the `coupled` and `cascade` identity hashes in
`resolved.json`, and the `coupled` output in `outputs.json`. With the 1 keV
photon cutoff and `ħω_p ≈ 31 eV`, Si soft radiative stopping falls about 5 %
at 10–40 keV and the hard rate about 2e-4; on the 1e4-inflated synthetic
tables the seeded tracks diverge (rows 1355 → 1613, path +3.4 %, continuum
sum +1.6 %). Other outputs and tolerances are unchanged.

## Electron–electron bremsstrahlung (#439)

Staging every BremsLib table with five `k/T1` sub-nodes in `(0, 0.1)` and
the Seltzer–Berger (1985) factor `1 + η/Z` changed
`BREMSSTRAHLUNG_BREMSLIB_MODEL` to `…/lin-x18-…-v2/tm-coupled-v2/ee-sb85-v1`.
Re-pinned: the `coupled` and `cascade` identity hashes in `resolved.json`,
and the `coupled` and `cascade` outputs in `outputs.json`. With the factor
switched off, the sub-nodes alone reproduce the previous `coupled` transport
bit for bit and its continuum to 4e-16. At 5–200 keV the factor is
1.002–1.02, but on the 1e4-inflated synthetic tables the seeded tracks
diverge (`coupled` rows 1613 → 2272, path +25 %, continuum sum +3.1 %;
`cascade` rows 596 → 542). Other outputs and tolerances are unchanged.

## Channeling content key after rebase (#439)

After rebasing onto `main` (#536/#541), `channeling.json`'s
`case_content_key` was re-pinned for the v5 line-kinematics marker on the
rebased generation. Its resolved case payload is identical to `main`'s.

## Corrected SBETHE v2 generation (2026-10-24)

Commit `1f22f89c` weights compound shell corrections by electron fraction and
advances `STOPPING_MODEL` to `sbethe-corrected-v2`. Restoring only the v1
marker reproduces every prior hash in `resolved.json` and `channeling.json`.
All resolved case payloads remain identical. The dependent acceptance and
fixed-count identity pins advance with the same marker; installed BremsLib
selection is kept fixed for the acceptance fixture.

Only `outputs.json["multilayer"]` changes numerically: substituting the prior
SiO₂ stopping columns (cross section and eV/angstrom) reproduces the complete
old transport and spectra at the existing fp64 tolerance. With v2, the four
seeded electrons still produce 501 rows, one backscatter and three transmissions;
total path changes from 156417.592494 to 156372.061811 angstrom (−0.0291%).
The downstream line, characteristic and continuum spectra change with those
tracks. Other output families and all tolerances remain unchanged. This
isolates the inherited corrected-stopping change; it is not independent
physics validation.

## Exact explicit brem grids (#815)

Commit `00f659ea` keeps an explicit uniform `EnergyBins.brem` grid exact
instead of stretching its stop to `E0 + step`. Every fixture requests
`brem=[5000, 10000, 15000]` eV, so `E_grid_brem` changes from
`[5000, E0 + 5000, 5000]` (45 keV for the 40 keV families, 5.005 MeV for
channeling) to `[5000, 20000, 5000]`. Every resolved case payload is
otherwise unchanged. Re-pinned (2026-10-30, #819, CPU/NumPy fp64, Python
3.14): `E_grid_brem`, `case_content_key` and `parameter_sha256` in
`resolved.json`; `E_grid_brem` and `case_content_key` in `channeling.json`;
and `brem_wide` in `outputs.json` for legacy, eedl-fallback, multilayer and
coherent.

Each `brem_wide` shrinks from 8 nodes (5--40 keV) to the 3 requested nodes.
The new values equal the first three old nodes to at most 8.4e-16 relative,
as photon-node independence requires (#819). Transport signatures and the
line, characteristic, coherent and detected `brem` arrays keep their
expectations. All tolerances are unchanged.

## Measured Si bonding charge (#1177)

Silicon now carries measured low-order structure factors (Cummings & Hart;
Alkire et al. (222)), so `chi_g`, `U_g` and the planar/axial channeling
potentials add the static bonding-charge correction
(`bonding-charge-structure-factors`). Identity uses the crystal-conditional
`structure_factor_model` marker rather than a global model bump, so only
silicon/diamond digests move. Re-pinned (2026-11-14, CPU/NumPy fp64, Python
3.14): every `case_content_key` and `parameter_sha256` in `resolved.json`
and `channeling.json` (resolved case payloads unchanged); in `outputs.json`
the legacy, EEDL-fallback, multilayer and coherent `spec` (−0.29 to −0.32%)
and coherent `spec_coherent` (−0.42%), and the channeling family's
`path_ang` (4e-8 relative), `spec_characteristic` and `brem` (≤ 7e-4).
With `CRYSTALS["silicon"]["bonding_dF"]` emptied, every prior expectation is
reproduced. Non-channeling transport, characteristic and continuum outputs
and all tolerances are unchanged.

## Fixture inputs

`resolved.json` stores full resolved case mappings, `case_content_key` and
`dataset_identity.parameter_sha256` for legacy Mott, ELSEPA, missing-BremsLib
EEDL fallback, coupled BremsLib, multilayer, coherent and cascade selections.
`tests/helpers/physics_baseline.py::resolved_baseline` defines the inputs:
40 keV silicon, four line/continuum trials, explicit selectors and small grids.
The fallback loader deliberately raises `TableNotFoundError`; the warning and
omitted EEDL/radiative keys are asserted. Table identity uses fixed fake manifest
markers (`a`/`b` repeated 64 times) to avoid depending on installed releases.
The mappings do not claim those fake tables are suitable for transport.

`outputs.json` pins externally meaningful seeded CPU transport counts, total
path length in angstrom, and the first eight flight lengths, positions,
row-end energies (keV), event kinds and electron IDs. Legacy, fallback,
multilayer and coherent cases additionally pin complete small CXR,
characteristic and continuum arrays in the runner's existing spectral units;
coherent uses a point source, an infinite lateral footprint and two physical
bunch electrons so the four-trial pair estimate does not amplify noise.
The fallback has the exact same resolved/output contract as explicit EEDL.
Their seed is the case builder's deterministic seed, recorded in `resolved.json`.
Transport uses the lockstep core for these small cases.

Other output inputs reuse existing test owners:

- ELSEPA: seed 485, four 30 keV Si electrons, 2000 angstrom slab, 5 keV cutoff,
  lockstep. `test_elsepa_elastic::_sr_table` supplies analytic
  screened-Rutherford-shaped ELSEPA-format arrays on the tracked ELSEPA angular
  grid, not a fetched ELSEPA release.
- Coupled: `test_coupled_radiative_runner::_coupled_case` (seed recorded by
  the production case builder), twelve 40 keV Si electrons and a 1 keV photon
  cutoff. `synthetic_si_tables` supplies deliberately inflated synthetic
  BremsLib arrays. Complete native continuum output is pinned.
- Cascade: `test_pair_production::_cascade`, seed 11, six 3 MeV Si electrons,
  100 keV secondary threshold, synthetic boosted BremsLib/pair rates, existing
  pinned shell/stopping data. Pins converted photon/electron energies and
  secondary launch kinds as well as transport. Positrons are recorded, not
  transported in this numeric fixture; the resolved mapping exercises the
  positron selection, and existing `test_positron_cascade` checks its accounting.
  This fixture skips if the existing shell reference is unavailable; no fetch.

Mott output uses the suite's tracked `mott_srd64_synthetic` tables, which reproduce
analytic Joy/Bishop screening. No licensed NIST tables were fetched or added.
Coupled/cascade arrays deliberately increase rare-event rates; their success
says nothing about a physical validity domain.

Output comparisons require identical component keys, array shapes, event counts
and integer IDs. Floating-point outputs use `rtol=1e-12`, `atol=0`: these small
fp64 cases accumulate up to a few thousand contributions, so the allowance is
of the order of thousands of machine epsilons. Only `spec_coherent` uses
`rtol=1e-10`: keV photons over flights of order 1e4-1e5 angstrom accumulate
phases of order 1e5 radians, amplifying fp64 error before interference and
squaring. CPU math/SIMD implementations
can differ in their final bits even with the same seed and reduction order;
disabling NumPy's `X86_V3` dispatch reproduces an exact-comparison failure in
the coherent fixture. A zero absolute tolerance keeps zeros exact and protects
the small spectra. The captured fixtures remain unchanged. Existing
replay/streaming and backend comparisons retain their documented precision
tolerances. For a deliberate numerical/model change, review the
changed expectations and model-generation/validation obligations together;
these snapshots are not a reason to loosen tolerances.

Run only these additions (including the slow cascade fixture):

```bash
UV_CACHE_DIR=/tmp/pyrite-uv-cache uv run pyrite-dev test --slow \
  tests/montecarlo/runner/test_case.py \
  tests/montecarlo/runner/test_trajectory_capture.py \
  tests/montecarlo/collisions/test_elsepa_elastic.py \
  tests/montecarlo/cascades/test_coupled_radiative_runner.py \
  tests/montecarlo/cascades/test_pair_production.py -k pre_adapter --durations=0
```

Existing supporting evidence remains in the elastic/continuum case-resolution,
source-content-key, xsgen run-identity, coupled repair/layer scoring, coherent
limiting-case, trajectory replay and pair/positron energy-accounting tests.
Hardware/backend parity, staged remote identity and dispatch overhead are later
integration gates; these fixtures do not claim to have measured them.

## Photon-transport mode-off compatibility (#341)

The fixtures above retain their values and tolerances. Before checking the
seven resolved-case/content-key/dataset-identity families, the tests execute
the experimental weighted photon source, vacuum queue and aperture tally.
The ELSEPA and pair-cascade output goldens also run after that diagnostic.

For the legacy/EEDL-fallback, multilayer, coherent and coupled BremsLib output
families, `tests/helpers/photon_mode_off.py` additionally runs real production
`run_case` transport and scoring on both sides of the diagnostic, with the
same fixed electron seed. Photon-MC entry points are replaced with failure
guards only during the production runs; electron transport and emission are
not stubbed. Every output array must keep its shape, dtype and bytes; output
metadata, transport signatures and case-content identity must match exactly.
Expected output arrays are copied before the diagnostic to expose aliasing
or mutation. The historical golden comparison still uses its original
cross-platform roundoff tolerances; it is not regenerated or tightened to a
platform-specific byte snapshot.

The coupled full-run check is explicitly slow because the first invocation
can spend more than five seconds loading/compiling transport inputs. Use the
focused `--slow ... -k pre_adapter` command above to include it. This is CPU
compatibility evidence for the existing default path, not validation of
photon interactions, charged feedback, GPU photon transport or full showers.

## Planar channeling family (#506)

`channeling.json` adds one family captured after #506's selection plumbing,
not at the #485 parent: the resolved case mapping and `case_content_key` of a
`Physics(channeling_model="planar", channeling_plane=(1, -1, 0))` scene built by
`tests/helpers/physics_baseline.py::resolved_channeling_baseline` (5 MeV Si,
2 um slab, beam 3 deg from the (110) face normal inside the (1-10) planes, every
selector explicit). There is no `parameter_sha256`: profiles and checkpoints
cannot select channeling before #507. `outputs.json["channeling"]` pins the
same scene on a small zone grid (`channeling_output_baseline`: 16 electrons,
`H = 12`, four Bloch cells, `dz = 500 Å`, per-electron core, synthetic Mott
tables): the joined zone and native transport signature, the zone-row count,
the sampled fates and the small line, characteristic and continuum spectra.
The seven #485 families above are
unchanged by #506, which is the channeling-off compatibility proof; they must not
be regenerated for it.

For #507, only `channeling.json`'s content key advanced with the enabled
`CHANNELING_MODEL` v2 marker. It advances again to v3 for #523's diamond
electronic-kernel input. Its resolved case payload and all seven
channeling-off family snapshots remain unchanged. The new CR component is
covered by public-producer/checkpoint/totals tests; the PXR/CBS, characteristic
and continuum arrays retain their separate meanings.

## Mixed-precision CUDA default (#838)

The exact CUDA kernel's default arithmetic became mixed FP32/FP64 after the
#838 refinement gate, and `TRANSPORT_PRECISION_MODEL`
(`cuda-exact-mixed-fp32-tables-v1`) joined the dataset markers and the case
content key. Only the generation-dependent identity hash in `resolved.json`
was re-pinned. These fixtures are CPU/NumPy fp64, which always runs FP64, so
every recorded output keeps its expectation.

## Mixed-precision ELSEPA tail (#1013)

The mixed kernel's ELSEPA inversion moved to the tail of its deviate, which
changes default CUDA output above about 1 MeV, so `TRANSPORT_PRECISION_MODEL`
became `cuda-exact-mixed-fp32-tables-v2`. The marker enters the dataset
markers, so both `parameter_sha256` and `case_content_key` were re-pinned in
`resolved.json` and `channeling.json`. These fixtures run FP64 on the CPU, so
every recorded output keeps its expectation.

## Order-16 TDS radial panels (#887)

`_tds_transform` and `_tds_diagonal` moved from order-8 to order-16 radial
panels, which changed `CHANNELING_MODEL` to
`planar-density-matrix-emission-v5`. #887 landed without re-pinning, so
`transport-runner` failed on `main` from `1a5c8f78d`; #1000 re-pinned it.
Restoring only `channeling/operators.py` and `channeling/handoff.py` from the
parent of `1a5c8f78d` makes both channeling checks pass against the old
expectations. Re-pinned: the `case_content_key` in `channeling.json`, and in
the `channeling` output of `outputs.json` the `path_ang` sum (5.96e-12
relative), `spec_characteristic` (2.2e-12) and `brem` (3.4e-12). Row counts,
fates, the leading flight samples, the line spectrum and the resolved case
payload are unchanged, and so are the tolerances.

## FP32 BremsLib cell unit (#1019)

GPU FP32 BremsLib cells in the prepared-band scorer, hard-photon angle
sampling and the hard-radiative event scorer are now formed in millibarn so
backward cells near a tens-of-MeV tip stay above the FP32 normal range. This
changed `BREMSSTRAHLUNG_BREMSLIB_MODEL` to `…/angle-f64-v1/fp32-cell-mb-v1`.
Re-pinned: the `coupled` and `cascade` identity hashes in `resolved.json`.
These fixtures are CPU/NumPy fp64, where the unit is exactly 1 cm², so every
recorded output keeps its expectation.

## Lineage-addressed cascade RNG (#923)

Cascade streams moved from dense-track `(seed, parent track, ordinal)` keys
to lineage keys (`cascade_rng_model = "lineage-addressed-v1"`), so every
cascade case gains that key. Only the `cascade` entries were re-pinned
(2026-11-07, CPU/NumPy fp64, Python 3.14): `resolved.json` adds the marker and
its `case_content_key`/`parameter_sha256`; `outputs.json` keeps the first
eight generation-0 rows, the converted photon energies and launch kinds, while
the pair-electron energies, row count and total path re-realize. All other
families and every tolerance are unchanged.

## Planar zone-row ownership (#1055)

Native PXR/CBS scoring of a planar channeling case now drops the plane's own
reciprocal row on zone rows, and `spec_channeling` adds the in-cut free→free
block (`final_states="tracked"`). This changed `CHANNELING_MODEL` to
`planar-density-matrix-emission-v6`. Re-pinned: only the `case_content_key` in
`channeling.json`. The channeling fixture's beam lies in the Si (1-10) planes,
so `v·g = 0` for the own row and its native zone-row line was already zero:
`spec`, `spec_characteristic`, `brem`, the rows and the fates keep their
expectations. `spec_channeling` is not pinned here.

## Solver entry basis for CR scoring (#1090)

`emission_lines` (and MCWF/`propagate`) now restore the cached solver to its
entry basis before building operators, so in-process transport no longer leaves
the line catalog on the exit-face basis. This changed `CHANNELING_MODEL` to
`planar-density-matrix-emission-v7`. Re-pinned: only the `case_content_key` in
`channeling.json`. `spec_channeling` is not pinned here and every other
expectation is unchanged.

## Channeling admission (#1105)

Planar channeling cases outside the measured admission table now refuse by
default; the fixture's 5 MeV case runs under
`channeling_admission="accept-inaccurate"`, and its `Case.channeling` record
gains `"admission": {"status": "unadmitted"}`. This changed `CHANNELING_MODEL`
to `planar-density-matrix-emission-v8`. Re-pinned: the `channeling` record and
the `case_content_key` in `channeling.json`. No numerical output changes; every
other expectation is unchanged. The resolved-case test ignores only the
unadmitted warning.

## Diffracted bremsstrahlung generation (#1166)

Native diffracted bremsstrahlung adds the `diffracted_brem_model` marker
(`two-beam-laue-dbr-v1`) to every dataset identity and case content key. Only
the generation-dependent `case_content_key` and `parameter_sha256` hashes in
`resolved.json` and `channeling.json` were re-pinned. None of the recorded
small cases puts a Laue Bragg line in its grid toward its detector, so every
recorded output keeps its expectation and tolerance. `CHANNELING_MODEL` v10
(the #1166 zone-row PXR/DCR source) moved the channeling content key in the
same pass.

## Kossel-line generation (#1176)

`DIFFRACTED_BREM_MODEL` moved to `two-beam-laue-dbr-kossel-v2`: the native
Kossel term (diffracted gain and direct-beam depletion of characteristic lines
near a Laue Bragg energy) joins `spec_characteristic`. Only the
generation-dependent `case_content_key` and `parameter_sha256` hashes in
`resolved.json` and `channeling.json` were re-pinned; recorded outputs keep
their expectations and tolerances. The hashes were re-pinned again on top of the
#1177 bonding-charge structure-factor generation.

## In-plane zone PXR beam (#1148)

`CHANNELING_MODEL` v11: the zone PXR/DCR source takes the beam projected onto
the channeling plane, because the off-plane tilt is already carried by the
entrance momentum. Only the `case_content_key` in `channeling.json` was
re-pinned. The recorded case has tilt azimuth 45°, so ψ ≈ 0 and its output
keeps its expectation and tolerance.

## Measured reflection-selection policy (#1173)

The compatibility fixtures now request `n_families=4` explicitly, preserving
all resolved case payloads and recorded numerical outputs while the omitted
control adopts measured selection. Only active identity pins in
`resolved.json` and `channeling.json` advance for
`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v2`; payload equality is
asserted before re-pinning. The retired, refused `eedl-fallback` resolved entry
remains historical. No output arrays or numerical tolerances are regenerated.

## Table-sized selection calls (#1200)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v3` sizes measured
selection line calls from the tabulation length. Only the identity pins in
`resolved.json` and `channeling.json` advance, and payload equality is
asserted before re-pinning. The `eedl-fallback` entry stays historical. No
output arrays or numerical tolerances are regenerated.

## Net-yield reflection selection (#1250)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v4` stops radiators
with a lattice-share-corrected continuum on the shell net yield. Only the
identity pins in `resolved.json` and `channeling.json` advance, and payload
equality is asserted before re-pinning. The fixtures run without BremsLib,
so no corrected continuum or recorded output changes. The `eedl-fallback`
entry stays historical.


## Common automatic selection band (#1243)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v5` selects automatic
bandwidths on a common ceiling reference before production scoring. Identity
pins advance together; each resolved case payload was checked unchanged
between the v4 and v5 markers before re-pinning. Historical `eedl-fallback`
identity stays unchanged. Output arrays and numerical tolerances are retained.

## Electron-prefix reflection selection (#1281)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v6` selects automatic
reflections on the electron prefix `elec_id < SELECTION_HISTORIES`. Only
identity pins advance (`resolved.json`, `channeling.json`, and the digests
and stems in the profile/channeling/adaptive identity tests); every resolved
case payload is unchanged. The fixtures pin four families, so no selection
runs and no output arrays or tolerances change. The `eedl-fallback` entry
stays historical.

## Lattice-share continuum (#1250)

The coupled fixture is a crystalline BremsLib case (synthetic Si/O tables,
four families), so its continuum now loses the lattice-coherent CBS share of
its scored reflections above `E_cut_lines_keV`
(`BREM_LATTICE_SHARE_MODEL=born-dw-cbs-share-v2`). Only `coupled.brem_wide`
was regenerated, at the PR head on CPU/NumPy fp64; its transport signature is
asserted unchanged before re-pinning. Six of 71 bins move (at most a few
parts in 1e7); every other output and tolerance is unchanged.

## Isotropic lattice-share continuum (#1261)

The `legacy`, `eedl-fallback`, `multilayer` and `coherent` fixtures are
crystalline EEDL cases (four families), so their isotropic continuum now loses
the theta-integrated lattice-coherent share of the scored reflections above
`E_cut_lines_keV` (`BREM_LATTICE_SHARE_ISOTROPIC_MODEL=born-dw-cbs-share-v2/.../isotropic-theta-integrated-v1`).
Only `spectra.brem_wide` (1 of 3 bins) and `spectra.brem` were regenerated, at
the PR head on CPU/NumPy fp64, with each transport signature asserted
unchanged first; the largest move is 1.2e-5 relative. Their `case_content_key`
and `parameter_sha256` pins advance for the new `brem_lattice_share_model`
marker. Every other output and tolerance is unchanged.

## Quadrature-only line resolution (#1265)

`LINE_RESOLUTION_DEFAULT_MODEL=sinc-oversampled-x8-v2` takes the bin-mean
shape step on every bandwidth. Only the `parameter_sha256` identity pins in
`resolved.json` advance; every resolved case payload and `case_content_key`
is unchanged (the fixtures use node quadrature), and output arrays and
tolerances are retained.

## Fiber-texture reflection selection (#1301)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v7` restricts automatic
candidates of fiber-textured crystals (HOPG, pyrolytic h-BN) to their
fiber-axis (00l) domain and records the texture and selected-set digest.
Only identity pins advance (`resolved.json`, `channeling.json`); every
resolved case payload was checked unchanged before re-pinning. No fixture
uses a fiber crystal under automatic selection, so no output arrays or
tolerances change. The `eedl-fallback` entry stays historical.

## Band-mass reflection selection (#1326)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v8` decides each shell on
its exact closed-form in-band line mass instead of a bin-mean reduction, and
scores a prefix-covered population once. Only identity pins advance
(`resolved.json`, `channeling.json`; the diffs are digest-only); every
resolved case payload, output array and tolerance is unchanged.

## Row-budget selection prefix (#1368)

`CXR_REFLECTION_SELECTION_MODEL=measured-shell-cutoff-v9` ends the selection
electron prefix at the smallest count whose segment rows reach
`SELECTION_ROWS`, capped at `SELECTION_HISTORIES`. Only identity pins advance
(`resolved.json`, `channeling.json`; digest-only); no fixture reaches the row
budget, so every resolved case payload, output array and tolerance is
unchanged.

## FP64 brem segment sums (#1305)

The CUDA brem reducers now sum FP32 cells in FP64 (per-thread, shared tree and
output), so `BREMSSTRAHLUNG_BREMSLIB_MODEL` and `BREMSSTRAHLUNG_MODEL` both
gain `/fp64-segment-sum-v1`. Re-pinned: the generation-dependent
`case_content_key` and `parameter_sha256` hashes in `resolved.json` and
`channeling.json`. These fixtures are CPU/NumPy fp64, whose brem reduction
was already binary64, so every recorded output keeps its expectation.

## FP64 line and characteristic sums (#1313)

Device CXR line spectra (dense node kernel, bin-mean flushes, block adds) and
characteristic line yields now accumulate in FP64, so `CXR_ESCAPE_MODEL` gains
`/fp64-spectrum-sum-v1` and the characteristic marker
`/fp64-line-sum-v1`. Re-pinned: the generation-dependent `case_content_key`
and `parameter_sha256` hashes in `resolved.json` and `channeling.json`. These
fixtures are CPU/NumPy fp64, whose line sums were already binary64, so every
recorded output keeps its expectation.

## Vectorized windowed sinc² sine (#1459)

The CPU support-windowed sinc² reduction evaluates `sin` with the
vectorizable `vector_sin` (fdlibm kernels, ≤ 0.79 ulp, identical bits on every
host) instead of libm, about 4e-16 relative on the reduced spectrum, so
`CXR_ESCAPE_MODEL` advances to `/fp64-spectrum-sum-v2`. Re-pinned: the
generation-dependent `case_content_key` and `parameter_sha256` hashes in
`resolved.json` and `channeling.json`. Every recorded output keeps its
expectation within its tolerance.

## Strict fused windowed sinc² (#1446)

The CPU support-windowed sinc² reduction under `reproducible` evaluates
`sinc2_fast` (π reduction, one polynomial, ≤ 6.6 ulp of `sinc²`) on the direct
argument `a(E - E_r)`, compiled without fastmath, instead of `vector_sin` on
the `/π`, `·π` argument. Bits remain host and thread independent; outputs move
by about 3e-16 of the peak. `CXR_ESCAPE_MODEL` advances to
`/fp64-spectrum-sum-v3`. Re-pinned with `pyrite-dev test-suite identity-pins
--update-pins`: the generation-dependent `case_content_key` and
`parameter_sha256` hashes in `resolved.json`, `channeling.json` and
`identity-pins.json`. Every recorded output keeps its expectation within its
tolerance.

## Device line-axis sizing (#1275)

`LINE_BANDWIDTH_DEFAULT_MODEL=resonance-population-default-v2` and
`LINE_RESOLUTION_DEFAULT_MODEL=sinc-oversampled-x8-v3` re-key CuPy runs, whose
measured sizing now runs on the device. Only the `parameter_sha256` identity
pins in `resolved.json` advance (legacy, elsepa, coupled, multilayer,
cascade); resolved case payloads, `case_content_key`, output arrays and
tolerances are unchanged. The fixtures run on CPU/NumPy, which keeps the host
route.

## Silicon catalog `B_ang2` 0.46 → 0.4632 (#1189)

Silicon's catalog Debye–Waller `B` now equals the Spackman value (0.4632 Å²) of
its measured structure-factor table. Only the `B_ang2` field of the Si case
payloads changed in `resolved.json`, `channeling.json` and
`reflection_selection_1173.json`; the generation-dependent identity hashes were
re-pinned with `pyrite-dev test-suite identity-pins --update-pins`
(`STRUCTURE_FACTOR_MODEL` v1 → v2). Non-Si cases are unchanged.

The same `B` also enters the Si Debye–Waller factor of the scored lines and of
the lattice-coherent CBS share removed from the coupled continuum, so recorded
outputs do move. Re-pinned in `outputs.json` (CPU/NumPy fp64, Python 3.14): the
legacy, EEDL-fallback, multilayer and coherent `spec` arrays (≤ 5.6e-4
relative), coherent `spec_coherent` (5.7e-4) and `coupled.brem_wide` (6 of 71
bins, ≤ 3.6e-10). Seeded transport signatures (counts, `path_ang`, flight and
energy samples), `spec_characteristic`, `brem` and every tolerance are
unchanged (differences ≤ 1e-15 relative).

## BremsLib photon-energy sub-nodes (#1349)

The five `k/T1` sub-nodes in `(0, 0.1)` now take BremsLib's prescribed
Interpolate_DCS values instead of the linear interpolant, and they are
inserted at the library `T1` rows before the `T1` refinement.
`BREMSSTRAHLUNG_BREMSLIB_MODEL` changed from `…/lin-x18-geo4-…` to
`…/idcs-x18-born-v1-geo4-…`. Only the `coupled` and `cascade` identity hashes in
`resolved.json` were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`). The synthetic tables
are linear in `k/T1`, which the spline reproduces at library rows. The recorded
`outputs.json` therefore still passes at its tolerances, and it was not re-pinned.

## Electron–electron small-`k/T` shape (#1359)

The `η` shape below `k/T = 0.1` changed from the one-scale `(1 + x/κ_s)⁻¹`
form to a stretched exponential whose scale and power meet both SB85 `η̄` and
the SB86 `k/T = 0.05` total. `BREMSSTRAHLUNG_BREMSLIB_MODEL` changed from
`…/ee-sb85-v1` to `…/ee-sb85-v2`. The `coupled` and `cascade` identity
hashes in `resolved.json` were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`). The shape is linear at
and below 0.2 MeV, as before, so the 40 keV `coupled` output still passes at
its tolerances. The 3 MeV `cascade` fixture lies where `s(T)` and `p(T)` now
meet the SB86 node, and CI run 44872144036 showed it moving. Its
`outputs.json` entry was re-pinned on CPU/NumPy fp64 (Python 3.14): total
path +4.1e-5 relative, the leading flight samples ≤ 4e-9, converted photon
energies ≤ 7e-4. Rows, event kinds, electron IDs and launch kinds are
unchanged, and so is every tolerance.

## Dechanneling margin 4.125 ψ_c generation (#522)

The default dechanneling margin moved from a fixed 300 eV to
`(a² − 1) D` with `a = 4.125` (`CHANNELING_MODEL` v11 → v12). Only the
`channeling_demo`/`channeling` identity hashes were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`), and
`channeling.json` records the resolved margin (340.1898 eV). In
`outputs.json` only `channeling` changes: total path +2.8e-6 relative, the
free/overflow fates (the handoff moves with the cut) and the characteristic
and bremsstrahlung spectra (≤ 9e-4 relative), regenerated on CPU/NumPy fp64
with the synthetic Mott tables. Rows, other families and every tolerance are
unchanged.

## Fused CPU BremsLib reducer (#1429)

Covered float64 CPU BremsLib scoring runs through the fused Numba reducer, so
`BREMSSTRAHLUNG_BREMSLIB_MODEL` gains `/cpu-fused-f64-v1`. Cells are the
portable expressions; only the summation order changes (a few ulps). Re-pinned
with `pyrite-dev test-suite identity-pins --update-pins`: the BremsLib
`case_content_key` and `parameter_sha256` hashes in `resolved.json`. Every
recorded output keeps its expectation and tolerance.

## BremsLib Born-zero repair (#1449)

A non-positive Born SDCS value is now interpolated in `ln T1` within its
`k/T1` column, as Interpolate_DCS does, instead of falling back to the plain
SDCS spline for that row. In v2.0.8 this changes only Z = 5 at 3 MeV.
`BREMSSTRAHLUNG_BREMSLIB_MODEL` changed from `…/idcs-x18-born-v1-geo4-…` to
`…/idcs-x18-born-v2-geo4-…`. Only identity hashes in `resolved.json`,
`channeling.json` and `identity-pins.json` were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`); no fixture uses boron,
so `outputs.json` is unchanged.

## Fused CUDA BremsLib algebra (#1633)

The FP64 CUDA fused BremsLib scorers now hoist row invariants, use the exact
cutoff `k > T` and evaluate the dielectric factor as `k²/(k²+s²)`, sharing one
division with the escape factor. `BREMSSTRAHLUNG_BREMSLIB_MODEL` gains
`/cuda-fused-algebra-v1`. CUDA output moves by rounding only (6e-16 relative);
CPU output is unchanged. Only identity hashes were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`); every recorded output
keeps its expectation and tolerance.

## FP32 shallow escape on CUDA (#1634)

The default CUDA fused BremsLib scorer evaluates the escape factor in FP32 at
photon nodes whose depth bound is admitted (`fp32-escape-depth-admission`).
`BREMSSTRAHLUNG_BREMSLIB_MODEL` gains `/cuda-fp32-shallow-escape-v1`. CUDA
output moves by at most 1e-5 relative (1.6e-7 measured); HIP and CPU output is
unchanged. Only identity hashes were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`); every recorded output
keeps its expectation and tolerance.

## Shared compound escape on GPU (#1891)

The fused GPU BremsLib scorer (`auto` and `fp64`, CUDA and ROCm) scores 2-4
element compositions with proven-identical nominal grids in one kernel that
computes the escape and dielectric factor once per cell and multiplies it into
each element before the element sum. `BREMSSTRAHLUNG_BREMSLIB_MODEL` gains
`/gpu-compound-shared-escape-v1`. Compound GPU output moves by rounding only
(at most 7.6e-16 relative measured; zero support unchanged); single-element and
CPU output is unchanged. Only identity hashes were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`); every recorded output
keeps its expectation and tolerance.

## Prepared slope coefficients on the GPU auto route (#1890)

The default `auto` fused GPU BremsLib scorer (CUDA and ROCm) prepares each
row's incident-blended reduced-energy intercept and slope once and scores
ordinary intervals with one intercept-slope product; the final interval keeps
the original evaluator. `BREMSSTRAHLUNG_BREMSLIB_MODEL` gains
`/gpu-prepared-slope-v1`. Output moves by rounding only (at most 5.1e-16
relative measured; zero support unchanged); `fp64`, portable and CPU output is
unchanged. Only identity hashes were re-pinned
(`pyrite-dev test-suite identity-pins --update-pins`); every recorded output
keeps its expectation and tolerance.

## Single-layer GPU escape staging (#1892)

The fused GPU BremsLib spectrum and band kernels stage the shorter escape
path and the absolute endpoint difference once per row for a single
attenuating layer. `BREMSSTRAHLUNG_BREMSLIB_MODEL` gains
`/gpu-single-layer-escape-v1`. The post-#1903 paired screen measured
relative differences up to 5.62e-16 in FP64 and 3.33e-9 in auto, with
zero support preserved. The identity pins are regenerated and the
recorded numerical expectations and tolerances are retained.

## FP64 coherent CUDA field fusion (#1864)

The batched NVIDIA CUDA FP64 scorer now sums both complex polarizations with
the fused reducer. The changed summation order advances the coherent-only
line marker to `/fp64-spectrum-sum-v5`. Re-pinned the coherent dataset,
case-content and parameter hashes with
`pyrite-dev test-suite identity-pins --update-pins`. The reference output
expectations and tolerances are unchanged.

## Geometric ELSEPA quantile interpolation (#1426)

`ELSEPA_SAMPLING_MODEL` is `geometric-quantile-v1`. The seeded cascade
baseline was refreshed on CPU/NumPy fp64 (Python 3.13). Geometric interpolation
changes the total path length and sampled flight midpoints in the cascade.
The same generation supplies the ELSEPA pins in
`tests/montecarlo/transport/test_cpu_element_selection.py`.

## Canonical CPU lockstep blocks (#1964)

`LOCKSTEP_BLOCK_MODEL` records the 256-electron partition and stream
derivation. Block zero keeps the original generator. Subsequent blocks
use independent streams keyed by absolute block index. Dataset and
case identities advance together so a cached result made with a
population-wide stream cannot be reused. The four-history fixtures
still fit in block zero. Only digest and stem pins changed, via
`pyrite-dev test-suite identity-pins --update-pins`.

## Shared FP64 reciprocal norms in mixed transport (#2123)

The default exact CUDA kernel now normalizes the primary rotation basis and
outgoing direction by multiplying each component by a shared FP64 reciprocal
square root. This changes trajectory rounding, so `TRANSPORT_PRECISION_MODEL`
advances to `cuda-exact-mixed-fp32-tables-v3`. Only identity hashes and stems
changed in the fixtures. CPU and explicit FP64 transport retain their original
division order.

## Compensated flight logarithms on HIP (#2123)

The default mixed HIP kernel uses a compensated logarithm for elastic and
radiative flight depths. An FP32 reciprocal seeds two FP64 corrections.
The changed rounding advances the shared `TRANSPORT_PRECISION_MODEL` to
`cuda-exact-mixed-fp32-tables-v4`. CPU, NVIDIA and explicit FP64 transport
keep their previous arithmetic.
