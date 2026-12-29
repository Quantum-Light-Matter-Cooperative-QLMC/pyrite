# Thick-target photon full-track check (issue #341)

An opt-in comparison of PyRITE's experimental CPU photon transport with
Geant4 11.4.2 TestEm5 (`empenelope`) for electrons stopping in thick W and Si.
It is the evidence for the `photon-full-track-thick-brem` ledger claim and
does not sign it off. Heavy runs go to the lab box. The repository keeps the
scripts, compact Geant4 references (`reference/*.json.gz`) and compact
PyRITE results (`results/*.json.gz`).

## Cases

Electron pencil beams at normal incidence on a 5 cm × 5 cm slab at least as
thick as the CSDA range (`cases.py`):

| Target | Energies (MeV) | Thickness (mm) |
|---|---|---|
| Si, 2.33 g/cm³ | 0.3, 1, 3, 10 | 0.5, 2.5, 8, 25 |
| W, 19.3 g/cm³ | 0.3, 1, 3, 10 | 0.1, 0.5, 1.5, 4 |

Photons are scored on two ideal 10 cm × 10 cm square apertures in vacuum,
10 cm from the slab faces: `T` behind the exit face facing +z, and `R` in
front of the entrance face facing −z. Spectra are counts per incident
electron on 0.5 keV bins from 1 to 100 keV, then 60 logarithmic bins to E₀.
Each count is split into direct (no interaction) and redistributed photons.
Redistributed photons include Compton/Rayleigh-scattered photons and
fluorescence after photoabsorption.

## Physics scope

Both sides transport only the primary electron, as in #439. They use no loss
fluctuations, a 10 keV electron stop and no delta rays. Bremsstrahlung
photons above about 1 keV are transported with photoelectric absorption by
subshell plus fluorescence, Compton, Rayleigh and pair conversion. Every
photon-born charged particle is dropped without transport (PyRITE's
photon-only mode). Auger emission and charged-particle impact ionization
fluorescence are off.

- **Geant4.** `make_macros.py`: `empenelope`, Goudsmit–Saunderson,
  `/process/eLoss/fluct false`, `fluo true`, `auger false`, `pixe false`, 10 keV
  `lowestElectronEnergy`, 1 nm gamma and 1 km e± range cuts.
  `patch_testem5.py` adds `killSecondaries 3` (kill charged secondaries at
  creation and keep photons). It makes the upstream `G4bool` switch a
  `G4int`, and prints one `GAM` line per photon leaving the vacuum world.
  Apply it on top of `../full_track_bremslib/geant4-testem5-emission.patch`
  and `../mev_full_track/patch_tracking.py`. Each case runs `SHARDS[case]`
  macros of 10⁶ events with distinct seeds, sized for ≥ 2×10⁴ hits on the
  weaker aperture from 10⁵-event pilot rates.
- **PyRITE.** `pyrite_bench.py`: the #439 electron stack (ELSEPA, SBETHE,
  coupled BremsLib at `kc` = 1 keV, Kawrakow deflection, midpoint energy, no
  straggling, per-electron CPU core). Each 50-primary batch then drives the
  weighted continuous BremsLib source (`score_bremslib_continuum`). It uses
  400 proposals per primary over the full sphere and 1 keV–E₀, with photon
  and electron cutoffs of 1 keV. It does not attenuate the source and runs one
  ordinary-hit pass per aperture. The v2 source uses a defensive mixture:
  75% log-uniform / 25% uniform energy and 75% forward / 25% isotropic
  direction, with the complete mixture density in the importance weight.
  `run_pyrite.sbatch` runs 20 shards of
  1,000 primaries per case.

Known model differences, which are not separated by this check:

- BremsLib against PenBrem source (1–4 % in photon energy in #439);
- Geant4 Penelope Compton creates shell-vacancy fluorescence (`compt` photons),
  which PyRITE's incoherent-scattering-function Compton does not;
- Geant4 fluorescence data (`fluor`, EADL-based) against PyRITE EADL2025.

## Gates

These gates were fixed before any binned PyRITE result was inspected. The
only earlier PyRITE output was a 50-primary smoke run, of which only the
in/out-of-band detection rates were printed. For every case and aperture, an
observable passes when `|P − G| ≤ max(tol × G, 3σ)`. σ combines both
estimators' standard errors: 100 equal event blocks for Geant4 and
batch-to-batch scatter for PyRITE. Correlated photons from one history are
therefore never treated as independent. A band or line is gated only when
it holds ≥ 1,000 Geant4 counts.

| Observable | Tolerance | Status |
|---|---|---|
| Counts per primary, 1–10 and 10–30 keV | 10 % | reported (see revision) |
| Counts per primary, 30–100 keV, 0.1–0.3, 0.3–1, 1–3, 3–10 MeV (to E₀) | 7 % | reported (see revision) |
| Redistributed fraction in each band | 0.02 absolute | gated |
| Redistributed counts per primary in each band with ≥ 1,000 Geant4 redistributed counts | 10 % | gated (added in revision) |
| W Kα (57–60 keV) and Kβ (66.5–69.5 keV) net line counts, linear side-window continuum | 10 % | gated |

The 7 % continuum tolerance was meant to allow for the 1–4 % BremsLib/PenBrem
source difference and the few-percent electron-transport agreement of
#182/#439. Low-energy bands are dominated by attenuation and fluorescence and
got 10 %.

### Revision after the first results (2026-10-23)

The gates were revised after the Si 0.3/1/3 MeV results had been inspected.
Results are reported against both sets.

Under the original gates, 4 total-count bands failed:

| Case | Aperture | Band | PyRITE/Geant4 |
|---|---|---|---|
| Si 0.3 MeV | T | 30–100 keV | 1.094 |
| Si 1 MeV | T | 100–300 keV | 1.084 |
| Si 1 MeV | T | 0.3–1 MeV | 1.083 |
| Si 3 MeV | R | 0.3–1 MeV | 0.894 |

In every failing band, the uncollided (direct) photons carried the deviation.
The redistributed photons agreed within 1–2σ. The direct component is the
unattenuated source times straight-line attenuation, so these failures test
the bremsstrahlung source (BremsLib partial-wave DDCS against PenBrem's
angular shape) and the electron transport, not the photon tracker.
`photon-full-track-thick-brem` is a photon-transport claim. Totals and direct
counts are therefore reported, not gated. Redistributed counts and fractions
and W K fluorescence lines are gated. The source difference stays a
documented, reported discrepancy, and a separate creation-level
emission-angle comparison is the follow-up.

The same revision fixed a reducer error: Geant4 fluorescence photons that
escaped uncollided were classed as direct, whereas PyRITE's direct means an
uncollided *source* photon. Direct now also requires the `eBrem` creator.

## Running

```bash
# lab box, staging root ~/.local/opt/pyrite-issue-341
python3 make_macros.py                      # writes *.mac and cases.txt
GEANT4_ENV=... MICROMAMBA=... sbatch --export=ALL run_geant4.sbatch
PYRITE_CHECKOUT=$PWD/code PYRITE_HOME=$PWD/home sbatch --export=ALL run_pyrite.sbatch
# reduce
python compare.py reduce-geant4 CASE results/CASE_s*.log.gz
python compare.py reduce-pyrite CASE results/CASE_pyrite_*.npz
python compare.py --output report.json
```

`PYRITE_HOME` is a dedicated data root holding the pinned tables and
datasets, including `epdl-differential`. The staging root holds its own
`git archive` checkout and pixi environment, so neither the shared remote
workspace nor its table store is touched.

## Results

Collected 2026-10-24: Geant4 job 2022 and mixture-proposal PyRITE job 2324,
20,000 PyRITE primaries per case. **98 of 100 revised gates pass.** Both
failures are reflected W at 300 keV in the 1–10 keV band:

| Observable | PyRITE | Geant4 | Combined SE | Gate limit |
|---|---|---|---|---|
| Redistributed photons / primary | 0.00012457 | 0.00010420 | 0.00000369 | 0.00001106 |
| Redistributed fraction | 0.34205 | 0.30737 | 0.00905 | 0.02715 |

The redistributed yield is 19.6% high (5.5 combined SE); the fraction is
0.03468 high (3.8 combined SE). The complete-cascade reference below
resolves both; the historical result alone does not anchor the claim. The v1 uniform-proposal job 2048 passed only
with broad, heavy-tailed errors and is not anchoring evidence; its reductions
remain in `results-v1-uniform/` on the box. In the gated redistributed-yield
bands of v2, PyRITE SE / Geant4 SE ranges from 0.36 to 1.42.

The reducer now preserves paired history-block covariance for redistributed
fractions and continuum-subtracted line counts. Previously it treated the
fraction denominator as exact and combined line-window errors as independent.
The two failures persist with these repairs. Gate tolerances are unchanged.

`provenance.json` pins the original and committed reduction hashes, job IDs,
proposal, and remote-verified source hashes. The tested pre-rebase commit is
`c2cb361a`; its source sampler, emission scorer and benchmark hashes match
the implementation in `13dc5f2b`. The compact gzip records retain each
history block's counts projected onto every reported band and line window,
plus sample sizes and original metadata. They discard fine spectral shape;
they preserve every mean, SE and covariance used by this check. The full
65 MB JSON reductions remain in the staging checkout on the box.

To compact a freshly reduced file, then reproduce the failing comparison:

```bash
pixi run python checks/photon_full_track/compare.py compact RAW.json OUTPUT.json.gz
pixi run python checks/photon_full_track/compare.py --output report.json
```

The comparison requires all eight cases and returns 1 for the two known
failures. Fast regression tests require exactly those failures, so a changed
outcome requires explicit adjudication rather than silently relaxing a gate.

`emission-angles.txt` records job 2293 against the Geant4 100,000-primary
pilot logs (10,000 PyRITE primaries per case). It is a report-only diagnostic:
some large photon-energy fractions have more forward PyRITE emission, with
mean-cosine differences up to 9.9 nominal SE. These selected-photon errors
are not history-clustered; they are descriptive, not significance gates.
This source difference does not identify the cause of the low-energy W
redistribution failure. See the [validation evidence](../../docs/validation/radiation-physics/photon-full-track-thick-brem.md).

## Matched incident-photon cascade diagnostic

`monoenergetic.py` removes the electron/bremsstrahlung source difference:
12, 20 and 30 keV photons enter the same 0.1 mm W slab normally, 1 nm
upstream of its entrance face. The finite footprint and both apertures match
the full-track check. `run_monoenergetic.sbatch` runs three Geant4 arms per
energy plus the PyRITE CPU photon-only reference. All charged secondaries are
killed, including generated Auger electrons.

The arms distinguish disabling Auger transitions (`auger-off`, the original
reference), enabling them with the original large charged production cuts
(`auger-cut`), and enabling them with deexcitation cuts ignored (`cascade`).
In Geant4 11.4.2, `G4UAtomicDeexcitation::GenerateAuger` returns before adding
daughter vacancies when Auger is disabled or the emitted electron is below
its production cut. Killing a generated electron later in the stacking
action preserves its daughter vacancies. Thus disabling Auger generation
does not implement PyRITE's full vacancy cascade with discarded electrons.
Source: [Geant4 11.4.2 atomic deexcitation](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/lowenergy/src/G4UAtomicDeexcitation.cc).

From an isolated, committed checkout on the box:

```bash
pixi install --locked
pixi run python checks/photon_full_track/monoenergetic.py macros macros --events 100000
mkdir -p results
# Set PHOTON_DATA_ROOT, PHOTON_G4_ROOT, PHOTON_G4_ENV and PHOTON_MICROMAMBA
# to the pinned data home, original TestEm5 staging root, Geant4 env and runner.
sbatch --export=ALL checks/photon_full_track/run_monoenergetic.sbatch
pixi run python checks/photon_full_track/monoenergetic.py summary results/w_20kev_cascade.json
```

Reductions retain 100 equal incident-history blocks, including zero-hit
blocks, with total/direct/redistributed spectra and Geant4 creator-resolved
spectra. Primary gamma escape is direct only when its energy and direction
are unchanged; fluorescence is always redistributed. Summaries report
photons per incident photon and block standard errors for the 1–10 keV
band and W L-alpha/L-beta windows. These are report-only diagnostics, with
no new gates or ledger promotion. They do not by themselves establish the
cause or resolution of the thick-target electron-source discrepancy.

## Complete-cascade full-track rerun

Generate a separate reference arm without overwriting the historical macros
or reference records. The default macro generator still reproduces all 59
historical inputs exactly. The explicit cascade arm changes only Auger
generation, deexcitation cut handling and the output name; electron source,
transport, geometry, seeds and charged-secondary suppression stay identical.

```bash
pixi run python checks/photon_full_track/make_macros.py --case w_0p3mev \
  --complete-cascade --output /path/to/isolated-staging
# In that directory, create results/ and set GEANT4_ENV, MICROMAMBA, and
# TESTEM5 to the existing pinned environment, runner and patched binary.
sbatch --array=1-10 --export=ALL /path/to/checkout/checks/photon_full_track/run_geant4.sbatch
pixi run python checks/photon_full_track/compare.py reduce-geant4-cascade \
  w_0p3mev cascade-reference.json /path/to/isolated-staging/results/*.log.gz
pixi run python checks/photon_full_track/compare.py compare-cascade \
  w_0p3mev cascade-reference.json --output cascade-report.json
```

The runner writes isolated per-task files and atomically publishes a compressed
log only after successful execution. Each shard retains resource measurements.
Reduction requires a completed electron-run summary with the declared primary
count/energy and enabled Auger plus ignore-cut flags in every log. Log hashes
join the reduced record. The targeted comparison uses the unchanged committed
PyRITE result and original gates, reports the historical reference separately,
and fails if a previously gated observable loses coverage. Other cases are
explicitly outside this rerun; its outcome cannot certify the full matrix.

Collected 2026-10-27: smoke job 2556 passed; full reference job **2557**
completed all ten million-electron shards, and reduction/comparison job
**2567** passed **11/11 W-case gates with no lost coverage**. Against the
unchanged PyRITE result, reflected 1–10 keV redistributed yield is
0.0001245723 / 0.0001256000 (ratio 0.9918), and redistributed fractions are
0.3420517 / 0.3488889. Both historical W failures clear without changing
tolerances or production models. `cascade-results/` retains compact blocks,
the report including historical comparisons, and provenance for tested
checkpoint `981c1141`. The historical matrix still reports 98/100. See the canonical
[W rerun evidence](../../docs/validation/radiation-physics/photon-full-track-thick-brem.md#matched-cascade-w-full-track-rerun-2026-10-27).

The remaining seven complete-cascade cases were collected on 2026-10-27:
array **2568** (49 million-primary shards), reduction **2577**, exit zero.
All **89/89** additional gates pass with no lost coverage; including W
300 keV, the corrected eight-case matrix passes **100/100**. Compact blocks,
reports and provenance are under `cascade-matrix-results/`. Historical
references and the 98/100 regression remain intact. After fresh-context
adjudication the ledger claim is `anchored` (2026-10-29). See the canonical
[corrected matrix evidence](../../docs/validation/radiation-physics/photon-full-track-thick-brem.md#complete-cascade-eight-case-matrix-2026-10-27).

`results/` was re-pinned on 2026-11-20 by the #1231 rerun (array **14198**,
tested commit `8fd3b1a16`, Compton Doppler broadening and Compton-vacancy
relaxation, same 20,000-primary configuration). Both outcomes are unchanged:
98/100 against the historical reference, with the same two W 300 keV
failures, and 100/100 against the complete-cascade references. The
complete-cascade reports were regenerated from the unchanged Geant4 records.
The numbers above are from the superseded job 2324 records. See
[the rerun evidence](../../docs/validation/radiation-physics/photon-full-track-thick-brem.md#compton-doppler-rerun-2026-11-20).

## Binary-compound secondary fluorescence (GaAs)

`alloy_fluorescence.py` compares secondary fluorescence in a binary target,
the original Plan's alloy comparison. Monoenergetic photons enter 0.2 mm of
GaAs normally, using the full-track footprint and both apertures. Geant4 uses
the NIST material `G4_GALLIUM_ARSENIDE` (5.31 g/cm³, Ga:As = 1:1), so the
existing patched TestEm5 needs no rebuild. PyRITE uses the same atom
densities. As Kα (10.51–10.54 keV) and Kβ (11.73 keV) lie above the Ga K edge
(10.367 keV), so As fluorescence re-excites Ga. GaAs is a compound, not a
metallic alloy, but the secondary-fluorescence physics is the same.

| Incident | Ga K source | Gated windows |
|---|---|---|
| 11.5 keV, below the As K edge (11.867 keV) | primary only | Ga Kα 9.0–9.5, Kβ 10.0–10.5 keV |
| 15, 30 keV | primary + As→Ga secondary | also As Kα 10.5–11.0, Kβ 11.5–12.0 keV |

Both engines kill charged secondaries at creation. Geant4 uses the
complete-cascade settings (Auger on, deexcitation cuts ignored). Gates were
fixed before any PyRITE spectrum was inspected. A window is gated when it
holds ≥ 1,000 Geant4 counts. It passes when
`|P − G| ≤ max(0.05 G, 3σ)` on raw window counts per incident photon. σ
combines both engines' independent history-block errors. The adjacent
single-bin windows leave no clean side windows, so there is no continuum
subtraction. PyRITE also reports the fraction of its Ga photoabsorptions
above the K edge that later flights cause (mostly As fluorescence). This
shows how large the secondary contribution under test is, and is not a gate.

Known unseparated difference: Geant4 uses its own EADL-derived fluorescence
data, against EADL2025. Since #1231 both engines Doppler-broaden Compton
scattering and relax its shell vacancy (PyRITE relaxes every EADL subshell
above the cutoff; Geant4 Penelope only identified shells for 5 < Z < 105).

```bash
# isolated git-archive checkout on the box, after `pixi install --locked`
pixi run python checks/photon_full_track/alloy_fluorescence.py macros macros \
  --events 100000 --shards 10
mkdir -p results
# PHOTON_DATA_ROOT, PHOTON_G4_ROOT, PHOTON_G4_ENV, PHOTON_MICROMAMBA as above
sbatch --export=ALL checks/photon_full_track/run_alloy_fluorescence.sbatch
for c in gaas_11p5kev gaas_15kev gaas_30kev; do for e in geant4 pyrite; do
  pixi run python checks/photon_full_track/alloy_fluorescence.py merge \
    alloy-results/${c}_$e.json.gz results/${c}_s*_$e.json.gz; done; done
pixi run python checks/photon_full_track/alloy_fluorescence.py compare alloy-results \
  --output alloy-results/report.json
```

To diagnose the reference, write `--physics emlivermore` macros, then submit
with `PHOTON_G4_PHYSICS=emlivermore` and `--array=1-30`. Merge into
`*_geant4_emlivermore.json.gz` and run `compare --geant4 emlivermore`. This
arm is report-only and uses the same gates.

Collected 2026-11-15 (`alloy-results/`): Penelope job **12771** passes **2/7**
pre-registered gates. Every Ga K failure is a PyRITE excess, up to 1.93 at
11.5 keV, where no secondary path exists; As K agrees within 1.3%. The
Livermore arm, job **12843**, passes **8/8** with the same gates. A rough
analytic Ga Kα estimate at 11.5 keV matches PyRITE and Livermore. The claim
`photon-alloy-secondary-fluorescence` was anchored against the Livermore
reference after fresh-context adjudication. An independent xraylib analytic
yield showed that Penelope's Ga K yield in GaAs is about 2× low, while
Penelope is correct for pure Ga, Ge and As. The window keyed `Ga_Kb` also
holds As Kα2, and `As_Ka` holds only As Kα1. See the
[validation evidence](../../docs/validation/radiation-physics/photon-alloy-secondary-fluorescence.md).

## 511 keV photon escape

`annihilation_escape.py` tests the photon part of annihilation-photon escape.
It is separate from positron transport, which the coupled-chain validation
covers. 510.99895 keV photons travel along +z in the thick-target W 4 mm and
Si 25 mm slabs from two source positions:

- `ext`: 1 nm upstream of the entrance face;
- `int`: mid-depth, standing in for a photon born at an annihilation point.

Footprint, apertures and charged-secondary suppression match the other checks,
and Geant4 uses complete vacancy cascades.

Gates were fixed before any spectrum from either engine was inspected. The
pre-registered reference is Geant4 `empenelope`; `emlivermore` is report-only.
Per configuration and aperture, an observable with ≥ 1,000 reference counts
passes when `|P − G| ≤ max(tol · G, 3σ)`:

| Observable | Tolerance |
|---|---|
| Uncollided (direct) counts, 504–520 keV | 2% |
| Redistributed counts, 10–100, 100–300, 300–504 keV | 5% |
| W only: raw W Kα window, 57–60 keV | 10% |

Both engines use impulse-approximation Compton scattering (Doppler
broadening, shell vacancies) since #1231. The earlier free-electron PyRITE
records under-predicted ungated W backscatter (internal source 100–300 keV
0.51, external 300–504 keV 0.20); the #1231 rerun (job 14196) gives 1.01 and
0.83, within counting statistics. See the
[validation page](../../docs/validation/radiation-physics/photon-annihilation-escape.md).

```bash
pixi run python checks/photon_full_track/annihilation_escape.py macros macros --events 100000
pixi run python checks/photon_full_track/annihilation_escape.py macros macros --events 100000 \
  --physics emlivermore
mkdir -p results
sbatch --export=ALL checks/photon_full_track/run_annihilation_escape.sbatch
PHOTON_G4_PHYSICS=emlivermore sbatch --export=ALL --array=1-40 \
  checks/photon_full_track/run_annihilation_escape.sbatch
# merge results/<config>_s*_{pyrite,geant4,geant4_emlivermore}.json.gz into
# escape-results/<config>_<arm>.json.gz, then:
pixi run python checks/photon_full_track/annihilation_escape.py compare escape-results \
  --output escape-results/report-penelope.json
```

The near-edge diagnostic for the GaAs comparison is `alloy_edge_scan.py`, run
with `run_alloy_edge_scan.sbatch`. It is a Geant4-only Penelope/Livermore
K-alpha scan over pure Ga, Ge and As and has no gate.

## Coupled tungsten incident-photon pilot (#2048)

`coupled_shower.py` freezes the contiguous pilot geometry before inspecting
spectra. A 4 MeV normal-incidence pencil photon starts 1 nm upstream of a
50 mm × 50 mm × 4 mm W slab. The two existing ordinary-hit apertures and the
vacuum frame transform are shared with the photon-only benchmarks. This first
slice exercises the charged feedback stage without relying on a bremsstrahlung
source estimator.

Generate distinct Geant4 11.4.2 TestEm5 Penelope macros with `--feedback` and
`--no-feedback` (stacking mode 0 or 3). Use the same complete atomic
de-excitation settings in both, with PIXE enabled to include charged-impact
vacancies. The production range cut is 1 nm, with a 300 nm charged-production sensitivity
arm selected from the cut conversion alone in job 22975. In tungsten, 300 nm
raises the e− and e+ production thresholds to 2.268 and 2.215 keV while the
gamma threshold stays at 990 eV and the charged tracking cutoff stays at
10 keV. The 10 nm setting is retained for replay of the original pilot.
Record the converted cuts per species and material. Range cuts are production
thresholds. Both macros set `lowestElectronEnergy 10 keV` separately from
the range cuts. Verify the effective e± tracking setting in the reference log
and confirm on a below-cutoff positron fixture that at-rest annihilation is kept
and terminal kinetic energy is deposited. PyRITE transports photons down to
1 keV. Reference interactions below the scoring floor and differences in
terminal bookkeeping remain qualification checks.

```bash
pixi run --locked python checks/photon_full_track/coupled_shower.py \
  macro /tmp/w-coupled.mac --events 100 --seed 204801 --feedback
pixi run --locked python checks/photon_full_track/coupled_shower.py \
  pyrite /tmp/w-photon-only.json --events 100 --seed 204802 --no-feedback
pixi run --locked python checks/photon_full_track/coupled_shower.py \
  reduce-geant4 /tmp/w-reference.json --events 100 --seed 204801 --feedback \
  --log /tmp/w-reference.log.gz
```

For the energy-accounting run, apply `patch_coupled_testem5.py` to the isolated
TestEm5 source after `patch_testem5.py`, then rebuild. It adds one `DEP`
record per event and a `CHG` record for each charged track leaving the vacuum
world. All energies use eV. Escaping secondary positrons carry a separate
two-electron-mass term, following TestEm5's existing leakage convention. The
reducer retains independent blocks for deposition, photon escape, charged
kinetic escape, escaping positron rest energy and the residual to the incident
4 MeV. A charged-stacking-off result intentionally has unaccounted energy
from discarded particles. The patched recorder preserves the existing
aperture scores. Summary-only smoke logs retain the aggregate TestEm5
deposition and leakage check.

The reduced PyRITE arm stores 100 independent history blocks per shard,
including blocks with zero hits, and the terminal energy ledger in eV. Direct
hits are uncollided incident photons. All descendants enter the redistributed
category, including photons returned by the charged stage. The 504–520 keV
interval includes its lower edge and excludes its upper edge.
It can contain a scattered continuum, so a separate creator-resolved tally is
required before it can be interpreted as an annihilation yield.

The aperture comparison gates use direct transmission, redistributed
transmission in 100–504 keV and 520–1000 keV, and the 504–520 keV window for
both apertures. Require at least 1,000 reference hits per gate and
`abs(P − G) <= max(relative tolerance × G, 3 × combined standard error)`.
Use 2% for direct transmission and 10% for the redistributed windows. A gate
with insufficient counts stays unqualified. Require the annihilation-region
on/off difference to exceed five combined standard errors in both engines
for at least one common aperture. Use independent reference random streams
across arms. The comparator requires the PyRITE arms to reuse the incident
histories and estimates their on/off uncertainty from paired block differences. The raw
energy ledger must close in each supported history. Before turning energy
partitions or creator-resolved yields into cross-code gates, define how
escaping positron rest energy, local deposition and terminal binding map to
the reference scorer.

`compare` accepts one or more reduced shards per arm and returns a nonzero
status for missing coverage, disagreements, or lack of feedback sensitivity.

```bash
pixi run --locked python checks/photon_full_track/coupled_shower.py \
  compare /tmp/w-report.json \
  --pyrite-on pyrite-on.json.gz --pyrite-off pyrite-off.json.gz \
  --geant4-on reference-on.json.gz --geant4-off reference-off.json.gz
```

Job 22930 retained 1,000 histories per arm in `coupled-pilot-results/`.
With feedback on, direct transmission was 733/1,000 in PyRITE and 735/1,000
in Geant4. The 504–520 keV count was 6 versus 5 in reflection and 7 versus 4
in transmission. These are raw pilot counts. The thinner continuum gates
had only 2–4 Geant4 hits, and no aperture gate qualified. Geant4's per-block
energy residual was at most 8.1 μeV over ten 4 MeV histories with feedback on.
PyRITE resolved every history and its internal ledger closed. The 10 nm
diagnostic converted to the same 990 eV gamma and e± production thresholds
as 1 nm, so it supplies no cut-sensitivity evidence.

### Contiguous comparison results

Array 22995 completed all 20 shards. The local reducer verified every shard
manifest after dependent job 22996 was cancelled. The frozen comparison
qualified and passed all five aperture gates with 100,000 histories per
PyRITE arm and 1,000,000 per Geant4 arm. Both apertures passed the paired
PyRITE and independent Geant4 feedback-sensitivity requirements. Direct
transmission was 0.731930 versus 0.732685 per primary. The 504–520 keV
window yielded 0.007220 versus 0.007686 in reflection and 0.007170 versus
0.007577 in transmission.

Changing the Geant4 production cut from 1 to 300 nm shifted the five gate
observables by at most 1.82% or 1.10 combined standard errors. For the
nominal Geant4 arm, the maximum absolute energy residual per 500-history
block was 76 μeV. Including deposition, binding and signed transition
terms in the locally retained energy gives 748.110 keV per primary in
PyRITE versus 748.903 keV deposited in Geant4. Escaping photon energy was
3.214916 versus 3.213550 MeV per primary. PyRITE's escaped charged-energy
term and Geant4's charged kinetic plus escaping positron rest terms were
36.974 and 37.547 keV per primary, respectively. The energy partitions
are diagnostics.

`coupled-contiguous-results/` retains the reduced blocks, checksums and gate
report. This evidence covers the contiguous incident-photon case. Creator replay 23065 reproduced all 20 original
PyRITE shards exactly before adding the creator columns. In 504–520 keV,
the annihilation-origin yields were 0.007170 versus 0.007628 in reflection
and 0.006990 versus 0.007408 in transmission, in photons per incident photon.
PyRITE and Geant4 differ by 1.61 and 1.49 combined standard errors,
respectively. The creator yields are a separate diagnostic beside the
preregistered total-window gates. The held-out electron comparison is
reported below.

### Creator-resolved and electron-driven follow-up

Run `coupled_shower.py pyrite --creators` with the original shard IDs and
seeds to replay the incident-photon comparison with creator-resolved hits.
The diagnostic records emitted annihilation keys and follows the surviving
photon through Compton and Rayleigh interactions. A new relaxation photon
keeps its own origin. Creator recording leaves the history draws, spectral
weights and energy ledger unchanged.

`electron_shower.py pyrite` runs the public aperture selector for a 4 MeV
electron pencil on the same W slab and forward aperture, with a 1 keV charged
tracking cutoff for the electron-driven comparison. Each invocation is one
independent primary-history block. Its reported bin integrals are weighted
photons per primary. The optional `--filtered` scene adds a named 1 mm W
plate centred 6.5 mm from the target entrance, with a 2 mm vacuum gap.

For the Geant4 arms, copy the isolated coupled TestEm5 source, apply
`patch_electron_testem5.py`, and rebuild. It selects primary bremsstrahlung
roots and their descendants. The `--filtered` build adds the same plate.
Use `electron_shower.py macro` and run it with the matching build, then use
`electron_shower.py reduce-geant4` with the corresponding feedback and filter
flags. The source comparator uses ordinary aperture hits with an exclusive
direct category. The PyRITE estimator's weighted emission samples leave its
primary loss budget untouched. Compare per-primary aperture yields and compare
feedback effects within each engine. Source model and charged-secondary
production differences need adjudication before defining a qualifying gate.

Job 23064 completed both feedback arms with and without the named plate.
Each arm used 8 PyRITE primaries and 1,280 proposals against 1,000 Geant4
primaries. Both Geant4 builds captured the selected photon lineage. The
named W plate passed its Geant4 overlap check. Every PyRITE arm preserved
the same primary source identity. The smoke records are retained under
`coupled-electron-smoke-results/`. These populations exercise the paths
and provide no quantitative acceptance decision.

For sizing, `electron_shower.py compare` takes two or more independently
seeded shards per arm. Within each PyRITE seed it compares feedback on and
off using a shared source identity, exposure and photon proposal budget.
It reports the complete and paired-difference standard errors, in photons
per primary. Geant4 arms use independent seeds and retain all history
blocks. The command reports each frozen histogram bin and their aggregate
above 100 keV. This is a sizing report. Pass
`--directional-nodes 64` consistently across newly generated PyRITE arms
to control work in the separate legacy directional scorer. The two-primary
seeded fixture returned identical aperture bin integrals with the default
and the 64-node directional grid.

### Electron-source sizing and held-out gates

Sizing array 23079 completed all 12 paired shards. Each geometry used
96 PyRITE primaries and 300,000 Geant4 primaries per feedback arm. In the
504–520 keV window the feedback increments were:

| Geometry | PyRITE | Geant4 |
| --- | ---: | ---: |
| Contiguous | (1.89 ± 0.90) × 10⁻⁴ | (2.40 ± 0.52) × 10⁻⁴ |
| Named W filter | (2.30 ± 0.92) × 10⁻⁴ | (2.63 ± 0.49) × 10⁻⁴ |

Values are photons per incident electron and one standard error. The
filtered-minus-contiguous feedback increment was (4.07 ± 4.07) × 10⁻⁵ in
PyRITE with shared seeds across geometries and (2.33 ± 7.13) × 10⁻⁵ in Geant4.
The filtered spectrum includes feedback from the target and filter. The
current difference has insufficient precision to establish the filter's
separate contribution. The paired blocks, full per-bin outputs and sizing
diagnostics live under `coupled-electron-sizing-results/`.

For the held-out contiguous experiment, use 96 fresh paired PyRITE shards
of eight primaries and 160 proposals per primary, with the 64-node
directional grid. Use 96 independent Geant4 shards of 25,000 primaries for
each arm. Freeze the following rules before reading those results:

- Require at least 768 PyRITE primaries, 2.4 million Geant4 primaries per
  arm, and 1,000 Geant4 feedback-on redistributed hits in 504–520 keV.
  The sizing point estimates project 544 PyRITE primaries for a five-SE
  feedback signal and 1.84 million Geant4 primaries for the hit threshold.
- Require the 504–520 keV feedback increment to exceed five standard errors
  within each engine. Compare the increments using the paired PyRITE
  difference and independent Geant4 arms.
- Require agreement for the 511 keV feedback increment and the total direct
  and redistributed yields above 100 keV. Use the contiguous-photon
  comparison's 10% redistributed-yield allowance or three combined standard errors,
  whichever is larger. Report individual continuum bands separately.

Use `electron_shower.py compare --qualify-contiguous` for the held-out
comparison. Keep the filtered sizing results separate. Its follow-up needs
an observable that isolates filter-born charged feedback.

### Held-out contiguous electron results

QLMC array 23151 completed all 96 shards. All three frozen agreement
gates passed with 768 PyRITE primaries and 2.4 million Geant4 primaries
per arm. The Geant4 feedback-on arm had 1,132 redistributed hits in the
504–520 keV window, above the 1,000-hit threshold.

| Observable (photons per incident electron) | PyRITE | Geant4 |
| --- | ---: | ---: |
| Direct yield above 100 keV | 0.042816 ± 0.001449 | 0.043145 ± 0.000132 |
| Redistributed yield above 100 keV | 0.011684 ± 0.000505 | 0.010586 ± 0.000067 |
| 504–520 keV feedback increment | 0.0002279 ± 0.0000414 | 0.0002463 ± 0.0000169 |

Uncertainties are one standard error. The 504–520 keV on/off increment
was 5.51 SE in PyRITE and 14.57 SE in Geant4. The redistributed yield
above 100 keV was 10.37% higher in PyRITE and passed by the frozen
three-combined-SE criterion. The 504–520 keV window includes continuum.

The collected records in `coupled-electron-contiguous-results/` retain
each independent PyRITE shard and all Geant4 history blocks. The
provenance records the input and output hashes, seed ranges and resource
use. The regression replays the four arms and checks the frozen decisions.
The independent replay anchored the two contiguous cases. See the
[benchmark evidence](../../docs/validation/radiation-physics/photon-coupled-shower-benchmark.md).
The filtered-minus-contiguous pilot served for sizing. The
[named-filter comparison](#named-filter-feedback) isolates the plate's
contribution with both bodies present.

## Named-filter feedback

`filter_feedback.py` uses the #2048 electron scene with the 1 mm named
tungsten plate. It scores primary bremsstrahlung roots generated in the
target and follows their descendants through both bodies. PyRITE disables
primary re-entry. Geant4 continues to track the primary after target
exit but excludes primary radiation generated in the plate. The analysis
pairs each forward aperture hit with the same history after removing
all subtrees rooted at a charged daughter of a photon in the plate.
The subtraction is exact for the linear, independent-particle tally.
No second shower supplies the matched control.

The two ancestry bits record target and filter births. A target-born
charge entering the plate keeps its original bit. A later photon
conversion there adds the filter bit. Each tagged hit contributes once
to the integral over [100, 4100) keV. The upper edge includes the source
endpoint. The [504, 520) keV subwindow is diagnostic. Each block retains
the full primary count, including electrons with no detected photons.

PyRITE uses `simulate` with `charged_feedback=True`, the per-electron CPU
core, 160 weighted proposals per incident electron and 64 directional
nodes. Validation-only instrumentation places the bits in the continuum
source-kind field at the charged return. It uses the incoming charged
vertex and the production parent map, including after re-entry. A smoke
replay compares all aperture bins and identities with unmodified scoring.
The common campaign screen may emit a `ThickTargetWarning` before the
aperture pass. This measurement uses the coupled aperture histories.
Capture requires a complete ledger and reproduces the integrated
production aperture from the tagged exits.

The Geant4 patch tags daughters in the [production
step](https://github.com/Geant4/geant4/blob/v11.4.2/source/track/src/G4Step.cc)
using the pre-step physical volume, before the standard TestEm5
absorber-only return. Both engines also have a separate physical veto
control for setup. In this build only, stacking mode 3 kills photon-born
charges in the filter and retains target-born feedback.

Use `pyrite remote sync --pin` and its printed exports. In that deployment,
submit `checks/photon_full_track/run_filter_feedback.sbatch setup` with four
CPUs and 8 GiB on the CPU node holding the #2048 TestEm5 source and
Geant4 environment. Setup checks the source digest, applies
`filter-lineage.patch`, records the executable and library hashes and
checks forward, reverse and off-axis geantino paths. The two acquisition
modes take `pyrite SETUP_JOB FIRST_SEED` or `geant4 SETUP_JOB FIRST_SEED`.
The array index is added to the first seed. Each PyRITE shard owns eight
incident electrons and each Geant4 shard has 100 blocks of 250 electrons.
The raw logs, resource measurements, compact counts and checksums live
under `~/runs/2063/<job-id>/`.

The [frozen protocol](named-filter-results/protocol.json) specifies the
acquisition revision, patched Geant4 build, reference macro, cuts and
production identities. With the 1 nm nominal range cut TestEm5 reports
990 eV for gamma, electron and positron production in W. The tracking
setting is 1 keV. Fluorescence, Auger, PIXE and de-excitation ignoring
cuts are on. Energy-loss fluctuations are off. In PyRITE the CPU scene
uses named catalog material, transports electrons above 1 keV and admits
all positrons. Primary re-entry is off. Each charged lineage can visit
up to 64 material bodies in one stage. There are at most 64 coupling
rounds, 64 relaxation rounds per material stage and 1,000 photon
generations per photon transport call. Unresolved histories fail capture.
Both bodies use the same W definition in each engine. The catalog has two
atoms per 3.1648 Å cubic cell. TestEm5 uses 19.30 g/cm³ and 183.85 g/mol,
about 0.20% more atoms per volume. Both keep their #2048 definitions.

The [setup record](named-filter-results/setup.json.gz) contains the
boundary traces and both physical veto pairs from job 26141. All setup and
sizing histories are excluded from the decision.
PyRITE sizing job 26174 gave a mean of 2.29 standard errors in 32
blocks. At fixed variance 960 blocks project to 12.6 standard errors,
with margin for the sparse weights. Geant4 sizing job 26144 gave
106 tagged hits in 600,000 primaries, projecting to about 1,767 hits
in ten million. The held-out exposure is fixed before acquisition.

| Engine | Array indices | Seeds, inclusive | Blocks × electrons |
| --- | --- | --- | ---: |
| PyRITE | 0–959 | 20640000–20640959 | 960 × 8 |
| Geant4 | 0–399 | 20650000–20650399 | 40,000 × 250 |

The [extra crossing control](named-filter-results/crossing-control.json.gz)
uses the first PyRITE sizing seed with positive target-only and filter-only
scores and charged entries in both directions. Job 26226 repeated seed
20631004 with `--verify-untagged` and separately with `--veto`. The veto
kept two entries into the plate and one return to the target. It preserved
the target-only weight and removed all filter-tagged weight. This is an
attribution check outside the held-out comparison.

The sole comparison uses the difference in [100, 4100) keV. Compute it
within each block by summing the disjoint filter-only and mixed weights.
Divide by all incident electrons in the block, then estimate the mean and
its standard error across independent blocks. This retains covariance
between the full and pruned scores. No proposal or solid-angle factor
enters the result. Require all seeds, electron and positron births in
both bodies, charged entries across the gap in both directions, target-only
hits in each engine and at least 1,000 tagged Geant4 hits. Each engine's
mean must exceed five positive standard errors. Apply the [contiguous
comparison rule](../../docs/validation/radiation-physics/photon-coupled-shower-benchmark.md#estimator-and-decisions)
for redistributed photons. The absolute difference must fit the larger of
10% of the Geant4 mean and three combined standard errors. This allows
for different source and secondary models. The errors quantify Monte
Carlo sampling only.

### Rebuild the reference inputs

To check the source without the archived build, start with a clean
[Geant4 v11.4.2 tree](https://github.com/Geant4/geant4/tree/8cc04f65977807f1848da7b958c421cd5e162f26/examples/extended/electromagnetic/TestEm5)
in `$G4`. Use the PyRITE acquisition revision recorded in the protocol.
From the repository root run

```bash
example="$G4/examples/extended/electromagnetic/TestEm5"
check=checks/photon_full_track
patch --batch --fuzz=0 -p1 -d "$G4" < checks/full_track_bremslib/geant4-testem5-emission.patch
pixi run --locked python checks/mev_full_track/patch_tracking.py "$example/src/TrackingAction.cc"
pixi run --locked python "$check/patch_testem5.py" "$example/src"
pixi run --locked python "$check/patch_coupled_testem5.py" "$example/src"
pixi run --locked python "$check/patch_electron_testem5.py" --filtered "$example/src"
patch --batch --fuzz=0 -p1 -d "$example" < "$check/filter-lineage.patch"
```

The `source_hash` function in `run_filter_feedback.sbatch` covers `src/`,
`include/`, `TestEm5.cc` and `CMakeLists.txt`. The values immediately
before and after the last patch must match `source_23064_sha256` and
`patched_source_sha256`. The setup job starts at the former and applies
the last patch itself.

### PyRITE acquisition revision

The arrays used `aee470796`, before the branch was rebased. If that commit
is unavailable, apply the patch from `5d2f271fa` to base `7f5421ff6`. This
reproduces all ten changed files and the original source tree. Check the
acquisition file hashes in the frozen protocol. The new base shares rate
lookups across identical compositions, including these two W bodies.
Their separate region indices still determine each charged birth.

The deployment `code_digest` also includes 11 user-catalog beam, detector
and profile definitions. The scene uses an explicit beam and aperture and
no material overrides. To compare clean checkouts independently of these
presets, apply `inventory_digest` from
`src/pyrite/remote/_deployment_files.py` to the `code` mapping in
`.pyrite-deployment.json` after excluding `user-catalog/` paths.

| Pin | Tracked inputs | SHA-256 of the tracked inventory |
| --- | ---: | --- |
| `aee470796` | 5,834 | `e6f68ac7592318ea8687568fd978a91fb6205ff177540d636f01f1f561ec001b` |
| `e7d305f38` | 5,858 | `99f94df838839383d60d3a24d867c86c71dfa6ab92f7e60bbd744c4773f0b00f` |

[Job 27380](named-filter-results/rebase-parity.json) repeated both
PyRITE control pairs and every 120th held-out seed, starting at 20640000,
on the rebased revision `e7d305f38`. All twelve compressed captures
matched byte for byte. These repeats check continuity across the change
and contribute no additional exposure. The qualification uses only the
original arrays.

### Replay and collection

Replay the [named-filter measurement](../../docs/validation/radiation-physics/photon-named-filter-feedback.md)
without Geant4, transport tables or a cluster connection.

```bash
pixi run --locked python checks/photon_full_track/filter_replay.py
```

The replay checks the protocol, setup controls and compact file hashes.
It verifies the complete seed ranges, production settings and reference
macros. Each block's full count must equal its control plus its tagged
count. The replay reproduces the counts, errors, limits and decisions.
A failed decision exits nonzero.

To collect the arrays again, first check each shard's `SHA256SUMS` on
the cluster, including the original Geant4 logs. Copy the job directories
with their numeric names and `shard-NNNN` subdirectories. The transfer
may omit `geant4.log.gz` after verification. The reducer checks the log
digest in each captured row against its shard manifest. The destination
must be new.

```bash
pixi run --locked python checks/photon_full_track/filter_replay.py \
    --collect scratch/2063/26207 scratch/2063/26208 \
    --output scratch/2063/recollected
```

Each compact row contains one seed, its raw capture digest and the block
counts. The PyRITE rows retain their production provenance. The Geant4
rows retain the macro and log digests. The joined manifest digest covers
the original `SHA256SUMS` files concatenated in shard order. Resource
totals sum the timed commands across shards and report peak resident
memory for one command. They exclude queue time.

Job 27600 checked all 400 raw logs in TestEm5 coordinates. For a forward
exit at `(X,Y,Z)` mm with direction `(u,v,w)`, the independent projection
requires `u > 0`, `X < 102` and
`max(abs(Y*u + (102-X)*v), abs(Z*u + (102-X)*w)) <= 50*u`.
Grouping by `event_id // 250` reproduced all six tallies in each of the
40,000 blocks. The joined manifest digest also matched.
