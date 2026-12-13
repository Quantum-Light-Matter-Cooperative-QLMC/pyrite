# MeV full-track transport against Geant4 (issue #439)

An opt-in comparison of PyRITE's production electron transport with Geant4
11.4.2 TestEm5 for W and Si at 3, 10, 30, 50 and 100 MeV. It is the evidence
for the `mev-full-track-transport` ledger claim and does not sign it off.
Heavy runs go to the lab box; the repository keeps the scripts, the reduced
Geant4 references (`reference/*.json`) and the reduced PyRITE results
(`results/*.json`).

## Cases

Electron pencil beams at normal incidence on a 1 cm × 1 cm slab:

| Target | Thickness | t/X₀ | Energies | Primaries per case |
|---|---:|---:|---|---:|
| W, 19.3 g/cm³ | 100 µm | 0.029 | 3, 10, 30, 50, 100 MeV | 100,000 |
| Si, 2.329 g/cm³ (Geant4 2.33) | 1 mm | 0.011 | 3, 10, 30, 50, 100 MeV | 100,000 |

Both targets are below the thick-target screen, so photon transport is not
needed, and radiative loss is a large share of the energy loss (it dominates
in W above ~10 MeV).

## Geant4 reference

The TestEm5 source is the #182 emission build
(`../full_track_bremslib/GEANT4_BUILD.md`, `geant4-testem5-emission.patch`:
histogram 63 and one `EBREM` line per primary eBrem photon). On top of it,
`patch_tracking.py` prints one `EXIT` line per primary: event, fate (`T`
transmitted, `R` reflected, `A` otherwise), kinetic energy and direction. A
primary that ends with `A` and nonzero energy left through a side face.

`make_macros.py` writes the ten macros. The physics matches PyRITE's scope:

- `empenelope`, Goudsmit–Saunderson multiple scattering;
- no loss fluctuations, no fluorescence;
- 10 keV electron stop;
- photons above the 990 eV PenBrem floor (1 nm gamma range cut);
- no delta rays (1 km electron range cut);
- every secondary killed at creation without depositing energy
  (`killSecondaries 2`), so only the primary is transported.

TestEm5's printed "energy deposit" is `E0 − leakage`, so with killed photons
it includes their energy. The comparison therefore takes the continuous
deposit per event from the logs, as `E0 − E_exit − Σk`.

`run_geant4.sbatch` runs one macro per array task (`cases.txt` lists them).
Lab-box job 1706 (2026-10-22) produced the logs reduced into `reference/`.

## PyRITE

`pyrite_bench.py` runs the production stack on the same cases:

- ELSEPA elastic scattering (Si: catalog muffin-tin table);
- SBETHE collision stopping;
- coupled BremsLib radiative loss at `kc` = 1 keV, with Ter-Mikaelian
  suppression at the layer plasma energy and the SB85 e–e term;
- Kawrakow atomic-electron deflection;
- midpoint energy, no straggling, 10 keV stop, per-electron CPU core
  (`--transport-core lockstep` runs the lockstep core instead, #1618);
- the same 1 cm footprint.

Only the primary is transported. Elastic scattering is analog, so a primary
scattered to grazing can need ~10⁵ steps (W at 3 MeV). The driver therefore
raises `max_steps` to 300,000 and runs 50-primary batches, because rows are
preallocated as batch × `max_steps`. `run_pyrite.sbatch` runs ten 10,000-primary
shards per case. `run_control.sbatch` runs the point-nucleus control below.

## Comparison

```bash
pixi run python checks/mev_full_track/compare.py reduce-geant4 RAW_DIR
pixi run python checks/mev_full_track/compare.py reduce-pyrite RAW_DIR
pixi run python checks/mev_full_track/compare.py --output report.json
pixi run python checks/mev_full_track/compare.py reduce-pyrite RAW_DIR --variant point
pixi run python checks/mev_full_track/compare.py --variant point
```

The gates were fixed before any PyRITE result was inspected. An observable
passes when `|PyRITE − Geant4| ≤ max(5 % of Geant4, 3σ)`, with σ combining
both per-primary standard errors. Gated: the fraction not transmitted; the
mean continuous deposit; the mean energy loss of transmitted primaries; the
mean and rms exit angle; photon energy per primary for `k ≥ 10 keV` and
`k ≥ 100 keV`; and the photon count for `k ≥ 100 keV`.

Reported, not gated:

- photon counts above 1 and 10 keV, because PenBrem has no Ter-Mikaelian
  suppression (`γħω_p` reaches 16 keV for W at 100 MeV);
- the isolated model check: BremsLib vacuum moments on Geant4's own
  track-length spectrum (h63) against Geant4's photons;
- the implementation check: PyRITE's realized photons against BremsLib
  moments on its own track-length spectrum;
- Kolmogorov distances of the binned loss, angle and photon spectra.

## Results

Lab-box job 1840 (2026-10-22), 100,000 primaries per case, PyRITE/Geant4:

| Case | Not transmitted | Deposit | Transmitted loss | θ_mean | θ_rms | Photon E ≥ 10 keV | Photon N ≥ 100 keV | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| W 3 MeV | 1.029 | 1.035 | 1.027 | 0.993 | 0.993 | 1.023 | 1.039 | pass |
| W 10 MeV | 0.917 | 1.013 | 1.001 | 0.996 | 0.993 | 0.988 | 1.010 | pass |
| W 30 MeV | 0.63 | 1.005 | 1.009 | 0.991 | 0.965 | 1.012 | 1.008 | pass |
| W 50 MeV | 0.83 | 1.001 | 1.024 | 0.987 | **0.928** | 1.029 | 1.020 | θ_rms fails |
| W 100 MeV | 0.81 | 0.998 | 1.023 | 0.989 | **0.926** | 1.026 | 1.019 | θ_rms fails |
| Si 3 MeV | 1.082 | 1.009 | 1.009 | 1.000 | 0.999 | 1.036 | 1.052 | pass |
| Si 10 MeV | 0.91 | 1.002 | 1.009 | 1.007 | 1.006 | 1.039 | 1.032 | pass |
| Si 30 MeV | 1.13 | 1.001 | 1.005 | 0.997 | 0.982 | 1.008 | 1.028 | pass |
| Si 50 MeV | 1.00 | 1.000 | 1.017 | 0.994 | 0.949 | 1.032 | 1.011 | pass |
| Si 100 MeV | 0.33 | 0.999 | 1.006 | 0.999 | 0.959 | 1.008 | 1.015 | pass |

Non-transmitted fractions above 10 MeV are a few to a few tens of primaries,
so their ratios carry large errors. All of them pass within 3σ.

- **Exit-angle tail.** For W at 50 and 100 MeV, the rms over θ below
  0.2–0.5 rad agrees within 0.5 %. The θ_rms deficit comes from the 0.1–1 %
  of primaries that leave above ~0.3 rad, where PyRITE has 15–45 % fewer.
  Geant4's GS Mott correction uses the Mott DCS of a point nucleus
  (`G4GSMottCorrection.hh`). PyRITE's ELSEPA tables use a Fermi charge
  distribution. In W, ELSEPA's Fermi/point DCS ratio is 0.37 at 1 rad and
  50 MeV, against an observed tail ratio of 0.32 ± 0.08. At 0.5 rad and
  100 MeV it is 0.54, against 0.60 ± 0.08.
- **Point-nucleus control.** Lab-box job 1968 reran W 50 and 100 MeV with a
  point-nucleus table from `point_nucleus_table.py` (`run_control.sbatch`,
  `pyrite_bench.py --elastic-npz`). Every gate passes. θ_rms is 0.981 and
  0.988 and θ_mean 0.998 and 0.999; the other observables are unchanged
  (`results/<case>_point.json`). The two failures are therefore a difference
  in the reference's nuclear model, not in transport.
- **Photons.** PyRITE's realized hard photons match its own BremsLib partition
  on its own track-length spectrum within 1.5 % in every case (the
  implementation check). On Geant4's track, BremsLib gives 1–4 % more photon
  energy than PenBrem (the isolated model check). Photon counts above 1 keV
  are 15–24 % below Geant4 for W at 30 MeV and above, because PenBrem has no
  dielectric suppression.
- **Loss spectrum.** Without fluctuations the transmitted-loss peak is nearly
  deterministic. For W at 30 and 100 MeV it falls on a log-bin edge, which
  is why `ks_loss` is about 0.5 there. The mean losses differ by less than
  0.5 %.

`tests/montecarlo/transport/test_mev_full_track.py` pins these reductions and the
control. It also reruns Si 30 MeV and W 10 MeV at 300 primaries against the
Geant4 gates; these runs are marked slow.

### ELSEPA point-nucleus runs

One `elscata` run of the point-nucleus deck over all 61 production energies
returns a first transport cross section that stops falling above ~1 MeV: 7×
the Fermi value at 25 MeV and 92× at 100 MeV. Run alone, the same energy
gives 1.09× and 1.27×. The first control (job 1948) used such a table and is
discarded. `point_nucleus_table.py` now runs one energy per call. Before
writing the table, it checks that the Fermi deck run the same way reproduces
the production table within 1e-6, so the production table is not affected.

## Lab-box table incident

The first PyRITE attempts on the lab box ran against 28 ELSEPA stub tables in
the box's workspace store (#654). These gave near-isotropic scattering, so
95 % of 1 MeV electrons backscattered from 10 µm Si. The stubs were
quarantined and the verified tables restored before job 1775. No result here
comes from the stubs.

## Experimental 300 MeV and 1 GeV comparison (#440)

The four high-energy cases use the same targets, footprint, observables,
cuts and statistical gates. They exercise the [CPU slab reference](../../docs/validation/beam-transport/high-energy-slab.md).
It uses analogue ELSEPA, continuous SBETHE, a 0.5% continuous-loss cap,
dielectric suppression throughout, and Seltzer–Berger with bulk Migdal
suppression and experimental angular transfer above 100 MeV. It omits
the production Kawrakow angular correction. Batch seeds are 44000 plus
the zero-based batch number. The isolated diagnostic folds the vacuum
energy law through Geant4 tracks. The implementation diagnostic folds
the suppressed law through PyRITE tracks. Neither validates photon angles.

Use the pinned remote deployment and its preflight. The CPU job needs
a Fortran compiler, installed SBETHE database, ELSEPA and BremsLib
tables, and the pinned Seltzer–Berger spectrum. In a fresh staging
directory run `make_macros.py --high-energy` via the project runner.
List the four resulting macros in `cases.txt`. Run the patched TestEm5
array with indices 1–4. For PyRITE use `TRANSPORT_CORE=highenergy` and
indices 1–40 for `run_pyrite.sbatch`. Each case has ten 10,000-primary
shards, with first batch 200 times the zero-based shard number.

Pass `--variant highenergy` to each of the three `compare.py` modes
(`reduce-geant4`, `reduce-pyrite`, `compare`). Missing cases, incomplete
shard ranges and counts other than 100,000 fail the high-energy checks.
Legacy invocations retain their original energy grid and seeds.

For the FP64 per-electron flight-loop candidate, use
`TRANSPORT_CORE=highenergy-flight` with the same 40 shards, then pass
`--variant highenergy-flight` to `reduce-pyrite` and `compare`. It uses
the same Geant4 records and gates, adds Kawrakow deflection and checks
BremsLib through 100 MeV. Above 100 MeV it uses moment tables validated against exact
quadrature of suppressed Seltzer–Berger panels staged at 40 intervals per decade.
Use a separate raw-output directory for each candidate revision.

### EGSnrc primary reference

The standalone AGPL-3.0-or-later scorer in `egsnrc/` adapts the #1897
application (commit `3e96d9dc6`) to record the primary exit cosine. It
communicates via text files. Use EGSnrc v2026 at
`bd49a47aae3938f49f4100b8e018091861408b19` with the egs++ libraries
built by `HEN_HOUSE/scripts/configure`. Set `HEN_HOUSE`, `EGS_CONFIG`
and a private `EGS_HOME` with trailing slash on the directory paths.

```bash
mkdir -p "${EGS_HOME}pyrite_slab" "${EGS_HOME}bin/linux"
cp checks/mev_full_track/egsnrc/{Makefile,pyrite_slab.cpp} "${EGS_HOME}pyrite_slab/"
cp "${HEN_HOUSE}user_codes/egs_app/array_sizes.h" "${EGS_HOME}pyrite_slab/"
make -C "${EGS_HOME}pyrite_slab"
export EGS_SLAB_BINARY="${EGS_HOME}bin/linux/pyrite_slab"
```

Run `make_macros.py --high-energy --egsnrc 10000 --shard J` via the project
runner in a staging directory for J from 0 through 9. The four cases in
order are W 300, W 1000, Si 300 and Si 1000 MeV. Their RANMAR seeds
are 440 and `101 + case_index + 4*J`, with zero-based indices.
Each lab task uses its own fresh `EGS_HOME` and runs
`bash egsnrc/run.sh CASE_J.egsinp > CASE_J.log 2>&1`. Gzip each log.
Use `compare.py reduce-egsnrc RAW_DIR --variant highenergy` to check
and combine all ten shards per case. The deck uses
PEGSless material data, spin effects, PRESTA-II, a large exact-boundary
skin, unrestricted collision stopping and discrete Bethe–Heitler
bremsstrahlung with Koch–Motz angular sampling. The 10 keV electron stop
is specified as a total energy. The 1 keV photon production threshold
is separate from the above-beam photon transport cutoff.

Use the stock executable at 300 MeV. For **1 GeV only**, the pinned
PEGSless reader replaces out-of-range UE and UP with defaults near
50 MeV. In a private copy of the pinned source, before rebuilding the
application in a fresh EGS_HOME, run

```bash
sed -i '820,836s/value_max(ival)     = 999\.;/value_max(ival)     = 1001.;/' \
  "${HEN_HOUSE}src/get_media_inputs.mortran"
```

Check that only the UE and UP maxima changed. Keep both binaries.
The reducer checks the actual printed bounds in each log, including
UE = 1.00052E+03 MeV and UP = 1.00001E+03 MeV at 1 GeV.

For the NIST control, add `--egs-brems NIST` to both deck generation and
reduction. Keep the NIST logs in a separate raw-output directory. The
reducer checks the printed model and native model flag on every shard
and writes `reference/<case>_egsnrc_nist.json`. The NIST dataset in the
pinned engine is `HEN_HOUSE/data/nist_brems.data`, SHA-256
`1e931fc20b1605a617e3c6db1a6abf53b7408c5641619c1ece2d6bfcbb4194ff`.
Smoke job 23242 and array 23243 use the same RANMAR seeds as the
Bethe–Heitler control, so treat the two EGSnrc cohorts as a controlled
model switch with shared seeds.

```bash
pixi run --locked python checks/mev_full_track/compare.py reduce-egsnrc RAW_DIR \
  --variant highenergy --egs-brems NIST
pixi run --locked python checks/mev_full_track/compare.py compare-nist --output nist-report.json
```

The three-engine report uses the FP64 flight-loop PyRITE cohort,
TestEm5 and EGSnrc NIST. Ratios are left divided by right. The difference
standard error combines independent per-primary standard errors.
The photon CDF distance is the maximum absolute difference of the
normalized binned cumulative photon counts, using the common grid from
1 keV to the incident kinetic energy. The threshold integrals retain
absolute per-primary normalization. The original TestEm5 gates are
evaluated separately by `compare --variant highenergy-flight`.

### Geant4 bulk bremsstrahlung control

Apply `patch_brem_model.py` to the same TestEm5 `src/PhysicsList.cc` used
for the reference build, retaining the emission and tracking patches.
Rebuild against Geant4 11.4.2. Use the same four high-energy macros and
add `/process/inactivate ePairProd` immediately after `/run/initialize`
as in the direct-pair-disabled reference control. Run each configuration
in its own directory.

| Control | `PYRITE_G4_BREM_CONTROL` | Before `/run/initialize` |
|---|---|---|
| Seltzer–Berger with dielectric suppression | `sb` | `/process/eLoss/LPM false` |
| Relativistic with dielectric suppression | `rel` | `/process/eLoss/LPM false` |
| Relativistic with dielectric and native LPM | `rel` | `/process/eLoss/LPM true` |

Confirm the primary-electron block prints `PenBrem` through 100 MeV
and the requested upper model and LPM flag. The flag configures the
relativistic model, which also tests the material-dependent activation
threshold. Retain the log, macro and `h63` track-length output. Compare
photons at creation on the same thresholds as TestEm5.

Reduce the full 100,000-primary runs with the layout
`RAW_DIR/{sb,rel-off,rel-on}/CASE/CASE.log.gz`.

```bash
pixi run --locked python checks/mev_full_track/compare.py reduce-geant4-bulk RAW_DIR \
  --output geant4_bulk.json
```

The reducer validates the electron model limits and global LPM flag
from each log. The committed reduction is `reference/geant4_bulk.json`.

For the separate no-switch control, set `PYRITE_G4_BREM_CONTROL=sb-only`
and `/process/eLoss/LPM false`. Keep direct pairs disabled. Verify that
the electron block shows `eBremSB` from 0 eV to 1 GeV. Save the four logs
under `RAW_DIR/sb-only/CASE/CASE.log.gz` and run

```bash
pixi run --locked python checks/mev_full_track/compare.py reduce-geant4-sb-only RAW_DIR \
  --output geant4_sb_only.json
```

The reduction also reports the median loss for primaries without any
recorded bremsstrahlung. For the stopping comparison, use
`high_energy_stopping` with the elemental SBETHE decks in
`validation/high_energy_slab.py` (W at 19.3 g/cm³ and 727 eV, Si at
2.329 g/cm³ and 173 eV). Interpolate `stopping_ev_per_angstrom` and
`stopping_no_shell_ev_per_angstrom` linearly on `energy_ev` at the beam
energy and multiply by 10⁶ Å for W or 10⁷ Å for Si.

### Phase-resolved finite foils

Run `finite_foil.py` in the locked `runtime-cpu` environment with the vendored
ELSEPA 2020 sources and a Fortran compiler available. Use a Slurm CPU allocation for the full
ensembles. Match `NUMBA_NUM_THREADS` to the allocation. A two-history smoke
can use `--histories 2 --angles 4 --nodes 2`.

```bash
pixi run --locked -e runtime-cpu python checks/mev_full_track/finite_foil.py \
  --histories 256 --angles 96 --nodes 12 --seed 440
pixi run --locked -e runtime-cpu python checks/mev_full_track/finite_foil.py \
  --histories 256 --angles 192 --nodes 24 --seed 440
pixi run --locked -e runtime-cpu python checks/mev_full_track/finite_foil.py \
  --histories 512 --angles 128 --nodes 16 --seed 441
pixi run --locked -e runtime-cpu python checks/mev_full_track/finite_foil.py \
  --material Au --histories 512 --angles 192 --nodes 16 --seed 440
```

The first two runs use the same W histories and refine the angle sampling
and log-energy quadrature. The third uses an independent seed. Each thinner
foil uses a prefix of the same elastic trajectory as the thicker foil.
The JSON contains absolute photon means and standard errors per incident
electron. Components are scattering, interface intensity, their signed
cross term, and the full intensity. Log-energy integrals cover 100 keV–1 MeV
in W and 200 keV–2 MeV in Au.

For the paired angle-cut checks, repeat the first W command with
`--radius 40` and the Au command with `--radius 22` and `--radius 3.13`.
Radii are in units of the inverse Lorentz factor.

### Model comparisons at the switch and against E146

From the repository root, place the four cases' FP64 flight shards
(`CASE_highenergy-flight_J.npz`, job 23105) and EGSnrc NIST logs
(`CASE_J.log.gz`, jobs 23242–23243) together in `RAW_DIR` with J from 0 to 9.
Use the committed unswitched Geant4 and Au foil reductions. The audit needs
the W, Si and Au BremsLib tables, the pinned Seltzer–Berger source and a
Fortran compiler for the unextended SBETHE grid.

```bash
mkdir -p scratch/e146
curl -fsSL https://arxiv.org/src/hep-ex/9703016 -o scratch/e146/source.tar.gz
tar xf scratch/e146/source.tar.gz -C scratch/e146 fig11.ps fig12.ps fig13.ps
PYRITE_MC_BACKEND=cpu pixi run --locked python -m checks.mev_full_track.model_audit \
  RAW_DIR scratch/e146 --output scratch/model_audit.json
```

Compare with `reference/model_audit.json`. The switch ratios use upper
over lower values at a 1 keV cut. The five scaled differential values
use reduced energies 0.001, 0.5, 0.9, 0.99 and 1. The dielectric cell
integral is applied to the moments separately. Read CLOSS and DELTA at
300 and 1000 MeV from [ESTAR](https://physics.nist.gov/PhysRefData/Star/Text/ESTAR-t.html)
for materials 014 and 074. The SBETHE log columns give the shell term
and half the density correction. The selection excludes any primary
with a recorded photon in its own shard.

The [E146 source figures](https://arxiv.org/abs/hep-ex/9703016) are
hash-checked and read as text. In each 8 GeV panel, subtract the vertical
origin from each filled-circle marker height and count repeated markers
once. Assign 85 logarithmic bins across the frame, starting at 0.2 MeV
with 25 bins per decade. The shape ratios sum bins 1–5 and 10–14 against
20–24, then 25–34 against 43–52 (zero-based, inclusive). Omit the
clipped low band in Fig. 11(f). The finite-foil estimates use linear
interpolation of yield per log energy in log energy at bin centers.
Bulk estimates difference the integral rates at bin edges. See the
[comparison and qualifications](../../docs/validation/beam-transport/high-energy-full-track.md).
