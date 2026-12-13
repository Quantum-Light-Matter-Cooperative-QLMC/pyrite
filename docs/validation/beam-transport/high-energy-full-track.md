# High-energy primary tracks against TestEm5

Validation: `high-energy-full-track`. **Discrepancy**. The experimental
[slab reference](high-energy-slab.md) passed 28 of 32 fixed comparisons.
The FP64 flight-loop candidate passed 30 of 32.
This evidence applies to the single-primary benchmark. Production transport
still ends at 100 MeV.

## Independent check

The [original benchmark](mev-full-track-transport.md) defines eight gates.
For each observable compare PyRITE $P$ and Geant4 $G$ using the larger
of 5% of the reference and three combined standard errors,

$$
|P-G|\le\max(0.05|G|,3\sqrt{s_P^2+s_G^2}).
$$

An independent reviewer rederived the estimators and reproduced every
gated mean and standard error from the raw records. Each side ran 100,000
primaries per case, with no duplicate exits or duplicate photon records.
The two silicon 1 GeV nontransmission counts are both zero, which gives
no precision bound on rare losses. PyRITE reuses streams across cases.

| Target | Kinetic energy | Failed observable | PyRITE | Geant4 | Ratio |
|---|---:|---|---:|---:|---:|
| W 100 µm | 300 MeV | None | — | — | — |
| W 100 µm | 1 GeV | Residual energy per primary (keV) | 301.27 | 327.59 | 0.9196 |
| W 100 µm | 1 GeV | Photons ≥100 keV per primary | 0.30555 | 0.32887 | 0.9291 |
| Si 1 mm | 300 MeV | Mean transmitted angle (mrad) | 5.197 | 5.517 | 0.9420 |
| Si 1 mm | 1 GeV | Mean transmitted angle (mrad) | 1.568 | 1.672 | 0.9379 |

No tungsten angle exemptions carry over. The Geant4 logs show WentzelVI
and Coulomb scattering above 100 MeV, with the PenBrem upper limit at
1 GeV. Each run used a 10 keV electron stop, 990 eV photon production
threshold and no loss fluctuations. The PyRITE hard cutoff is 1 keV.

## Controls

The field `deposit_eV` is the residual $T_0-T_{\rm exit}-\sum k$ after
subtracting primary bremsstrahlung. It includes the residual energy of
stopped tracks. Geant4 also generates direct electron–positron pairs.
For W at 1 GeV its logs report 14 positrons, and 14 residuals exceed
1 MeV. Disabling `ePairProd` after initialization reduces the Geant4
mean to 304.01 keV. The photon count remains 0.32543, still outside
the comparison budget. Folding the vacuum partition through the original
Geant4 tracks gives 0.9987 times the reported count. The realized
PyRITE count is 1.0027 times the suppressed prediction on its own tracks.
These are diagnostics, with different track populations and binned moments.

A second control applied the existing continuous-mode
[atomic-electron correction](../../physics/beam-transport/atomic-electron-deflection.md)
to silicon. Multiply each elastic rate by $1+1/14$ without changing the
angular law. With the same batch seeds the mean transmitted angles become
5.374 and 1.618 mrad, respectively, within 3.3% of Geant4. Neither
control changes the original pass count.

## Reproduction

The `checks/mev_full_track` high-energy cohort used commit `e9912d5ad88b`,
Geant4 11.4.2 with the emission and tracking patches, jobs 22931 and
22938. Job 22952 reported the four failed gates. The local reduction
agreed exactly on gated fields. Control jobs 22980 and 22984 used the
same case sizes. The silicon control split batches 0–1999 into four
equal shards per energy. The persisted reference and result JSON files
are checked by `test_high_energy_comparison_record`. A passing regression
means the recorded comparison is reproduced.

## FP64 flight-loop candidate

Job 23105 ran the normal per-electron loop at commit `e7c794321c4f`
with 100,000 primaries in each of the four cases. It uses continuous
SBETHE, Kawrakow atomic-electron deflection, the 0.5% loss cap, and
separate radiative moment tables on either side of 100 MeV. It selects
the emitting element and photon energy from the exact partition at
the pre-emission energy. The comparison uses the original Geant4
reference and gate tolerances.

| Target | Kinetic energy | Gates passed | Remaining discrepancy |
|---|---:|---:|---|
| W 100 µm | 300 MeV | 8/8 | — |
| W 100 µm | 1 GeV | 6/8 | Residual energy 301.30 vs 327.59 keV per primary. Photon count ≥100 keV 0.30357 vs 0.32887 per primary. |
| Si 1 mm | 300 MeV | 8/8 | — |
| Si 1 mm | 1 GeV | 8/8 | — |

The mean transmitted angle ratios in silicon were 0.9753 and 0.9710.
A separate reduction of all 40 shards agreed with job 23106 on all
32 gated means and pass decisions. Use `--variant highenergy-flight`
to read the committed candidate JSON files. The candidate follows
primary electrons and scores their photon creation. The cascade and
full-track acceptance gates remain open.

## Crossing 100 MeV

Compare the exact partitions at 100 MeV and the next larger FP64 kinetic
energy in eV. The first uses BremsLib, the second Seltzer–Berger. Use
the same 1 keV cut, apply dielectric suppression on both sides and enable
LPM only above the switch. Entries are percent changes relative to the
lower model. The last column isolates the change in radiative stopping
from $k/T$ above 0.95, divided by the **entire** lower stopping moment.

| Material | Hard photon rate | Soft stopping | Total radiative stopping | Contribution from the tip |
|---|---:|---:|---:|---:|
| W | −2.35% | −2.16% | −4.57% | −0.18% |
| Si | −4.03% | −4.39% | −3.19% | +0.16% |

With both suppression factors disabled the hard rates still change by
−2.27% and −4.09% respectively. The dominant discontinuity is already
present in the input spectra, before transport or moment interpolation.
In vacuum at $k/T=0.9$ and $0.99$, the pointwise changes are −10.05%
and −0.16% in W, and −2.21% and +34.75% in Si. The last point lies in
the [extrapolated tip](../radiation-physics/bremslib-high-energy-extension.md).
Its local sensitivity has little effect on the integral.

Matching the hard rate by a constant multiplier would still leave the
radiative stopping discontinuous. The [source comparison](../radiation-physics/brem-source-comparison.md)
tests the extension moment against a 6% band. That band does not establish
pointwise continuity or select a preferred spectrum. These results keep
the switch visible when interpreting scans across 100 MeV.

## Native EGSnrc cross-check

The [EGSnrc v2026](https://github.com/nrc-cnrc/EGSnrc/tree/bd49a47aae3938f49f4100b8e018091861408b19)
control uses the same entrance, face dimensions and kinetic energies.
A standalone scorer reads the primary at its first outward crossing.
The exit kinetic energy in MeV is the stack total energy minus the engine
rest energy. For transmitted electrons the exit polar angle is the inverse
cosine of the direction cosine along the beam. The after-bremsstrahlung
callback records the new photon before discard. Sum all qualifying photons
per history and include zero-photon histories in the denominator.

The PEGSless calculation uses Bethe–Heitler bremsstrahlung with Koch–Motz
corrections and spin-dependent electron scattering. It uses 1 keV production
and a photon tracking cutoff above the beam. As in PyRITE, the primary
retains its direction at bremsstrahlung emission. The upper electron limit
is 10 keV above beam kinetic energy plus the engine rest energy. The
individual inputs and readback checks are in `checks/mev_full_track/`.

The [v2026 input reader](https://github.com/nrc-cnrc/EGSnrc/blob/bd49a47aae3938f49f4100b8e018091861408b19/HEN_HOUSE/src/get_media_inputs.mortran#L820-L836)
limits UE and UP to 999 MeV. The **1 GeV build** raised only those
two input maxima to 1001 MeV. Stock and adjusted executables produced
identical audit, photon and terminal records for 100 W primaries at
300 MeV (job 23013). Job 23014 used the stock build at 300 MeV and
the adjusted build at 1 GeV, with scorer commit `393360122ed3`.
Each case combines ten independent seeds of 10,000 primaries.
All shards reported zero condensed-history electron steps.

| Target | Energy | EGSnrc mean angle (mrad) | PyRITE / EGSnrc angle | EGSnrc photons ≥100 keV per primary | PyRITE / EGSnrc count |
|---|---:|---:|---:|---:|---:|
| W | 300 MeV | 9.992 | 0.9847 | 0.28640 | 0.9724 |
| W | 1 GeV | 3.085 | 0.9883 | 0.33305 | 0.9174 |
| Si | 300 MeV | 5.276 | 0.9850 | 0.10646 | 1.0124 |
| Si | 1 GeV | 1.598 | 0.9812 | 0.12229 | 1.0074 |

The W residual at 1 GeV is 304.02 keV in EGSnrc, close to the
Geant4 control without direct pairs. Both references give more photons
above 100 keV than PyRITE in this case. The EGSnrc Bethe–Heitler model
does not apply PyRITE's bulk suppression, so the difference alone cannot
establish which treatment is accurate. For Si the Geant4 mean angles
exceed EGSnrc by about 4.6%. Agreement on means does not establish
agreement in the tails. For instance, the 300 MeV Si RMS angle is
16.5% higher in PyRITE than in EGSnrc. This auxiliary comparison leaves
the original gates unchanged.

### NIST Seltzer–Berger control

Jobs 23242 and 23243 repeat the same four EGSnrc cases with the NIST energy
distribution and Koch–Motz angles. Each case uses the same ten RANMAR
seed pairs and 100,000 incident primaries as the Bethe–Heitler run above.
The [native NIST loader](https://github.com/nrc-cnrc/EGSnrc/blob/bd49a47aae3938f49f4100b8e018091861408b19/HEN_HOUSE/src/egsnrc.mortran#L6892-L6954)
reads the same bytes PyRITE pins for its upper energy bank. The engines
still use different interpolation, transport and emission laws. The
EGSnrc arm omits PyRITE's bulk dielectric and Migdal factors. Each
shard confirms the NIST flag, energy bounds and zero condensed-history
electron steps. The EGSnrc section of `checks/mev_full_track/README.md`
describes the deck and reduction commands.

The table gives photons at creation with $k$ ≥ 100 keV per incident
electron. The last column is the maximum difference between the
Geant4 and EGSnrc normalized photon CDFs on the common 1 keV-to-endpoint
grid. Counts and standard errors are reduced per primary.

| Target | Energy | PyRITE FP64 | Geant4 | EGSnrc NIST | Geant4–EGSnrc CDF distance |
|---|---:|---:|---:|---:|---:|
| W | 300 MeV | 0.27809 | 0.28339 | 0.28063 | 0.0104 |
| W | 1 GeV | 0.30357 | 0.32887 | 0.32816 | 0.0038 |
| Si | 300 MeV | 0.10749 | 0.10891 | 0.10785 | 0.0065 |
| Si | 1 GeV | 0.12117 | 0.12612 | 0.12359 | 0.0125 |

At 1 GeV in W, the reference engines differ by 0.22% above 100 keV
(0.28 combined standard errors). PyRITE is 7.49% below EGSnrc NIST
(9.80 combined standard errors), and switching EGSnrc from Bethe–Heitler
to NIST only moves its yield from 0.33305 to 0.32816. From 100 keV to
1 MeV, the three counts are 0.06631, 0.08858 and 0.08906, respectively.
Above 1 MeV they are 0.23726, 0.24029 and 0.23910. In all four cases,
PyRITE and EGSnrc NIST differ by less than 1% above 1 MeV, while
Geant4 and EGSnrc NIST differ by 0.5–3.4% in that integral. The
100 keV–1 MeV difference in W is therefore larger than the spread
between the two reference engines. On the FP64 PyRITE tracks the
fixed-track control predicts 0.32849 photons per primary above 100 keV
in vacuum and 0.30475 with bulk dielectric and Migdal suppression.
This accounts for the magnitude and energy dependence of the modeled
gap. Finite-foil accuracy still depends on boundary interference.

The EGSnrc NIST residual at 1 GeV in W is 304.00 keV per primary.
It agrees with the Geant4 direct-pair-disabled residual of 304.01 keV.
The FP64 PyRITE residual is 301.30 keV, within 0.9% of those controls.
Applying the comparison tolerance to PyRITE and EGSnrc NIST as a
diagnostic gives 31 of 32 agreements. The two original TestEm5
failures remain recorded with their original tolerances. A separate
reduction of the raw logs reproduced the NIST photon moments and
residuals for all four cases.

## Native Geant4 bulk suppression controls

The original Geant4 11.4.2 electron model dump reads `PenBrem` through
1 GeV. The global LPM flag was enabled, but it applied to the native
relativistic model above that range. The EGSnrc v2026 NIST and
Bethe–Heitler options use different photon cross sections and share
the same absence of a native bulk dielectric or LPM switch. The
EGSnrc density-effect correction in the collision stopping power is
separate from bremsstrahlung suppression.

Geant4 applies a dielectric factor in both its [Seltzer–Berger model](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4SeltzerBergerModel.cc)
and its [relativistic model](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4eBremsstrahlungRelModel.cc).
In the relativistic model the LPM flag enables an additional
material-dependent test. The total electron energy must exceed
$E_{\rm LPM}\hbar\omega_p/(m_e c^2)$. For the benchmark materials
this is about 0.42 GeV in W and 4.4 GeV in Si. With these beam energies
the active branch is therefore accessible only in 1 GeV W.

Job 23310 at `c2e4e0350f13` ran 100,000 primaries per case and
configuration. The controls retain Penelope transport with direct pair production
disabled, keep PenBrem through 100 MeV, and explicitly select the native electron bremsstrahlung model above 100 MeV.
Selecting the relativistic model in this range extends its use below
the default crossover and is a sensitivity calculation. Each native
model and LPM flag was confirmed in the electron process dump.

| Target | Energy | PenBrem, no direct pairs | Seltzer–Berger | Relativistic, LPM off | Relativistic, LPM on | PyRITE FP64 |
|---|---:|---:|---:|---:|---:|---:|
| W | 300 MeV | 0.28300 | 0.31097 | 0.31274 | 0.31274 | 0.27809 |
| W | 1 GeV | 0.32543 | 0.31368 | 0.31807 | 0.31830 | 0.30357 |
| Si | 300 MeV | 0.10632 | 0.11457 | 0.11348 | 0.11348 | 0.10749 |
| Si | 1 GeV | 0.12309 | 0.12565 | 0.12598 | 0.12598 | 0.12117 |

Values are photons at creation with $k$ ≥ 100 keV per primary. At 1 GeV
in W, PyRITE is 3.2% below the Geant4 Seltzer–Berger arm and 4.6%
below the relativistic arm with LPM enabled. The two relativistic
arms differ by 0.00023 photons per primary there, and give identical
count integrals at 1, 10, 100 keV and 1 MeV in the other cases.
Activating Geant4's LPM branch also switches its screening
approximation. The paired comparison measures the effect of that
full model switch.

At 300 MeV in W the relativistic arm gives 12.5% more photons above
100 keV than PyRITE even though LPM is inactive. The comparison
changes the underlying bremsstrahlung cross section as well as
including dielectric suppression, so the PenBrem-to-native
differences include both changes. The original TestEm5 cohort
provides the fixed acceptance comparisons. These bulk models
leave finite-foil interference untested.

### Removing the 100 MeV model switch

Geant4 rescales the interaction rate when it changes models.
[FillLambdaVector](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/utils/src/G4EmModelManager.cc#L655-L680)
multiplies the upper model's rate at kinetic energy $T$ by
$1+(R-1)T_b/T$, where $R$ is the lower-to-upper cross-section ratio
at the boundary $T_b$ for the production cut. This enforces continuity
at the switch. A mismatch in the total rate near the 990 eV cut can
therefore change photon counts even above 1 MeV. The effect decreases
with beam energy.

Job 23338 at `77a01a88e30a` used Seltzer–Berger throughout the beam
range. Direct pairs and LPM stayed off as in the switched Seltzer–Berger
arm. Each row uses 100,000 primaries per run and reports photons created
above or at 100 keV per primary. The last column gives the PyRITE minus
unswitched Geant4 difference in combined standard errors.

| Target | Energy | Switched | Unswitched | PyRITE FP64 | Difference (SE) |
|---|---:|---:|---:|---:|---:|
| W | 300 MeV | 0.31097 | 0.27766 | 0.27809 | +0.18 |
| W | 1 GeV | 0.31368 | 0.30356 | 0.30357 | +0.004 |
| Si | 300 MeV | 0.11457 | 0.10704 | 0.10749 | +0.31 |
| Si | 1 GeV | 0.12565 | 0.12250 | 0.12117 | −0.85 |

The switched W excess falls from 12.0% to 3.3%. Removing the switch
also changes emission below 100 MeV on degraded tracks. The two runs
isolate the overall configuration change. They share Geant4 seeds.
All 32 auxiliary comparisons with the FP64 candidate meet the original
tolerances. The original PenBrem benchmark remains at 30/32.

On the same FP64 1 GeV W paths, the vacuum prediction is 0.32849,
close to EGSnrc NIST's 0.32816. Dielectric suppression reduces it to
0.30498 and adding LPM gives 0.30475. The change of 0.02374 accounts
for about 97% of the observed 0.02459 gap to EGSnrc NIST. This comparison
tests consistency between emission laws. A finite-target measurement
would be needed to discriminate their accuracy here.

### Residual energy without hard photons

Even with direct pairs disabled, the 1 GeV W mean residual is 303.96 keV
in the unswitched control and 301.30 keV in PyRITE. To isolate continuous
loss, select Geant4 histories with no `EBREM` record. Compare the median
kinetic energy loss with the launch-energy [SBETHE stopping power](sbethe-corrected-stopping.md)
times the nominal thickness. Both SBETHE columns use the same deck.

| Target | Energy | Selected histories | Geant4 median (keV) | SBETHE (keV) | SBETHE without shell correction (keV) |
|---|---:|---:|---:|---:|---:|
| W | 300 MeV | 73,241 | 289.037 | 287.221 | 289.581 |
| W | 1 GeV | 73,224 | 304.228 | 301.535 | 304.378 |
| Si | 300 MeV | 87,474 | 467.478 | 466.756 | 467.265 |
| Si | 1 GeV | 87,633 | 489.080 | 488.289 | 488.877 |

In 1 GeV W the 2.693 keV difference persists without hard emission.
The shell term shifts the estimate by 2.843 keV. The Geant4 dump shows
PenIoni through 1 GeV. Its continuous losses include subcut radiation
and path-length changes. The comparison identifies stopping as a likely
source of the remaining offset, without isolating a unique correction
or justifying removal of the shell term.

### Matching the no-photon selection across engines

Select the same condition independently in the FP64 flight shards
(job 23105) and the EGSnrc NIST shards (jobs 23242–23243). Each cell
shows the median loss in keV and the number selected from 100,000.
The final column uses [NIST ESTAR](https://physics.nist.gov/PhysRefData/Star/Text/ESTAR-t.html)
collision mass stopping at launch times benchmark areal density.

| Target | Energy | PyRITE FP64 | EGSnrc NIST | Geant4 unswitched | ESTAR (keV) |
|---|---:|---:|---:|---:|---:|
| W | 300 MeV | 287.220 (73,190) | 289.087 (63,132) | 289.037 (73,241) | 289.114 |
| W | 1 GeV | 301.534 (73,271) | 304.271 (60,268) | 304.228 (73,224) | 304.168 |
| Si | 300 MeV | 466.744 (87,371) | 467.233 (83,672) | 467.478 (87,474) | 467.197 |
| Si | 1 GeV | 488.285 (87,656) | 488.838 (82,570) | 489.080 (87,633) | 488.857 |

PyRITE follows corrected SBETHE to within 0.012 keV in these medians.
Removing the shell term in the **table comparison only** moves all four
estimates closer to ESTAR. At 1 GeV in W, SBETHE gives a shell term of
0.11919 in the stopping logarithm. The corresponding density terms
$\delta/2$ are 4.88082 in SBETHE and 4.8855 in ESTAR. The difference in
density terms is only about 4% of the shell term. At 300 MeV in W it is
about 21%. The standard and extended SBETHE grids agree at both energies.

The selected populations differ because the emission laws and cuts
differ. ESTAR uses 2.330 g/cm³ for Si in its density correction, versus
2.329 in the SBETHE deck. The printed digits aid reproduction. The
[NIST uncertainty estimate](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir4999.pdf#page=8)
of 1–2% for collision stopping above 100 keV exceeds the observed offsets.
Agreement with ESTAR cannot resolve the accuracy of the
[relativistic shell treatment](https://doi.org/10.1103/PhysRevA.106.032809).

## Fixed-track suppression controls

Fold each radiation law through the same saved primary track-length
histogram. This keeps electron paths and the Seltzer–Berger input fixed.
For the 100 µm tungsten target at 1 GeV, the four folds give the following
counts per incident electron.

| Tracks | Bulk law | $k$ ≥ 1 keV | $k$ ≥ 10 keV | $k$ ≥ 100 keV | $k$ ≥ 1 MeV |
|---|---|---:|---:|---:|---:|
| PyRITE | Vacuum | 0.50622 | 0.41733 | 0.32845 | 0.23960 |
| PyRITE | Dielectric only | 0.31202 | 0.31190 | 0.30495 | 0.23915 |
| PyRITE | LPM only | 0.39216 | 0.37141 | 0.32190 | 0.23937 |
| PyRITE | Joint | 0.31180 | 0.31167 | 0.30472 | 0.23892 |
| Geant4 | Vacuum | 0.50623 | 0.41734 | 0.32846 | 0.23961 |
| Geant4 | Joint | 0.31179 | 0.31167 | 0.30473 | 0.23893 |

Above 100 keV, dielectric suppression removes 0.02350 photons per
primary on the PyRITE tracks. Adding LPM to the dielectric law removes
another 0.00023. The joint result falls 7.22% below vacuum. The
corresponding energy integral changes by only 0.026%. Using the other
engine's path histogram changes either predicted count by less than
0.00001. The comparison therefore primarily distinguishes the bulk
dielectric law from the reference emission laws. It does not determine
the accuracy of the dielectric law in a finite slab. The LPM-only and
dielectric-only differences overlap and cannot be added.

Reproduce the four folds for both engines and all four cases using
`pixi run --locked python checks/mev_full_track/compare.py suppression`.
The command uses the pinned Seltzer–Berger table and the committed
reductions. It reports per-primary number and energy moments in eV for
each photon threshold. The frozen-track fold uses 100 energy bins. Add
`--variant highenergy-flight` to use the FP64 flight-loop tracks.

## Formation and surface scales

For soft, forward bremsstrahlung at the launch energy,
[Klein Eq. (44)](https://arxiv.org/pdf/hep-ph/9802442#page=14) gives
$\ell_d=2\hbar c\gamma^2 k/(k^2+k_p^2)$ with $k_p=\gamma\hbar\omega_p$.
Its maximum is at $k=k_p$. At 1 GeV in tungsten, $k_p=157.3$ keV and
$\max\ell_d=4.81$ µm versus a 100 µm thickness. At 100 keV the
forward vacuum length is 15.13 µm and the dielectric length is
4.36 µm. Recoil, angle and multiple scattering can shorten these
estimated lengths. The foil is also 0.0285 radiation lengths, well
above the $X_0/1720$ scale for negligible multiple scattering across
an entire foil in Klein Sec. II.F.

Two one-formation-length surface regions would sample at most 9.62%
of the normal path in the dielectric estimate, or 30.3% using the
vacuum length for all $k$ ≥ 100 keV. In a local model that restores
the full vacuum deficit inside those regions and keeps the bulk law
elsewhere, this corresponds to at most 0.00228 or 0.00718 extra
photons per primary, respectively, against the 0.02332 TestEm5 gap.
This geometric sensitivity test assumes local restoration bounded by
the vacuum rate. A formation length is a phase scale, so these figures
do not bound the actual surface amplitude or its interference with
bulk radiation. Klein Sec. IV.C describes coupled dielectric and
multiple-scattering surface terms.

At 100 keV, the ELSEPA elastic mean free paths at 1 GeV are 0.225 µm
in Si and 0.0210 µm in W. The respective forward dielectric lengths
span about 49 and 207 mean free paths. A complementary angular screen
uses the first transport cross section $\sigma_1$. For independent,
azimuthally symmetric elastic collisions at a fixed energy, the mean
direction cosine over path $\ell$ is $\exp(-n\sigma_1\ell)$, since
each collision multiplies its conditional mean by
$1-\sigma_1/\sigma_{\rm el}$ and the collision count is Poisson.
The resulting rms change in unit direction in units of $1/\gamma$
is $\gamma\sqrt{2(1-\exp(-n\sigma_1\ell))}$. Evaluated at $\ell_d$
it is 0.42 in Si and 1.45 in W at 100 keV. These are fixed-energy
bulk scales from the HEBORN panels and the benchmark densities.
They quantify forward-continuum flight overlap. A crystal line
requires its own per-electron phase and cross-flight intensity
comparison at the observation angle and bandwidth.

## Phase-resolved foil pilot

Validation: `finite-foil-soft-radiation`. The diagnostic follows
[Feal and Vázquez](https://arxiv.org/abs/1810.02645), Eqs. (5), (7),
(14) and (33)–(34), in the soft, paraxial limit. Let $\mathbf u$
be the photon observation angle times $\gamma$, $\mathbf v$ the
electron slope times $\gamma$, and $\chi=\gamma\hbar\omega_p/k$.
The dimensionless transverse current in a medium and the phase
increment over a flight with projected thickness $\Delta z$ are

$$
\mathbf F_\chi =
\frac{\mathbf u-\mathbf v}{1+|\mathbf u-\mathbf v|^2+\chi^2},
\qquad
\Delta\phi =
\frac{k\,\Delta z}{2\gamma^2\hbar c}
\left(1+|\mathbf u-\mathbf v|^2+\chi^2\right).
$$

At each elastic kick the amplitude receives the jump in
$\mathbf F_\chi$ times $e^{i\phi}$. At entry and exit the jump
uses $\chi=0$ on the vacuum side. The photon yield per unit
$\ln k$ and $d^2\mathbf u$ is $\alpha/\pi^2$ times the squared
norm of the sum. A straight track gives the two-interface factor
$2(1-\cos\phi_{\rm exit})$. In the zero-phase limit the jumps
telescope to the net deflection in vacuum. The method keeps the
interference within each electron. Averaging the intensities over
tracks includes the multiple scattering effect without applying a
second bulk LPM factor.

The paths use fixed kinetic energy and ELSEPA HEBORN elastic angles,
with lossless planar interfaces and a forward angular integration
cone. This pilot excludes inelastic deflections, energy loss, photon
absorption and recoil. The scattering-only component still has a
finite path length. Thickness contrasts and the explicit interface
term test different parts of the finite-foil calculation.

### Tungsten thickness and gold comparison

Jobs 23325 and 23329 ran revision `6a67836d5801`. The W result below
uses 512 independent 1 GeV histories with nested foil depths, 128
angular samples per history and 16 log-energy nodes. All entries are
photons per primary in the 100 keV–1 MeV band. The interface column
includes both the squared boundary current and its cross term with
scattering. The final column gives one standard error.

| W thickness (µm) | Scattering | Net interface contribution | Full band | Standard error |
|---:|---:|---:|---:|---:|
| 5 | 0.00337 | 0.000763 | 0.00413 | 0.00023 |
| 25 | 0.01599 | 0.000571 | 0.01656 | 0.00041 |
| 50 | 0.03138 | 0.000570 | 0.03195 | 0.00055 |
| 100 | 0.06262 | 0.000579 | 0.06320 | 0.00080 |
| 150 | 0.09356 | 0.000558 | 0.09412 | 0.00097 |

At 100 µm, the 512-history run gives 0.000440 from the squared
interface current and +0.000139 from its interference with
scattering. The other seed gives a net 0.000612 before refinement
and 0.000604 after doubling the angle samples and log-energy
nodes. Halving the angular radius from $80/\gamma$ to $40/\gamma$
changes the net interface contribution on those same paths by
less than 0.000001 and the full band by 0.00074. The interface
contribution is about 2.6–2.8% of the original 0.0223–0.0228
PyRITE–reference gap in this band. The 512-history paired
full-intensity contrast $N_{100}-2N_{50}$ is
$-0.00070\pm0.00073$, and $N_{150}-1.5N_{100}$ is
$-0.00067\pm0.00072$. These contrasts check thickness scaling of
the full field in the tested range. They do not give a general
bound on surface corrections.

The 8 GeV, 3.8 µm Au run averaged 0.00162 photons per log interval
over 0.2–2 MeV, near the 0.0015 Debye result read approximately from
[Feal and Vázquez Fig. 4](https://arxiv.org/pdf/1810.02645#page=5).
The spectral shapes differ. The pilot gives 0.00236 near 0.20 MeV
and 0.00143 near 1.98 MeV, while the published Debye curve is nearly
flat. [SLAC E146 Fig. 13(b)](https://slac.stanford.edu/pubs/slacpubs/7250/slac-pub-7413.pdf#page=48)
shows a downturn toward low energies and documents background and
thickness uncertainties in the thinnest gold foil. Restricting the
Au pilot to $22/\gamma$ (about 1.4 mrad, comparable to the overall
calorimeter half-width) reduces its band by 0.6%. A central-crystal
scale cut of $3.13/\gamma$ (0.2 mrad) still leaves a low-energy
rise, from 0.00105 near 2 MeV to 0.00131 near 0.2 MeV. These circular
cuts test angular sensitivity without modeling the full calorimeter
response. The gold comparison leaves the finite-foil model
unqualified for production.

The job reductions are in `checks/mev_full_track/reference/finite_foil.json`.
The straight-track, unresolved-kick and piecewise-velocity integral
checks exercise the current summation. The analytic angular integral
of a straight interface also agrees with the numerical current
integral. This calculation supports a small direct boundary
contribution in the 100 µm W benchmark within the stated soft,
elastic model.

### Spectral shape against E146 gold data

[Anthony et al., Figs. 11(e,f), 12(b) and 13(b)](https://arxiv.org/pdf/hep-ex/9703016)
report calorimeter spectra for 8 GeV electrons. Compare sums of plotted
marker heights in equal logarithmic widths within each panel. This cancels
a common normalization. The first two columns divide the indicated band
by 1.262–2.000 MeV. The last divides 2.000–5.024 by 10.496–26.365 MeV.
All energies are photon energies. The subtraction is the collaboration's
6% minus 0.7% radiation-length result. Its low end is clipped.

| Spectrum | 0.219–0.348 MeV | 0.502–0.796 MeV | Higher-energy ratio |
|---|---:|---:|---:|
| E146, 3.8 µm | 0.615 | 0.634 | — |
| Foil calculation, 3.8 µm | 1.341 | 1.051 | — |
| E146, 23 µm | 1.511 | 0.939 | — |
| Foil calculation, 23 µm | 1.801 | 1.032 | — |
| E146, 200 µm | 0.303 | 0.483 | 0.623 |
| E146, subtracted | — | 0.282 | 0.592 |
| Vacuum Seltzer–Berger | 1.000 | 1.000 | 1.002 |
| Bulk dielectric only | 0.077 | 0.335 | 0.859 |
| Bulk dielectric and LPM | 0.111 | 0.470 | 0.649 |

For the higher-energy ratio the joint bulk model is closest of the
three bulk predictions for both 200 µm and subtracted data. The
200 µm low band exceeds the joint prediction by a factor of 2.7.
The phase-resolved calculation captures the low-energy upturn at
23 µm but overshoots its ratio by 19%. It misses the direction of
the change at 3.8 µm.

These are shape diagnostics. The bulk rows integrate single-photon
creation rates at fixed launch energy with [gold radiation length
0.3344 cm](https://pdg.lbl.gov/2024/AtomicNuclearProperties/HTML/gold_Au.html).
The foil rows use the 512-history calculation above. Neither includes
calorimeter response, photon absorption, multiple-photon energy sums,
background subtraction or the experiment's bin smoothing. Smoothed
points are correlated. The comparisons support bulk suppression while
leaving the surface treatment and absolute normalization unresolved.
The reduction and reproduction instructions are in
`checks/mev_full_track/model_audit.py` and the adjacent README.

## Paired silicon line pilot

Transport 64 fixed-energy, 1 GeV electrons with HEBORN elastic flights
through a 5 µm Si slab, with the beam along the crystal direction
$[2,3,9]$. Score the kinematic Si (111) line in the sample-frame
direction $(0.6,0,-0.8)$, using $B=0.45$ Å². The same 1,496 flights
enter both reductions, and the coherent arm retains phase only within
each electron. The pilot uses a fixed energy and excludes inelastic
scattering, energy loss and dynamical diffraction.

At 5 meV grid spacing the per-electron field sum gives 8.43 times the
independent-flight peak near 1831.515 eV. The two 32-history halves
give factors of 7.51 and 9.44. The integrated yield over 1816–1848 eV
changes by +1.78%. Refining the spacing from 20 to 5 meV changes the
peak ratio by 0.28% and the integrated ratio by about $1.1\times10^{-8}$
in absolute terms. The independent-flight approximation can therefore
fail for a resolved line peak even when a wider band integral is
relatively insensitive. This pilot does not qualify a general
criterion across energies, thicknesses, reflections or detector angles.

Reproduce with
`PYRITE_MC_BACKEND=cpu pixi run --locked python checks/mev_full_track/flight_coherence.py`.
On the RTX 5080, FP64 CUDA job 23061 at revision `3c4459c42` reproduced
the nine CPU peak and band ratios to relative differences of at most
$1.4\times10^{-13}$ and $2.3\times10^{-14}$, respectively. Both peak
locations agreed at every tested spacing. This check compares line
scoring ratios on seeded host paths. Cascade and device transport
qualification remain separate.

## Conventional transition radiation screen

Integrating [Klein Eq. (50)](https://arxiv.org/pdf/hep-ph/9802442#page=17)
over photon energy gives an angle-integrated isolated-interface estimate
at normal incidence in the lossless plasma model. Use the entrance
energy at both faces. The table shows four times the single-face
integral. Within the two-face approximation this allows any relative
phase between two equal-norm interface fields by
$|A+B|^2\leq 2(|A|^2+|B|^2)$.

| Slab | Launch energy | Photons ≥ 1 keV per primary | Photons ≥ 100 keV per primary | Energy ≥ 100 keV per primary (eV) |
|---|---:|---:|---:|---:|
| W | 300 MeV | 0.08334 | 0.0000168 | 2.27 |
| W | 1 GeV | 0.16063 | 0.000875 | 129.16 |
| Si | 300 MeV | 0.04114 | 0.000000421 | 0.0563 |
| Si | 1 GeV | 0.09734 | 0.0000424 | 5.78 |

At 1 GeV in tungsten the standalone conventional TR estimate above
100 keV is at most 3.8% of the TestEm5 count deficit within this
approximation. If the conventional TR and bremsstrahlung fields
populate common modes, Cauchy–Schwarz allows an interference term
of magnitude $2\sqrt{N_{\rm TR}N_{\rm brem}}$. Using $N_{\rm TR}=0.000875$
and $N_{\rm brem}=0.30555$ gives 0.0327 photons per primary, larger
than the 0.02332 deficit. The corresponding interference phase remains
unmeasured. The standalone estimate above 1 keV is also large enough
to require explicit treatment. Detector acceptance, the change in the
interface field caused by scattering and finite-stack propagation
require separate evaluation for each observable.
