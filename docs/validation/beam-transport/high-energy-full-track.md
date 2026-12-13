# High-energy primary tracks against TestEm5

Validation: `high-energy-full-track`. **Discrepancy**. The experimental
[slab reference](high-energy-slab.md) passed 28 of 32 fixed comparisons.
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
