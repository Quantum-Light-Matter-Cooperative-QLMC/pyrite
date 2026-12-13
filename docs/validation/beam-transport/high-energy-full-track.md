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
