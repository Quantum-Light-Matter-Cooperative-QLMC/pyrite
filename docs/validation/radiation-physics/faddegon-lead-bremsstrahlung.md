# Measured bremsstrahlung from lead at 4°

Faddegon, Ross, and Rogers measured the absolute photon spectrum at 4° from a
thick Pb cylinder. The incident electron energy is 15.18 MeV after recalibration.
For [issue #1042], the cylinder repeat gave 1.983 ± 0.063 photons
per steradian per incident electron above 145 keV (Monte Carlo standard
error), compared with 1.99 ± 0.10 measured (experimental standard
uncertainty). The difference is 0.06 combined standard uncertainties.
This agreement applies to the integrated yield. The spectral comparison
remains provisional because the original bin and error conventions are unresolved.
[1991 measurement] · [2008 benchmark, Sections II.A–B]

## Experimental geometry

The origin is the intersection of the beam axis with the upstream Pb face.
The beam travels in the positive $z$ direction, normally incident, with a
0.35 cm spot diameter quoted at the Ti window. The benchmark used monoenergetic
electrons for the nominal calculation and reported a 0.5% incident-energy
uncertainty and an energy spread limited to 1.5%. The Pb density is
11.34 g/cm³, and its 9.13 g/cm² areal thickness gives an axial thickness of
0.805 cm. The cylinder radius is 1.583 cm.
[2008 benchmark, Sections II.A–B]

Gierga's MCNP input uses a 1.5829 cm Pb radius for the angular benchmark.
The caption of the curve reproduced by Namito and Hirayama gives 11.75 g/cm²
as the Pb radial areal density, which would imply 1.036 cm. The simulation
uses the radius in Faddegon et al.'s reconstruction, consistent with the
MCNP input. [Gierga thesis, Appendix A.2] · [Namito and Hirayama, Figure 10] ·
[2008 benchmark, Sections II.A–B]

| Region | Upstream $z$ (cm) | Downstream $z$ (cm) | Density (g/cm³) |
|---|---:|---:|---:|
| Ti exit window | −3.313 | −3.300 | 4.54 |
| Air | −3.300 | −2.910 | 0.001205 |
| Si transmission current monitor | −2.910 | −2.900 | 2.33 |
| Air | −2.900 | −1.6051 | 0.001205 |
| Stainless steel entrance window | −1.6051 | −1.6000 | 8.06 |
| Vacuum | −1.6000 | 0 | 0 |
| Pb target | 0 | 0.805 | 11.34 |

The measurement includes photons produced upstream of the Pb. Air mass
fractions are C 0.000124, N 0.756, O 0.232, and Ar 0.0128. The reported
stainless steel mass fractions are C 0.001, Si 0.007, Cr 0.18, Mn 0.01,
Fe 0.712, and Ni 0.09. The air fractions are rounded source values.
[2008 benchmark, Sections II.A–B]

## Observable and reference data

A collimated NaI spectrometer recorded the photons. The experiment corrected
the counts for pile-up, background, the detector response and efficiency, the
collimator, and downstream material. Compare the corrected photon number
fluence per MeV per incident electron in downstream vacuum, scaled to 1 m
from the origin along the 4° direction. At that distance the value per m² is
numerically equal to the value per steradian. Figure 8 of the 2008 paper plots
energy fluence, so reproducing that figure requires multiplying the number
fluence by photon energy. [1991 measurement] · [2008 benchmark, Sections II.A–B]

The Pb collimator bore was 2.4 cm in diameter and the detector face was
318–361 cm from the origin. The ratio of bore radius to that distance gives
an angular scale of 0.19°–0.22°. The published correction maps the finite
apparatus to vacuum fluence at a specified direction. The 1 m radius is a
reporting convention. For comparison, G4–Med scored a 1°-wide annulus at
1 m about each observation angle. The pilot's 3.5°–4.5° ring follows that
convention. [2008 benchmark, Sections II.A–B] · [G4–Med scoring setup]

CERN geant-val record 348438 identifies the beam as 15.18 MeV electrons, the
target as Pb, and the angle as 4°. Its article metadata names the 1990
forward study. The 4° angular scan belongs to the 1991 study. The raw JSON is
preserved at `checks/faddegon_pb/geant-val-348438.json` with SHA-256
`52e2fbfb3cc430af52b3b09aca0c2ae75399842776a18bdc147d89d32de0bfaf`.
[CERN numerical record] · [1991 measurement]

Namito and Hirayama also plot the 4° Pb measurement and cite NRC report
PIRS 0245. Their plot allows a visual check of the curve. It gives no
numerical bin limits, endpoint convention, or ordinate errors.
[Namito and Hirayama, Figure 10]

The export gives 56 photon-energy centers and symmetric ordinate errors.
Its horizontal error fields are zero. The 2008 benchmark rebinned its
simulations to the original variable-width measurement bins, which were
chosen for approximately equal fluence and statistical precision per bin.
LA-13440 Appendix B gives a candidate energy grid for rebinning, with
a 0.140 MeV first edge and a 0.145 MeV photon cutoff.
The grid reproduces the exported centers to their stated precision
through several MeV, with small departures and extra CERN bins toward the
endpoint. Multiplying the first 54 CERN ordinates in order by the widths on
that grid from 0.145 to 15.63 MeV gives 1.996 photons per sr per incident
electron, within 0.3% of the 4° yield in LA-13440 Table I,
**1.99 photons per sr per incident electron**, with a **5%**
experimental standard uncertainty. [LA-13440, Table I and Appendix B] ·
[2008 benchmark, Sections II.F–G]

CERN stores all visible ordinate errors under its systematic fields. The
export supplies no covariance or definition of how these errors relate to
the absolute yield uncertainty. Use the 5% uncertainty for the integrated
observable. The 2008 paper quotes 3% for relative fluence across incident
beam energies or observation angles out to 30°. It gives no covariance for
the photon-energy bins at 4°. The spectral comparison retains the tabulated
ordinate errors for pointwise reporting and leaves a covariance-based test open.
The endpoint bins above the nominal incident energy remain in the raw
record. Interpreting those bins requires the original response and binning
convention. [CERN numerical record] · [2008 benchmark, Sections II.A–B] ·
[LA-13440, Table I and Appendix B]

## Integrated-yield benchmark manifest

The measurement reference is the recalibrated 15.18 MeV Pb stack above.
The primary comparison is the unfolded, absolute photon yield above
145 keV at 4°, with a reference value of 1.99 photons per steradian per
incident electron and 5% experimental standard uncertainty. The measurement
already corrects for the NaI response and downstream material. Score
photons in vacuum to compare with that corrected quantity. Use the
reported integrated yield directly, so the primary comparison is independent
of the reconstructed photon-energy bin edges.

Estimate Monte Carlo uncertainty from independent incident primaries.
Add its variance to the experimental variance when quantifying the
residual. Report the beam, apparatus and numerical sensitivities separately.
The bandwise comparisons use the candidate energy grid and remain
provisional until the original bin edges and the spectral uncertainty
convention are verified.

The 2008 study estimated a 1% yield effect from the 0.5% beam-energy
uncertainty. Its EGSnrc Pb comparison found less than 0.5% change from
inverse-square scaling between 1 m and 3 m at 4° and farther off axis.
The study estimated up to 2% from adopting a 1° angular bin based on
the measured angular dependence. These estimates characterize the
published setup and provide scales for the PyRITE checks.
[2008 benchmark, Section II.G]

## PyRITE pilot protocol

The initial transport preflight stopped at the Ti exit window because the
coupled cascade required shell inputs for Ti, air, stainless steel, and Pb.
[Transport prerequisite] supplies those inputs and verifies the coupled energy
ledgers through a representative Faddegon stack.

`checks/faddegon_pb/pilot.py` uses the nominal 15.18 MeV beam and samples
a uniform disk of diameter 0.35 cm. It follows explicit charged and photon
histories through the upstream material, the target, and downstream vacuum.
It uses bundled catalog compositions and a square footprint of side
3.166 cm. In particular, the run used the 8.00 g/cm³ SS304 catalog proxy
for the 8.06 g/cm³ window and the 11.350 g/cm³ catalog Pb for the
11.34 g/cm³ experimental Pb. Beam energy spread, the cylindrical boundary,
and the exact collimator acceptance remain approximations for this pilot.

Each escaped photon is assigned to an energy bin and a ring on a sphere
centered on the upstream Pb face. The primary score averages 3.5°–4.5°
at 1 m. Two narrower rings from 3.75° to 4.25° compare the effect of bin width
and moving the sphere from 1 m to 3.4 m. Divide the sum of photon counts by the
number of primaries, the ring solid angle and the energy-bin width for the
differential yield. The raw tallies retain the primary index for uncertainty
estimates. The energy grid follows the LA-13440 example and uses the experiment's
145 keV threshold for its first edge. [LA-13440, Table I and Appendix B]

The pilot checks energy closure and estimates cost and sampling variance.
Its spectrum is exploratory until the geometry and numerical sensitivities
are bounded at the experimental precision.

### Radiation processes and production tags

Neither the coupled PyRITE runs nor the Geant4 comparisons enable
Cherenkov or transition radiation. The PyRITE pilot samples hard
bremsstrahlung with BremsLib and tracks photons and charged descendants.
It does not call the separate Cherenkov or transition-radiation scorers.
The production continuum calculation below reports only the
bremsstrahlung component. The Geant4 executable registers only
[Geant4 11.4.2 electromagnetic Option 4](https://github.com/Geant4/geant4/blob/v11.4.2/source/physics_lists/constructors/electromagnetic/src/G4EmStandardPhysics_option4.cc)
and accepts gamma tracks above 145 keV. The omission of these processes
is a property of the simulation setup. The runs do not measure their
physical contribution.

For the coupled cylinder, add `--tag-layers` to the pilot command to
record `crossings` and `entries` alongside the original tallies. Each
crossing gives the shard-local primary index, ring index, photon energy
in eV, birth layer index into `layers`, charged feedback round and photon
generation in that round. Layer numbers keep their full-stack indices
when air is removed. A scattered photon retains its birth layer. Radiation
from a photon-born charged particle starts a new tag at its own emission
point. Each entry gives the batch number, species, kinetic energy in eV
and forward direction cosine of a charged particle crossing the Pb front
face before photon feedback. These rows include charged secondaries and
can contain multiple entries per incident electron.

Set `TAG_LAYERS=1` in the Geant4 batch environment, or append
`--tag-layers` to the executable command. The two extra CSV columns
record the photon track's vertex volume and creator process. Geant4
numbers volumes in input order, so compare material names across cases.
Check the original per-primary counts or photon records before interpreting
the tags. A change in a Pb-born yield when air is removed can include
changes in the incident charged population and subsequent photon transport.

## Remote pilot results

CPU array **22031** completed all eight shards with **1,024 incident
electrons**. The yields integrate above 145 keV and are in photons per
steradian per incident electron. The transport reused primary stream keys
across batches.

| Distance | Angular interval | Photon count | Yield |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 3 | 0.383 |
| 1 m | 3.75°–4.25° | 1 | 0.255 |
| 3.4 m | 3.75°–4.25° | 1 | 0.255 |

The 4° measurement is **1.99 ± 0.10** in the same units (experimental
standard uncertainty). The yields above are descriptive. The repeated
transport keys invalidate a standard error based on independent primaries.
[LA-13440, Table I and Appendix B]

The pinned code revision was `53486ba291ca9de77201f4bb0a863f2564f0cca7`.
The deployment manifest SHA-256 was
`db02b2da6e45458eedabd69540f3007e070c4fd8d112c9df31ddfabee2e2f650`.
In the pinned `runtime-cpu` environment, each shard ran the command below
with `shard` taking values 0 through 7. The first submission, array 22019,
hit the host-memory guard with 64 primaries per batch. The retry used eight
per batch and completed without truncation.

```bash
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/pilot.py \
  "pilot-22031-${shard}.npz" --batch-size 8 --batches 16 \
  --first-batch "$((16 * shard))"
```

`checks/faddegon_pb/pilot-22031.npz` concatenates the per-primary counts in
shard order and retains the bin edges, angular intervals, run settings and
original shard hashes. Its SHA-256 is
`c92df07878bdc33cbb424c7ffeeb909f08544f07c4a9a25ff56089c851e3b599`.

## Coupled repeat with reused transport streams

CPU array **23449** repeated the pilot recipe with a new range of batch seeds.
The absorber stack includes the 1.6 cm vacuum gap. The run used
shell-resolved soft/hard inelastic transport with a 30 keV
inelastic separator, a 100 keV charged cutoff and bremsstrahlung separator,
and a 145 keV photon cutoff. It follows photon scatter and photon-born
charged feedback. The three scoring rings reuse each primary history.

The pinned code revision is `7e694bbab5433da6dc624f2433b4fe9c47468de8`.
The deployment manifest SHA-256 is
`a92f5e179c375bdd6e982e53ea7197c503731bd2a38e47ea7f7d6bca7f9a102b`.
In the pinned `runtime-cpu` environment each shard runs the command below,
with `shard` taking values 0 through 31. Batch indices 128 through 1151
each launch eight primaries. The seed for batch $j$ is $104200 + 2j$.

```bash
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/pilot.py \
  "coupled-${shard}.npz" --batch-size 8 --batches 32 \
  --first-batch "$((128 + 32 * shard))"
```

All 32 shards completed, totaling **8,192 incident electrons**.
`checks/faddegon_pb/coupled-23449.npz` concatenates their per-primary energy
tallies and preserves the ring definitions, bin edges, shard settings and
hashes. Its SHA-256 is
`9be322d1b554665640d4df24b1a9c18adfb8ba6ce0d81a73fbfa7d1d87d6ced1`.

| Distance | Angular interval | Photon count | Yield |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 50 | 0.798 |
| 1 m | 3.75°–4.25° | 11 | 0.351 |
| 3.4 m | 3.75°–4.25° | 10 | 0.319 |

The 50 photons in the widest ring included none at or above 4.200 MeV.
Diagnostic job **23481** traced 32 eight-electron batches with the same
deployment, starting at seed 1104200 and incrementing by two. There were
64 emitted and 53 escaped photons above 4.200 MeV across all directions.
All five emission-band counts were exact multiples of 32. The pilot
passed the same eight explicit charged transport keys in every batch.
The seed changed the beam positions and photon queue random streams, but
the explicit keys governed charged transport. Both pilot arrays therefore
have correlated charged histories and provide no uncertainty-qualified
estimate of the measured yield. The pilot now derives the charged
transport keys from the seed and within-batch primary index.

## Coupled run with distinct transport streams

All 32 shards of CPU array **23483** completed, totaling **8,192 incident
electrons**. It used the same geometry, settings and shard command as
23449. The 8,192 explicit transport keys are distinct, and repeating a
batch seed reproduces its keys and launch positions.

The pinned code revision was `abfc5efe3b73ab5c0bc956277fe71316a2293074`.
The deployment manifest SHA-256 was
`7370413719c6e0b131e2d643be41d76d992f46b19ebed48674483143d492372f`.
`checks/faddegon_pb/coupled-23483.npz` concatenates the per-primary tallies
in shard order and retains the rings, energy edges, settings and verified
shard hashes. Its SHA-256 is
`6eec7bb6a24dd16b3e8e4880eab5e488ebb5f4023afa3e5f711dd656896a8115`.

Each primary's count above 145 keV is divided by the ring solid angle,
$2\pi(\cos\theta_\mathrm{lo} - \cos\theta_\mathrm{hi})$. The table gives
the mean and the sample standard error across primaries, in photons per
steradian per incident electron.

| Distance | Angular interval | Photon count | Yield ± MC standard error |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 142 | 2.266 ± 0.191 |
| 1 m | 3.75°–4.25° | 68 | 2.170 ± 0.262 |
| 3.4 m | 3.75°–4.25° | 70 | 2.234 ± 0.266 |

The primary ring gives 2.266 ± 0.191 against the measured 1.99 ± 0.10.
The difference is 0.276 ± 0.216 when the Monte Carlo and experimental
standard uncertainties are combined in quadrature. The comparison falls
within two combined standard uncertainties. Narrowing the ring at 1 m
changes the yield by −0.096 ± 0.187. Moving the narrow ring to 3.4 m
changes it by +0.064 ± 0.143. These paired errors leave acceptance
and distance effects unresolved at the experimental precision.
[LA-13440, Table I and Appendix B]

| Photon energy (MeV) | Photon count | Yield ± MC standard error |
|---:|---:|---:|
| 0.145–0.760 | 19 | 0.303 ± 0.069 |
| 0.760–1.780 | 36 | 0.574 ± 0.098 |
| 1.780–4.200 | 49 | 0.782 ± 0.111 |
| 4.200–8.540 | 26 | 0.415 ± 0.081 |
| 8.540–12.580 | 11 | 0.176 ± 0.053 |
| 12.580–15.630 | 1 | 0.016 ± 0.016 |

The coupled run recorded 38 photons at or above 4.200 MeV. Its lowest
band gives 0.303 ± 0.069 versus the provisional reference of 0.346. The
1.780–4.200 MeV band has the largest absolute difference, with 0.782 ±
0.111 versus 0.573. The table gives sampling uncertainty only. Comparing
these bands at the experimental precision still requires the source
binning and covariance, a bound on the apparatus approximations, and a
transport cutoff sensitivity. The difference from the direct-escape run
also includes changes in geometry and charged transport, so it cannot
isolate the contribution from photon scatter or charged feedback.

### Paired sensitivity runs

Two CPU arrays reuse the 8,192 primary launch samples and seeds from
23483. Array **23518** changes the BremsLib hard photon separator
from 100 to 50 keV. Both variants use 100 keV for charged termination and
secondary production and 145 keV for photon transport and scoring.
The separator test measures the effect of sampling radiative losses between
50 and 100 keV on tracks that may also emit photons above 145 keV.
Array **23519** replaces the 3.166 cm square footprint with a square of
area equal to the measured Pb circle. This changes the lateral extent of
all layers.

Both arrays used revision `0d727809a6ff638656cd0a399a3e7e6cfecb8ea3` and
deployment manifest SHA-256
`20a28e655f72189f39f11adf5ff18dfaf696d1db788389b638dbaf1bf58c8dc8`.
Each array used 32 shards of 32 eight-primary batches with `shard`
taking values 0 through 31. In the pinned environment, run each variant
with its corresponding command.

```bash
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/pilot.py \
  "cutoff-${shard}.npz" --batch-size 8 --batches 32 \
  --first-batch "$((128 + 32 * shard))" --radiative-cutoff-keV 50
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/pilot.py \
  "footprint-${shard}.npz" --batch-size 8 --batches 32 \
  --first-batch "$((128 + 32 * shard))" --footprint-cm 2.8057944459834316
```

For each ring and energy interval, subtract the baseline counts from the
variant counts for each primary, then divide by the ring solid angle.
Report the mean and standard error of those paired differences.

All 64 shards passed energy closure and were collected with verified SHA-256
digests. `checks/faddegon_pb/sensitivity-23518-23519.npz` contains the
per-primary counts in shard order in the `cutoff` and `footprint` arrays,
with axes for ring, primary and energy bin. It also contains the common
scoring axes, original shard hashes and settings. Its SHA-256 is
`795a8cdce90ba95d530830fa2bbf50285684cb3e35f54e93f97f83a3dec47075`.

| Energy interval (MeV), 1 m at 3.5°–4.5° | 50 keV separator yield | Paired change from 100 keV |
|---|---:|---:|
| Above 0.145 | 2.378 ± 0.196 | +0.112 ± 0.140 |
| 0.145–0.760 | 0.367 ± 0.076 | +0.064 ± 0.093 |

Values are photons per steradian per incident electron. The errors are
Monte Carlo standard errors. The wide ring recorded 149 photons with the
lower separator. The uncertainty of the paired change in integrated yield
exceeds the measurement's 0.10 standard uncertainty. This run leaves the
separator's effect at experimental precision unresolved.

The equal-area square yielded identical per-primary energy tallies in all
three rings. The circular cross section extends beyond that square's sides
and excludes its corners.

### Coupled Pb cylinder

The CPU pilot's `--cylinder` option uses [coupled cylindrical transport] for
the measured 1.583 cm Pb radius and 9.13 g/cm² areal thickness. It treats the
upstream windows, transmission monitor, and air as laterally unbounded slabs
and retains the 1.6 cm vacuum gap. It uses the bundled air and steel
compositions, a monoenergetic beam, and the existing detector scoring rings.
The published experiment corrected for the NaI response, collimator and
downstream attenuation, so the comparison uses the corrected vacuum fluence.

The baseline cylinder run uses the 100 keV hard bremsstrahlung separator and
replays the primary launch schedule of the square-pilot baseline. Each shard
processes 32 eight-primary batches, with `shard` from 0 through 31.

```bash
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/pilot.py \
  "cylinder-${shard}.npz" --cylinder --batch-size 8 --batches 32 \
  --first-batch "$((128 + 32 * shard))"
```

CPU array **23591** completed all 32 shards. The code revision was
`85ec2fde116c6cc825866a9f63cc3c4ae19e876b`, and the deployment manifest
SHA-256 was `6af2a92ff7754c52ca33b657eb8cc2b4d1197b09469ded78af1bdc6158635714`.
The archive `checks/faddegon_pb/cylinder-23591.npz` stores the per-primary
counts in shard order, scoring axes, input and table pins, and verified
shard hashes. Its SHA-256 is
`bf34624bf564c23f6a61e3a9148ab09fefe4cdb48b69f3905c3675de8db2bd1c`.

All per-primary energy bins in all three rings were identical to the
earlier square-footprint run (23483) on the shared launch schedule. The
1 m, 3.5°–4.5° ring retained 142 photons from 8,192 primaries. Its yield is
13.9% above the measured value, with a residual of 0.276 ± 0.216 photons
per steradian per incident electron after combining the Monte Carlo and
experimental standard uncertainties in quadrature. Model bias and the
transport separator effect at experimental precision remain unresolved.
The energy-bin and endpoint conventions still limit the spectrum-wide
comparison.

### Independent check of the integrated yield

The [1991 measurement] reports corrected photon numbers above 145 keV.
For a unit direction $u$ from position $x$ relative to the reference
origin inside a sphere of radius $R$, the outward intersection satisfies
$|x+tu|^2=R^2$. The positive root is
$t=\sqrt{(x\cdot u)^2+R^2-|x|^2}-x\cdot u$.
Its polar cosine is $(x_z+t u_z)/R$. A ray from the center therefore
scores at its launch angle at either radius. Integrating the solid angle
element over all azimuths between polar angles $a$ and $b$ gives
$\Omega=2\pi(\cos a-\cos b)$, positive for the stated rings and
$4\pi$ for the full sphere.

Let $C_i$ count all accepted photons from incident electron $i$, including
zero counts. The ring average and its sampling variance estimate are

$$
Y=\frac{\sum_i C_i}{N\Omega},\qquad
u_{\rm MC}^2=\frac{\sum_i C_i^2-(\sum_i C_i)^2/N}{N(N-1)\Omega^2}.
$$

The units of $Y$ and its standard error are photons per steradian per
incident electron. Equal counts for every electron give zero sample
variance. Summing counts before squaring retains correlations between
photons from one electron. No energy width enters this integral.
For independent simulation and measurement errors, the signed residual
in standard uncertainties is $(Y-1.99)/\sqrt{u_{\rm MC}^2+(0.05\times1.99)^2}$.
The reference and relative uncertainty come from the Pb row at 4° in
[LA-13440, Table I and Appendix B]. The [2008 benchmark, Sections II.A–B]
gives the experimental uncertainty at one standard deviation.

The pilot's `score_rings` uses this positive root after converting
ångströms to cm. It accepts angles in $(a,b]$ and bins photon weights
by primary after converting eV to MeV. The simulated grid spans
0.145–15.63 MeV, covering the physical endpoint of this beam.
For array 23591 the solid angle is 0.00764956 sr. Of 8,192 electrons,
8,052 contributed zero photons, 138 contributed one and two contributed
two. Thus the first and second count sums are 142 and 146. These give
$Y=2.2660$, $u_{\rm MC}=0.1912$ and a standardized residual of +1.28.
The result lies outside the experimental one-standard-deviation interval
alone and within two combined standard uncertainties. The latter includes
sampling noise, so it cannot establish 5% model accuracy.

Recheck the archived comparison and the current ring scorer with
`pixi run --locked test tests/validation/test_faddegon_pb.py`.
This check does not rerun transport.

### Geant4 comparison

The Geant4 11.4.2 run uses the same 15.18 MeV beam and 0.35 cm uniform
spot, Pb cylinder, upstream layers, vacuum gap, and elemental number
densities as array 23591. The upstream slabs extend to the lateral bounds
of the 7 m vacuum world. The scorer counts outward crossings of the same
reference-sphere annuli by photons above 145 keV and keeps each photon's
energy and primary index.

Geant4 uses its Option 4 electromagnetic physics, a 1 µm secondary
production range cut, and a 100 keV lowest electron energy. The production
range cut is separate from the scoring threshold and the PyRITE hard
bremsstrahlung separator. The run includes photon scattering and
secondary transport. [Geant4 production thresholds]

Inputs are in `checks/faddegon_pb/geant4-case.txt`. The pinned
`checks/faddegon_pb/geant4.sbatch` job uses the repository's [Geant4 build
pin]. It builds the benchmark executable and runs an 8,192-primary smoke
followed by 16 independent shards of 32,768 primary electrons. The production
shards use seeds $1042000 + 1009i$ for shard indices $i$ from 0 through 15.
Set `G4_PREFIX` to the Geant4 installation and `OUTPUT` to a new directory.
If the supplemental data are staged separately, set `G4_AUX_DATA` to the
root containing PhotonEvaporation 6.1.2, RadioactiveDecay 6.1.2 and
G4PARTICLEXS 4.2. The batch script records the Geant4 library and data hashes.

Job **23631** completed all 524,288 production primaries. The revision was
`976e29e815f63943692acc7a968de0c666052227`. The deployment manifest SHA-256
was `cd1eeaf66f0fe817ad02e2c1c20255c32446a3b2e49c864a7da8fe5e4a270d58`.
`checks/faddegon_pb/geant4-23631.npz` contains the photon energies and primary
indices, input and library hashes, Geant4 data inventory, seeds, and verified
source shard hashes. Its SHA-256 is
`f90542de071be1579242e3c61d43ca7f182f2157335821c155ffe610d42312fe`.

| Distance | Angular interval | Photon count | Yield ± MC standard error |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 7,367 | 1.837 ± 0.021 |
| 1 m | 3.75°–4.25° | 3,760 | 1.875 ± 0.031 |
| 3.4 m | 3.75°–4.25° | 3,768 | 1.879 ± 0.031 |

Yields are in photons per steradian per incident electron above 145 keV.
In the primary ring, Geant4 is 7.7% below the measured 1.99 ± 0.10, a
difference of 1.50 combined standard uncertainties. The Geant4 estimate is
0.429 ± 0.192 lower than PyRITE's 2.266 ± 0.191 when combining the independent
Monte Carlo standard errors. The Geant4 paired changes are +0.038 ± 0.021
on narrowing the ring at 1 m and +0.004 ± 0.016 on moving the narrow ring to
3.4 m. The 0.145–0.760 MeV Geant4 yield is 0.325 ± 0.009 versus the
provisional reference of 0.346. The original spectral bins and uncertainty
convention still limit the spectrum-wide comparison.
[LA-13440, Table I and Appendix B]

### Where the two simulations differ

The 1 m, 3.5°–4.5° ring allows a direct comparison on the six bands
already used for the coupled run. Sum the cylinder counts within each
band for each incident electron. For Geant4, group the photon energies
by incident electron in the same intervals, including primaries with
zero hits. Subtract the two ring averages and combine the independent
sampling standard errors in quadrature for the standard error.

| Photon energy (MeV) | PyRITE hits | Geant4 hits | Geant4 yield ± MC error | PyRITE minus Geant4 ± MC error |
|---|---:|---:|---:|---:|
| 0.145–0.760 | 19 | 1,303 | 0.325 ± 0.009 | −0.022 ± 0.070 |
| 0.760–1.780 | 36 | 2,189 | 0.546 ± 0.012 | +0.029 ± 0.099 |
| 1.780–4.200 | 49 | 2,150 | 0.536 ± 0.012 | +0.246 ± 0.112 |
| 4.200–8.540 | 26 | 1,211 | 0.302 ± 0.009 | +0.113 ± 0.082 |
| 8.540–12.580 | 11 | 430 | 0.107 ± 0.005 | +0.068 ± 0.053 |
| 12.580–15.630 | 1 | 84 | 0.021 ± 0.002 | −0.005 ± 0.016 |

Yields and differences are photons per steradian per incident electron.
The 1.780–4.200 MeV band accounts for 57% of the net difference of
0.429. This band stood out after inspecting all six, so its size is
exploratory. The [independent repeat](#independent-cylinder-repeat) tests
whether the excess persists. The same primary can contribute to multiple bands.
Compute the total error from the per-primary totals.

As a check on the provisional experimental comparison, integrate a
straight line between adjacent CERN centers, holding the first value
constant down to 0.145 MeV. The first five bands give 0.3452, 0.5903,
0.5734, 0.3463 and 0.1184. Each differs by less than 0.0007 from the
candidate-width sum before rounding. This checks sensitivity to two
reconstructions only. Neither establishes the bin limits or the
experimental errors. The last band is omitted from this check because
it crosses the nominal beam energy. [CERN numerical record]

### Independent cylinder repeat

Array **24113** used 65,536 new incident electrons with the same geometry,
tables, cutoffs and annuli as 23591. The 128 shards used the cylinder
command above with `--batches 64` and `--first-batch "$((1152 + 64 * shard))"`
for shard indices 0 through 127. The launch schedule gives 73,728 distinct
charged transport keys across the two arrays. The smoke (24112) reused
the first production batch and is excluded. Results below use 24113 alone.

All 128 jobs exited successfully at revision
`48336db6a42567870e82dd3d15b3432dd4a72474`, deployment manifest SHA-256
`f4e22ec212c90ef14cf6ef00394a56cf01c398b8743b8b7bb76c586488a30b92`.
Each downloaded file matched its remote hash. The archive
`checks/faddegon_pb/cylinder-24113.npz` retains the shard hashes,
settings with output basenames, axes and exact per-primary counts in
shard order as unsigned bytes. Its SHA-256 is
`9d1c753e992dc88c43d5302b24b213ac40e776157932cf06a322481dc22f5631`.

| Distance | Angular interval | Photons | Yield ± MC standard error |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 994 | 1.983 ± 0.063 |
| 1 m | 3.75°–4.25° | 495 | 1.975 ± 0.089 |
| 3.4 m | 3.75°–4.25° | 508 | 2.027 ± 0.090 |

In the primary ring, 986 electrons contributed one photon and four
contributed two. Applying the same per-primary estimator gives a
difference from the measurement of −0.007 ± 0.118 photons per steradian
per incident electron (−0.36%, or −0.06 combined standard uncertainties).
The integrated yield agrees within the experimental standard uncertainty.
Narrowing the ring changes the estimate by −0.008 ± 0.063 and moving
the narrow ring to 3.4 m changes it by +0.052 ± 0.047 (paired MC errors).
These checks leave the apparatus approximations and separator sensitivity
as separate limitations. The small observed residual cannot establish
subpercent model accuracy. [LA-13440, Table I and Appendix B]

The repeat exceeds Geant4 by 0.146 ± 0.066 (2.20 combined MC standard
errors). The earlier excess in the 1.780–4.200 MeV band did **not**
repeat. The largest positive difference now falls in 0.760–1.780 MeV.
That observation is exploratory. Neither comparison assigns an
experimental uncertainty to a spectral band.

| Photon energy (MeV) | PyRITE yield ± MC error | PyRITE minus Geant4 ± MC error |
|---|---:|---:|
| 0.145–0.760 | 0.351 ± 0.026 | +0.026 ± 0.028 |
| 0.760–1.780 | 0.658 ± 0.036 | +0.112 ± 0.038 |
| 1.780–4.200 | 0.483 ± 0.031 | −0.053 ± 0.033 |
| 4.200–8.540 | 0.349 ± 0.026 | +0.047 ± 0.028 |
| 8.540–12.580 | 0.124 ± 0.016 | +0.016 ± 0.017 |
| 12.580–15.630 | 0.018 ± 0.006 | −0.003 ± 0.006 |

### Nominal cylinder cross-check from array 24852

The with-air arm of the [air-removal repeat](#independent-repeat-of-air-removal)
provides another 65,536 incident electrons at the nominal settings. This
secondary analysis uses that arm alone. Above 145 keV in the 1 m, 3.5°–4.5°
ring, 64,562 primaries contributed no hits, 966 contributed one and eight
contributed two. The resulting **1.959 ± 0.063** photons per steradian per
incident electron agrees with **1.99 ± 0.10** measured. The residual is
−0.031 ± 0.118, or −0.27 combined standard uncertainties, using the same
5% experimental uncertainty as for 24113. Both comparisons share the same
experimental reference. [LA-13440, Table I and Appendix B]

Narrowing the ring to 3.75°–4.25° gave 485 hits and changed the yield by
−0.024 ± 0.062. Moving that narrow ring to 3.4 m gave 498 hits and a
further change of +0.052 ± 0.046. Both differences use paired MC errors.

Against the same Geant4 sample (23631), the integrated difference was
+0.122 ± 0.066. The 0.760–1.780 MeV difference remained positive but
fell from +0.112 ± 0.038 in 24113 to +0.053 ± 0.037 in 24852. These
comparisons share Geant4 sampling error. Only the PyRITE launches changed.

| Photon energy (MeV) | PyRITE 24852 ± MC error | PyRITE minus Geant4 ± MC error | Provisional CERN integral | Shift from ordinate errors |
|---|---:|---:|---:|---:|
| 0.145–0.760 | 0.315 ± 0.025 | −0.010 ± 0.027 | 0.3458 | 0.0123 |
| 0.760–1.780 | 0.598 ± 0.035 | +0.053 ± 0.037 | 0.5898 | 0.0139 |
| 1.780–4.200 | 0.567 ± 0.034 | +0.030 ± 0.035 | 0.5733 | 0.0154 |
| 4.200–8.540 | 0.355 ± 0.027 | +0.053 ± 0.028 | 0.3465 | 0.0115 |
| 8.540–12.580 | 0.112 ± 0.015 | +0.004 ± 0.016 | 0.1188 | 0.0044 |
| 12.580–15.630 | 0.012 ± 0.005 | −0.009 ± 0.005 | — | — |

All four numerical columns use photons per steradian per incident electron.
For each simulation, group crossings by primary before computing errors.
For CERN, multiply each ordinate by its candidate bin width and sum.
The last column gives the change if every ordinate moves up by its
tabulated error. This sensitivity has no assigned probability and cannot
supply a band uncertainty. We omit the experimental endpoint band and
reserve the agreement statement for the published integrated yield.
[CERN numerical record] · [LA-13440, Table I and Appendix B]

### Cylinder sensitivities

PyRITE replayed 24113 with one change at a time. Array **24250** lowered
the hard separator from 100 to 50 keV (`--radiative-cutoff-keV 50`).
Array **24252** removed both air slabs (`--vacuum-air`), leaving all
solid positions fixed. Both used the 24113 deployment and batch schedule.
For each incident electron subtract its baseline count from the variant
count before computing the standard error. Matching launches preserves
the pairing even when subsequent interactions diverge.

Geant4 job **24265** used the same deployment and the verified executable,
libraries and data of 23631. Each of three cases used 16 shards of 32,768
electrons. The seeds were `1042000 + 1009 * i` with indices 16–31 at
15.1041 MeV, 32–47 at 15.2559 MeV and 48–63 at 15.18 MeV without air.
Use independent MC errors for differences from the 23631 baseline.

| Change | Yield ± MC error | Change from engine baseline ± MC error |
|---|---:|---:|
| PyRITE, 50 keV separator | 1.933 ± 0.062 | −0.050 ± 0.051 |
| PyRITE, remove air | 1.943 ± 0.062 | −0.040 ± 0.085 |
| Geant4, −0.5% beam energy | 1.876 ± 0.022 | +0.039 ± 0.030 |
| Geant4, +0.5% beam energy | 1.903 ± 0.022 | +0.067 ± 0.031 |
| Geant4, remove air | 1.868 ± 0.022 | +0.031 ± 0.030 |

All yields are photons per steradian per incident electron above 145 keV
in the 1 m, 3.5°–4.5° ring. Both PyRITE changes fall within one paired
standard error. The separator change remains too uncertain to exclude a
5% effect. The two Geant4 energy variations share a baseline. Their
direct high-minus-low difference is +0.028 ± 0.031. Removing the air
tests the contribution of those slabs, including scattering of charged
particles. It does not estimate the uncertainty in air composition.

### Photon origins in the complete apparatus

The tagged replays used revision
`bd2bdef3f35194784d9de3f910bc9329e803690b`, deployment manifest SHA-256
`e99102ab9c9037cd7a36e134ad569542bdd402d73c4980230b3dace4495a8b7a`,
and the [production tags](#radiation-processes-and-production-tags).
Arrays **24588** and **24590** reproduced every per-primary count in
24113 and 24252 across all three rings and 54 energy bins. Smoke jobs
24587 and 24589 are excluded. Job **24586** reproduced all 29,940
Geant4 crossing records from 23631 and the no-air case of 24265,
including primary indices, ring indices and photon energies.

The table counts photons in the **0.760–1.780 MeV** band in the 1 m
ring at 3.5°–4.5°. Compare counts within each engine. PyRITE used 65,536
electrons per configuration and Geant4 used 524,288.

| Birth material | PyRITE with air | PyRITE without air | Geant4 with air | Geant4 without air |
|---|---:|---:|---:|---:|
| Ti | 20 | 20 | 141 | 138 |
| Air | 0 | 0 | 3 | 0 |
| Si | 10 | 4 | 37 | 48 |
| Steel | 18 | 12 | 108 | 114 |
| Pb | 282 | 235 | 1,900 | 1,914 |
| Total | 330 | 271 | 2,189 | 2,214 |

Removing air gave 59 fewer PyRITE hits in this band. **47 of the 59**
came from the change in Pb-born counts. The total and Pb-only changes
were −0.118 ± 0.047 and −0.094 ± 0.045 photons per steradian per incident
electron. The band was selected after inspecting the full spectrum.
Above 145 keV over the full energy range, zero of 994 PyRITE hits and
7 of 7,367 Geant4 hits originated in air. All seven were bremsstrahlung.
Zero observed hits at the smaller exposure allow a nonzero air yield.

PyRITE recorded 65,960 forward electron entries at the Pb front with
air and 65,954 without air before photon feedback. Mean polar angle
fell from 5.041° to 4.990° (change −0.050° ± 0.020°), and mean kinetic
energy rose from 14.766 to 14.775 MeV (change +8.3 ± 8.0 keV). These
means weight each entry equally, including secondary and repeat entries.
Compute polar angle from the inverse cosine of the forward direction
cosine. Estimate the error on each difference by deleting the same
eight-electron batch from both samples in turn and applying the
jackknife over all 8,192 batches. The data localize the count change
to photons born mainly in Pb. They cannot establish how much arose
from the shift in entry angles, later transport or sampling fluctuations.

The archives in `checks/faddegon_pb/` retain the per-primary data and
shard hashes. The tagged archive prefixes the two configurations with
`baseline_` and `vacuum_` and offsets primary indices into shard order.

| Archive | SHA-256 |
|---|---|
| `cylinder-24250.npz` | `57462afc37a014ead68b1b9ca273e0a7ff3ee281520800d5d380d546bcc9b976` |
| `cylinder-24252.npz` | `8312030d8b9d28906c1c517ef3089aa204183637590e81793c7fc4847bc6a295` |
| `geant4-24265.npz` | `00e1c7d5b34293a18f45cc0c929257935a45329d3922821d0b13cc0dd3836573` |
| `layers-24586-24588-24590.npz` | `09fdc9de2b64140c30626dda7181979b50b7ac0f3b6f2b735dea7c1896380a5e` |
| `repeat-24852-24854.npz` | `4cfd45806cf2aa1ff0b48a532e76ac706e0542f9e09ca415d7f1af8cef446459` |

### Independent repeat of air removal

**The earlier decrease did not repeat.** Before running the new sample,
we selected the vacuum-minus-air yield in the 0.760–1.780 MeV band at
1 m and 3.5°–4.5° as the primary comparison. The change was positive,
1.37 paired Monte Carlo standard errors above zero. This is consistent
with zero and leaves the size and direction of any effect unresolved.
We keep the earlier, exploratory sample separate.

Arrays **24852** (air) and **24854** (vacuum) used the tagged deployment
above with batches 40,000–48,191, eight primaries each. Each arm had
128 shards of 64 batches, giving 65,536 matched launches. We excluded
smokes 24851 and 24853 and verified all 256 production hashes.

| Observable | With air | Without air | Change ± paired MC standard error (photons/sr/electron) |
|---|---:|---:|---:|
| Selected band, all births | 300 | 333 | +0.066 ± 0.048 |
| Selected band, Pb births | 247 | 279 | +0.064 ± 0.046 |
| Above 145 keV, all births | 982 | 990 | +0.016 ± 0.085 |

The two middle columns count photons. The last column uses signed
per-primary differences including zero counts. Before photon feedback,
the mean polar angle of forward entries into Pb changed from 5.001°
to 5.009° (+0.008° ± 0.020° by the paired batch jackknife).

Recompute the repeat from the archived crossings and entries with

```bash
pixi run --locked python checks/faddegon_pb/paired.py checks/faddegon_pb/repeat-24852-24854.npz
```

### Air slabs in vacuum

To isolate photons produced in air, remove every solid from the cylinder
benchmark. Keep the two air slabs at −3.300 to −2.910 cm and −2.900 to
−1.6051 cm, a total of 1.6849 cm of air. Keep the vacuum gap between
them, the 15.18 MeV incident beam and the 0.35 cm spot at −3.314 cm.
The air extends 700 cm across both transverse dimensions. Score photons
above 145 keV crossing the 1 m sphere outwards. The 4° ring lies inside
the 10° cone, and both are included in the full sphere. The three counts
therefore overlap.

Each engine transported 8,388,608 incident electrons in 32 independent
shards. Geant4 job **24546** used the verified executable, libraries and
data of 23631. Use the archived case text with 262,144 histories per
shard and seed `1042000 + 1009 * (64 + shard)` for shards 0–31.
PyRITE array **24548** used the same pinned deployment as 24113.
In `checks/faddegon_pb/pilot.py`, select only the two `air` rows of
`STACK_CM`, set `RINGS` to the archived radii and angles, and call
`prepare_scene("cpu", False, 700., 100000.)`. For each shard, use
`run_batch(stage, 512, 104200 + 2 * batch, "cpu")` for 512 successive
batches starting at `20000 + 512 * shard`. Exclude smoke job 24547.

The archive `checks/faddegon_pb/air-24546-24548.npz` contains the
Geant4 case text and crossings (primary, ring, energy in eV), sparse
PyRITE counts (ring, primary, energy bin, multiplicity), material pins,
scoring axes and SHA-256 hashes for all 64 production shards.
Its SHA-256 is
`15abd0fe40fb51aa977d74a742db66b23cf325aaef4ff62aa83a5b1197923d30`.
Use the per-primary estimator above with zero-hit electrons included.
For the full sphere report the count per incident electron without
dividing by solid angle.

| Acceptance | PyRITE hits | Geant4 hits | PyRITE yield ± MC error | Geant4 yield ± MC error |
|---|---:|---:|---:|---:|
| 3.5°–4.5° | 210 | 214 | 0.003273 ± 0.000226 | 0.003335 ± 0.000228 |
| 0°–10° | 2,359 | 2,196 | 0.002946 ± 0.000061 | 0.002742 ± 0.000059 |
| Full sphere | 2,507 | 2,382 | 0.000299 ± 0.000006 | 0.000284 ± 0.000006 |

The first two rows give photons per steradian per incident electron
above 145 keV. The last gives photons per incident electron. The
signed PyRITE minus Geant4 differences are −0.19, +2.42 and +1.79
combined MC standard errors respectively. The 10° cone shows a
7.4% excess in PyRITE. These overlapping views do not provide
independent tests of that difference.

In the 0.760–1.780 MeV band, the 4° ring recorded 42 photons in PyRITE
and 57 in Geant4. The yields were 0.000655 ± 0.000101 and
0.000888 ± 0.000118 photons per steradian per incident electron.
The isolated PyRITE yield is about 0.1% of the 0.658 from the full
cylinder apparatus in 24113. This comparison isolates photons escaping
from air alone. It cannot separate the effects of air on the charged
particles entering the Pb, secondary particles returning to the air,
or sampling fluctuations in a full-apparatus comparison.

## Production continuum

The production BremsLib track-length estimator provides a direct-escape
comparison at 4°. It scores the expected photon number from the differential
cross section along the charged tracks, including segment-averaged attenuation
on the ray to the observer. Sampled hard bremsstrahlung still changes the charged
tracks when coupled radiative loss is enabled. The spectrum measures direct
escape. Assign any photons scattered back into the observation or produced by
photon-born charged particles a separate correction or uncertainty.

A scalar `PointDetector(4)` gives a directional spectrum. Its `result.brem`
density is already per steradian and per incident electron. Multiply the
density by $10^6$ for the CERN differential units per MeV. Integrate the
original per-eV density over the supported photon-energy interval for the
yield above 145 keV. The API integrates node densities with piecewise-linear
interpolation and also supports conservative rebinning to specified edges.

```python
yield_above_145_keV = result.brem.integrate((145e3, 15.18e6))
assert yield_above_145_keV.complete
photons_per_sr_per_electron = yield_above_145_keV.inside
```

A one-primary CPU smoke through `pyrite.simulate` with 33 log-spaced nodes
from 145 keV to 15.18 MeV returned a finite spectrum and an integrated yield
of 0.335 photons per sr per incident electron. The smoke used a contiguous
`Stack` with the same material thicknesses as the pilot, collapsing the
1.6 cm vacuum gap, a square footprint, and a Gaussian beam with the same
transverse RMS width as the pilot's uniform disk. It used continuous
collisional stopping with straggling, a 1 keV bremsstrahlung separator, the
per-electron transport core, and seed 104200.
The result verifies the entry point and units. It carries no estimate of
Monte Carlo uncertainty. The standard case builder currently derives shell
material keys from crystal radiators and rejects the passive absorber layers
even when their shell data are installed. Preserving their material keys and
the vacuum gap in the production case remains necessary for a matched
comparison to the coupled pilot. Production scene transport across gaps
is tracked in [issue #2049].

### Batched production run

`checks/faddegon_pb/production.py` uses `simulate_trajectories` and
`score_spectra` to run the same production transport and continuum scorer
with three point observations on each batch of tracks. The nominal
comparison is at 4°. The 3.5° and 4.5° evaluations probe the change in
directional fluence near 4° with the same statistical sample. The
collimator-response average remains unresolved.

Array **22050** completed all 16 shards and 128 batches of four primaries
(512 electrons). It scored
129 log-spaced nodes on $[0.145, 15.18]$ MeV. Comparing integrals with every
second and fourth node retained probes energy quadrature on the same spectra.
Batch-to-batch estimates use the sample standard deviation divided by the
square root of the number of batches. Paired differences are formed within
each batch before computing their standard errors.

The pinned code revision was `db0ba0023efafe6f28f1dc08dcae817a526f9631`.
The deployment manifest SHA-256 was
`956fd80a2c15e26edf303eefdcb69dfcbdc3486555a12757d5283ef3d60e569a`.
In the pinned `runtime-cpu` environment, each shard ran the command below
with `shard` taking values 0 through 15.

```bash
pixi run --as-is -e runtime-cpu python checks/faddegon_pb/production.py \
  "production-22050-${shard}.npz" --batch-size 4 --batches 8 \
  --first-batch "$((8 * shard))"
```

`checks/faddegon_pb/production-22050.npz` retains the node densities,
integrated yields, and seeds in batch order, with shard settings and hashes.
Its SHA-256 is
`8f936bc8e0e418adba53a8f277487252d9fc4076bad769ca4e2850a55bedb99a`.

### Production results

All yields are in photons per steradian per incident electron. PyRITE errors
are Monte Carlo standard errors. The experimental uncertainty is listed
separately.

| Observation | Integrated yield above 145 keV |
|---|---:|
| PyRITE 3.5° | 2.060 ± 0.078 |
| PyRITE 4° | 1.925 ± 0.078 |
| PyRITE 4.5° | 1.795 ± 0.078 |
| Faddegon 4° | 1.99 ± 0.10 |

The 4° calculation is 3.3% below the measurement. The difference is within
one combined standard uncertainty (0.127 photons per sr per incident
electron, adding the quoted experimental and Monte Carlo variances). It
leaves the accuracy of the approximate apparatus and the direct-escape
model unresolved. [LA-13440, Table I and Appendix B]

Compared with 4° on the same tracks, the 3.5° yield rises by 0.135 ± 0.012
and the 4.5° yield falls by 0.129 ± 0.011. At 4°, retaining 65 or 33 nodes
increases the integrated yield by 0.00065 or 0.00280, respectively, relative
to the 129-node integral. These are checks of angular dependence and the
sampled energy quadrature. They leave finite acceptance and apparatus
effects open.

A quadratic interpolation of each batch's three angular scores, averaged
with solid-angle weights over the 3.5°–4.5° ring, changes the total by
−0.0045 ± 0.0009 photons per sr per incident electron (−0.23%). The
0.145–0.760 MeV change is −0.00058 ± 0.00011 (−0.21%). The interpolation
weights at 3.5°, 4°, and 4.5° are 0.14587, 0.66667, and 0.18746.
These paired estimates hold for a distant annulus and the production
approximation. The effect of the finite distance and the original collimator
correction remains separate.

| Photon energy (MeV) | PyRITE 4° | Provisional CERN integral |
|---|---:|---:|
| 0.145–0.760 | 0.274 ± 0.011 | 0.346 |
| 0.760–1.780 | 0.561 ± 0.022 | 0.590 |
| 1.780–4.200 | 0.580 ± 0.024 | 0.573 |
| 4.200–8.540 | 0.359 ± 0.015 | 0.347 |
| 8.540–12.580 | 0.125 ± 0.005 | 0.119 |

The first band is 21% below the provisional reference integral. The CERN
integrals use ordinate values times the LA-13440 candidate bin widths.
The exact energy binning and covariance remain unresolved. The broad band
comparison stops at 12.58 MeV to avoid the uncertain reference endpoint
convention. [CERN numerical record] · [LA-13440, Table I and Appendix B]

In the first band, a linear interpolation between the published centers
with a constant extension from 0.160 to 0.145 MeV gives 0.3452 photons per
sr per incident electron. The variable-width estimate is 0.3458. Moving
every CERN ordinate by its tabulated error in the same direction moves
the variable-width integral by 0.0123. This is an envelope for shifts of
that size, with no probability assigned to it. The band contains
14.24% ± 0.09 percentage points (MC standard error, accounting for the
shared batches) of the simulated total, versus 17.38% of the measured
total using the provisional band integral. The difference persists when
each spectrum is normalized by its own total. [CERN numerical record] ·
[LA-13440, Table I and Appendix B]

The published Geant4 11.1 benchmark also reported a deficit below about
0.3 MeV and cited residual collimator effects and charged contamination
as possible explanations there. In PyRITE's wider low-energy band, 0.052
of the 0.072 photons per sr per incident electron shortfall lies between
0.320 and 0.760 MeV. That sub-band retains a 16% deficit against the
provisional reference. [G4–Med comparison, Section 3.5.3] · [CERN numerical record]

[Transport prerequisite]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1887
[coupled cylindrical transport]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2089
[issue #1042]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1042
[issue #2049]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2049
[1991 measurement]: https://doi.org/10.1118/1.596667
[Gierga thesis, Appendix A.2]: https://hdl.handle.net/1721.1/47683
[Namito and Hirayama, Figure 10]: https://jopss.jaea.go.jp/pdfdata/JAERI-Conf-2000-018.pdf#page=214
[2008 benchmark, Sections II.A–B]: https://pmc.ncbi.nlm.nih.gov/articles/PMC2736754/
[2008 benchmark, Sections II.F–G]: https://doi.org/10.1118/1.2975150
[2008 benchmark, Section II.G]: https://onlinelibrary.wiley.com/doi/pdfdirect/10.1118/1.2975150#page=6
[G4–Med scoring setup]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8054528/
[G4–Med comparison, Section 3.5.3]: https://doi.org/10.1002/mp.17678
[Geant4 build pin]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/6656730a617a00dee1c05c1cadb7de9007662708/checks/full_track_bremslib/GEANT4_BUILD.md
[Geant4 production thresholds]: https://geant4.web.cern.ch/documentation/dev/bfad_html/ForApplicationDevelopers/TrackingAndPhysics/thresholdVScut.html
[CERN numerical record]: https://geant-val.cern.ch/api/get/348438
[LA-13440, Table I and Appendix B]: https://mcnp.lanl.gov/pdf_files/TechReport_1999_LANL_LA-13440_GiergaAdams.pdf
