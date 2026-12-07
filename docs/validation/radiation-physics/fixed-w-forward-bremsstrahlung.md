# Fixed-state forward bremsstrahlung in tungsten

Issue [#1039](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1039).
At 30 MeV, PyRITE's angle-integrated bremsstrahlung cross section exceeds
Geant4's by **2.1–2.9%** across the six photon bands. With an electron pointing
along the incident beam, the 15° cone cross section differs by **10.3–18.9×**.
Changing only Geant4's angular sampler from Modified Tsai to 2BS brings that
ratio to **0.66–1.12**. The angular law dominates the fixed-state discrepancy
at this separation.

The [archived transported yields](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/821)
differed by 1.36–1.70 at 30 MeV in the 15° cone. The original tracks and reductions are unavailable. The fixed-state
result identifies a source of the discrepancy, but its contribution to that
particular ratio remains unresolved. At 30 MeV the fixed-state ratio drops
below unity when the electron points into the cone. The transported result
therefore depends on how often, where, and at what energies the two engines
populate the two angular regimes. These measurements compare two models and
provide no external absolute DDCS reference.

## Prescribed states and data

The source calculation uses electron kinetic energies 3, 30 and 100 MeV,
coplanar electron tilts from −2° to 20° (14 values, including both detector axes
and their cone boundaries), and 1° half-angle cones centered at 0° and 15°
to the beam. The six bands have equal spacing in log photon energy from 10 keV
to the electron kinetic energy. All cross sections are per W atom. Amorphous
W has density 19.3 g/cm³, atomic mass 183.84 g/mol and $Z=74$. The source
results contain no path-length multiplier or photon escape factor.

**Geant4.** Release 11.4.2 at source revision
`8cc04f65977807f1848da7b958c421cd5e162f26`. The benchmark registers
`G4eBremsstrahlung`, which uses `G4SeltzerBergerModel` below 1 GeV. The native
probe reported `eBremSB`, `ModifiedTsai`, and sampling tables disabled.
The scaled Seltzer–Berger cross section for screened nuclei and orbital
electrons comes from `EMLOW8.8/brem_SB/br74` (SHA-256
`400bb5e6270ac250a3e4e558d099466e263ce0dc2d0286c1c230bd601e958e77`).
The code interpolates linearly in $k/T$ and $ln(T/\mathrm{MeV})$ and applies
the explicit inverse-$\beta^2$ and dielectric factors. The Geant4 model
offers no separate finite-nuclear-size switch on this table path. The
angular law has no nuclear size or $Z$ parameter. The measurement preserves
the supplied evaluation, including its screened-nucleus and orbital terms.
[Geant4 process registration](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4eBremsstrahlung.cc),
[Geant4 Seltzer–Berger implementation](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4SeltzerBergerModel.cc),
[Seltzer and Berger (1986)](https://doi.org/10.1016/0092-640X(86)90014-8).

**PyRITE.** Released BremsLib v2.0.8 W table
`3d31cdff91ec6ac4e237a6780d9fc6216a42961a992372224097adfcebb383e8`,
manifest SHA-256
`c4f30ce1a1cf33c9617ebe0eeaf966930bfe2a7d679af5abd0d7837d46471df2`.
The raw NPZ digest and full model marker are in `source.json`.
The 3 and 30 MeV rows each have 13 angular panels from the library. At 100 MeV
only the $k=0$ angular panel is native. The input flags all 27 of these panels
as finite-nucleus. The library's finite-size calculations use a Fermi proton
density where applicable. The high-energy analytic unscreened TDCS uses a
point nucleus, with finite size entering its screening correction. PyRITE
uses the native second column where supplied and fills the high-energy
angular panels and the SDCS tip as described in the
[extension review](bremslib-high-energy-extension.md). The staged SDCS
also includes the SB85 electron–electron correction, which scales the
angle-resolved cross section at a given $T,k$ without changing the
conditional shape. [Poskus (2025)](https://doi.org/10.1016/j.adt.2025.101734),
[BremsLib electron–electron correction](bremslib-electron-electron.md).

## Differential and cone integrals

Write $f(\theta\mid T,k)=(d^2\sigma/dk\,d\Omega)/(d\sigma/dk)$ in sr⁻¹.
The DDCS is in cm² eV⁻¹ sr⁻¹ and its integral over
$d\Omega=\sin\theta\,d\theta\,d\phi$ is the SDCS in cm² eV⁻¹. The cone
integral applies the exact azimuth width of the intersection of each
electron-centered ring with the detector cone. Photon quadrature runs in
$\log k$, split at the energy knots of both engines and the kinematic tip.
The PyRITE angle integral splits at the DDCS angle knots and at both cone
tangencies. The deterministic Geant4 integral uses the native sampler's
coordinate, and includes the same sphere Jacobian in the comparison of
conditional densities.

Modified Tsai draws a mixture of shape-two gamma distributions in
$u=2\gamma\sin(\theta/2)$, with weights $0.25,0.75$ and scales
$1.6,1.6/3$. It rejects $u>2\gamma$ and draws uniform azimuth. The
density in $u$ divided by $2\pi u/\gamma^2$ gives the density per steradian,
with a finite limit at $\theta=0$. Photon energy does not enter that sampler.
The 2BS diagnostic integrates the sampled proposal density in $y$,
proportional to $(1+y)^{-2}$, multiplied by the implemented acceptance
probability. The alternate arm changes the angle only.
[Modified Tsai generator](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/standard/src/G4ModifiedTsai.cc),
[2BS generator](https://github.com/Geant4/geant4/blob/v11.4.2/source/processes/electromagnetic/lowenergy/src/G4Generator2BS.cc).

Both source models include their own bulk density correction. Their W
plasma energies are 80.31696 eV for PyRITE and 80.31695 eV for Geant4.
Relative to the vacuum calculation, PyRITE's lowest-band integral changes
by 0.14%, 7.2% and 37.2% at 3, 30 and 100 MeV. The comparable suppression in
the two engines leaves their band ratios nearly unchanged. This control
measures removal of the implemented density effect and does not bound other
formation physics. The energy majorant in Geant4's rejection route exceeds
the tungsten table row maximum by at least 22% at both 1 and 10 keV cuts
for these three energies.

| Electron kinetic energy | PyRITE/G4 angle-integrated, six bands | PyRITE/G4 cone, aligned | PyRITE/G4 cone, 15° separation | PyRITE/G4 2BS cone, 15° separation |
| --- | ---: | ---: | ---: | ---: |
| 3 MeV | 1.005–1.027 | 0.693–0.772 | 1.010–1.041 | 1.007–1.053 |
| 30 MeV | 1.021–1.029 | 0.878–0.992 | 10.27–18.95 | 0.662–1.121 |
| 100 MeV | 1.017–1.049 | 0.940–1.010 | $3.40\times10^8$–$6.65\times10^8$ | 0.606–1.088 |

For example, at 30 MeV, 15° separation and 144.225–547.723 keV,
the cross sections are $4.9405\times10^{-27}$ cm² (PyRITE),
$2.6676\times10^{-28}$ cm² (Modified Tsai) and
$4.5105\times10^{-27}$ cm² (2BS). The first two angle-integrated values are
$8.3931\times10^{-23}$ and $8.1706\times10^{-23}$ cm², so changing only
the conditional cone fraction accounts for most of the factor 18.52.
At 100 MeV and 215.443–1000 keV, the same separation gives
$6.8359\times10^{-28}$, $1.0428\times10^{-36}$ and
$6.3755\times10^{-28}$ cm². The large ratio there comes from the
very small Modified Tsai denominator at this particular electron state.
The source arrays tabulate absolute pointwise SDCS, conditional densities,
and DDCS, as well as all 168 cone/band integrals per arm and beam.

The 32-to-64 point change is at most $3.1\times10^{-13}$ relative across
the band and cone integrals. An independent solid-angle sum of the staged
PyRITE DDCS recovers the SDCS to $1.8\times10^{-12}$ relative at the tested
energies. The Geant4 law integrates to unity by the truncated mixture
CDF. Both evaluated SDCS and DDCS retain finite one-sided values at $k=T$,
and are zero beyond the physical support. The endpoint itself has zero
measure in a band integral.

Native Geant4 job 17916 drew 500,000 angles per arm at each of the 18 band
midpoints, with seed 103917. Among CDF cuts with at least 20 draws expected
on each side, the largest binomial residual is 2.42 SE for Modified Tsai
and 2.68 SE for 2BS. These are pointwise sampling errors, with correlated
cuts for each set of draws. They leave very rare tails to the
verified-law integral. The native Seltzer–Berger band integrals agree
with the split quadrature within 0.025% relative. Native quadrature
integrates from each edge to the endpoint before subtracting those tails.

## Removal along identical rays

The box is $10\times10\times0.1$ mm. The fixed rays share emission sites and
directions between arms. Their first exit distances are 0.1 mm (forward
from the entrance), 0.051764 mm (15° from the middle), 0.025 mm (backward),
5 mm (grazing from the center), 0.0125 mm (side exit) and 0 mm (already
on the exit face). PyRITE's prism intersection agrees with these
geometric distances. With the same distance $\ell$, the survival
probability is $\exp[-\mu(k)\ell]$. Every ray has unit survival in the
zero-coefficient control.

PyRITE uses EPDL2025 photoelectric, Rayleigh, Compton, nuclear pair and
electron pair coefficients. The Geant4 arm uses the four Livermore
models registered for the absorbing benchmark, on the pinned EMLOW8.8
tables. The summed inverse lengths increase across the W K edge from
4.6812 to 21.3568 mm⁻¹ (PyRITE), and 4.6813 to 21.3564 mm⁻¹ (Geant4)
at 69.52 and 69.54 keV. All three L-edge steps appear on the same side
of the sampled brackets. Across the prescribed energies the largest
absolute difference in forward normal-ray survival is $1.11\times10^{-4}$,
and across all rays it is $4.65\times10^{-4}$. The channels used for
pair conversion vanish at 1021 keV and contribute above threshold.
The evidence includes survival with each engine's pair coefficient set
to zero. This compares uncollided survival of the same rays. The archived
track and emission distributions would be needed to weight it by scene.

## Paired estimator on the same PyRITE track law

The estimator audit uses the same W box, FP64 CPU lockstep transport,
unstraggled midpoint energy loss, exact radiative moments, the native
W ELSEPA and catalog SBETHE tables, and 10 keV cutoffs for the electron
and hard photons. At each beam energy it compares the same primary
histories within each of three numerical caps. The caps are uncapped,
the uncapped 95th percentile of fractional continuous energy loss per
row, and half that percentile. The primary stream seed is 103921.
The paired errors use the primary-level differences within each rung,
including histories with zero emissions. Matching seed across caps
does not imply matching histories after splitting changes event order.

The measured hard-photon moments are $sum 1$, $sum k$, $sum k^2$,
$sumcos	heta_b$ and $sumcos^2	heta_b$, where $	heta_b$ is photon
angle to the incident beam. Energy moments use MeV and MeV² per
primary. The cosine moments are weighted by photon count, also per
primary. The native events supply their pre-debit electron endpoint
and sampled $k$. The angular moments integrate the conditional
BremsLib angle for each event, so the comparison adds no second layer
of photon-direction sampling noise. The continuous side integrates
the same moments with the hard part of the midpoint DCS. For an
electron making angle $alpha$ to the beam and a photon making angle
$	heta$ to that electron, the azimuth-averaged beam moment is
$cosalphacos	heta$. Its square averages to
$cos^2alphacos^2	heta+sin^2alphasin^2	heta/2$.

The transport draws a distance using the row-start hard hazard and
samples the mark at the pre-debit endpoint. To isolate this
finite-step difference, the audit additionally integrates two scores
along the same stored flight, using a linear interpolation between
its electron energy endpoints. One holds the count hazard at the
start while updating the mark distribution along the flight. The
other updates both. Their difference estimates the effect of freezing
the hazard, and the latter minus midpoint estimates the midpoint
quadrature effect for the recorded flight. The separate event
comparison includes statistical error from actual sampled photons.

| Beam | Primaries per cap | Rows, uncapped → tight | Hard events across caps | Largest paired deviation | Frozen-hazard difference, uncapped → tight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 MeV | 256 | 2,136,539 → 2,637,614 | 93–100 | 2.07 SE | 2.72 → 1.66 ppm |
| 30 MeV | 384 | 1,863,497 → 2,388,846 | 116–123 | 1.36 SE | 0.235 → 0.132 ppm |
| 100 MeV | 256 | 1,234,350 → 1,585,372 | 77–102 | 1.96 SE | 0.0289 → 0.0150 ppm |

The deviations are the largest absolute paired event-minus-midpoint
residual across the five moments and three caps at each energy. For
example, at uncapped 30 MeV the event and midpoint photon counts per
primary are 0.30990 and 0.28306. Their paired difference is
$0.02683\pm0.02933$ SE. Energy-square paired errors are 32–50% of
the corresponding continuous moment across the runs, so this sample
does not establish precise second-moment parity or rare-cone parity.
The frozen-hazard column gives the largest difference relative to the
varying-hazard flight integral over the five moments. It decreases at
both refinements. The varying-hazard estimate changes by less than
0.00021 ppm relative to the midpoint in each comparison at the fine
lookup resolution. Those flight differences are model estimates. The
full moment sensitivity to joint refinement (8 → 16 photon quadrature
points per panel, 2 → 4 path points, and roughly 2,049 → 4,097 incident
energy nodes) is at most 3.19 ppm, which sets the numerical scale for
the smaller differences. These samples give no evidence of a
finite-step effect on the scale of the historical cone discrepancy.

## Ledger review

The existing source-to-code records cover the four claims reached by these
measurements. The [angular model](bremslib-angular-model.md) derives the
per-steradian normalization and interpolation. The
[high-energy extension](bremslib-high-energy-extension.md) derives the
held tip ratio and the residual times the Schiff ratio. The
[dielectric correction](dielectric-suppression.md) derives the common
scale and exact integrated cells. The
[coupled estimator](bremslib-coupled-expected-spectrum.md) derives the
compensator identity under its predictability and finite-step assumptions.
The first, third and fourth are `rederived`; the extension has both an
independent re-derivation and existing `anchored` evidence. This study
adds diagnostic measurements and leaves the production models and their
validation status as recorded. Human sign-off remains in #277.

## Reproduction and handoff

Run the two deterministic reductions from the repository root with the
released W table and the indicated Geant4 data file.

```bash
sha256sum /path/to/EMLOW8.8/brem_SB/br74
pixi run --locked python checks/fixed_w_brem/compare.py \
  /path/to/EMLOW8.8/brem_SB/br74 source.json
pixi run --locked python checks/fixed_w_brem/reduce_native.py \
  native.csv source.json native-reduced.json
```

For native sampling, stage the [pinned Geant4 11.4.2 conda build](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/6656730a6/checks/full_track_bremslib/geant4-conda-explicit.txt),
deploy the probe through `pyrite remote sync --pin`, and submit
`checks/fixed_w_brem/native.sbatch` with the deployment exports, `G4_PREFIX` and a new `OUTPUT` directory. Job 17915 compiled but failed its
library-hash step before measurement. Job 17916 reran with the correct
11.4.2 library name. The estimator jobs 17924, 17925 and 17926 used the
same pinned deployment workflow with `checks/fixed_w_brem/estimator.sbatch`,
a new `OUTPUT`, and `BEAM_KEV` and `HISTORIES` from the table above. Jobs
17925 and 17926 used the lab's shared CPU partition. Evidence under `checks/fixed_w_brem/reference/`
includes the native counts, source and attenuation reductions, build and
run records, checksums for data files opened by Geant4, and the evidence manifest.
The estimator NPZs contain the contributions per primary and method for
every cap, including zeros. The JSON reductions provide moment names,
table identities, paired means and standard errors.

For [#1040](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1040),
apply each source law to the same electron states and compare that with
each law applied separately to both engines' occupations. The local
source evaluator takes the electron–detector separation, so the cone
can be rotated into each replayed electron frame. An occupation sample
needs pre-event kinetic energy, direction, path length and position to
apply the source and escape terms. At 30 MeV the large tail excess and
small aligned deficit have opposite signs. The comparison needs the
joint distribution of direction, energy, and depth to resolve their
weights.
